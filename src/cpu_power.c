// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/power.h>

#pragma clang fp contract(off)

#define HIDDEN __attribute__((visibility("hidden")))

#define POWER_PI 3.14159265358979323846264338327950288
#define POWER_TWO_PI 6.28318530717958647692528676655900577
#define POWER_PI_F 3.14159265358979323846f
#define POWER_SQRT3_HALF_F 0.86602540378443864676f

// ---------------------------------------------------------------------------
// Per-thread scratch with pthread_key_t destructor (zero thread-exit leaks)
// ---------------------------------------------------------------------------

typedef struct pwr_tls_buf {
    void *ptr;
    size_t cap;
} pwr_tls_buf;

static pthread_once_t g_pwr_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_pwr_tls_key;

static void pwr_tls_dtor(void *p)
{
    pwr_tls_buf *b = (pwr_tls_buf *)p;
    if (b != NULL) {
        free(b->ptr);
        free(b);
    }
}

static void pwr_tls_init(void)
{
    (void)pthread_key_create(&g_pwr_tls_key, pwr_tls_dtor);
}

static void *pwr_tls_get(size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    pthread_once(&g_pwr_tls_once, pwr_tls_init);
    pwr_tls_buf *b = (pwr_tls_buf *)pthread_getspecific(g_pwr_tls_key);
    if (b == NULL) {
        b = (pwr_tls_buf *)calloc(1u, sizeof *b);
        if (b == NULL) return NULL;
        if (pthread_setspecific(g_pwr_tls_key, b) != 0) {
            free(b);
            return NULL;
        }
    }
    if (b->cap < bytes) {
        void *np = realloc(b->ptr, bytes);
        if (np == NULL) return NULL;
        b->ptr = np;
        b->cap = bytes;
    }
    return b->ptr;
}

// ---------------------------------------------------------------------------
// Common helpers, status priority (NONFINITE > RANGE), and overlap checks
// ---------------------------------------------------------------------------

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline void atomic_record_err(_Atomic int *slot, bm_status st)
{
    if (st == BM_OK) return;
    int cur = atomic_load_explicit(slot, memory_order_relaxed);
    for (;;) {
        bm_status m = merge_err((bm_status)cur, st);
        if ((int)m == cur) break;
        if (atomic_compare_exchange_weak_explicit(
                slot, &cur, (int)m, memory_order_relaxed,
                memory_order_relaxed)) {
            break;
        }
    }
}

typedef struct pwr_ptr_range {
    const void *ptr;
    size_t len;
} pwr_ptr_range;

static inline int ptr_ranges_overlap(pwr_ptr_range a, pwr_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    const uintptr_t ua = (uintptr_t)a.ptr;
    const uintptr_t ub = (uintptr_t)b.ptr;
    if (ua < ub) return (ub - ua) < a.len;
    return (ua - ub) < b.len;
}

static int check_ptr_overlaps(const pwr_ptr_range *outs, size_t n_outs,
                              const pwr_ptr_range *ins, size_t n_ins)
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

static uint32_t resolve_threads(const bm_power_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap = work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_POWER_MAX_THREADS) nt = BM_POWER_MAX_THREADS;
    return nt;
}

typedef struct scan_nf_ctx {
    const float *const *ptrs;
    size_t n_ptrs;
    size_t count;
    _Atomic int has_nf;
} scan_nf_ctx;

static void scan_nf_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    scan_nf_ctx *c = (scan_nf_ctx *)arg;
    const size_t a = (size_t)(((uint64_t)c->count * idx) / chunks);
    const size_t b = (size_t)(((uint64_t)c->count * (idx + 1u)) / chunks);
    if (a >= b) return;
    const float32x4_t inf_v = vdupq_n_f32(INFINITY);
    for (size_t p = 0u; p < c->n_ptrs; p++) {
        const float *arr = c->ptrs[p];
        if (arr == NULL) continue;
        if (atomic_load_explicit(&c->has_nf, memory_order_relaxed) != 0) return;
        size_t i = a;
        uint32x4_t ok = vdupq_n_u32(0xFFFFFFFFu);
        for (; i + 4u <= b; i += 4u) {
            const float32x4_t v = vld1q_f32(arr + i);
            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v), inf_v));
        }
        if (vminvq_u32(ok) == 0u) {
            atomic_store_explicit(&c->has_nf, 1, memory_order_relaxed);
            return;
        }
        for (; i < b; i++) {
            if (!isfinite(arr[i])) {
                atomic_store_explicit(&c->has_nf, 1, memory_order_relaxed);
                return;
            }
        }
    }
}

static bm_status scan_arrays_nonfin_parallel(const float *const *ptrs,
                                             size_t n_ptrs, size_t count,
                                             uint32_t threads)
{
    if (count == 0u || n_ptrs == 0u) return BM_OK;
    scan_nf_ctx ctx = {ptrs, n_ptrs, count, 0};
    if (threads <= 1u || count < 16384u) {
        scan_nf_worker(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = threads * 2u;
        if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
        bm_pool_run(scan_nf_worker, &ctx, threads, chunks);
    }
    return atomic_load_explicit(&ctx.has_nf, memory_order_relaxed)
               ? BM_ERR_NONFINITE
               : BM_OK;
}

// Scale-free complex magnitude: never underflows or overflows across normal f32.
static inline float cabs_safe_f32(float re, float im)
{
    if (!isfinite(re) || !isfinite(im)) return NAN;
    const float ar = fabsf(re);
    const float ai = fabsf(im);
    const float m = ar > ai ? ar : ai;
    if (m == 0.0f) return 0.0f;
    const float sr = re / m;
    const float si = im / m;
    return m * sqrtf(sr * sr + si * si);
}

// Scale-free complex division (ar + j ai) / (br + j bi). Returns 0 on zero den.
static inline int cdiv_safe_f32(float ar, float ai, float br, float bi,
                                float *qr_out, float *qi_out)
{
    if (!isfinite(ar) || !isfinite(ai) || !isfinite(br) || !isfinite(bi)) {
        *qr_out = NAN;
        *qi_out = NAN;
        return -1;
    }
    const float mb = fmaxf(fabsf(br), fabsf(bi));
    if (mb == 0.0f) {
        *qr_out = 0.0f;
        *qi_out = 0.0f;
        return 0;
    }
    const float sr = br / mb;
    const float si = bi / mb;
    const float den = sr * sr + si * si; // strictly in [1, 2]
    const float am = fmaxf(fabsf(ar), fabsf(ai));
    if (am == 0.0f) {
        *qr_out = 0.0f;
        *qi_out = 0.0f;
        return 1;
    }
    // Scale numerator by am or direct / mb when safe to avoid intermediate overflow.
    const float r_num = (ar / mb) * sr + (ai / mb) * si;
    const float i_num = (ai / mb) * sr - (ar / mb) * si;
    if (isfinite(r_num) && isfinite(i_num)) {
        *qr_out = r_num / den;
        *qi_out = i_num / den;
    } else {
        const float sa = ar / am;
        const float sb = ai / am;
        const float scale = am / mb;
        *qr_out = ((sa * sr + sb * si) / den) * scale;
        *qi_out = ((sb * sr - sa * si) / den) * scale;
    }
    return isfinite(*qr_out) && isfinite(*qi_out) ? 1 : -1;
}

// Scale-free series admittance y = 1 / (r + j x).
static inline int branch_admit_f32(float r, float x, float *g_out, float *b_out)
{
    return cdiv_safe_f32(1.0f, 0.0f, r, x, g_out, b_out);
}

static void vec_stats_f32(const float *a, size_t n, double *rms_out,
                          double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double v = fabs((double)a[i]);
        if (v > pk) pk = v;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            const double q = (double)a[i] / pk;
            ssq += q * q;
        }
        rms = pk * sqrt(ssq / (double)n);
    }
    *rms_out = rms;
    *peak_out = pk;
}

static void pair_stats_f32(const float *a, const float *b, size_t n,
                           double *rms_out, double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double va = fabs((double)a[i]);
        const double vb = fabs((double)b[i]);
        if (va > pk) pk = va;
        if (vb > pk) pk = vb;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            const double qa = (double)a[i] / pk;
            const double qb = (double)b[i] / pk;
            ssq += qa * qa + qb * qb;
        }
        rms = pk * sqrt(ssq / (2.0 * (double)n));
    }
    *rms_out = rms;
    *peak_out = pk;
}

// Fast 4-wide NEON sincos for |x| <= 16384 rad (Cody-Waite reduction to
// [-pi/4, pi/4], degree-7/8 minimax polynomials, < 1.5 ULP error).
static inline void neon_sincos_f32(float32x4_t x, float32x4_t *s_out,
                                   float32x4_t *c_out)
{
    const float32x4_t inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t pio2_1 = vdupq_n_f32(1.57079637050628662109f);
    const float32x4_t pio2_2 = vdupq_n_f32(-4.37113900018624283e-8f);
    const float32x4_t kf = vrndnq_f32(vmulq_f32(x, inv_pio2));
    const int32x4_t q = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(x, kf, pio2_1);
    r = vfmsq_f32(r, kf, pio2_2);
    const float32x4_t r2 = vmulq_f32(r, r);

    // sin(r) ~ r * (1 + r2*(-1/6 + r2*(1/120 + r2*(-1/5040))))
    float32x4_t sp = vdupq_n_f32(-1.9515295891e-4f);
    sp = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), sp, r2);
    const float32x4_t sr = vfmaq_f32(r, vmulq_f32(r, r2), sp);

    // cos(r) ~ 1 - 0.5*r2 + r2^2*(1/24 + r2*(-1/720 + r2*(1/40320)))
    float32x4_t cp = vdupq_n_f32(2.443315711809948e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), cp, r2);
    const float32x4_t r4 = vmulq_f32(r2, r2);
    const float32x4_t cr =
        vfmaq_f32(vfmsq_f32(vdupq_n_f32(1.0f), vdupq_n_f32(0.5f), r2), r4, cp);

    const uint32x4_t q1 = vtstq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(1u));
    const uint32x4_t q2 = vtstq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(2u));
    const uint32x4_t sign_bit = vdupq_n_u32(0x80000000u);

    float32x4_t sv = vbslq_f32(q1, cr, sr);
    float32x4_t cv = vbslq_f32(q1, sr, cr);
    const uint32x4_t s_neg = vandq_u32(q2, sign_bit);
    const uint32x4_t c_neg =
        vandq_u32(veorq_u32(q1, q2), sign_bit);
    sv = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sv), s_neg));
    cv = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(cv), c_neg));
    *s_out = sv;
    *c_out = cv;
}

static void polar_to_rect_f32(const float *v_mag, const float *v_ang,
                              float *vr, float *vi, uint32_t n)
{
    uint32_t i = 0u;
    const float32x4_t lim = vdupq_n_f32(8192.0f);
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t vm = vld1q_f32(v_mag + i);
        const float32x4_t va = vld1q_f32(v_ang + i);
        const uint32x4_t ok = vcleq_f32(vabsq_f32(va), lim);
        if (vminvq_u32(ok) != 0u) {
            float32x4_t sv, cv;
            neon_sincos_f32(va, &sv, &cv);
            vst1q_f32(vr + i, vmulq_f32(vm, cv));
            vst1q_f32(vi + i, vmulq_f32(vm, sv));
        } else {
            for (uint32_t k = 0u; k < 4u; k++) {
                vr[i + k] = v_mag[i + k] * cosf(v_ang[i + k]);
                vi[i + k] = v_mag[i + k] * sinf(v_ang[i + k]);
            }
        }
    }
    for (; i < n; i++) {
        vr[i] = v_mag[i] * cosf(v_ang[i]);
        vi[i] = v_mag[i] * sinf(v_ang[i]);
    }
}

// Direct-division dense partial-pivoting LU solve A x = b in float32 (no
// reciprocal 1/piv FTZ). Returns 1 on success, 0 on singular, -1 on non-finite.
static int dense_lu_solve_f32(float *a, float *b, uint32_t n)
{
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv_r = k;
        float piv_abs = fabsf(a[(size_t)k * n + k]);
        if (!isfinite(piv_abs)) return -1;
        for (uint32_t i = k + 1u; i < n; i++) {
            const float av = a[(size_t)i * n + k];
            if (!isfinite(av)) return -1;
            const float v = fabsf(av);
            if (v > piv_abs) {
                piv_abs = v;
                piv_r = i;
            }
        }
        if (piv_abs == 0.0f) return 0;
        if (piv_r != k) {
            float *rk = a + (size_t)k * n;
            float *rp = a + (size_t)piv_r * n;
            for (uint32_t j = k; j < n; j++) {
                const float tmp = rk[j];
                rk[j] = rp[j];
                rp[j] = tmp;
            }
            const float tb = b[k];
            b[k] = b[piv_r];
            b[piv_r] = tb;
        }
        const float piv = a[(size_t)k * n + k];
        const float *rk = a + (size_t)k * n;
        for (uint32_t i = k + 1u; i < n; i++) {
            float *ri = a + (size_t)i * n;
            const float f = ri[k] / piv;
            if (!isfinite(f)) return -1;
            if (f == 0.0f) continue;
            ri[k] = 0.0f;
            uint32_t j = k + 1u;
            const float32x4_t vf = vdupq_n_f32(f);
            for (; j + 4u <= n; j += 4u) {
                float32x4_t vi = vld1q_f32(ri + j);
                float32x4_t vk = vld1q_f32(rk + j);
                vst1q_f32(ri + j, vfmsq_f32(vi, vf, vk));
            }
            for (; j < n; j++) {
                ri[j] -= f * rk[j];
            }
            b[i] -= f * b[k];
        }
    }
    for (uint32_t k = n; k-- > 0u;) {
        float s = b[k];
        const float *rk = a + (size_t)k * n;
        for (uint32_t j = k + 1u; j < n; j++) {
            s -= rk[j] * b[j];
        }
        const float diag = rk[k];
        if (!isfinite(diag)) return -1;
        if (diag == 0.0f) return 0;
        b[k] = s / diag;
        if (!isfinite(b[k])) return -1;
    }
    return 1;
}

// Fast ARM64 NEON float32 partial-pivoting Gauss-Jordan inversion (in-place
// scratch `a[n*n]` -> `inv[n*n]`, direct `/ piv` with zero reciprocal FTZ).
// Returns 1 on success, 0 on singular, -1 on non-finite.
static int dense_invert_neon_f32(float *a, uint32_t n, float *inv)
{
    if (n == 0u) return 1;
    const size_t nn = (size_t)n * n;
    memset(inv, 0, nn * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) inv[(size_t)i * n + i] = 1.0f;

    for (uint32_t k = 0u; k < n; k++) {
        uint32_t pr = k;
        float pabs = fabsf(a[(size_t)k * n + k]);
        if (!isfinite(pabs)) return -1;
        for (uint32_t i = k + 1u; i < n; i++) {
            const float av = a[(size_t)i * n + k];
            if (!isfinite(av)) return -1;
            const float v = fabsf(av);
            if (v > pabs) {
                pabs = v;
                pr = i;
            }
        }
        if (pabs == 0.0f) return 0;
        if (pr != k) {
            float *ak = a + (size_t)k * n, *ap = a + (size_t)pr * n;
            float *ik = inv + (size_t)k * n, *ip = inv + (size_t)pr * n;
            for (uint32_t j = 0u; j < n; j++) {
                float t = ak[j]; ak[j] = ap[j]; ap[j] = t;
                t = ik[j]; ik[j] = ip[j]; ip[j] = t;
            }
        }
        float *ak = a + (size_t)k * n;
        float *ik = inv + (size_t)k * n;
        const float piv = ak[k];
        const float32x4_t vpiv = vdupq_n_f32(piv);
        {
            uint32_t j = k;
            for (; j + 4u <= n; j += 4u) {
                vst1q_f32(ak + j, vdivq_f32(vld1q_f32(ak + j), vpiv));
            }
            for (; j < n; j++) ak[j] = ak[j] / piv;
        }
        {
            uint32_t j = 0u;
            for (; j + 4u <= n; j += 4u) {
                vst1q_f32(ik + j, vdivq_f32(vld1q_f32(ik + j), vpiv));
            }
            for (; j < n; j++) ik[j] = ik[j] / piv;
        }
        for (uint32_t i = 0u; i < n; i++) {
            if (i == k) continue;
            float *ai = a + (size_t)i * n;
            const float f = ai[k];
            if (f == 0.0f) continue;
            ai[k] = 0.0f;
            float *ii = inv + (size_t)i * n;
            const float32x4_t vf = vdupq_n_f32(f);
            uint32_t j = k + 1u;
            for (; j + 4u <= n; j += 4u) {
                vst1q_f32(ai + j, vfmsq_f32(vld1q_f32(ai + j), vf,
                                            vld1q_f32(ak + j)));
            }
            for (; j < n; j++) ai[j] -= f * ak[j];

            j = 0u;
            for (; j + 4u <= n; j += 4u) {
                vst1q_f32(ii + j, vfmsq_f32(vld1q_f32(ii + j), vf,
                                            vld1q_f32(ik + j)));
            }
            for (; j < n; j++) ii[j] -= f * ik[j];
        }
    }
    const float32x4_t v_inf = vdupq_n_f32(INFINITY);
    uint32x4_t ok = vdupq_n_u32(0xFFFFFFFFu);
    size_t idx = 0u;
    for (; idx + 4u <= nn; idx += 4u) {
        ok = vandq_u32(ok, vcltq_f32(vabsq_f32(vld1q_f32(inv + idx)), v_inf));
    }
    if (vminvq_u32(ok) == 0u) return -1;
    for (; idx < nn; idx++) {
        if (!isfinite(inv[idx])) return -1;
    }
    return 1;
}

// Fast ARM64 NEON float32 SPD Cholesky inverse A^{-1} = L^{-T} L^{-1}
// (n^3 / 2 FLOPs, 100% contiguous-stride NEON). Returns 1 on success, 0 if matrix
// is not strictly positive definite (caller falls back to Gauss-Jordan).
static int dense_invert_spd_neon_f32(const float *mat_in, uint32_t n,
                                     float *a_work, float *inv)
{
    if (n == 0u) return 1;
    const size_t nn = (size_t)n * n;
    memcpy(a_work, mat_in, nn * sizeof(float));

    // 1. Lower-triangular Cholesky A = L * L^T
    for (uint32_t j = 0u; j < n; j++) {
        float s = a_work[(size_t)j * n + j];
        const float *lj = a_work + (size_t)j * n;
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t k = 0u;
        for (; k + 4u <= j; k += 4u) {
            const float32x4_t v = vld1q_f32(lj + k);
            acc = vfmaq_f32(acc, v, v);
        }
        s -= vaddvq_f32(acc);
        for (; k < j; k++) s -= lj[k] * lj[k];
        if (!isfinite(s) || s <= 1e-12f) return 0;
        const float diag = sqrtf(s);
        a_work[(size_t)j * n + j] = diag;
        for (uint32_t i = j + 1u; i < n; i++) {
            float *li = a_work + (size_t)i * n;
            float sum = li[j];
            float32x4_t a2 = vdupq_n_f32(0.0f);
            k = 0u;
            for (; k + 4u <= j; k += 4u) {
                a2 = vfmaq_f32(a2, vld1q_f32(li + k), vld1q_f32(lj + k));
            }
            sum -= vaddvq_f32(a2);
            for (; k < j; k++) sum -= li[k] * lj[k];
            li[j] = sum / diag;
        }
    }

    // 2. Lower-triangular inverse M = L^{-1} into inv
    for (uint32_t i = 0u; i < n; i++) {
        float *mi = inv + (size_t)i * n;
        memset(mi, 0, (size_t)(i + 1u) * sizeof(float));
        const float *li = a_work + (size_t)i * n;
        for (uint32_t k = 0u; k < i; k++) {
            const float lik = li[k];
            if (lik == 0.0f) continue;
            const float *mk = inv + (size_t)k * n;
            const float32x4_t vlik = vdupq_n_f32(lik);
            uint32_t j = 0u;
            for (; j + 4u <= k + 1u; j += 4u) {
                vst1q_f32(mi + j, vfmsq_f32(vld1q_f32(mi + j), vlik,
                                            vld1q_f32(mk + j)));
            }
            for (; j <= k; j++) mi[j] -= lik * mk[j];
        }
        const float lii = li[i];
        const float32x4_t vlii = vdupq_n_f32(lii);
        uint32_t j = 0u;
        for (; j + 4u <= i; j += 4u) {
            vst1q_f32(mi + j, vdivq_f32(vld1q_f32(mi + j), vlii));
        }
        for (; j < i; j++) mi[j] = mi[j] / lii;
        mi[i] = 1.0f / lii;
    }

    // 3. Symmetric product A^{-1} = M^T * M (lower triangle in a_work -> inv)
    memset(a_work, 0, nn * sizeof(float));
    for (uint32_t k = 0u; k < n; k++) {
        const float *mk = inv + (size_t)k * n;
        for (uint32_t i = 0u; i <= k; i++) {
            const float mki = mk[i];
            if (mki == 0.0f) continue;
            float *ai = a_work + (size_t)i * n;
            const float32x4_t vmki = vdupq_n_f32(mki);
            uint32_t j = 0u;
            for (; j + 4u <= i + 1u; j += 4u) {
                vst1q_f32(ai + j, vfmaq_f32(vld1q_f32(ai + j), vmki,
                                            vld1q_f32(mk + j)));
            }
            for (; j <= i; j++) ai[j] += mki * mk[j];
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            const float v = a_work[(size_t)i * n + j];
            if (!isfinite(v)) return 0;
            inv[(size_t)i * n + j] = v;
            inv[(size_t)j * n + i] = v;
        }
    }
    return 1;
}

static int dense_invert_sym_fast_f32(float *mat_in, uint32_t n, float *scratch,
                                     float *inv)
{
    if (n == 0u) return 1;
    if (dense_invert_spd_neon_f32(mat_in, n, scratch, inv)) return 1;
    return dense_invert_neon_f32(mat_in, n, inv);
}

// Inverts an n x n real matrix in double precision (Gauss-Jordan with partial
// pivoting) and stores the inverse into inv_f32[n * n].
static int dense_invert_f64_to_f32(const double *mat_in, uint32_t n,
                                   float *inv_f32)
{
    if (n == 0u) return 1;
    const size_t nn = (size_t)n * n;
    double *a = (double *)malloc(nn * sizeof(double));
    double *inv = (double *)calloc(nn, sizeof(double));
    if (a == NULL || inv == NULL) {
        free(a);
        free(inv);
        return -2;
    }
    memcpy(a, mat_in, nn * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) inv[(size_t)i * n + i] = 1.0;

    for (uint32_t k = 0u; k < n; k++) {
        uint32_t pr = k;
        double pabs = fabs(a[(size_t)k * n + k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            const double v = fabs(a[(size_t)i * n + k]);
            if (v > pabs) {
                pabs = v;
                pr = i;
            }
        }
        if (!isfinite(pabs) || pabs == 0.0) {
            free(a);
            free(inv);
            return 0;
        }
        if (pr != k) {
            double *ak = a + (size_t)k * n, *ap = a + (size_t)pr * n;
            double *ik = inv + (size_t)k * n, *ip = inv + (size_t)pr * n;
            for (uint32_t j = 0u; j < n; j++) {
                double t = ak[j]; ak[j] = ap[j]; ap[j] = t;
                t = ik[j]; ik[j] = ip[j]; ip[j] = t;
            }
        }
        const double piv = a[(size_t)k * n + k];
        double *ak = a + (size_t)k * n;
        double *ik = inv + (size_t)k * n;
        for (uint32_t j = k; j < n; j++) ak[j] /= piv;
        for (uint32_t j = 0u; j < n; j++) ik[j] /= piv;
        for (uint32_t i = 0u; i < n; i++) {
            if (i == k) continue;
            double *ai = a + (size_t)i * n;
            const double f = ai[k];
            if (f == 0.0) continue;
            ai[k] = 0.0;
            for (uint32_t j = k + 1u; j < n; j++) ai[j] -= f * ak[j];
            double *ii = inv + (size_t)i * n;
            for (uint32_t j = 0u; j < n; j++) ii[j] -= f * ik[j];
        }
    }
    int ok = 1;
    for (size_t i = 0u; i < nn; i++) {
        inv_f32[i] = (float)inv[i];
        if (!isfinite(inv_f32[i])) ok = -1;
    }
    free(a);
    free(inv);
    return ok;
}

// Binary search for column col inside sorted CSR row [lo, hi).
static inline int32_t csr_find(const uint32_t *col_idx, uint32_t lo,
                               uint32_t hi, uint32_t col)
{
    uint32_t l = lo, r = hi;
    while (l < r) {
        const uint32_t mid = l + ((r - l) >> 1u);
        const uint32_t c = col_idx[mid];
        if (c == col) return (int32_t)mid;
        if (c < col) {
            l = mid + 1u;
        } else {
            r = mid;
        }
    }
    return -1;
}

// ---------------------------------------------------------------------------
// Public Descriptor Validators (NONFINITE > RANGE priority)
// ---------------------------------------------------------------------------

bm_status bm_power_params_check(const bm_power_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->flags != 0u) return BM_ERR_ARG;
    if (params->threads > BM_POWER_MAX_THREADS) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_power_ybus_desc_check(const bm_power_ybus_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (desc->n_buses == 0u || desc->n_buses > BM_POWER_MAX_BUSES ||
        desc->n_branches == 0u || desc->n_branches > BM_POWER_MAX_BRANCHES ||
        desc->nnz < desc->n_buses ||
        desc->nnz > desc->n_buses + 2u * desc->n_branches ||
        desc->n_scenarios == 0u || desc->n_scenarios > BM_POWER_MAX_SCENARIOS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_power_acpf_desc_check(const bm_power_acpf_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~BM_POWER_ACPF_ENFORCE_QLIM) != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->tol) || !isfinite(desc->min_v) ||
        !isfinite(desc->max_v)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->algo != BM_POWER_ACPF_NR &&
        desc->algo != BM_POWER_ACPF_FDLF_XB &&
        desc->algo != BM_POWER_ACPF_FDLF_BX) {
        return BM_ERR_ARG;
    }
    if (desc->n_buses < 2u || desc->n_buses > BM_POWER_MAX_ACPF_BUSES ||
        desc->n_branches == 0u || desc->n_branches > BM_POWER_MAX_BRANCHES ||
        desc->nnz < desc->n_buses ||
        desc->nnz > desc->n_buses + 2u * desc->n_branches ||
        desc->n_scenarios == 0u || desc->n_scenarios > BM_POWER_MAX_SCENARIOS ||
        desc->max_iters == 0u || desc->max_iters > BM_POWER_MAX_ACPF_ITERS) {
        return BM_ERR_RANGE;
    }
    if (desc->tol <= 0.0f || desc->min_v <= 0.0f ||
        desc->max_v <= desc->min_v) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_power_cont_desc_check(const bm_power_cont_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->island_tol)) return BM_ERR_NONFINITE;
    if (desc->n_buses < 2u || desc->n_buses > BM_POWER_MAX_BUSES ||
        desc->n_branches == 0u || desc->n_branches > BM_POWER_MAX_BRANCHES ||
        desc->n_outages == 0u || desc->n_outages > desc->n_branches ||
        desc->n_scenarios == 0u || desc->n_scenarios > BM_POWER_MAX_SCENARIOS ||
        desc->slack_bus >= desc->n_buses) {
        return BM_ERR_RANGE;
    }
    if (desc->island_tol <= 0.0f || desc->island_tol >= 0.5f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_power_dcopf_desc_check(const bm_power_dcopf_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->tol) || !isfinite(desc->rho) ||
        !isfinite(desc->alpha)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->n_buses < 2u || desc->n_buses > BM_POWER_MAX_DCOPF_BUSES ||
        desc->n_branches == 0u ||
        desc->n_branches > BM_POWER_MAX_DCOPF_BRANCHES ||
        desc->n_gens == 0u || desc->n_gens > BM_POWER_MAX_DCOPF_GENS ||
        desc->n_scenarios == 0u || desc->n_scenarios > BM_POWER_MAX_SCENARIOS ||
        desc->slack_bus >= desc->n_buses || desc->max_iters == 0u ||
        desc->max_iters > BM_POWER_MAX_DCOPF_ITERS) {
        return BM_ERR_RANGE;
    }
    if (desc->tol <= 0.0f || desc->rho < 0.0f || desc->alpha < 0.0f ||
        desc->alpha >= 2.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_power_swing_desc_check(const bm_power_swing_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->dt)) return BM_ERR_NONFINITE;
    if (desc->integ != BM_POWER_INTEG_RK4 &&
        desc->integ != BM_POWER_INTEG_VERLET) {
        return BM_ERR_ARG;
    }
    if (desc->n_gens == 0u || desc->n_gens > BM_POWER_MAX_GENS ||
        desc->n_scenarios == 0u || desc->n_scenarios > BM_POWER_MAX_SCENARIOS ||
        desc->n_steps == 0u || desc->n_steps > BM_POWER_MAX_SWING_STEPS ||
        desc->n_y_banks == 0u || desc->n_y_banks > BM_POWER_MAX_SWING_BANKS) {
        return BM_ERR_RANGE;
    }
    if (desc->dt <= 0.0f) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_power_sc_desc_check(const bm_power_sc_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->v_sag_thresh)) return BM_ERR_NONFINITE;
    if (desc->fault_type != BM_POWER_FAULT_3PH &&
        desc->fault_type != BM_POWER_FAULT_SLG &&
        desc->fault_type != BM_POWER_FAULT_BOTH) {
        return BM_ERR_ARG;
    }
    if (desc->n_buses == 0u || desc->n_buses > BM_POWER_MAX_SC_BUSES) {
        return BM_ERR_RANGE;
    }
    if (desc->v_sag_thresh < 0.0f) return BM_ERR_RANGE;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Topology & Matrix Helpers
// ---------------------------------------------------------------------------

static int cmp_u32(const void *a, const void *b)
{
    const uint32_t x = *(const uint32_t *)a;
    const uint32_t y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

bm_status bm_power_ybus_pattern(uint32_t n_buses, uint32_t n_branches,
                                const bm_power_branch *branches,
                                uint32_t *row_ptr_out, uint32_t *col_idx_out,
                                uint32_t col_idx_cap, uint32_t *nnz_out)
{
    if (branches == NULL || row_ptr_out == NULL || nnz_out == NULL) {
        return BM_ERR_ARG;
    }
    if (n_buses == 0u || n_buses > BM_POWER_MAX_BUSES || n_branches == 0u ||
        n_branches > BM_POWER_MAX_BRANCHES) {
        return BM_ERR_RANGE;
    }
    uint32_t *deg = (uint32_t *)calloc(n_buses, sizeof(uint32_t));
    if (deg == NULL) return BM_ERR_MEMORY;
    for (uint32_t i = 0u; i < n_buses; i++) deg[i] = 1u; // diagonal
    for (uint32_t e = 0u; e < n_branches; e++) {
        const uint32_t f = branches[e].from_bus;
        const uint32_t t = branches[e].to_bus;
        if (f >= n_buses || t >= n_buses || f == t) {
            free(deg);
            return BM_ERR_RANGE;
        }
        deg[f]++;
        deg[t]++;
    }
    uint64_t raw_tot = 0ull;
    uint32_t *off = (uint32_t *)malloc((size_t)(n_buses + 1u) * sizeof(uint32_t));
    if (off == NULL) {
        free(deg);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < n_buses; i++) {
        off[i] = (uint32_t)raw_tot;
        raw_tot += deg[i];
    }
    off[n_buses] = (uint32_t)raw_tot;
    uint32_t *raw = (uint32_t *)malloc((size_t)raw_tot * sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc((size_t)n_buses * sizeof(uint32_t));
    if (raw == NULL || cur == NULL) {
        free(deg);
        free(off);
        free(raw);
        free(cur);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < n_buses; i++) {
        cur[i] = off[i];
        raw[cur[i]++] = i;
    }
    for (uint32_t e = 0u; e < n_branches; e++) {
        const uint32_t f = branches[e].from_bus;
        const uint32_t t = branches[e].to_bus;
        raw[cur[f]++] = t;
        raw[cur[t]++] = f;
    }
    uint32_t nnz = 0u;
    row_ptr_out[0] = 0u;
    for (uint32_t i = 0u; i < n_buses; i++) {
        const uint32_t lo = off[i], hi = off[i + 1u];
        qsort(raw + lo, (size_t)(hi - lo), sizeof(uint32_t), cmp_u32);
        uint32_t uniq = 0u;
        for (uint32_t p = lo; p < hi; p++) {
            if (p == lo || raw[p] != raw[p - 1u]) {
                raw[lo + uniq] = raw[p];
                uniq++;
            }
        }
        nnz += uniq;
        row_ptr_out[i + 1u] = nnz;
    }
    *nnz_out = nnz;
    if (col_idx_out != NULL) {
        if (col_idx_cap < nnz) {
            free(deg);
            free(off);
            free(raw);
            free(cur);
            return BM_ERR_RANGE;
        }
        for (uint32_t i = 0u; i < n_buses; i++) {
            const uint32_t cnt = row_ptr_out[i + 1u] - row_ptr_out[i];
            memcpy(col_idx_out + row_ptr_out[i], raw + off[i],
                   (size_t)cnt * sizeof(uint32_t));
        }
    }
    free(deg);
    free(off);
    free(raw);
    free(cur);
    return BM_OK;
}

bm_status bm_power_build_dc_xbus_f32(uint32_t n_buses, uint32_t n_branches,
                                     const uint32_t *br_from,
                                     const uint32_t *br_to,
                                     const float *br_b, uint32_t slack_bus,
                                     float *x_bus_out)
{
    if (br_from == NULL || br_to == NULL || br_b == NULL ||
        x_bus_out == NULL) {
        return BM_ERR_ARG;
    }
    if (n_buses < 2u || n_buses > BM_POWER_MAX_SC_BUSES || n_branches == 0u ||
        n_branches > BM_POWER_MAX_BRANCHES || slack_bus >= n_buses) {
        return BM_ERR_RANGE;
    }
    bm_status v_err = BM_OK;
    for (uint32_t e = 0u; e < n_branches; e++) {
        if (!isfinite(br_b[e])) {
            v_err = merge_err(v_err, BM_ERR_NONFINITE);
        } else if (br_b[e] == 0.0f) {
            v_err = merge_err(v_err, BM_ERR_RANGE);
        }
        if (br_from[e] >= n_buses || br_to[e] >= n_buses ||
            br_from[e] == br_to[e]) {
            v_err = merge_err(v_err, BM_ERR_RANGE);
        }
    }
    if (v_err != BM_OK) return v_err;

    const uint32_t nr = n_buses - 1u;
    const size_t nr2 = (size_t)nr * nr;
    double *bb = (double *)calloc(nr2, sizeof(double));
    float *xred = (float *)malloc(nr2 * sizeof(float));
    if (bb == NULL || xred == NULL) {
        free(bb);
        free(xred);
        return BM_ERR_MEMORY;
    }
    for (uint32_t e = 0u; e < n_branches; e++) {
        const uint32_t f = br_from[e], t = br_to[e];
        const double b = (double)br_b[e];
        const int rf = f == slack_bus ? -1 : (int)(f > slack_bus ? f - 1u : f);
        const int rt = t == slack_bus ? -1 : (int)(t > slack_bus ? t - 1u : t);
        if (rf >= 0) bb[(size_t)rf * nr + (size_t)rf] += b;
        if (rt >= 0) bb[(size_t)rt * nr + (size_t)rt] += b;
        if (rf >= 0 && rt >= 0) {
            bb[(size_t)rf * nr + (size_t)rt] -= b;
            bb[(size_t)rt * nr + (size_t)rf] -= b;
        }
    }
    const int inv_ok = dense_invert_f64_to_f32(bb, nr, xred);
    free(bb);
    if (inv_ok == -2) {
        free(xred);
        return BM_ERR_MEMORY;
    }
    if (inv_ok == -1) {
        free(xred);
        return BM_ERR_NONFINITE;
    }
    if (inv_ok == 0) {
        free(xred);
        return BM_ERR_RANGE;
    }
    memset(x_bus_out, 0, (size_t)n_buses * n_buses * sizeof(float));
    for (uint32_t i = 0u; i < nr; i++) {
        const uint32_t bi = i >= slack_bus ? i + 1u : i;
        for (uint32_t j = 0u; j < nr; j++) {
            const uint32_t bj = j >= slack_bus ? j + 1u : j;
            const float v =
                0.5f * (xred[(size_t)i * nr + j] + xred[(size_t)j * nr + i]);
            x_bus_out[(size_t)bi * n_buses + bj] = v;
        }
    }
    free(xred);
    return BM_OK;
}

bm_status bm_power_build_zbus_f32(uint32_t n_buses, const float *y_re,
                                  const float *y_im, float *z_re_out,
                                  float *z_im_out)
{
    if (y_re == NULL || y_im == NULL || z_re_out == NULL || z_im_out == NULL) {
        return BM_ERR_ARG;
    }
    if (n_buses == 0u || n_buses > BM_POWER_MAX_SC_BUSES) return BM_ERR_RANGE;
    const size_t nn = (size_t)n_buses * n_buses;
    for (size_t i = 0u; i < nn; i++) {
        if (!isfinite(y_re[i]) || !isfinite(y_im[i])) return BM_ERR_NONFINITE;
    }
    double *ar = (double *)malloc(nn * sizeof(double));
    double *ai = (double *)malloc(nn * sizeof(double));
    double *ir = (double *)calloc(nn, sizeof(double));
    double *ii = (double *)calloc(nn, sizeof(double));
    if (ar == NULL || ai == NULL || ir == NULL || ii == NULL) {
        free(ar); free(ai); free(ir); free(ii);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < nn; i++) {
        ar[i] = (double)y_re[i];
        ai[i] = (double)y_im[i];
    }
    for (uint32_t i = 0u; i < n_buses; i++) ir[(size_t)i * n_buses + i] = 1.0;

    for (uint32_t k = 0u; k < n_buses; k++) {
        uint32_t pr = k;
        double pabs = hypot(ar[(size_t)k * n_buses + k],
                            ai[(size_t)k * n_buses + k]);
        for (uint32_t i = k + 1u; i < n_buses; i++) {
            const double v = hypot(ar[(size_t)i * n_buses + k],
                                   ai[(size_t)i * n_buses + k]);
            if (v > pabs) {
                pabs = v;
                pr = i;
            }
        }
        if (!isfinite(pabs) || pabs == 0.0) {
            free(ar); free(ai); free(ir); free(ii);
            return BM_ERR_RANGE;
        }
        if (pr != k) {
            const size_t rk = (size_t)k * n_buses, rp = (size_t)pr * n_buses;
            for (uint32_t j = 0u; j < n_buses; j++) {
                double t;
                t = ar[rk + j]; ar[rk + j] = ar[rp + j]; ar[rp + j] = t;
                t = ai[rk + j]; ai[rk + j] = ai[rp + j]; ai[rp + j] = t;
                t = ir[rk + j]; ir[rk + j] = ir[rp + j]; ir[rp + j] = t;
                t = ii[rk + j]; ii[rk + j] = ii[rp + j]; ii[rp + j] = t;
            }
        }
        const size_t rk = (size_t)k * n_buses;
        const double pr_v = ar[rk + k], pi_v = ai[rk + k];
        const double m = fmax(fabs(pr_v), fabs(pi_v));
        const double sr = pr_v / m, si = pi_v / m;
        const double den = sr * sr + si * si;
        for (uint32_t j = k; j < n_buses; j++) {
            const double xr = ar[rk + j] / m, xi = ai[rk + j] / m;
            ar[rk + j] = (xr * sr + xi * si) / den;
            ai[rk + j] = (xi * sr - xr * si) / den;
        }
        for (uint32_t j = 0u; j < n_buses; j++) {
            const double xr = ir[rk + j] / m, xi = ii[rk + j] / m;
            ir[rk + j] = (xr * sr + xi * si) / den;
            ii[rk + j] = (xi * sr - xr * si) / den;
        }
        for (uint32_t i = 0u; i < n_buses; i++) {
            if (i == k) continue;
            const size_t ri = (size_t)i * n_buses;
            const double fr = ar[ri + k], fi = ai[ri + k];
            if (fr == 0.0 && fi == 0.0) continue;
            ar[ri + k] = 0.0;
            ai[ri + k] = 0.0;
            for (uint32_t j = k + 1u; j < n_buses; j++) {
                const double kr = ar[rk + j], ki = ai[rk + j];
                ar[ri + j] -= (fr * kr - fi * ki);
                ai[ri + j] -= (fr * ki + fi * kr);
            }
            for (uint32_t j = 0u; j < n_buses; j++) {
                const double kr = ir[rk + j], ki = ii[rk + j];
                ir[ri + j] -= (fr * kr - fi * ki);
                ii[ri + j] -= (fr * ki + fi * kr);
            }
        }
    }
    // Store in fault-bus-major layout: z[k * N + i] = Z_{ik}.
    bm_status st = BM_OK;
    for (uint32_t i = 0u; i < n_buses; i++) {
        for (uint32_t k = 0u; k < n_buses; k++) {
            const float zr = (float)ir[(size_t)i * n_buses + k];
            const float zi = (float)ii[(size_t)i * n_buses + k];
            z_re_out[(size_t)k * n_buses + i] = zr;
            z_im_out[(size_t)k * n_buses + i] = zi;
            if (!isfinite(zr) || !isfinite(zi)) st = BM_ERR_NONFINITE;
        }
    }
    free(ar); free(ai); free(ir); free(ii);
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 1: Sparse CSR Y_bus Assembly & Batched Kirchhoff Power-Mismatch
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_power_validate_csr_ybus(
    uint32_t n_buses, uint32_t n_branches, uint32_t nnz,
    const bm_power_branch *branches, const float *bus_gs, const float *bus_bs,
    const uint32_t *bus_type, const uint32_t *row_ptr, const uint32_t *col_idx,
    int require_slack)
{
    bm_status err = BM_OK;
    for (uint32_t e = 0u; e < n_branches; e++) {
        const bm_power_branch br = branches[e];
        if (!isfinite(br.r) || !isfinite(br.x) || !isfinite(br.b_sh) ||
            !isfinite(br.tap) || !isfinite(br.shift) || !isfinite(br.f_max)) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else {
            if (br.from_bus >= n_buses || br.to_bus >= n_buses ||
                br.from_bus == br.to_bus || (br.r == 0.0f && br.x == 0.0f) ||
                br.tap <= 0.0f || br.f_max < 0.0f) {
                err = merge_err(err, BM_ERR_RANGE);
            }
        }
    }
    if (bus_gs != NULL) {
        for (uint32_t i = 0u; i < n_buses; i++) {
            if (!isfinite(bus_gs[i])) err = merge_err(err, BM_ERR_NONFINITE);
        }
    }
    if (bus_bs != NULL) {
        for (uint32_t i = 0u; i < n_buses; i++) {
            if (!isfinite(bus_bs[i])) err = merge_err(err, BM_ERR_NONFINITE);
        }
    }
    uint32_t slack_cnt = 0u;
    for (uint32_t i = 0u; i < n_buses; i++) {
        if (bus_type[i] > BM_POWER_BUS_SLACK) {
            err = merge_err(err, BM_ERR_RANGE);
        } else if (bus_type[i] == BM_POWER_BUS_SLACK) {
            slack_cnt++;
        }
    }
    if (require_slack && slack_cnt == 0u) err = merge_err(err, BM_ERR_RANGE);

    if (row_ptr[0] != 0u || row_ptr[n_buses] != nnz) {
        err = merge_err(err, BM_ERR_RANGE);
        return err;
    }
    int csr_ok = 1;
    for (uint32_t i = 0u; i < n_buses; i++) {
        const uint32_t lo = row_ptr[i], hi = row_ptr[i + 1u];
        if (hi <= lo || hi > nnz) {
            err = merge_err(err, BM_ERR_RANGE);
            csr_ok = 0;
            break;
        }
        int has_diag = 0;
        for (uint32_t p = lo; p < hi; p++) {
            const uint32_t c = col_idx[p];
            if (c >= n_buses || (p > lo && c <= col_idx[p - 1u])) {
                err = merge_err(err, BM_ERR_RANGE);
                csr_ok = 0;
                break;
            }
            if (c == i) has_diag = 1;
        }
        if (!csr_ok) break;
        if (!has_diag) {
            err = merge_err(err, BM_ERR_RANGE);
            csr_ok = 0;
            break;
        }
    }
    if (csr_ok) {
        for (uint32_t e = 0u; e < n_branches; e++) {
            const uint32_t f = branches[e].from_bus;
            const uint32_t t = branches[e].to_bus;
            if (f < n_buses && t < n_buses && f != t) {
                if (csr_find(col_idx, row_ptr[f], row_ptr[f + 1u], t) < 0 ||
                    csr_find(col_idx, row_ptr[t], row_ptr[t + 1u], f) < 0) {
                    err = merge_err(err, BM_ERR_RANGE);
                }
            }
        }
    }
    return err;
}

HIDDEN bm_status bm_power_assemble_ybus_cpu(
    uint32_t n_buses, uint32_t n_branches, uint32_t nnz,
    const bm_power_branch *branches, const float *bus_gs, const float *bus_bs,
    const uint32_t *row_ptr, const uint32_t *col_idx, float *yg, float *yb)
{
    memset(yg, 0, (size_t)nnz * sizeof(float));
    memset(yb, 0, (size_t)nnz * sizeof(float));
    for (uint32_t i = 0u; i < n_buses; i++) {
        const int32_t dp = csr_find(col_idx, row_ptr[i], row_ptr[i + 1u], i);
        if (dp < 0) return BM_ERR_RANGE;
        if (bus_gs != NULL) yg[dp] += bus_gs[i];
        if (bus_bs != NULL) yb[dp] += bus_bs[i];
    }
    bm_status err = BM_OK;
    for (uint32_t e = 0u; e < n_branches; e++) {
        const bm_power_branch br = branches[e];
        float g = 0.0f, b = 0.0f;
        const int ok = branch_admit_f32(br.r, br.x, &g, &b);
        if (ok < 0) {
            err = merge_err(err, BM_ERR_NONFINITE);
            continue;
        }
        if (ok == 0) {
            err = merge_err(err, BM_ERR_RANGE);
            continue;
        }
        const float b_half = 0.5f * br.b_sh;
        const float ytt_g = g;
        const float ytt_b = b + b_half;
        const float a = br.tap;
        const float yff_g = (ytt_g / a) / a;
        const float yff_b = (ytt_b / a) / a;
        const float cp = cosf(br.shift);
        const float sp = sinf(br.shift);
        const float yft_g = -(g * cp - b * sp) / a;
        const float yft_b = -(g * sp + b * cp) / a;
        const float ytf_g = -(g * cp + b * sp) / a;
        const float ytf_b = -(b * cp - g * sp) / a;
        if (!isfinite(yff_g) || !isfinite(yff_b) || !isfinite(ytt_g) ||
            !isfinite(ytt_b) || !isfinite(yft_g) || !isfinite(yft_b) ||
            !isfinite(ytf_g) || !isfinite(ytf_b)) {
            err = merge_err(err, BM_ERR_NONFINITE);
            continue;
        }
        const uint32_t f = br.from_bus, t = br.to_bus;
        const int32_t pff = csr_find(col_idx, row_ptr[f], row_ptr[f + 1u], f);
        const int32_t pft = csr_find(col_idx, row_ptr[f], row_ptr[f + 1u], t);
        const int32_t ptf = csr_find(col_idx, row_ptr[t], row_ptr[t + 1u], f);
        const int32_t ptt = csr_find(col_idx, row_ptr[t], row_ptr[t + 1u], t);
        if (pff < 0 || pft < 0 || ptf < 0 || ptt < 0) return BM_ERR_RANGE;
        yg[pff] += yff_g;
        yb[pff] += yff_b;
        yg[pft] += yft_g;
        yb[pft] += yft_b;
        yg[ptf] += ytf_g;
        yb[ptf] += ytf_b;
        yg[ptt] += ytt_g;
        yb[ptt] += ytt_b;
    }
    for (uint32_t p = 0u; p < nnz; p++) {
        if (!isfinite(yg[p]) || !isfinite(yb[p])) {
            err = merge_err(err, BM_ERR_NONFINITE);
        }
    }
    return err;
}

HIDDEN bm_status bm_power_validate_ybus_topo(
    const bm_power_ybus_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx)
{
    return bm_power_validate_csr_ybus(desc->n_buses, desc->n_branches,
                                      desc->nnz, branches, bus_gs, bus_bs,
                                      bus_type, row_ptr, col_idx, 0);
}

HIDDEN bm_status bm_power_scan_ybus_nonfin(
    const bm_power_ybus_desc *desc, const float *v_mag, const float *v_ang,
    const float *p_spec, const float *q_spec, uint32_t threads)
{
    const float *ptrs[4] = {v_mag, v_ang, p_spec, q_spec};
    return scan_arrays_nonfin_parallel(
        ptrs, 4u, (size_t)desc->n_scenarios * desc->n_buses, threads);
}

HIDDEN bm_status bm_power_validate_ybus(
    const bm_power_ybus_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *v_mag,
    const float *v_ang, const float *p_spec, const float *q_spec)
{
    bm_status err = bm_power_validate_csr_ybus(
        desc->n_buses, desc->n_branches, desc->nnz, branches, bus_gs, bus_bs,
        bus_type, row_ptr, col_idx, 0);
    const size_t total = (size_t)desc->n_scenarios * desc->n_buses;
    for (size_t i = 0u; i < total; i++) {
        const float vm = v_mag[i], va = v_ang[i], ps = p_spec[i], qs = q_spec[i];
        if (!isfinite(vm) || !isfinite(va) || !isfinite(ps) || !isfinite(qs)) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else if (vm < 0.0f) {
            err = merge_err(err, BM_ERR_RANGE);
        }
    }
    return err;
}

typedef struct ybus_range_ctx {
    uint32_t n_buses;
    uint32_t s_lo;
    uint32_t s_hi;
    const uint32_t *bus_type;
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const float *yg;
    const float *yb;
    const float *v_mag;
    const float *v_ang;
    const float *p_spec;
    const float *q_spec;
    float *p_calc;
    float *q_calc;
    float *dp;
    float *dq;
    float *max_mis;
    _Atomic int err;
} ybus_range_ctx;

static inline bm_status polar_to_rect_val_f32(const float *v_mag,
                                              const float *v_ang,
                                              const float *p_spec,
                                              const float *q_spec, float *vr,
                                              float *vi, uint32_t n)
{
    bm_status err = BM_OK;
    const float32x4_t lim = vdupq_n_f32(8192.0f);
    const float32x4_t inf_v = vdupq_n_f32(INFINITY);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    uint32x4_t fin_ok = vdupq_n_u32(0xFFFFFFFFu);
    uint32x4_t rng_ok = vdupq_n_u32(0xFFFFFFFFu);
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t vm = vld1q_f32(v_mag + i);
        const float32x4_t va = vld1q_f32(v_ang + i);
        const float32x4_t vp = vld1q_f32(p_spec + i);
        const float32x4_t vq = vld1q_f32(q_spec + i);
        fin_ok = vandq_u32(fin_ok, vcltq_f32(vabsq_f32(vm), inf_v));
        fin_ok = vandq_u32(fin_ok, vcltq_f32(vabsq_f32(va), inf_v));
        fin_ok = vandq_u32(fin_ok, vcltq_f32(vabsq_f32(vp), inf_v));
        fin_ok = vandq_u32(fin_ok, vcltq_f32(vabsq_f32(vq), inf_v));
        rng_ok = vandq_u32(rng_ok, vcgeq_f32(vm, zero));
        const uint32x4_t ok = vcleq_f32(vabsq_f32(va), lim);
        if (vminvq_u32(ok) != 0u) {
            float32x4_t sv, cv;
            neon_sincos_f32(va, &sv, &cv);
            vst1q_f32(vr + i, vmulq_f32(vm, cv));
            vst1q_f32(vi + i, vmulq_f32(vm, sv));
        } else {
            for (uint32_t k = 0u; k < 4u; k++) {
                vr[i + k] = v_mag[i + k] * cosf(v_ang[i + k]);
                vi[i + k] = v_mag[i + k] * sinf(v_ang[i + k]);
            }
        }
    }
    if (vminvq_u32(fin_ok) == 0u) err = merge_err(err, BM_ERR_NONFINITE);
    else if (vminvq_u32(rng_ok) == 0u) err = merge_err(err, BM_ERR_RANGE);
    for (; i < n; i++) {
        const float vm = v_mag[i], va = v_ang[i];
        const float ps = p_spec[i], qs = q_spec[i];
        if (!isfinite(vm) || !isfinite(va) || !isfinite(ps) || !isfinite(qs)) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else if (vm < 0.0f) {
            err = merge_err(err, BM_ERR_RANGE);
        }
        vr[i] = vm * cosf(va);
        vi[i] = vm * sinf(va);
    }
    return err;
}

static void ybus_range_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    ybus_range_ctx *c = (ybus_range_ctx *)arg;
    const uint32_t total = c->s_hi - c->s_lo;
    const uint32_t a = c->s_lo + (uint32_t)(((uint64_t)total * idx) / chunks);
    const uint32_t b =
        c->s_lo + (uint32_t)(((uint64_t)total * (idx + 1u)) / chunks);
    if (a >= b) return;
    const uint32_t n = c->n_buses;
    float *buf = (float *)pwr_tls_get((size_t)n * 2u * sizeof(float));
    if (buf == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    float *vr = buf;
    float *vi = buf + n;
    bm_status lerr = BM_OK;

    for (uint32_t s = a; s < b; s++) {
        const size_t base = (size_t)s * n;
        const float *vm = c->v_mag + base;
        const float *va = c->v_ang + base;
        const float *ps = c->p_spec + base;
        const float *qs = c->q_spec + base;
        float *pc = c->p_calc + base;
        float *qc = c->q_calc + base;
        float *dpo = c->dp + base;
        float *dqo = c->dq + base;

        const bm_status verr =
            polar_to_rect_val_f32(vm, va, ps, qs, vr, vi, n);
        if (verr != BM_OK) {
            lerr = merge_err(lerr, verr);
            continue;
        }
        float smax = 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            const uint32_t p0 = c->row_ptr[i], p1 = c->row_ptr[i + 1u];
            float ir = 0.0f, ii = 0.0f;
            for (uint32_t p = p0; p < p1; p++) {
                const uint32_t j = c->col_idx[p];
                const float g = c->yg[p], bv = c->yb[p];
                const float vrj = vr[j], vij = vi[j];
                ir += g * vrj - bv * vij;
                ii += g * vij + bv * vrj;
            }
            const float vri = vr[i], vii = vi[i];
            const float pi = vri * ir + vii * ii;
            const float qi = vii * ir - vri * ii;
            pc[i] = pi;
            qc[i] = qi;
            const uint32_t bt = c->bus_type[i];
            const float dpv = (bt == BM_POWER_BUS_SLACK) ? 0.0f : (ps[i] - pi);
            const float dqv = (bt == BM_POWER_BUS_PQ) ? (qs[i] - qi) : 0.0f;
            dpo[i] = dpv;
            dqo[i] = dqv;
            if (!isfinite(pi) || !isfinite(qi) || !isfinite(dpv) ||
                !isfinite(dqv)) {
                lerr = merge_err(lerr, BM_ERR_NONFINITE);
            } else {
                const float m = fmaxf(fabsf(dpv), fabsf(dqv));
                if (m > smax) smax = m;
            }
        }
        c->max_mis[s] = smax;
    }
    if (lerr != BM_OK) atomic_record_err(&c->err, lerr);
}

HIDDEN bm_status bm_power_cpu_ybus_range(
    uint32_t n_buses, uint32_t s_lo, uint32_t s_hi, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *yg,
    const float *yb, const float *v_mag, const float *v_ang,
    const float *p_spec, const float *q_spec, float *p_calc, float *q_calc,
    float *dp, float *dq, float *max_mis, uint32_t threads)
{
    if (s_lo >= s_hi) return BM_OK;
    ybus_range_ctx ctx = {n_buses, s_lo,   s_hi,   bus_type, row_ptr, col_idx,
                          yg,      yb,     v_mag,  v_ang,    p_spec,  q_spec,
                          p_calc,  q_calc, dp,     dq,       max_mis, 0};
    const uint32_t span = s_hi - s_lo;
    uint32_t chunks = threads;
    if (span >= threads * 4u) chunks = threads * 4u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > span) chunks = span;
    if (threads <= 1u || chunks <= 1u) {
        ybus_range_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(ybus_range_worker, &ctx, threads, chunks);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_power_ybus_mismatch_f32(
    const bm_power_ybus_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *v_mag,
    const float *v_ang, const float *p_spec, const float *q_spec,
    float *y_g_out, float *y_b_out, float *p_calc_out, float *q_calc_out,
    float *dp_out, float *dq_out, float *max_mis_out,
    const bm_power_params *params, bm_power_info *info)
{
    bm_status st = bm_power_ybus_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    if (branches == NULL || bus_type == NULL || row_ptr == NULL ||
        col_idx == NULL || v_mag == NULL || v_ang == NULL || p_spec == NULL ||
        q_spec == NULL || p_calc_out == NULL || q_calc_out == NULL ||
        dp_out == NULL || dq_out == NULL || max_mis_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nb = desc->n_buses;
    const size_t bn = (size_t)desc->n_scenarios * nb;
    const pwr_ptr_range outs[] = {
        {y_g_out, y_g_out ? (size_t)desc->nnz * sizeof(float) : 0u},
        {y_b_out, y_b_out ? (size_t)desc->nnz * sizeof(float) : 0u},
        {p_calc_out, bn * sizeof(float)},
        {q_calc_out, bn * sizeof(float)},
        {dp_out, bn * sizeof(float)},
        {dq_out, bn * sizeof(float)},
        {max_mis_out, (size_t)desc->n_scenarios * sizeof(float)},
    };
    const pwr_ptr_range ins[] = {
        {branches, (size_t)desc->n_branches * sizeof(bm_power_branch)},
        {bus_gs, bus_gs ? nb * sizeof(float) : 0u},
        {bus_bs, bus_bs ? nb * sizeof(float) : 0u},
        {bus_type, nb * sizeof(uint32_t)},
        {row_ptr, (nb + 1u) * sizeof(uint32_t)},
        {col_idx, (size_t)desc->nnz * sizeof(uint32_t)},
        {v_mag, bn * sizeof(float)},
        {v_ang, bn * sizeof(float)},
        {p_spec, bn * sizeof(float)},
        {q_spec, bn * sizeof(float)},
    };
    if (check_ptr_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                           sizeof ins / sizeof ins[0])) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = resolve_threads(params, (uint64_t)bn * 32ull);
    st = bm_power_validate_ybus_topo(desc, branches, bus_gs, bus_bs, bus_type,
                                     row_ptr, col_idx);
    if (st != BM_OK) {
        if (st == BM_ERR_RANGE) {
            st = merge_err(st, bm_power_scan_ybus_nonfin(
                                   desc, v_mag, v_ang, p_spec, q_spec,
                                   threads));
        }
        return st;
    }

    float *yg_tmp = NULL, *yb_tmp = NULL;
    float *yg = y_g_out;
    float *yb = y_b_out;
    if (yg == NULL) {
        yg_tmp = (float *)malloc((size_t)desc->nnz * sizeof(float));
        yg = yg_tmp;
    }
    if (yb == NULL) {
        yb_tmp = (float *)malloc((size_t)desc->nnz * sizeof(float));
        yb = yb_tmp;
    }
    if (yg == NULL || yb == NULL) {
        free(yg_tmp);
        free(yb_tmp);
        return BM_ERR_MEMORY;
    }
    st = bm_power_assemble_ybus_cpu(desc->n_buses, desc->n_branches, desc->nnz,
                                    branches, bus_gs, bus_bs, row_ptr, col_idx,
                                    yg, yb);
    if (st != BM_OK) {
        free(yg_tmp);
        free(yb_tmp);
        if (st == BM_ERR_RANGE) {
            st = merge_err(st, bm_power_scan_ybus_nonfin(
                                   desc, v_mag, v_ang, p_spec, q_spec,
                                   threads));
        }
        return st;
    }
    st = bm_power_cpu_ybus_range(desc->n_buses, 0u, desc->n_scenarios, bus_type,
                                 row_ptr, col_idx, yg, yb, v_mag, v_ang, p_spec,
                                 q_spec, p_calc_out, q_calc_out, dp_out, dq_out,
                                 max_mis_out, threads);
    free(yg_tmp);
    free(yb_tmp);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->n_scenarios;
        pair_stats_f32(dp_out, dq_out, bn, &info->output_rms,
                       &info->output_peak);
        double mm = 0.0;
        for (uint32_t s = 0u; s < desc->n_scenarios; s++) {
            if ((double)max_mis_out[s] > mm) mm = (double)max_mis_out[s];
        }
        info->max_mismatch = mm;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Polar Newton-Raphson & Stott-Alsac Fast-Decoupled (XB/BX) AC PF
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_power_validate_acpf(
    const bm_power_acpf_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *v_mag_init,
    const float *v_ang_init, const float *p_spec, const float *q_spec,
    const float *q_min, const float *q_max)
{
    bm_status err = bm_power_validate_csr_ybus(
        desc->n_buses, desc->n_branches, desc->nnz, branches, bus_gs, bus_bs,
        bus_type, row_ptr, col_idx, 1);
    const size_t total = (size_t)desc->n_scenarios * desc->n_buses;
    const float32x4_t v_inf = vdupq_n_f32(INFINITY);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    uint32x4_t fin_ok = vdupq_n_u32(0xFFFFFFFFu);
    uint32x4_t pos_ok = vdupq_n_u32(0xFFFFFFFFu);
    size_t i = 0u;
    for (; i + 4u <= total; i += 4u) {
        const float32x4_t vm = vld1q_f32(v_mag_init + i);
        const float32x4_t va = vld1q_f32(v_ang_init + i);
        const float32x4_t ps = vld1q_f32(p_spec + i);
        const float32x4_t qs = vld1q_f32(q_spec + i);
        fin_ok = vandq_u32(fin_ok, vcltq_f32(vabsq_f32(vm), v_inf));
        fin_ok = vandq_u32(fin_ok, vcltq_f32(vabsq_f32(va), v_inf));
        fin_ok = vandq_u32(fin_ok, vcltq_f32(vabsq_f32(ps), v_inf));
        fin_ok = vandq_u32(fin_ok, vcltq_f32(vabsq_f32(qs), v_inf));
        pos_ok = vandq_u32(pos_ok, vcgtq_f32(vm, v_zero));
    }
    if (vminvq_u32(fin_ok) == 0u) err = merge_err(err, BM_ERR_NONFINITE);
    else if (vminvq_u32(pos_ok) == 0u) err = merge_err(err, BM_ERR_RANGE);
    for (; i < total; i++) {
        const float vm = v_mag_init[i], va = v_ang_init[i];
        const float ps = p_spec[i], qs = q_spec[i];
        if (!isfinite(vm) || !isfinite(va) || !isfinite(ps) || !isfinite(qs)) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else if (vm <= 0.0f) {
            err = merge_err(err, BM_ERR_RANGE);
        }
    }
    if ((desc->flags & BM_POWER_ACPF_ENFORCE_QLIM) != 0u) {
        for (uint32_t b = 0u; b < desc->n_buses; b++) {
            if (!isfinite(q_min[b]) || !isfinite(q_max[b])) {
                err = merge_err(err, BM_ERR_NONFINITE);
            } else if (q_min[b] > q_max[b]) {
                err = merge_err(err, BM_ERR_RANGE);
            }
        }
    }
    return err;
}

// Host-side NEON fast-decoupled prep for shared-memory GPU execution:
// validates O(N+M+nnz) topology, assembles Y_bus, builds B'/B'', and
// Cholesky-inverts both into caller's shared buffers (~30 us for 118 buses,
// zero thread wakeup!). Per-scenario vm0/va0/ps/qs validation is fused into
// k_fdlf_tg4_solve / k_fdlf_tg_solve with strict NONFINITE > RANGE priority.
HIDDEN bm_status bm_power_acpf_prep_host(
    const bm_power_acpf_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *v_mag_init,
    const float *v_ang_init, const float *p_spec, const float *q_spec,
    int do_val, float *yg_out, float *yb_out, uint32_t *p_map_out,
    uint32_t *q_map_out, uint32_t *meta_out, float *bp_inv_out,
    float *bpp_inv_out)
{
    if (do_val) {
        bm_status vst = bm_power_validate_csr_ybus(
            desc->n_buses, desc->n_branches, desc->nnz, branches, bus_gs,
            bus_bs, bus_type, row_ptr, col_idx, 1);
        if (vst != BM_OK) {
            if (vst == BM_ERR_RANGE) {
                const float *ptrs[4] = {v_mag_init, v_ang_init, p_spec, q_spec};
                const size_t bn = (size_t)desc->n_scenarios * desc->n_buses;
                const uint32_t nt = resolve_threads(NULL, (uint64_t)bn * 8ull);
                vst = merge_err(vst, scan_arrays_nonfin_parallel(ptrs, 4u, bn, nt));
            }
            return vst;
        }
    }
    bm_status ast = bm_power_assemble_ybus_cpu(
        desc->n_buses, desc->n_branches, desc->nnz, branches, bus_gs, bus_bs,
        row_ptr, col_idx, yg_out, yb_out);
    if (ast != BM_OK) {
        if (do_val && ast == BM_ERR_RANGE) {
            const float *ptrs[4] = {v_mag_init, v_ang_init, p_spec, q_spec};
            const size_t bn = (size_t)desc->n_scenarios * desc->n_buses;
            const uint32_t nt = resolve_threads(NULL, (uint64_t)bn * 8ull);
            ast = merge_err(ast, scan_arrays_nonfin_parallel(ptrs, 4u, bn, nt));
        }
        return ast;
    }

    const uint32_t n = desc->n_buses;
    uint32_t np = 0u, nq = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        p_map_out[i] = (bus_type[i] != BM_POWER_BUS_SLACK) ? np++ : 0xFFFFFFFFu;
        q_map_out[i] = (bus_type[i] == BM_POWER_BUS_PQ) ? nq++ : 0xFFFFFFFFu;
    }
    meta_out[0] = np;
    meta_out[1] = nq;

    const size_t bp_n = (size_t)np * np;
    const size_t bpp_n = (size_t)nq * nq;
    const size_t sc_n = bp_n > bpp_n ? bp_n : bpp_n;
    float *work =
        (float *)pwr_tls_get((bp_n + bpp_n + sc_n + 16u) * sizeof(float));
    if (work == NULL) return BM_ERR_MEMORY;
    float *bp = work;
    float *bpp = work + bp_n;
    float *inv_sc = bpp + bpp_n;
    if (bp_n > 0u) memset(bp, 0, bp_n * sizeof(float));
    if (bpp_n > 0u) memset(bpp, 0, bpp_n * sizeof(float));

    if (bus_bs != NULL && nq > 0u) {
        for (uint32_t i = 0u; i < n; i++) {
            const uint32_t qi = q_map_out[i];
            if (qi != 0xFFFFFFFFu) bpp[(size_t)qi * nq + qi] -= bus_bs[i];
        }
    }
    const int is_xb = (desc->algo == BM_POWER_ACPF_FDLF_XB);
    for (uint32_t e = 0u; e < desc->n_branches; e++) {
        const bm_power_branch b = branches[e];
        const float m = fmaxf(fabsf(b.r), fabsf(b.x));
        const float sr = b.r / m, sx = b.x / m;
        const float den = sr * sr + sx * sx;
        const float b_full = ((b.x / m) / den) / m;
        const float b_no_r = (fabsf(b.x) > 1e-6f * m) ? (1.0f / b.x) : b_full;
        const float bp_e = is_xb ? b_no_r : b_full;
        const float bpp_e = is_xb ? b_full : b_no_r;
        if (np > 0u) {
            const uint32_t pf = p_map_out[b.from_bus], pt = p_map_out[b.to_bus];
            if (pf != 0xFFFFFFFFu) bp[(size_t)pf * np + pf] += bp_e;
            if (pt != 0xFFFFFFFFu) bp[(size_t)pt * np + pt] += bp_e;
            if (pf != 0xFFFFFFFFu && pt != 0xFFFFFFFFu) {
                bp[(size_t)pf * np + pt] -= bp_e;
                bp[(size_t)pt * np + pf] -= bp_e;
            }
        }
        if (nq > 0u) {
            const uint32_t qf = q_map_out[b.from_bus], qt = q_map_out[b.to_bus];
            const float btt = bpp_e - 0.5f * b.b_sh;
            const float bff = (btt / b.tap) / b.tap;
            const float bft = bpp_e / b.tap;
            if (qf != 0xFFFFFFFFu) bpp[(size_t)qf * nq + qf] += bff;
            if (qt != 0xFFFFFFFFu) bpp[(size_t)qt * nq + qt] += btt;
            if (qf != 0xFFFFFFFFu && qt != 0xFFFFFFFFu) {
                bpp[(size_t)qf * nq + qt] -= bft;
                bpp[(size_t)qt * nq + qf] -= bft;
            }
        }
    }

    const int rc0 = dense_invert_sym_fast_f32(bp, np, inv_sc, bp_inv_out);
    const int rc1 =
        rc0 > 0 ? dense_invert_sym_fast_f32(bpp, nq, inv_sc, bpp_inv_out) : rc0;
    if (rc0 < 0 || rc1 < 0) return BM_ERR_NONFINITE;
    if (rc0 == 0 || rc1 == 0) {
        bm_status err = BM_ERR_RANGE;
        if (do_val) {
            const float *ptrs[4] = {v_mag_init, v_ang_init, p_spec, q_spec};
            const size_t bn = (size_t)desc->n_scenarios * desc->n_buses;
            const uint32_t nt = resolve_threads(NULL, (uint64_t)bn * 8ull);
            err = merge_err(err, scan_arrays_nonfin_parallel(ptrs, 4u, bn, nt));
        }
        return err;
    }
    return BM_OK;
}

// Builds B' (non-slack, np x np) and B'' (active PQ, nq x nq) in double.
static void build_fdlf_matrices_f64(
    uint32_t n_buses, uint32_t n_branches, const bm_power_branch *branches,
    const float *bus_bs, const uint32_t *eff_type, bm_power_acpf_algo algo,
    uint32_t *p_map, uint32_t *q_map, uint32_t *np_out, uint32_t *nq_out,
    double *bp_out, double *bpp_out)
{
    uint32_t np = 0u, nq = 0u;
    for (uint32_t i = 0u; i < n_buses; i++) {
        if (eff_type[i] != BM_POWER_BUS_SLACK) {
            p_map[i] = np++;
        } else {
            p_map[i] = UINT32_MAX;
        }
        if (eff_type[i] == BM_POWER_BUS_PQ) {
            q_map[i] = nq++;
        } else {
            q_map[i] = UINT32_MAX;
        }
    }
    *np_out = np;
    *nq_out = nq;
    if (bp_out != NULL && np > 0u) {
        memset(bp_out, 0, (size_t)np * np * sizeof(double));
    }
    if (bpp_out != NULL && nq > 0u) {
        memset(bpp_out, 0, (size_t)nq * nq * sizeof(double));
        if (bus_bs != NULL) {
            for (uint32_t i = 0u; i < n_buses; i++) {
                if (q_map[i] != UINT32_MAX) {
                    const uint32_t qi = q_map[i];
                    bpp_out[(size_t)qi * nq + qi] -= (double)bus_bs[i];
                }
            }
        }
    }
    for (uint32_t e = 0u; e < n_branches; e++) {
        const bm_power_branch br = branches[e];
        const double r = (double)br.r, x = (double)br.x;
        const double m = fmax(fabs(r), fabs(x));
        const double sr = r / m, sx = x / m;
        const double z2 = (sr * sr + sx * sx) * m * m;
        const double b_full = x / z2; // = -Im(1/(r+jx))
        const double b_no_r = (fabs(x) > 1e-12 * m) ? (1.0 / x) : b_full;
        const double a = (double)br.tap;
        const double b_half = 0.5 * (double)br.b_sh;

        const double bp_e = (algo == BM_POWER_ACPF_FDLF_XB) ? b_no_r : b_full;
        const double bpp_e = (algo == BM_POWER_ACPF_FDLF_XB) ? b_full : b_no_r;

        if (bp_out != NULL && np > 0u) {
            const uint32_t pf = p_map[br.from_bus];
            const uint32_t pt = p_map[br.to_bus];
            if (pf != UINT32_MAX) bp_out[(size_t)pf * np + pf] += bp_e;
            if (pt != UINT32_MAX) bp_out[(size_t)pt * np + pt] += bp_e;
            if (pf != UINT32_MAX && pt != UINT32_MAX) {
                bp_out[(size_t)pf * np + pt] -= bp_e;
                bp_out[(size_t)pt * np + pf] -= bp_e;
            }
        }
        if (bpp_out != NULL && nq > 0u) {
            const uint32_t qf = q_map[br.from_bus];
            const uint32_t qt = q_map[br.to_bus];
            const double btt = bpp_e - b_half;
            const double bff = (btt / a) / a;
            const double bft = bpp_e / a;
            if (qf != UINT32_MAX) bpp_out[(size_t)qf * nq + qf] += bff;
            if (qt != UINT32_MAX) bpp_out[(size_t)qt * nq + qt] += btt;
            if (qf != UINT32_MAX && qt != UINT32_MAX) {
                bpp_out[(size_t)qf * nq + qt] -= bft;
                bpp_out[(size_t)qt * nq + qf] -= bft;
            }
        }
    }
}

static void eval_pq_one(uint32_t n, const uint32_t *row_ptr,
                        const uint32_t *col_idx, const float *yg,
                        const float *yb, const float *vm, const float *va,
                        float *vr, float *vi, float *pc, float *qc)
{
    polar_to_rect_f32(vm, va, vr, vi, n);
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t p0 = row_ptr[i], p1 = row_ptr[i + 1u];
        float ir = 0.0f, ii = 0.0f;
        for (uint32_t p = p0; p < p1; p++) {
            const uint32_t j = col_idx[p];
            const float g = yg[p], bv = yb[p];
            const float vrj = vr[j], vij = vi[j];
            ir += g * vrj - bv * vij;
            ii += g * vij + bv * vrj;
        }
        const float vri = vr[i], vii = vi[i];
        pc[i] = vri * ir + vii * ii;
        qc[i] = vii * ir - vri * ii;
    }
}

static float compute_mis_one(uint32_t n, const uint32_t *eff_type,
                             const float *ps, const float *qs_eff,
                             const float *pc, const float *qc, int *nonfin)
{
    float mm = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(pc[i]) || !isfinite(qc[i])) {
            *nonfin = 1;
            return NAN;
        }
        const uint32_t bt = eff_type[i];
        if (bt != BM_POWER_BUS_SLACK) {
            const float dp = fabsf(ps[i] - pc[i]);
            if (!isfinite(dp)) {
                *nonfin = 1;
                return NAN;
            }
            if (dp > mm) mm = dp;
        }
        if (bt == BM_POWER_BUS_PQ) {
            const float dq = fabsf(qs_eff[i] - qc[i]);
            if (!isfinite(dq)) {
                *nonfin = 1;
                return NAN;
            }
            if (dq > mm) mm = dq;
        }
    }
    return mm;
}

// Fast NEON matvec y[m] = A[m x k] * x[k]
static void neon_matvec_f32(const float *a, const float *x, float *y,
                            uint32_t m, uint32_t k)
{
    for (uint32_t i = 0u; i < m; i++) {
        const float *row = a + (size_t)i * k;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        uint32_t j = 0u;
        for (; j + 8u <= k; j += 8u) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(row + j), vld1q_f32(x + j));
            acc1 =
                vfmaq_f32(acc1, vld1q_f32(row + j + 4u), vld1q_f32(x + j + 4u));
        }
        acc0 = vaddq_f32(acc0, acc1);
        float s = vaddvq_f32(acc0);
        for (; j < k; j++) s += row[j] * x[j];
        y[i] = s;
    }
}

typedef struct acpf_range_ctx {
    const bm_power_acpf_desc *desc;
    const bm_power_branch *branches;
    const float *bus_bs;
    const uint32_t *bus_type;
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const float *yg;
    const float *yb;
    const float *v_mag_init;
    const float *v_ang_init;
    const float *p_spec;
    const float *q_spec;
    const float *q_min;
    const float *q_max;
    const float *bp_inv;
    const float *bpp_inv;
    const uint32_t *base_p_map;
    const uint32_t *base_q_map;
    uint32_t base_np;
    uint32_t base_nq;
    uint32_t s_lo;
    uint32_t s_hi;
    float *v_mag_out;
    float *v_ang_out;
    float *p_calc_out;
    float *q_calc_out;
    float *max_mis_out;
    uint32_t *iters_out;
    uint32_t *converged_out;
    uint32_t *bus_type_out;
    _Atomic int err;
} acpf_range_ctx;

static void acpf_range_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    acpf_range_ctx *c = (acpf_range_ctx *)arg;
    const uint32_t total = c->s_hi - c->s_lo;
    const uint32_t a = c->s_lo + (uint32_t)(((uint64_t)total * idx) / chunks);
    const uint32_t b =
        c->s_lo + (uint32_t)(((uint64_t)total * (idx + 1u)) / chunks);
    if (a >= b) return;

    const bm_power_acpf_desc *d = c->desc;
    const uint32_t n = d->n_buses;
    const uint32_t max_ndof = 2u * n;
    const int is_nr = (d->algo == BM_POWER_ACPF_NR);
    const int qlim = (d->flags & BM_POWER_ACPF_ENFORCE_QLIM) != 0u;

    // Per-thread scratch layout.
    const size_t jac_floats = is_nr ? (size_t)max_ndof * max_ndof
                                    : (qlim ? (size_t)n * n : 1u);
    const size_t scratch_bytes =
        ((size_t)n * 10u + (size_t)max_ndof * 3u + jac_floats) * sizeof(float) +
        (size_t)n * 3u * sizeof(uint32_t) +
        (qlim && !is_nr ? (size_t)n * n * sizeof(double) : 8u);
    uint8_t *raw = (uint8_t *)pwr_tls_get(scratch_bytes + 64u);
    if (raw == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    float *fp = (float *)raw;
    float *vr = fp; fp += n;
    float *vi = fp; fp += n;
    float *qs_eff = fp; fp += n;
    float *vm_try = fp; fp += n;
    float *va_try = fp; fp += n;
    float *pc_try = fp; fp += n;
    float *qc_try = fp; fp += n;
    float *cos_t = fp; fp += n;
    float *sin_t = fp; fp += n;
    float *diag_g = fp; fp += n;
    float *rhs = fp; fp += max_ndof;
    float *sol = fp; fp += max_ndof;
    float *aux_vec = fp; fp += max_ndof;
    float *jac = fp; fp += jac_floats;
    uint32_t *up = (uint32_t *)fp;
    uint32_t *eff_type = up; up += n;
    uint32_t *p_map = up; up += n;
    uint32_t *q_map = up; up += n;
    double *bpp_dyn = (double *)(((uintptr_t)up + 7u) & ~(uintptr_t)7u);

    // Pre-extract diagonal G/B indices once per worker.
    for (uint32_t i = 0u; i < n; i++) {
        const int32_t dp =
            csr_find(c->col_idx, c->row_ptr[i], c->row_ptr[i + 1u], i);
        diag_g[i] = dp >= 0 ? c->yg[dp] : 0.0f;
        aux_vec[i] = dp >= 0 ? c->yb[dp] : 0.0f; // diag_b
    }

    bm_status lerr = BM_OK;
    for (uint32_t s = a; s < b; s++) {
        const size_t base = (size_t)s * n;
        float *vm = c->v_mag_out + base;
        float *va = c->v_ang_out + base;
        float *pc = c->p_calc_out + base;
        float *qc = c->q_calc_out + base;
        const float *ps = c->p_spec + base;
        const float *qs = c->q_spec + base;

        const float *vm0 = c->v_mag_init + base;
        const float *va0 = c->v_ang_init + base;
        bm_status sc_err = BM_OK;
        for (uint32_t i = 0u; i < n; i++) {
            const float mv = vm0[i], av = va0[i], pv = ps[i], qv = qs[i];
            if (!isfinite(mv) || !isfinite(av) || !isfinite(pv) ||
                !isfinite(qv)) {
                sc_err = merge_err(sc_err, BM_ERR_NONFINITE);
            } else if (mv <= 0.0f) {
                sc_err = merge_err(sc_err, BM_ERR_RANGE);
            }
        }
        if (sc_err != BM_OK) {
            lerr = merge_err(lerr, sc_err);
            continue;
        }
        memcpy(vm, vm0, (size_t)n * sizeof(float));
        memcpy(va, va0, (size_t)n * sizeof(float));
        memcpy(qs_eff, qs, (size_t)n * sizeof(float));
        memcpy(eff_type, c->bus_type, (size_t)n * sizeof(uint32_t));

        uint32_t switched = 0u;
        uint32_t conv = 0u;
        uint32_t iter_used = 0u;
        int nonfin = 0;

        eval_pq_one(n, c->row_ptr, c->col_idx, c->yg, c->yb, vm, va, vr, vi, pc,
                    qc);
        float mm = compute_mis_one(n, eff_type, ps, qs_eff, pc, qc, &nonfin);
        if (nonfin) {
            lerr = merge_err(lerr, BM_ERR_NONFINITE);
            c->max_mis_out[s] = NAN;
            c->iters_out[s] = 0u;
            c->converged_out[s] = 0u;
            continue;
        }

        for (uint32_t it = 0u; it < d->max_iters; it++) {
            // Check PV reactive limits once mismatch is reasonably small or on
            // the convergence check so transient swings don't false-trigger.
            if (qlim && (mm <= d->tol || (it >= 2u && mm <= 1e-2f))) {
                uint32_t new_sw = 0u;
                for (uint32_t i = 0u; i < n; i++) {
                    if (eff_type[i] == BM_POWER_BUS_PV) {
                        if (qc[i] > c->q_max[i] + d->tol * 0.5f) {
                            eff_type[i] = BM_POWER_BUS_PQ;
                            qs_eff[i] = c->q_max[i];
                            new_sw++;
                        } else if (qc[i] < c->q_min[i] - d->tol * 0.5f) {
                            eff_type[i] = BM_POWER_BUS_PQ;
                            qs_eff[i] = c->q_min[i];
                            new_sw++;
                        }
                    }
                }
                if (new_sw > 0u) {
                    switched += new_sw;
                    mm = compute_mis_one(n, eff_type, ps, qs_eff, pc, qc,
                                         &nonfin);
                    if (nonfin) break;
                }
            }
            if (mm <= d->tol) {
                conv = 1u;
                break;
            }
            iter_used = it + 1u;

            if (is_nr) {
                // Build index maps for active non-slack (np) and PQ (nq) buses.
                uint32_t np = 0u, nq = 0u;
                for (uint32_t i = 0u; i < n; i++) {
                    p_map[i] = eff_type[i] != BM_POWER_BUS_SLACK ? np++
                                                                 : UINT32_MAX;
                    q_map[i] =
                        eff_type[i] == BM_POWER_BUS_PQ ? nq++ : UINT32_MAX;
                }
                const uint32_t ndof = np + nq;
                if (ndof == 0u) {
                    conv = 1u;
                    break;
                }
                memset(jac, 0, (size_t)ndof * ndof * sizeof(float));
                for (uint32_t i = 0u; i < n; i++) {
                    cos_t[i] = cosf(va[i]);
                    sin_t[i] = sinf(va[i]);
                }
                for (uint32_t i = 0u; i < n; i++) {
                    const uint32_t pi_idx = p_map[i];
                    const uint32_t qi_idx = q_map[i];
                    if (pi_idx == UINT32_MAX && qi_idx == UINT32_MAX) continue;
                    const float vmi = vm[i];
                    const float ci = cos_t[i], si = sin_t[i];
                    // Compute A_i = sum_k |V_k|(G cos(tik) + B sin(tik)),
                    // C_i = sum_k |V_k|(G sin(tik) - B cos(tik))
                    float ai_sum = 0.0f, ci_sum = 0.0f;
                    const uint32_t p0 = c->row_ptr[i], p1 = c->row_ptr[i + 1u];
                    for (uint32_t p = p0; p < p1; p++) {
                        const uint32_t k = c->col_idx[p];
                        const float g = c->yg[p], bv = c->yb[p];
                        const float ck = cos_t[k], sk = sin_t[k];
                        const float cd = ci * ck + si * sk;
                        const float sd = si * ck - ci * sk;
                        const float t_cos = g * cd + bv * sd;
                        const float t_sin = g * sd - bv * cd;
                        ai_sum += vm[k] * t_cos;
                        ci_sum += vm[k] * t_sin;
                        if (k == i) continue;
                        const uint32_t pk_idx = p_map[k];
                        const uint32_t qk_idx = q_map[k];
                        if (pi_idx != UINT32_MAX) {
                            if (pk_idx != UINT32_MAX) {
                                jac[(size_t)pi_idx * ndof + pk_idx] =
                                    vmi * vm[k] * t_sin;
                            }
                            if (qk_idx != UINT32_MAX) {
                                jac[(size_t)pi_idx * ndof + np + qk_idx] =
                                    vmi * t_cos;
                            }
                        }
                        if (qi_idx != UINT32_MAX) {
                            if (pk_idx != UINT32_MAX) {
                                jac[(size_t)(np + qi_idx) * ndof + pk_idx] =
                                    -vmi * vm[k] * t_cos;
                            }
                            if (qk_idx != UINT32_MAX) {
                                jac[(size_t)(np + qi_idx) * ndof + np +
                                    qk_idx] = vmi * t_sin;
                            }
                        }
                    }
                    if (pi_idx != UINT32_MAX) {
                        rhs[pi_idx] = ps[i] - pc[i];
                        jac[(size_t)pi_idx * ndof + pi_idx] =
                            -qc[i] - aux_vec[i] * vmi * vmi;
                        if (qi_idx != UINT32_MAX) {
                            jac[(size_t)pi_idx * ndof + np + qi_idx] =
                                ai_sum + diag_g[i] * vmi;
                        }
                    }
                    if (qi_idx != UINT32_MAX) {
                        rhs[np + qi_idx] = qs_eff[i] - qc[i];
                        if (pi_idx != UINT32_MAX) {
                            jac[(size_t)(np + qi_idx) * ndof + pi_idx] =
                                pc[i] - diag_g[i] * vmi * vmi;
                        }
                        jac[(size_t)(np + qi_idx) * ndof + np + qi_idx] =
                            ci_sum - aux_vec[i] * vmi;
                    }
                }
                const int lu_ok = dense_lu_solve_f32(jac, rhs, ndof);
                if (lu_ok < 0) {
                    nonfin = 1;
                    break;
                }
                if (lu_ok == 0) break; // singular Jacobian -> stop non-converged

                // Full Newton step with mild backtracking only if residual blows up.
                float step = 1.0f;
                float best_mm = mm;
                int accepted = 0;
                for (int bt_i = 0; bt_i < 5; bt_i++) {
                    for (uint32_t i = 0u; i < n; i++) {
                        float nv = vm[i];
                        float na = va[i];
                        if (p_map[i] != UINT32_MAX) {
                            na += step * rhs[p_map[i]];
                        }
                        if (q_map[i] != UINT32_MAX) {
                            nv += step * rhs[np + q_map[i]];
                            if (!isfinite(nv)) {
                                nonfin = 1;
                                break;
                            }
                            if (nv < d->min_v) nv = d->min_v;
                            if (nv > d->max_v) nv = d->max_v;
                        }
                        vm_try[i] = nv;
                        va_try[i] = na;
                    }
                    if (nonfin) break;
                    eval_pq_one(n, c->row_ptr, c->col_idx, c->yg, c->yb, vm_try,
                                va_try, vr, vi, pc_try, qc_try);
                    const float try_mm = compute_mis_one(
                        n, eff_type, ps, qs_eff, pc_try, qc_try, &nonfin);
                    if (nonfin) break;
                    if (bt_i == 0 && try_mm <= mm * 1.5f) {
                        memcpy(vm, vm_try, (size_t)n * sizeof(float));
                        memcpy(va, va_try, (size_t)n * sizeof(float));
                        memcpy(pc, pc_try, (size_t)n * sizeof(float));
                        memcpy(qc, qc_try, (size_t)n * sizeof(float));
                        best_mm = try_mm;
                        accepted = 1;
                        break;
                    }
                    if (try_mm < best_mm || bt_i == 4) {
                        memcpy(vm, vm_try, (size_t)n * sizeof(float));
                        memcpy(va, va_try, (size_t)n * sizeof(float));
                        memcpy(pc, pc_try, (size_t)n * sizeof(float));
                        memcpy(qc, qc_try, (size_t)n * sizeof(float));
                        best_mm = try_mm;
                        accepted = 1;
                        if (try_mm < mm) break;
                    }
                    step *= 0.5f;
                }
                if (nonfin || !accepted) break;
                mm = best_mm;
            } else {
                // Stott-Alsac Fast-Decoupled Load Flow (XB or BX).
                // Half-step 1: P-theta update using constant Bp_inv.
                if (c->base_np > 0u) {
                    for (uint32_t i = 0u; i < n; i++) {
                        const uint32_t pi_idx = c->base_p_map[i];
                        if (pi_idx != UINT32_MAX) {
                            rhs[pi_idx] = (ps[i] - pc[i]) / vm[i];
                        }
                    }
                    neon_matvec_f32(c->bp_inv, rhs, sol, c->base_np,
                                    c->base_np);
                    for (uint32_t i = 0u; i < n; i++) {
                        const uint32_t pi_idx = c->base_p_map[i];
                        if (pi_idx != UINT32_MAX) {
                            va[i] += sol[pi_idx];
                            if (!isfinite(va[i])) nonfin = 1;
                        }
                    }
                    if (nonfin) break;
                }
                // Re-evaluate Q after theta update.
                eval_pq_one(n, c->row_ptr, c->col_idx, c->yg, c->yb, vm, va, vr,
                            vi, pc, qc);
                // Half-step 2: Q-V update using Bpp_inv (or dynamic active PQ LU).
                if (switched == 0u) {
                    if (c->base_nq > 0u) {
                        for (uint32_t i = 0u; i < n; i++) {
                            const uint32_t qi_idx = c->base_q_map[i];
                            if (qi_idx != UINT32_MAX) {
                                rhs[qi_idx] = (qs_eff[i] - qc[i]) / vm[i];
                            }
                        }
                        neon_matvec_f32(c->bpp_inv, rhs, sol, c->base_nq,
                                        c->base_nq);
                        for (uint32_t i = 0u; i < n; i++) {
                            const uint32_t qi_idx = c->base_q_map[i];
                            if (qi_idx != UINT32_MAX) {
                                float nv = vm[i] + sol[qi_idx];
                                if (!isfinite(nv)) {
                                    nonfin = 1;
                                    break;
                                }
                                if (nv < d->min_v) nv = d->min_v;
                                if (nv > d->max_v) nv = d->max_v;
                                vm[i] = nv;
                            }
                        }
                        if (nonfin) break;
                    }
                } else {
                    uint32_t np_d = 0u, nq_d = 0u;
                    build_fdlf_matrices_f64(n, d->n_branches, c->branches,
                                            c->bus_bs, eff_type, d->algo, p_map,
                                            q_map, &np_d, &nq_d, NULL, bpp_dyn);
                    if (nq_d > 0u) {
                        for (size_t k = 0u; k < (size_t)nq_d * nq_d; k++) {
                            jac[k] = (float)bpp_dyn[k];
                        }
                        for (uint32_t i = 0u; i < n; i++) {
                            if (q_map[i] != UINT32_MAX) {
                                rhs[q_map[i]] = (qs_eff[i] - qc[i]) / vm[i];
                            }
                        }
                        const int ok = dense_lu_solve_f32(jac, rhs, nq_d);
                        if (ok < 0) {
                            nonfin = 1;
                            break;
                        }
                        if (ok == 0) break;
                        for (uint32_t i = 0u; i < n; i++) {
                            if (q_map[i] != UINT32_MAX) {
                                float nv = vm[i] + rhs[q_map[i]];
                                if (!isfinite(nv)) {
                                    nonfin = 1;
                                    break;
                                }
                                if (nv < d->min_v) nv = d->min_v;
                                if (nv > d->max_v) nv = d->max_v;
                                vm[i] = nv;
                            }
                        }
                        if (nonfin) break;
                    }
                }
                eval_pq_one(n, c->row_ptr, c->col_idx, c->yg, c->yb, vm, va, vr,
                            vi, pc, qc);
                mm = compute_mis_one(n, eff_type, ps, qs_eff, pc, qc, &nonfin);
                if (nonfin) break;
            }
        }
        if (!nonfin && !conv && mm <= d->tol) {
            if (!qlim) {
                conv = 1u;
            } else {
                int viol = 0;
                for (uint32_t i = 0u; i < n; i++) {
                    if (eff_type[i] == BM_POWER_BUS_PV &&
                        (qc[i] > c->q_max[i] + d->tol ||
                         qc[i] < c->q_min[i] - d->tol)) {
                        viol = 1;
                        break;
                    }
                }
                if (!viol) conv = 1u;
            }
        }
        if (nonfin) {
            lerr = merge_err(lerr, BM_ERR_NONFINITE);
            c->max_mis_out[s] = NAN;
            c->iters_out[s] = iter_used;
            c->converged_out[s] = 0u;
        } else {
            c->max_mis_out[s] = mm;
            c->iters_out[s] = iter_used;
            c->converged_out[s] = conv;
        }
        if (c->bus_type_out != NULL) {
            memcpy(c->bus_type_out + base, eff_type,
                   (size_t)n * sizeof(uint32_t));
        }
    }
    if (lerr != BM_OK) atomic_record_err(&c->err, lerr);
}

HIDDEN bm_status bm_power_cpu_acpf_range(
    const bm_power_acpf_desc *desc, const bm_power_branch *branches,
    const float *bus_bs, const uint32_t *bus_type, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *yg, const float *yb,
    const float *v_mag_init, const float *v_ang_init, const float *p_spec,
    const float *q_spec, const float *q_min, const float *q_max, uint32_t s_lo,
    uint32_t s_hi, float *v_mag_out, float *v_ang_out, float *p_calc_out,
    float *q_calc_out, float *max_mis_out, uint32_t *iters_out,
    uint32_t *converged_out, uint32_t *bus_type_out, uint32_t threads)
{
    if (s_lo >= s_hi) return BM_OK;
    const uint32_t n = desc->n_buses;
    float *bp_inv = NULL, *bpp_inv = NULL;
    uint32_t *p_map = NULL, *q_map = NULL;
    uint32_t np = 0u, nq = 0u;

    if (desc->algo != BM_POWER_ACPF_NR) {
        p_map = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        q_map = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        if (!p_map || !q_map) {
            free(p_map); free(q_map);
            return BM_ERR_MEMORY;
        }
        for (uint32_t i = 0u; i < n; i++) {
            p_map[i] = (bus_type[i] != BM_POWER_BUS_SLACK) ? np++ : UINT32_MAX;
            q_map[i] = (bus_type[i] == BM_POWER_BUS_PQ) ? nq++ : UINT32_MAX;
        }
        const size_t bp_n = (size_t)np * np;
        const size_t bpp_n = (size_t)nq * nq;
        const size_t sc_n = bp_n > bpp_n ? bp_n : bpp_n;
        float *work =
            (float *)pwr_tls_get((bp_n + bpp_n + sc_n + 16u) * sizeof(float));
        if (np > 0u) bp_inv = (float *)malloc(bp_n * sizeof(float));
        if (nq > 0u) bpp_inv = (float *)malloc(bpp_n * sizeof(float));
        if (!work || (np > 0u && !bp_inv) || (nq > 0u && !bpp_inv)) {
            free(p_map); free(q_map); free(bp_inv); free(bpp_inv);
            return BM_ERR_MEMORY;
        }
        float *bp = work;
        float *bpp = work + bp_n;
        float *inv_sc = bpp + bpp_n;
        if (bp_n > 0u) memset(bp, 0, bp_n * sizeof(float));
        if (bpp_n > 0u) memset(bpp, 0, bpp_n * sizeof(float));
        if (bus_bs != NULL && nq > 0u) {
            for (uint32_t i = 0u; i < n; i++) {
                const uint32_t qi = q_map[i];
                if (qi != UINT32_MAX) bpp[(size_t)qi * nq + qi] -= bus_bs[i];
            }
        }
        const int is_xb = (desc->algo == BM_POWER_ACPF_FDLF_XB);
        for (uint32_t e = 0u; e < desc->n_branches; e++) {
            const bm_power_branch b = branches[e];
            const float m = fmaxf(fabsf(b.r), fabsf(b.x));
            const float sr = b.r / m, sx = b.x / m;
            const float den = sr * sr + sx * sx;
            const float b_full = ((b.x / m) / den) / m;
            const float b_no_r = (fabsf(b.x) > 1e-6f * m) ? (1.0f / b.x) : b_full;
            const float bp_e = is_xb ? b_no_r : b_full;
            const float bpp_e = is_xb ? b_full : b_no_r;
            if (np > 0u) {
                const uint32_t pf = p_map[b.from_bus], pt = p_map[b.to_bus];
                if (pf != UINT32_MAX) bp[(size_t)pf * np + pf] += bp_e;
                if (pt != UINT32_MAX) bp[(size_t)pt * np + pt] += bp_e;
                if (pf != UINT32_MAX && pt != UINT32_MAX) {
                    bp[(size_t)pf * np + pt] -= bp_e;
                    bp[(size_t)pt * np + pf] -= bp_e;
                }
            }
            if (nq > 0u) {
                const uint32_t qf = q_map[b.from_bus], qt = q_map[b.to_bus];
                const float btt = bpp_e - 0.5f * b.b_sh;
                const float bff = (btt / b.tap) / b.tap;
                const float bft = bpp_e / b.tap;
                if (qf != UINT32_MAX) bpp[(size_t)qf * nq + qf] += bff;
                if (qt != UINT32_MAX) bpp[(size_t)qt * nq + qt] += btt;
                if (qf != UINT32_MAX && qt != UINT32_MAX) {
                    bpp[(size_t)qf * nq + qt] -= bft;
                    bpp[(size_t)qt * nq + qf] -= bft;
                }
            }
        }
        const int ok1 =
            np > 0u ? dense_invert_sym_fast_f32(bp, np, inv_sc, bp_inv) : 1;
        const int ok2 =
            (ok1 > 0 && nq > 0u)
                ? dense_invert_sym_fast_f32(bpp, nq, inv_sc, bpp_inv)
                : ok1;
        if (ok1 < 0 || ok2 < 0) {
            free(p_map); free(q_map); free(bp_inv); free(bpp_inv);
            return BM_ERR_NONFINITE;
        }
        if (ok1 == 0 || ok2 == 0) {
            free(p_map); free(q_map); free(bp_inv); free(bpp_inv);
            return BM_ERR_RANGE;
        }
    }

    acpf_range_ctx ctx = {desc,       branches,  bus_bs,    bus_type,
                          row_ptr,    col_idx,   yg,        yb,
                          v_mag_init, v_ang_init, p_spec,   q_spec,
                          q_min,      q_max,     bp_inv,    bpp_inv,
                          p_map,      q_map,     np,        nq,
                          s_lo,       s_hi,      v_mag_out, v_ang_out,
                          p_calc_out, q_calc_out, max_mis_out, iters_out,
                          converged_out, bus_type_out, 0};
    const uint32_t span = s_hi - s_lo;
    uint32_t chunks = threads;
    if (span >= threads * 4u) chunks = threads * 4u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > span) chunks = span;
    if (threads <= 1u || chunks <= 1u) {
        acpf_range_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(acpf_range_worker, &ctx, threads, chunks);
    }
    free(p_map);
    free(q_map);
    free(bp_inv);
    free(bpp_inv);
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_power_acpf_f32(
    const bm_power_acpf_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *v_mag_init,
    const float *v_ang_init, const float *p_spec, const float *q_spec,
    const float *q_min, const float *q_max, float *v_mag_out, float *v_ang_out,
    float *p_calc_out, float *q_calc_out, float *max_mis_out,
    uint32_t *iters_out, uint32_t *converged_out, uint32_t *bus_type_out,
    const bm_power_params *params, bm_power_info *info)
{
    bm_status st = bm_power_acpf_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    const int qlim = (desc->flags & BM_POWER_ACPF_ENFORCE_QLIM) != 0u;
    if (branches == NULL || bus_type == NULL || row_ptr == NULL ||
        col_idx == NULL || v_mag_init == NULL || v_ang_init == NULL ||
        p_spec == NULL || q_spec == NULL || v_mag_out == NULL ||
        v_ang_out == NULL || p_calc_out == NULL || q_calc_out == NULL ||
        max_mis_out == NULL || iters_out == NULL || converged_out == NULL ||
        (qlim && (q_min == NULL || q_max == NULL))) {
        return BM_ERR_ARG;
    }
    const size_t nb = desc->n_buses;
    const size_t bn = (size_t)desc->n_scenarios * nb;
    const pwr_ptr_range outs[] = {
        {v_mag_out, bn * sizeof(float)},
        {v_ang_out, bn * sizeof(float)},
        {p_calc_out, bn * sizeof(float)},
        {q_calc_out, bn * sizeof(float)},
        {max_mis_out, (size_t)desc->n_scenarios * sizeof(float)},
        {iters_out, (size_t)desc->n_scenarios * sizeof(uint32_t)},
        {converged_out, (size_t)desc->n_scenarios * sizeof(uint32_t)},
        {bus_type_out, bus_type_out ? bn * sizeof(uint32_t) : 0u},
    };
    const pwr_ptr_range ins[] = {
        {branches, (size_t)desc->n_branches * sizeof(bm_power_branch)},
        {bus_gs, bus_gs ? nb * sizeof(float) : 0u},
        {bus_bs, bus_bs ? nb * sizeof(float) : 0u},
        {bus_type, nb * sizeof(uint32_t)},
        {row_ptr, (nb + 1u) * sizeof(uint32_t)},
        {col_idx, (size_t)desc->nnz * sizeof(uint32_t)},
        {v_mag_init, bn * sizeof(float)},
        {v_ang_init, bn * sizeof(float)},
        {p_spec, bn * sizeof(float)},
        {q_spec, bn * sizeof(float)},
        {q_min, (qlim && q_min) ? nb * sizeof(float) : 0u},
        {q_max, (qlim && q_max) ? nb * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                           sizeof ins / sizeof ins[0])) {
        return BM_ERR_ARG;
    }
    st = bm_power_validate_acpf(desc, branches, bus_gs, bus_bs, bus_type,
                                row_ptr, col_idx, v_mag_init, v_ang_init,
                                p_spec, q_spec, q_min, q_max);
    if (st != BM_OK) return st;

    float *yg = (float *)malloc((size_t)desc->nnz * sizeof(float));
    float *yb = (float *)malloc((size_t)desc->nnz * sizeof(float));
    if (yg == NULL || yb == NULL) {
        free(yg); free(yb);
        return BM_ERR_MEMORY;
    }
    st = bm_power_assemble_ybus_cpu(desc->n_buses, desc->n_branches, desc->nnz,
                                    branches, bus_gs, bus_bs, row_ptr, col_idx,
                                    yg, yb);
    if (st != BM_OK) {
        free(yg); free(yb);
        return st;
    }
    const uint32_t threads = resolve_threads(
        params, (uint64_t)desc->n_scenarios * nb * nb * 8ull);
    st = bm_power_cpu_acpf_range(
        desc, branches, bus_bs, bus_type, row_ptr, col_idx, yg, yb, v_mag_init,
        v_ang_init, p_spec, q_spec, q_min, q_max, 0u, desc->n_scenarios,
        v_mag_out, v_ang_out, p_calc_out, q_calc_out, max_mis_out, iters_out,
        converged_out, bus_type_out, threads);
    free(yg);
    free(yb);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->n_scenarios;
        pair_stats_f32(v_mag_out, v_ang_out, bn, &info->output_rms,
                       &info->output_peak);
        double mm = 0.0;
        uint32_t conv_c = 0u, max_it = 0u;
        for (uint32_t s = 0u; s < desc->n_scenarios; s++) {
            if ((double)max_mis_out[s] > mm) mm = (double)max_mis_out[s];
            conv_c += converged_out[s] != 0u ? 1u : 0u;
            if (iters_out[s] > max_it) max_it = iters_out[s];
        }
        info->max_mismatch = mm;
        info->converged_count = conv_c;
        info->max_iters_used = max_it;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Sherman-Morrison-Woodbury N-1 Contingency & LODF/PTDF Screening
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_power_validate_cont(
    const bm_power_cont_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *outage_idx, const float *base_flow)
{
    bm_status err = BM_OK;
    const uint32_t n = desc->n_buses;
    const uint32_t m = desc->n_branches;
    for (uint32_t l = 0u; l < m; l++) {
        if (!isfinite(br_b[l]) || !isfinite(br_fmax[l])) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else if (br_b[l] == 0.0f || br_fmax[l] <= 0.0f) {
            err = merge_err(err, BM_ERR_RANGE);
        }
        if (br_from[l] >= n || br_to[l] >= n || br_from[l] == br_to[l]) {
            err = merge_err(err, BM_ERR_RANGE);
        }
    }
    const size_t nn = (size_t)n * n;
    const uint32_t nt = resolve_threads(NULL, (uint64_t)nn * 4ull);
    err = merge_err(err, scan_arrays_nonfin_parallel(&x_bus, 1u, nn, nt));
    for (uint32_t k = 0u; k < desc->n_outages; k++) {
        if (outage_idx[k] >= m) err = merge_err(err, BM_ERR_RANGE);
    }
    const size_t bm = (size_t)desc->n_scenarios * m;
    err = merge_err(err, scan_arrays_nonfin_parallel(&base_flow, 1u, bm, nt));
    return err;
}

typedef struct cont_range_ctx {
    const bm_power_cont_desc *desc;
    const uint32_t *br_from;
    const uint32_t *br_to;
    const float *br_b;
    const float *br_fmax;
    const float *x_bus;
    const uint32_t *outage_idx;
    const float *base_flow;
    uint32_t o_lo;
    uint32_t o_hi;
    float *max_loading_out;
    uint32_t *worst_branch_out;
    uint32_t *overload_count_out;
    float *severity_out;
    uint32_t *is_island_out;
    float *lodf_out;
    float *post_flow_out;
    _Atomic int err;
} cont_range_ctx;

static void cont_range_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    cont_range_ctx *c = (cont_range_ctx *)arg;
    const uint32_t total = c->o_hi - c->o_lo;
    const uint32_t a = c->o_lo + (uint32_t)(((uint64_t)total * idx) / chunks);
    const uint32_t b =
        c->o_lo + (uint32_t)(((uint64_t)total * (idx + 1u)) / chunks);
    if (a >= b) return;

    const bm_power_cont_desc *d = c->desc;
    const uint32_t n = d->n_buses;
    const uint32_t m = d->n_branches;
    const uint32_t k_cnt = d->n_outages;
    const uint32_t b_cnt = d->n_scenarios;

    float *zk = (float *)pwr_tls_get((size_t)n * sizeof(float));
    if (zk == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }

    bm_status lerr = BM_OK;
    for (uint32_t oi = a; oi < b; oi++) {
        const uint32_t k = c->outage_idx[oi];
        const uint32_t fk = c->br_from[k];
        const uint32_t tk = c->br_to[k];
        const float *row_f = c->x_bus + (size_t)fk * n;
        const float *row_t = c->x_bus + (size_t)tk * n;

        uint32_t i = 0u;
        for (; i + 4u <= n; i += 4u) {
            vst1q_f32(zk + i, vsubq_f32(vld1q_f32(row_f + i),
                                        vld1q_f32(row_t + i)));
        }
        for (; i < n; i++) zk[i] = row_f[i] - row_t[i];

        const float ptdf_kk = c->br_b[k] * (zk[fk] - zk[tk]);
        const float denom = 1.0f - ptdf_kk;
        if (!isfinite(ptdf_kk) || !isfinite(denom)) {
            lerr = merge_err(lerr, BM_ERR_NONFINITE);
            c->is_island_out[oi] = 0u;
            continue;
        }
        const int is_isl = fabsf(denom) < d->island_tol;
        c->is_island_out[oi] = is_isl ? 1u : 0u;
        if (is_isl) {
            if (c->lodf_out != NULL) {
                float *lo_row = c->lodf_out + (size_t)oi * m;
                memset(lo_row, 0, (size_t)m * sizeof(float));
                lo_row[k] = -1.0f;
            }
            for (uint32_t s = 0u; s < b_cnt; s++) {
                const size_t so = (size_t)s * k_cnt + oi;
                c->max_loading_out[so] = 0.0f;
                c->worst_branch_out[so] = k;
                c->overload_count_out[so] = 0u;
                c->severity_out[so] = 0.0f;
                if (c->post_flow_out != NULL) {
                    float *pf = c->post_flow_out + so * m;
                    memcpy(pf, c->base_flow + (size_t)s * m,
                           (size_t)m * sizeof(float));
                    pf[k] = 0.0f;
                }
            }
            continue;
        }

        if (b_cnt == 1u) {
            // Fast single-scenario fused ARM64 NEON pass (exact FP64 pi_sum &
            // exact lowest-index tie break, automatic scalar fallback on k or NF).
            const float f0_k = c->base_flow[k];
            const uint32_t *bf_a = c->br_from;
            const uint32_t *bt_a = c->br_to;
            const float *bb_a = c->br_b;
            const float *fm_a = c->br_fmax;
            const float *f0_a = c->base_flow;
            float *lo_row =
                c->lodf_out != NULL ? (c->lodf_out + (size_t)oi * m) : NULL;
            float *pf_row = c->post_flow_out != NULL
                                ? (c->post_flow_out + (size_t)oi * m)
                                : NULL;
            const float32x4_t v_den = vdupq_n_f32(denom);
            const float32x4_t v_f0k = vdupq_n_f32(f0_k);
            const float32x4_t v_inf = vdupq_n_f32(INFINITY);
            const float32x4_t v_one = vdupq_n_f32(1.0f);
            float32x4_t v_best_r = vdupq_n_f32(-1.0f);
            uint32x4_t v_best_l = vdupq_n_u32(0u);
            uint32x4_t v_ovf = vdupq_n_u32(0u);
            float64x2_t v_pi0 = vdupq_n_f64(0.0);
            float64x2_t v_pi1 = vdupq_n_f64(0.0);
            float best_r = -1.0f;
            uint32_t best_l = 0u;
            uint32_t ovf = 0u;
            double pi_sum = 0.0;
            uint32_t l = 0u;
            for (; l + 4u <= m; l += 4u) {
                if (k >= l && k < l + 4u) {
                    for (uint32_t t = l; t < l + 4u; t++) {
                        float lodf, fpost;
                        if (t == k) {
                            lodf = -1.0f;
                            fpost = 0.0f;
                        } else {
                            lodf = (bb_a[t] * (zk[bf_a[t]] - zk[bt_a[t]])) /
                                   denom;
                            fpost = f0_a[t] + lodf * f0_k;
                        }
                        if (lo_row != NULL) lo_row[t] = lodf;
                        if (pf_row != NULL) pf_row[t] = fpost;
                        const float ratio = fabsf(fpost) / fm_a[t];
                        if (!isfinite(lodf) || !isfinite(fpost) ||
                            !isfinite(ratio)) {
                            lerr = merge_err(lerr, BM_ERR_NONFINITE);
                        } else {
                            if (ratio > best_r ||
                                (ratio == best_r && t < best_l)) {
                                best_r = ratio;
                                best_l = t;
                            }
                            if (ratio > 1.0f) ovf++;
                            const double rd = (double)ratio;
                            pi_sum += 0.5 * rd * rd;
                        }
                    }
                    continue;
                }
                const float dz_arr[4] = {
                    zk[bf_a[l + 0u]] - zk[bt_a[l + 0u]],
                    zk[bf_a[l + 1u]] - zk[bt_a[l + 1u]],
                    zk[bf_a[l + 2u]] - zk[bt_a[l + 2u]],
                    zk[bf_a[l + 3u]] - zk[bt_a[l + 3u]],
                };
                const float32x4_t v_dz = vld1q_f32(dz_arr);
                const float32x4_t v_lodf =
                    vdivq_f32(vmulq_f32(vld1q_f32(bb_a + l), v_dz), v_den);
                const float32x4_t v_fp =
                    vfmaq_f32(vld1q_f32(f0_a + l), v_lodf, v_f0k);
                const float32x4_t v_rat =
                    vdivq_f32(vabsq_f32(v_fp), vld1q_f32(fm_a + l));
                if (lo_row != NULL) vst1q_f32(lo_row + l, v_lodf);
                if (pf_row != NULL) vst1q_f32(pf_row + l, v_fp);
                const uint32x4_t ok = vandq_u32(
                    vcltq_f32(vabsq_f32(v_lodf), v_inf),
                    vandq_u32(vcltq_f32(vabsq_f32(v_fp), v_inf),
                              vcltq_f32(v_rat, v_inf)));
                if (__builtin_expect(vminvq_u32(ok) != 0u, 1)) {
                    const uint32_t idx_arr[4] = {l, l + 1u, l + 2u, l + 3u};
                    const uint32x4_t gt = vcgtq_f32(v_rat, v_best_r);
                    v_best_r = vbslq_f32(gt, v_rat, v_best_r);
                    v_best_l = vbslq_u32(gt, vld1q_u32(idx_arr), v_best_l);
                    v_ovf = vsubq_u32(v_ovf, vcgtq_f32(v_rat, v_one));
                    const float64x2_t r0 = vcvt_f64_f32(vget_low_f32(v_rat));
                    const float64x2_t r1 = vcvt_high_f64_f32(v_rat);
                    v_pi0 = vfmaq_f64(v_pi0, r0, r0);
                    v_pi1 = vfmaq_f64(v_pi1, r1, r1);
                } else {
                    float la[4], fa[4], ra[4];
                    vst1q_f32(la, v_lodf);
                    vst1q_f32(fa, v_fp);
                    vst1q_f32(ra, v_rat);
                    for (uint32_t q = 0u; q < 4u; q++) {
                        if (!isfinite(la[q]) || !isfinite(fa[q]) ||
                            !isfinite(ra[q])) {
                            lerr = merge_err(lerr, BM_ERR_NONFINITE);
                        } else {
                            const uint32_t t = l + q;
                            if (ra[q] > best_r ||
                                (ra[q] == best_r && t < best_l)) {
                                best_r = ra[q];
                                best_l = t;
                            }
                            if (ra[q] > 1.0f) ovf++;
                            const double rd = (double)ra[q];
                            pi_sum += 0.5 * rd * rd;
                        }
                    }
                }
            }
            float br_arr[4];
            uint32_t bl_arr[4];
            vst1q_f32(br_arr, v_best_r);
            vst1q_u32(bl_arr, v_best_l);
            for (uint32_t q = 0u; q < 4u; q++) {
                if (br_arr[q] > best_r ||
                    (br_arr[q] == best_r && bl_arr[q] < best_l)) {
                    best_r = br_arr[q];
                    best_l = bl_arr[q];
                }
            }
            ovf += vaddvq_u32(v_ovf);
            pi_sum += 0.5 * vaddvq_f64(vaddq_f64(v_pi0, v_pi1));
            for (; l < m; l++) {
                float lodf, fpost;
                if (l == k) {
                    lodf = -1.0f;
                    fpost = 0.0f;
                } else {
                    lodf = (bb_a[l] * (zk[bf_a[l]] - zk[bt_a[l]])) / denom;
                    fpost = f0_a[l] + lodf * f0_k;
                }
                if (lo_row != NULL) lo_row[l] = lodf;
                if (pf_row != NULL) pf_row[l] = fpost;
                const float ratio = fabsf(fpost) / fm_a[l];
                if (!isfinite(lodf) || !isfinite(fpost) || !isfinite(ratio)) {
                    lerr = merge_err(lerr, BM_ERR_NONFINITE);
                } else {
                    if (ratio > best_r || (ratio == best_r && l < best_l)) {
                        best_r = ratio;
                        best_l = l;
                    }
                    if (ratio > 1.0f) ovf++;
                    const double rd = (double)ratio;
                    pi_sum += 0.5 * rd * rd;
                }
            }
            const float sev_f = (float)pi_sum;
            if (!isfinite(sev_f)) lerr = merge_err(lerr, BM_ERR_NONFINITE);
            c->max_loading_out[oi] = best_r < 0.0f ? 0.0f : best_r;
            c->worst_branch_out[oi] = best_l;
            c->overload_count_out[oi] = ovf;
            c->severity_out[oi] = sev_f;
        } else {
            // Multi-scenario fused pass reusing LODF across all scenarios.
            for (uint32_t s = 0u; s < b_cnt; s++) {
                const size_t so = (size_t)s * k_cnt + oi;
                c->max_loading_out[so] = -1.0f;
                c->worst_branch_out[so] = 0u;
                c->overload_count_out[so] = 0u;
                c->severity_out[so] = 0.0f;
            }
            float *lo_row =
                c->lodf_out != NULL ? (c->lodf_out + (size_t)oi * m) : NULL;
            for (uint32_t l = 0u; l < m; l++) {
                const float lodf =
                    (l == k) ? -1.0f
                             : ((c->br_b[l] *
                                 (zk[c->br_from[l]] - zk[c->br_to[l]])) /
                                denom);
                if (lo_row != NULL) lo_row[l] = lodf;
                if (!isfinite(lodf)) {
                    lerr = merge_err(lerr, BM_ERR_NONFINITE);
                    continue;
                }
                const float fmax_l = c->br_fmax[l];
                for (uint32_t s = 0u; s < b_cnt; s++) {
                    const size_t so = (size_t)s * k_cnt + oi;
                    const float *bf = c->base_flow + (size_t)s * m;
                    const float fpost =
                        (l == k) ? 0.0f : (bf[l] + lodf * bf[k]);
                    if (c->post_flow_out != NULL) {
                        c->post_flow_out[so * m + l] = fpost;
                    }
                    const float ratio = fabsf(fpost) / fmax_l;
                    if (!isfinite(fpost) || !isfinite(ratio)) {
                        lerr = merge_err(lerr, BM_ERR_NONFINITE);
                    } else {
                        if (ratio > c->max_loading_out[so]) {
                            c->max_loading_out[so] = ratio;
                            c->worst_branch_out[so] = l;
                        }
                        if (ratio > 1.0f) c->overload_count_out[so]++;
                        c->severity_out[so] += 0.5f * ratio * ratio;
                        if (!isfinite(c->severity_out[so])) {
                            lerr = merge_err(lerr, BM_ERR_NONFINITE);
                        }
                    }
                }
            }
            for (uint32_t s = 0u; s < b_cnt; s++) {
                const size_t so = (size_t)s * k_cnt + oi;
                if (c->max_loading_out[so] < 0.0f) c->max_loading_out[so] = 0.0f;
            }
        }
    }
    if (lerr != BM_OK) atomic_record_err(&c->err, lerr);
}

HIDDEN bm_status bm_power_cpu_cont_range(
    const bm_power_cont_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *outage_idx, const float *base_flow,
    uint32_t o_lo, uint32_t o_hi, float *max_loading_out,
    uint32_t *worst_branch_out, uint32_t *overload_count_out,
    float *severity_out, uint32_t *is_island_out, float *lodf_out,
    float *post_flow_out, uint32_t threads)
{
    if (o_lo >= o_hi) return BM_OK;
    cont_range_ctx ctx = {desc,
                          br_from,
                          br_to,
                          br_b,
                          br_fmax,
                          x_bus,
                          outage_idx,
                          base_flow,
                          o_lo,
                          o_hi,
                          max_loading_out,
                          worst_branch_out,
                          overload_count_out,
                          severity_out,
                          is_island_out,
                          lodf_out,
                          post_flow_out,
                          0};
    const uint32_t span = o_hi - o_lo;
    uint32_t chunks = threads;
    if (span >= threads * 4u) chunks = threads * 4u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > span) chunks = span;
    if (threads <= 1u || chunks <= 1u) {
        cont_range_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(cont_range_worker, &ctx, threads, chunks);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_power_contingency_n1_f32(
    const bm_power_cont_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *outage_idx, const float *base_flow,
    float *max_loading_out, uint32_t *worst_branch_out,
    uint32_t *overload_count_out, float *severity_out, uint32_t *is_island_out,
    float *lodf_out, float *post_flow_out, const bm_power_params *params,
    bm_power_info *info)
{
    bm_status st = bm_power_cont_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    if (br_from == NULL || br_to == NULL || br_b == NULL || br_fmax == NULL ||
        x_bus == NULL || outage_idx == NULL || base_flow == NULL ||
        max_loading_out == NULL || worst_branch_out == NULL ||
        overload_count_out == NULL || severity_out == NULL ||
        is_island_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n = desc->n_buses;
    const size_t m = desc->n_branches;
    const size_t k = desc->n_outages;
    const size_t b = desc->n_scenarios;
    const size_t bk = b * k;
    const pwr_ptr_range outs[] = {
        {max_loading_out, bk * sizeof(float)},
        {worst_branch_out, bk * sizeof(uint32_t)},
        {overload_count_out, bk * sizeof(uint32_t)},
        {severity_out, bk * sizeof(float)},
        {is_island_out, k * sizeof(uint32_t)},
        {lodf_out, lodf_out ? (k * m * sizeof(float)) : 0u},
        {post_flow_out, post_flow_out ? (bk * m * sizeof(float)) : 0u},
    };
    const pwr_ptr_range ins[] = {
        {br_from, m * sizeof(uint32_t)},
        {br_to, m * sizeof(uint32_t)},
        {br_b, m * sizeof(float)},
        {br_fmax, m * sizeof(float)},
        {x_bus, n * n * sizeof(float)},
        {outage_idx, k * sizeof(uint32_t)},
        {base_flow, b * m * sizeof(float)},
    };
    if (check_ptr_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                           sizeof ins / sizeof ins[0])) {
        return BM_ERR_ARG;
    }
    st = bm_power_validate_cont(desc, br_from, br_to, br_b, br_fmax, x_bus,
                                outage_idx, base_flow);
    if (st != BM_OK) return st;

    const uint32_t threads =
        resolve_threads(params, (uint64_t)bk * m * 8ull);
    st = bm_power_cpu_cont_range(
        desc, br_from, br_to, br_b, br_fmax, x_bus, outage_idx, base_flow, 0u,
        desc->n_outages, max_loading_out, worst_branch_out, overload_count_out,
        severity_out, is_island_out, lodf_out, post_flow_out, threads);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->n_outages;
        vec_stats_f32(max_loading_out, bk, &info->output_rms,
                      &info->output_peak);
        uint32_t isls = 0u, ovf_sc = 0u;
        double max_lr = 0.0;
        for (size_t i = 0u; i < k; i++) {
            isls += is_island_out[i] != 0u ? 1u : 0u;
        }
        for (size_t i = 0u; i < bk; i++) {
            if ((double)max_loading_out[i] > max_lr) {
                max_lr = (double)max_loading_out[i];
            }
            if (overload_count_out[i] > 0u) ovf_sc++;
        }
        info->island_count = isls;
        info->overloaded_scenarios = ovf_sc;
        info->max_loading_ratio = max_lr;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched DC Optimal Power Flow (DC-OPF) & Exact LMPs
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_power_validate_dcopf(
    const bm_power_dcopf_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *gen_bus, const float *gen_c2,
    const float *gen_c1, const float *p_min, const float *p_max,
    const float *p_load)
{
    bm_status err = BM_OK;
    const uint32_t n = desc->n_buses;
    const uint32_t m = desc->n_branches;
    const uint32_t g = desc->n_gens;
    const uint32_t b = desc->n_scenarios;
    for (uint32_t l = 0u; l < m; l++) {
        if (!isfinite(br_b[l]) || !isfinite(br_fmax[l])) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else if (br_b[l] == 0.0f || br_fmax[l] <= 0.0f) {
            err = merge_err(err, BM_ERR_RANGE);
        }
        if (br_from[l] >= n || br_to[l] >= n || br_from[l] == br_to[l]) {
            err = merge_err(err, BM_ERR_RANGE);
        }
    }
    const size_t nn = (size_t)n * n;
    for (size_t i = 0u; i < nn; i++) {
        if (!isfinite(x_bus[i])) err = merge_err(err, BM_ERR_NONFINITE);
    }
    for (uint32_t k = 0u; k < g; k++) {
        if (!isfinite(gen_c2[k]) || !isfinite(gen_c1[k])) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else if (gen_c2[k] < 0.0f) {
            err = merge_err(err, BM_ERR_RANGE);
        }
        if (gen_bus[k] >= n) err = merge_err(err, BM_ERR_RANGE);
    }
    const size_t bg = (size_t)b * g;
    for (size_t i = 0u; i < bg; i++) {
        if (!isfinite(p_min[i]) || !isfinite(p_max[i])) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else if (p_min[i] > p_max[i]) {
            err = merge_err(err, BM_ERR_RANGE);
        }
    }
    const size_t bn = (size_t)b * n;
    for (size_t i = 0u; i < bn; i++) {
        if (!isfinite(p_load[i])) err = merge_err(err, BM_ERR_NONFINITE);
    }
    return err;
}

typedef struct dcopf_prep_data {
    uint32_t n, m, g, nc; // nc = m + 1
    float p_scale;
    float c_scale;
    float w_eq;
    float rho;
    float sigma;
    float alpha;
    float *c2_s;    // [g]
    float *c1_s;    // [g]
    float *a_con;   // [nc * g] row-major
    float *q_inv;   // [g * g] row-major
    float *m_at;    // [g * nc] row-major: Q_inv * A_con^T
} dcopf_prep_data;

static void dcopf_prep_free(dcopf_prep_data *p)
{
    free(p->c2_s);
    free(p->c1_s);
    free(p->a_con);
    free(p->q_inv);
    free(p->m_at);
    memset(p, 0, sizeof *p);
}

static bm_status dcopf_prep_build(
    const bm_power_dcopf_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *gen_bus, const float *gen_c2,
    const float *gen_c1, const float *p_min, const float *p_max,
    const float *p_load, dcopf_prep_data *out)
{
    memset(out, 0, sizeof *out);
    const uint32_t n = desc->n_buses;
    const uint32_t m = desc->n_branches;
    const uint32_t g = desc->n_gens;
    const uint32_t b = desc->n_scenarios;
    const uint32_t nc = m + 1u;
    out->n = n;
    out->m = m;
    out->g = g;
    out->nc = nc;

    float32x4_t v_ps = vdupq_n_f32(0.0f);
    const size_t bg = (size_t)b * g;
    size_t idx = 0u;
    for (; idx + 4u <= bg; idx += 4u) {
        v_ps = vmaxq_f32(
            v_ps, vmaxq_f32(vabsq_f32(vld1q_f32(p_min + idx)),
                            vabsq_f32(vld1q_f32(p_max + idx))));
    }
    float ps = vmaxvq_f32(v_ps);
    for (; idx < bg; idx++) {
        ps = fmaxf(ps, fmaxf(fabsf(p_min[idx]), fabsf(p_max[idx])));
    }
    const size_t bn = (size_t)b * n;
    v_ps = vdupq_n_f32(ps);
    idx = 0u;
    for (; idx + 4u <= bn; idx += 4u) {
        v_ps = vmaxq_f32(v_ps, vabsq_f32(vld1q_f32(p_load + idx)));
    }
    ps = vmaxvq_f32(v_ps);
    for (; idx < bn; idx++) ps = fmaxf(ps, fabsf(p_load[idx]));
    if (ps <= 0.0f) {
        for (uint32_t l = 0u; l < m; l++) ps = fmaxf(ps, fabsf(br_fmax[l]));
    }
    if (ps <= 0.0f) ps = 1.0f;

    float cs = 0.0f;
    for (uint32_t k = 0u; k < g; k++) {
        cs = fmaxf(cs, fabsf(gen_c1[k]));
        const float c2p = fabsf(gen_c2[k]) * ps;
        if (isfinite(c2p)) cs = fmaxf(cs, c2p);
    }
    if (cs <= 0.0f) cs = 1.0f;

    out->p_scale = ps;
    out->c_scale = cs;
    out->w_eq = 2.0f / sqrtf((float)g);
    out->rho = desc->rho > 0.0f ? desc->rho : 2.0f;
    out->sigma = 0.05f;
    out->alpha = desc->alpha > 0.0f ? desc->alpha : 1.6f;

    out->c2_s = (float *)malloc((size_t)g * sizeof(float));
    out->c1_s = (float *)malloc((size_t)g * sizeof(float));
    out->a_con = (float *)malloc((size_t)nc * g * sizeof(float));
    out->q_inv = (float *)malloc((size_t)g * g * sizeof(float));
    out->m_at = (float *)malloc((size_t)g * nc * sizeof(float));
    float *q_work =
        (float *)pwr_tls_get((2u * (size_t)g * g + 16u) * sizeof(float));
    if (!out->c2_s || !out->c1_s || !out->a_con || !out->q_inv || !out->m_at ||
        !q_work) {
        dcopf_prep_free(out);
        return BM_ERR_MEMORY;
    }
    float *q_admm = q_work;
    float *q_sc = q_work + (size_t)g * g;

    for (uint32_t k = 0u; k < g; k++) {
        out->c2_s[k] = (float)(((double)gen_c2[k] * (double)ps) / (double)cs);
        out->c1_s[k] = (float)((double)gen_c1[k] / (double)cs);
        out->a_con[k] = out->w_eq;
    }
    for (uint32_t l = 0u; l < m; l++) {
        const uint32_t fl = br_from[l], tl = br_to[l];
        const float bl = br_b[l];
        float *row = out->a_con + (size_t)(l + 1u) * g;
        for (uint32_t k = 0u; k < g; k++) {
            const uint32_t bgk = gen_bus[k];
            const float h = bl * (x_bus[(size_t)fl * n + bgk] -
                                  x_bus[(size_t)tl * n + bgk]);
            row[k] = h;
            if (!isfinite(h)) {
                dcopf_prep_free(out);
                return BM_ERR_NONFINITE;
            }
        }
    }
    // Q_admm = diag(c2_s + sigma) + rho * A_con^T A_con (NEON SPD Cholesky).
    memset(q_admm, 0, (size_t)g * g * sizeof(float));
    for (uint32_t i = 0u; i < g; i++) {
        q_admm[(size_t)i * g + i] = out->c2_s[i] + out->sigma;
    }
    const float rho_f = out->rho;
    for (uint32_t r = 0u; r < nc; r++) {
        const float *ar = out->a_con + (size_t)r * g;
        for (uint32_t i = 0u; i < g; i++) {
            const float ai = rho_f * ar[i];
            if (ai == 0.0f) continue;
            float *qi = q_admm + (size_t)i * g;
            const float32x4_t vai = vdupq_n_f32(ai);
            uint32_t j = 0u;
            for (; j + 4u <= g; j += 4u) {
                vst1q_f32(qi + j, vfmaq_f32(vld1q_f32(qi + j), vai,
                                            vld1q_f32(ar + j)));
            }
            for (; j < g; j++) qi[j] += ai * ar[j];
        }
    }
    const int inv_ok = dense_invert_sym_fast_f32(q_admm, g, q_sc, out->q_inv);
    if (inv_ok <= 0) {
        dcopf_prep_free(out);
        return inv_ok < 0 ? BM_ERR_NONFINITE : BM_ERR_RANGE;
    }
    // M_At[g x nc] = Q_inv[g x g] * A_con^T[g x nc] (NEON dot products).
    for (uint32_t i = 0u; i < g; i++) {
        const float *qi = out->q_inv + (size_t)i * g;
        float *mi = out->m_at + (size_t)i * nc;
        for (uint32_t r = 0u; r < nc; r++) {
            const float *ar = out->a_con + (size_t)r * g;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= g; k += 4u) {
                acc = vfmaq_f32(acc, vld1q_f32(qi + k), vld1q_f32(ar + k));
            }
            float s = vaddvq_f32(acc);
            for (; k < g; k++) s += qi[k] * ar[k];
            if (!isfinite(s)) {
                dcopf_prep_free(out);
                return BM_ERR_NONFINITE;
            }
            mi[r] = s;
        }
    }
    return BM_OK;
}

// Host-side NEON DC-OPF prep for shared-memory GPU TG-SRAM execution:
// validates all inputs, computes p_scale/c_scale, builds Q_admm, NEON-inverts
// Q_inv, and writes coalesced M_At_T[nc, g] and A_con_T[g, nc] (~25 us vs ~600 us!).
HIDDEN bm_status bm_power_dcopf_prep_host(
    const bm_power_dcopf_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *gen_bus, const float *gen_c2,
    const float *gen_c1, const float *p_min, const float *p_max,
    const float *p_load, int do_val, float *meta_f_out, float *c1_s_out,
    float *q_inv_out, float *m_at_t_out, float *a_con_t_out)
{
    bm_status err = BM_OK;
    const uint32_t n = desc->n_buses, m = desc->n_branches;
    const uint32_t g = desc->n_gens, b = desc->n_scenarios;
    const uint32_t nc = m + 1u;

    float fm_max = 0.0f;
    for (uint32_t l = 0u; l < m; l++) {
        const float bl = br_b[l], fl = br_fmax[l];
        if (!isfinite(bl) || !isfinite(fl)) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else {
            if (bl == 0.0f || fl <= 0.0f) err = merge_err(err, BM_ERR_RANGE);
            if (fl > fm_max) fm_max = fl;
        }
        if (br_from[l] >= n || br_to[l] >= n || br_from[l] == br_to[l]) {
            err = merge_err(err, BM_ERR_RANGE);
        }
    }
    if (do_val) {
        const size_t nn = (size_t)n * n;
        const uint32_t nt = resolve_threads(NULL, (uint64_t)nn * 4ull);
        err = merge_err(err, scan_arrays_nonfin_parallel(&x_bus, 1u, nn, nt));
    }
    float c1_max = 0.0f, c2_max = 0.0f;
    for (uint32_t k = 0u; k < g; k++) {
        const float v2 = gen_c2[k], v1 = gen_c1[k];
        if (!isfinite(v2) || !isfinite(v1)) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else {
            if (v2 < 0.0f) err = merge_err(err, BM_ERR_RANGE);
            const float a1 = fabsf(v1), a2 = fabsf(v2);
            if (a1 > c1_max) c1_max = a1;
            if (a2 > c2_max) c2_max = a2;
        }
        if (gen_bus[k] >= n) err = merge_err(err, BM_ERR_RANGE);
    }

    const float32x4_t v_inf = vdupq_n_f32(INFINITY);
    uint32x4_t fin_ok = vdupq_n_u32(0xFFFFFFFFu);
    uint32x4_t rng_ok = vdupq_n_u32(0xFFFFFFFFu);
    float32x4_t v_ps = vdupq_n_f32(0.0f);
    const size_t bg = (size_t)b * g;
    size_t idx = 0u;
    for (; idx + 4u <= bg; idx += 4u) {
        const float32x4_t lo = vld1q_f32(p_min + idx);
        const float32x4_t hi = vld1q_f32(p_max + idx);
        const float32x4_t alo = vabsq_f32(lo), ahi = vabsq_f32(hi);
        fin_ok = vandq_u32(fin_ok, vcltq_f32(alo, v_inf));
        fin_ok = vandq_u32(fin_ok, vcltq_f32(ahi, v_inf));
        rng_ok = vandq_u32(rng_ok, vcleq_f32(lo, hi));
        v_ps = vmaxq_f32(v_ps, vmaxq_f32(alo, ahi));
    }
    float ps = vmaxvq_f32(v_ps);
    for (; idx < bg; idx++) {
        const float lo = p_min[idx], hi = p_max[idx];
        if (!isfinite(lo) || !isfinite(hi)) err = merge_err(err, BM_ERR_NONFINITE);
        else {
            if (lo > hi) err = merge_err(err, BM_ERR_RANGE);
            ps = fmaxf(ps, fmaxf(fabsf(lo), fabsf(hi)));
        }
    }
    const size_t bn = (size_t)b * n;
    v_ps = vdupq_n_f32(ps);
    idx = 0u;
    for (; idx + 4u <= bn; idx += 4u) {
        const float32x4_t pl = vabsq_f32(vld1q_f32(p_load + idx));
        fin_ok = vandq_u32(fin_ok, vcltq_f32(pl, v_inf));
        v_ps = vmaxq_f32(v_ps, pl);
    }
    ps = vmaxvq_f32(v_ps);
    for (; idx < bn; idx++) {
        const float pl = p_load[idx];
        if (!isfinite(pl)) err = merge_err(err, BM_ERR_NONFINITE);
        else ps = fmaxf(ps, fabsf(pl));
    }
    if (vminvq_u32(fin_ok) == 0u) err = merge_err(err, BM_ERR_NONFINITE);
    else if (vminvq_u32(rng_ok) == 0u) err = merge_err(err, BM_ERR_RANGE);
    if (err != BM_OK) return err;

    if (ps <= 0.0f) ps = fm_max;
    if (ps <= 0.0f) ps = 1.0f;
    float cs = c1_max;
    const float c2p = c2_max * ps;
    if (isfinite(c2p) && c2p > cs) cs = c2p;
    if (cs <= 0.0f) cs = 1.0f;

    const float w_eq = 2.0f / sqrtf((float)g);
    const float rho = desc->rho > 0.0f ? desc->rho : 2.0f;
    const float sigma = 0.05f;
    const float alpha = desc->alpha > 0.0f ? desc->alpha : 1.6f;
    meta_f_out[0] = ps;
    meta_f_out[1] = cs;
    meta_f_out[2] = w_eq;
    meta_f_out[3] = rho;
    meta_f_out[4] = sigma;
    meta_f_out[5] = alpha;

    const size_t work_f = (size_t)nc * g + 2u * (size_t)g * g + (size_t)g + 16u;
    float *work = (float *)pwr_tls_get(work_f * sizeof(float));
    if (work == NULL) return BM_ERR_MEMORY;
    float *a_con = work;
    float *q_admm = a_con + (size_t)nc * g;
    float *q_sc = q_admm + (size_t)g * g;
    float *c2_s = q_sc + (size_t)g * g;

    for (uint32_t k = 0u; k < g; k++) {
        c2_s[k] = (float)(((double)gen_c2[k] * (double)ps) / (double)cs);
        c1_s_out[k] = (float)((double)gen_c1[k] / (double)cs);
        a_con[k] = w_eq;
        a_con_t_out[(size_t)k * nc + 0u] = w_eq;
    }
    for (uint32_t l = 0u; l < m; l++) {
        const uint32_t fl = br_from[l], tl = br_to[l];
        const float bl = br_b[l];
        float *row = a_con + (size_t)(l + 1u) * g;
        for (uint32_t k = 0u; k < g; k++) {
            const uint32_t bgk = gen_bus[k];
            const float h = bl * (x_bus[(size_t)fl * n + bgk] -
                                  x_bus[(size_t)tl * n + bgk]);
            if (!isfinite(h)) return BM_ERR_NONFINITE;
            row[k] = h;
            a_con_t_out[(size_t)k * nc + (l + 1u)] = h;
        }
    }
    // Q_admm = diag(c2_s + sigma) + rho * A_con^T A_con (NEON vectorized).
    memset(q_admm, 0, (size_t)g * g * sizeof(float));
    for (uint32_t i = 0u; i < g; i++) {
        q_admm[(size_t)i * g + i] = c2_s[i] + sigma;
    }
    for (uint32_t r = 0u; r < nc; r++) {
        const float *ar = a_con + (size_t)r * g;
        for (uint32_t i = 0u; i < g; i++) {
            const float ai = rho * ar[i];
            if (ai == 0.0f) continue;
            float *qi = q_admm + (size_t)i * g;
            const float32x4_t vai = vdupq_n_f32(ai);
            uint32_t j = 0u;
            for (; j + 4u <= g; j += 4u) {
                vst1q_f32(qi + j, vfmaq_f32(vld1q_f32(qi + j), vai,
                                            vld1q_f32(ar + j)));
            }
            for (; j < g; j++) qi[j] += ai * ar[j];
        }
    }
    const int inv_ok = dense_invert_sym_fast_f32(q_admm, g, q_sc, q_inv_out);
    if (inv_ok < 0) return BM_ERR_NONFINITE;
    if (inv_ok == 0) return BM_ERR_RANGE;

    // M_At_T[r, i] = sum_k Q_inv[i, k] * A_con[r, k] = (A_con * Q_inv^T)[r, i]
    for (uint32_t r = 0u; r < nc; r++) {
        const float *ar = a_con + (size_t)r * g;
        float *mr = m_at_t_out + (size_t)r * g;
        for (uint32_t i = 0u; i < g; i++) {
            const float *qi = q_inv_out + (size_t)i * g;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= g; k += 4u) {
                acc = vfmaq_f32(acc, vld1q_f32(qi + k), vld1q_f32(ar + k));
            }
            float sum = vaddvq_f32(acc);
            for (; k < g; k++) sum += qi[k] * ar[k];
            if (!isfinite(sum)) return BM_ERR_NONFINITE;
            mr[i] = sum;
        }
    }
    return BM_OK;
}

typedef struct dcopf_range_ctx {
    const bm_power_dcopf_desc *desc;
    const dcopf_prep_data *prep;
    const uint32_t *br_from;
    const uint32_t *br_to;
    const float *br_b;
    const float *br_fmax;
    const float *x_bus;
    const uint32_t *gen_bus;
    const float *gen_c2;
    const float *gen_c1;
    const float *p_min;
    const float *p_max;
    const float *p_load;
    uint32_t s_lo;
    uint32_t s_hi;
    float *pg_out;
    float *theta_out;
    float *flow_out;
    float *lmp_out;
    uint32_t *congested_out;
    float *obj_out;
    float *primal_res_out;
    float *dual_res_out;
    uint32_t *converged_out;
    _Atomic int err;
} dcopf_range_ctx;

static void dcopf_range_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    dcopf_range_ctx *c = (dcopf_range_ctx *)arg;
    const uint32_t total = c->s_hi - c->s_lo;
    const uint32_t a = c->s_lo + (uint32_t)(((uint64_t)total * idx) / chunks);
    const uint32_t b =
        c->s_lo + (uint32_t)(((uint64_t)total * (idx + 1u)) / chunks);
    if (a >= b) return;

    const bm_power_dcopf_desc *d = c->desc;
    const dcopf_prep_data *pr = c->prep;
    const uint32_t n = d->n_buses;
    const uint32_t m = d->n_branches;
    const uint32_t g = d->n_gens;
    const uint32_t nc = pr->nc;
    const float ps = pr->p_scale;
    const float cs = pr->c_scale;
    const float rho = pr->rho;
    const float sigma = pr->sigma;
    const float alpha = pr->alpha;
    const float oma = 1.0f - alpha;

    const size_t n_floats = (size_t)g * 6u + (size_t)nc * 6u + (size_t)n * 3u;
    float *buf = (float *)pwr_tls_get(n_floats * sizeof(float));
    if (buf == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    float *fp = buf;
    float *p_lo = fp; fp += g;
    float *p_hi = fp; fp += g;
    float *zp = fp; fp += g;
    float *yp = fp; fp += g;
    float *pt = fp; fp += g;
    float *rhs_p = fp; fp += g;
    float *l_con = fp; fp += nc;
    float *u_con = fp; fp += nc;
    float *z_con = fp; fp += nc;
    float *y_con = fp; fp += nc;
    float *vt = fp; fp += nc;
    float *rhs_v = fp; fp += nc;
    float *th_load = fp; fp += n;
    float *p_net = fp; fp += n;
    float *q_cong = fp; fp += n;

    bm_status lerr = BM_OK;
    for (uint32_t s = a; s < b; s++) {
        const float *pmin_s = c->p_min + (size_t)s * g;
        const float *pmax_s = c->p_max + (size_t)s * g;
        const float *pl_s = c->p_load + (size_t)s * n;

        // Compute theta_load = X_bus * (p_load / ps) and total demand.
        double ptot_d = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            p_net[i] = pl_s[i] / ps;
            ptot_d += (double)p_net[i];
        }
        neon_matvec_f32(c->x_bus, p_net, th_load, n, n);

        // Bounds for row 0 (equality) and rows 1..M (line thermal limits).
        const float eq_rhs = pr->w_eq * (float)ptot_d;
        l_con[0] = eq_rhs;
        u_con[0] = eq_rhs;
        for (uint32_t l = 0u; l < m; l++) {
            const float fload =
                c->br_b[l] * (th_load[c->br_from[l]] - th_load[c->br_to[l]]);
            const float fm = c->br_fmax[l] / ps;
            l_con[l + 1u] = fload - fm;
            u_con[l + 1u] = fload + fm;
        }
        for (uint32_t k = 0u; k < g; k++) {
            p_lo[k] = pmin_s[k] / ps;
            p_hi[k] = pmax_s[k] / ps;
            zp[k] = 0.5f * (p_lo[k] + p_hi[k]);
            yp[k] = 0.0f;
        }
        memset(y_con, 0, (size_t)nc * sizeof(float));
        neon_matvec_f32(pr->a_con, zp, z_con, nc, g);
        for (uint32_t r = 0u; r < nc; r++) {
            float v = z_con[r];
            if (v < l_con[r]) v = l_con[r];
            if (v > u_con[r]) v = u_con[r];
            z_con[r] = v;
        }

        uint32_t conv = 0u;
        int nonfin = 0;
        for (uint32_t it = 0u; it < d->max_iters; it++) {
            // rhs_p = sigma * zp - yp - c1_s; rhs_v = rho * z_con - y_con
            for (uint32_t k = 0u; k < g; k++) {
                rhs_p[k] = sigma * zp[k] - yp[k] - pr->c1_s[k];
            }
            for (uint32_t r = 0u; r < nc; r++) {
                rhs_v[r] = rho * z_con[r] - y_con[r];
            }
            // pt = Q_inv * rhs_p + M_At * rhs_v
            for (uint32_t k = 0u; k < g; k++) {
                const float *qk = pr->q_inv + (size_t)k * g;
                const float *mk = pr->m_at + (size_t)k * nc;
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                uint32_t j = 0u;
                for (; j + 4u <= g; j += 4u) {
                    acc0 = vfmaq_f32(acc0, vld1q_f32(qk + j),
                                     vld1q_f32(rhs_p + j));
                }
                float sum = vaddvq_f32(acc0);
                for (; j < g; j++) sum += qk[j] * rhs_p[j];

                float32x4_t acc1 = vdupq_n_f32(0.0f);
                uint32_t r = 0u;
                for (; r + 4u <= nc; r += 4u) {
                    acc1 = vfmaq_f32(acc1, vld1q_f32(mk + r),
                                     vld1q_f32(rhs_v + r));
                }
                sum += vaddvq_f32(acc1);
                for (; r < nc; r++) sum += mk[r] * rhs_v[r];
                pt[k] = sum;
            }
            // vt = A_con * pt
            neon_matvec_f32(pr->a_con, pt, vt, nc, g);

            // Over-relaxed updates + check residuals every 16 iterations.
            const int check =
                ((it & 15u) == 15u) || (it + 1u == d->max_iters);
            float pres = 0.0f, dres = 0.0f;
            for (uint32_t k = 0u; k < g; k++) {
                const float z_old = zp[k];
                const float ph = alpha * pt[k] + oma * z_old;
                float zn = ph + yp[k] / sigma;
                if (!isfinite(zn)) {
                    nonfin = 1;
                    break;
                }
                if (zn < p_lo[k]) zn = p_lo[k];
                if (zn > p_hi[k]) zn = p_hi[k];
                yp[k] += sigma * (ph - zn);
                zp[k] = zn;
                if (check) {
                    const float rp = fabsf(pt[k] - zn);
                    const float rd = sigma * fabsf(zn - z_old);
                    if (rp > pres) pres = rp;
                    if (rd > dres) dres = rd;
                }
            }
            if (nonfin) break;
            for (uint32_t r = 0u; r < nc; r++) {
                const float z_old = z_con[r];
                const float vh = alpha * vt[r] + oma * z_old;
                float zn = vh + y_con[r] / rho;
                if (!isfinite(zn)) {
                    nonfin = 1;
                    break;
                }
                if (zn < l_con[r]) zn = l_con[r];
                if (zn > u_con[r]) zn = u_con[r];
                y_con[r] += rho * (vh - zn);
                z_con[r] = zn;
                if (check) {
                    const float rp = fabsf(vt[r] - zn);
                    const float rd = rho * fabsf(zn - z_old);
                    if (rp > pres) pres = rp;
                    if (rd > dres) dres = rd;
                }
            }
            if (nonfin) break;
            if (check && pres <= d->tol * 0.05f && dres <= d->tol * 0.05f) {
                conv = 1u;
                break;
            }
        }

        float *pg_o = c->pg_out + (size_t)s * g;
        float *th_o = c->theta_out + (size_t)s * n;
        float *fl_o = c->flow_out + (size_t)s * m;
        float *lmp_o = c->lmp_out + (size_t)s * n;
        uint32_t *cong_o = c->congested_out + (size_t)s * m;

        if (nonfin) {
            lerr = merge_err(lerr, BM_ERR_NONFINITE);
            c->obj_out[s] = NAN;
            c->primal_res_out[s] = NAN;
            c->dual_res_out[s] = NAN;
            c->converged_out[s] = 0u;
            continue;
        }

        // Recover exact physical dispatch, angles, flows, LMPs, and KKT residuals.
        memset(p_net, 0, (size_t)n * sizeof(float));
        double sum_pg = 0.0, sum_pd = 0.0, obj_d = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            p_net[i] = -pl_s[i];
            sum_pd += (double)pl_s[i];
        }
        float p_res = 0.0f;
        for (uint32_t k = 0u; k < g; k++) {
            const float pgk = zp[k] * ps;
            pg_o[k] = pgk;
            p_net[c->gen_bus[k]] += pgk;
            sum_pg += (double)pgk;
            obj_d += 0.5 * (double)c->gen_c2[k] * (double)pgk * (double)pgk +
                     (double)c->gen_c1[k] * (double)pgk;
            const float lo_v = (pmin_s[k] - pgk) / ps;
            const float hi_v = (pgk - pmax_s[k]) / ps;
            if (lo_v > p_res) p_res = lo_v;
            if (hi_v > p_res) p_res = hi_v;
        }
        const float bal_v = (float)(fabs(sum_pg - sum_pd) / (double)ps);
        if (bal_v > p_res) p_res = bal_v;

        // Exact angles theta = X_bus * p_net (slack_bus angle == 0).
        neon_matvec_f32(c->x_bus, p_net, th_o, n, n);
        th_o[d->slack_bus] = 0.0f;

        // Exact branch flows & congestion flags + congestion nodal injection.
        memset(q_cong, 0, (size_t)n * sizeof(float));
        const float tol_c = fmaxf(d->tol * 2.0f, 1e-4f);
        for (uint32_t l = 0u; l < m; l++) {
            const uint32_t fl = c->br_from[l], tl = c->br_to[l];
            const float flow = c->br_b[l] * (th_o[fl] - th_o[tl]);
            fl_o[l] = flow;
            const float fm = c->br_fmax[l];
            const float viol = (fabsf(flow) - fm) / ps;
            if (viol > p_res) p_res = viol;
            const float eta_norm = y_con[l + 1u];
            const float eta = eta_norm * cs;
            uint32_t cf = 0u;
            if (eta_norm > tol_c || flow >= fm - tol_c * ps) {
                cf = eta_norm > tol_c ? 1u : 0u;
            } else if (eta_norm < -tol_c || flow <= -fm + tol_c * ps) {
                cf = eta_norm < -tol_c ? 2u : 0u;
            }
            cong_o[l] = cf;
            const float be = c->br_b[l] * eta;
            q_cong[fl] += be;
            q_cong[tl] -= be;
        }

        // Exact LMP: lmp_i = lambda_sys - (X_bus * q_cong)_i
        const float lam_sys = (-pr->w_eq * y_con[0]) * cs;
        neon_matvec_f32(c->x_bus, q_cong, lmp_o, n, n);
        for (uint32_t i = 0u; i < n; i++) {
            lmp_o[i] = lam_sys - lmp_o[i];
            if (!isfinite(lmp_o[i]) || !isfinite(th_o[i])) nonfin = 1;
        }

        // Exact KKT dual stationarity & complementarity residual.
        float d_res = 0.0f;
        for (uint32_t k = 0u; k < g; k++) {
            const float pgk = pg_o[k];
            const float ypk = yp[k] * cs;
            const float mu_hi = ypk > 0.0f ? ypk : 0.0f;
            const float mu_lo = ypk < 0.0f ? -ypk : 0.0f;
            const float stat =
                fabsf(c->gen_c2[k] * pgk + c->gen_c1[k] -
                      lmp_o[c->gen_bus[k]] - mu_lo + mu_hi) /
                cs;
            if (stat > d_res) d_res = stat;
            const float comp_lo =
                fminf(mu_lo / cs, fabsf(pgk - pmin_s[k]) / ps);
            const float comp_hi =
                fminf(mu_hi / cs, fabsf(pmax_s[k] - pgk) / ps);
            if (comp_lo > d_res) d_res = comp_lo;
            if (comp_hi > d_res) d_res = comp_hi;
        }
        const float obj_f = (float)obj_d;
        if (nonfin || !isfinite(obj_f) || !isfinite(p_res) ||
            !isfinite(d_res)) {
            lerr = merge_err(lerr, BM_ERR_NONFINITE);
            c->obj_out[s] = NAN;
            c->primal_res_out[s] = NAN;
            c->dual_res_out[s] = NAN;
            c->converged_out[s] = 0u;
        } else {
            c->obj_out[s] = obj_f;
            c->primal_res_out[s] = p_res;
            c->dual_res_out[s] = d_res;
            c->converged_out[s] = (p_res <= d->tol && d_res <= d->tol) ? 1u : 0u;
            (void)conv;
        }
    }
    if (lerr != BM_OK) atomic_record_err(&c->err, lerr);
}

HIDDEN bm_status bm_power_cpu_dcopf_range(
    const bm_power_dcopf_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *gen_bus, const float *gen_c2,
    const float *gen_c1, const float *p_min, const float *p_max,
    const float *p_load, uint32_t s_lo, uint32_t s_hi, float *pg_out,
    float *theta_out, float *flow_out, float *lmp_out, uint32_t *congested_out,
    float *obj_out, float *primal_res_out, float *dual_res_out,
    uint32_t *converged_out, uint32_t threads)
{
    if (s_lo >= s_hi) return BM_OK;
    dcopf_prep_data prep;
    bm_status st = dcopf_prep_build(desc, br_from, br_to, br_b, br_fmax, x_bus,
                                    gen_bus, gen_c2, gen_c1, p_min, p_max,
                                    p_load, &prep);
    if (st != BM_OK) return st;

    dcopf_range_ctx ctx = {desc,          &prep,     br_from,       br_to,
                           br_b,          br_fmax,   x_bus,         gen_bus,
                           gen_c2,        gen_c1,    p_min,         p_max,
                           p_load,        s_lo,      s_hi,          pg_out,
                           theta_out,     flow_out,  lmp_out,       congested_out,
                           obj_out,       primal_res_out, dual_res_out,
                           converged_out, 0};
    const uint32_t span = s_hi - s_lo;
    uint32_t chunks = threads;
    if (span >= threads * 4u) chunks = threads * 4u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > span) chunks = span;
    if (threads <= 1u || chunks <= 1u) {
        dcopf_range_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(dcopf_range_worker, &ctx, threads, chunks);
    }
    dcopf_prep_free(&prep);
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_power_dcopf_f32(
    const bm_power_dcopf_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *gen_bus, const float *gen_c2,
    const float *gen_c1, const float *p_min, const float *p_max,
    const float *p_load, float *pg_out, float *theta_out, float *flow_out,
    float *lmp_out, uint32_t *congested_out, float *obj_out,
    float *primal_res_out, float *dual_res_out, uint32_t *converged_out,
    const bm_power_params *params, bm_power_info *info)
{
    bm_status st = bm_power_dcopf_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    if (br_from == NULL || br_to == NULL || br_b == NULL || br_fmax == NULL ||
        x_bus == NULL || gen_bus == NULL || gen_c2 == NULL || gen_c1 == NULL ||
        p_min == NULL || p_max == NULL || p_load == NULL || pg_out == NULL ||
        theta_out == NULL || flow_out == NULL || lmp_out == NULL ||
        congested_out == NULL || obj_out == NULL || primal_res_out == NULL ||
        dual_res_out == NULL || converged_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n = desc->n_buses, m = desc->n_branches;
    const size_t g = desc->n_gens, b = desc->n_scenarios;
    const pwr_ptr_range outs[] = {
        {pg_out, b * g * sizeof(float)},
        {theta_out, b * n * sizeof(float)},
        {flow_out, b * m * sizeof(float)},
        {lmp_out, b * n * sizeof(float)},
        {congested_out, b * m * sizeof(uint32_t)},
        {obj_out, b * sizeof(float)},
        {primal_res_out, b * sizeof(float)},
        {dual_res_out, b * sizeof(float)},
        {converged_out, b * sizeof(uint32_t)},
    };
    const pwr_ptr_range ins[] = {
        {br_from, m * sizeof(uint32_t)},
        {br_to, m * sizeof(uint32_t)},
        {br_b, m * sizeof(float)},
        {br_fmax, m * sizeof(float)},
        {x_bus, n * n * sizeof(float)},
        {gen_bus, g * sizeof(uint32_t)},
        {gen_c2, g * sizeof(float)},
        {gen_c1, g * sizeof(float)},
        {p_min, b * g * sizeof(float)},
        {p_max, b * g * sizeof(float)},
        {p_load, b * n * sizeof(float)},
    };
    if (check_ptr_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                           sizeof ins / sizeof ins[0])) {
        return BM_ERR_ARG;
    }
    st = bm_power_validate_dcopf(desc, br_from, br_to, br_b, br_fmax, x_bus,
                                 gen_bus, gen_c2, gen_c1, p_min, p_max, p_load);
    if (st != BM_OK) return st;

    const uint32_t threads =
        resolve_threads(params, (uint64_t)b * g * (m + 1u) * 32ull);
    st = bm_power_cpu_dcopf_range(
        desc, br_from, br_to, br_b, br_fmax, x_bus, gen_bus, gen_c2, gen_c1,
        p_min, p_max, p_load, 0u, desc->n_scenarios, pg_out, theta_out,
        flow_out, lmp_out, congested_out, obj_out, primal_res_out, dual_res_out,
        converged_out, threads);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->n_scenarios;
        vec_stats_f32(pg_out, b * g, &info->output_rms, &info->output_peak);
        double cost = 0.0, mp = 0.0, md = 0.0;
        uint32_t cc = 0u;
        for (size_t s = 0u; s < b; s++) {
            cost += (double)obj_out[s];
            if ((double)primal_res_out[s] > mp) mp = (double)primal_res_out[s];
            if ((double)dual_res_out[s] > md) md = (double)dual_res_out[s];
            cc += converged_out[s] != 0u ? 1u : 0u;
        }
        info->total_dispatch_cost = cost;
        info->max_primal_res = mp;
        info->max_dual_res = md;
        info->converged_count = cc;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Multi-Machine Electromechanical Swing-Equation Transient Stability
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_power_validate_swing(
    const bm_power_swing_desc *desc, const float *m_inertia,
    const float *d_damp, const float *e_mag, const uint32_t *gen_flags,
    const float *y_g_banks, const float *y_b_banks, const float *p_mech,
    const float *delta0, const float *omega0, const float *t_fault,
    const float *t_clear, const uint32_t *pre_bank, const uint32_t *fault_bank,
    const uint32_t *post_bank)
{
    bm_status err = BM_OK;
    const uint32_t g = desc->n_gens;
    const uint32_t b = desc->n_scenarios;
    const uint32_t nb = desc->n_y_banks;
    for (uint32_t i = 0u; i < g; i++) {
        const uint32_t fl = gen_flags != NULL ? gen_flags[i] : 0u;
        if ((fl & ~BM_POWER_GEN_INFINITE) != 0u) {
            err = merge_err(err, BM_ERR_RANGE);
        }
        if (!isfinite(m_inertia[i]) || !isfinite(d_damp[i]) ||
            !isfinite(e_mag[i])) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else {
            const int is_inf = (fl & BM_POWER_GEN_INFINITE) != 0u;
            if ((!is_inf && m_inertia[i] <= 0.0f) ||
                (is_inf && m_inertia[i] < 0.0f) || d_damp[i] < 0.0f ||
                e_mag[i] <= 0.0f) {
                err = merge_err(err, BM_ERR_RANGE);
            }
        }
    }
    const size_t y_tot = (size_t)nb * g * g;
    for (size_t i = 0u; i < y_tot; i++) {
        if (!isfinite(y_g_banks[i]) || !isfinite(y_b_banks[i])) {
            err = merge_err(err, BM_ERR_NONFINITE);
        }
    }
    const size_t bg = (size_t)b * g;
    for (size_t i = 0u; i < bg; i++) {
        if (!isfinite(p_mech[i]) || !isfinite(delta0[i]) ||
            !isfinite(omega0[i])) {
            err = merge_err(err, BM_ERR_NONFINITE);
        }
    }
    for (uint32_t s = 0u; s < b; s++) {
        if (!isfinite(t_fault[s]) || !isfinite(t_clear[s])) {
            err = merge_err(err, BM_ERR_NONFINITE);
        } else if (t_fault[s] < 0.0f || t_clear[s] < t_fault[s]) {
            err = merge_err(err, BM_ERR_RANGE);
        }
        if (pre_bank[s] >= nb || fault_bank[s] >= nb || post_bank[s] >= nb) {
            err = merge_err(err, BM_ERR_RANGE);
        }
    }
    return err;
}

// Evaluates electrical power Pe_i = c_i * sum_j(G_ij c_j - B_ij s_j) +
// s_i * sum_j(G_ij s_j + B_ij c_j) where c_j = E_j cos(d_j), s_j = E_j sin(d_j).
static void swing_eval_pe(uint32_t g, const float *e_mag, const float *yg,
                          const float *yb, const float *delta, float *ec,
                          float *es, float *pe)
{
    polar_to_rect_f32(e_mag, delta, ec, es, g);
    for (uint32_t i = 0u; i < g; i++) {
        const float *gr = yg + (size_t)i * g;
        const float *br = yb + (size_t)i * g;
        float32x4_t r0 = vdupq_n_f32(0.0f);
        float32x4_t i0 = vdupq_n_f32(0.0f);
        uint32_t j = 0u;
        for (; j + 4u <= g; j += 4u) {
            const float32x4_t gv = vld1q_f32(gr + j);
            const float32x4_t bv = vld1q_f32(br + j);
            const float32x4_t cv = vld1q_f32(ec + j);
            const float32x4_t sv = vld1q_f32(es + j);
            r0 = vfmaq_f32(r0, gv, cv);
            r0 = vfmsq_f32(r0, bv, sv);
            i0 = vfmaq_f32(i0, gv, sv);
            i0 = vfmaq_f32(i0, bv, cv);
        }
        float ir = vaddvq_f32(r0);
        float ii = vaddvq_f32(i0);
        for (; j < g; j++) {
            ir += gr[j] * ec[j] - br[j] * es[j];
            ii += gr[j] * es[j] + br[j] * ec[j];
        }
        pe[i] = ec[i] * ir + es[i] * ii;
    }
}

static void swing_substep(bm_power_integ integ, uint32_t g, float h,
                          const float *m_in, const float *d_in,
                          const float *e_mag, const uint32_t *gflags,
                          const float *yg, const float *yb, const float *pm,
                          float *del, float *omg, float *ec, float *es,
                          float *pe, float *k1d, float *k1w, float *k2d,
                          float *k2w, float *k3d, float *k3w, float *tmpd,
                          float *tmpw, int *nonfin)
{
    if (h <= 0.0f) return;
    if (integ == BM_POWER_INTEG_RK4) {
        const float hh = 0.5f * h;
        const float h6 = h / 6.0f;
        // Stage 1
        swing_eval_pe(g, e_mag, yg, yb, del, ec, es, pe);
        for (uint32_t i = 0u; i < g; i++) {
            if (gflags != NULL && (gflags[i] & BM_POWER_GEN_INFINITE) != 0u) {
                k1d[i] = 0.0f; k1w[i] = 0.0f;
                tmpd[i] = del[i]; tmpw[i] = omg[i];
            } else {
                k1d[i] = omg[i];
                k1w[i] = (pm[i] - pe[i] - d_in[i] * omg[i]) / m_in[i];
                tmpd[i] = del[i] + hh * k1d[i];
                tmpw[i] = omg[i] + hh * k1w[i];
            }
        }
        // Stage 2
        swing_eval_pe(g, e_mag, yg, yb, tmpd, ec, es, pe);
        for (uint32_t i = 0u; i < g; i++) {
            if (gflags != NULL && (gflags[i] & BM_POWER_GEN_INFINITE) != 0u) {
                k2d[i] = 0.0f; k2w[i] = 0.0f;
                tmpd[i] = del[i]; tmpw[i] = omg[i];
            } else {
                k2d[i] = tmpw[i];
                k2w[i] = (pm[i] - pe[i] - d_in[i] * tmpw[i]) / m_in[i];
                tmpd[i] = del[i] + hh * k2d[i];
                tmpw[i] = omg[i] + hh * k2w[i];
            }
        }
        // Stage 3
        swing_eval_pe(g, e_mag, yg, yb, tmpd, ec, es, pe);
        for (uint32_t i = 0u; i < g; i++) {
            if (gflags != NULL && (gflags[i] & BM_POWER_GEN_INFINITE) != 0u) {
                k3d[i] = 0.0f; k3w[i] = 0.0f;
                tmpd[i] = del[i]; tmpw[i] = omg[i];
            } else {
                k3d[i] = tmpw[i];
                k3w[i] = (pm[i] - pe[i] - d_in[i] * tmpw[i]) / m_in[i];
                tmpd[i] = del[i] + h * k3d[i];
                tmpw[i] = omg[i] + h * k3w[i];
            }
        }
        // Stage 4 + combine
        swing_eval_pe(g, e_mag, yg, yb, tmpd, ec, es, pe);
        for (uint32_t i = 0u; i < g; i++) {
            if (gflags != NULL && (gflags[i] & BM_POWER_GEN_INFINITE) != 0u) {
                continue;
            }
            const float k4d = tmpw[i];
            const float k4w = (pm[i] - pe[i] - d_in[i] * tmpw[i]) / m_in[i];
            del[i] += h6 * (k1d[i] + 2.0f * k2d[i] + 2.0f * k3d[i] + k4d);
            omg[i] += h6 * (k1w[i] + 2.0f * k2w[i] + 2.0f * k3w[i] + k4w);
            if (!isfinite(del[i]) || !isfinite(omg[i])) *nonfin = 1;
        }
    } else {
        // Symplectic Velocity-Verlet (exact Hamiltonian conservation when D=0, G=0).
        const float hh = 0.5f * h;
        swing_eval_pe(g, e_mag, yg, yb, del, ec, es, pe);
        for (uint32_t i = 0u; i < g; i++) {
            if (gflags != NULL && (gflags[i] & BM_POWER_GEN_INFINITE) != 0u) {
                continue;
            }
            const float acc = (pm[i] - pe[i] - d_in[i] * omg[i]) / m_in[i];
            const float wh = omg[i] + hh * acc;
            omg[i] = wh;
            del[i] += h * wh;
        }
        swing_eval_pe(g, e_mag, yg, yb, del, ec, es, pe);
        for (uint32_t i = 0u; i < g; i++) {
            if (gflags != NULL && (gflags[i] & BM_POWER_GEN_INFINITE) != 0u) {
                continue;
            }
            const float c_d = 1.0f + (hh * d_in[i]) / m_in[i];
            const float num = omg[i] + (hh * (pm[i] - pe[i])) / m_in[i];
            omg[i] = num / c_d;
            if (!isfinite(del[i]) || !isfinite(omg[i])) *nonfin = 1;
        }
    }
}

static float swing_coi_spread(uint32_t g, const float *m_in,
                              const uint32_t *gflags, const float *del,
                              int inf_idx, float m_max)
{
    float d_coi = 0.0f;
    if (inf_idx >= 0) {
        d_coi = del[inf_idx];
    } else {
        double num = 0.0, den = 0.0;
        for (uint32_t i = 0u; i < g; i++) {
            const double w = (double)m_in[i] / (double)m_max;
            num += w * (double)del[i];
            den += w;
        }
        d_coi = den > 0.0 ? (float)(num / den) : 0.0f;
    }
    float sp = 0.0f;
    for (uint32_t i = 0u; i < g; i++) {
        if (gflags != NULL && (gflags[i] & BM_POWER_GEN_INFINITE) != 0u) {
            continue;
        }
        const float v = fabsf(del[i] - d_coi);
        if (v > sp) sp = v;
    }
    return sp;
}

typedef struct swing_range_ctx {
    const bm_power_swing_desc *desc;
    const float *m_inertia;
    const float *d_damp;
    const float *e_mag;
    const uint32_t *gen_flags;
    const float *y_g_banks;
    const float *y_b_banks;
    const float *p_mech;
    const float *delta0;
    const float *omega0;
    const float *t_fault;
    const float *t_clear;
    const uint32_t *pre_bank;
    const uint32_t *fault_bank;
    const uint32_t *post_bank;
    uint32_t s_lo;
    uint32_t s_hi;
    float *delta_out;
    float *omega_out;
    float *delta_traj_out;
    float *max_spread_out;
    float *cct_margin_out;
    float *energy_out;
    uint32_t *stable_out;
    _Atomic int err;
} swing_range_ctx;

static void swing_range_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    swing_range_ctx *c = (swing_range_ctx *)arg;
    const uint32_t total = c->s_hi - c->s_lo;
    const uint32_t a = c->s_lo + (uint32_t)(((uint64_t)total * idx) / chunks);
    const uint32_t b =
        c->s_lo + (uint32_t)(((uint64_t)total * (idx + 1u)) / chunks);
    if (a >= b) return;

    const bm_power_swing_desc *d = c->desc;
    const uint32_t g = d->n_gens;
    const uint32_t ns = d->n_steps;
    const float dt = d->dt;
    const size_t gg = (size_t)g * g;

    int inf_idx = -1;
    float m_max = 0.0f;
    for (uint32_t i = 0u; i < g; i++) {
        if (c->gen_flags != NULL &&
            (c->gen_flags[i] & BM_POWER_GEN_INFINITE) != 0u) {
            if (inf_idx < 0) inf_idx = (int)i;
        } else {
            if (c->m_inertia[i] > m_max) m_max = c->m_inertia[i];
        }
    }
    if (m_max <= 0.0f) m_max = 1.0f;

    float *buf = (float *)pwr_tls_get((size_t)g * 11u * sizeof(float));
    if (buf == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    float *ec = buf;
    float *es = ec + g;
    float *pe = es + g;
    float *k1d = pe + g;
    float *k1w = k1d + g;
    float *k2d = k1w + g;
    float *k2w = k2d + g;
    float *k3d = k2w + g;
    float *k3w = k3d + g;
    float *tmpd = k3w + g;
    float *tmpw = tmpd + g;

    bm_status lerr = BM_OK;
    for (uint32_t s = a; s < b; s++) {
        const size_t base = (size_t)s * g;
        float *del = c->delta_out + base;
        float *omg = c->omega_out + base;
        const float *pm = c->p_mech + base;
        memcpy(del, c->delta0 + base, (size_t)g * sizeof(float));
        memcpy(omg, c->omega0 + base, (size_t)g * sizeof(float));
        if (c->gen_flags != NULL) {
            for (uint32_t i = 0u; i < g; i++) {
                if ((c->gen_flags[i] & BM_POWER_GEN_INFINITE) != 0u) {
                    omg[i] = 0.0f;
                }
            }
        }
        const float tf = c->t_fault[s];
        const float tc = c->t_clear[s];
        const uint32_t bk_pre = c->pre_bank[s];
        const uint32_t bk_flt = c->fault_bank[s];
        const uint32_t bk_pst = c->post_bank[s];

        float max_sp =
            swing_coi_spread(g, c->m_inertia, c->gen_flags, del, inf_idx, m_max);
        int nonfin = 0;
        uint32_t last_bank = bk_pre;

        for (uint32_t step = 0u; step < ns; step++) {
            const float t0 = (float)step * dt;
            const float t1 = (float)(step + 1u) * dt;
            // Up to 3 sub-intervals split at exact tf and tc.
            float ts[4];
            uint32_t nt = 0u;
            ts[nt++] = t0;
            if (tf > t0 && tf < t1) ts[nt++] = tf;
            if (tc > t0 && tc < t1 && tc > ts[nt - 1u]) ts[nt++] = tc;
            ts[nt++] = t1;

            for (uint32_t seg = 0u; seg + 1u < nt; seg++) {
                const float sa = ts[seg], sb = ts[seg + 1u];
                const float h = sb - sa;
                uint32_t bk;
                if (sb <= tf) {
                    bk = bk_pre;
                } else if (sa >= tc || tf == tc) {
                    bk = bk_pst;
                } else {
                    bk = bk_flt;
                }
                last_bank = bk;
                const float *yg = c->y_g_banks + (size_t)bk * gg;
                const float *yb = c->y_b_banks + (size_t)bk * gg;
                swing_substep(d->integ, g, h, c->m_inertia, c->d_damp, c->e_mag,
                              c->gen_flags, yg, yb, pm, del, omg, ec, es, pe,
                              k1d, k1w, k2d, k2w, k3d, k3w, tmpd, tmpw,
                              &nonfin);
                if (nonfin) break;
            }
            if (nonfin) break;
            if (c->delta_traj_out != NULL) {
                memcpy(c->delta_traj_out + ((size_t)s * ns + step) * g, del,
                       (size_t)g * sizeof(float));
            }
            const float sp = swing_coi_spread(g, c->m_inertia, c->gen_flags,
                                              del, inf_idx, m_max);
            if (!isfinite(sp)) {
                nonfin = 1;
                break;
            }
            if (sp > max_sp) max_sp = sp;
        }

        if (nonfin) {
            lerr = merge_err(lerr, BM_ERR_NONFINITE);
            c->max_spread_out[s] = NAN;
            c->cct_margin_out[s] = NAN;
            c->energy_out[s] = NAN;
            c->stable_out[s] = 0u;
        } else {
            // Evaluate Hamiltonian transient energy on last active bank.
            const float *yb = c->y_b_banks + (size_t)last_bank * gg;
            double v_eng = 0.0;
            for (uint32_t i = 0u; i < g; i++) {
                const int is_inf =
                    c->gen_flags != NULL &&
                    (c->gen_flags[i] & BM_POWER_GEN_INFINITE) != 0u;
                if (!is_inf) {
                    v_eng += 0.5 * (double)c->m_inertia[i] * (double)omg[i] *
                                 (double)omg[i] -
                             (double)pm[i] * (double)del[i];
                }
                for (uint32_t j = i + 1u; j < g; j++) {
                    v_eng -= (double)c->e_mag[i] * (double)c->e_mag[j] *
                             (double)yb[(size_t)i * g + j] *
                             cos((double)del[i] - (double)del[j]);
                }
            }
            const float ef = (float)v_eng;
            if (!isfinite(ef)) {
                lerr = merge_err(lerr, BM_ERR_NONFINITE);
            }
            c->max_spread_out[s] = max_sp;
            c->cct_margin_out[s] = POWER_PI_F - max_sp;
            c->energy_out[s] = ef;
            c->stable_out[s] = max_sp < POWER_PI_F ? 1u : 0u;
        }
    }
    if (lerr != BM_OK) atomic_record_err(&c->err, lerr);
}

HIDDEN bm_status bm_power_cpu_swing_range(
    const bm_power_swing_desc *desc, const float *m_inertia,
    const float *d_damp, const float *e_mag, const uint32_t *gen_flags,
    const float *y_g_banks, const float *y_b_banks, const float *p_mech,
    const float *delta0, const float *omega0, const float *t_fault,
    const float *t_clear, const uint32_t *pre_bank, const uint32_t *fault_bank,
    const uint32_t *post_bank, uint32_t s_lo, uint32_t s_hi, float *delta_out,
    float *omega_out, float *delta_traj_out, float *max_spread_out,
    float *cct_margin_out, float *energy_out, uint32_t *stable_out,
    uint32_t threads)
{
    if (s_lo >= s_hi) return BM_OK;
    swing_range_ctx ctx = {desc,       m_inertia,  d_damp,    e_mag,
                           gen_flags,  y_g_banks,  y_b_banks, p_mech,
                           delta0,     omega0,     t_fault,   t_clear,
                           pre_bank,   fault_bank, post_bank, s_lo,
                           s_hi,       delta_out,  omega_out, delta_traj_out,
                           max_spread_out, cct_margin_out, energy_out,
                           stable_out, 0};
    const uint32_t span = s_hi - s_lo;
    uint32_t chunks = threads;
    if (span >= threads * 4u) chunks = threads * 4u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > span) chunks = span;
    if (threads <= 1u || chunks <= 1u) {
        swing_range_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(swing_range_worker, &ctx, threads, chunks);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_power_transient_swing_f32(
    const bm_power_swing_desc *desc, const float *m_inertia,
    const float *d_damp, const float *e_mag, const uint32_t *gen_flags,
    const float *y_g_banks, const float *y_b_banks, const float *p_mech,
    const float *delta0, const float *omega0, const float *t_fault,
    const float *t_clear, const uint32_t *pre_bank, const uint32_t *fault_bank,
    const uint32_t *post_bank, float *delta_out, float *omega_out,
    float *delta_traj_out, float *max_spread_out, float *cct_margin_out,
    float *energy_out, uint32_t *stable_out, const bm_power_params *params,
    bm_power_info *info)
{
    bm_status st = bm_power_swing_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    if (m_inertia == NULL || d_damp == NULL || e_mag == NULL ||
        y_g_banks == NULL || y_b_banks == NULL || p_mech == NULL ||
        delta0 == NULL || omega0 == NULL || t_fault == NULL ||
        t_clear == NULL || pre_bank == NULL || fault_bank == NULL ||
        post_bank == NULL || delta_out == NULL || omega_out == NULL ||
        max_spread_out == NULL || cct_margin_out == NULL ||
        energy_out == NULL || stable_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t g = desc->n_gens, b = desc->n_scenarios;
    const size_t bg = b * g, ns = desc->n_steps;
    const size_t ysz = (size_t)desc->n_y_banks * g * g * sizeof(float);
    const pwr_ptr_range outs[] = {
        {delta_out, bg * sizeof(float)},
        {omega_out, bg * sizeof(float)},
        {delta_traj_out, delta_traj_out ? (bg * ns * sizeof(float)) : 0u},
        {max_spread_out, b * sizeof(float)},
        {cct_margin_out, b * sizeof(float)},
        {energy_out, b * sizeof(float)},
        {stable_out, b * sizeof(uint32_t)},
    };
    const pwr_ptr_range ins[] = {
        {m_inertia, g * sizeof(float)},
        {d_damp, g * sizeof(float)},
        {e_mag, g * sizeof(float)},
        {gen_flags, gen_flags ? g * sizeof(uint32_t) : 0u},
        {y_g_banks, ysz},
        {y_b_banks, ysz},
        {p_mech, bg * sizeof(float)},
        {delta0, bg * sizeof(float)},
        {omega0, bg * sizeof(float)},
        {t_fault, b * sizeof(float)},
        {t_clear, b * sizeof(float)},
        {pre_bank, b * sizeof(uint32_t)},
        {fault_bank, b * sizeof(uint32_t)},
        {post_bank, b * sizeof(uint32_t)},
    };
    if (check_ptr_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                           sizeof ins / sizeof ins[0])) {
        return BM_ERR_ARG;
    }
    st = bm_power_validate_swing(desc, m_inertia, d_damp, e_mag, gen_flags,
                                 y_g_banks, y_b_banks, p_mech, delta0, omega0,
                                 t_fault, t_clear, pre_bank, fault_bank,
                                 post_bank);
    if (st != BM_OK) return st;

    const uint32_t threads =
        resolve_threads(params, (uint64_t)b * g * g * ns * 4ull);
    st = bm_power_cpu_swing_range(
        desc, m_inertia, d_damp, e_mag, gen_flags, y_g_banks, y_b_banks, p_mech,
        delta0, omega0, t_fault, t_clear, pre_bank, fault_bank, post_bank, 0u,
        desc->n_scenarios, delta_out, omega_out, delta_traj_out, max_spread_out,
        cct_margin_out, energy_out, stable_out, threads);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->n_scenarios;
        pair_stats_f32(delta_out, omega_out, bg, &info->output_rms,
                       &info->output_peak);
        uint32_t sc = 0u;
        double msp = 0.0;
        for (size_t s = 0u; s < b; s++) {
            sc += stable_out[s] != 0u ? 1u : 0u;
            if ((double)max_spread_out[s] > msp) msp = (double)max_spread_out[s];
        }
        info->stable_count = sc;
        info->max_angle_spread = msp;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Symmetrical-Component 3-Phase & SLG Short-Circuit Fault Analysis
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_power_validate_sc_1d(
    const bm_power_sc_desc *desc, const float *z0_re, const float *z0_im,
    const float *z1_re, const float *z1_im, const float *z2_re,
    const float *z2_im, const float *v_pre_re, const float *v_pre_im,
    const float *zf_re, const float *zf_im)
{
    bm_status err = BM_OK;
    const uint32_t n = desc->n_buses;
    const int do_3ph = desc->fault_type != BM_POWER_FAULT_SLG;
    const int do_slg = desc->fault_type != BM_POWER_FAULT_3PH;

    for (uint32_t k = 0u; k < n; k++) {
        if (!isfinite(v_pre_re[k]) || !isfinite(v_pre_im[k])) {
            err = merge_err(err, BM_ERR_NONFINITE);
        }
        float zfr = 0.0f, zfi = 0.0f;
        if (zf_re != NULL) {
            zfr = zf_re[k];
            zfi = zf_im[k];
            if (!isfinite(zfr) || !isfinite(zfi)) {
                err = merge_err(err, BM_ERR_NONFINITE);
            } else if (zfr < 0.0f) {
                err = merge_err(err, BM_ERR_RANGE);
            }
        }
        const size_t d = (size_t)k * n + k;
        if (!isfinite(z1_re[d]) || !isfinite(z1_im[d])) {
            err = merge_err(err, BM_ERR_NONFINITE);
        }
        if (do_3ph) {
            const float dr = z1_re[d] + zfr;
            const float di = z1_im[d] + zfi;
            if (!isfinite(dr) || !isfinite(di)) {
                err = merge_err(err, BM_ERR_NONFINITE);
            } else if (dr == 0.0f && di == 0.0f) {
                err = merge_err(err, BM_ERR_RANGE);
            }
        }
        if (do_slg) {
            if (!isfinite(z0_re[d]) || !isfinite(z0_im[d])) {
                err = merge_err(err, BM_ERR_NONFINITE);
            }
            const float z2r = z2_re != NULL ? z2_re[d] : z1_re[d];
            const float z2i = z2_im != NULL ? z2_im[d] : z1_im[d];
            if (!isfinite(z2r) || !isfinite(z2i)) {
                err = merge_err(err, BM_ERR_NONFINITE);
            }
            const float dr = z0_re[d] + z1_re[d] + z2r + 3.0f * zfr;
            const float di = z0_im[d] + z1_im[d] + z2i + 3.0f * zfi;
            if (!isfinite(dr) || !isfinite(di)) {
                err = merge_err(err, BM_ERR_NONFINITE);
            } else if (dr == 0.0f && di == 0.0f) {
                err = merge_err(err, BM_ERR_RANGE);
            }
        }
    }
    return err;
}

HIDDEN bm_status bm_power_scan_sc_nonfin(
    const bm_power_sc_desc *desc, const float *z0_re, const float *z0_im,
    const float *z1_re, const float *z1_im, const float *z2_re,
    const float *z2_im, uint32_t threads)
{
    const size_t nn = (size_t)desc->n_buses * desc->n_buses;
    const int do_slg = desc->fault_type != BM_POWER_FAULT_3PH;
    const float *ptrs[6];
    size_t np = 0u;
    ptrs[np++] = z1_re;
    ptrs[np++] = z1_im;
    if (do_slg) {
        ptrs[np++] = z0_re;
        ptrs[np++] = z0_im;
        if (z2_re != NULL) {
            ptrs[np++] = z2_re;
            ptrs[np++] = z2_im;
        }
    }
    return scan_arrays_nonfin_parallel(ptrs, np, nn, threads);
}

HIDDEN bm_status bm_power_validate_sc(
    const bm_power_sc_desc *desc, const float *z0_re, const float *z0_im,
    const float *z1_re, const float *z1_im, const float *z2_re,
    const float *z2_im, const float *v_pre_re, const float *v_pre_im,
    const float *zf_re, const float *zf_im)
{
    bm_status err = bm_power_validate_sc_1d(desc, z0_re, z0_im, z1_re, z1_im,
                                            z2_re, z2_im, v_pre_re, v_pre_im,
                                            zf_re, zf_im);
    const uint32_t nt =
        resolve_threads(NULL, (uint64_t)desc->n_buses * desc->n_buses * 8ull);
    return merge_err(err, bm_power_scan_sc_nonfin(desc, z0_re, z0_im, z1_re,
                                                  z1_im, z2_re, z2_im, nt));
}

typedef struct sc_range_ctx {
    const bm_power_sc_desc *desc;
    const float *z0_re, *z0_im;
    const float *z1_re, *z1_im;
    const float *z2_re, *z2_im;
    const float *v_pre_re, *v_pre_im;
    const float *zf_re, *zf_im;
    uint32_t k_lo, k_hi;
    float *if3_re_out, *if3_im_out, *if3_mag_out;
    float *if_slg_re_out, *if_slg_im_out, *if_slg_mag_out;
    float *v_min_3ph_out;
    uint32_t *v_sag_3ph_out;
    float *v_max_slg_out;
    uint32_t *v_sag_slg_out;
    float *v_post_3ph_re_out, *v_post_3ph_im_out;
    _Atomic int err;
} sc_range_ctx;

static inline void sc_scalar_bus(
    uint32_t i, uint32_t k, uint32_t n, int do_3ph, int do_slg, float vsag,
    float s3h, float zfr, float zfi, float ifr, float ifi, float ia1r,
    float ia1i, float ifsr, float ifsi, const float *v_pre_re,
    const float *v_pre_im, const float *z0r_row, const float *z0i_row,
    const float *z1r_row, const float *z1i_row, const float *z2r_row,
    const float *z2i_row, float *vpr_row, float *vpi_row, float *vmin,
    uint32_t *sag3, float *vmax, uint32_t *sags, bm_status *lerr)
{
    const float z1r = z1r_row[i], z1i = z1i_row[i];
    if (!isfinite(z1r) || !isfinite(z1i)) {
        *lerr = merge_err(*lerr, BM_ERR_NONFINITE);
    }
    if (do_3ph) {
        float vr, vi;
        if (i == k) {
            vr = zfr * ifr - zfi * ifi;
            vi = zfr * ifi + zfi * ifr;
        } else {
            vr = v_pre_re[i] - (z1r * ifr - z1i * ifi);
            vi = v_pre_im[i] - (z1r * ifi + z1i * ifr);
        }
        if (vpr_row != NULL) {
            vpr_row[i] = vr;
            vpi_row[i] = vi;
        }
        const float vm = cabs_safe_f32(vr, vi);
        if (!isfinite(vm)) {
            *lerr = merge_err(*lerr, BM_ERR_NONFINITE);
        } else {
            if (vm < vsag) (*sag3)++;
            if ((i != k || n == 1u) && vm < *vmin) *vmin = vm;
        }
    }
    if (do_slg) {
        const float z0r = z0r_row[i], z0i = z0i_row[i];
        const float z2r = z2r_row[i], z2i = z2i_row[i];
        if (!isfinite(z0r) || !isfinite(z0i) || !isfinite(z2r) ||
            !isfinite(z2i)) {
            *lerr = merge_err(*lerr, BM_ERR_NONFINITE);
        }
        const float v0r = -(z0r * ia1r - z0i * ia1i);
        const float v0i = -(z0r * ia1i + z0i * ia1r);
        const float v1r = v_pre_re[i] - (z1r * ia1r - z1i * ia1i);
        const float v1i = v_pre_im[i] - (z1r * ia1i + z1i * ia1r);
        const float v2r = -(z2r * ia1r - z2i * ia1i);
        const float v2i = -(z2r * ia1i + z2i * ia1r);
        float var, vai;
        if (i == k) {
            var = zfr * ifsr - zfi * ifsi;
            vai = zfr * ifsi + zfi * ifsr;
        } else {
            var = v0r + v1r + v2r;
            vai = v0i + v1i + v2i;
        }
        const float s12r = -0.5f * (v1r + v2r);
        const float s12i = -0.5f * (v1i + v2i);
        const float d12r = s3h * (v1r - v2r);
        const float d12i = s3h * (v1i - v2i);
        const float vbr = v0r + s12r + d12i;
        const float vbi = v0i + s12i - d12r;
        const float vcr = v0r + s12r - d12i;
        const float vci = v0i + s12i + d12r;

        const float ma = cabs_safe_f32(var, vai);
        const float mb = cabs_safe_f32(vbr, vbi);
        const float mc = cabs_safe_f32(vcr, vci);
        if (!isfinite(ma) || !isfinite(mb) || !isfinite(mc)) {
            *lerr = merge_err(*lerr, BM_ERR_NONFINITE);
        } else {
            const float mx = fmaxf(ma, fmaxf(mb, mc));
            const float mn = fminf(ma, fminf(mb, mc));
            if (mx > *vmax) *vmax = mx;
            if (mn < vsag) (*sags)++;
        }
    }
}

static void sc_range_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    sc_range_ctx *c = (sc_range_ctx *)arg;
    const uint32_t total = c->k_hi - c->k_lo;
    const uint32_t a = c->k_lo + (uint32_t)(((uint64_t)total * idx) / chunks);
    const uint32_t b =
        c->k_lo + (uint32_t)(((uint64_t)total * (idx + 1u)) / chunks);
    if (a >= b) return;

    const bm_power_sc_desc *d = c->desc;
    const uint32_t n = d->n_buses;
    const int do_3ph = d->fault_type != BM_POWER_FAULT_SLG;
    const int do_slg = d->fault_type != BM_POWER_FAULT_3PH;
    const float vsag = d->v_sag_thresh;
    const float s3h = POWER_SQRT3_HALF_F;
    const int has_z2 = c->z2_re != NULL;
    const int vsag_sq_ok =
        (vsag >= 0.0f && vsag <= 1e12f) && (vsag == 0.0f || vsag >= 1e-12f);
    const float vsag2 = vsag * vsag;

    const float32x4_t v_inf = vdupq_n_f32(INFINITY);
    const float32x4_t v_hi2 = vdupq_n_f32(1e28f);
    const float32x4_t v_lo2 = vdupq_n_f32(1e-24f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_neg_half = vdupq_n_f32(-0.5f);
    const float32x4_t v_s3h = vdupq_n_f32(s3h);
    const float32x4_t v_vsag2 = vdupq_n_f32(vsag2);

    bm_status lerr = BM_OK;
    for (uint32_t k = a; k < b; k++) {
        const size_t row = (size_t)k * n;
        const float vkr = c->v_pre_re[k], vki = c->v_pre_im[k];
        const float zfr = c->zf_re != NULL ? c->zf_re[k] : 0.0f;
        const float zfi = c->zf_im != NULL ? c->zf_im[k] : 0.0f;
        const float *z1r_row = c->z1_re + row;
        const float *z1i_row = c->z1_im + row;
        const float *z0r_row = do_slg ? (c->z0_re + row) : NULL;
        const float *z0i_row = do_slg ? (c->z0_im + row) : NULL;
        const float *z2r_row = do_slg ? (has_z2 ? (c->z2_re + row) : z1r_row) : NULL;
        const float *z2i_row = do_slg ? (has_z2 ? (c->z2_im + row) : z1i_row) : NULL;
        float *vpr_row = (do_3ph && c->v_post_3ph_re_out != NULL)
                             ? (c->v_post_3ph_re_out + row)
                             : NULL;
        float *vpi_row = (do_3ph && c->v_post_3ph_im_out != NULL)
                             ? (c->v_post_3ph_im_out + row)
                             : NULL;

        float ifr = 0.0f, ifi = 0.0f;
        if (do_3ph) {
            const float dr = z1r_row[k] + zfr;
            const float di = z1i_row[k] + zfi;
            const int ok = cdiv_safe_f32(vkr, vki, dr, di, &ifr, &ifi);
            if (ok < 0) lerr = merge_err(lerr, BM_ERR_NONFINITE);
            if (ok == 0) lerr = merge_err(lerr, BM_ERR_RANGE);
            const float ifm = cabs_safe_f32(ifr, ifi);
            if (!isfinite(ifm)) lerr = merge_err(lerr, BM_ERR_NONFINITE);
            c->if3_re_out[k] = ifr;
            c->if3_im_out[k] = ifi;
            c->if3_mag_out[k] = ifm;
        }

        float ia1r = 0.0f, ia1i = 0.0f, ifsr = 0.0f, ifsi = 0.0f;
        if (do_slg) {
            const float dr = z0r_row[k] + z1r_row[k] + z2r_row[k] + 3.0f * zfr;
            const float di = z0i_row[k] + z1i_row[k] + z2i_row[k] + 3.0f * zfi;
            const int ok = cdiv_safe_f32(vkr, vki, dr, di, &ia1r, &ia1i);
            if (ok < 0) lerr = merge_err(lerr, BM_ERR_NONFINITE);
            if (ok == 0) lerr = merge_err(lerr, BM_ERR_RANGE);
            ifsr = 3.0f * ia1r;
            ifsi = 3.0f * ia1i;
            const float ifsm = cabs_safe_f32(ifsr, ifsi);
            if (!isfinite(ifsr) || !isfinite(ifsi) || !isfinite(ifsm)) {
                lerr = merge_err(lerr, BM_ERR_NONFINITE);
            }
            c->if_slg_re_out[k] = ifsr;
            c->if_slg_im_out[k] = ifsi;
            c->if_slg_mag_out[k] = ifsm;
        }

        float vmin_sc = FLT_MAX;
        uint32_t sag3_sc = 0u;
        float vmax_sc = 0.0f;
        uint32_t sags_sc = 0u;

        // Handle fault bus i == k in exact scalar.
        sc_scalar_bus(k, k, n, do_3ph, do_slg, vsag, s3h, zfr, zfi, ifr, ifi,
                      ia1r, ia1i, ifsr, ifsi, c->v_pre_re, c->v_pre_im,
                      z0r_row, z0i_row, z1r_row, z1i_row, z2r_row, z2i_row,
                      vpr_row, vpi_row, &vmin_sc, &sag3_sc, &vmax_sc, &sags_sc,
                      &lerr);

        const int fast_sq =
            vsag_sq_ok && (!do_3ph || (isfinite(ifr) && isfinite(ifi))) &&
            (!do_slg || (isfinite(ia1r) && isfinite(ia1i)));

        float32x4_t v_vmin2 = vdupq_n_f32(FLT_MAX);
        uint32x4_t v_sag3 = vdupq_n_u32(0u);
        float32x4_t v_vmax2 = vdupq_n_f32(0.0f);
        uint32x4_t v_sags = vdupq_n_u32(0u);
        const float32x4_t v_ifr = vdupq_n_f32(ifr);
        const float32x4_t v_ifi = vdupq_n_f32(ifi);
        const float32x4_t v_ia1r = vdupq_n_f32(ia1r);
        const float32x4_t v_ia1i = vdupq_n_f32(ia1i);

        const uint32_t seg_lo[2] = {0u, k + 1u};
        const uint32_t seg_hi[2] = {k, n};
        for (int sg = 0; sg < 2; sg++) {
            uint32_t i = seg_lo[sg];
            const uint32_t hi = seg_hi[sg];
            if (fast_sq) {
                for (; i + 4u <= hi; i += 4u) {
                    const float32x4_t z1r = vld1q_f32(z1r_row + i);
                    const float32x4_t z1i = vld1q_f32(z1i_row + i);
                    const float32x4_t vpr = vld1q_f32(c->v_pre_re + i);
                    const float32x4_t vpi = vld1q_f32(c->v_pre_im + i);
                    uint32x4_t ok = vandq_u32(
                        vcltq_f32(vabsq_f32(z1r), v_inf),
                        vcltq_f32(vabsq_f32(z1i), v_inf));

                    float32x4_t vr3 = v_zero, vi3 = v_zero, m3_sq = v_zero;
                    if (do_3ph) {
                        const float32x4_t dr =
                            vfmsq_f32(vmulq_f32(z1r, v_ifr), z1i, v_ifi);
                        const float32x4_t di =
                            vfmaq_f32(vmulq_f32(z1r, v_ifi), z1i, v_ifr);
                        vr3 = vsubq_f32(vpr, dr);
                        vi3 = vsubq_f32(vpi, di);
                        m3_sq = vfmaq_f32(vmulq_f32(vr3, vr3), vi3, vi3);
                        const float32x4_t nz =
                            vmaxq_f32(vabsq_f32(vr3), vabsq_f32(vi3));
                        ok = vandq_u32(ok, vcltq_f32(m3_sq, v_hi2));
                        ok = vandq_u32(
                            ok, vorrq_u32(vcgeq_f32(m3_sq, v_lo2),
                                          vceqq_f32(nz, v_zero)));
                    }

                    float32x4_t mx2 = v_zero, mn2 = v_zero;
                    if (do_slg) {
                        const float32x4_t z0r = vld1q_f32(z0r_row + i);
                        const float32x4_t z0i = vld1q_f32(z0i_row + i);
                        ok = vandq_u32(ok, vcltq_f32(vabsq_f32(z0r), v_inf));
                        ok = vandq_u32(ok, vcltq_f32(vabsq_f32(z0i), v_inf));
                        float32x4_t z2r = z1r, z2i = z1i;
                        if (has_z2) {
                            z2r = vld1q_f32(z2r_row + i);
                            z2i = vld1q_f32(z2i_row + i);
                            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(z2r), v_inf));
                            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(z2i), v_inf));
                        }
                        const float32x4_t v0r = vnegq_f32(
                            vfmsq_f32(vmulq_f32(z0r, v_ia1r), z0i, v_ia1i));
                        const float32x4_t v0i = vnegq_f32(
                            vfmaq_f32(vmulq_f32(z0r, v_ia1i), z0i, v_ia1r));
                        const float32x4_t v1r = vsubq_f32(
                            vpr, vfmsq_f32(vmulq_f32(z1r, v_ia1r), z1i, v_ia1i));
                        const float32x4_t v1i = vsubq_f32(
                            vpi, vfmaq_f32(vmulq_f32(z1r, v_ia1i), z1i, v_ia1r));
                        const float32x4_t v2r = vnegq_f32(
                            vfmsq_f32(vmulq_f32(z2r, v_ia1r), z2i, v_ia1i));
                        const float32x4_t v2i = vnegq_f32(
                            vfmaq_f32(vmulq_f32(z2r, v_ia1i), z2i, v_ia1r));

                        const float32x4_t var =
                            vaddq_f32(v0r, vaddq_f32(v1r, v2r));
                        const float32x4_t vai =
                            vaddq_f32(v0i, vaddq_f32(v1i, v2i));
                        const float32x4_t s12r =
                            vmulq_f32(v_neg_half, vaddq_f32(v1r, v2r));
                        const float32x4_t s12i =
                            vmulq_f32(v_neg_half, vaddq_f32(v1i, v2i));
                        const float32x4_t d12r =
                            vmulq_f32(v_s3h, vsubq_f32(v1r, v2r));
                        const float32x4_t d12i =
                            vmulq_f32(v_s3h, vsubq_f32(v1i, v2i));
                        const float32x4_t b0r = vaddq_f32(v0r, s12r);
                        const float32x4_t b0i = vaddq_f32(v0i, s12i);
                        const float32x4_t vbr = vaddq_f32(b0r, d12i);
                        const float32x4_t vbi = vsubq_f32(b0i, d12r);
                        const float32x4_t vcr = vsubq_f32(b0r, d12i);
                        const float32x4_t vci = vaddq_f32(b0i, d12r);

                        const float32x4_t ma2 =
                            vfmaq_f32(vmulq_f32(var, var), vai, vai);
                        const float32x4_t mb2 =
                            vfmaq_f32(vmulq_f32(vbr, vbr), vbi, vbi);
                        const float32x4_t mc2 =
                            vfmaq_f32(vmulq_f32(vcr, vcr), vci, vci);

                        const float32x4_t nza =
                            vmaxq_f32(vabsq_f32(var), vabsq_f32(vai));
                        const float32x4_t nzb =
                            vmaxq_f32(vabsq_f32(vbr), vabsq_f32(vbi));
                        const float32x4_t nzc =
                            vmaxq_f32(vabsq_f32(vcr), vabsq_f32(vci));

                        ok = vandq_u32(ok, vcltq_f32(ma2, v_hi2));
                        ok = vandq_u32(ok, vcltq_f32(mb2, v_hi2));
                        ok = vandq_u32(ok, vcltq_f32(mc2, v_hi2));
                        ok = vandq_u32(
                            ok, vorrq_u32(vcgeq_f32(ma2, v_lo2),
                                          vceqq_f32(nza, v_zero)));
                        ok = vandq_u32(
                            ok, vorrq_u32(vcgeq_f32(mb2, v_lo2),
                                          vceqq_f32(nzb, v_zero)));
                        ok = vandq_u32(
                            ok, vorrq_u32(vcgeq_f32(mc2, v_lo2),
                                          vceqq_f32(nzc, v_zero)));
                        mx2 = vmaxq_f32(ma2, vmaxq_f32(mb2, mc2));
                        mn2 = vminq_f32(ma2, vminq_f32(mb2, mc2));
                    }

                    if (vminvq_u32(ok) != 0u) {
                        if (do_3ph) {
                            if (vpr_row != NULL) {
                                vst1q_f32(vpr_row + i, vr3);
                                vst1q_f32(vpi_row + i, vi3);
                            }
                            v_vmin2 = vminq_f32(v_vmin2, m3_sq);
                            v_sag3 =
                                vsubq_u32(v_sag3, vcltq_f32(m3_sq, v_vsag2));
                        }
                        if (do_slg) {
                            v_vmax2 = vmaxq_f32(v_vmax2, mx2);
                            v_sags =
                                vsubq_u32(v_sags, vcltq_f32(mn2, v_vsag2));
                        }
                    } else {
                        for (uint32_t j = 0u; j < 4u; j++) {
                            sc_scalar_bus(i + j, k, n, do_3ph, do_slg, vsag,
                                          s3h, zfr, zfi, ifr, ifi, ia1r, ia1i,
                                          ifsr, ifsi, c->v_pre_re, c->v_pre_im,
                                          z0r_row, z0i_row, z1r_row, z1i_row,
                                          z2r_row, z2i_row, vpr_row, vpi_row,
                                          &vmin_sc, &sag3_sc, &vmax_sc,
                                          &sags_sc, &lerr);
                        }
                    }
                }
            }
            for (; i < hi; i++) {
                sc_scalar_bus(i, k, n, do_3ph, do_slg, vsag, s3h, zfr, zfi, ifr,
                              ifi, ia1r, ia1i, ifsr, ifsi, c->v_pre_re,
                              c->v_pre_im, z0r_row, z0i_row, z1r_row, z1i_row,
                              z2r_row, z2i_row, vpr_row, vpi_row, &vmin_sc,
                              &sag3_sc, &vmax_sc, &sags_sc, &lerr);
            }
        }

        if (do_3ph) {
            const float vec_min2 = vminvq_f32(v_vmin2);
            float vmin = vmin_sc;
            if (vec_min2 < FLT_MAX) {
                const float vm = sqrtf(vec_min2);
                if (vm < vmin) vmin = vm;
            }
            c->v_min_3ph_out[k] = vmin == FLT_MAX ? 0.0f : vmin;
            c->v_sag_3ph_out[k] = sag3_sc + vaddvq_u32(v_sag3);
        }
        if (do_slg) {
            const float vec_max2 = vmaxvq_f32(v_vmax2);
            float vmax = vmax_sc;
            if (vec_max2 > 0.0f) {
                const float vx = sqrtf(vec_max2);
                if (vx > vmax) vmax = vx;
            }
            c->v_max_slg_out[k] = vmax;
            c->v_sag_slg_out[k] = sags_sc + vaddvq_u32(v_sags);
        }
    }
    if (lerr != BM_OK) atomic_record_err(&c->err, lerr);
}

HIDDEN bm_status bm_power_cpu_sc_range(
    const bm_power_sc_desc *desc, const float *z0_re, const float *z0_im,
    const float *z1_re, const float *z1_im, const float *z2_re,
    const float *z2_im, const float *v_pre_re, const float *v_pre_im,
    const float *zf_re, const float *zf_im, uint32_t k_lo, uint32_t k_hi,
    float *if3_re_out, float *if3_im_out, float *if3_mag_out,
    float *if_slg_re_out, float *if_slg_im_out, float *if_slg_mag_out,
    float *v_min_3ph_out, uint32_t *v_sag_3ph_out, float *v_max_slg_out,
    uint32_t *v_sag_slg_out, float *v_post_3ph_re_out, float *v_post_3ph_im_out,
    uint32_t threads)
{
    if (k_lo >= k_hi) return BM_OK;
    sc_range_ctx ctx = {desc,
                        z0_re,
                        z0_im,
                        z1_re,
                        z1_im,
                        z2_re,
                        z2_im,
                        v_pre_re,
                        v_pre_im,
                        zf_re,
                        zf_im,
                        k_lo,
                        k_hi,
                        if3_re_out,
                        if3_im_out,
                        if3_mag_out,
                        if_slg_re_out,
                        if_slg_im_out,
                        if_slg_mag_out,
                        v_min_3ph_out,
                        v_sag_3ph_out,
                        v_max_slg_out,
                        v_sag_slg_out,
                        v_post_3ph_re_out,
                        v_post_3ph_im_out,
                        0};
    const uint32_t span = k_hi - k_lo;
    uint32_t chunks = threads;
    if (span >= threads * 4u) chunks = threads * 4u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > span) chunks = span;
    if (threads <= 1u || chunks <= 1u) {
        sc_range_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(sc_range_worker, &ctx, threads, chunks);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_power_short_circuit_f32(
    const bm_power_sc_desc *desc, const float *z0_re, const float *z0_im,
    const float *z1_re, const float *z1_im, const float *z2_re,
    const float *z2_im, const float *v_pre_re, const float *v_pre_im,
    const float *zf_re, const float *zf_im, float *if3_re_out,
    float *if3_im_out, float *if3_mag_out, float *if_slg_re_out,
    float *if_slg_im_out, float *if_slg_mag_out, float *v_min_3ph_out,
    uint32_t *v_sag_3ph_out, float *v_max_slg_out, uint32_t *v_sag_slg_out,
    float *v_post_3ph_re_out, float *v_post_3ph_im_out,
    const bm_power_params *params, bm_power_info *info)
{
    bm_status st = bm_power_sc_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    const int do_3ph = desc->fault_type != BM_POWER_FAULT_SLG;
    const int do_slg = desc->fault_type != BM_POWER_FAULT_3PH;
    if (z1_re == NULL || z1_im == NULL || v_pre_re == NULL ||
        v_pre_im == NULL || ((zf_re == NULL) != (zf_im == NULL)) ||
        ((z2_re == NULL) != (z2_im == NULL)) ||
        ((v_post_3ph_re_out == NULL) != (v_post_3ph_im_out == NULL))) {
        return BM_ERR_ARG;
    }
    if (do_3ph && (if3_re_out == NULL || if3_im_out == NULL ||
                   if3_mag_out == NULL || v_min_3ph_out == NULL ||
                   v_sag_3ph_out == NULL)) {
        return BM_ERR_ARG;
    }
    if (do_slg && (z0_re == NULL || z0_im == NULL || if_slg_re_out == NULL ||
                   if_slg_im_out == NULL || if_slg_mag_out == NULL ||
                   v_max_slg_out == NULL || v_sag_slg_out == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t n = desc->n_buses;
    const size_t nn = n * n;
    const pwr_ptr_range outs[] = {
        {if3_re_out, (do_3ph && if3_re_out) ? n * sizeof(float) : 0u},
        {if3_im_out, (do_3ph && if3_im_out) ? n * sizeof(float) : 0u},
        {if3_mag_out, (do_3ph && if3_mag_out) ? n * sizeof(float) : 0u},
        {if_slg_re_out, (do_slg && if_slg_re_out) ? n * sizeof(float) : 0u},
        {if_slg_im_out, (do_slg && if_slg_im_out) ? n * sizeof(float) : 0u},
        {if_slg_mag_out, (do_slg && if_slg_mag_out) ? n * sizeof(float) : 0u},
        {v_min_3ph_out, (do_3ph && v_min_3ph_out) ? n * sizeof(float) : 0u},
        {v_sag_3ph_out, (do_3ph && v_sag_3ph_out) ? n * sizeof(uint32_t) : 0u},
        {v_max_slg_out, (do_slg && v_max_slg_out) ? n * sizeof(float) : 0u},
        {v_sag_slg_out, (do_slg && v_sag_slg_out) ? n * sizeof(uint32_t) : 0u},
        {v_post_3ph_re_out,
         (do_3ph && v_post_3ph_re_out) ? nn * sizeof(float) : 0u},
        {v_post_3ph_im_out,
         (do_3ph && v_post_3ph_im_out) ? nn * sizeof(float) : 0u},
    };
    const pwr_ptr_range ins[] = {
        {z0_re, (do_slg && z0_re) ? nn * sizeof(float) : 0u},
        {z0_im, (do_slg && z0_im) ? nn * sizeof(float) : 0u},
        {z1_re, nn * sizeof(float)},
        {z1_im, nn * sizeof(float)},
        {z2_re, (do_slg && z2_re) ? nn * sizeof(float) : 0u},
        {z2_im, (do_slg && z2_im) ? nn * sizeof(float) : 0u},
        {v_pre_re, n * sizeof(float)},
        {v_pre_im, n * sizeof(float)},
        {zf_re, zf_re ? n * sizeof(float) : 0u},
        {zf_im, zf_im ? n * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                           sizeof ins / sizeof ins[0])) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = resolve_threads(params, (uint64_t)nn * 24ull);
    st = bm_power_validate_sc_1d(desc, z0_re, z0_im, z1_re, z1_im, z2_re, z2_im,
                                 v_pre_re, v_pre_im, zf_re, zf_im);
    if (st != BM_OK) {
        if (st == BM_ERR_RANGE) {
            st = merge_err(st, bm_power_scan_sc_nonfin(desc, z0_re, z0_im,
                                                       z1_re, z1_im, z2_re,
                                                       z2_im, threads));
        }
        return st;
    }

    st = bm_power_cpu_sc_range(
        desc, z0_re, z0_im, z1_re, z1_im, z2_re, z2_im, v_pre_re, v_pre_im,
        zf_re, zf_im, 0u, desc->n_buses, if3_re_out, if3_im_out, if3_mag_out,
        if_slg_re_out, if_slg_im_out, if_slg_mag_out, v_min_3ph_out,
        v_sag_3ph_out, v_max_slg_out, v_sag_slg_out, v_post_3ph_re_out,
        v_post_3ph_im_out, threads);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->n_buses;
        if (do_3ph) {
            vec_stats_f32(if3_mag_out, n, &info->output_rms,
                          &info->output_peak);
            double mx = 0.0;
            for (size_t k = 0u; k < n; k++) {
                if ((double)if3_mag_out[k] > mx) mx = (double)if3_mag_out[k];
            }
            info->max_fault_current_3ph = mx;
        }
        if (do_slg) {
            if (!do_3ph) {
                vec_stats_f32(if_slg_mag_out, n, &info->output_rms,
                              &info->output_peak);
            }
            double mx = 0.0;
            for (size_t k = 0u; k < n; k++) {
                if ((double)if_slg_mag_out[k] > mx) {
                    mx = (double)if_slg_mag_out[k];
                }
            }
            info->max_fault_current_slg = mx;
        }
    }
    return BM_OK;
}
