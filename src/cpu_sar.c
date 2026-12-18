// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/fft.h>
#include <baremetal/sar.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Synthetic Aperture Radar (SAR) engine.
// Emits zero SVE/SME instructions and links zero Apple compute frameworks.

#define SAR_PI 3.14159265358979323846264338327950288
#define SAR_TWO_PI 6.28318530717958647692528676655900576
#define SAR_INV_TWO_PI 0.15915494309189533576888376337251436
#define SAR_SQRT1_2 0.70710678118654752440084436210484904
#define SAR_SQRT2 1.41421356237309504880168872420969808
#define SAR_TAYLOR_F1 0.387482295404
#define SAR_TAYLOR_F2 (-0.009564288749)
#define SAR_TAYLOR_F3 0.004696303137
#define SAR_TAYLOR_F4 (-0.001333991071)
#define SAR_TAYLOR_INV_PEAK 0.567356367070
#define SAR_CPU_SCRATCH_SLOTS 4u
#define SAR_CPU_SCRATCH_CAP_BYTES (64u * 1024u * 1024u)
#define SAR_MAX_BUFFER_BYTES ((size_t)4u << 30)
#define SAR_DEFAULT_PGA_THRESH 0.02f
#define SAR_DEFAULT_WLS_RTOL 1.0e-5f
#define SAR_DEFAULT_WEIGHT_FLOOR 1.0e-3f
#define SAR_GOLDSTEIN_SPEC_FLOOR 1.0e-30f

// ---------------------------------------------------------------------------
// Performance-Core Detection & Bounded Global CPU Scratch Pool (<= 64 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_sar_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_sar_pcores = 1u;

static void detect_sar_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_SAR_MAX_THREADS) cores = BM_SAR_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_sar_pcores = cores;
}

static uint32_t sar_pcores(void)
{
    pthread_once(&g_sar_pcores_once, detect_sar_pcores);
    return g_sar_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? sar_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct sar_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} sar_scratch_slot;

static pthread_mutex_t g_sar_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static sar_scratch_slot g_sar_scratch[SAR_CPU_SCRATCH_SLOTS];
static size_t g_sar_scratch_total = 0u;
static pthread_mutex_t g_sar_ref_fft_lock = PTHREAD_MUTEX_INITIALIZER;
static bm_cpu_fft *g_sar_ref_fft[16];

static bm_status sar_ref_fft_run_cached(uint32_t n_fft, float *h_ref)
{
    uint32_t slot = 0u;
    uint32_t t = n_fft;
    while (t > 1u && slot < 15u) {
        t >>= 1u;
        slot++;
    }
    pthread_mutex_lock(&g_sar_ref_fft_lock);
    if (g_sar_ref_fft[slot] == NULL) {
        bm_fft_desc fd = {1u, n_fft, 1u, 1u, BM_FFT_C2C, BM_FFT_FORWARD,
                          BM_FFT_SCALE_NONE};
        bm_status cst = bm_cpu_fft_create(&fd, 1u, &g_sar_ref_fft[slot]);
        if (cst != BM_OK) {
            pthread_mutex_unlock(&g_sar_ref_fft_lock);
            return cst;
        }
    }
    bm_status st = bm_cpu_fft_run(g_sar_ref_fft[slot], h_ref, h_ref);
    pthread_mutex_unlock(&g_sar_ref_fft_lock);
    return st;
}

static void *sar_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= SAR_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_sar_scratch_lock);
        for (uint32_t i = 0u; i < SAR_CPU_SCRATCH_SLOTS; i++) {
            if (!g_sar_scratch[i].in_use && g_sar_scratch[i].cap >= bytes) {
                g_sar_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_sar_scratch[i].ptr;
                pthread_mutex_unlock(&g_sar_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < SAR_CPU_SCRATCH_SLOTS; i++) {
            if (!g_sar_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_sar_scratch[i].cap;
                if (g_sar_scratch_total - cur_cap + new_cap <=
                    SAR_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_sar_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_sar_scratch_lock);
                        return NULL;
                    }
                    g_sar_scratch_total =
                        g_sar_scratch_total - cur_cap + new_cap;
                    g_sar_scratch[i].ptr = np;
                    g_sar_scratch[i].cap = new_cap;
                    g_sar_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_sar_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_sar_scratch_lock);
    }
    return malloc(bytes);
}

static void sar_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_sar_scratch_lock);
        g_sar_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_sar_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_sar_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_sar_scratch_lock);
    for (uint32_t i = 0u; i < SAR_CPU_SCRATCH_SLOTS; i++) {
        free(g_sar_scratch[i].ptr);
        g_sar_scratch[i].ptr = NULL;
        g_sar_scratch[i].cap = 0u;
        g_sar_scratch[i].in_use = 0;
    }
    g_sar_scratch_total = 0u;
    pthread_mutex_unlock(&g_sar_scratch_lock);

    pthread_mutex_lock(&g_sar_ref_fft_lock);
    for (uint32_t i = 0u; i < 16u; i++) {
        if (g_sar_ref_fft[i] != NULL) {
            bm_cpu_fft_free(g_sar_ref_fft[i]);
            g_sar_ref_fft[i] = NULL;
        }
    }
    pthread_mutex_unlock(&g_sar_ref_fft_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Aliasing, Error Merging & Pure Validators
// ---------------------------------------------------------------------------

static inline int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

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
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline void atomic_record_err(int *err_slot, bm_status st)
{
    if (st == BM_OK) return;
    int cur = __atomic_load_n(err_slot, __ATOMIC_RELAXED);
    for (;;) {
        bm_status merged = merge_err((bm_status)cur, st);
        if ((int)merged == cur) break;
        if (__atomic_compare_exchange_n(err_slot, &cur, (int)merged, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
}

uint32_t bm_sar_next_pow2(uint32_t n, uint32_t min_pow2)
{
    uint32_t p = min_pow2 > 0u ? min_pow2 : 1u;
    if (!is_pow2_u32(p)) {
        uint32_t q = 1u;
        while (q < p && q < 0x80000000u) q <<= 1u;
        p = q;
    }
    while (p < n) {
        if (p >= 0x80000000u) return 0u;
        p <<= 1u;
    }
    return p;
}

bm_status bm_sar_gen_lfm_chirp_f32(float *ref_out, uint32_t ref_len,
                                   float chirp_rate_hz_s, float fs_hz)
{
    if (ref_out == NULL || ref_len == 0u) return BM_ERR_ARG;
    if (!isfinite(chirp_rate_hz_s) || !isfinite(fs_hz)) return BM_ERR_NONFINITE;
    if (fs_hz <= 0.0f || !isfinite(1.0f / fs_hz)) return BM_ERR_RANGE;
    const double inv_fs = 1.0 / (double)fs_hz;
    const double half_k = 0.5 * (double)chirp_rate_hz_s;
    const double mid = 0.5 * (double)(ref_len - 1u);
    for (uint32_t i = 0u; i < ref_len; i++) {
        const double t = ((double)i - mid) * inv_fs;
        const double cyc = half_k * t * t;
        const double frac = cyc - rint(cyc);
        const double ph = SAR_TWO_PI * frac;
        ref_out[2u * i] = (float)cos(ph);
        ref_out[2u * i + 1u] = (float)sin(ph);
    }
    return BM_OK;
}

static uint32_t rc_resolve_nfft(const bm_sar_range_compress_params *p)
{
    if (p->n_fft != 0u) return p->n_fft;
    uint32_t mx = p->n_range > p->ref_len ? p->n_range : p->ref_len;
    return bm_sar_next_pow2(mx, BM_SAR_MIN_FFT);
}

static uint32_t rc_resolve_outlen(const bm_sar_range_compress_params *p)
{
    return p->out_len != 0u ? p->out_len : p->n_range;
}

bm_status bm_sar_range_compress_params_check(
    const bm_sar_range_compress_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_az == 0u || p->n_range == 0u || p->ref_len == 0u) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_SAR_MAX_THREADS) return BM_ERR_ARG;
    if (p->window < BM_SAR_WIN_RECT || p->window > BM_SAR_WIN_TAYLOR) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = BM_SAR_FLAG_REF_IS_SPECTRUM | BM_SAR_FLAG_DECHIRP;
    if ((p->flags & ~allowed) != 0u) return BM_ERR_ARG;
    if ((p->flags & BM_SAR_FLAG_REF_IS_SPECTRUM) != 0u &&
        (p->flags & BM_SAR_FLAG_DECHIRP) != 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t n_fft = rc_resolve_nfft(p);
    if (!is_pow2_u32(n_fft) || n_fft < BM_SAR_MIN_FFT ||
        n_fft > BM_SAR_MAX_FFT) {
        return BM_ERR_ARG;
    }
    if (p->n_range > n_fft) return BM_ERR_ARG;
    if ((p->flags & BM_SAR_FLAG_REF_IS_SPECTRUM) != 0u) {
        if (p->ref_len != n_fft) return BM_ERR_ARG;
    } else {
        if (p->ref_len > n_fft) return BM_ERR_ARG;
    }
    const uint32_t out_len = rc_resolve_outlen(p);
    if (out_len == 0u || out_len > n_fft) return BM_ERR_ARG;
    size_t in_b = 0u, out_b = 0u;
    if (mul_ov_sz((size_t)p->n_az, (size_t)p->n_range * 8u, &in_b) ||
        mul_ov_sz((size_t)p->n_az, (size_t)out_len * 8u, &out_b) ||
        in_b > SAR_MAX_BUFFER_BYTES || out_b > SAR_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_sar_backproject_params_check(const bm_sar_backproject_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->ny == 0u || p->nx == 0u || p->n_az == 0u || p->n_range == 0u) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_SAR_MAX_THREADS || p->flags != 0u) return BM_ERR_ARG;
    if (p->interp < BM_SAR_INTERP_LINEAR || p->interp > BM_SAR_INTERP_SINC8) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->x0) || !isfinite(p->y0) || !isfinite(p->z0) ||
        !isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->r0) ||
        !isfinite(p->dr) || !isfinite(p->f_carrier) || !isfinite(p->c_light) ||
        !isfinite(p->r_ref)) {
        return BM_ERR_NONFINITE;
    }
    const float c = p->c_light == 0.0f ? BM_SAR_C_LIGHT_DEFAULT : p->c_light;
    if (p->dx <= 0.0f || p->dy <= 0.0f || p->r0 < 0.0f || p->dr <= 0.0f ||
        p->f_carrier < 0.0f || c <= 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(1.0f / p->dr) || !isfinite(1.0f / c) ||
        !isfinite((float)(2.0 * (double)p->f_carrier / (double)c)) ||
        !isfinite(p->x0 + (float)p->nx * p->dx) ||
        !isfinite(p->y0 + (float)p->ny * p->dy)) {
        return BM_ERR_RANGE;
    }
    size_t rc_b = 0u, pos_b = 0u, slc_b = 0u, pix = 0u;
    if (mul_ov_sz((size_t)p->ny, (size_t)p->nx, &pix) ||
        mul_ov_sz(pix, 8u, &slc_b) ||
        mul_ov_sz((size_t)p->n_az, (size_t)p->n_range * 8u, &rc_b) ||
        mul_ov_sz((size_t)p->n_az, 12u, &pos_b) ||
        slc_b > SAR_MAX_BUFFER_BYTES || rc_b > SAR_MAX_BUFFER_BYTES ||
        pos_b > SAR_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_sar_omega_k_params_check(const bm_sar_omega_k_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!is_pow2_u32(p->n_az) || !is_pow2_u32(p->n_range) ||
        p->n_az < BM_SAR_MIN_FFT || p->n_az > BM_SAR_MAX_2D_FFT ||
        p->n_range < BM_SAR_MIN_FFT || p->n_range > BM_SAR_MAX_2D_FFT) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_SAR_MAX_THREADS) return BM_ERR_ARG;
    if ((p->flags & ~BM_SAR_FLAG_OMEGA_K_RFM_ONLY) != 0u) return BM_ERR_ARG;
    if (p->interp < BM_SAR_INTERP_LINEAR || p->interp > BM_SAR_INTERP_SINC8) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dx_az) || !isfinite(p->dr) || !isfinite(p->r0) ||
        !isfinite(p->r_ref) || !isfinite(p->f_carrier) ||
        !isfinite(p->c_light) || !isfinite(p->squint_rad)) {
        return BM_ERR_NONFINITE;
    }
    const float c = p->c_light == 0.0f ? BM_SAR_C_LIGHT_DEFAULT : p->c_light;
    if (p->dx_az <= 0.0f || p->dr <= 0.0f || p->r0 < 0.0f || p->r_ref < 0.0f ||
        p->f_carrier <= 0.0f || c <= 0.0f || fabsf(p->squint_rad) >= 1.4f) {
        return BM_ERR_RANGE;
    }
    const double r_ref =
        p->r_ref > 0.0f ? (double)p->r_ref
                        : (double)p->r0 + 0.5 * (double)p->n_range * (double)p->dr;
    const double kr0 = 2.0 * SAR_TWO_PI * (double)p->f_carrier / (double)c;
    const double dkr = SAR_TWO_PI / ((double)p->n_range * (double)p->dr);
    const double dkx = SAR_TWO_PI / ((double)p->n_az * (double)p->dx_az);
    if (!isfinite(r_ref) || r_ref <= 0.0 || !isfinite((float)kr0) ||
        !isfinite((float)dkr) || !isfinite((float)dkx) ||
        !isfinite(1.0f / p->dr) || !isfinite(1.0f / p->dx_az) ||
        !isfinite((float)(1.0 / dkr))) {
        return BM_ERR_RANGE;
    }
    size_t elems = 0u, bytes = 0u;
    if (mul_ov_sz((size_t)p->n_az, (size_t)p->n_range, &elems) ||
        mul_ov_sz(elems, 8u, &bytes) || bytes > SAR_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static void pga_resolve_win(const bm_sar_pga_params *p, uint32_t *init_h,
                            uint32_t *min_h, float *thresh)
{
    uint32_t ih = p->init_half_win != 0u ? p->init_half_win : (p->n_az >> 2u);
    if (ih < 1u) ih = 1u;
    uint32_t mh = p->min_half_win;
    if (mh == 0u) {
        mh = p->n_az >> 3u;
        if (mh > 8u) mh = 8u;
        if (mh < 2u) mh = 2u;
        if (mh > ih) mh = ih;
    }
    *init_h = ih;
    *min_h = mh;
    *thresh =
        p->win_thresh_ratio > 0.0f ? p->win_thresh_ratio : SAR_DEFAULT_PGA_THRESH;
}

bm_status bm_sar_pga_params_check(const bm_sar_pga_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!is_pow2_u32(p->n_az) || p->n_az < BM_SAR_MIN_FFT ||
        p->n_az > BM_SAR_MAX_2D_FFT || p->n_range == 0u) {
        return BM_ERR_ARG;
    }
    if (p->n_iters == 0u || p->n_iters > BM_SAR_MAX_PGA_ITERS) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_SAR_MAX_THREADS) return BM_ERR_ARG;
    if ((p->flags & ~BM_SAR_FLAG_PGA_GEOMETRIC_WIN) != 0u) return BM_ERR_ARG;
    if (!isfinite(p->win_thresh_ratio)) return BM_ERR_NONFINITE;
    if (p->win_thresh_ratio < 0.0f || p->win_thresh_ratio >= 1.0f) {
        return BM_ERR_RANGE;
    }
    const uint32_t ih =
        p->init_half_win != 0u ? p->init_half_win : (p->n_az >> 2u);
    if (ih == 0u || ih > (p->n_az >> 1u)) return BM_ERR_ARG;
    if (p->min_half_win > ih) return BM_ERR_ARG;
    size_t elems = 0u, bytes = 0u;
    if (mul_ov_sz((size_t)p->n_az, (size_t)p->n_range, &elems) ||
        mul_ov_sz(elems, 8u, &bytes) || bytes > SAR_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_sar_insar_params_check(const bm_sar_insar_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!is_pow2_u32(p->ny) || !is_pow2_u32(p->nx) || p->ny < BM_SAR_MIN_FFT ||
        p->ny > BM_SAR_MAX_2D_FFT || p->nx < BM_SAR_MIN_FFT ||
        p->nx > BM_SAR_MAX_2D_FFT) {
        return BM_ERR_ARG;
    }
    if (p->ml_ry > BM_SAR_MAX_ML_RADIUS || p->ml_rx > BM_SAR_MAX_ML_RADIUS) {
        return BM_ERR_ARG;
    }
    if (p->wls_iters > BM_SAR_MAX_WLS_ITERS) return BM_ERR_ARG;
    if (p->threads > BM_SAR_MAX_THREADS) return BM_ERR_ARG;
    if ((p->flags & ~BM_SAR_FLAG_INSAR_FIXED_ITERS) != 0u) return BM_ERR_ARG;
    if (!isfinite(p->goldstein_alpha) || !isfinite(p->wls_rtol) ||
        !isfinite(p->weight_floor)) {
        return BM_ERR_NONFINITE;
    }
    if (p->goldstein_alpha < 0.0f || p->goldstein_alpha > 1.0f ||
        p->wls_rtol < 0.0f || p->weight_floor < 0.0f ||
        p->weight_floor > 1.0f) {
        return BM_ERR_RANGE;
    }
    const uint32_t patch =
        p->goldstein_patch == 0u ? 32u : p->goldstein_patch;
    if (patch != 16u && patch != 32u && patch != 64u) return BM_ERR_ARG;
    if (p->goldstein_alpha > 0.0f && (patch > p->ny || patch > p->nx)) {
        return BM_ERR_ARG;
    }
    size_t elems = 0u, bytes = 0u;
    if (mul_ov_sz((size_t)p->ny, (size_t)p->nx, &elems) ||
        mul_ov_sz(elems, 8u, &bytes) || bytes > SAR_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Precomputed Double-Precision Twiddle Tables & L1-Hot NEON 1D FFT / DCT-II
// ---------------------------------------------------------------------------

static pthread_once_t g_sar_tw_once = PTHREAD_ONCE_INIT;
static float g_sar_tw_re[BM_SAR_MAX_FFT];
static float g_sar_tw_im[BM_SAR_MAX_FFT];
// DCT-II twiddles for lengths 16..4096 packed consecutively by offset
// Offset for N = 2^k (k = 4..12) is N/2 - 8 -> total entries = 4096 - 8 = 4088.
static float g_sar_dct_tw_re[4096];
static float g_sar_dct_tw_im[4096];
static float g_sar_half_tw_re[4096];
static float g_sar_half_tw_im[4096];

static inline uint32_t dct_tw_off(uint32_t n)
{
    return (n >> 1u) - 8u;
}

static void init_sar_twiddles(void)
{
    for (uint32_t k = 0u; k < BM_SAR_MAX_FFT; k++) {
        const double ang = -SAR_TWO_PI * (double)k / (double)BM_SAR_MAX_FFT;
        g_sar_tw_re[k] = (float)cos(ang);
        g_sar_tw_im[k] = (float)sin(ang);
    }
    for (uint32_t n = 16u; n <= BM_SAR_MAX_2D_FFT; n <<= 1u) {
        const uint32_t m = n >> 1u;
        const uint32_t off = dct_tw_off(n);
        for (uint32_t k = 0u; k < m; k++) {
            const double a_dct = -SAR_PI * (double)k / (2.0 * (double)n);
            g_sar_dct_tw_re[off + k] = (float)cos(a_dct);
            g_sar_dct_tw_im[off + k] = (float)sin(a_dct);
            const double a_half = -SAR_TWO_PI * (double)k / (double)n;
            g_sar_half_tw_re[off + k] = (float)cos(a_half);
            g_sar_half_tw_im[off + k] = (float)sin(a_half);
        }
    }
}

static inline void ensure_sar_twiddles(void)
{
    pthread_once(&g_sar_tw_once, init_sar_twiddles);
}

static inline float eval_win_f32(bm_sar_window win, uint32_t i, uint32_t len)
{
    if (win == BM_SAR_WIN_RECT || len <= 1u) return 1.0f;
    const double ph = SAR_TWO_PI * ((double)i + 0.5) / (double)len;
    if (win == BM_SAR_WIN_HANN) return (float)(0.5 - 0.5 * cos(ph));
    if (win == BM_SAR_WIN_HAMMING) return (float)(0.54 - 0.46 * cos(ph));
    const double v =
        1.0 + 2.0 * (-SAR_TAYLOR_F1 * cos(ph) + SAR_TAYLOR_F2 * cos(2.0 * ph) -
                     SAR_TAYLOR_F3 * cos(3.0 * ph) +
                     SAR_TAYLOR_F4 * cos(4.0 * ph));
    return (float)(v * SAR_TAYLOR_INV_PEAK);
}

// In-place / ping-pong Stockham radix-4 / radix-2 complex FFT (N <= 16384).
// buf and tmp each hold 2*N floats (interleaved {re, im}).
static void sar_fft_1d_f32(float *buf, float *tmp, uint32_t n, int inv)
{
    ensure_sar_twiddles();
    const uint32_t tw_base = BM_SAR_MAX_FFT / n;
    const uint32_t tw_mask = BM_SAR_MAX_FFT - 1u;
    const float sgn = inv ? -1.0f : 1.0f;
    float *src = buf;
    float *dst = tmp;
    uint32_t m = 1u;
    uint32_t shift = 0u;
    const uint32_t q = n >> 2u;

    while ((m << 2u) <= n) {
        const uint32_t step = (q >> shift) * tw_base;
        const uint32_t n_j = q >> shift;
        if (m == 1u) {
            for (uint32_t j = 0u; j < q; j += 4u) {
                const float32x4x2_t z0 = vld2q_f32(src + 2u * j);
                const float32x4x2_t z1 = vld2q_f32(src + 2u * (j + q));
                const float32x4x2_t z2 = vld2q_f32(src + 2u * (j + 2u * q));
                const float32x4x2_t z3 = vld2q_f32(src + 2u * (j + 3u * q));
                const float32x4_t a0r = vaddq_f32(z0.val[0], z2.val[0]);
                const float32x4_t a0i = vaddq_f32(z0.val[1], z2.val[1]);
                const float32x4_t a1r = vsubq_f32(z0.val[0], z2.val[0]);
                const float32x4_t a1i = vsubq_f32(z0.val[1], z2.val[1]);
                const float32x4_t a2r = vaddq_f32(z1.val[0], z3.val[0]);
                const float32x4_t a2i = vaddq_f32(z1.val[1], z3.val[1]);
                const float32x4_t a3r = vsubq_f32(z1.val[0], z3.val[0]);
                const float32x4_t a3i = vsubq_f32(z1.val[1], z3.val[1]);
                const float32x4_t y0r = vaddq_f32(a0r, a2r);
                const float32x4_t y0i = vaddq_f32(a0i, a2i);
                const float32x4_t y2r = vsubq_f32(a0r, a2r);
                const float32x4_t y2i = vsubq_f32(a0i, a2i);
                float32x4_t y1r, y1i, y3r, y3i;
                if (!inv) {
                    y1r = vaddq_f32(a1r, a3i);
                    y1i = vsubq_f32(a1i, a3r);
                    y3r = vsubq_f32(a1r, a3i);
                    y3i = vaddq_f32(a1i, a3r);
                } else {
                    y1r = vsubq_f32(a1r, a3i);
                    y1i = vaddq_f32(a1i, a3r);
                    y3r = vaddq_f32(a1r, a3i);
                    y3i = vsubq_f32(a1i, a3r);
                }
                // Interleave complex {re,im} and transpose 4x4 of float64x2_t
                const float64x2_t c0l =
                    vreinterpretq_f64_f32(vzip1q_f32(y0r, y0i));
                const float64x2_t c0h =
                    vreinterpretq_f64_f32(vzip2q_f32(y0r, y0i));
                const float64x2_t c1l =
                    vreinterpretq_f64_f32(vzip1q_f32(y1r, y1i));
                const float64x2_t c1h =
                    vreinterpretq_f64_f32(vzip2q_f32(y1r, y1i));
                const float64x2_t c2l =
                    vreinterpretq_f64_f32(vzip1q_f32(y2r, y2i));
                const float64x2_t c2h =
                    vreinterpretq_f64_f32(vzip2q_f32(y2r, y2i));
                const float64x2_t c3l =
                    vreinterpretq_f64_f32(vzip1q_f32(y3r, y3i));
                const float64x2_t c3h =
                    vreinterpretq_f64_f32(vzip2q_f32(y3r, y3i));
                float *dp = dst + ((size_t)j << 3u);
                vst1q_f32(dp + 0u, vreinterpretq_f32_f64(vzip1q_f64(c0l, c1l)));
                vst1q_f32(dp + 4u, vreinterpretq_f32_f64(vzip1q_f64(c2l, c3l)));
                vst1q_f32(dp + 8u, vreinterpretq_f32_f64(vzip2q_f64(c0l, c1l)));
                vst1q_f32(dp + 12u,
                          vreinterpretq_f32_f64(vzip2q_f64(c2l, c3l)));
                vst1q_f32(dp + 16u,
                          vreinterpretq_f32_f64(vzip1q_f64(c0h, c1h)));
                vst1q_f32(dp + 20u,
                          vreinterpretq_f32_f64(vzip1q_f64(c2h, c3h)));
                vst1q_f32(dp + 24u,
                          vreinterpretq_f32_f64(vzip2q_f64(c0h, c1h)));
                vst1q_f32(dp + 28u,
                          vreinterpretq_f32_f64(vzip2q_f64(c2h, c3h)));
            }
        } else {
            const float32x4_t v_sgn = vdupq_n_f32(sgn);
            for (uint32_t j = 0u; j < n_j; j++) {
                const uint32_t in_b = j << shift;
                const uint32_t out_b = j << (shift + 2u);
                for (uint32_t k = 0u; k < m; k += 4u) {
                    const uint32_t id = in_b + k;
                    const float32x4x2_t z0 = vld2q_f32(src + 2u * id);
                    const float32x4x2_t z1 = vld2q_f32(src + 2u * (id + q));
                    const float32x4x2_t z2 =
                        vld2q_f32(src + 2u * (id + 2u * q));
                    const float32x4x2_t z3 =
                        vld2q_f32(src + 2u * (id + 3u * q));

                    const uint32_t i10 = (k * step) & tw_mask;
                    const uint32_t i11 = ((k + 1u) * step) & tw_mask;
                    const uint32_t i12 = ((k + 2u) * step) & tw_mask;
                    const uint32_t i13 = ((k + 3u) * step) & tw_mask;
                    const float32x4_t w1r = {g_sar_tw_re[i10], g_sar_tw_re[i11],
                                             g_sar_tw_re[i12],
                                             g_sar_tw_re[i13]};
                    const float32x4_t w1i = vmulq_f32(
                        v_sgn, (float32x4_t){g_sar_tw_im[i10], g_sar_tw_im[i11],
                                             g_sar_tw_im[i12],
                                             g_sar_tw_im[i13]});
                    // Derive w2 = w1^2 and w3 = w2 * w1 in NEON registers (3x fewer gathers!)
                    const float32x4_t w2r =
                        vfmsq_f32(vmulq_f32(w1r, w1r), w1i, w1i);
                    const float32x4_t w2i =
                        vmulq_n_f32(vmulq_f32(w1r, w1i), 2.0f);
                    const float32x4_t w3r =
                        vfmsq_f32(vmulq_f32(w2r, w1r), w2i, w1i);
                    const float32x4_t w3i =
                        vfmaq_f32(vmulq_f32(w2r, w1i), w2i, w1r);

                    const float32x4_t x0r = z0.val[0], x0i = z0.val[1];
                    const float32x4_t x1r =
                        vfmsq_f32(vmulq_f32(z1.val[0], w1r), z1.val[1], w1i);
                    const float32x4_t x1i =
                        vfmaq_f32(vmulq_f32(z1.val[0], w1i), z1.val[1], w1r);
                    const float32x4_t x2r =
                        vfmsq_f32(vmulq_f32(z2.val[0], w2r), z2.val[1], w2i);
                    const float32x4_t x2i =
                        vfmaq_f32(vmulq_f32(z2.val[0], w2i), z2.val[1], w2r);
                    const float32x4_t x3r =
                        vfmsq_f32(vmulq_f32(z3.val[0], w3r), z3.val[1], w3i);
                    const float32x4_t x3i =
                        vfmaq_f32(vmulq_f32(z3.val[0], w3i), z3.val[1], w3r);

                    const float32x4_t a0r = vaddq_f32(x0r, x2r);
                    const float32x4_t a0i = vaddq_f32(x0i, x2i);
                    const float32x4_t a1r = vsubq_f32(x0r, x2r);
                    const float32x4_t a1i = vsubq_f32(x0i, x2i);
                    const float32x4_t a2r = vaddq_f32(x1r, x3r);
                    const float32x4_t a2i = vaddq_f32(x1i, x3i);
                    const float32x4_t a3r = vsubq_f32(x1r, x3r);
                    const float32x4_t a3i = vsubq_f32(x1i, x3i);

                    const uint32_t o0 = out_b + k;
                    float32x4x2_t y0 = {{vaddq_f32(a0r, a2r),
                                         vaddq_f32(a0i, a2i)}};
                    float32x4x2_t y2 = {{vsubq_f32(a0r, a2r),
                                         vsubq_f32(a0i, a2i)}};
                    float32x4x2_t y1, y3;
                    if (!inv) {
                        y1.val[0] = vaddq_f32(a1r, a3i);
                        y1.val[1] = vsubq_f32(a1i, a3r);
                        y3.val[0] = vsubq_f32(a1r, a3i);
                        y3.val[1] = vaddq_f32(a1i, a3r);
                    } else {
                        y1.val[0] = vsubq_f32(a1r, a3i);
                        y1.val[1] = vaddq_f32(a1i, a3r);
                        y3.val[0] = vaddq_f32(a1r, a3i);
                        y3.val[1] = vsubq_f32(a1i, a3r);
                    }
                    vst2q_f32(dst + 2u * o0, y0);
                    vst2q_f32(dst + 2u * (o0 + m), y1);
                    vst2q_f32(dst + 2u * (o0 + 2u * m), y2);
                    vst2q_f32(dst + 2u * (o0 + 3u * m), y3);
                }
            }
        }
        float *sw = src;
        src = dst;
        dst = sw;
        m <<= 2u;
        shift += 2u;
    }

    if (m < n) {
        const uint32_t half_n = n >> 1u;
        const float32x4_t v_sgn = vdupq_n_f32(sgn);
        for (uint32_t k = 0u; k < half_n; k += 4u) {
            const float32x4x2_t z0 = vld2q_f32(src + 2u * k);
            const float32x4x2_t z1 = vld2q_f32(src + 2u * (k + half_n));
            const uint32_t iw0 = (k * tw_base) & tw_mask;
            const uint32_t iw1 = ((k + 1u) * tw_base) & tw_mask;
            const uint32_t iw2 = ((k + 2u) * tw_base) & tw_mask;
            const uint32_t iw3 = ((k + 3u) * tw_base) & tw_mask;
            const float32x4_t wr = {g_sar_tw_re[iw0], g_sar_tw_re[iw1],
                                    g_sar_tw_re[iw2], g_sar_tw_re[iw3]};
            const float32x4_t wi = vmulq_f32(
                v_sgn, (float32x4_t){g_sar_tw_im[iw0], g_sar_tw_im[iw1],
                                     g_sar_tw_im[iw2], g_sar_tw_im[iw3]});
            const float32x4_t x1r =
                vfmsq_f32(vmulq_f32(z1.val[0], wr), z1.val[1], wi);
            const float32x4_t x1i =
                vfmaq_f32(vmulq_f32(z1.val[0], wi), z1.val[1], wr);
            float32x4x2_t y0 = {{vaddq_f32(z0.val[0], x1r),
                                 vaddq_f32(z0.val[1], x1i)}};
            float32x4x2_t y1 = {{vsubq_f32(z0.val[0], x1r),
                                 vsubq_f32(z0.val[1], x1i)}};
            vst2q_f32(dst + 2u * k, y0);
            vst2q_f32(dst + 2u * (k + half_n), y1);
        }
        float *sw = src;
        src = dst;
        dst = sw;
    }

    if (src != buf) memcpy(buf, src, (size_t)n * 2u * sizeof(float));
}

// Makhoul N/2-point complex FFT forward DCT-II (N power of 2 in [16, 4096]).
// ws must hold at least 3*N floats: z[N], tmp[N], v_spec[N].
static void sar_dct2_1d_f32(const float *in, float *out, uint32_t n, float *ws)
{
    ensure_sar_twiddles();
    const uint32_t m = n >> 1u;
    const uint32_t mh = m >> 1u;
    const uint32_t off = dct_tw_off(n);
    float *z = ws;
    float *tmp = ws + n;
    // Reorder: v[j] = in[2*j], v[n-1-j] = in[2*j+1]; pack pairs into complex z
    for (uint32_t j = 0u; j < mh; j++) {
        z[2u * j] = in[4u * j];
        z[2u * j + 1u] = in[4u * j + 2u];
        const uint32_t hi = m - 1u - j;
        z[2u * hi] = in[4u * j + 3u];
        z[2u * hi + 1u] = in[4u * j + 1u];
    }
    sar_fft_1d_f32(z, tmp, m, 0);
    // Unpack R2C + apply DCT-II twiddle exp(-j*pi*k/(2*N))
    out[0u] = z[0u] + z[1u];
    out[m] = (z[0u] - z[1u]) * (float)SAR_SQRT1_2;
    {
        const float ar = z[2u * mh], ai = -z[2u * mh + 1u];
        const float wr = g_sar_dct_tw_re[off + mh];
        const float wi = g_sar_dct_tw_im[off + mh];
        out[mh] = fmaf(ar, wr, -ai * wi);
        out[n - mh] = -fmaf(ar, wi, ai * wr);
    }
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        const float ar = z[2u * k], ai = z[2u * k + 1u];
        const float br = z[2u * mk], bi = z[2u * mk + 1u];
        const float er = 0.5f * (ar + br), ei = 0.5f * (ai - bi);
        const float or_ = 0.5f * (ai + bi), oi = 0.5f * (br - ar);
        const float hr = g_sar_half_tw_re[off + k];
        const float hi = g_sar_half_tw_im[off + k];
        const float wr = fmaf(hr, or_, -hi * oi);
        const float wi = fmaf(hr, oi, hi * or_);
        // V[k] = e + w, V[mk] = conj(e - w)
        const float vkr = er + wr, vki = ei + wi;
        const float vmr = er - wr, vmi = -(ei - wi);
        const float dr1 = g_sar_dct_tw_re[off + k];
        const float di1 = g_sar_dct_tw_im[off + k];
        out[k] = fmaf(vkr, dr1, -vki * di1);
        out[n - k] = -fmaf(vkr, di1, vki * dr1);
        const float dr2 = g_sar_dct_tw_re[off + mk];
        const float di2 = g_sar_dct_tw_im[off + mk];
        out[mk] = fmaf(vmr, dr2, -vmi * di2);
        out[n - mk] = -fmaf(vmr, di2, vmi * dr2);
    }
}

// Makhoul N/2-point complex FFT inverse DCT-II (exact inverse of sar_dct2_1d_f32).
static void sar_idct2_1d_f32(const float *in, float *out, uint32_t n, float *ws)
{
    ensure_sar_twiddles();
    const uint32_t m = n >> 1u;
    const uint32_t mh = m >> 1u;
    const uint32_t off = dct_tw_off(n);
    float *z = ws;
    float *tmp = ws + n;
    const float v0r = in[0u];
    const float vmr = (float)SAR_SQRT2 * in[m];
    z[0u] = v0r + vmr;
    z[1u] = v0r - vmr;
    {
        const float xr = in[mh], xi = -in[n - mh];
        const float dr = g_sar_dct_tw_re[off + mh];
        const float di = -g_sar_dct_tw_im[off + mh];
        const float vr = fmaf(xr, dr, -xi * di);
        const float vi = fmaf(xr, di, xi * dr);
        z[2u * mh] = 2.0f * vr;
        z[2u * mh + 1u] = -2.0f * vi;
    }
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        const float x1r = in[k], x1i = -in[n - k];
        const float d1r = g_sar_dct_tw_re[off + k];
        const float d1i = -g_sar_dct_tw_im[off + k];
        const float ar = fmaf(x1r, d1r, -x1i * d1i);
        const float ai = fmaf(x1r, d1i, x1i * d1r);
        const float x2r = in[mk], x2i = -in[n - mk];
        const float d2r = g_sar_dct_tw_re[off + mk];
        const float d2i = -g_sar_dct_tw_im[off + mk];
        const float br = fmaf(x2r, d2r, -x2i * d2i);
        const float bi = fmaf(x2r, d2i, x2i * d2r);
        const float e2r = ar + br, e2i = ai - bi;
        const float dr_ = ar - br, di_ = ai + bi;
        const float hr = g_sar_half_tw_re[off + k];
        const float hi = -g_sar_half_tw_im[off + k];
        const float o2r = fmaf(hr, dr_, -hi * di_);
        const float o2i = fmaf(hr, di_, hi * dr_);
        z[2u * k] = e2r - o2i;
        z[2u * k + 1u] = e2i + o2r;
        z[2u * mk] = e2r + o2i;
        z[2u * mk + 1u] = -e2i + o2r;
    }
    sar_fft_1d_f32(z, tmp, m, 1);
    const float inv_n = 1.0f / (float)n;
    for (uint32_t j = 0u; j < mh; j++) {
        out[4u * j] = z[2u * j] * inv_n;
        out[4u * j + 2u] = z[2u * j + 1u] * inv_n;
        const uint32_t hi = m - 1u - j;
        out[4u * j + 3u] = z[2u * hi] * inv_n;
        out[4u * j + 1u] = z[2u * hi + 1u] * inv_n;
    }
}

// ---------------------------------------------------------------------------
// 4-Wide NEON Exact Quadrant-Reduced sincos & 48-Bit TwoProd/TwoSum Helpers
// ---------------------------------------------------------------------------

static inline void neon_sincos_cyc4(float32x4_t frac, float32x4_t *sn_out,
                                    float32x4_t *cs_out)
{
    const float32x4_t qf = vrndnq_f32(vmulq_n_f32(frac, 4.0f));
    const int32x4_t qi = vcvtq_s32_f32(qf);
    const float32x4_t rc = vfmsq_n_f32(frac, qf, 0.25f);
    const float32x4_t r = vmulq_n_f32(rc, (float)SAR_TWO_PI);
    const float32x4_t r2 = vmulq_f32(r, r);

    // Minimax/Taylor degree-9 sin and degree-8 cos on [-pi/4, pi/4] (<0.5 ULP)
    float32x4_t sp = vdupq_n_f32(2.755731922e-6f);
    sp = vfmaq_f32(vdupq_n_f32(-1.984126984e-4f), r2, sp);
    sp = vfmaq_f32(vdupq_n_f32(8.333333333e-3f), r2, sp);
    sp = vfmaq_f32(vdupq_n_f32(-1.666666667e-1f), r2, sp);
    const float32x4_t s = vfmaq_f32(r, vmulq_f32(r, r2), sp);

    float32x4_t cp = vdupq_n_f32(2.480158730e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.388888889e-3f), r2, cp);
    cp = vfmaq_f32(vdupq_n_f32(4.166666667e-2f), r2, cp);
    cp = vfmaq_f32(vdupq_n_f32(-0.5f), r2, cp);
    const float32x4_t c = vfmaq_f32(vdupq_n_f32(1.0f), r2, cp);

    const uint32x4_t q = vreinterpretq_u32_s32(qi);
    const uint32x4_t swap = vtstq_u32(q, vdupq_n_u32(1u));
    const uint32x4_t neg_s = vtstq_u32(q, vdupq_n_u32(2u));
    const uint32x4_t neg_c =
        vtstq_u32(vaddq_u32(q, vdupq_n_u32(1u)), vdupq_n_u32(2u));
    const uint32x4_t sign_bit = vdupq_n_u32(0x80000000u);

    const float32x4_t sm = vbslq_f32(swap, c, s);
    const float32x4_t cm = vbslq_f32(swap, s, c);
    *sn_out = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(sm), vandq_u32(neg_s, sign_bit)));
    *cs_out = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(cm), vandq_u32(neg_c, sign_bit)));
}

static inline void neon_two_sum(float32x4_t a, float32x4_t b, float32x4_t *s,
                                float32x4_t *e)
{
    const float32x4_t sum = vaddq_f32(a, b);
    const float32x4_t v = vsubq_f32(sum, a);
    *s = sum;
    *e = vaddq_f32(vsubq_f32(a, vsubq_f32(sum, v)), vsubq_f32(b, v));
}

static inline int neon_any_nonfinite(float32x4_t v)
{
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const uint32x4_t masked = vandq_u32(vreinterpretq_u32_f32(v), exp_m);
    return vmaxvq_u32(vceqq_u32(masked, exp_m)) != 0u;
}

static inline void scalar_two_sum(float a, float b, float *s, float *e)
{
    const float sum = a + b;
    const float v = sum - a;
    *s = sum;
    *e = (a - (sum - v)) + (b - v);
}

static inline void scalar_sincos_cyc(float frac, float *sn, float *cs)
{
    const double ph = SAR_TWO_PI * (double)(frac - rintf(frac));
    *sn = (float)sin(ph);
    *cs = (float)cos(ph);
}

// ---------------------------------------------------------------------------
// 1D Complex Interpolation (LINEAR, CUBIC Catmull-Rom, SINC8 Hann-Sinc)
// ---------------------------------------------------------------------------

static inline void interp_c32_1d(const float *arr, uint32_t len, float u,
                                 bm_sar_interp mode, float *re_out,
                                 float *im_out)
{
    if (!isfinite(u) || u < 0.0f || u > (float)(len - 1u)) {
        *re_out = 0.0f;
        *im_out = 0.0f;
        return;
    }
    const float fl = floorf(u);
    const int i0 = (int)fmaxf(0.0f, fminf((float)(len - 1u), fl));
    const float t = u - fl;
    if (mode == BM_SAR_INTERP_LINEAR) {
        const float a_r = arr[2u * (uint32_t)i0];
        const float a_i = arr[2u * (uint32_t)i0 + 1u];
        const int i1 = i0 + 1;
        const float b_r = (i1 < (int)len) ? arr[2u * (uint32_t)i1] : 0.0f;
        const float b_i = (i1 < (int)len) ? arr[2u * (uint32_t)i1 + 1u] : 0.0f;
        *re_out = fmaf(t, b_r - a_r, a_r);
        *im_out = fmaf(t, b_i - a_i, a_i);
        return;
    }
    if (mode == BM_SAR_INTERP_CUBIC) {
        const float t2 = t * t;
        const float t3 = t2 * t;
        const float w0 = -0.5f * t + t2 - 0.5f * t3;
        const float w1 = 1.0f - 2.5f * t2 + 1.5f * t3;
        const float w2 = 0.5f * t + 2.0f * t2 - 1.5f * t3;
        const float w3 = -0.5f * t2 + 0.5f * t3;
        float sr = 0.0f, si = 0.0f;
        const float ws[4] = {w0, w1, w2, w3};
        for (int m = -1; m <= 2; m++) {
            const int idx = i0 + m;
            if (idx >= 0 && idx < (int)len) {
                const float w = ws[m + 1];
                sr = fmaf(w, arr[2u * (uint32_t)idx], sr);
                si = fmaf(w, arr[2u * (uint32_t)idx + 1u], si);
            }
        }
        *re_out = sr;
        *im_out = si;
        return;
    }
    // 8-tap Hann-windowed sinc
    float sr = 0.0f, si = 0.0f;
    for (int m = -3; m <= 4; m++) {
        const int idx = i0 + m;
        if (idx >= 0 && idx < (int)len) {
            const float d = t - (float)m;
            float w = 1.0f;
            if (fabsf(d) > 1.0e-6f) {
                const double pd = SAR_PI * (double)d;
                const double hw = 0.5 + 0.5 * cos(0.25 * pd);
                w = (float)((sin(pd) / pd) * hw);
            }
            sr = fmaf(w, arr[2u * (uint32_t)idx], sr);
            si = fmaf(w, arr[2u * (uint32_t)idx + 1u], si);
        }
    }
    *re_out = sr;
    *im_out = si;
}

// ===========================================================================
// Pillar 1: Matched-Filter Range Compression & Stretch Dechirp
// ===========================================================================

typedef struct rc_job {
    const float *raw;
    const float *h_ref; // [n_fft] complex (matched filter conj(R)/n_fft or time-domain conj(ref)*win)
    float *out;
    uint32_t a_start;
    uint32_t a_count;
    uint32_t n_range;
    uint32_t ref_len;
    uint32_t n_fft;
    uint32_t out_len;
    int dechirp;
    int want_stats;
    uint32_t n_parts;
    float *part_ws; // n_parts * 4 * n_fft floats
    double in_e[BM_SME_MAX_THREADS];
    double out_e[BM_SME_MAX_THREADS];
    double peak_mag[BM_SME_MAX_THREADS];
    int err;
} rc_job;

static void rc_worker(void *vctx, uint32_t part)
{
    rc_job *J = (rc_job *)vctx;
    const uint32_t n_a = J->a_count;
    const uint32_t lo = (uint32_t)(((uint64_t)n_a * part) / J->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)n_a * (part + 1u)) / J->n_parts);
    const uint32_t nr = J->n_range;
    const uint32_t nf = J->n_fft;
    const uint32_t ol = J->out_len;
    const int want_stats = J->want_stats;
    float *buf = J->part_ws + (size_t)part * 4u * (size_t)nf;
    float *tmp = buf + 2u * (size_t)nf;
    const float *H = J->h_ref;
    double loc_in = 0.0, loc_out = 0.0, loc_pk = 0.0;

    for (uint32_t k = lo; k < hi; k++) {
        if (__atomic_load_n(&J->err, __ATOMIC_RELAXED) == BM_ERR_NONFINITE) {
            return;
        }
        const uint32_t a = J->a_start + k;
        const float *xr = J->raw + (size_t)a * (size_t)nr * 2u;
        float *yr = J->out + (size_t)a * (size_t)ol * 2u;
        int bad = 0;
        double e_in = 0.0;

        if (!J->dechirp) {
            if (want_stats) {
                for (uint32_t i = 0u; i < nr; i++) {
                    const float re = xr[2u * i], im = xr[2u * i + 1u];
                    if (!isfinite(re) || !isfinite(im)) bad = 1;
                    e_in += (double)re * (double)re + (double)im * (double)im;
                    buf[2u * i] = re;
                    buf[2u * i + 1u] = im;
                }
            } else {
                const uint32_t nr_f = 2u * nr;
                uint32_t f = 0u;
                const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
                uint32x4_t bad_v = vdupq_n_u32(0u);
                for (; f + 4u <= nr_f; f += 4u) {
                    const float32x4_t v = vld1q_f32(xr + f);
                    bad_v = vorrq_u32(
                        bad_v,
                        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_m),
                                  exp_m));
                    vst1q_f32(buf + f, v);
                }
                if (vmaxvq_u32(bad_v) != 0u) bad = 1;
                for (; f < nr_f; f++) {
                    const float v = xr[f];
                    if (!isfinite(v)) bad = 1;
                    buf[f] = v;
                }
            }
            if (nf > nr) {
                memset(buf + 2u * (size_t)nr, 0,
                       (size_t)(nf - nr) * 2u * sizeof(float));
            }
            if (bad) {
                atomic_record_err(&J->err, BM_ERR_NONFINITE);
                return;
            }
            sar_fft_1d_f32(buf, tmp, nf, 0);
            for (uint32_t i = 0u; i < nf; i += 4u) {
                const float32x4x2_t av = vld2q_f32(buf + 2u * i);
                const float32x4x2_t bv = vld2q_f32(H + 2u * i);
                float32x4x2_t rv;
                rv.val[0] = vfmsq_f32(vmulq_f32(av.val[0], bv.val[0]),
                                      av.val[1], bv.val[1]);
                rv.val[1] = vfmaq_f32(vmulq_f32(av.val[0], bv.val[1]),
                                      av.val[1], bv.val[0]);
                vst2q_f32(buf + 2u * i, rv);
            }
            sar_fft_1d_f32(buf, tmp, nf, 1);
        } else {
            // Stretch dechirp: z[i] = x[i] * (conj(ref[i]) * w[i]), then FFT
            const uint32_t m_len = nr < J->ref_len ? nr : J->ref_len;
            for (uint32_t i = 0u; i < nr; i++) {
                const float re = xr[2u * i], im = xr[2u * i + 1u];
                if (!isfinite(re) || !isfinite(im)) bad = 1;
                if (want_stats) {
                    e_in += (double)re * (double)re + (double)im * (double)im;
                }
                if (i < m_len) {
                    const float hr = H[2u * i], hi_ = H[2u * i + 1u];
                    buf[2u * i] = fmaf(re, hr, -im * hi_);
                    buf[2u * i + 1u] = fmaf(re, hi_, im * hr);
                } else {
                    buf[2u * i] = 0.0f;
                    buf[2u * i + 1u] = 0.0f;
                }
            }
            if (nf > nr) {
                memset(buf + 2u * (size_t)nr, 0,
                       (size_t)(nf - nr) * 2u * sizeof(float));
            }
            if (bad) {
                atomic_record_err(&J->err, BM_ERR_NONFINITE);
                return;
            }
            sar_fft_1d_f32(buf, tmp, nf, 0);
        }

        double e_out = 0.0;
        if (want_stats) {
            for (uint32_t i = 0u; i < ol; i++) {
                const float re = buf[2u * i], im = buf[2u * i + 1u];
                if (!isfinite(re) || !isfinite(im)) bad = 1;
                const double mag2 =
                    (double)re * (double)re + (double)im * (double)im;
                e_out += mag2;
                const double mg = hypot((double)re, (double)im);
                if (mg > loc_pk) loc_pk = mg;
                yr[2u * i] = re;
                yr[2u * i + 1u] = im;
            }
        } else {
            const uint32_t ol_f = 2u * ol;
            uint32_t f = 0u;
            const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
            uint32x4_t bad_v = vdupq_n_u32(0u);
            for (; f + 4u <= ol_f; f += 4u) {
                const float32x4_t v = vld1q_f32(buf + f);
                bad_v = vorrq_u32(
                    bad_v,
                    vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_m),
                              exp_m));
                vst1q_f32(yr + f, v);
            }
            if (vmaxvq_u32(bad_v) != 0u) bad = 1;
            for (; f < ol_f; f++) {
                const float v = buf[f];
                if (!isfinite(v)) bad = 1;
                yr[f] = v;
            }
        }
        if (bad) {
            atomic_record_err(&J->err, BM_ERR_NONFINITE);
            return;
        }
        loc_in += e_in;
        loc_out += e_out;
    }

    J->in_e[part] = loc_in;
    J->out_e[part] = loc_out;
    J->peak_mag[part] = loc_pk;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_sar_range_compress_range(
    const float *raw, const float *ref, float *out,
    const bm_sar_range_compress_params *params, uint32_t a_start,
    uint32_t a_end, double *in_e_out, double *out_e_out, double *peak_out)
{
    bm_status st = bm_sar_range_compress_params_check(params);
    if (st != BM_OK) return st;
    if (raw == NULL || ref == NULL || out == NULL) return BM_ERR_ARG;
    if (a_start > a_end || a_end > params->n_az) return BM_ERR_ARG;

    const uint32_t n_fft = rc_resolve_nfft(params);
    const uint32_t out_len = rc_resolve_outlen(params);
    const int is_spec = (params->flags & BM_SAR_FLAG_REF_IS_SPECTRUM) != 0u;
    const int dechirp = (params->flags & BM_SAR_FLAG_DECHIRP) != 0u;
    const size_t raw_bytes =
        (size_t)params->n_az * (size_t)params->n_range * 8u;
    const size_t out_bytes = (size_t)params->n_az * (size_t)out_len * 8u;
    const size_t ref_bytes =
        (size_t)(is_spec ? n_fft : params->ref_len) * 8u;
    if (ptrs_overlap(out, out_bytes, ref, ref_bytes)) return BM_ERR_ARG;
    if (out_len == params->n_range) {
        if (ptrs_partial_overlap(raw, out, raw_bytes)) return BM_ERR_ARG;
    } else if (ptrs_overlap(raw, raw_bytes, out, out_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t a_count = a_end - a_start;
    if (a_count == 0u) {
        if (in_e_out) *in_e_out = 0.0;
        if (out_e_out) *out_e_out = 0.0;
        if (peak_out) *peak_out = 0.0;
        return BM_OK;
    }

    const uint32_t n_parts = resolve_threads(params->threads, a_count, 2u);
    const size_t h_floats = 2u * (size_t)n_fft;
    const size_t ws_floats = (size_t)n_parts * 4u * (size_t)n_fft;
    const size_t total_bytes = (h_floats + ws_floats) * sizeof(float);
    int sc_slot = -1;
    float *sc = (float *)sar_scratch_borrow(total_bytes, &sc_slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    float *h_ref = sc;
    float *part_ws = sc + h_floats;

    // Validate ref and prepare H_ref using baremetal/fft.h for matched-filter spectrum
    const uint32_t r_cnt = is_spec ? n_fft : params->ref_len;
    for (uint32_t i = 0u; i < r_cnt; i++) {
        if (!isfinite(ref[2u * i]) || !isfinite(ref[2u * i + 1u])) {
            sar_scratch_release(sc_slot, sc);
            return BM_ERR_NONFINITE;
        }
    }

    if (dechirp) {
        for (uint32_t i = 0u; i < params->ref_len; i++) {
            const float w = eval_win_f32(params->window, i, params->ref_len);
            h_ref[2u * i] = ref[2u * i] * w;
            h_ref[2u * i + 1u] = -ref[2u * i + 1u] * w;
        }
    } else if (is_spec) {
        const float inv_n = 1.0f / (float)n_fft;
        for (uint32_t i = 0u; i < n_fft; i++) {
            h_ref[2u * i] = ref[2u * i] * inv_n;
            h_ref[2u * i + 1u] = -ref[2u * i + 1u] * inv_n;
        }
    } else {
        for (uint32_t i = 0u; i < params->ref_len; i++) {
            const float w = eval_win_f32(params->window, i, params->ref_len);
            h_ref[2u * i] = ref[2u * i] * w;
            h_ref[2u * i + 1u] = ref[2u * i + 1u] * w;
        }
        if (n_fft > params->ref_len) {
            memset(h_ref + 2u * (size_t)params->ref_len, 0,
                   (size_t)(n_fft - params->ref_len) * 2u * sizeof(float));
        }
        // Use cached baremetal/fft.h plan for reference chirp spectrum
        bm_status fst = sar_ref_fft_run_cached(n_fft, h_ref);
        if (fst != BM_OK) {
            sar_scratch_release(sc_slot, sc);
            return fst;
        }
        const float inv_n = 1.0f / (float)n_fft;
        for (uint32_t i = 0u; i < n_fft; i++) {
            const float re = h_ref[2u * i] * inv_n;
            const float im = -h_ref[2u * i + 1u] * inv_n;
            if (!isfinite(re) || !isfinite(im)) {
                sar_scratch_release(sc_slot, sc);
                return BM_ERR_NONFINITE;
            }
            h_ref[2u * i] = re;
            h_ref[2u * i + 1u] = im;
        }
    }

    rc_job job;
    memset(&job, 0, sizeof job);
    job.raw = raw;
    job.h_ref = h_ref;
    job.out = out;
    job.a_start = a_start;
    job.a_count = a_count;
    job.n_range = params->n_range;
    job.ref_len = params->ref_len;
    job.n_fft = n_fft;
    job.out_len = out_len;
    job.dechirp = dechirp;
    job.want_stats =
        (in_e_out != NULL || out_e_out != NULL || peak_out != NULL) ? 1 : 0;
    job.n_parts = n_parts;
    job.part_ws = part_ws;

    if (n_parts == 1u) {
        rc_worker(&job, 0u);
    } else {
        bm_sme_pool_run(rc_worker, &job, n_parts);
    }

    sar_scratch_release(sc_slot, sc);
    if (job.err != BM_OK) return (bm_status)job.err;

    if (job.want_stats) {
        double ie = 0.0, oe = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < n_parts; i++) {
            ie += job.in_e[i];
            oe += job.out_e[i];
            if (job.peak_mag[i] > pk) pk = job.peak_mag[i];
        }
        if (!isfinite(ie) || !isfinite(oe) || !isfinite(pk)) {
            return BM_ERR_NONFINITE;
        }
        if (in_e_out) *in_e_out = ie;
        if (out_e_out) *out_e_out = oe;
        if (peak_out) *peak_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_sar_range_compress_f32(
    const float *raw, const float *ref, float *out,
    const bm_sar_range_compress_params *params, bm_sar_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    double ie = 0.0, oe = 0.0, pk = 0.0;
    bm_status st = bm_cpu_sar_range_compress_range(
        raw, ref, out, params, 0u, params != NULL ? params->n_az : 0u,
        info != NULL ? &ie : NULL, info != NULL ? &oe : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->cpu_items = params->n_az;
        info->input_energy = ie;
        info->output_energy = oe;
        info->peak_mag = pk;
    }
    return BM_OK;
}

// ===========================================================================
// Pillar 2: Arbitrary-Trajectory 3D Time-Domain Backprojection (TDBP)
// ===========================================================================

typedef struct bp_job {
    const float *rc_data;
    const float *sensor_pos;
    const float *dem;
    float *slc_out;
    const bm_sar_backproject_params *p;
    uint32_t y_start;
    uint32_t y_count;
    float inv_dr;
    float alpha_hi;
    float alpha_lo;
    float ref_cyc_mod1;
    int want_stats;
    uint32_t n_parts;
    double out_e[BM_SME_MAX_THREADS];
    double peak_mag[BM_SME_MAX_THREADS];
    int err;
} bp_job;

static void bp_pixel_scalar(const bp_job *J, float gx, float gy, float gz,
                            float *acc_r, float *acc_i, int *bad_out)
{
    const bm_sar_backproject_params *p = J->p;
    const uint32_t na = p->n_az;
    const uint32_t nr = p->n_range;
    const float r0 = p->r0;
    const float inv_dr = J->inv_dr;
    const float ahi = J->alpha_hi;
    const float alo = J->alpha_lo;
    const float ref_c = J->ref_cyc_mod1;
    const bm_sar_interp imode = p->interp;
    float sr = 0.0f, si = 0.0f;

    for (uint32_t k = 0u; k < na; k++) {
        const float px = J->sensor_pos[3u * k];
        const float py = J->sensor_pos[3u * k + 1u];
        const float pz = J->sensor_pos[3u * k + 2u];
        float dx, dxl, dy, dyl, dz, dzl;
        scalar_two_sum(px, -gx, &dx, &dxl);
        scalar_two_sum(py, -gy, &dy, &dyl);
        scalar_two_sum(pz, -gz, &dz, &dzl);
        const float mx = fmaxf(fabsf(dx), fmaxf(fabsf(dy), fabsf(dz)));
        if (!isfinite(mx)) {
            *bad_out = 1;
            return;
        }
        float r_hi = 0.0f, r_lo = 0.0f;
        if (mx > 1.0e18f) {
            const float sx = dx / mx, sy = dy / mx, sz = dz / mx;
            r_hi = mx * sqrtf(fmaf(sx, sx, fmaf(sy, sy, sz * sz)));
        } else if (mx > 0.0f) {
            const float x2 = dx * dx, xe = fmaf(dx, dx, -x2);
            const float y2 = dy * dy, ye = fmaf(dy, dy, -y2);
            const float z2 = dz * dz, ze = fmaf(dz, dz, -z2);
            float s1, e1, s2, e2;
            scalar_two_sum(x2, y2, &s1, &e1);
            scalar_two_sum(s1, z2, &s2, &e2);
            const float c2 =
                2.0f * fmaf(dx, dxl, fmaf(dy, dyl, dz * dzl));
            const float d2_lo = e1 + e2 + xe + ye + ze + c2;
            r_hi = sqrtf(s2);
            if (r_hi > 0.0f) {
                r_lo = (fmaf(-r_hi, r_hi, s2) + d2_lo) * (0.5f / r_hi);
            }
        }
        const float u = (r_hi - r0) * inv_dr + r_lo * inv_dr;
        if (u < 0.0f || u > (float)(nr - 1u)) continue;
        float vr = 0.0f, vi = 0.0f;
        interp_c32_1d(J->rc_data + (size_t)k * (size_t)nr * 2u, nr, u, imode,
                      &vr, &vi);
        const float phi_hi = r_hi * ahi;
        const float phi_lo = fmaf(r_hi, ahi, -phi_hi);
        const float frac = (phi_hi - rintf(phi_hi)) + phi_lo +
                           fmaf(r_hi, alo, r_lo * ahi) - ref_c;
        float sn = 0.0f, cs = 1.0f;
        if (p->f_carrier > 0.0f) scalar_sincos_cyc(frac, &sn, &cs);
        sr = fmaf(vr, cs, fmaf(-vi, sn, sr));
        si = fmaf(vr, sn, fmaf(vi, cs, si));
    }
    if (!isfinite(sr) || !isfinite(si)) *bad_out = 1;
    *acc_r = sr;
    *acc_i = si;
}

static void bp_worker(void *vctx, uint32_t part)
{
    bp_job *J = (bp_job *)vctx;
    const bm_sar_backproject_params *p = J->p;
    const uint32_t lo = (uint32_t)(((uint64_t)J->y_count * part) / J->n_parts);
    const uint32_t hi =
        (uint32_t)(((uint64_t)J->y_count * (part + 1u)) / J->n_parts);
    const uint32_t nx = p->nx;
    const uint32_t na = p->n_az;
    const uint32_t nr = p->n_range;
    const float x0 = p->x0, dx_g = p->dx, y0 = p->y0, dy_g = p->dy, z0 = p->z0;
    const float r0 = p->r0, inv_dr = J->inv_dr;
    const float ahi = J->alpha_hi, alo = J->alpha_lo, ref_c = J->ref_cyc_mod1;
    const int has_fc = p->f_carrier > 0.0f;
    const bm_sar_interp imode = p->interp;
    const float32x4_t v_r0 = vdupq_n_f32(r0);
    const float32x4_t v_inv_dr = vdupq_n_f32(inv_dr);
    const float32x4_t v_ahi = vdupq_n_f32(ahi);
    const float32x4_t v_alo = vdupq_n_f32(alo);
    const float32x4_t v_ref_c = vdupq_n_f32(ref_c);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_max_u = vdupq_n_f32((float)(nr - 1u));
    const float32x4_t v_offs = {0.0f, 1.0f, 2.0f, 3.0f};
    const float nr_lim = (float)(nr - 1u);

    double loc_e = 0.0, loc_pk = 0.0;

    for (uint32_t ry = lo; ry < hi; ry++) {
        if (__atomic_load_n(&J->err, __ATOMIC_RELAXED) == BM_ERR_NONFINITE) {
            return;
        }
        const uint32_t y = J->y_start + ry;
        const float gy = fmaf((float)y, dy_g, y0);
        const float *dem_row =
            J->dem != NULL ? (J->dem + (size_t)y * (size_t)nx) : NULL;
        float *out_row = J->slc_out + (size_t)y * (size_t)nx * 2u;

        // Validate DEM row up front
        if (dem_row != NULL) {
            for (uint32_t x = 0u; x < nx; x++) {
                if (!isfinite(dem_row[x])) {
                    atomic_record_err(&J->err, BM_ERR_NONFINITE);
                    return;
                }
            }
        }

        // Private L1-resident pulse-outer tiled 4-wide NEON accumulation
        // (avoids 256x+ shared-memory writeback & snoop contention with GPU!)
        const uint32_t nx4 = nx & ~3u;
        const int want_stats = J->want_stats;
        if (nx4 > 0u) {
            float ar_buf[1024];
            float ai_buf[1024];
            const float32x4_t v_half = vdupq_n_f32(0.5f);
            const float32x4_t v_m05 = vdupq_n_f32(-0.5f);
            const float32x4_t v_1 = vdupq_n_f32(1.0f);
            const float32x4_t v_m25 = vdupq_n_f32(-2.5f);
            const float32x4_t v_15 = vdupq_n_f32(1.5f);
            const float32x4_t v_2 = vdupq_n_f32(2.0f);
            const int32x4_t v_i1 = vdupq_n_s32(1);
            const int32x4_t v_imax = vdupq_n_s32((int32_t)nr - 3);
            const float32x4_t v_z0 = vdupq_n_f32(z0);
            const float32x4_t v_x0 = vdupq_n_f32(x0);
            const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);

            for (uint32_t x0_t = 0u; x0_t < nx4; x0_t += 1024u) {
                const uint32_t xb =
                    (nx4 - x0_t) < 1024u ? (nx4 - x0_t) : 1024u;
                memset(ar_buf, 0, (size_t)xb * sizeof(float));
                memset(ai_buf, 0, (size_t)xb * sizeof(float));
                int tile_need_scalar = 0;

                for (uint32_t k = 0u; k < na && !tile_need_scalar; k++) {
                    const float *pk = J->sensor_pos + 3u * (size_t)k;
                    float dy_s, dyl_s;
                    scalar_two_sum(pk[1], -gy, &dy_s, &dyl_s);
                    const float y2_s = dy_s * dy_s;
                    const float ye_s = fmaf(dy_s, dy_s, -y2_s);
                    const float cy_s = dy_s * dyl_s;
                    const float32x4_t v_px = vdupq_n_f32(pk[0]);
                    const float32x4_t v_pz = vdupq_n_f32(pk[2]);
                    const float32x4_t v_y2 = vdupq_n_f32(y2_s);
                    const float32x4_t v_ye = vdupq_n_f32(ye_s);
                    const float32x4_t v_cy = vdupq_n_f32(cy_s);
                    const float *rc_k =
                        J->rc_data + (size_t)k * (size_t)nr * 2u;

                    for (uint32_t lx = 0u; lx < xb; lx += 4u) {
                        const uint32_t x = x0_t + lx;
                        const float32x4_t v_gx = vfmaq_n_f32(
                            v_x0, vaddq_f32(vdupq_n_f32((float)x), v_offs),
                            dx_g);
                        const float32x4_t v_gz =
                            dem_row != NULL ? vld1q_f32(dem_row + x) : v_z0;

                        float32x4_t dx, dxl, dz, dzl;
                        neon_two_sum(v_px, vnegq_f32(v_gx), &dx, &dxl);
                        neon_two_sum(v_pz, vnegq_f32(v_gz), &dz, &dzl);

                        const float32x4_t x2 = vmulq_f32(dx, dx);
                        const float32x4_t xe = vfmsq_f32(x2, dx, dx);
                        const float32x4_t z2 = vmulq_f32(dz, dz);
                        const float32x4_t ze = vfmsq_f32(z2, dz, dz);
                        float32x4_t s1, e1, s2, e2;
                        neon_two_sum(x2, v_y2, &s1, &e1);
                        neon_two_sum(s1, z2, &s2, &e2);
                        if (neon_any_nonfinite(s2)) {
                            tile_need_scalar = 1;
                            break;
                        }
                        const float32x4_t c2 = vmulq_n_f32(
                            vfmaq_f32(vfmaq_f32(v_cy, dx, dxl), dz, dzl), 2.0f);
                        const float32x4_t d2_lo = vaddq_f32(
                            vaddq_f32(vaddq_f32(e1, e2), v_ye),
                            vsubq_f32(c2, vaddq_f32(xe, ze)));
                        const float32x4_t r_hi = vsqrtq_f32(s2);
                        const uint32x4_t pos_m = vcgtq_f32(r_hi, v_zero);
                        const float32x4_t safe_r = vbslq_f32(pos_m, r_hi, v_1);
                        float32x4_t inv_r = vrecpeq_f32(safe_r);
                        inv_r = vmulq_f32(inv_r, vrecpsq_f32(safe_r, inv_r));
                        inv_r = vmulq_f32(inv_r, vrecpsq_f32(safe_r, inv_r));
                        const float32x4_t r_rem =
                            vaddq_f32(vfmsq_f32(s2, r_hi, r_hi), d2_lo);
                        const float32x4_t r_lo = vbslq_f32(
                            pos_m, vmulq_f32(vmulq_f32(r_rem, v_half), inv_r),
                            v_zero);

                        const float32x4_t u =
                            vfmaq_f32(vmulq_f32(vsubq_f32(r_hi, v_r0), v_inv_dr),
                                      r_lo, v_inv_dr);
                        const uint32x4_t in_b = vandq_u32(
                            vcgeq_f32(u, v_zero), vcleq_f32(u, v_max_u));
                        if (vmaxvq_u32(in_b) == 0u) continue;

                        float32x4_t vr, vi;
                        if (imode == BM_SAR_INTERP_CUBIC) {
                            const float32x4_t fl = vrndmq_f32(u);
                            const int32x4_t vi0 = vcvtq_s32_f32(fl);
                            const uint32x4_t fast_m = vandq_u32(
                                in_b, vandq_u32(vcgeq_s32(vi0, v_i1),
                                                vcleq_s32(vi0, v_imax)));
                            if (vminvq_u32(fast_m) != 0u) {
                                const float32x4_t t = vsubq_f32(u, fl);
                                const float32x4_t t2 = vmulq_f32(t, t);
                                const float32x4_t t3 = vmulq_f32(t2, t);
                                const float32x4_t w0 = vfmaq_f32(
                                    vfmaq_f32(t2, v_m05, t), v_m05, t3);
                                const float32x4_t w1 = vfmaq_f32(
                                    vfmaq_f32(v_1, v_m25, t2), v_15, t3);
                                const float32x4_t w2 = vfmsq_f32(
                                    vfmaq_f32(vmulq_f32(v_half, t), v_2, t2),
                                    v_15, t3);
                                const float32x4_t w3 = vfmaq_f32(
                                    vmulq_f32(v_m05, t2), v_half, t3);
                                int32_t i_arr[4];
                                vst1q_s32(i_arr, vi0);
                                const float *q0 =
                                    rc_k + 2u * (uint32_t)(i_arr[0] - 1);
                                const float *q1 =
                                    rc_k + 2u * (uint32_t)(i_arr[1] - 1);
                                const float *q2 =
                                    rc_k + 2u * (uint32_t)(i_arr[2] - 1);
                                const float *q3 =
                                    rc_k + 2u * (uint32_t)(i_arr[3] - 1);
                                const float32x4_t p0r = {q0[0], q1[0], q2[0],
                                                         q3[0]};
                                const float32x4_t p0i = {q0[1], q1[1], q2[1],
                                                         q3[1]};
                                const float32x4_t p1r = {q0[2], q1[2], q2[2],
                                                         q3[2]};
                                const float32x4_t p1i = {q0[3], q1[3], q2[3],
                                                         q3[3]};
                                const float32x4_t p2r = {q0[4], q1[4], q2[4],
                                                         q3[4]};
                                const float32x4_t p2i = {q0[5], q1[5], q2[5],
                                                         q3[5]};
                                const float32x4_t p3r = {q0[6], q1[6], q2[6],
                                                         q3[6]};
                                const float32x4_t p3i = {q0[7], q1[7], q2[7],
                                                         q3[7]};
                                vr = vfmaq_f32(
                                    vfmaq_f32(vfmaq_f32(vmulq_f32(w3, p3r), w2,
                                                        p2r),
                                              w1, p1r),
                                    w0, p0r);
                                vi = vfmaq_f32(
                                    vfmaq_f32(vfmaq_f32(vmulq_f32(w3, p3i), w2,
                                                        p2i),
                                              w1, p1i),
                                    w0, p0i);
                            } else {
                                float u_arr[4], vr_arr[4], vi_arr[4];
                                vst1q_f32(u_arr, u);
                                for (int l = 0; l < 4; l++) {
                                    interp_c32_1d(rc_k, nr, u_arr[l], imode,
                                                  &vr_arr[l], &vi_arr[l]);
                                }
                                vr = vld1q_f32(vr_arr);
                                vi = vld1q_f32(vi_arr);
                            }
                        } else {
                            float u_arr[4], vr_arr[4], vi_arr[4];
                            vst1q_f32(u_arr, u);
                            for (int l = 0; l < 4; l++) {
                                interp_c32_1d(rc_k, nr, u_arr[l], imode,
                                              &vr_arr[l], &vi_arr[l]);
                            }
                            vr = vld1q_f32(vr_arr);
                            vi = vld1q_f32(vi_arr);
                        }

                        float32x4_t acc_r = vld1q_f32(ar_buf + lx);
                        float32x4_t acc_i = vld1q_f32(ai_buf + lx);
                        if (has_fc) {
                            const float32x4_t p_hi = vmulq_f32(r_hi, v_ahi);
                            const float32x4_t p_lo =
                                vnegq_f32(vfmsq_f32(p_hi, r_hi, v_ahi));
                            float32x4_t frac = vsubq_f32(
                                vaddq_f32(
                                    vaddq_f32(
                                        vsubq_f32(p_hi, vrndnq_f32(p_hi)),
                                        p_lo),
                                    vfmaq_f32(vmulq_f32(r_lo, v_ahi), r_hi,
                                              v_alo)),
                                v_ref_c);
                            frac = vsubq_f32(frac, vrndnq_f32(frac));
                            float32x4_t sn, cs;
                            neon_sincos_cyc4(frac, &sn, &cs);
                            acc_r = vfmaq_f32(vfmsq_f32(acc_r, vi, sn), vr, cs);
                            acc_i = vfmaq_f32(vfmaq_f32(acc_i, vi, cs), vr, sn);
                        } else {
                            acc_r = vaddq_f32(acc_r, vr);
                            acc_i = vaddq_f32(acc_i, vi);
                        }
                        vst1q_f32(ar_buf + lx, acc_r);
                        vst1q_f32(ai_buf + lx, acc_i);
                    }
                }

                if (tile_need_scalar) {
                    for (uint32_t lx = 0u; lx < xb; lx++) {
                        const uint32_t x = x0_t + lx;
                        const float gx = fmaf((float)x, dx_g, x0);
                        const float gz = dem_row != NULL ? dem_row[x] : z0;
                        float ar = 0.0f, ai = 0.0f;
                        int bad = 0;
                        bp_pixel_scalar(J, gx, gy, gz, &ar, &ai, &bad);
                        if (bad) {
                            atomic_record_err(&J->err, BM_ERR_NONFINITE);
                            return;
                        }
                        out_row[2u * x] = ar;
                        out_row[2u * x + 1u] = ai;
                        if (want_stats) {
                            loc_e += (double)ar * (double)ar +
                                     (double)ai * (double)ai;
                            const double mg = hypot((double)ar, (double)ai);
                            if (mg > loc_pk) loc_pk = mg;
                        }
                    }
                } else if (want_stats) {
                    for (uint32_t lx = 0u; lx < xb; lx++) {
                        const uint32_t x = x0_t + lx;
                        const float ar = ar_buf[lx], ai = ai_buf[lx];
                        if (!isfinite(ar) || !isfinite(ai)) {
                            atomic_record_err(&J->err, BM_ERR_NONFINITE);
                            return;
                        }
                        out_row[2u * x] = ar;
                        out_row[2u * x + 1u] = ai;
                        loc_e += (double)ar * (double)ar +
                                 (double)ai * (double)ai;
                        const double mg = hypot((double)ar, (double)ai);
                        if (mg > loc_pk) loc_pk = mg;
                    }
                } else {
                    uint32x4_t bad_v = vdupq_n_u32(0u);
                    for (uint32_t lx = 0u; lx < xb; lx += 4u) {
                        const float32x4_t ar = vld1q_f32(ar_buf + lx);
                        const float32x4_t ai = vld1q_f32(ai_buf + lx);
                        bad_v = vorrq_u32(
                            bad_v,
                            vceqq_u32(
                                vandq_u32(vreinterpretq_u32_f32(ar), exp_m),
                                exp_m));
                        bad_v = vorrq_u32(
                            bad_v,
                            vceqq_u32(
                                vandq_u32(vreinterpretq_u32_f32(ai), exp_m),
                                exp_m));
                        float32x4x2_t pair = {{ar, ai}};
                        vst2q_f32(out_row + 2u * (x0_t + lx), pair);
                    }
                    if (vmaxvq_u32(bad_v) != 0u) {
                        atomic_record_err(&J->err, BM_ERR_NONFINITE);
                        return;
                    }
                }
            }
        }
        (void)nr_lim;
        for (uint32_t x = nx4; x < nx; x++) {
            const float gx = fmaf((float)x, dx_g, x0);
            const float gz = dem_row != NULL ? dem_row[x] : z0;
            float ar = 0.0f, ai = 0.0f;
            int bad = 0;
            bp_pixel_scalar(J, gx, gy, gz, &ar, &ai, &bad);
            if (bad) {
                atomic_record_err(&J->err, BM_ERR_NONFINITE);
                return;
            }
            out_row[2u * x] = ar;
            out_row[2u * x + 1u] = ai;
            if (want_stats) {
                loc_e += (double)ar * (double)ar + (double)ai * (double)ai;
                const double mg = hypot((double)ar, (double)ai);
                if (mg > loc_pk) loc_pk = mg;
            }
        }
    }

    J->out_e[part] = loc_e;
    J->peak_mag[part] = loc_pk;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_sar_backproject_row_range(
    const float *rc_data, const float *sensor_pos, const float *dem,
    float *slc_out, const bm_sar_backproject_params *params, uint32_t y_start,
    uint32_t y_end, int validate_shared, double *out_e_out, double *peak_out)
{
    bm_status st = bm_sar_backproject_params_check(params);
    if (st != BM_OK) return st;
    if (rc_data == NULL || sensor_pos == NULL || slc_out == NULL) {
        return BM_ERR_ARG;
    }
    if (y_start > y_end || y_end > params->ny) return BM_ERR_ARG;

    const size_t rc_bytes =
        (size_t)params->n_az * (size_t)params->n_range * 8u;
    const size_t pos_bytes = (size_t)params->n_az * 12u;
    const size_t dem_bytes =
        dem != NULL ? (size_t)params->ny * (size_t)params->nx * 4u : 0u;
    const size_t slc_bytes = (size_t)params->ny * (size_t)params->nx * 8u;
    if (ptrs_overlap(slc_out, slc_bytes, rc_data, rc_bytes) ||
        ptrs_overlap(slc_out, slc_bytes, sensor_pos, pos_bytes) ||
        (dem != NULL && ptrs_overlap(slc_out, slc_bytes, dem, dem_bytes))) {
        return BM_ERR_ARG;
    }

    if (validate_shared) {
        const size_t n_rc = (size_t)params->n_az * (size_t)params->n_range * 2u;
        for (size_t i = 0u; i < n_rc; i++) {
            if (!isfinite(rc_data[i])) return BM_ERR_NONFINITE;
        }
        const size_t n_pos = (size_t)params->n_az * 3u;
        for (size_t i = 0u; i < n_pos; i++) {
            if (!isfinite(sensor_pos[i])) return BM_ERR_NONFINITE;
        }
    }

    const uint32_t y_count = y_end - y_start;
    if (y_count == 0u) {
        if (out_e_out) *out_e_out = 0.0;
        if (peak_out) *peak_out = 0.0;
        return BM_OK;
    }

    const double c =
        params->c_light == 0.0f ? (double)BM_SAR_C_LIGHT_DEFAULT
                                : (double)params->c_light;
    const double alpha = 2.0 * (double)params->f_carrier / c;
    const float alpha_hi = (float)alpha;
    const float alpha_lo = (float)(alpha - (double)alpha_hi);
    const double ref_cyc = alpha * (double)params->r_ref;
    const float ref_cyc_mod1 = (float)(ref_cyc - rint(ref_cyc));

    bp_job job;
    memset(&job, 0, sizeof job);
    job.rc_data = rc_data;
    job.sensor_pos = sensor_pos;
    job.dem = dem;
    job.slc_out = slc_out;
    job.p = params;
    job.y_start = y_start;
    job.y_count = y_count;
    job.inv_dr = 1.0f / params->dr;
    job.alpha_hi = alpha_hi;
    job.alpha_lo = alpha_lo;
    job.ref_cyc_mod1 = ref_cyc_mod1;
    job.want_stats = (out_e_out != NULL || peak_out != NULL) ? 1 : 0;
    job.n_parts = resolve_threads(params->threads, y_count, 1u);

    if (job.n_parts == 1u) {
        bp_worker(&job, 0u);
    } else {
        bm_sme_pool_run(bp_worker, &job, job.n_parts);
    }
    if (job.err != BM_OK) return (bm_status)job.err;

    if (job.want_stats) {
        double oe = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < job.n_parts; i++) {
            oe += job.out_e[i];
            if (job.peak_mag[i] > pk) pk = job.peak_mag[i];
        }
        if (!isfinite(oe) || !isfinite(pk)) return BM_ERR_NONFINITE;
        if (out_e_out) *out_e_out = oe;
        if (peak_out) *peak_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_sar_backproject_f32(
    const float *rc_data, const float *sensor_pos, const float *dem,
    float *slc_out, const bm_sar_backproject_params *params, bm_sar_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    double oe = 0.0, pk = 0.0;
    bm_status st = bm_cpu_sar_backproject_row_range(
        rc_data, sensor_pos, dem, slc_out, params, 0u,
        params != NULL ? params->ny : 0u, 1, info != NULL ? &oe : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->cpu_items = params->ny;
        info->output_energy = oe;
        info->peak_mag = pk;
    }
    return BM_OK;
}

// ===========================================================================
// Pillar 3: Wavenumber-Domain Omega-K (w-k) Migration with Stolt Interpolation
// ===========================================================================

typedef struct ok_job {
    float *spec;     // [n_az, n_range] complex in-place
    float *row_tmp;  // n_parts * 2 * n_range floats
    const bm_sar_omega_k_params *p;
    double kr0;
    double dkr;
    double dkx;
    double kxc;
    double ky0;
    double r_ref;
    double r_shift; // r_ref - r0
    int rfm_only;
    uint32_t n_parts;
    int err;
} ok_job;

static void ok_rfm_stolt_worker(void *vctx, uint32_t part)
{
    ok_job *J = (ok_job *)vctx;
    const uint32_t na = J->p->n_az;
    const uint32_t nr = J->p->n_range;
    const uint32_t lo = (uint32_t)(((uint64_t)na * part) / J->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)na * (part + 1u)) / J->n_parts);
    const uint32_t half_r = nr >> 1u;
    const double kr0 = J->kr0, dkr = J->dkr, inv_dkr = 1.0 / dkr;
    const double dkx = J->dkx, kxc = J->kxc, ky0 = J->ky0;
    const double r_ref = J->r_ref, r_sh = J->r_shift;
    const double kx_span = (double)na * dkx;
    const bm_sar_interp imode = J->p->interp;
    float *row_sh = J->row_tmp + (size_t)part * 2u * (size_t)nr;

    for (uint32_t p = lo; p < hi; p++) {
        // Wrapped azimuth wavenumber centered around Doppler centroid kxc
        const double raw_kx = dkx * (double)p;
        const double kx =
            kxc + (raw_kx - kxc) - kx_span * rint((raw_kx - kxc) / kx_span);
        const double kx2 = kx * kx;
        float *row = J->spec + (size_t)p * (size_t)nr * 2u;

        // Step 1: Unitary RFM (+ optional range origin shift to r_ref for Stolt)
        for (uint32_t q = 0u; q < nr; q++) {
            const int qs = (q < half_r) ? (int)q : ((int)q - (int)nr);
            const double dk = dkr * (double)qs;
            const double kr = kr0 + dk;
            const uint32_t q_sh = (q + half_r) & (nr - 1u);
            if (kr <= 0.0 || kr * kr <= kx2) {
                if (J->rfm_only) {
                    row[2u * q] = 0.0f;
                    row[2u * q + 1u] = 0.0f;
                } else {
                    row_sh[2u * q_sh] = 0.0f;
                    row_sh[2u * q_sh + 1u] = 0.0f;
                }
                continue;
            }
            const double kz = sqrt(kr * kr - kx2);
            // Exact unitary RFM phase: R_ref * (sqrt(kr^2 - kx^2) - kr)
            double ph = r_ref * (kz - kr);
            if (!J->rfm_only) {
                // Shift fast-time origin from r0 to r_ref so Stolt sees slowly
                // varying phase exp(-j*(R_t - R_ref)*kz)
                ph += r_sh * dk;
            }
            const double cyc = ph * SAR_INV_TWO_PI;
            const double ph_r = SAR_TWO_PI * (cyc - rint(cyc));
            const float cs = (float)cos(ph_r);
            const float sn = (float)sin(ph_r);
            const float sr = row[2u * q], si = row[2u * q + 1u];
            const float yr = fmaf(sr, cs, -si * sn);
            const float yi = fmaf(sr, sn, si * cs);
            if (J->rfm_only) {
                row[2u * q] = yr;
                row[2u * q + 1u] = yi;
            } else {
                row_sh[2u * q_sh] = yr;
                row_sh[2u * q_sh + 1u] = yi;
            }
        }

        if (J->rfm_only) continue;

        // Step 2: Exact Stolt interpolation ky = ky0 + dk -> kr* = sqrt(ky^2 + kx^2)
        // followed by unitary origin shift back from r_ref to r0
        for (uint32_t q = 0u; q < nr; q++) {
            const int qs = (q < half_r) ? (int)q : ((int)q - (int)nr);
            const double dk = dkr * (double)qs;
            const double ky = ky0 + dk;
            if (ky <= 0.0) {
                row[2u * q] = 0.0f;
                row[2u * q + 1u] = 0.0f;
                continue;
            }
            const double kr_s = sqrt(ky * ky + kx2);
            const float u_sh = (float)((kr_s - kr0) * inv_dkr + (double)half_r);
            if (u_sh < 0.0f || u_sh > (float)(nr - 1u)) {
                row[2u * q] = 0.0f;
                row[2u * q + 1u] = 0.0f;
                continue;
            }
            float vr = 0.0f, vi = 0.0f;
            interp_c32_1d(row_sh, nr, u_sh, imode, &vr, &vi);
            const double ph_b = -r_sh * dk;
            const double cyc = ph_b * SAR_INV_TWO_PI;
            const double ph_r = SAR_TWO_PI * (cyc - rint(cyc));
            const float cs = (float)cos(ph_r);
            const float sn = (float)sin(ph_r);
            row[2u * q] = fmaf(vr, cs, -vi * sn);
            row[2u * q + 1u] = fmaf(vr, sn, vi * cs);
        }
    }
}

bm_status bm_cpu_sar_omega_k_f32(const float *rc_in, float *slc_out,
                                 const bm_sar_omega_k_params *params,
                                 bm_sar_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_sar_omega_k_params_check(params);
    if (st != BM_OK) return st;
    if (rc_in == NULL || slc_out == NULL) return BM_ERR_ARG;

    const size_t n_cplx = (size_t)params->n_az * (size_t)params->n_range;
    const size_t bytes = n_cplx * 8u;
    if (ptrs_partial_overlap(rc_in, slc_out, bytes)) return BM_ERR_ARG;

    double in_e = 0.0;
    for (size_t i = 0u; i < n_cplx; i++) {
        const float re = rc_in[2u * i], im = rc_in[2u * i + 1u];
        if (!isfinite(re) || !isfinite(im)) return BM_ERR_NONFINITE;
        in_e += (double)re * (double)re + (double)im * (double)im;
    }

    const uint32_t thr = resolve_threads(params->threads, params->n_az, 1u);
    bm_fft_desc fd_fwd = {2u,         params->n_az, params->n_range,
                          1u,         BM_FFT_C2C,   BM_FFT_FORWARD,
                          BM_FFT_SCALE_NONE};
    bm_fft_desc fd_inv = {2u,         params->n_az, params->n_range,
                          1u,         BM_FFT_C2C,   BM_FFT_INVERSE,
                          BM_FFT_SCALE_INV_N};
    bm_cpu_fft *p_fwd = NULL;
    bm_cpu_fft *p_inv = NULL;
    st = bm_cpu_fft_create(&fd_fwd, thr, &p_fwd);
    if (st != BM_OK) return st;
    st = bm_cpu_fft_create(&fd_inv, thr, &p_inv);
    if (st != BM_OK) {
        bm_cpu_fft_free(p_fwd);
        return st;
    }

    int sc_slot = -1;
    const size_t ws_bytes =
        (size_t)thr * (size_t)params->n_range * 2u * sizeof(float);
    float *row_tmp = (float *)sar_scratch_borrow(ws_bytes, &sc_slot);
    if (row_tmp == NULL) {
        bm_cpu_fft_free(p_fwd);
        bm_cpu_fft_free(p_inv);
        return BM_ERR_MEMORY;
    }

    // 1. 2D Forward FFT (baremetal/fft.h)
    st = bm_cpu_fft_run(p_fwd, rc_in, slc_out);
    if (st == BM_OK) {
        // 2. RFM + Stolt interpolation across azimuth wavenumber rows
        const double c =
            params->c_light == 0.0f ? (double)BM_SAR_C_LIGHT_DEFAULT
                                    : (double)params->c_light;
        const double kr0 = 2.0 * SAR_TWO_PI * (double)params->f_carrier / c;
        const double r_ref =
            params->r_ref > 0.0f
                ? (double)params->r_ref
                : (double)params->r0 +
                      0.5 * (double)params->n_range * (double)params->dr;
        const double sq = (double)params->squint_rad;
        ok_job job;
        memset(&job, 0, sizeof job);
        job.spec = slc_out;
        job.row_tmp = row_tmp;
        job.p = params;
        job.kr0 = kr0;
        job.dkr = SAR_TWO_PI / ((double)params->n_range * (double)params->dr);
        job.dkx = SAR_TWO_PI / ((double)params->n_az * (double)params->dx_az);
        job.kxc = kr0 * sin(sq);
        job.ky0 = kr0 * cos(sq);
        job.r_ref = r_ref;
        job.r_shift = r_ref - (double)params->r0;
        job.rfm_only = (params->flags & BM_SAR_FLAG_OMEGA_K_RFM_ONLY) != 0u;
        job.n_parts = thr;

        if (thr == 1u) {
            ok_rfm_stolt_worker(&job, 0u);
        } else {
            bm_sme_pool_run(ok_rfm_stolt_worker, &job, thr);
        }
        // 3. 2D Inverse FFT (baremetal/fft.h)
        st = bm_cpu_fft_run(p_inv, slc_out, slc_out);
    }

    sar_scratch_release(sc_slot, row_tmp);
    bm_cpu_fft_free(p_fwd);
    bm_cpu_fft_free(p_inv);
    if (st != BM_OK) return st;

    double out_e = 0.0, pk = 0.0;
    for (size_t i = 0u; i < n_cplx; i++) {
        const float re = slc_out[2u * i], im = slc_out[2u * i + 1u];
        if (!isfinite(re) || !isfinite(im)) return BM_ERR_NONFINITE;
        out_e += (double)re * (double)re + (double)im * (double)im;
        const double mg = hypot((double)re, (double)im);
        if (mg > pk) pk = mg;
    }
    if (!isfinite(in_e) || !isfinite(out_e) || !isfinite(pk)) {
        return BM_ERR_NONFINITE;
    }
    if (info != NULL) {
        info->cpu_items = params->n_az;
        info->input_energy = in_e;
        info->output_energy = out_e;
        info->peak_mag = pk;
    }
    return BM_OK;
}

// ===========================================================================
// Pillar 4: Iterative Phase-Gradient Autofocus (PGA)
// ===========================================================================

typedef struct pga_job {
    float *w_buf;      // [n_range, n_az] complex (transposed contiguous range lines)
    uint32_t *peak_ix; // [n_range]
    double *prof_part; // [n_parts, n_az]
    double *cross_re;  // [n_parts, n_az]
    double *cross_im;  // [n_parts, n_az]
    const float *comp_cs; // [n_az, 2] complex exp(-j * delta_phi[k]) / n_az
    float *part_ws;    // [n_parts, 4 * n_az]
    uint32_t n_az;
    uint32_t n_range;
    uint32_t half_win;
    uint32_t n_parts;
    int err;
} pga_job;

static void pga_peak_prof_worker(void *vctx, uint32_t part)
{
    pga_job *J = (pga_job *)vctx;
    const uint32_t nr = J->n_range;
    const uint32_t na = J->n_az;
    const uint32_t lo = (uint32_t)(((uint64_t)nr * part) / J->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)nr * (part + 1u)) / J->n_parts);
    double *prof = J->prof_part + (size_t)part * (size_t)na;
    memset(prof, 0, (size_t)na * sizeof(double));

    for (uint32_t r = lo; r < hi; r++) {
        const float *row = J->w_buf + (size_t)r * (size_t)na * 2u;
        uint32_t best_a = 0u;
        float best_p = -1.0f;
        for (uint32_t a = 0u; a < na; a++) {
            const float re = row[2u * a], im = row[2u * a + 1u];
            const float p = fmaf(re, re, im * im);
            if (p > best_p) {
                best_p = p;
                best_a = a;
            }
        }
        J->peak_ix[r] = best_a;
        const uint32_t mask = na - 1u;
        for (uint32_t a = 0u; a < na; a++) {
            const uint32_t sa = (a + best_a) & mask;
            const float re = row[2u * sa], im = row[2u * sa + 1u];
            prof[a] += (double)re * (double)re + (double)im * (double)im;
        }
    }
}

static void pga_cross_worker(void *vctx, uint32_t part)
{
    pga_job *J = (pga_job *)vctx;
    const uint32_t nr = J->n_range;
    const uint32_t na = J->n_az;
    const uint32_t half_a = na >> 1u;
    const uint32_t mask = na - 1u;
    const uint32_t hw = J->half_win;
    const uint32_t lo = (uint32_t)(((uint64_t)nr * part) / J->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)nr * (part + 1u)) / J->n_parts);
    double *cre = J->cross_re + (size_t)part * (size_t)na;
    double *cim = J->cross_im + (size_t)part * (size_t)na;
    memset(cre, 0, (size_t)na * sizeof(double));
    memset(cim, 0, (size_t)na * sizeof(double));
    float *buf = J->part_ws + (size_t)part * 4u * (size_t)na;
    float *tmp = buf + 2u * (size_t)na;

    for (uint32_t r = lo; r < hi; r++) {
        const float *row = J->w_buf + (size_t)r * (size_t)na * 2u;
        const uint32_t pk = J->peak_ix[r];
        for (uint32_t a = 0u; a < na; a++) {
            const uint32_t dist = (a <= half_a) ? a : (na - a);
            if (dist <= hw) {
                const uint32_t sa = (a + pk) & mask;
                buf[2u * a] = row[2u * sa];
                buf[2u * a + 1u] = row[2u * sa + 1u];
            } else {
                buf[2u * a] = 0.0f;
                buf[2u * a + 1u] = 0.0f;
            }
        }
        sar_fft_1d_f32(buf, tmp, na, 0);
        // Wahl-Eichel ML gradient in FFTSHIFT aperture order m = 0..na-2
        for (uint32_t m = 0u; m + 1u < na; m++) {
            const uint32_t k0 = (m + half_a) & mask;
            const uint32_t k1 = (m + 1u + half_a) & mask;
            const double g0r = (double)buf[2u * k0];
            const double g0i = (double)buf[2u * k0 + 1u];
            const double g1r = (double)buf[2u * k1];
            const double g1i = (double)buf[2u * k1 + 1u];
            cre[m] += g1r * g0r + g1i * g0i;
            cim[m] += g1i * g0r - g1r * g0i;
        }
    }
}

static void pga_comp_worker(void *vctx, uint32_t part)
{
    pga_job *J = (pga_job *)vctx;
    const uint32_t nr = J->n_range;
    const uint32_t na = J->n_az;
    const uint32_t lo = (uint32_t)(((uint64_t)nr * part) / J->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)nr * (part + 1u)) / J->n_parts);
    float *buf = J->part_ws + (size_t)part * 4u * (size_t)na;
    float *tmp = buf + 2u * (size_t)na;
    const float *H = J->comp_cs;

    for (uint32_t r = lo; r < hi; r++) {
        float *row = J->w_buf + (size_t)r * (size_t)na * 2u;
        memcpy(buf, row, (size_t)na * 2u * sizeof(float));
        sar_fft_1d_f32(buf, tmp, na, 0);
        for (uint32_t k = 0u; k < na; k++) {
            const float ar = buf[2u * k], ai = buf[2u * k + 1u];
            const float hr = H[2u * k], hi_ = H[2u * k + 1u];
            buf[2u * k] = fmaf(ar, hr, -ai * hi_);
            buf[2u * k + 1u] = fmaf(ar, hi_, ai * hr);
        }
        sar_fft_1d_f32(buf, tmp, na, 1);
        memcpy(row, buf, (size_t)na * 2u * sizeof(float));
    }
}

bm_status bm_cpu_sar_pga_autofocus_f32(const float *slc_in, float *slc_out,
                                       float *phase_err_out,
                                       const bm_sar_pga_params *params,
                                       bm_sar_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_sar_pga_params_check(params);
    if (st != BM_OK) return st;
    if (slc_in == NULL || slc_out == NULL) return BM_ERR_ARG;

    const uint32_t na = params->n_az;
    const uint32_t nr = params->n_range;
    const size_t n_cplx = (size_t)na * (size_t)nr;
    const size_t slc_bytes = n_cplx * 8u;
    const size_t pe_bytes = (size_t)na * 4u;
    if (ptrs_partial_overlap(slc_in, slc_out, slc_bytes)) return BM_ERR_ARG;
    if (phase_err_out != NULL) {
        if (ptrs_overlap(phase_err_out, pe_bytes, slc_in, slc_bytes) ||
            ptrs_overlap(phase_err_out, pe_bytes, slc_out, slc_bytes)) {
            return BM_ERR_ARG;
        }
    }

    double in_e = 0.0;
    for (size_t i = 0u; i < n_cplx; i++) {
        const float re = slc_in[2u * i], im = slc_in[2u * i + 1u];
        if (!isfinite(re) || !isfinite(im)) return BM_ERR_NONFINITE;
        in_e += (double)re * (double)re + (double)im * (double)im;
    }

    const uint32_t n_parts = resolve_threads(params->threads, nr, 2u);
    const size_t w_sz = n_cplx * 2u * sizeof(float);
    const size_t pk_sz = ((size_t)nr * sizeof(uint32_t) + 15u) & ~(size_t)15u;
    const size_t prof_sz = (size_t)n_parts * (size_t)na * sizeof(double);
    const size_t cr_sz = (size_t)n_parts * (size_t)na * sizeof(double);
    const size_t cs_sz = (size_t)na * 2u * sizeof(float);
    const size_t ws_sz = (size_t)n_parts * 4u * (size_t)na * sizeof(float);
    const size_t tot_sz =
        w_sz + pk_sz + prof_sz + 2u * cr_sz + cs_sz + ws_sz +
        (size_t)na * 3u * sizeof(double);

    int sc_slot = -1;
    uint8_t *raw_sc = (uint8_t *)sar_scratch_borrow(tot_sz, &sc_slot);
    if (raw_sc == NULL) return BM_ERR_MEMORY;

    uint8_t *ptr = raw_sc;
    float *w_buf = (float *)ptr;
    ptr += w_sz;
    uint32_t *peak_ix = (uint32_t *)ptr;
    ptr += pk_sz;
    double *prof_part = (double *)ptr;
    ptr += prof_sz;
    double *cross_re = (double *)ptr;
    ptr += cr_sz;
    double *cross_im = (double *)ptr;
    ptr += cr_sz;
    float *comp_cs = (float *)ptr;
    ptr += cs_sz;
    float *part_ws = (float *)ptr;
    ptr += ws_sz;
    double *phi_tot = (double *)ptr;
    ptr += (size_t)na * sizeof(double);
    double *phi_step = (double *)ptr;
    ptr += (size_t)na * sizeof(double);
    double *prof_sum = (double *)ptr;
    memset(phi_tot, 0, (size_t)na * sizeof(double));

    // Transpose slc_in[na, nr] -> w_buf[nr, na] so every range line is contiguous
    for (uint32_t a = 0u; a < na; a++) {
        const float *sr = slc_in + (size_t)a * (size_t)nr * 2u;
        for (uint32_t r = 0u; r < nr; r++) {
            float *dr = w_buf + ((size_t)r * (size_t)na + (size_t)a) * 2u;
            dr[0] = sr[2u * r];
            dr[1] = sr[2u * r + 1u];
        }
    }

    uint32_t init_h = 0u, min_h = 0u;
    float thresh_ratio = 0.0f;
    pga_resolve_win(params, &init_h, &min_h, &thresh_ratio);
    const int geo_win = (params->flags & BM_SAR_FLAG_PGA_GEOMETRIC_WIN) != 0u;
    const uint32_t half_a = na >> 1u;
    const uint32_t mask = na - 1u;
    uint32_t prev_hw = init_h;
    double last_rms = 0.0;

    pga_job job;
    memset(&job, 0, sizeof job);
    job.w_buf = w_buf;
    job.peak_ix = peak_ix;
    job.prof_part = prof_part;
    job.cross_re = cross_re;
    job.cross_im = cross_im;
    job.comp_cs = comp_cs;
    job.part_ws = part_ws;
    job.n_az = na;
    job.n_range = nr;
    job.n_parts = n_parts;

    const double m_bar = 0.5 * (double)(na - 1u);
    const double sum_dm2 =
        (double)na * ((double)na * (double)na - 1.0) / 12.0;
    const float inv_na = 1.0f / (float)na;

    for (uint32_t it = 0u; it < params->n_iters; it++) {
        // 1. Strongest target per range bin + shifted power profile
        if (n_parts == 1u) {
            pga_peak_prof_worker(&job, 0u);
        } else {
            bm_sme_pool_run(pga_peak_prof_worker, &job, n_parts);
        }

        // 2. Adaptive (or geometric) azimuth half-window
        uint32_t hw = init_h;
        if (geo_win) {
            hw = it < 31u ? (init_h >> it) : min_h;
            if (hw < min_h) hw = min_h;
        } else {
            for (uint32_t a = 0u; a < na; a++) {
                double s = 0.0;
                for (uint32_t pt = 0u; pt < n_parts; pt++) {
                    s += prof_part[(size_t)pt * (size_t)na + a];
                }
                prof_sum[a] = s;
            }
            const double p_peak = prof_sum[0u];
            double p_floor = 0.0;
            const uint32_t q1 = na >> 2u;
            const uint32_t q3 = q1 + half_a;
            for (uint32_t a = q1; a < q3; a++) p_floor += prof_sum[a];
            p_floor /= (double)(q3 - q1);
            const double thr =
                fmax((double)thresh_ratio * p_peak, 3.0 * p_floor);
            uint32_t h_cap =
                (it == 0u) ? init_h
                           : (prev_hw > min_h ? (uint32_t)((prev_hw * 4u) / 5u)
                                              : min_h);
            if (it > 0u && h_cap == prev_hw && h_cap > min_h) h_cap--;
            if (h_cap < min_h) h_cap = min_h;
            uint32_t h_floor = (it < 31u) ? (init_h >> it) : min_h;
            if (h_floor < min_h) h_floor = min_h;
            uint32_t h_meas = h_floor;
            if (p_peak > 0.0) {
                for (uint32_t d = h_cap; d >= 1u; d--) {
                    const double sym = 0.5 * (prof_sum[d] + prof_sum[na - d]);
                    if (sym > thr) {
                        h_meas = (3u * d + 1u) >> 1u;
                        break;
                    }
                    if (d == 1u) break;
                }
            }
            hw = h_meas < h_floor ? h_floor : h_meas;
            if (hw > h_cap) hw = h_cap;
            if (hw > prev_hw) hw = prev_hw;
        }
        prev_hw = hw;
        job.half_win = hw;

        // 3. Windowed shifted FFT + Wahl-Eichel ML phase gradient
        if (n_parts == 1u) {
            pga_cross_worker(&job, 0u);
        } else {
            bm_sme_pool_run(pga_cross_worker, &job, n_parts);
        }

        // 4. Cumulative integration + linear-ramp & mean removal (FFTSHIFT order)
        phi_step[0u] = 0.0;
        for (uint32_t m = 0u; m + 1u < na; m++) {
            double cr = 0.0, ci = 0.0;
            for (uint32_t pt = 0u; pt < n_parts; pt++) {
                cr += cross_re[(size_t)pt * (size_t)na + m];
                ci += cross_im[(size_t)pt * (size_t)na + m];
            }
            const double dphi = (cr == 0.0 && ci == 0.0) ? 0.0 : atan2(ci, cr);
            phi_step[m + 1u] = phi_step[m] + dphi;
        }
        double mean_p = 0.0, num_slope = 0.0;
        for (uint32_t m = 0u; m < na; m++) mean_p += phi_step[m];
        mean_p /= (double)na;
        for (uint32_t m = 0u; m < na; m++) {
            num_slope += ((double)m - m_bar) * (phi_step[m] - mean_p);
        }
        const double slope = sum_dm2 > 0.0 ? (num_slope / sum_dm2) : 0.0;
        double step_sq = 0.0;
        for (uint32_t m = 0u; m < na; m++) {
            const double dp =
                (phi_step[m] - mean_p) - slope * ((double)m - m_bar);
            step_sq += dp * dp;
            phi_tot[m] += dp;
            const uint32_t k = (m + half_a) & mask;
            comp_cs[2u * k] = (float)cos(-dp) * inv_na;
            comp_cs[2u * k + 1u] = (float)sin(-dp) * inv_na;
        }
        last_rms = sqrt(step_sq / (double)na);

        // 5. Phase-error compensation across all range lines
        if (n_parts == 1u) {
            pga_comp_worker(&job, 0u);
        } else {
            bm_sme_pool_run(pga_comp_worker, &job, n_parts);
        }
    }

    // Transpose w_buf[nr, na] -> slc_out[na, nr] and compute output stats
    double out_e = 0.0, pk = 0.0;
    int bad_out = 0;
    for (uint32_t a = 0u; a < na; a++) {
        float *dr = slc_out + (size_t)a * (size_t)nr * 2u;
        for (uint32_t r = 0u; r < nr; r++) {
            const float *sr =
                w_buf + ((size_t)r * (size_t)na + (size_t)a) * 2u;
            const float re = sr[0], im = sr[1];
            if (!isfinite(re) || !isfinite(im)) bad_out = 1;
            dr[2u * r] = re;
            dr[2u * r + 1u] = im;
            out_e += (double)re * (double)re + (double)im * (double)im;
            const double mg = hypot((double)re, (double)im);
            if (mg > pk) pk = mg;
        }
    }
    if (phase_err_out != NULL) {
        for (uint32_t m = 0u; m < na; m++) {
            const uint32_t k = (m + half_a) & mask;
            phase_err_out[k] = (float)phi_tot[m];
        }
    }

    sar_scratch_release(sc_slot, raw_sc);
    if (bad_out || !isfinite(in_e) || !isfinite(out_e) || !isfinite(pk) ||
        !isfinite(last_rms)) {
        return BM_ERR_NONFINITE;
    }
    if (info != NULL) {
        info->cpu_items = nr;
        info->iters_used = params->n_iters;
        info->converged = last_rms < 0.05 ? 1u : 0u;
        info->final_half_win = prev_hw;
        info->input_energy = in_e;
        info->output_energy = out_e;
        info->peak_mag = pk;
        info->final_rel_res = last_rms;
    }
    return BM_OK;
}

// ===========================================================================
// Pillar 5: InSAR Coherence, Multilook, Goldstein Filter & 2D DCT-WLS Unwrap
// ===========================================================================

static inline float wrap_phase_f32(float d)
{
    return d - (float)SAR_TWO_PI * rintf(d * (float)SAR_INV_TWO_PI);
}

static inline uint32_t clamp_u32_i32(int v, uint32_t n)
{
    if (v < 0) return 0u;
    if ((uint32_t)v >= n) return n - 1u;
    return (uint32_t)v;
}

typedef struct insar_s1_job {
    const float *slc1;
    const float *slc2;
    float *interf; // [ny, nx, 2]
    float *coh;    // [ny, nx]
    float *wrap;   // optional [ny, nx]
    uint32_t ny;
    uint32_t nx;
    uint32_t ml_ry;
    uint32_t ml_rx;
    uint32_t y_start;
    uint32_t y_count;
    uint32_t n_parts;
    double sum_coh[BM_SME_MAX_THREADS];
    double max_coh[BM_SME_MAX_THREADS];
    int err;
} insar_s1_job;

static void insar_s1_worker(void *vctx, uint32_t part)
{
    insar_s1_job *J = (insar_s1_job *)vctx;
    const uint32_t lo = (uint32_t)(((uint64_t)J->y_count * part) / J->n_parts);
    const uint32_t hi =
        (uint32_t)(((uint64_t)J->y_count * (part + 1u)) / J->n_parts);
    const uint32_t ny = J->ny, nx = J->nx;
    const int ry_i = (int)J->ml_ry, rx_i = (int)J->ml_rx;
    double loc_sum = 0.0, loc_max = 0.0;

    // Validate own rows + halo rows read by this worker
    if (lo < hi) {
        const uint32_t y_lo =
            clamp_u32_i32((int)(J->y_start + lo) - ry_i, ny);
        const uint32_t y_hi =
            clamp_u32_i32((int)(J->y_start + hi - 1u) + ry_i, ny);
        for (uint32_t y = y_lo; y <= y_hi; y++) {
            const float *a = J->slc1 + (size_t)y * (size_t)nx * 2u;
            const float *b = J->slc2 + (size_t)y * (size_t)nx * 2u;
            for (uint32_t x = 0u; x < 2u * nx; x++) {
                if (!isfinite(a[x]) || !isfinite(b[x])) {
                    atomic_record_err(&J->err, BM_ERR_NONFINITE);
                    return;
                }
            }
        }
    }

    for (uint32_t k = lo; k < hi; k++) {
        if (__atomic_load_n(&J->err, __ATOMIC_RELAXED) == BM_ERR_NONFINITE) {
            return;
        }
        const uint32_t y = J->y_start + k;
        float *ir = J->interf + (size_t)y * (size_t)nx * 2u;
        float *cr = J->coh + (size_t)y * (size_t)nx;
        float *wr = J->wrap != NULL ? (J->wrap + (size_t)y * (size_t)nx) : NULL;

        if (ry_i == 0 && rx_i == 0) {
            const float *a = J->slc1 + (size_t)y * (size_t)nx * 2u;
            const float *b = J->slc2 + (size_t)y * (size_t)nx * 2u;
            for (uint32_t x = 0u; x < nx; x++) {
                const float ar = a[2u * x], ai = a[2u * x + 1u];
                const float br = b[2u * x], bi = b[2u * x + 1u];
                // Safe scaled product for extreme magnitudes
                const float ma = fmaxf(fabsf(ar), fabsf(ai));
                const float mb = fmaxf(fabsf(br), fabsf(bi));
                const float re = fmaf(ar, br, ai * bi);
                const float im = fmaf(ai, br, -ar * bi);
                if (!isfinite(re) || !isfinite(im)) {
                    atomic_record_err(&J->err, BM_ERR_NONFINITE);
                    return;
                }
                ir[2u * x] = re;
                ir[2u * x + 1u] = im;
                const float g = (ma > 0.0f && mb > 0.0f) ? 1.0f : 0.0f;
                cr[x] = g;
                if (wr != NULL) {
                    wr[x] = (re == 0.0f && im == 0.0f) ? 0.0f : atan2f(im, re);
                }
                loc_sum += (double)g;
                if ((double)g > loc_max) loc_max = (double)g;
            }
            continue;
        }

        // O(rx + ry) running-window sum across x for row y!
        double s_re = 0.0, s_im = 0.0, s_p1 = 0.0, s_p2 = 0.0;
        // Initialize window centered at x = 0: dx in [-rx, +rx]
        for (int dy = -ry_i; dy <= ry_i; dy++) {
            const uint32_t yy = clamp_u32_i32((int)y + dy, ny);
            const float *a = J->slc1 + (size_t)yy * (size_t)nx * 2u;
            const float *b = J->slc2 + (size_t)yy * (size_t)nx * 2u;
            for (int dx = -rx_i; dx <= rx_i; dx++) {
                const uint32_t xx = clamp_u32_i32(dx, nx);
                const double ar = (double)a[2u * xx],
                             ai = (double)a[2u * xx + 1u];
                const double br = (double)b[2u * xx],
                             bi = (double)b[2u * xx + 1u];
                s_re += ar * br + ai * bi;
                s_im += ai * br - ar * bi;
                s_p1 += ar * ar + ai * ai;
                s_p2 += br * br + bi * bi;
            }
        }
        for (uint32_t x = 0u; x < nx; x++) {
            if (x > 0u) {
                const uint32_t x_old = clamp_u32_i32((int)x - 1 - rx_i, nx);
                const uint32_t x_new = clamp_u32_i32((int)x + rx_i, nx);
                if (x_old != x_new) {
                    for (int dy = -ry_i; dy <= ry_i; dy++) {
                        const uint32_t yy = clamp_u32_i32((int)y + dy, ny);
                        const float *a = J->slc1 + (size_t)yy * (size_t)nx * 2u;
                        const float *b = J->slc2 + (size_t)yy * (size_t)nx * 2u;
                        const double oar = (double)a[2u * x_old],
                                     oai = (double)a[2u * x_old + 1u];
                        const double obr = (double)b[2u * x_old],
                                     obi = (double)b[2u * x_old + 1u];
                        const double nar = (double)a[2u * x_new],
                                     nai = (double)a[2u * x_new + 1u];
                        const double nbr = (double)b[2u * x_new],
                                     nbi = (double)b[2u * x_new + 1u];
                        s_re += (nar * nbr + nai * nbi) - (oar * obr + oai * obi);
                        s_im += (nai * nbr - nar * nbi) - (oai * obr - oar * obi);
                        s_p1 += (nar * nar + nai * nai) - (oar * oar + oai * oai);
                        s_p2 += (nbr * nbr + nbi * nbi) - (obr * obr + obi * obi);
                    }
                }
            }
            const float fre = (float)s_re, fim = (float)s_im;
            if (!isfinite(fre) || !isfinite(fim)) {
                atomic_record_err(&J->err, BM_ERR_NONFINITE);
                return;
            }
            ir[2u * x] = fre;
            ir[2u * x + 1u] = fim;
            double g = 0.0;
            if (s_p1 > 0.0 && s_p2 > 0.0) {
                const double den = sqrt(s_p1) * sqrt(s_p2);
                if (den > 0.0) {
                    g = hypot(s_re, s_im) / den;
                    if (g > 1.0) g = 1.0;
                    if (g < 0.0) g = 0.0;
                }
            }
            cr[x] = (float)g;
            if (wr != NULL) {
                wr[x] = (fre == 0.0f && fim == 0.0f) ? 0.0f : atan2f(fim, fre);
            }
            loc_sum += g;
            if (g > loc_max) loc_max = g;
        }
    }

    J->sum_coh[part] = loc_sum;
    J->max_coh[part] = loc_max;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_sar_insar_stage1_row_range(const float *slc1, const float *slc2,
                                  float *interf_out, float *coh_out,
                                  float *wrap_out,
                                  const bm_sar_insar_params *params,
                                  uint32_t y_start, uint32_t y_end,
                                  double *sum_coh_out, double *max_coh_out)
{
    bm_status st = bm_sar_insar_params_check(params);
    if (st != BM_OK) return st;
    if (slc1 == NULL || slc2 == NULL || interf_out == NULL || coh_out == NULL) {
        return BM_ERR_ARG;
    }
    if (y_start > y_end || y_end > params->ny) return BM_ERR_ARG;
    const uint32_t y_count = y_end - y_start;
    if (y_count == 0u) {
        if (sum_coh_out) *sum_coh_out = 0.0;
        if (max_coh_out) *max_coh_out = 0.0;
        return BM_OK;
    }

    insar_s1_job job;
    memset(&job, 0, sizeof job);
    job.slc1 = slc1;
    job.slc2 = slc2;
    job.interf = interf_out;
    job.coh = coh_out;
    job.wrap = wrap_out;
    job.ny = params->ny;
    job.nx = params->nx;
    job.ml_ry = params->ml_ry;
    job.ml_rx = params->ml_rx;
    job.y_start = y_start;
    job.y_count = y_count;
    job.n_parts = resolve_threads(params->threads, y_count, 2u);

    if (job.n_parts == 1u) {
        insar_s1_worker(&job, 0u);
    } else {
        bm_sme_pool_run(insar_s1_worker, &job, job.n_parts);
    }
    if (job.err != BM_OK) return (bm_status)job.err;

    double sc = 0.0, mc = 0.0;
    for (uint32_t i = 0u; i < job.n_parts; i++) {
        sc += job.sum_coh[i];
        if (job.max_coh[i] > mc) mc = job.max_coh[i];
    }
    if (sum_coh_out) *sum_coh_out = sc;
    if (max_coh_out) *max_coh_out = mc;
    return BM_OK;
}

// 4-color 50%-overlapping Goldstein adaptive spectral filter
typedef struct gold_job {
    const float *in_i;
    float *out_i;
    uint32_t ny;
    uint32_t nx;
    uint32_t patch;
    uint32_t npy;
    uint32_t npx;
    uint32_t cy;
    uint32_t cx;
    float alpha;
    uint32_t n_parts;
} gold_job;

static inline float gold_win1d(uint32_t i, uint32_t p)
{
    return 0.5f - 0.5f * cosf((float)SAR_TWO_PI * ((float)i + 0.5f) / (float)p);
}

static void gold_color_worker(void *vctx, uint32_t part)
{
    gold_job *J = (gold_job *)vctx;
    const uint32_t P = J->patch;
    const uint32_t step = P >> 1u;
    const uint32_t ncy = (J->npy > J->cy) ? ((J->npy - 1u - J->cy) / 2u + 1u) : 0u;
    const uint32_t ncx = (J->npx > J->cx) ? ((J->npx - 1u - J->cx) / 2u + 1u) : 0u;
    const uint32_t total = ncy * ncx;
    if (total == 0u) return;
    const uint32_t lo = (uint32_t)(((uint64_t)total * part) / J->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)total * (part + 1u)) / J->n_parts);

    // P <= 64 -> 64*64*2 = 8192 floats fits comfortably on stack
    float tile[64u * 64u * 2u];
    float mag[64u * 64u];
    float sm_mag[64u * 64u];
    float col_buf[64u * 2u];
    float fft_tmp[64u * 2u];
    float w1d[64u];
    for (uint32_t i = 0u; i < P; i++) w1d[i] = gold_win1d(i, P);
    const float inv_p2 = 1.0f / (float)(P * P);

    for (uint32_t idx = lo; idx < hi; idx++) {
        const uint32_t py = J->cy + 2u * (idx / ncx);
        const uint32_t px = J->cx + 2u * (idx % ncx);
        const uint32_t y0 = py * step;
        const uint32_t x0 = px * step;

        for (uint32_t r = 0u; r < P; r++) {
            const float wy = w1d[r];
            const float *sr =
                J->in_i + ((size_t)(y0 + r) * (size_t)J->nx + (size_t)x0) * 2u;
            float *tr = tile + (size_t)r * (size_t)P * 2u;
            for (uint32_t c = 0u; c < P; c++) {
                const float w = wy * w1d[c];
                tr[2u * c] = sr[2u * c] * w;
                tr[2u * c + 1u] = sr[2u * c + 1u] * w;
            }
            sar_fft_1d_f32(tr, fft_tmp, P, 0);
        }
        for (uint32_t c = 0u; c < P; c++) {
            for (uint32_t r = 0u; r < P; r++) {
                col_buf[2u * r] = tile[((size_t)r * P + c) * 2u];
                col_buf[2u * r + 1u] = tile[((size_t)r * P + c) * 2u + 1u];
            }
            sar_fft_1d_f32(col_buf, fft_tmp, P, 0);
            for (uint32_t r = 0u; r < P; r++) {
                const float re = col_buf[2u * r], im = col_buf[2u * r + 1u];
                tile[((size_t)r * P + c) * 2u] = re;
                tile[((size_t)r * P + c) * 2u + 1u] = im;
                mag[(size_t)r * P + c] = hypotf(re, im);
            }
        }

        // 3x3 periodic spectral magnitude smoothing + normalized power alpha
        const uint32_t pm = P - 1u;
        float smax = 0.0f;
        for (uint32_t r = 0u; r < P; r++) {
            const uint32_t rm = (r - 1u) & pm, rp = (r + 1u) & pm;
            for (uint32_t c = 0u; c < P; c++) {
                const uint32_t cm = (c - 1u) & pm, cp = (c + 1u) & pm;
                const float s =
                    (mag[rm * P + cm] + mag[rm * P + c] + mag[rm * P + cp] +
                     mag[r * P + cm] + mag[r * P + c] + mag[r * P + cp] +
                     mag[rp * P + cm] + mag[rp * P + c] + mag[rp * P + cp]) *
                    (1.0f / 9.0f);
                sm_mag[r * P + c] = s;
                if (s > smax) smax = s;
            }
        }
        const float inv_smax =
            smax > SAR_GOLDSTEIN_SPEC_FLOOR ? (1.0f / smax) : 0.0f;
        for (uint32_t i = 0u; i < P * P; i++) {
            const float norm_s = sm_mag[i] * inv_smax;
            const float gain =
                norm_s > 0.0f ? powf(norm_s, J->alpha) * inv_p2 : 0.0f;
            tile[2u * i] *= gain;
            tile[2u * i + 1u] *= gain;
        }

        // 2D inverse FFT + overlap-add into disjoint color slots
        for (uint32_t c = 0u; c < P; c++) {
            for (uint32_t r = 0u; r < P; r++) {
                col_buf[2u * r] = tile[((size_t)r * P + c) * 2u];
                col_buf[2u * r + 1u] = tile[((size_t)r * P + c) * 2u + 1u];
            }
            sar_fft_1d_f32(col_buf, fft_tmp, P, 1);
            for (uint32_t r = 0u; r < P; r++) {
                tile[((size_t)r * P + c) * 2u] = col_buf[2u * r];
                tile[((size_t)r * P + c) * 2u + 1u] = col_buf[2u * r + 1u];
            }
        }
        for (uint32_t r = 0u; r < P; r++) {
            float *tr = tile + (size_t)r * (size_t)P * 2u;
            sar_fft_1d_f32(tr, fft_tmp, P, 1);
            float *dr =
                J->out_i + ((size_t)(y0 + r) * (size_t)J->nx + (size_t)x0) * 2u;
            for (uint32_t c = 0u; c < P; c++) {
                dr[2u * c] += tr[2u * c];
                dr[2u * c + 1u] += tr[2u * c + 1u];
            }
        }
    }
}

// 2D DCT-II exact Neumann Poisson inverse: solves A_unw * z = rhs (SPD:
// eigenvalues +4*sin^2(pi*u/(2*Ny)) + 4*sin^2(pi*v/(2*Nx))), z zero-mean!
typedef struct dct2d_job {
    const float *in;
    float *out;
    float *tmp; // [ny, nx]
    float *ws;  // n_parts * 3 * max(ny, nx)
    uint32_t ny;
    uint32_t nx;
    uint32_t n_parts;
} dct2d_job;

static void dct2d_row_fwd_worker(void *vctx, uint32_t part)
{
    dct2d_job *J = (dct2d_job *)vctx;
    const uint32_t lo = (uint32_t)(((uint64_t)J->ny * part) / J->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)J->ny * (part + 1u)) / J->n_parts);
    const uint32_t mdim = J->ny > J->nx ? J->ny : J->nx;
    float *ws = J->ws + (size_t)part * 3u * (size_t)mdim;
    for (uint32_t y = lo; y < hi; y++) {
        sar_dct2_1d_f32(J->in + (size_t)y * J->nx, J->tmp + (size_t)y * J->nx,
                        J->nx, ws);
    }
}

static void dct2d_col_solve_worker(void *vctx, uint32_t part)
{
    dct2d_job *J = (dct2d_job *)vctx;
    const uint32_t lo = (uint32_t)(((uint64_t)J->nx * part) / J->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)J->nx * (part + 1u)) / J->n_parts);
    const uint32_t ny = J->ny, nx = J->nx;
    const uint32_t mdim = ny > nx ? ny : nx;
    float *ws = J->ws + (size_t)part * 5u * (size_t)mdim;
    float *col_in = ws + 3u * (size_t)mdim;
    float *col_out = col_in + (size_t)mdim;
    const double fy = SAR_PI / (2.0 * (double)ny);
    const double fx = SAR_PI / (2.0 * (double)nx);

    for (uint32_t v = lo; v < hi; v++) {
        for (uint32_t y = 0u; y < ny; y++) col_in[y] = J->tmp[(size_t)y * nx + v];
        sar_dct2_1d_f32(col_in, col_out, ny, ws);
        const double sv = sin(fx * (double)v);
        const double lv = 4.0 * sv * sv;
        for (uint32_t u = 0u; u < ny; u++) {
            if (u == 0u && v == 0u) {
                col_out[0u] = 0.0f;
            } else {
                const double su = sin(fy * (double)u);
                const double lam = 4.0 * su * su + lv;
                col_out[u] = (float)((double)col_out[u] / lam);
            }
        }
        sar_idct2_1d_f32(col_out, col_in, ny, ws);
        for (uint32_t y = 0u; y < ny; y++) J->tmp[(size_t)y * nx + v] = col_in[y];
    }
}

static void dct2d_row_inv_worker(void *vctx, uint32_t part)
{
    dct2d_job *J = (dct2d_job *)vctx;
    const uint32_t lo = (uint32_t)(((uint64_t)J->ny * part) / J->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)J->ny * (part + 1u)) / J->n_parts);
    const uint32_t mdim = J->ny > J->nx ? J->ny : J->nx;
    float *ws = J->ws + (size_t)part * 3u * (size_t)mdim;
    for (uint32_t y = lo; y < hi; y++) {
        sar_idct2_1d_f32(J->tmp + (size_t)y * J->nx, J->out + (size_t)y * J->nx,
                         J->nx, ws);
    }
}

static void sar_cpu_poisson_dct2d(const float *rhs, float *dst, float *tmp,
                                  float *ws, uint32_t ny, uint32_t nx,
                                  uint32_t n_parts)
{
    dct2d_job job = {rhs, dst, tmp, ws, ny, nx, n_parts};
    if (n_parts == 1u) {
        dct2d_row_fwd_worker(&job, 0u);
        dct2d_col_solve_worker(&job, 0u);
        dct2d_row_inv_worker(&job, 0u);
    } else {
        bm_sme_pool_run(dct2d_row_fwd_worker, &job, n_parts);
        bm_sme_pool_run(dct2d_col_solve_worker, &job, n_parts);
        bm_sme_pool_run(dct2d_row_inv_worker, &job, n_parts);
    }
}

// Weighted Laplacian operator (A * p)[y, x] (SPD) + dot(p, Ap)
typedef struct wls_op_job {
    const float *wx;
    const float *wy;
    const float *p;
    float *ap;
    uint32_t ny;
    uint32_t nx;
    uint32_t n_parts;
    double pq[BM_SME_MAX_THREADS];
} wls_op_job;

static void wls_ap_worker(void *vctx, uint32_t part)
{
    wls_op_job *J = (wls_op_job *)vctx;
    const uint32_t ny = J->ny, nx = J->nx;
    const uint32_t lo = (uint32_t)(((uint64_t)ny * part) / J->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)ny * (part + 1u)) / J->n_parts);
    double s = 0.0;
    for (uint32_t y = lo; y < hi; y++) {
        const size_t row = (size_t)y * nx;
        for (uint32_t x = 0u; x < nx; x++) {
            const size_t idx = row + x;
            const float pc = J->p[idx];
            float v = 0.0f;
            if (x + 1u < nx) v = fmaf(J->wx[idx], pc - J->p[idx + 1u], v);
            if (x > 0u) v = fmaf(J->wx[idx - 1u], pc - J->p[idx - 1u], v);
            if (y + 1u < ny) v = fmaf(J->wy[idx], pc - J->p[idx + nx], v);
            if (y > 0u) v = fmaf(J->wy[idx - nx], pc - J->p[idx - nx], v);
            J->ap[idx] = v;
            s += (double)pc * (double)v;
        }
    }
    J->pq[part] = s;
}

bm_status bm_cpu_sar_insar_unwrap_f32(const float *slc1, const float *slc2,
                                      float *unwrapped_out,
                                      float *coherence_out, float *wrapped_out,
                                      float *interf_out,
                                      const bm_sar_insar_params *params,
                                      bm_sar_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_sar_insar_params_check(params);
    if (st != BM_OK) return st;
    if (slc1 == NULL || slc2 == NULL || unwrapped_out == NULL) {
        return BM_ERR_ARG;
    }

    const uint32_t ny = params->ny, nx = params->nx;
    const size_t n_pix = (size_t)ny * (size_t)nx;
    const size_t c_bytes = n_pix * 8u;
    const size_t r_bytes = n_pix * 4u;

    // Full M x M output-output and M x N output-input overlap validation
    const void *outs[4] = {unwrapped_out, coherence_out, wrapped_out,
                           interf_out};
    const size_t o_sz[4] = {r_bytes, r_bytes, r_bytes, c_bytes};
    const void *ins[2] = {slc1, slc2};
    const size_t i_sz[2] = {c_bytes, c_bytes};
    for (int i = 0; i < 4; i++) {
        if (outs[i] == NULL) continue;
        for (int j = i + 1; j < 4; j++) {
            if (outs[j] != NULL && ptrs_overlap(outs[i], o_sz[i], outs[j], o_sz[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < 2; k++) {
            if (ptrs_overlap(outs[i], o_sz[i], ins[k], i_sz[k])) {
                return BM_ERR_ARG;
            }
        }
    }

    const uint32_t n_parts = resolve_threads(params->threads, ny, 2u);
    const uint32_t mdim = ny > nx ? ny : nx;
    const int do_gold = params->goldstein_alpha > 0.0f;
    const int do_wls = params->wls_iters > 0u;

    // Allocate unified CPU scratch
    // interf_a[2*N], coh[N], wrap[N], rhs[N], tmp[N], + optional interf_b[2*N]
    // + optional WLS (wx[N], wy[N], r[N], z[N], p[N], ap[N]) + dct_ws[n_parts*5*mdim]
    const size_t n_f_base = (size_t)(do_gold ? 8u : 6u) * n_pix;
    const size_t n_f_wls = do_wls ? (6u * n_pix) : 0u;
    const size_t n_f_ws = (size_t)n_parts * 5u * (size_t)mdim;
    const size_t tot_bytes = (n_f_base + n_f_wls + n_f_ws) * sizeof(float);

    int sc_slot = -1;
    float *sc = (float *)sar_scratch_borrow(tot_bytes, &sc_slot);
    if (sc == NULL) return BM_ERR_MEMORY;

    float *ptr = sc;
    float *interf_a = ptr;
    ptr += 2u * n_pix;
    float *coh_buf = ptr;
    ptr += n_pix;
    float *wrap_buf = ptr;
    ptr += n_pix;
    float *rhs_buf = ptr;
    ptr += n_pix;
    float *tmp_buf = ptr;
    ptr += n_pix;
    float *interf_b = do_gold ? ptr : NULL;
    if (do_gold) ptr += 2u * n_pix;
    float *wx_buf = do_wls ? ptr : NULL;
    if (do_wls) ptr += n_pix;
    float *wy_buf = do_wls ? ptr : NULL;
    if (do_wls) ptr += n_pix;
    float *r_buf = do_wls ? ptr : NULL;
    if (do_wls) ptr += n_pix;
    float *z_buf = do_wls ? ptr : NULL;
    if (do_wls) ptr += n_pix;
    float *p_buf = do_wls ? ptr : NULL;
    if (do_wls) ptr += n_pix;
    float *ap_buf = do_wls ? ptr : NULL;
    if (do_wls) ptr += n_pix;
    float *dct_ws = ptr;

    // Stage 1: Multilook interferogram + exact coherence + initial wrapped phase
    double sum_coh = 0.0, max_coh = 0.0;
    st = bm_cpu_sar_insar_stage1_row_range(slc1, slc2, interf_a, coh_buf,
                                           do_gold ? NULL : wrap_buf, params,
                                           0u, ny, &sum_coh, &max_coh);
    if (st != BM_OK) {
        sar_scratch_release(sc_slot, sc);
        return st;
    }

    // Stage 2: Optional 4-color 50%-overlapping Goldstein adaptive spectral filter
    float *final_interf = interf_a;
    if (do_gold) {
        const uint32_t P =
            params->goldstein_patch == 0u ? 32u : params->goldstein_patch;
        const uint32_t step = P >> 1u;
        const uint32_t npy = (ny - P) / step + 1u;
        const uint32_t npx = (nx - P) / step + 1u;
        memset(interf_b, 0, 2u * n_pix * sizeof(float));
        gold_job gj = {interf_a, interf_b, ny, nx, P, npy, npx, 0u, 0u,
                       params->goldstein_alpha, n_parts};
        for (uint32_t cy = 0u; cy < 2u; cy++) {
            for (uint32_t cx = 0u; cx < 2u; cx++) {
                gj.cy = cy;
                gj.cx = cx;
                if (n_parts == 1u) {
                    gold_color_worker(&gj, 0u);
                } else {
                    bm_sme_pool_run(gold_color_worker, &gj, n_parts);
                }
            }
        }
        // Normalize by exact closed-form Hann window overlap weight
        float w1d[64u];
        for (uint32_t i = 0u; i < P; i++) w1d[i] = gold_win1d(i, P);
        int bad_gold = 0;
        for (uint32_t y = 0u; y < ny; y++) {
            float wy = 0.0f;
            if (y < step) {
                wy = w1d[y];
            } else if (y >= ny - step) {
                wy = w1d[P - (ny - y)];
            } else {
                wy = 1.0f; // w(r) + w(r + P/2) == 1.0 identically for Hann!
            }
            const float inv_wy = wy > 1.0e-7f ? (1.0f / wy) : 0.0f;
            for (uint32_t x = 0u; x < nx; x++) {
                float wx = 0.0f;
                if (x < step) {
                    wx = w1d[x];
                } else if (x >= nx - step) {
                    wx = w1d[P - (nx - x)];
                } else {
                    wx = 1.0f;
                }
                const float inv_w =
                    wx > 1.0e-7f ? (inv_wy / wx) : 0.0f;
                const size_t idx = (size_t)y * nx + x;
                const float re = interf_b[2u * idx] * inv_w;
                const float im = interf_b[2u * idx + 1u] * inv_w;
                if (!isfinite(re) || !isfinite(im)) bad_gold = 1;
                interf_b[2u * idx] = re;
                interf_b[2u * idx + 1u] = im;
                wrap_buf[idx] =
                    (re == 0.0f && im == 0.0f) ? 0.0f : atan2f(im, re);
            }
        }
        if (bad_gold) {
            sar_scratch_release(sc_slot, sc);
            return BM_ERR_NONFINITE;
        }
        final_interf = interf_b;
    }

    // Copy optional intermediate outputs
    if (coherence_out != NULL) memcpy(coherence_out, coh_buf, r_bytes);
    if (wrapped_out != NULL) memcpy(wrapped_out, wrap_buf, r_bytes);
    if (interf_out != NULL) memcpy(interf_out, final_interf, c_bytes);

    // Stage 3: Exact 2D DCT-II Neumann Poisson or DCT-preconditioned WLS-PCG
    uint32_t iters_used = 0u;
    uint32_t converged = 1u;
    double final_rel_res = 0.0;

    if (!do_wls) {
        // Compute SPD RHS = -div(W(grad psi)) so A_unw * phi = rhs
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t row = (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                const size_t idx = row + x;
                const float pc = wrap_buf[idx];
                float dx_r = (x + 1u < nx) ? wrap_phase_f32(wrap_buf[idx + 1u] - pc)
                                           : 0.0f;
                float dx_l = (x > 0u) ? wrap_phase_f32(pc - wrap_buf[idx - 1u])
                                      : 0.0f;
                float dy_d = (y + 1u < ny) ? wrap_phase_f32(wrap_buf[idx + nx] - pc)
                                           : 0.0f;
                float dy_u = (y > 0u) ? wrap_phase_f32(pc - wrap_buf[idx - nx])
                                      : 0.0f;
                rhs_buf[idx] = -((dx_r - dx_l) + (dy_d - dy_u));
            }
        }
        sar_cpu_poisson_dct2d(rhs_buf, unwrapped_out, tmp_buf, dct_ws, ny, nx,
                              n_parts);
        iters_used = 1u;
        converged = 1u;
        final_rel_res = 0.0;
    } else {
        const float w_fl = params->weight_floor > 0.0f
                               ? params->weight_floor
                               : SAR_DEFAULT_WEIGHT_FLOOR;
        const double rtol = params->wls_rtol > 0.0f ? (double)params->wls_rtol
                                                    : (double)SAR_DEFAULT_WLS_RTOL;
        const int fixed_it =
            (params->flags & BM_SAR_FLAG_INSAR_FIXED_ITERS) != 0u;

        // Build edge weights wx, wy and weighted SPD RHS b = -div(w * W(grad psi))
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t row = (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                const size_t idx = row + x;
                const float g0 = coh_buf[idx] * coh_buf[idx];
                if (x + 1u < nx) {
                    const float g1 = coh_buf[idx + 1u] * coh_buf[idx + 1u];
                    const float mn = g0 < g1 ? g0 : g1;
                    wx_buf[idx] = mn > w_fl ? mn : w_fl;
                } else {
                    wx_buf[idx] = 0.0f;
                }
                if (y + 1u < ny) {
                    const float g1 = coh_buf[idx + nx] * coh_buf[idx + nx];
                    const float mn = g0 < g1 ? g0 : g1;
                    wy_buf[idx] = mn > w_fl ? mn : w_fl;
                } else {
                    wy_buf[idx] = 0.0f;
                }
            }
        }
        double b_norm2 = 0.0;
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t row = (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                const size_t idx = row + x;
                const float pc = wrap_buf[idx];
                const float dx_r =
                    (x + 1u < nx)
                        ? wx_buf[idx] * wrap_phase_f32(wrap_buf[idx + 1u] - pc)
                        : 0.0f;
                const float dx_l =
                    (x > 0u)
                        ? wx_buf[idx - 1u] * wrap_phase_f32(pc - wrap_buf[idx - 1u])
                        : 0.0f;
                const float dy_d =
                    (y + 1u < ny)
                        ? wy_buf[idx] * wrap_phase_f32(wrap_buf[idx + nx] - pc)
                        : 0.0f;
                const float dy_u =
                    (y > 0u)
                        ? wy_buf[idx - nx] * wrap_phase_f32(pc - wrap_buf[idx - nx])
                        : 0.0f;
                const float bv = -((dx_r - dx_l) + (dy_d - dy_u));
                r_buf[idx] = bv;
                unwrapped_out[idx] = 0.0f;
                b_norm2 += (double)bv * (double)bv;
            }
        }
        const double b_norm = sqrt(b_norm2);
        if (b_norm == 0.0) {
            iters_used = 0u;
            converged = 1u;
            final_rel_res = 0.0;
        } else {
            double rz_prev = 0.0;
            converged = 0u;
            int frozen = 0;
            for (uint32_t it = 0u; it < params->wls_iters; it++) {
                if (frozen) {
                    iters_used = it + 1u;
                    continue;
                }
                sar_cpu_poisson_dct2d(r_buf, z_buf, tmp_buf, dct_ws, ny, nx,
                                      n_parts);
                double rz = 0.0;
                for (size_t i = 0u; i < n_pix; i++) {
                    rz += (double)r_buf[i] * (double)z_buf[i];
                }
                if (!isfinite(rz) || rz <= 0.0) {
                    if (final_rel_res <= rtol && it > 0u) converged = 1u;
                    frozen = 1;
                    if (!fixed_it) break;
                    iters_used = it + 1u;
                    continue;
                }
                if (it == 0u) {
                    memcpy(p_buf, z_buf, r_bytes);
                } else {
                    const float beta = (float)(rz / rz_prev);
                    for (size_t i = 0u; i < n_pix; i++) {
                        p_buf[i] = fmaf(beta, p_buf[i], z_buf[i]);
                    }
                }
                wls_op_job wj = {wx_buf, wy_buf, p_buf, ap_buf, ny, nx,
                                 n_parts, {0}};
                if (n_parts == 1u) {
                    wls_ap_worker(&wj, 0u);
                } else {
                    bm_sme_pool_run(wls_ap_worker, &wj, n_parts);
                }
                double pq = 0.0;
                for (uint32_t pt = 0u; pt < n_parts; pt++) pq += wj.pq[pt];
                if (!isfinite(pq) || pq <= 0.0) {
                    frozen = 1;
                    if (!fixed_it) break;
                    iters_used = it + 1u;
                    continue;
                }
                const float alpha = (float)(rz / pq);
                double r2 = 0.0;
                for (size_t i = 0u; i < n_pix; i++) {
                    unwrapped_out[i] = fmaf(alpha, p_buf[i], unwrapped_out[i]);
                    const float rn = fmaf(-alpha, ap_buf[i], r_buf[i]);
                    r_buf[i] = rn;
                    r2 += (double)rn * (double)rn;
                }
                rz_prev = rz;
                iters_used = it + 1u;
                final_rel_res = sqrt(r2) / b_norm;
                if (final_rel_res <= rtol) {
                    converged = 1u;
                    frozen = 1;
                    if (!fixed_it) break;
                }
            }
            // Enforce exact zero-mean canonical gauge on unwrapped_out
            double mean_u = 0.0;
            for (size_t i = 0u; i < n_pix; i++) mean_u += (double)unwrapped_out[i];
            const float mu = (float)(mean_u / (double)n_pix);
            for (size_t i = 0u; i < n_pix; i++) unwrapped_out[i] -= mu;
        }
    }

    double pk = 0.0, oe = 0.0;
    int bad_out = 0;
    for (size_t i = 0u; i < n_pix; i++) {
        const float v = unwrapped_out[i];
        if (!isfinite(v)) bad_out = 1;
        oe += (double)v * (double)v;
        const double av = fabs((double)v);
        if (av > pk) pk = av;
    }

    sar_scratch_release(sc_slot, sc);
    if (bad_out || !isfinite(oe) || !isfinite(pk) || !isfinite(final_rel_res)) {
        return BM_ERR_NONFINITE;
    }
    if (info != NULL) {
        info->cpu_items = ny;
        info->iters_used = iters_used;
        info->converged = converged;
        info->output_energy = oe;
        info->peak_mag = pk;
        info->mean_coherence = sum_coh / (double)n_pix;
        info->final_rel_res = final_rel_res;
    }
    return BM_OK;
}
