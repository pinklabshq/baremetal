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
#include <baremetal/spectral.h>

#include "sme_pool.h"

#define SPECTRAL_PI 3.14159265358979323846264338327950288
#define SPECTRAL_TWO_PI 6.28318530717958647692528676655900577
#define SPECTRAL_MAX_BYTES ((size_t)1u << 30)
#define SPECTRAL_CPU_SCRATCH_SLOTS 4u
#define SPECTRAL_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define SPECTRAL_KS_CONTOUR_M 32u

static pthread_once_t g_spectral_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_spectral_pcores = 1u;

static void detect_spectral_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_SPECTRAL_MAX_THREADS) cores = BM_SPECTRAL_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_spectral_pcores = cores;
}

static uint32_t spectral_pcores(void)
{
    pthread_once(&g_spectral_pcores_once, detect_spectral_pcores);
    return g_spectral_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? spectral_pcores() : requested;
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
// Bounded CPU Scratch Cache (<= 32 MiB Total, Destructor Cleanup)
// ---------------------------------------------------------------------------

typedef struct spectral_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} spectral_scratch_slot;

static pthread_mutex_t g_spectral_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static spectral_scratch_slot g_spectral_scratch[SPECTRAL_CPU_SCRATCH_SLOTS];
static size_t g_spectral_scratch_total_cap = 0u;

static void *spectral_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= SPECTRAL_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_spectral_scratch_lock);
        for (uint32_t i = 0u; i < SPECTRAL_CPU_SCRATCH_SLOTS; i++) {
            if (!g_spectral_scratch[i].in_use &&
                g_spectral_scratch[i].cap >= bytes) {
                g_spectral_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_spectral_scratch[i].ptr;
                pthread_mutex_unlock(&g_spectral_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < SPECTRAL_CPU_SCRATCH_SLOTS; i++) {
            if (!g_spectral_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_spectral_scratch[i].cap;
                if (g_spectral_scratch_total_cap - cur_cap + new_cap <=
                    SPECTRAL_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_spectral_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_spectral_scratch_lock);
                        return NULL;
                    }
                    g_spectral_scratch_total_cap =
                        g_spectral_scratch_total_cap - cur_cap + new_cap;
                    g_spectral_scratch[i].ptr = np;
                    g_spectral_scratch[i].cap = new_cap;
                    g_spectral_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_spectral_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_spectral_scratch_lock);
    }
    return malloc(bytes);
}

static void spectral_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_spectral_scratch_lock);
        g_spectral_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_spectral_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_spectral_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_spectral_scratch_lock);
    for (uint32_t i = 0u; i < SPECTRAL_CPU_SCRATCH_SLOTS; i++) {
        free(g_spectral_scratch[i].ptr);
        g_spectral_scratch[i].ptr = NULL;
        g_spectral_scratch[i].cap = 0u;
        g_spectral_scratch[i].in_use = 0;
    }
    g_spectral_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_spectral_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, & Pure Descriptor Validators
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

static inline int ptr_ranges_overlap(const void *a, size_t na, const void *b,
                                     size_t nb)
{
    if (a == NULL || b == NULL || na == 0u || nb == 0u) return 0;
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua < ub) return (size_t)(ub - ua) < na;
    return (size_t)(ua - ub) < nb;
}

static int check_finite_f32_slice(const float *p, size_t n)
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

bm_status bm_spectral_params_check(const bm_spectral_params *params,
                                   uint32_t allowed_flags)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_SPECTRAL_MAX_THREADS) return BM_ERR_ARG;
    if ((params->flags & ~allowed_flags) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_spectral_cheb_diff_desc_check(
    const bm_spectral_cheb_diff_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_SPECTRAL_MAX_BATCH) {
        return BM_ERR_ARG;
    }
    if (desc->nx < BM_SPECTRAL_MIN_CHEB_M + 1u ||
        desc->nx > BM_SPECTRAL_MAX_CHEB_M + 1u || !is_pow2_u32(desc->nx - 1u)) {
        return BM_ERR_ARG;
    }
    if (desc->order > 2u) return BM_ERR_ARG;
    if (desc->axis != BM_SPECTRAL_CHEB_AXIS_X &&
        desc->axis != BM_SPECTRAL_CHEB_AXIS_Y &&
        desc->axis != BM_SPECTRAL_CHEB_AXIS_LAPLACIAN) {
        return BM_ERR_ARG;
    }
    if (desc->axis == BM_SPECTRAL_CHEB_AXIS_X) {
        if (desc->ny == 0u || desc->ny > BM_SPECTRAL_MAX_CHEB_M + 1u) {
            return BM_ERR_ARG;
        }
    } else {
        if (desc->ny < BM_SPECTRAL_MIN_CHEB_M + 1u ||
            desc->ny > BM_SPECTRAL_MAX_CHEB_M + 1u ||
            !is_pow2_u32(desc->ny - 1u)) {
            return BM_ERR_ARG;
        }
        if (desc->axis == BM_SPECTRAL_CHEB_AXIS_LAPLACIAN &&
            desc->order != 2u) {
            return BM_ERR_ARG;
        }
    }
    if ((desc->flags & ~BM_SPECTRAL_CHEB_INVERSE) != 0u) return BM_ERR_ARG;
    if ((desc->flags & BM_SPECTRAL_CHEB_INVERSE) != 0u &&
        (desc->order != 0u ||
         desc->axis == BM_SPECTRAL_CHEB_AXIS_LAPLACIAN)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->lx) || desc->lx <= 0.0f) return BM_ERR_ARG;
    const float sx = 2.0f / desc->lx;
    if (!isfinite(sx) || !isfinite(sx * sx)) return BM_ERR_RANGE;
    if (desc->axis != BM_SPECTRAL_CHEB_AXIS_X) {
        if (!isfinite(desc->ly) || desc->ly <= 0.0f) return BM_ERR_ARG;
        const float sy = 2.0f / desc->ly;
        if (!isfinite(sy) || !isfinite(sy * sy)) return BM_ERR_RANGE;
    } else {
        if (!isfinite(desc->ly) || desc->ly < 0.0f) return BM_ERR_ARG;
    }
    size_t hw = 0u, tot = 0u, bytes = 0u;
    if (mul_ovf_sz(desc->ny, desc->nx, &hw) ||
        mul_ovf_sz(desc->batch, hw, &tot) ||
        mul_ovf_sz(tot, sizeof(float), &bytes) || bytes > SPECTRAL_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_spectral_poisson2d_desc_check(
    const bm_spectral_poisson2d_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_SPECTRAL_MAX_BATCH) {
        return BM_ERR_ARG;
    }
    if (desc->domain != BM_SPECTRAL_DOMAIN_PERIODIC_2D &&
        desc->domain != BM_SPECTRAL_DOMAIN_CHEB_FOURIER_2D) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(desc->ny) || desc->ny < BM_SPECTRAL_MIN_FFT ||
        desc->ny > BM_SPECTRAL_MAX_FFT_2D) {
        return BM_ERR_ARG;
    }
    if (desc->domain == BM_SPECTRAL_DOMAIN_PERIODIC_2D) {
        if (!is_pow2_u32(desc->nx) || desc->nx < BM_SPECTRAL_MIN_FFT ||
            desc->nx > BM_SPECTRAL_MAX_FFT_2D) {
            return BM_ERR_ARG;
        }
    } else {
        if (desc->nx < BM_SPECTRAL_MIN_CHEB_M + 1u ||
            desc->nx > BM_SPECTRAL_MAX_FFT_2D + 1u ||
            !is_pow2_u32(desc->nx - 1u)) {
            return BM_ERR_ARG;
        }
    }
    if ((desc->flags & ~BM_SPECTRAL_POISSON_DEALIAS) != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->alpha) || desc->alpha < 0.0f) return BM_ERR_ARG;
    if (!isfinite(desc->lx) || desc->lx <= 0.0f || !isfinite(desc->ly) ||
        desc->ly <= 0.0f) {
        return BM_ERR_ARG;
    }

    const float dky = (float)(SPECTRAL_TWO_PI / (double)desc->ly);
    const float ky_max = dky * (float)(desc->ny / 2u);
    if (!isfinite(dky) || !isfinite(ky_max) || !isfinite(ky_max * ky_max)) {
        return BM_ERR_RANGE;
    }
    if (desc->domain == BM_SPECTRAL_DOMAIN_PERIODIC_2D) {
        const float dkx = (float)(SPECTRAL_TWO_PI / (double)desc->lx);
        const float kx_max = dkx * (float)(desc->nx / 2u);
        const float k2_max = desc->alpha + kx_max * kx_max + ky_max * ky_max;
        const float min_k2 =
            (dkx * dkx < dky * dky) ? (dkx * dkx) : (dky * dky);
        const float min_den = (desc->alpha > 0.0f) ? desc->alpha : min_k2;
        if (!isfinite(dkx) || !isfinite(kx_max) || !isfinite(k2_max) ||
            min_den <= 0.0f || !isfinite(1.0f / min_den)) {
            return BM_ERR_RANGE;
        }
    } else {
        const float sx = 2.0f / desc->lx;
        const float sx2 = sx * sx;
        const float inv_sx2 = 1.0f / sx2;
        const float lam_max = (desc->alpha + ky_max * ky_max) * inv_sx2;
        if (!isfinite(sx) || !isfinite(sx2) || sx2 <= 0.0f ||
            !isfinite(inv_sx2) || !isfinite(lam_max) || lam_max > 1e20f) {
            return BM_ERR_RANGE;
        }
    }

    size_t hw = 0u, tot = 0u, bytes = 0u;
    if (mul_ovf_sz(desc->ny, desc->nx, &hw) ||
        mul_ovf_sz(desc->batch, hw, &tot) ||
        mul_ovf_sz(tot, sizeof(float), &bytes) || bytes > SPECTRAL_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_spectral_ns2d_desc_check(const bm_spectral_ns2d_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_SPECTRAL_MAX_BATCH) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(desc->ny) || desc->ny < BM_SPECTRAL_MIN_FFT ||
        desc->ny > BM_SPECTRAL_MAX_FFT_2D || !is_pow2_u32(desc->nx) ||
        desc->nx < BM_SPECTRAL_MIN_FFT || desc->nx > BM_SPECTRAL_MAX_FFT_2D) {
        return BM_ERR_ARG;
    }
    if (desc->n_steps == 0u || desc->n_steps > BM_SPECTRAL_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->dt) || desc->dt <= 0.0f || !isfinite(desc->nu) ||
        desc->nu < 0.0f || !isfinite(desc->lx) || desc->lx <= 0.0f ||
        !isfinite(desc->ly) || desc->ly <= 0.0f) {
        return BM_ERR_ARG;
    }
    const float dkx = (float)(SPECTRAL_TWO_PI / (double)desc->lx);
    const float dky = (float)(SPECTRAL_TWO_PI / (double)desc->ly);
    const float kx_max = dkx * (float)(desc->nx / 2u);
    const float ky_max = dky * (float)(desc->ny / 2u);
    const float k2_max = kx_max * kx_max + ky_max * ky_max;
    const float min_k2 = (dkx * dkx < dky * dky) ? (dkx * dkx) : (dky * dky);
    if (!isfinite(dkx) || !isfinite(dky) || !isfinite(k2_max) ||
        !isfinite(desc->nu * k2_max * desc->dt) ||
        !isfinite(desc->dt * k2_max) || min_k2 <= 0.0f ||
        !isfinite(1.0f / min_k2)) {
        return BM_ERR_RANGE;
    }
    size_t hw = 0u, tot = 0u, bytes = 0u;
    if (mul_ovf_sz(desc->ny, desc->nx, &hw) ||
        mul_ovf_sz(desc->batch, hw, &tot) ||
        mul_ovf_sz(tot, sizeof(float), &bytes) || bytes > SPECTRAL_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_spectral_nls2d_desc_check(const bm_spectral_nls2d_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_SPECTRAL_MAX_BATCH) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(desc->ny) || desc->ny < BM_SPECTRAL_MIN_FFT ||
        desc->ny > BM_SPECTRAL_MAX_FFT_2D || !is_pow2_u32(desc->nx) ||
        desc->nx < BM_SPECTRAL_MIN_FFT || desc->nx > BM_SPECTRAL_MAX_FFT_2D) {
        return BM_ERR_ARG;
    }
    if (desc->n_steps == 0u || desc->n_steps > BM_SPECTRAL_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->dt) || desc->dt <= 0.0f || !isfinite(desc->g) ||
        !isfinite(desc->lx) || desc->lx <= 0.0f || !isfinite(desc->ly) ||
        desc->ly <= 0.0f) {
        return BM_ERR_ARG;
    }
    const float dkx = (float)(SPECTRAL_TWO_PI / (double)desc->lx);
    const float dky = (float)(SPECTRAL_TWO_PI / (double)desc->ly);
    const float kx_max = dkx * (float)(desc->nx / 2u);
    const float ky_max = dky * (float)(desc->ny / 2u);
    const float phase_max = 0.5f * (kx_max * kx_max + ky_max * ky_max) * desc->dt;
    const float darea = (desc->lx / (float)desc->nx) * (desc->ly / (float)desc->ny);
    if (!isfinite(dkx) || !isfinite(dky) || !isfinite(phase_max) ||
        !isfinite(darea) || darea <= 0.0f || !isfinite(desc->g * desc->dt)) {
        return BM_ERR_RANGE;
    }
    size_t hw = 0u, tot = 0u, bytes = 0u;
    if (mul_ovf_sz(desc->ny, desc->nx, &hw) ||
        mul_ovf_sz(desc->batch, hw, &tot) ||
        mul_ovf_sz(tot, 2u * sizeof(float), &bytes) ||
        bytes > SPECTRAL_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_spectral_ks1d_desc_check(const bm_spectral_ks1d_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->batch > BM_SPECTRAL_MAX_BATCH) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(desc->n) || desc->n < BM_SPECTRAL_MIN_FFT ||
        desc->n > BM_SPECTRAL_MAX_FFT_1D) {
        return BM_ERR_ARG;
    }
    if (desc->n_steps == 0u || desc->n_steps > BM_SPECTRAL_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_SPECTRAL_KS_NO_DEALIAS) != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->dt) || desc->dt <= 0.0f || !isfinite(desc->lx) ||
        desc->lx <= 0.0f) {
        return BM_ERR_ARG;
    }
    const float dk = (float)(SPECTRAL_TWO_PI / (double)desc->lx);
    const float k_max = dk * (float)(desc->n / 2u);
    const float k2_max = k_max * k_max;
    const float k4_max = k2_max * k2_max;
    const float dx = desc->lx / (float)desc->n;
    if (!isfinite(dk) || !isfinite(k_max) || !isfinite(k2_max) ||
        !isfinite(k4_max) || !isfinite(dx) || dx <= 0.0f ||
        desc->dt * 0.25f >= 80.0f) {
        return BM_ERR_RANGE;
    }
    size_t tot = 0u, bytes = 0u;
    if (mul_ovf_sz(desc->batch, desc->n, &tot) ||
        mul_ovf_sz(tot, sizeof(float), &bytes) || bytes > SPECTRAL_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_spectral_cheb_nodes_f32(uint32_t n, float a, float b, float *x_out)
{
    if (x_out == NULL || n < 2u || !isfinite(a) || !isfinite(b) || !(a < b)) {
        return BM_ERR_ARG;
    }
    const double mid = 0.5 * ((double)a + (double)b);
    const double half = 0.5 * ((double)b - (double)a);
    const double inv_m = 1.0 / (double)(n - 1u);
    for (uint32_t j = 0u; j < n; j++) {
        x_out[j] = (float)(mid + half * cos(SPECTRAL_PI * (double)j * inv_m));
    }
    return BM_OK;
}

bm_status bm_spectral_cheb_nodes_f64(uint32_t n, double a, double b,
                                     double *x_out)
{
    if (x_out == NULL || n < 2u || !isfinite(a) || !isfinite(b) || !(a < b)) {
        return BM_ERR_ARG;
    }
    const double mid = 0.5 * (a + b);
    const double half = 0.5 * (b - a);
    const double inv_m = 1.0 / (double)(n - 1u);
    for (uint32_t j = 0u; j < n; j++) {
        x_out[j] = mid + half * cos(SPECTRAL_PI * (double)j * inv_m);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Immutable Precomputed Stockham Twiddle Table (M in {4, 8, ..., 4096})
// ---------------------------------------------------------------------------

// Sum_{p=2..12} 2^p = 8188; Sum_{p=2..12} (2^(p-1) + 1) = 4105
#define TW_C2C_TOTAL 8188u
#define TW_HALF_TOTAL 4105u

static pthread_once_t g_tw_once = PTHREAD_ONCE_INIT;
static uint32_t g_tw_c2c_off[13];
static uint32_t g_tw_half_off[13];
static float g_tw_c2c_re[TW_C2C_TOTAL];
static float g_tw_c2c_im[TW_C2C_TOTAL];
static float g_tw_half_re[TW_HALF_TOTAL];
static float g_tw_half_im[TW_HALF_TOTAL];

static void init_twiddles(void)
{
    uint32_t c_off = 0u;
    uint32_t h_off = 0u;
    for (uint32_t p = 2u; p <= 12u; p++) {
        uint32_t m = 1u << p;
        g_tw_c2c_off[p] = c_off;
        g_tw_half_off[p] = h_off;
        for (uint32_t k = 0u; k < m; k++) {
            double ang = -SPECTRAL_TWO_PI * (double)k / (double)m;
            g_tw_c2c_re[c_off + k] = (float)cos(ang);
            g_tw_c2c_im[c_off + k] = (float)sin(ang);
        }
        for (uint32_t k = 0u; k <= m / 2u; k++) {
            double ang = -SPECTRAL_PI * (double)k / (double)m;
            g_tw_half_re[h_off + k] = (float)cos(ang);
            g_tw_half_im[h_off + k] = (float)sin(ang);
        }
        c_off += m;
        h_off += m / 2u + 1u;
    }
}

static inline void ensure_twiddles(void)
{
    pthread_once(&g_tw_once, init_twiddles);
}

// ---------------------------------------------------------------------------
// Exact Kassam-Trefethen 32-Point Contour ETDRK4 Weights (Shared with GPU!)
// ---------------------------------------------------------------------------

typedef struct spectral_ks_w {
    float E;
    float E2;
    float Q;
    float f1;
    float f2;
    float f3;
    float neg_half_k;
    float dealias;
} spectral_ks_w;

static inline void cpx_mul_d(double ar, double ai, double br, double bi,
                             double *cr, double *ci)
{
    *cr = ar * br - ai * bi;
    *ci = ar * bi + ai * br;
}

static inline void cpx_div_d(double ar, double ai, double br, double bi,
                             double *cr, double *ci)
{
    double den = br * br + bi * bi;
    *cr = (ar * br + ai * bi) / den;
    *ci = (ai * br - ar * bi) / den;
}

__attribute__((visibility("hidden"))) void
bm_spectral_ks1d_etdrk4_weights(uint32_t n, float dt, float lx, uint32_t flags,
                                float *w_out)
{
    const uint32_t nh = n / 2u;
    const double h = (double)dt;
    const double dk = SPECTRAL_TWO_PI / (double)lx;
    const int do_dealias = (flags & BM_SPECTRAL_KS_NO_DEALIAS) == 0u;
    const uint32_t k_cut = (n + 2u) / 3u; // keep k < n/3 strictly => k * 3 < n
    (void)k_cut;

    double r_re[SPECTRAL_KS_CONTOUR_M];
    double r_im[SPECTRAL_KS_CONTOUR_M];
    for (uint32_t m = 0u; m < SPECTRAL_KS_CONTOUR_M; m++) {
        double ang = SPECTRAL_PI * ((double)m + 0.5) /
                     (double)SPECTRAL_KS_CONTOUR_M;
        r_re[m] = cos(ang);
        r_im[m] = sin(ang);
    }

    spectral_ks_w *out = (spectral_ks_w *)w_out;
    for (uint32_t k = 0u; k <= nh; k++) {
        const double kv = dk * (double)k;
        const double k2 = kv * kv;
        const double Lk = k2 - k2 * k2;
        const double z = h * Lk;

        double E = exp(z);
        double E2 = exp(0.5 * z);
        double Q = 0.0, f1 = 0.0, f2 = 0.0, f3 = 0.0;

        if (z < -40.0) {
            double inv_z = 1.0 / z;
            double inv_z3 = inv_z * inv_z * inv_z;
            Q = h * (E2 - 1.0) * inv_z;
            f1 = h * (-4.0 - z) * inv_z3;
            f2 = h * (2.0 + z) * inv_z3;
            f3 = h * (-4.0 - 3.0 * z - z * z) * inv_z3;
        } else {
            double sq = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (uint32_t m = 0u; m < SPECTRAL_KS_CONTOUR_M; m++) {
                double wr = z + r_re[m];
                double wi = r_im[m];

                // e^(w/2)
                double em2 = exp(0.5 * wr);
                double e2r = em2 * cos(0.5 * wi);
                double e2i = em2 * sin(0.5 * wi);
                double qr, qi;
                cpx_div_d(e2r - 1.0, e2i, wr, wi, &qr, &qi);
                sq += qr;

                // e^w, w^2, w^3
                double ew = exp(wr);
                double ewr = ew * cos(wi);
                double ewi = ew * sin(wi);
                double w2r, w2i, w3r, w3i;
                cpx_mul_d(wr, wi, wr, wi, &w2r, &w2i);
                cpx_mul_d(w2r, w2i, wr, wi, &w3r, &w3i);

                // f1: (-4 - w + e^w * (4 - 3w + w^2)) / w^3
                double p1r = 4.0 - 3.0 * wr + w2r;
                double p1i = -3.0 * wi + w2i;
                double t1r, t1i, d1r, d1i;
                cpx_mul_d(ewr, ewi, p1r, p1i, &t1r, &t1i);
                cpx_div_d(-4.0 - wr + t1r, -wi + t1i, w3r, w3i, &d1r, &d1i);
                s1 += d1r;

                // f2: (2 + w + e^w * (-2 + w)) / w^3
                double t2r, t2i, d2r, d2i;
                cpx_mul_d(ewr, ewi, -2.0 + wr, wi, &t2r, &t2i);
                cpx_div_d(2.0 + wr + t2r, wi + t2i, w3r, w3i, &d2r, &d2i);
                s2 += d2r;

                // f3: (-4 - 3w - w^2 + e^w * (4 - w)) / w^3
                double t3r, t3i, d3r, d3i;
                cpx_mul_d(ewr, ewi, 4.0 - wr, -wi, &t3r, &t3i);
                cpx_div_d(-4.0 - 3.0 * wr - w2r + t3r, -3.0 * wi - w2i + t3i,
                          w3r, w3i, &d3r, &d3i);
                s3 += d3r;
            }
            const double sc = h / (double)SPECTRAL_KS_CONTOUR_M;
            Q = sc * sq;
            f1 = sc * s1;
            f2 = sc * s2;
            f3 = sc * s3;
        }

        out[k].E = (float)E;
        out[k].E2 = (float)E2;
        out[k].Q = (float)Q;
        out[k].f1 = (float)f1;
        out[k].f2 = (float)f2;
        out[k].f3 = (float)f3;
        out[k].neg_half_k = (k == 0u || k == nh) ? 0.0f : (float)(-0.5 * kv);
        out[k].dealias = (!do_dealias || (k * 3u < n)) ? 1.0f : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// 1-Wide Scalar & 4-Wide NEON Split-Complex Stockham C2C FFT (M = 4..4096)
// ---------------------------------------------------------------------------

// In-place wrapper using caller-provided ping-pong buffers (ar, ai, br, bi),
// each of length M floats (for 1x) or 4*M floats (for 4x). Returns 0 if result
// is in (ar, ai) or 1 if result is in (br, bi).
static int fft_c2c_1x(float *ar, float *ai, float *br, float *bi, uint32_t m,
                      int inv)
{
    const uint32_t p = (uint32_t)__builtin_ctz(m);
    const float *twr = g_tw_c2c_re + g_tw_c2c_off[p];
    const float *twi = g_tw_c2c_im + g_tw_c2c_off[p];
    const float sgn = inv ? -1.0f : 1.0f; // twi holds sin(-2*pi*k/m)
    const uint32_t mask = m - 1u;

    float *sr = ar, *si = ai, *dr = br, *di = bi;
    uint32_t cur_m = 1u;
    uint32_t cur_s = m;
    int parity = 0;

    while (cur_s >= 4u) {
        const uint32_t s4 = cur_s >> 2u;
        const uint32_t om = cur_m << 2u;
        for (uint32_t j = 0u; j < s4; j++) {
            const uint32_t i0 = (j + 0u * s4) * cur_m;
            const uint32_t i1 = (j + 1u * s4) * cur_m;
            const uint32_t i2 = (j + 2u * s4) * cur_m;
            const uint32_t i3 = (j + 3u * s4) * cur_m;
            const uint32_t ob = j * om;
            for (uint32_t k = 0u; k < cur_m; k++) {
                float x0r = sr[i0 + k], x0i = si[i0 + k];
                float x1r = sr[i1 + k], x1i = si[i1 + k];
                float x2r = sr[i2 + k], x2i = si[i2 + k];
                float x3r = sr[i3 + k], x3i = si[i3 + k];
                if (cur_m > 1u && k > 0u) {
                    uint32_t step = k * s4;
                    uint32_t t1 = step & mask;
                    uint32_t t2 = (2u * step) & mask;
                    uint32_t t3 = (3u * step) & mask;
                    float w1r = twr[t1], w1i = sgn * twi[t1];
                    float w2r = twr[t2], w2i = sgn * twi[t2];
                    float w3r = twr[t3], w3i = sgn * twi[t3];
                    float tr, ti;
                    tr = fmaf(x1r, w1r, -x1i * w1i);
                    ti = fmaf(x1r, w1i, x1i * w1r);
                    x1r = tr; x1i = ti;
                    tr = fmaf(x2r, w2r, -x2i * w2i);
                    ti = fmaf(x2r, w2i, x2i * w2r);
                    x2r = tr; x2i = ti;
                    tr = fmaf(x3r, w3r, -x3i * w3i);
                    ti = fmaf(x3r, w3i, x3i * w3r);
                    x3r = tr; x3i = ti;
                }
                float a0r = x0r + x2r, a0i = x0i + x2i;
                float a1r = x0r - x2r, a1i = x0i - x2i;
                float a2r = x1r + x3r, a2i = x1i + x3i;
                float a3r = x1r - x3r, a3i = x1i - x3i;
                dr[ob + k] = a0r + a2r;
                di[ob + k] = a0i + a2i;
                dr[ob + 2u * cur_m + k] = a0r - a2r;
                di[ob + 2u * cur_m + k] = a0i - a2i;
                if (!inv) {
                    dr[ob + cur_m + k] = a1r + a3i;
                    di[ob + cur_m + k] = a1i - a3r;
                    dr[ob + 3u * cur_m + k] = a1r - a3i;
                    di[ob + 3u * cur_m + k] = a1i + a3r;
                } else {
                    dr[ob + cur_m + k] = a1r - a3i;
                    di[ob + cur_m + k] = a1i + a3r;
                    dr[ob + 3u * cur_m + k] = a1r + a3i;
                    di[ob + 3u * cur_m + k] = a1i - a3r;
                }
            }
        }
        cur_m = om;
        cur_s = s4;
        float *tr = sr; sr = dr; dr = tr;
        float *ti = si; si = di; di = ti;
        parity ^= 1;
    }

    if (cur_s == 2u) {
        const uint32_t half = cur_m;
        for (uint32_t k = 0u; k < half; k++) {
            float x0r = sr[k], x0i = si[k];
            float x1r = sr[half + k], x1i = si[half + k];
            if (k > 0u) {
                float wr = twr[k], wi = sgn * twi[k];
                float tr = fmaf(x1r, wr, -x1i * wi);
                float ti = fmaf(x1r, wi, x1i * wr);
                x1r = tr; x1i = ti;
            }
            dr[k] = x0r + x1r;
            di[k] = x0i + x1i;
            dr[half + k] = x0r - x1r;
            di[half + k] = x0i - x1i;
        }
        parity ^= 1;
    }
    return parity;
}

// 4-wide NEON split-complex Stockham FFT: processes 4 independent transforms
// simultaneously with zero intra-register shuffles. Layout: ar[idx * 4 + c].
static int fft_c2c_4x_neon(float *ar, float *ai, float *br, float *bi,
                           uint32_t m, int inv)
{
    const uint32_t p = (uint32_t)__builtin_ctz(m);
    const float *twr = g_tw_c2c_re + g_tw_c2c_off[p];
    const float *twi = g_tw_c2c_im + g_tw_c2c_off[p];
    const float sgn = inv ? -1.0f : 1.0f;
    const uint32_t mask = m - 1u;

    float *sr = ar, *si = ai, *dr = br, *di = bi;
    uint32_t cur_m = 1u;
    uint32_t cur_s = m;
    int parity = 0;

    while (cur_s >= 4u) {
        const uint32_t s4 = cur_s >> 2u;
        const uint32_t om = cur_m << 2u;
        for (uint32_t j = 0u; j < s4; j++) {
            const uint32_t i0 = (j + 0u * s4) * cur_m;
            const uint32_t i1 = (j + 1u * s4) * cur_m;
            const uint32_t i2 = (j + 2u * s4) * cur_m;
            const uint32_t i3 = (j + 3u * s4) * cur_m;
            const uint32_t ob = j * om;
            for (uint32_t k = 0u; k < cur_m; k++) {
                float32x4_t x0r = vld1q_f32(sr + (i0 + k) * 4u);
                float32x4_t x0i = vld1q_f32(si + (i0 + k) * 4u);
                float32x4_t x1r = vld1q_f32(sr + (i1 + k) * 4u);
                float32x4_t x1i = vld1q_f32(si + (i1 + k) * 4u);
                float32x4_t x2r = vld1q_f32(sr + (i2 + k) * 4u);
                float32x4_t x2i = vld1q_f32(si + (i2 + k) * 4u);
                float32x4_t x3r = vld1q_f32(sr + (i3 + k) * 4u);
                float32x4_t x3i = vld1q_f32(si + (i3 + k) * 4u);
                if (cur_m > 1u && k > 0u) {
                    uint32_t step = k * s4;
                    uint32_t t1 = step & mask;
                    uint32_t t2 = (2u * step) & mask;
                    uint32_t t3 = (3u * step) & mask;
                    float w1r = twr[t1], w1i = sgn * twi[t1];
                    float w2r = twr[t2], w2i = sgn * twi[t2];
                    float w3r = twr[t3], w3i = sgn * twi[t3];
                    float32x4_t tr, ti;
                    tr = vfmsq_n_f32(vmulq_n_f32(x1r, w1r), x1i, w1i);
                    ti = vfmaq_n_f32(vmulq_n_f32(x1r, w1i), x1i, w1r);
                    x1r = tr; x1i = ti;
                    tr = vfmsq_n_f32(vmulq_n_f32(x2r, w2r), x2i, w2i);
                    ti = vfmaq_n_f32(vmulq_n_f32(x2r, w2i), x2i, w2r);
                    x2r = tr; x2i = ti;
                    tr = vfmsq_n_f32(vmulq_n_f32(x3r, w3r), x3i, w3i);
                    ti = vfmaq_n_f32(vmulq_n_f32(x3r, w3i), x3i, w3r);
                    x3r = tr; x3i = ti;
                }
                float32x4_t a0r = vaddq_f32(x0r, x2r);
                float32x4_t a0i = vaddq_f32(x0i, x2i);
                float32x4_t a1r = vsubq_f32(x0r, x2r);
                float32x4_t a1i = vsubq_f32(x0i, x2i);
                float32x4_t a2r = vaddq_f32(x1r, x3r);
                float32x4_t a2i = vaddq_f32(x1i, x3i);
                float32x4_t a3r = vsubq_f32(x1r, x3r);
                float32x4_t a3i = vsubq_f32(x1i, x3i);

                vst1q_f32(dr + (ob + k) * 4u, vaddq_f32(a0r, a2r));
                vst1q_f32(di + (ob + k) * 4u, vaddq_f32(a0i, a2i));
                vst1q_f32(dr + (ob + 2u * cur_m + k) * 4u, vsubq_f32(a0r, a2r));
                vst1q_f32(di + (ob + 2u * cur_m + k) * 4u, vsubq_f32(a0i, a2i));
                if (!inv) {
                    vst1q_f32(dr + (ob + cur_m + k) * 4u, vaddq_f32(a1r, a3i));
                    vst1q_f32(di + (ob + cur_m + k) * 4u, vsubq_f32(a1i, a3r));
                    vst1q_f32(dr + (ob + 3u * cur_m + k) * 4u,
                              vsubq_f32(a1r, a3i));
                    vst1q_f32(di + (ob + 3u * cur_m + k) * 4u,
                              vaddq_f32(a1i, a3r));
                } else {
                    vst1q_f32(dr + (ob + cur_m + k) * 4u, vsubq_f32(a1r, a3i));
                    vst1q_f32(di + (ob + cur_m + k) * 4u, vaddq_f32(a1i, a3r));
                    vst1q_f32(dr + (ob + 3u * cur_m + k) * 4u,
                              vaddq_f32(a1r, a3i));
                    vst1q_f32(di + (ob + 3u * cur_m + k) * 4u,
                              vsubq_f32(a1i, a3r));
                }
            }
        }
        cur_m = om;
        cur_s = s4;
        float *tr = sr; sr = dr; dr = tr;
        float *ti = si; si = di; di = ti;
        parity ^= 1;
    }

    if (cur_s == 2u) {
        const uint32_t half = cur_m;
        for (uint32_t k = 0u; k < half; k++) {
            float32x4_t x0r = vld1q_f32(sr + k * 4u);
            float32x4_t x0i = vld1q_f32(si + k * 4u);
            float32x4_t x1r = vld1q_f32(sr + (half + k) * 4u);
            float32x4_t x1i = vld1q_f32(si + (half + k) * 4u);
            if (k > 0u) {
                float wr = twr[k], wi = sgn * twi[k];
                float32x4_t tr = vfmsq_n_f32(vmulq_n_f32(x1r, wr), x1i, wi);
                float32x4_t ti = vfmaq_n_f32(vmulq_n_f32(x1r, wi), x1i, wr);
                x1r = tr; x1i = ti;
            }
            vst1q_f32(dr + k * 4u, vaddq_f32(x0r, x1r));
            vst1q_f32(di + k * 4u, vaddq_f32(x0i, x1i));
            vst1q_f32(dr + (half + k) * 4u, vsubq_f32(x0r, x1r));
            vst1q_f32(di + (half + k) * 4u, vsubq_f32(x0i, x1i));
        }
        parity ^= 1;
    }
    return parity;
}

// ---------------------------------------------------------------------------
// 1D R2C / C2R Helpers (1x & 4x NEON, Length N = 2*M)
// ---------------------------------------------------------------------------

// Forward R2C: real x[0..N-1] -> complex (Xr[0..N/2], Xi[0..N/2]).
// Workspace ws needs 4 * M floats (M = N/2).
static void r2c_1x(const float *x, float *xr_out, float *xi_out, uint32_t n,
                   float *ws)
{
    const uint32_t m = n >> 1u;
    const uint32_t p = (uint32_t)__builtin_ctz(m);
    const float *wr = g_tw_half_re + g_tw_half_off[p];
    const float *wi = g_tw_half_im + g_tw_half_off[p];
    float *ar = ws;
    float *ai = ws + m;
    float *br = ws + 2u * m;
    float *bi = ws + 3u * m;
    for (uint32_t j = 0u; j < m; j++) {
        ar[j] = x[2u * j];
        ai[j] = x[2u * j + 1u];
    }
    int par = fft_c2c_1x(ar, ai, br, bi, m, 0);
    const float *zr = par ? br : ar;
    const float *zi = par ? bi : ai;

    xr_out[0] = zr[0] + zi[0];
    xi_out[0] = 0.0f;
    xr_out[m] = zr[0] - zi[0];
    xi_out[m] = 0.0f;
    const uint32_t mh = m >> 1u;
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        float a_r = zr[k], a_i = zi[k];
        float b_r = zr[mk], b_i = zi[mk];
        float er = 0.5f * (a_r + b_r);
        float ei = 0.5f * (a_i - b_i);
        float or_ = 0.5f * (a_i + b_i);
        float oi = 0.5f * (b_r - a_r);
        float tr = fmaf(wr[k], or_, -wi[k] * oi);
        float ti = fmaf(wr[k], oi, wi[k] * or_);
        xr_out[k] = er + tr;
        xi_out[k] = ei + ti;
        xr_out[mk] = er - tr;
        xi_out[mk] = -(ei - ti);
    }
    xr_out[mh] = zr[mh];
    xi_out[mh] = -zi[mh];
}

// Inverse C2R: complex (Xr[0..N/2], Xi[0..N/2]) -> real x_out[0..N-1] * scale.
// Workspace ws needs 4 * M floats (M = N/2).
static void c2r_1x(const float *xr, const float *xi, float *x_out, uint32_t n,
                   float scale, float *ws)
{
    const uint32_t m = n >> 1u;
    const uint32_t p = (uint32_t)__builtin_ctz(m);
    const float *wr = g_tw_half_re + g_tw_half_off[p];
    const float *wi = g_tw_half_im + g_tw_half_off[p];
    float *ar = ws;
    float *ai = ws + m;
    float *br = ws + 2u * m;
    float *bi = ws + 3u * m;

    ar[0] = xr[0] + xr[m];
    ai[0] = xr[0] - xr[m];
    const uint32_t mh = m >> 1u;
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        float a_r = xr[k], a_i = xi[k];
        float b_r = xr[mk], b_i = xi[mk];
        float e2r = a_r + b_r;
        float e2i = a_i - b_i;
        float dr = a_r - b_r;
        float di = a_i + b_i;
        // W_{2M}^{-k} = (wr[k], -wi[k])
        float o2r = fmaf(wr[k], dr, wi[k] * di);
        float o2i = fmaf(wr[k], di, -wi[k] * dr);
        ar[k] = e2r - o2i;
        ai[k] = e2i + o2r;
        ar[mk] = e2r + o2i;
        ai[mk] = -e2i + o2r;
    }
    ar[mh] = 2.0f * xr[mh];
    ai[mh] = -2.0f * xi[mh];

    int par = fft_c2c_1x(ar, ai, br, bi, m, 1);
    const float *zr = par ? br : ar;
    const float *zi = par ? bi : ai;
    for (uint32_t j = 0u; j < m; j++) {
        x_out[2u * j] = zr[j] * scale;
        x_out[2u * j + 1u] = zi[j] * scale;
    }
}

// 4-wide NEON R2C: 4 real arrays x0..x3 of length N -> AoSoA4 Xr[(M+1)*4],
// Xi[(M+1)*4]. Workspace ws needs 16 * M floats.
static void r2c_4x_neon(const float *x0, const float *x1, const float *x2,
                        const float *x3, float *xr_out, float *xi_out,
                        uint32_t n, float *ws)
{
    const uint32_t m = n >> 1u;
    const uint32_t p = (uint32_t)__builtin_ctz(m);
    const float *wr = g_tw_half_re + g_tw_half_off[p];
    const float *wi = g_tw_half_im + g_tw_half_off[p];
    float *ar = ws;
    float *ai = ws + 4u * m;
    float *br = ws + 8u * m;
    float *bi = ws + 12u * m;

    for (uint32_t j = 0u; j < m; j++) {
        uint32_t j2 = 2u * j;
        float *pr = ar + j * 4u;
        float *pi = ai + j * 4u;
        pr[0] = x0[j2]; pi[0] = x0[j2 + 1u];
        pr[1] = x1[j2]; pi[1] = x1[j2 + 1u];
        pr[2] = x2[j2]; pi[2] = x2[j2 + 1u];
        pr[3] = x3[j2]; pi[3] = x3[j2 + 1u];
    }

    int par = fft_c2c_4x_neon(ar, ai, br, bi, m, 0);
    const float *zr = par ? br : ar;
    const float *zi = par ? bi : ai;

    float32x4_t z0r = vld1q_f32(zr);
    float32x4_t z0i = vld1q_f32(zi);
    float32x4_t zero = vdupq_n_f32(0.0f);
    vst1q_f32(xr_out, vaddq_f32(z0r, z0i));
    vst1q_f32(xi_out, zero);
    vst1q_f32(xr_out + m * 4u, vsubq_f32(z0r, z0i));
    vst1q_f32(xi_out + m * 4u, zero);

    const uint32_t mh = m >> 1u;
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        float32x4_t a_r = vld1q_f32(zr + k * 4u);
        float32x4_t a_i = vld1q_f32(zi + k * 4u);
        float32x4_t b_r = vld1q_f32(zr + mk * 4u);
        float32x4_t b_i = vld1q_f32(zi + mk * 4u);
        float32x4_t er = vmulq_n_f32(vaddq_f32(a_r, b_r), 0.5f);
        float32x4_t ei = vmulq_n_f32(vsubq_f32(a_i, b_i), 0.5f);
        float32x4_t or_ = vmulq_n_f32(vaddq_f32(a_i, b_i), 0.5f);
        float32x4_t oi = vmulq_n_f32(vsubq_f32(b_r, a_r), 0.5f);
        float wkr = wr[k], wki = wi[k];
        float32x4_t tr = vfmsq_n_f32(vmulq_n_f32(or_, wkr), oi, wki);
        float32x4_t ti = vfmaq_n_f32(vmulq_n_f32(oi, wkr), or_, wki);
        vst1q_f32(xr_out + k * 4u, vaddq_f32(er, tr));
        vst1q_f32(xi_out + k * 4u, vaddq_f32(ei, ti));
        vst1q_f32(xr_out + mk * 4u, vsubq_f32(er, tr));
        vst1q_f32(xi_out + mk * 4u, vsubq_f32(ti, ei));
    }
    vst1q_f32(xr_out + mh * 4u, vld1q_f32(zr + mh * 4u));
    vst1q_f32(xi_out + mh * 4u, vnegq_f32(vld1q_f32(zi + mh * 4u)));
}

// 4-wide NEON C2R: AoSoA4 Xr[(M+1)*4], Xi[(M+1)*4] -> 4 real arrays x0..x3
// scaled by scale. Workspace ws needs 16 * M floats.
static void c2r_4x_neon(const float *xr, const float *xi, float *x0, float *x1,
                        float *x2, float *x3, uint32_t n, float scale,
                        float *ws)
{
    const uint32_t m = n >> 1u;
    const uint32_t p = (uint32_t)__builtin_ctz(m);
    const float *wr = g_tw_half_re + g_tw_half_off[p];
    const float *wi = g_tw_half_im + g_tw_half_off[p];
    float *ar = ws;
    float *ai = ws + 4u * m;
    float *br = ws + 8u * m;
    float *bi = ws + 12u * m;

    float32x4_t x0v = vld1q_f32(xr);
    float32x4_t xmv = vld1q_f32(xr + m * 4u);
    vst1q_f32(ar, vaddq_f32(x0v, xmv));
    vst1q_f32(ai, vsubq_f32(x0v, xmv));

    const uint32_t mh = m >> 1u;
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        float32x4_t a_r = vld1q_f32(xr + k * 4u);
        float32x4_t a_i = vld1q_f32(xi + k * 4u);
        float32x4_t b_r = vld1q_f32(xr + mk * 4u);
        float32x4_t b_i = vld1q_f32(xi + mk * 4u);
        float32x4_t e2r = vaddq_f32(a_r, b_r);
        float32x4_t e2i = vsubq_f32(a_i, b_i);
        float32x4_t dr = vsubq_f32(a_r, b_r);
        float32x4_t di = vaddq_f32(a_i, b_i);
        float wkr = wr[k], wki = wi[k];
        float32x4_t o2r = vfmaq_n_f32(vmulq_n_f32(dr, wkr), di, wki);
        float32x4_t o2i = vfmsq_n_f32(vmulq_n_f32(di, wkr), dr, wki);
        vst1q_f32(ar + k * 4u, vsubq_f32(e2r, o2i));
        vst1q_f32(ai + k * 4u, vaddq_f32(e2i, o2r));
        vst1q_f32(ar + mk * 4u, vaddq_f32(e2r, o2i));
        vst1q_f32(ai + mk * 4u, vsubq_f32(o2r, e2i));
    }
    vst1q_f32(ar + mh * 4u, vmulq_n_f32(vld1q_f32(xr + mh * 4u), 2.0f));
    vst1q_f32(ai + mh * 4u, vmulq_n_f32(vld1q_f32(xi + mh * 4u), -2.0f));

    int par = fft_c2c_4x_neon(ar, ai, br, bi, m, 1);
    const float *zr = par ? br : ar;
    const float *zi = par ? bi : ai;

    for (uint32_t j = 0u; j < m; j++) {
        uint32_t j2 = 2u * j;
        float32x4_t vr = vmulq_n_f32(vld1q_f32(zr + j * 4u), scale);
        float32x4_t vi = vmulq_n_f32(vld1q_f32(zi + j * 4u), scale);
        x0[j2] = vgetq_lane_f32(vr, 0); x0[j2 + 1u] = vgetq_lane_f32(vi, 0);
        x1[j2] = vgetq_lane_f32(vr, 1); x1[j2 + 1u] = vgetq_lane_f32(vi, 1);
        x2[j2] = vgetq_lane_f32(vr, 2); x2[j2 + 1u] = vgetq_lane_f32(vi, 2);
        x3[j2] = vgetq_lane_f32(vr, 3); x3[j2 + 1u] = vgetq_lane_f32(vi, 3);
    }
}

// ---------------------------------------------------------------------------
// Pillar 1: Exact 1D & 2D Chebyshev-Gauss-Lobatto DCT-I & Differentiation
// ---------------------------------------------------------------------------

// Raw even-symmetric DCT-I transform of length M+1 via length-M C2C FFT:
// U_out[k] = u[0] + (-1)^k u[M] + 2 * sum_{j=1}^{M-1} u[j] cos(pi*j*k/M).
// Workspace ws needs 4 * M floats.
static void dct1_raw_1x(const float *u, float *u_out, uint32_t m, float *ws)
{
    const uint32_t p = (uint32_t)__builtin_ctz(m);
    const float *wr = g_tw_half_re + g_tw_half_off[p];
    const float *wi = g_tw_half_im + g_tw_half_off[p];
    float *ar = ws;
    float *ai = ws + m;
    float *br = ws + 2u * m;
    float *bi = ws + 3u * m;

    const uint32_t mh = m >> 1u;
    for (uint32_t j = 0u; j < mh; j++) {
        ar[j] = u[2u * j];
        ai[j] = u[2u * j + 1u];
    }
    ar[mh] = u[m];
    ai[mh] = u[m - 1u];
    for (uint32_t j = mh + 1u; j < m; j++) {
        ar[j] = u[2u * m - 2u * j];
        ai[j] = u[2u * m - 2u * j - 1u];
    }

    int par = fft_c2c_1x(ar, ai, br, bi, m, 0);
    const float *zr = par ? br : ar;
    const float *zi = par ? bi : ai;

    u_out[0] = zr[0] + zi[0];
    u_out[m] = zr[0] - zi[0];
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        float ex = 0.5f * (zr[k] + zr[mk]);
        float ox = 0.5f * (zi[k] + zi[mk]);
        float oy = 0.5f * (zr[mk] - zr[k]);
        // wr[k] = cos(pi*k/m), wi[k] = -sin(pi*k/m)
        float tx = fmaf(wr[k], ox, -wi[k] * oy);
        u_out[k] = ex + tx;
        u_out[mk] = ex - tx;
    }
    u_out[mh] = zr[mh];
}

// 4-wide NEON raw DCT-I: AoSoA4 u[(M+1)*4] -> AoSoA4 u_out[(M+1)*4].
// Workspace ws needs 16 * M floats.
static void dct1_raw_4x_neon(const float *u4, float *out4, uint32_t m,
                             float *ws)
{
    const uint32_t p = (uint32_t)__builtin_ctz(m);
    const float *wr = g_tw_half_re + g_tw_half_off[p];
    const float *wi = g_tw_half_im + g_tw_half_off[p];
    float *ar = ws;
    float *ai = ws + 4u * m;
    float *br = ws + 8u * m;
    float *bi = ws + 12u * m;

    const uint32_t mh = m >> 1u;
    for (uint32_t j = 0u; j < mh; j++) {
        vst1q_f32(ar + j * 4u, vld1q_f32(u4 + (2u * j) * 4u));
        vst1q_f32(ai + j * 4u, vld1q_f32(u4 + (2u * j + 1u) * 4u));
    }
    vst1q_f32(ar + mh * 4u, vld1q_f32(u4 + m * 4u));
    vst1q_f32(ai + mh * 4u, vld1q_f32(u4 + (m - 1u) * 4u));
    for (uint32_t j = mh + 1u; j < m; j++) {
        vst1q_f32(ar + j * 4u, vld1q_f32(u4 + (2u * m - 2u * j) * 4u));
        vst1q_f32(ai + j * 4u, vld1q_f32(u4 + (2u * m - 2u * j - 1u) * 4u));
    }

    int par = fft_c2c_4x_neon(ar, ai, br, bi, m, 0);
    const float *zr = par ? br : ar;
    const float *zi = par ? bi : ai;

    float32x4_t z0r = vld1q_f32(zr);
    float32x4_t z0i = vld1q_f32(zi);
    vst1q_f32(out4, vaddq_f32(z0r, z0i));
    vst1q_f32(out4 + m * 4u, vsubq_f32(z0r, z0i));
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        float32x4_t zkr = vld1q_f32(zr + k * 4u);
        float32x4_t zki = vld1q_f32(zi + k * 4u);
        float32x4_t zmr = vld1q_f32(zr + mk * 4u);
        float32x4_t zmi = vld1q_f32(zi + mk * 4u);
        float32x4_t ex = vmulq_n_f32(vaddq_f32(zkr, zmr), 0.5f);
        float32x4_t ox = vmulq_n_f32(vaddq_f32(zki, zmi), 0.5f);
        float32x4_t oy = vmulq_n_f32(vsubq_f32(zmr, zkr), 0.5f);
        float32x4_t tx = vfmsq_n_f32(vmulq_n_f32(ox, wr[k]), oy, wi[k]);
        vst1q_f32(out4 + k * 4u, vaddq_f32(ex, tx));
        vst1q_f32(out4 + mk * 4u, vsubq_f32(ex, tx));
    }
    vst1q_f32(out4 + mh * 4u, vld1q_f32(zr + mh * 4u));
}

// Exact backward three-term Chebyshev derivative recurrence in double:
// c'_M = 0, c'_{M-1} = 2 M c_M, c'_k = c'_{k+2} + 2(k+1) c_{k+1}, c'_0 *= 0.5.
static void cheb_deriv_coeffs_1x(const float *c_in, float *c_out, uint32_t m)
{
    double c_next2 = 0.0; // c'_{k+2} for odd k (starts at M+1 -> 0)
    double c_next1 = 0.0; // c'_{k+2} for even k (starts at M -> 0)
    c_out[m] = 0.0f;
    // Alternate backward: k = m-1 (odd), m-2 (even), ..., 1 (odd), 0 (even)
    double odd_acc = 0.0;
    double even_acc = 0.0;
    for (int k = (int)m - 1; k >= 1; k--) {
        double term = 2.0 * (double)(k + 1) * (double)c_in[k + 1];
        if ((k & 1) != 0) {
            odd_acc += term;
            c_out[k] = (float)odd_acc;
        } else {
            even_acc += term;
            c_out[k] = (float)even_acc;
        }
    }
    even_acc += 2.0 * (double)c_in[1];
    c_out[0] = (float)(0.5 * even_acc);
    (void)c_next1;
    (void)c_next2;
}

static void cheb_deriv_coeffs_4x(const float *c4_in, float *c4_out, uint32_t m)
{
    double odd_acc[4] = {0.0, 0.0, 0.0, 0.0};
    double even_acc[4] = {0.0, 0.0, 0.0, 0.0};
    for (int c = 0; c < 4; c++) c4_out[m * 4u + (uint32_t)c] = 0.0f;
    for (int k = (int)m - 1; k >= 1; k--) {
        const float *p = c4_in + (uint32_t)(k + 1) * 4u;
        float *o = c4_out + (uint32_t)k * 4u;
        double f = 2.0 * (double)(k + 1);
        if ((k & 1) != 0) {
            for (int c = 0; c < 4; c++) {
                odd_acc[c] += f * (double)p[c];
                o[c] = (float)odd_acc[c];
            }
        } else {
            for (int c = 0; c < 4; c++) {
                even_acc[c] += f * (double)p[c];
                o[c] = (float)even_acc[c];
            }
        }
    }
    const float *p1 = c4_in + 4u;
    for (int c = 0; c < 4; c++) {
        even_acc[c] += 2.0 * (double)p1[c];
        c4_out[c] = (float)(0.5 * even_acc[c]);
    }
}

// Single 1D Chebyshev op on u[0..M] -> out[0..M], scale = (2/L)^order.
// Workspace needs 6*M + 4 floats.
static void cheb_op_1d_1x(const float *u, float *out, uint32_t m,
                          uint32_t order, int inverse, float scale, float *ws)
{
    float *c0 = ws;
    float *c1 = ws + (m + 1u);
    float *fft_ws = ws + 2u * (m + 1u);

    if (order == 0u && inverse) {
        c0[0] = 2.0f * u[0];
        for (uint32_t k = 1u; k < m; k++) c0[k] = u[k];
        c0[m] = 2.0f * u[m];
        dct1_raw_1x(c0, out, m, fft_ws);
        for (uint32_t j = 0u; j <= m; j++) out[j] *= 0.5f;
        return;
    }

    dct1_raw_1x(u, c0, m, fft_ws);
    const float inv_m = 1.0f / (float)m;
    c0[0] *= 0.5f * inv_m;
    for (uint32_t k = 1u; k < m; k++) c0[k] *= inv_m;
    c0[m] *= 0.5f * inv_m;

    if (order == 0u) {
        memcpy(out, c0, (size_t)(m + 1u) * sizeof(float));
        return;
    }

    cheb_deriv_coeffs_1x(c0, c1, m);
    float *cf = c1;
    if (order == 2u) {
        cheb_deriv_coeffs_1x(c1, c0, m);
        cf = c0;
    }

    // Inverse DCT-I from cf[0..m] back to nodal values
    cf[0] *= 2.0f;
    cf[m] *= 2.0f;
    dct1_raw_1x(cf, out, m, fft_ws);
    const float out_sc = 0.5f * scale;
    for (uint32_t j = 0u; j <= m; j++) out[j] *= out_sc;
}

// 4-wide NEON 1D Chebyshev op on 4 contiguous rows u0..u3 -> o0..o3.
// Workspace needs 24*M + 16 floats.
static void cheb_op_1d_4x(const float *u0, const float *u1, const float *u2,
                          const float *u3, float *o0, float *o1, float *o2,
                          float *o3, uint32_t m, uint32_t order, int inverse,
                          float scale, float *ws)
{
    const uint32_t n = m + 1u;
    float *a4 = ws;
    float *b4 = ws + 4u * n;
    float *fft_ws = ws + 8u * n;

    for (uint32_t j = 0u; j < n; j++) {
        float *p = a4 + j * 4u;
        p[0] = u0[j]; p[1] = u1[j]; p[2] = u2[j]; p[3] = u3[j];
    }

    if (order == 0u && inverse) {
        vst1q_f32(a4, vmulq_n_f32(vld1q_f32(a4), 2.0f));
        vst1q_f32(a4 + m * 4u, vmulq_n_f32(vld1q_f32(a4 + m * 4u), 2.0f));
        dct1_raw_4x_neon(a4, b4, m, fft_ws);
        for (uint32_t j = 0u; j < n; j++) {
            float32x4_t v = vmulq_n_f32(vld1q_f32(b4 + j * 4u), 0.5f);
            o0[j] = vgetq_lane_f32(v, 0);
            o1[j] = vgetq_lane_f32(v, 1);
            o2[j] = vgetq_lane_f32(v, 2);
            o3[j] = vgetq_lane_f32(v, 3);
        }
        return;
    }

    dct1_raw_4x_neon(a4, b4, m, fft_ws);
    const float inv_m = 1.0f / (float)m;
    vst1q_f32(b4, vmulq_n_f32(vld1q_f32(b4), 0.5f * inv_m));
    for (uint32_t k = 1u; k < m; k++) {
        vst1q_f32(b4 + k * 4u, vmulq_n_f32(vld1q_f32(b4 + k * 4u), inv_m));
    }
    vst1q_f32(b4 + m * 4u, vmulq_n_f32(vld1q_f32(b4 + m * 4u), 0.5f * inv_m));

    if (order == 0u) {
        for (uint32_t j = 0u; j < n; j++) {
            const float *p = b4 + j * 4u;
            o0[j] = p[0]; o1[j] = p[1]; o2[j] = p[2]; o3[j] = p[3];
        }
        return;
    }

    cheb_deriv_coeffs_4x(b4, a4, m);
    float *cf = a4;
    float *res = b4;
    if (order == 2u) {
        cheb_deriv_coeffs_4x(a4, b4, m);
        cf = b4;
        res = a4;
    }

    vst1q_f32(cf, vmulq_n_f32(vld1q_f32(cf), 2.0f));
    vst1q_f32(cf + m * 4u, vmulq_n_f32(vld1q_f32(cf + m * 4u), 2.0f));
    dct1_raw_4x_neon(cf, res, m, fft_ws);
    const float out_sc = 0.5f * scale;
    for (uint32_t j = 0u; j < n; j++) {
        float32x4_t v = vmulq_n_f32(vld1q_f32(res + j * 4u), out_sc);
        o0[j] = vgetq_lane_f32(v, 0);
        o1[j] = vgetq_lane_f32(v, 1);
        o2[j] = vgetq_lane_f32(v, 2);
        o3[j] = vgetq_lane_f32(v, 3);
    }
}

typedef struct cheb_job {
    const bm_spectral_cheb_diff_desc *desc;
    const float *in;
    float *out;
    uint32_t item_start; // row index for AXIS_X, batch index for Y/LAPLACIAN
    uint32_t item_end;
    uint32_t parts;
    float *ws_base;
    size_t ws_stride_f;
    double l2_sq[BM_SME_MAX_THREADS];
    double max_abs[BM_SME_MAX_THREADS];
    _Atomic int err;
} cheb_job;

static void cheb_worker(void *arg, uint32_t tid)
{
    cheb_job *job = (cheb_job *)arg;
    const bm_spectral_cheb_diff_desc *d = job->desc;
    const uint32_t total = job->item_end - job->item_start;
    const uint32_t lo =
        job->item_start + (uint32_t)(((uint64_t)total * tid) / job->parts);
    const uint32_t hi =
        job->item_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / job->parts);
    if (lo >= hi) return;

    float *ws = job->ws_base + (size_t)tid * job->ws_stride_f;
    const int inv = (d->flags & BM_SPECTRAL_CHEB_INVERSE) != 0u;
    const float sx = 2.0f / d->lx;
    const float sc_x =
        (d->order == 0u) ? 1.0f : ((d->order == 1u) ? sx : (sx * sx));
    double loc_sq = 0.0;
    double loc_max = 0.0;

    if (d->axis == BM_SPECTRAL_CHEB_AXIS_X) {
        const uint32_t nx = d->nx;
        const uint32_t mx = nx - 1u;
        uint32_t r = lo;
        for (; r + 4u <= hi; r += 4u) {
            const float *u0 = job->in + (size_t)(r + 0u) * nx;
            const float *u1 = job->in + (size_t)(r + 1u) * nx;
            const float *u2 = job->in + (size_t)(r + 2u) * nx;
            const float *u3 = job->in + (size_t)(r + 3u) * nx;
            if (!check_finite_f32_slice(u0, (size_t)4u * nx)) {
                atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                      memory_order_relaxed);
                return;
            }
            float *o0 = job->out + (size_t)(r + 0u) * nx;
            float *o1 = job->out + (size_t)(r + 1u) * nx;
            float *o2 = job->out + (size_t)(r + 2u) * nx;
            float *o3 = job->out + (size_t)(r + 3u) * nx;
            cheb_op_1d_4x(u0, u1, u2, u3, o0, o1, o2, o3, mx, d->order, inv,
                          sc_x, ws);
            const size_t cnt = (size_t)4u * nx;
            for (size_t i = 0u; i < cnt; i++) {
                float v = o0[i];
                if (!isfinite(v)) {
                    atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                          memory_order_relaxed);
                    return;
                }
                double dv = (double)v;
                double av = fabs(dv);
                if (av > loc_max) loc_max = av;
                loc_sq += dv * dv;
            }
        }
        for (; r < hi; r++) {
            const float *u0 = job->in + (size_t)r * nx;
            if (!check_finite_f32_slice(u0, nx)) {
                atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                      memory_order_relaxed);
                return;
            }
            float *o0 = job->out + (size_t)r * nx;
            cheb_op_1d_1x(u0, o0, mx, d->order, inv, sc_x, ws);
            for (uint32_t i = 0u; i < nx; i++) {
                float v = o0[i];
                if (!isfinite(v)) {
                    atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                          memory_order_relaxed);
                    return;
                }
                double dv = (double)v;
                double av = fabs(dv);
                if (av > loc_max) loc_max = av;
                loc_sq += dv * dv;
            }
        }
    } else {
        const uint32_t nx = d->nx;
        const uint32_t ny = d->ny;
        const uint32_t mx = nx - 1u;
        const uint32_t my = ny - 1u;
        const size_t hw = (size_t)ny * nx;
        const float sy = 2.0f / d->ly;
        const float sc_y =
            (d->order == 0u) ? 1.0f : ((d->order == 1u) ? sy : (sy * sy));
        float *col_in = ws;
        float *col_out = col_in + 4u * ny;
        float *op_ws = col_out + 4u * ny;

        for (uint32_t b = lo; b < hi; b++) {
            const float *in_b = job->in + (size_t)b * hw;
            float *out_b = job->out + (size_t)b * hw;
            if (!check_finite_f32_slice(in_b, hw)) {
                atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                      memory_order_relaxed);
                return;
            }
            if (d->axis == BM_SPECTRAL_CHEB_AXIS_LAPLACIAN) {
                uint32_t y = 0u;
                for (; y + 4u <= ny; y += 4u) {
                    cheb_op_1d_4x(in_b + (size_t)(y + 0u) * nx,
                                  in_b + (size_t)(y + 1u) * nx,
                                  in_b + (size_t)(y + 2u) * nx,
                                  in_b + (size_t)(y + 3u) * nx,
                                  out_b + (size_t)(y + 0u) * nx,
                                  out_b + (size_t)(y + 1u) * nx,
                                  out_b + (size_t)(y + 2u) * nx,
                                  out_b + (size_t)(y + 3u) * nx, mx, 2u, 0,
                                  sc_x, op_ws);
                }
                for (; y < ny; y++) {
                    cheb_op_1d_1x(in_b + (size_t)y * nx,
                                  out_b + (size_t)y * nx, mx, 2u, 0, sc_x,
                                  op_ws);
                }
            }
            uint32_t x = 0u;
            for (; x + 4u <= nx; x += 4u) {
                for (uint32_t y = 0u; y < ny; y++) {
                    const float *row = in_b + (size_t)y * nx + x;
                    col_in[0u * ny + y] = row[0];
                    col_in[1u * ny + y] = row[1];
                    col_in[2u * ny + y] = row[2];
                    col_in[3u * ny + y] = row[3];
                }
                cheb_op_1d_4x(col_in + 0u * ny, col_in + 1u * ny,
                              col_in + 2u * ny, col_in + 3u * ny,
                              col_out + 0u * ny, col_out + 1u * ny,
                              col_out + 2u * ny, col_out + 3u * ny, my,
                              d->order, inv, sc_y, op_ws);
                if (d->axis == BM_SPECTRAL_CHEB_AXIS_LAPLACIAN) {
                    for (uint32_t y = 0u; y < ny; y++) {
                        float *row = out_b + (size_t)y * nx + x;
                        row[0] += col_out[0u * ny + y];
                        row[1] += col_out[1u * ny + y];
                        row[2] += col_out[2u * ny + y];
                        row[3] += col_out[3u * ny + y];
                    }
                } else {
                    for (uint32_t y = 0u; y < ny; y++) {
                        float *row = out_b + (size_t)y * nx + x;
                        row[0] = col_out[0u * ny + y];
                        row[1] = col_out[1u * ny + y];
                        row[2] = col_out[2u * ny + y];
                        row[3] = col_out[3u * ny + y];
                    }
                }
            }
            for (; x < nx; x++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    col_in[y] = in_b[(size_t)y * nx + x];
                }
                cheb_op_1d_1x(col_in, col_out, my, d->order, inv, sc_y, op_ws);
                if (d->axis == BM_SPECTRAL_CHEB_AXIS_LAPLACIAN) {
                    for (uint32_t y = 0u; y < ny; y++) {
                        out_b[(size_t)y * nx + x] += col_out[y];
                    }
                } else {
                    for (uint32_t y = 0u; y < ny; y++) {
                        out_b[(size_t)y * nx + x] = col_out[y];
                    }
                }
            }
            for (size_t i = 0u; i < hw; i++) {
                float v = out_b[i];
                if (!isfinite(v)) {
                    atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                          memory_order_relaxed);
                    return;
                }
                double dv = (double)v;
                double av = fabs(dv);
                if (av > loc_max) loc_max = av;
                loc_sq += dv * dv;
            }
        }
    }
    job->l2_sq[tid] = loc_sq;
    job->max_abs[tid] = loc_max;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_spectral_cheb_diff_range_f32(const bm_spectral_cheb_diff_desc *desc,
                                    const float *in, float *out,
                                    uint32_t item_start, uint32_t item_end,
                                    double *l2_sq_out, double *max_abs_out,
                                    uint32_t threads)
{
    ensure_twiddles();
    const uint32_t count = item_end - item_start;
    if (count == 0u) {
        if (l2_sq_out) *l2_sq_out = 0.0;
        if (max_abs_out) *max_abs_out = 0.0;
        return BM_OK;
    }

    const uint32_t max_m =
        (desc->axis == BM_SPECTRAL_CHEB_AXIS_X)
            ? (desc->nx - 1u)
            : ((desc->nx > desc->ny ? desc->nx : desc->ny) - 1u);
    const size_t op_f = (size_t)24u * max_m + 32u;
    const size_t ws_stride_f =
        (desc->axis == BM_SPECTRAL_CHEB_AXIS_X)
            ? op_f
            : (op_f + (size_t)8u * desc->ny + 16u);
    const uint64_t min_per =
        (desc->axis == BM_SPECTRAL_CHEB_AXIS_X) ? 4u : 1u;
    const uint32_t parts = resolve_threads(threads, count, min_per);

    int slot = -1;
    float *ws = (float *)spectral_scratch_borrow(
        (size_t)parts * ws_stride_f * sizeof(float), &slot);
    if (ws == NULL) return BM_ERR_MEMORY;

    cheb_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.in = in;
    job.out = out;
    job.item_start = item_start;
    job.item_end = item_end;
    job.parts = parts;
    job.ws_base = ws;
    job.ws_stride_f = ws_stride_f;
    atomic_init(&job.err, (int)BM_OK);

    if (parts == 1u) {
        cheb_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cheb_worker, &job, parts);
    }
    spectral_scratch_release(slot, ws);

    bm_status st =
        (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
    if (st != BM_OK) return st;

    double tot_sq = 0.0, tot_max = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        tot_sq += job.l2_sq[t];
        if (job.max_abs[t] > tot_max) tot_max = job.max_abs[t];
    }
    if (!isfinite(tot_sq) || !isfinite(tot_max)) return BM_ERR_NONFINITE;
    if (l2_sq_out) *l2_sq_out = tot_sq;
    if (max_abs_out) *max_abs_out = tot_max;
    return BM_OK;
}

bm_status bm_cpu_spectral_cheb_diff_f32(const bm_spectral_cheb_diff_desc *desc,
                                        const float *in, float *out,
                                        const bm_spectral_params *params,
                                        bm_spectral_cheb_diff_info *info)
{
    bm_status st = bm_spectral_cheb_diff_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (in == NULL || out == NULL) return BM_ERR_ARG;

    const size_t bytes =
        (size_t)desc->batch * desc->ny * desc->nx * sizeof(float);
    if (ptr_ranges_overlap(in, bytes, out, bytes)) return BM_ERR_ARG;

    const uint32_t total_items =
        (desc->axis == BM_SPECTRAL_CHEB_AXIS_X) ? (desc->batch * desc->ny)
                                                : desc->batch;
    const uint32_t threads = params ? params->threads : 0u;
    double l2_sq = 0.0, max_abs = 0.0;
    st = bm_cpu_spectral_cheb_diff_range_f32(desc, in, out, 0u, total_items,
                                             &l2_sq, &max_abs, threads);
    if (st == BM_OK && info != NULL) {
        info->out_l2 = sqrt(l2_sq);
        info->max_abs = max_abs;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 2: Exact 2D Spectral Helmholtz / Poisson Solver
//   (Periodic 2D Fourier & Mixed 2D Chebyshev-Fourier Dirichlet)
// ---------------------------------------------------------------------------

// Exact Chebyshev-Tau quasi-tridiagonal Helmholtz solve for one parity
// (p = 0 even: k = 0, 2, ..., M; p = 1 odd: k = 1, 3, ..., M-1):
//   -u'' + lambda * u = g, u(+-1) = 0, given Chebyshev coeffs b[0..M] of g.
// Writes solution Chebyshev coeffs a[k] for k == p (mod 2) into a_out[0..M].
// Scratch beta_buf needs (M/2 + 2) doubles.
static void cheb_tau_solve_parity_d(const float *b, float *a_out, uint32_t m,
                                    double lambda, uint32_t parity,
                                    double *beta_buf, double *gamma_buf)
{
    const uint32_t cnt = (parity == 0u) ? (m / 2u + 1u) : (m / 2u);
    // r = 0 corresponds to k = parity (0 or 1), governed by boundary sum a = 0.
    // r = 1..cnt-1 corresponds to k = parity + 2*r (k >= 2).
    double next_beta = 0.0;
    double next_gamma = 0.0;
    double P = 1.0;
    double Q = 0.0;

    for (int r = (int)cnt - 1; r >= 1; r--) {
        const uint32_t k = parity + 2u * (uint32_t)r;
        const double ck2 = (k == 2u) ? 2.0 : 1.0;
        const double ek = (k <= m - 2u) ? 1.0 : 0.0;
        const double ek2 = (k + 2u <= m - 2u) ? 1.0 : 0.0;

        const double s_lo = ck2 / (4.0 * (double)k * (double)(k - 1u));
        const double s_md = ek / (2.0 * (double)(k * k - 1u));
        const double s_hi = ek2 / (4.0 * (double)k * (double)(k + 1u));

        const double l_r = -lambda * s_lo;
        const double d_r = 1.0 + lambda * s_md;
        const double u_r = -lambda * s_hi;

        double rhs = -s_lo * (double)b[k - 2u];
        if (ek > 0.0) rhs += s_md * (double)b[k];
        if (ek2 > 0.0) rhs -= s_hi * (double)b[k + 2u];

        const double denom = d_r - u_r * next_beta;
        const double beta_r = l_r / denom;
        const double gamma_r = (rhs - u_r * next_gamma) / denom;
        beta_buf[r] = beta_r;
        gamma_buf[r] = gamma_r;

        // Accumulate boundary sum_{j >= r} a_j = P * a_r + Q
        if (r == (int)cnt - 1) {
            P = 1.0;
            Q = 0.0;
        }
        const double P_prev = 1.0 - P * beta_r;
        const double Q_prev = Q + P * gamma_r;
        P = P_prev;
        Q = Q_prev;

        next_beta = beta_r;
        next_gamma = gamma_r;
    }

    double a_cur = (cnt > 1u) ? (-Q / P) : 0.0;
    a_out[parity] = (float)a_cur;
    for (uint32_t r = 1u; r < cnt; r++) {
        a_cur = gamma_buf[r] - beta_buf[r] * a_cur;
        a_out[parity + 2u * r] = (float)a_cur;
    }
}

typedef struct poisson_periodic_job {
    const bm_spectral_poisson2d_desc *desc;
    const float *rhs;
    float *u_out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    float *ws_base;
    size_t ws_stride_f;
    double l2_sq[BM_SME_MAX_THREADS];
    double max_abs[BM_SME_MAX_THREADS];
    double rhs_sum[BM_SME_MAX_THREADS];
    _Atomic int err;
} poisson_periodic_job;

static void poisson_periodic_worker(void *arg, uint32_t tid)
{
    poisson_periodic_job *job = (poisson_periodic_job *)arg;
    const bm_spectral_poisson2d_desc *d = job->desc;
    const uint32_t nx = d->nx, ny = d->ny;
    const uint32_t nxh = nx / 2u + 1u;
    const size_t hw = (size_t)ny * nx;
    const size_t spec_sz = (size_t)ny * nxh;

    const uint32_t total = job->b_end - job->b_start;
    const uint32_t lo =
        job->b_start + (uint32_t)(((uint64_t)total * tid) / job->parts);
    const uint32_t hi =
        job->b_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / job->parts);
    if (lo >= hi) return;

    float *ws = job->ws_base + (size_t)tid * job->ws_stride_f;
    float *fr = ws;
    float *fi = fr + spec_sz;
    float *fft_ws = fi + spec_sz;
    // AoSoA4 buffers for 4-row / 4-col NEON processing
    const uint32_t max_dim = (nx > ny) ? nx : ny;
    float *col_ar = fft_ws;
    float *col_ai = col_ar + 4u * max_dim;
    float *col_br = col_ai + 4u * max_dim;
    float *col_bi = col_br + 4u * max_dim;
    float *row_xr = col_bi + 4u * max_dim;
    float *row_xi = row_xr + 4u * nxh;

    const double dkx = SPECTRAL_TWO_PI / (double)d->lx;
    const double dky = SPECTRAL_TWO_PI / (double)d->ly;
    const double alpha = (double)d->alpha;
    const int dealias = (d->flags & BM_SPECTRAL_POISSON_DEALIAS) != 0u;
    const float inv_n = 1.0f / (float)((double)nx * (double)ny);

    double loc_sq = 0.0, loc_max = 0.0, loc_rsum = 0.0;

    for (uint32_t b = lo; b < hi; b++) {
        const float *fb = job->rhs + (size_t)b * hw;
        float *ub = job->u_out + (size_t)b * hw;
        if (!check_finite_f32_slice(fb, hw)) {
            atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                  memory_order_relaxed);
            return;
        }
        for (size_t i = 0u; i < hw; i++) loc_rsum += (double)fb[i];

        // 1. Forward R2C along x (4 rows at a time)
        for (uint32_t y = 0u; y < ny; y += 4u) {
            r2c_4x_neon(fb + (size_t)(y + 0u) * nx, fb + (size_t)(y + 1u) * nx,
                        fb + (size_t)(y + 2u) * nx, fb + (size_t)(y + 3u) * nx,
                        row_xr, row_xi, nx, col_ar);
            for (uint32_t k = 0u; k < nxh; k++) {
                const float *pr = row_xr + k * 4u;
                const float *pi = row_xi + k * 4u;
                fr[(size_t)(y + 0u) * nxh + k] = pr[0];
                fi[(size_t)(y + 0u) * nxh + k] = pi[0];
                fr[(size_t)(y + 1u) * nxh + k] = pr[1];
                fi[(size_t)(y + 1u) * nxh + k] = pi[1];
                fr[(size_t)(y + 2u) * nxh + k] = pr[2];
                fi[(size_t)(y + 2u) * nxh + k] = pi[2];
                fr[(size_t)(y + 3u) * nxh + k] = pr[3];
                fi[(size_t)(y + 3u) * nxh + k] = pi[3];
            }
        }

        // 2. Forward col C2C + exact Green's function + Inverse col C2C (4 cols)
        uint32_t p = 0u;
        for (; p + 4u <= nxh; p += 4u) {
            for (uint32_t y = 0u; y < ny; y++) {
                vst1q_f32(col_ar + y * 4u,
                          vld1q_f32(fr + (size_t)y * nxh + p));
                vst1q_f32(col_ai + y * 4u,
                          vld1q_f32(fi + (size_t)y * nxh + p));
            }
            int par = fft_c2c_4x_neon(col_ar, col_ai, col_br, col_bi, ny, 0);
            float *sr = par ? col_br : col_ar;
            float *si = par ? col_bi : col_ai;
            float *dr = par ? col_ar : col_br;
            float *di = par ? col_ai : col_bi;

            for (uint32_t q = 0u; q < ny; q++) {
                int32_t q_int =
                    (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
                double ky = dky * (double)q_int;
                double ky2 = ky * ky;
                int y_ok = !dealias || (uint32_t)abs(q_int) * 3u < ny;
                float g4[4];
                for (uint32_t c = 0u; c < 4u; c++) {
                    uint32_t px = p + c;
                    if (!y_ok || (dealias && px * 3u >= nx)) {
                        g4[c] = 0.0f;
                    } else if (px == 0u && q == 0u && alpha == 0.0) {
                        g4[c] = 0.0f;
                    } else {
                        double kx = dkx * (double)px;
                        g4[c] = (float)(1.0 / (alpha + kx * kx + ky2));
                    }
                }
                float32x4_t gv = vld1q_f32(g4);
                vst1q_f32(sr + q * 4u, vmulq_f32(vld1q_f32(sr + q * 4u), gv));
                vst1q_f32(si + q * 4u, vmulq_f32(vld1q_f32(si + q * 4u), gv));
            }

            int par2 = fft_c2c_4x_neon(sr, si, dr, di, ny, 1);
            const float *or_ = par2 ? dr : sr;
            const float *oi = par2 ? di : si;
            for (uint32_t y = 0u; y < ny; y++) {
                vst1q_f32(fr + (size_t)y * nxh + p, vld1q_f32(or_ + y * 4u));
                vst1q_f32(fi + (size_t)y * nxh + p, vld1q_f32(oi + y * 4u));
            }
        }
        for (; p < nxh; p++) {
            for (uint32_t y = 0u; y < ny; y++) {
                col_ar[y] = fr[(size_t)y * nxh + p];
                col_ai[y] = fi[(size_t)y * nxh + p];
            }
            int par = fft_c2c_1x(col_ar, col_ai, col_br, col_bi, ny, 0);
            float *sr = par ? col_br : col_ar;
            float *si = par ? col_bi : col_ai;
            float *dr = par ? col_ar : col_br;
            float *di = par ? col_ai : col_bi;

            double kx = dkx * (double)p;
            double kx2 = kx * kx;
            int x_ok = !dealias || p * 3u < nx;
            for (uint32_t q = 0u; q < ny; q++) {
                int32_t q_int =
                    (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
                double ky = dky * (double)q_int;
                int y_ok = !dealias || (uint32_t)abs(q_int) * 3u < ny;
                float gv = 0.0f;
                if (x_ok && y_ok && !(p == 0u && q == 0u && alpha == 0.0)) {
                    gv = (float)(1.0 / (alpha + kx2 + ky * ky));
                }
                sr[q] *= gv;
                si[q] *= gv;
            }
            int par2 = fft_c2c_1x(sr, si, dr, di, ny, 1);
            const float *or_ = par2 ? dr : sr;
            const float *oi = par2 ? di : si;
            for (uint32_t y = 0u; y < ny; y++) {
                fr[(size_t)y * nxh + p] = or_[y];
                fi[(size_t)y * nxh + p] = oi[y];
            }
        }

        // 3. Inverse C2R along x (4 rows at a time)
        for (uint32_t y = 0u; y < ny; y += 4u) {
            for (uint32_t k = 0u; k < nxh; k++) {
                float *pr = row_xr + k * 4u;
                float *pi = row_xi + k * 4u;
                pr[0] = fr[(size_t)(y + 0u) * nxh + k];
                pi[0] = fi[(size_t)(y + 0u) * nxh + k];
                pr[1] = fr[(size_t)(y + 1u) * nxh + k];
                pi[1] = fi[(size_t)(y + 1u) * nxh + k];
                pr[2] = fr[(size_t)(y + 2u) * nxh + k];
                pi[2] = fi[(size_t)(y + 2u) * nxh + k];
                pr[3] = fr[(size_t)(y + 3u) * nxh + k];
                pi[3] = fi[(size_t)(y + 3u) * nxh + k];
            }
            c2r_4x_neon(row_xr, row_xi, ub + (size_t)(y + 0u) * nx,
                        ub + (size_t)(y + 1u) * nx, ub + (size_t)(y + 2u) * nx,
                        ub + (size_t)(y + 3u) * nx, nx, inv_n, col_ar);
        }

        for (size_t i = 0u; i < hw; i++) {
            float v = ub[i];
            if (!isfinite(v)) {
                atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                      memory_order_relaxed);
                return;
            }
            double dv = (double)v;
            double av = fabs(dv);
            if (av > loc_max) loc_max = av;
            loc_sq += dv * dv;
        }
    }
    job->l2_sq[tid] = loc_sq;
    job->max_abs[tid] = loc_max;
    job->rhs_sum[tid] = loc_rsum;
}

typedef struct poisson_per_plane_job {
    const bm_spectral_poisson2d_desc *desc;
    const float *rhs_b;
    float *u_b;
    float *fr;
    float *fi;
    uint32_t parts;
    int inverse;
    float *ws_base;
    size_t ws_stride_f;
    double rhs_sum[BM_SME_MAX_THREADS];
    double l2_sq[BM_SME_MAX_THREADS];
    double max_abs[BM_SME_MAX_THREADS];
    _Atomic int err;
} poisson_per_plane_job;

static void poisson_per_row_worker(void *arg, uint32_t tid)
{
    poisson_per_plane_job *job = (poisson_per_plane_job *)arg;
    const bm_spectral_poisson2d_desc *d = job->desc;
    const uint32_t nx = d->nx, ny = d->ny;
    const uint32_t nxh = nx / 2u + 1u;
    const uint32_t ny4 = ny / 4u;
    const uint32_t y_lo = 4u * (uint32_t)(((uint64_t)ny4 * tid) / job->parts);
    const uint32_t y_hi =
        4u * (uint32_t)(((uint64_t)ny4 * (tid + 1u)) / job->parts);
    if (y_lo >= y_hi) return;

    const uint32_t max_dim = (nx > ny) ? nx : ny;
    float *ws = job->ws_base + (size_t)tid * job->ws_stride_f;
    float *fft_ws = ws;
    float *row_xr = fft_ws + 16u * max_dim;
    float *row_xi = row_xr + 4u * nxh;

    if (!job->inverse) {
        double loc_rsum = 0.0;
        for (uint32_t y = y_lo; y < y_hi; y += 4u) {
            const float *r0 = job->rhs_b + (size_t)(y + 0u) * nx;
            const float *r1 = job->rhs_b + (size_t)(y + 1u) * nx;
            const float *r2 = job->rhs_b + (size_t)(y + 2u) * nx;
            const float *r3 = job->rhs_b + (size_t)(y + 3u) * nx;
            if (!check_finite_f32_slice(r0, (size_t)4u * nx)) {
                atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                      memory_order_relaxed);
                return;
            }
            for (size_t i = 0u; i < (size_t)4u * nx; i++) {
                loc_rsum += (double)r0[i];
            }
            r2c_4x_neon(r0, r1, r2, r3, row_xr, row_xi, nx, fft_ws);
            for (uint32_t k = 0u; k < nxh; k++) {
                const float *pr = row_xr + k * 4u;
                const float *pi = row_xi + k * 4u;
                job->fr[(size_t)(y + 0u) * nxh + k] = pr[0];
                job->fi[(size_t)(y + 0u) * nxh + k] = pi[0];
                job->fr[(size_t)(y + 1u) * nxh + k] = pr[1];
                job->fi[(size_t)(y + 1u) * nxh + k] = pi[1];
                job->fr[(size_t)(y + 2u) * nxh + k] = pr[2];
                job->fi[(size_t)(y + 2u) * nxh + k] = pi[2];
                job->fr[(size_t)(y + 3u) * nxh + k] = pr[3];
                job->fi[(size_t)(y + 3u) * nxh + k] = pi[3];
            }
        }
        job->rhs_sum[tid] = loc_rsum;
    } else {
        const float inv_n = 1.0f / (float)((double)nx * (double)ny);
        double loc_sq = 0.0, loc_max = 0.0;
        for (uint32_t y = y_lo; y < y_hi; y += 4u) {
            for (uint32_t k = 0u; k < nxh; k++) {
                float *pr = row_xr + k * 4u;
                float *pi = row_xi + k * 4u;
                pr[0] = job->fr[(size_t)(y + 0u) * nxh + k];
                pi[0] = job->fi[(size_t)(y + 0u) * nxh + k];
                pr[1] = job->fr[(size_t)(y + 1u) * nxh + k];
                pi[1] = job->fi[(size_t)(y + 1u) * nxh + k];
                pr[2] = job->fr[(size_t)(y + 2u) * nxh + k];
                pi[2] = job->fi[(size_t)(y + 2u) * nxh + k];
                pr[3] = job->fr[(size_t)(y + 3u) * nxh + k];
                pi[3] = job->fi[(size_t)(y + 3u) * nxh + k];
            }
            float *u0 = job->u_b + (size_t)(y + 0u) * nx;
            c2r_4x_neon(row_xr, row_xi, u0, job->u_b + (size_t)(y + 1u) * nx,
                        job->u_b + (size_t)(y + 2u) * nx,
                        job->u_b + (size_t)(y + 3u) * nx, nx, inv_n, fft_ws);
            for (size_t i = 0u; i < (size_t)4u * nx; i++) {
                float v = u0[i];
                if (!isfinite(v)) {
                    atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                          memory_order_relaxed);
                    return;
                }
                double dv = (double)v;
                double av = fabs(dv);
                if (av > loc_max) loc_max = av;
                loc_sq += dv * dv;
            }
        }
        job->l2_sq[tid] = loc_sq;
        job->max_abs[tid] = loc_max;
    }
}

static void poisson_per_col_worker(void *arg, uint32_t tid)
{
    poisson_per_plane_job *job = (poisson_per_plane_job *)arg;
    const bm_spectral_poisson2d_desc *d = job->desc;
    const uint32_t nx = d->nx, ny = d->ny;
    const uint32_t nxh = nx / 2u + 1u;
    const uint32_t max_dim = (nx > ny) ? nx : ny;
    const uint32_t p_lo = (uint32_t)(((uint64_t)nxh * tid) / job->parts);
    const uint32_t p_hi = (uint32_t)(((uint64_t)nxh * (tid + 1u)) / job->parts);
    if (p_lo >= p_hi) return;

    float *ws = job->ws_base + (size_t)tid * job->ws_stride_f;
    float *col_ar = ws;
    float *col_ai = col_ar + 4u * max_dim;
    float *col_br = col_ai + 4u * max_dim;
    float *col_bi = col_br + 4u * max_dim;

    const double dkx = SPECTRAL_TWO_PI / (double)d->lx;
    const double dky = SPECTRAL_TWO_PI / (double)d->ly;
    const double alpha = (double)d->alpha;
    const int dealias = (d->flags & BM_SPECTRAL_POISSON_DEALIAS) != 0u;

    uint32_t p = p_lo;
    for (; p + 4u <= p_hi; p += 4u) {
        for (uint32_t y = 0u; y < ny; y++) {
            vst1q_f32(col_ar + y * 4u, vld1q_f32(job->fr + (size_t)y * nxh + p));
            vst1q_f32(col_ai + y * 4u, vld1q_f32(job->fi + (size_t)y * nxh + p));
        }
        int par = fft_c2c_4x_neon(col_ar, col_ai, col_br, col_bi, ny, 0);
        float *sr = par ? col_br : col_ar;
        float *si = par ? col_bi : col_ai;
        float *dr = par ? col_ar : col_br;
        float *di = par ? col_ai : col_bi;

        for (uint32_t q = 0u; q < ny; q++) {
            int32_t q_int =
                (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
            double ky = dky * (double)q_int;
            double ky2 = ky * ky;
            int y_ok = !dealias || (uint32_t)abs(q_int) * 3u < ny;
            float g4[4];
            for (uint32_t c = 0u; c < 4u; c++) {
                uint32_t px = p + c;
                if (!y_ok || (dealias && px * 3u >= nx)) {
                    g4[c] = 0.0f;
                } else if (px == 0u && q == 0u && alpha == 0.0) {
                    g4[c] = 0.0f;
                } else {
                    double kx = dkx * (double)px;
                    g4[c] = (float)(1.0 / (alpha + kx * kx + ky2));
                }
            }
            float32x4_t gv = vld1q_f32(g4);
            vst1q_f32(sr + q * 4u, vmulq_f32(vld1q_f32(sr + q * 4u), gv));
            vst1q_f32(si + q * 4u, vmulq_f32(vld1q_f32(si + q * 4u), gv));
        }

        int par2 = fft_c2c_4x_neon(sr, si, dr, di, ny, 1);
        const float *or_ = par2 ? dr : sr;
        const float *oi = par2 ? di : si;
        for (uint32_t y = 0u; y < ny; y++) {
            vst1q_f32(job->fr + (size_t)y * nxh + p, vld1q_f32(or_ + y * 4u));
            vst1q_f32(job->fi + (size_t)y * nxh + p, vld1q_f32(oi + y * 4u));
        }
    }
    for (; p < p_hi; p++) {
        for (uint32_t y = 0u; y < ny; y++) {
            col_ar[y] = job->fr[(size_t)y * nxh + p];
            col_ai[y] = job->fi[(size_t)y * nxh + p];
        }
        int par = fft_c2c_1x(col_ar, col_ai, col_br, col_bi, ny, 0);
        float *sr = par ? col_br : col_ar;
        float *si = par ? col_bi : col_ai;
        float *dr = par ? col_ar : col_br;
        float *di = par ? col_ai : col_bi;

        double kx = dkx * (double)p;
        double kx2 = kx * kx;
        int x_ok = !dealias || p * 3u < nx;
        for (uint32_t q = 0u; q < ny; q++) {
            int32_t q_int =
                (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
            double ky = dky * (double)q_int;
            int y_ok = !dealias || (uint32_t)abs(q_int) * 3u < ny;
            float gv = 0.0f;
            if (x_ok && y_ok && !(p == 0u && q == 0u && alpha == 0.0)) {
                gv = (float)(1.0 / (alpha + kx2 + ky * ky));
            }
            sr[q] *= gv;
            si[q] *= gv;
        }
        int par2 = fft_c2c_1x(sr, si, dr, di, ny, 1);
        const float *or_ = par2 ? dr : sr;
        const float *oi = par2 ? di : si;
        for (uint32_t y = 0u; y < ny; y++) {
            job->fr[(size_t)y * nxh + p] = or_[y];
            job->fi[(size_t)y * nxh + p] = oi[y];
        }
    }
}

// Single-batch multi-threaded Chebyshev-Fourier 2D Poisson (also handles B > 1
// by looping over [b_start, b_end) and parallelizing across columns / modes!).
typedef struct poisson_cf_y_job {
    const float *rhs_b;
    float *u_b;
    float *fr; // [(ny/2+1) * nx]
    float *fi;
    uint32_t ny;
    uint32_t nx;
    uint32_t parts;
    int inverse;
    float *ws_base;
    size_t ws_stride_f;
    double rhs_sum[BM_SME_MAX_THREADS];
    double l2_sq[BM_SME_MAX_THREADS];
    double max_abs[BM_SME_MAX_THREADS];
    _Atomic int err;
} poisson_cf_y_job;

static void poisson_cf_y_worker(void *arg, uint32_t tid)
{
    poisson_cf_y_job *job = (poisson_cf_y_job *)arg;
    const uint32_t nx = job->nx, ny = job->ny;
    const uint32_t nyh = ny / 2u + 1u;
    const uint32_t lo = (uint32_t)(((uint64_t)nx * tid) / job->parts);
    const uint32_t hi = (uint32_t)(((uint64_t)nx * (tid + 1u)) / job->parts);
    if (lo >= hi) return;

    float *ws = job->ws_base + (size_t)tid * job->ws_stride_f;
    float *col_r = ws;
    float *col_xr = col_r + 4u * ny;
    float *col_xi = col_xr + 4u * nyh;
    float *fft_ws = col_xi + 4u * nyh;
    const float inv_ny = 1.0f / (float)ny;

    double loc_rsum = 0.0, loc_sq = 0.0, loc_max = 0.0;

    if (!job->inverse) {
        uint32_t x = lo;
        for (; x + 4u <= hi; x += 4u) {
            for (uint32_t y = 0u; y < ny; y++) {
                const float *p = job->rhs_b + (size_t)y * nx + x;
                for (uint32_t c = 0u; c < 4u; c++) {
                    float v = p[c];
                    if (!isfinite(v)) {
                        atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                              memory_order_relaxed);
                        return;
                    }
                    loc_rsum += (double)v;
                    col_r[c * ny + y] = v;
                }
            }
            r2c_4x_neon(col_r + 0u * ny, col_r + 1u * ny, col_r + 2u * ny,
                        col_r + 3u * ny, col_xr, col_xi, ny, fft_ws);
            for (uint32_t q = 0u; q < nyh; q++) {
                vst1q_f32(job->fr + (size_t)q * nx + x,
                          vld1q_f32(col_xr + q * 4u));
                vst1q_f32(job->fi + (size_t)q * nx + x,
                          vld1q_f32(col_xi + q * 4u));
            }
        }
        for (; x < hi; x++) {
            for (uint32_t y = 0u; y < ny; y++) {
                float v = job->rhs_b[(size_t)y * nx + x];
                if (!isfinite(v)) {
                    atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                          memory_order_relaxed);
                    return;
                }
                loc_rsum += (double)v;
                col_r[y] = v;
            }
            r2c_1x(col_r, col_xr, col_xi, ny, fft_ws);
            for (uint32_t q = 0u; q < nyh; q++) {
                job->fr[(size_t)q * nx + x] = col_xr[q];
                job->fi[(size_t)q * nx + x] = col_xi[q];
            }
        }
        job->rhs_sum[tid] = loc_rsum;
    } else {
        uint32_t x = lo;
        for (; x + 4u <= hi; x += 4u) {
            for (uint32_t q = 0u; q < nyh; q++) {
                vst1q_f32(col_xr + q * 4u,
                          vld1q_f32(job->fr + (size_t)q * nx + x));
                vst1q_f32(col_xi + q * 4u,
                          vld1q_f32(job->fi + (size_t)q * nx + x));
            }
            c2r_4x_neon(col_xr, col_xi, col_r + 0u * ny, col_r + 1u * ny,
                        col_r + 2u * ny, col_r + 3u * ny, ny, inv_ny, fft_ws);
            for (uint32_t y = 0u; y < ny; y++) {
                float *p = job->u_b + (size_t)y * nx + x;
                for (uint32_t c = 0u; c < 4u; c++) {
                    float v = col_r[c * ny + y];
                    if (!isfinite(v)) {
                        atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                              memory_order_relaxed);
                        return;
                    }
                    p[c] = v;
                    double dv = (double)v;
                    double av = fabs(dv);
                    if (av > loc_max) loc_max = av;
                    loc_sq += dv * dv;
                }
            }
        }
        for (; x < hi; x++) {
            for (uint32_t q = 0u; q < nyh; q++) {
                col_xr[q] = job->fr[(size_t)q * nx + x];
                col_xi[q] = job->fi[(size_t)q * nx + x];
            }
            c2r_1x(col_xr, col_xi, col_r, ny, inv_ny, fft_ws);
            for (uint32_t y = 0u; y < ny; y++) {
                float v = col_r[y];
                if (!isfinite(v)) {
                    atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                          memory_order_relaxed);
                    return;
                }
                job->u_b[(size_t)y * nx + x] = v;
                double dv = (double)v;
                double av = fabs(dv);
                if (av > loc_max) loc_max = av;
                loc_sq += dv * dv;
            }
        }
        job->l2_sq[tid] = loc_sq;
        job->max_abs[tid] = loc_max;
    }
}

typedef struct poisson_cf_x_job {
    const bm_spectral_poisson2d_desc *desc;
    float *fr;
    float *fi;
    uint32_t parts;
    float *ws_base;
    size_t ws_stride_f;
    double *dbl_base;
    size_t dbl_stride;
} poisson_cf_x_job;

static void poisson_cf_x_worker(void *arg, uint32_t tid)
{
    poisson_cf_x_job *job = (poisson_cf_x_job *)arg;
    const bm_spectral_poisson2d_desc *d = job->desc;
    const uint32_t nx = d->nx, ny = d->ny;
    const uint32_t mx = nx - 1u;
    const uint32_t nyh = ny / 2u + 1u;
    const uint32_t lo = (uint32_t)(((uint64_t)nyh * tid) / job->parts);
    const uint32_t hi = (uint32_t)(((uint64_t)nyh * (tid + 1u)) / job->parts);
    if (lo >= hi) return;

    float *ws = job->ws_base + (size_t)tid * job->ws_stride_f;
    float *b_c = ws;
    float *a_c = b_c + nx;
    float *fft_ws = a_c + nx;
    double *beta = job->dbl_base + (size_t)tid * job->dbl_stride;
    double *gamma = beta + (mx / 2u + 2u);

    const double sx = 2.0 / (double)d->lx;
    const double inv_sx2 = 1.0 / (sx * sx);
    const double dky = SPECTRAL_TWO_PI / (double)d->ly;
    const double alpha = (double)d->alpha;
    const float inv_m = 1.0f / (float)mx;
    const int dealias = (d->flags & BM_SPECTRAL_POISSON_DEALIAS) != 0u;

    for (uint32_t q = lo; q < hi; q++) {
        float *row_r = job->fr + (size_t)q * nx;
        float *row_i = job->fi + (size_t)q * nx;
        if (dealias && q * 3u >= ny) {
            memset(row_r, 0, (size_t)nx * sizeof(float));
            memset(row_i, 0, (size_t)nx * sizeof(float));
            continue;
        }
        const double ky = dky * (double)q;
        const double lam = (alpha + ky * ky) * inv_sx2;
        const float rhs_sc = (float)inv_sx2;

        // Solve Re (and Im when 0 < q < ny/2)
        const int n_comp = (q == 0u || q == ny / 2u) ? 1 : 2;
        if (n_comp == 1) memset(row_i, 0, (size_t)nx * sizeof(float));
        for (int comp = 0; comp < n_comp; comp++) {
            float *row = (comp == 0) ? row_r : row_i;
            dct1_raw_1x(row, b_c, mx, fft_ws);
            b_c[0] *= 0.5f * inv_m * rhs_sc;
            for (uint32_t k = 1u; k < mx; k++) b_c[k] *= inv_m * rhs_sc;
            b_c[mx] *= 0.5f * inv_m * rhs_sc;

            cheb_tau_solve_parity_d(b_c, a_c, mx, lam, 0u, beta, gamma);
            cheb_tau_solve_parity_d(b_c, a_c, mx, lam, 1u, beta, gamma);

            if (dealias) {
                for (uint32_t k = 0u; k <= mx; k++) {
                    if (k * 3u >= 2u * mx) a_c[k] = 0.0f;
                }
            }
            a_c[0] *= 2.0f;
            a_c[mx] *= 2.0f;
            dct1_raw_1x(a_c, row, mx, fft_ws);
            for (uint32_t j = 0u; j <= mx; j++) row[j] *= 0.5f;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_spectral_poisson2d_range_f32(const bm_spectral_poisson2d_desc *desc,
                                    const float *rhs, float *u_out,
                                    uint32_t b_start, uint32_t b_end,
                                    double *l2_sq_out, double *max_abs_out,
                                    double *rhs_sum_out, uint32_t threads)
{
    ensure_twiddles();
    const uint32_t count = b_end - b_start;
    if (count == 0u) {
        if (l2_sq_out) *l2_sq_out = 0.0;
        if (max_abs_out) *max_abs_out = 0.0;
        if (rhs_sum_out) *rhs_sum_out = 0.0;
        return BM_OK;
    }

    if (desc->domain == BM_SPECTRAL_DOMAIN_PERIODIC_2D) {
        const uint32_t nx = desc->nx, ny = desc->ny;
        const uint32_t nxh = nx / 2u + 1u;
        const uint32_t max_dim = (nx > ny) ? nx : ny;
        const size_t hw = (size_t)ny * nx;
        const size_t spec_sz = (size_t)ny * nxh;
        const uint32_t max_p = resolve_threads(threads, 1024u, 1u);

        if ((hw >= 1048576u && count < max_p) ||
            (hw >= 262144u && count <= 2u)) {
            const uint32_t parts_y = resolve_threads(threads, ny / 4u, 1u);
            const uint32_t parts_x = resolve_threads(threads, nxh, 4u);
            const uint32_t parts_max = parts_y > parts_x ? parts_y : parts_x;
            const size_t per_t_f =
                (size_t)16u * max_dim + (size_t)8u * nxh + 32u;
            const size_t tot_f = 2u * spec_sz + (size_t)parts_max * per_t_f;

            int slot = -1;
            float *raw = (float *)spectral_scratch_borrow(
                tot_f * sizeof(float), &slot);
            if (raw == NULL) return BM_ERR_MEMORY;

            float *fr = raw;
            float *fi = fr + spec_sz;
            float *ws_base = fi + spec_sz;

            double tot_sq = 0.0, tot_max = 0.0, tot_rsum = 0.0;
            for (uint32_t b = b_start; b < b_end; b++) {
                poisson_per_plane_job pj;
                memset(&pj, 0, sizeof pj);
                pj.desc = desc;
                pj.rhs_b = rhs + (size_t)b * hw;
                pj.u_b = u_out + (size_t)b * hw;
                pj.fr = fr;
                pj.fi = fi;
                pj.parts = parts_y;
                pj.inverse = 0;
                pj.ws_base = ws_base;
                pj.ws_stride_f = per_t_f;
                atomic_init(&pj.err, (int)BM_OK);

                if (parts_y == 1u) poisson_per_row_worker(&pj, 0u);
                else bm_sme_pool_run(poisson_per_row_worker, &pj, parts_y);
                bm_status st = (bm_status)atomic_load_explicit(
                    &pj.err, memory_order_relaxed);
                if (st != BM_OK) {
                    spectral_scratch_release(slot, raw);
                    return st;
                }
                for (uint32_t t = 0u; t < parts_y; t++) {
                    tot_rsum += pj.rhs_sum[t];
                }

                pj.parts = parts_x;
                if (parts_x == 1u) poisson_per_col_worker(&pj, 0u);
                else bm_sme_pool_run(poisson_per_col_worker, &pj, parts_x);

                pj.parts = parts_y;
                pj.inverse = 1;
                memset(pj.l2_sq, 0, sizeof pj.l2_sq);
                memset(pj.max_abs, 0, sizeof pj.max_abs);
                atomic_store_explicit(&pj.err, (int)BM_OK,
                                      memory_order_relaxed);
                if (parts_y == 1u) poisson_per_row_worker(&pj, 0u);
                else bm_sme_pool_run(poisson_per_row_worker, &pj, parts_y);
                st = (bm_status)atomic_load_explicit(&pj.err,
                                                     memory_order_relaxed);
                if (st != BM_OK) {
                    spectral_scratch_release(slot, raw);
                    return st;
                }
                for (uint32_t t = 0u; t < parts_y; t++) {
                    tot_sq += pj.l2_sq[t];
                    if (pj.max_abs[t] > tot_max) tot_max = pj.max_abs[t];
                }
            }
            spectral_scratch_release(slot, raw);
            if (!isfinite(tot_sq) || !isfinite(tot_max) ||
                !isfinite(tot_rsum)) {
                return BM_ERR_NONFINITE;
            }
            if (l2_sq_out) *l2_sq_out = tot_sq;
            if (max_abs_out) *max_abs_out = tot_max;
            if (rhs_sum_out) *rhs_sum_out = tot_rsum;
            return BM_OK;
        }

        const size_t ws_stride_f =
            2u * spec_sz + (size_t)16u * max_dim + (size_t)8u * nxh + 32u;
        const uint32_t parts = resolve_threads(threads, count, 1u);

        int slot = -1;
        float *ws = (float *)spectral_scratch_borrow(
            (size_t)parts * ws_stride_f * sizeof(float), &slot);
        if (ws == NULL) return BM_ERR_MEMORY;

        poisson_periodic_job job;
        memset(&job, 0, sizeof job);
        job.desc = desc;
        job.rhs = rhs;
        job.u_out = u_out;
        job.b_start = b_start;
        job.b_end = b_end;
        job.parts = parts;
        job.ws_base = ws;
        job.ws_stride_f = ws_stride_f;
        atomic_init(&job.err, (int)BM_OK);

        if (parts == 1u) {
            poisson_periodic_worker(&job, 0u);
        } else {
            bm_sme_pool_run(poisson_periodic_worker, &job, parts);
        }
        spectral_scratch_release(slot, ws);

        bm_status st =
            (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
        if (st != BM_OK) return st;

        double tot_sq = 0.0, tot_max = 0.0, tot_rsum = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            tot_sq += job.l2_sq[t];
            if (job.max_abs[t] > tot_max) tot_max = job.max_abs[t];
            tot_rsum += job.rhs_sum[t];
        }
        if (!isfinite(tot_sq) || !isfinite(tot_max) || !isfinite(tot_rsum)) {
            return BM_ERR_NONFINITE;
        }
        if (l2_sq_out) *l2_sq_out = tot_sq;
        if (max_abs_out) *max_abs_out = tot_max;
        if (rhs_sum_out) *rhs_sum_out = tot_rsum;
        return BM_OK;
    }

    // CHEB_FOURIER_2D: parallelize across columns / Fourier modes per batch
    const uint32_t nx = desc->nx, ny = desc->ny;
    const uint32_t mx = nx - 1u;
    const uint32_t nyh = ny / 2u + 1u;
    const size_t hw = (size_t)ny * nx;
    const size_t spec_sz = (size_t)nyh * nx;
    const uint32_t parts_y = resolve_threads(threads, nx, 4u);
    const uint32_t parts_x = resolve_threads(threads, nyh, 2u);
    const uint32_t parts_max = parts_y > parts_x ? parts_y : parts_x;

    const size_t y_stride_f =
        (size_t)4u * ny + (size_t)8u * nyh + (size_t)8u * ny + 32u;
    const size_t x_stride_f = (size_t)2u * nx + (size_t)4u * mx + 32u;
    const size_t per_t_f = y_stride_f > x_stride_f ? y_stride_f : x_stride_f;
    const size_t dbl_stride = (size_t)2u * (mx / 2u + 2u);
    const size_t tot_bytes =
        (2u * spec_sz + (size_t)parts_max * per_t_f) * sizeof(float) +
        (size_t)parts_max * dbl_stride * sizeof(double) + 64u;

    int slot = -1;
    uint8_t *raw = (uint8_t *)spectral_scratch_borrow(tot_bytes, &slot);
    if (raw == NULL) return BM_ERR_MEMORY;

    float *fr = (float *)raw;
    float *fi = fr + spec_sz;
    float *ws_base = fi + spec_sz;
    uintptr_t dbl_addr =
        ((uintptr_t)(ws_base + (size_t)parts_max * per_t_f) + 7u) &
        ~(uintptr_t)7u;
    double *dbl_base = (double *)dbl_addr;

    double tot_sq = 0.0, tot_max = 0.0, tot_rsum = 0.0;
    for (uint32_t b = b_start; b < b_end; b++) {
        poisson_cf_y_job yj;
        memset(&yj, 0, sizeof yj);
        yj.rhs_b = rhs + (size_t)b * hw;
        yj.u_b = u_out + (size_t)b * hw;
        yj.fr = fr;
        yj.fi = fi;
        yj.ny = ny;
        yj.nx = nx;
        yj.parts = parts_y;
        yj.inverse = 0;
        yj.ws_base = ws_base;
        yj.ws_stride_f = per_t_f;
        atomic_init(&yj.err, (int)BM_OK);

        if (parts_y == 1u) poisson_cf_y_worker(&yj, 0u);
        else bm_sme_pool_run(poisson_cf_y_worker, &yj, parts_y);
        bm_status st =
            (bm_status)atomic_load_explicit(&yj.err, memory_order_relaxed);
        if (st != BM_OK) {
            spectral_scratch_release(slot, raw);
            return st;
        }
        for (uint32_t t = 0u; t < parts_y; t++) tot_rsum += yj.rhs_sum[t];

        poisson_cf_x_job xj;
        memset(&xj, 0, sizeof xj);
        xj.desc = desc;
        xj.fr = fr;
        xj.fi = fi;
        xj.parts = parts_x;
        xj.ws_base = ws_base;
        xj.ws_stride_f = per_t_f;
        xj.dbl_base = dbl_base;
        xj.dbl_stride = dbl_stride;
        if (parts_x == 1u) poisson_cf_x_worker(&xj, 0u);
        else bm_sme_pool_run(poisson_cf_x_worker, &xj, parts_x);

        yj.inverse = 1;
        memset(yj.l2_sq, 0, sizeof yj.l2_sq);
        memset(yj.max_abs, 0, sizeof yj.max_abs);
        atomic_store_explicit(&yj.err, (int)BM_OK, memory_order_relaxed);
        if (parts_y == 1u) poisson_cf_y_worker(&yj, 0u);
        else bm_sme_pool_run(poisson_cf_y_worker, &yj, parts_y);
        st = (bm_status)atomic_load_explicit(&yj.err, memory_order_relaxed);
        if (st != BM_OK) {
            spectral_scratch_release(slot, raw);
            return st;
        }
        for (uint32_t t = 0u; t < parts_y; t++) {
            tot_sq += yj.l2_sq[t];
            if (yj.max_abs[t] > tot_max) tot_max = yj.max_abs[t];
        }
    }

    spectral_scratch_release(slot, raw);
    if (!isfinite(tot_sq) || !isfinite(tot_max) || !isfinite(tot_rsum)) {
        return BM_ERR_NONFINITE;
    }
    if (l2_sq_out) *l2_sq_out = tot_sq;
    if (max_abs_out) *max_abs_out = tot_max;
    if (rhs_sum_out) *rhs_sum_out = tot_rsum;
    return BM_OK;
}

bm_status bm_cpu_spectral_poisson2d_f32(const bm_spectral_poisson2d_desc *desc,
                                        const float *rhs, float *u_out,
                                        const bm_spectral_params *params,
                                        bm_spectral_poisson2d_info *info)
{
    bm_status st = bm_spectral_poisson2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (rhs == NULL || u_out == NULL) return BM_ERR_ARG;

    const size_t tot = (size_t)desc->batch * desc->ny * desc->nx;
    const size_t bytes = tot * sizeof(float);
    if (ptr_ranges_overlap(rhs, bytes, u_out, bytes)) return BM_ERR_ARG;

    const uint32_t threads = params ? params->threads : 0u;
    double l2_sq = 0.0, max_abs = 0.0, rhs_sum = 0.0;
    st = bm_cpu_spectral_poisson2d_range_f32(desc, rhs, u_out, 0u, desc->batch,
                                             &l2_sq, &max_abs, &rhs_sum,
                                             threads);
    if (st == BM_OK && info != NULL) {
        info->out_l2 = sqrt(l2_sq);
        info->max_abs = max_abs;
        info->rhs_mean = rhs_sum / (double)tot;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 3: 2D Incompressible Navier-Stokes Vorticity-Streamfunction IFRK4
// ---------------------------------------------------------------------------

// Shared multi-threaded 2D R2C / C2R helpers operating on a single [ny, nx]
// real field <-> [ny, nxh] split-complex spectrum (parallel across rows/cols).
typedef struct fft2d_r_job {
    const float *real_in;
    float *real_out;
    float *sr;
    float *si;
    uint32_t ny;
    uint32_t nx;
    uint32_t parts;
    float scale;
    float *ws_base;
    size_t ws_stride_f;
    int mode; // 0=row R2C, 1=col C2C fwd, 2=col C2C inv, 3=row C2R
} fft2d_r_job;

static void fft2d_r_worker(void *arg, uint32_t tid)
{
    fft2d_r_job *j = (fft2d_r_job *)arg;
    const uint32_t ny = j->ny, nx = j->nx, nxh = nx / 2u + 1u;
    float *ws = j->ws_base + (size_t)tid * j->ws_stride_f;

    if (j->mode == 0) {
        const uint32_t lo =
            ((uint32_t)(((uint64_t)ny * tid) / j->parts) & ~3u);
        const uint32_t hi =
            (tid + 1u == j->parts)
                ? ny
                : ((uint32_t)(((uint64_t)ny * (tid + 1u)) / j->parts) & ~3u);
        float *row_xr = ws;
        float *row_xi = row_xr + 4u * nxh;
        float *fws = row_xi + 4u * nxh;
        for (uint32_t y = lo; y < hi; y += 4u) {
            r2c_4x_neon(j->real_in + (size_t)(y + 0u) * nx,
                        j->real_in + (size_t)(y + 1u) * nx,
                        j->real_in + (size_t)(y + 2u) * nx,
                        j->real_in + (size_t)(y + 3u) * nx, row_xr, row_xi, nx,
                        fws);
            for (uint32_t k = 0u; k < nxh; k++) {
                const float *pr = row_xr + k * 4u;
                const float *pi = row_xi + k * 4u;
                j->sr[(size_t)(y + 0u) * nxh + k] = pr[0];
                j->si[(size_t)(y + 0u) * nxh + k] = pi[0];
                j->sr[(size_t)(y + 1u) * nxh + k] = pr[1];
                j->si[(size_t)(y + 1u) * nxh + k] = pi[1];
                j->sr[(size_t)(y + 2u) * nxh + k] = pr[2];
                j->si[(size_t)(y + 2u) * nxh + k] = pi[2];
                j->sr[(size_t)(y + 3u) * nxh + k] = pr[3];
                j->si[(size_t)(y + 3u) * nxh + k] = pi[3];
            }
        }
    } else if (j->mode == 1 || j->mode == 2) {
        const int inv = (j->mode == 2);
        const uint32_t lo = (uint32_t)(((uint64_t)nxh * tid) / j->parts);
        const uint32_t hi = (uint32_t)(((uint64_t)nxh * (tid + 1u)) / j->parts);
        float *ar = ws;
        float *ai = ar + 4u * ny;
        float *br = ai + 4u * ny;
        float *bi = br + 4u * ny;
        uint32_t p = lo;
        for (; p + 4u <= hi; p += 4u) {
            for (uint32_t y = 0u; y < ny; y++) {
                vst1q_f32(ar + y * 4u, vld1q_f32(j->sr + (size_t)y * nxh + p));
                vst1q_f32(ai + y * 4u, vld1q_f32(j->si + (size_t)y * nxh + p));
            }
            int par = fft_c2c_4x_neon(ar, ai, br, bi, ny, inv);
            const float *or_ = par ? br : ar;
            const float *oi = par ? bi : ai;
            for (uint32_t y = 0u; y < ny; y++) {
                vst1q_f32(j->sr + (size_t)y * nxh + p, vld1q_f32(or_ + y * 4u));
                vst1q_f32(j->si + (size_t)y * nxh + p, vld1q_f32(oi + y * 4u));
            }
        }
        for (; p < hi; p++) {
            for (uint32_t y = 0u; y < ny; y++) {
                ar[y] = j->sr[(size_t)y * nxh + p];
                ai[y] = j->si[(size_t)y * nxh + p];
            }
            int par = fft_c2c_1x(ar, ai, br, bi, ny, inv);
            const float *or_ = par ? br : ar;
            const float *oi = par ? bi : ai;
            for (uint32_t y = 0u; y < ny; y++) {
                j->sr[(size_t)y * nxh + p] = or_[y];
                j->si[(size_t)y * nxh + p] = oi[y];
            }
        }
    } else {
        const uint32_t lo =
            ((uint32_t)(((uint64_t)ny * tid) / j->parts) & ~3u);
        const uint32_t hi =
            (tid + 1u == j->parts)
                ? ny
                : ((uint32_t)(((uint64_t)ny * (tid + 1u)) / j->parts) & ~3u);
        float *row_xr = ws;
        float *row_xi = row_xr + 4u * nxh;
        float *fws = row_xi + 4u * nxh;
        for (uint32_t y = lo; y < hi; y += 4u) {
            for (uint32_t k = 0u; k < nxh; k++) {
                float *pr = row_xr + k * 4u;
                float *pi = row_xi + k * 4u;
                pr[0] = j->sr[(size_t)(y + 0u) * nxh + k];
                pi[0] = j->si[(size_t)(y + 0u) * nxh + k];
                pr[1] = j->sr[(size_t)(y + 1u) * nxh + k];
                pi[1] = j->si[(size_t)(y + 1u) * nxh + k];
                pr[2] = j->sr[(size_t)(y + 2u) * nxh + k];
                pi[2] = j->si[(size_t)(y + 2u) * nxh + k];
                pr[3] = j->sr[(size_t)(y + 3u) * nxh + k];
                pi[3] = j->si[(size_t)(y + 3u) * nxh + k];
            }
            c2r_4x_neon(row_xr, row_xi, j->real_out + (size_t)(y + 0u) * nx,
                        j->real_out + (size_t)(y + 1u) * nx,
                        j->real_out + (size_t)(y + 2u) * nx,
                        j->real_out + (size_t)(y + 3u) * nx, nx, j->scale, fws);
        }
    }
}

static void run_r2c_2d(const float *in, float *sr, float *si, uint32_t ny,
                       uint32_t nx, uint32_t parts, float *ws, size_t ws_stride)
{
    fft2d_r_job j = {in, NULL, sr, si, ny, nx, parts, 1.0f, ws, ws_stride, 0};
    if (parts == 1u) fft2d_r_worker(&j, 0u);
    else bm_sme_pool_run(fft2d_r_worker, &j, parts);
    j.mode = 1;
    if (parts == 1u) fft2d_r_worker(&j, 0u);
    else bm_sme_pool_run(fft2d_r_worker, &j, parts);
}

static void run_c2r_2d(float *sr, float *si, float *out, uint32_t ny,
                       uint32_t nx, float scale, uint32_t parts, float *ws,
                       size_t ws_stride)
{
    fft2d_r_job j = {NULL, out, sr, si, ny, nx, parts, scale, ws, ws_stride, 2};
    if (parts == 1u) fft2d_r_worker(&j, 0u);
    else bm_sme_pool_run(fft2d_r_worker, &j, parts);
    j.mode = 3;
    if (parts == 1u) fft2d_r_worker(&j, 0u);
    else bm_sme_pool_run(fft2d_r_worker, &j, parts);
}

typedef struct ns2d_nl_prep_job {
    const float *wr, *wi;
    float *uxr, *uxi, *uyr, *uyi, *wxr, *wxi, *wyr, *wyi;
    uint32_t ny, nx, nxh, parts;
    float dkx, dky;
} ns2d_nl_prep_job;

static void ns2d_nl_prep_worker(void *arg, uint32_t tid)
{
    ns2d_nl_prep_job *j = (ns2d_nl_prep_job *)arg;
    const uint32_t ny = j->ny, nx = j->nx, nxh = j->nxh;
    const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / j->parts);
    const uint32_t hi = (uint32_t)(((uint64_t)ny * (tid + 1u)) / j->parts);
    for (uint32_t q = lo; q < hi; q++) {
        int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
        const int y_ok = ((uint32_t)abs(qi) * 3u < ny);
        const float ky = (q == ny / 2u) ? 0.0f : (j->dky * (float)qi);
        const float ky2 = ky * ky;
        const size_t base = (size_t)q * nxh;
        for (uint32_t p = 0u; p < nxh; p++) {
            const size_t idx = base + p;
            if (!y_ok || p * 3u >= nx || (p == 0u && q == 0u)) {
                j->uxr[idx] = 0.0f; j->uxi[idx] = 0.0f;
                j->uyr[idx] = 0.0f; j->uyi[idx] = 0.0f;
                j->wxr[idx] = 0.0f; j->wxi[idx] = 0.0f;
                j->wyr[idx] = 0.0f; j->wyi[idx] = 0.0f;
                continue;
            }
            const float kx = (p == nx / 2u) ? 0.0f : (j->dkx * (float)p);
            const float inv_k2 = 1.0f / (kx * kx + ky2);
            const float wr = j->wr[idx], wi = j->wi[idx];
            const float pr = wr * inv_k2, pi = wi * inv_k2;
            // u_x = i * ky * psi = (-ky * pi, ky * pr)
            j->uxr[idx] = -ky * pi;
            j->uxi[idx] = ky * pr;
            // u_y = -i * kx * psi = (kx * pi, -kx * pr)
            j->uyr[idx] = kx * pi;
            j->uyi[idx] = -kx * pr;
            // w_x = i * kx * w = (-kx * wi, kx * wr)
            j->wxr[idx] = -kx * wi;
            j->wxi[idx] = kx * wr;
            // w_y = i * ky * w = (-ky * wi, ky * wr)
            j->wyr[idx] = -ky * wi;
            j->wyi[idx] = ky * wr;
        }
    }
}

typedef struct ns2d_adv_job {
    const float *ux, *uy, *wx, *wy;
    float *nl;
    size_t n;
    uint32_t parts;
} ns2d_adv_job;

static void ns2d_adv_worker(void *arg, uint32_t tid)
{
    ns2d_adv_job *j = (ns2d_adv_job *)arg;
    const size_t lo = ((uint64_t)j->n * tid) / j->parts;
    const size_t hi = ((uint64_t)j->n * (tid + 1u)) / j->parts;
    size_t i = lo;
    for (; i + 4u <= hi; i += 4u) {
        float32x4_t a = vmulq_f32(vld1q_f32(j->ux + i), vld1q_f32(j->wx + i));
        a = vfmaq_f32(a, vld1q_f32(j->uy + i), vld1q_f32(j->wy + i));
        vst1q_f32(j->nl + i, vnegq_f32(a));
    }
    for (; i < hi; i++) {
        j->nl[i] = -fmaf(j->ux[i], j->wx[i], j->uy[i] * j->wy[i]);
    }
}

static void ns2d_eval_nl(const float *wr, const float *wi, float *nl_r,
                         float *nl_i, float *uxr, float *uxi, float *uyr,
                         float *uyi, float *wxr, float *wxi, float *wyr,
                         float *wyi, float *p_ux, float *p_uy, float *p_wx,
                         float *p_wy, float *p_nl, uint32_t ny, uint32_t nx,
                         float dkx, float dky, uint32_t parts, float *ws,
                         size_t ws_stride)
{
    const uint32_t nxh = nx / 2u + 1u;
    const float inv_n = 1.0f / (float)((double)nx * (double)ny);
    ns2d_nl_prep_job pj = {wr,  wi,  uxr, uxi, uyr, uyi, wxr,   wxi,
                           wyr, wyi, ny,  nx,  nxh, parts, dkx, dky};
    if (parts == 1u) ns2d_nl_prep_worker(&pj, 0u);
    else bm_sme_pool_run(ns2d_nl_prep_worker, &pj, parts);

    run_c2r_2d(uxr, uxi, p_ux, ny, nx, inv_n, parts, ws, ws_stride);
    run_c2r_2d(uyr, uyi, p_uy, ny, nx, inv_n, parts, ws, ws_stride);
    run_c2r_2d(wxr, wxi, p_wx, ny, nx, inv_n, parts, ws, ws_stride);
    run_c2r_2d(wyr, wyi, p_wy, ny, nx, inv_n, parts, ws, ws_stride);

    ns2d_adv_job aj = {p_ux, p_uy, p_wx, p_wy, p_nl, (size_t)ny * nx, parts};
    if (parts == 1u) ns2d_adv_worker(&aj, 0u);
    else bm_sme_pool_run(ns2d_adv_worker, &aj, parts);

    run_r2c_2d(p_nl, nl_r, nl_i, ny, nx, parts, ws, ws_stride);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_spectral_ns2d_range_f32(const bm_spectral_ns2d_desc *desc,
                               const float *omega_in, float *omega_out,
                               float *ux_out, float *uy_out, uint32_t b_start,
                               uint32_t b_end, double *ke_sum_out,
                               double *ens_sum_out, double *max_abs_out,
                               uint32_t threads)
{
    ensure_twiddles();
    const uint32_t count = b_end - b_start;
    if (count == 0u) {
        if (ke_sum_out) *ke_sum_out = 0.0;
        if (ens_sum_out) *ens_sum_out = 0.0;
        if (max_abs_out) *max_abs_out = 0.0;
        return BM_OK;
    }

    const uint32_t ny = desc->ny, nx = desc->nx;
    const uint32_t nxh = nx / 2u + 1u;
    const size_t hw = (size_t)ny * nx;
    const size_t spec_sz = (size_t)ny * nxh;
    const uint32_t parts = resolve_threads(threads, ny, 4u);
    const uint32_t max_dim = (nx > ny) ? nx : ny;
    const size_t ws_stride =
        (size_t)16u * max_dim + (size_t)8u * nxh + 32u;

    // 16 complex half-spectrum planes + 5 real planes + E1/E2 + dealias + worker ws
    const size_t tot_f =
        16u * spec_sz + 5u * hw + 2u * spec_sz + (size_t)parts * ws_stride + 64u;
    int slot = -1;
    float *mem =
        (float *)spectral_scratch_borrow(tot_f * sizeof(float), &slot);
    if (mem == NULL) return BM_ERR_MEMORY;

    float *cur = mem;
    float *w_r = cur; cur += spec_sz;
    float *w_i = cur; cur += spec_sz;
    float *st_r = cur; cur += spec_sz;
    float *st_i = cur; cur += spec_sz;
    float *acc_r = cur; cur += spec_sz;
    float *acc_i = cur; cur += spec_sz;
    float *nl_r = cur; cur += spec_sz;
    float *nl_i = cur; cur += spec_sz;
    float *uxr = cur; cur += spec_sz;
    float *uxi = cur; cur += spec_sz;
    float *uyr = cur; cur += spec_sz;
    float *uyi = cur; cur += spec_sz;
    float *wxr = cur; cur += spec_sz;
    float *wxi = cur; cur += spec_sz;
    float *wyr = cur; cur += spec_sz;
    float *wyi = cur; cur += spec_sz;
    float *e1_buf = cur; cur += spec_sz;
    float *e2_buf = cur; cur += spec_sz;
    float *p_ux = cur; cur += hw;
    float *p_uy = cur; cur += hw;
    float *p_wx = cur; cur += hw;
    float *p_wy = cur; cur += hw;
    float *p_nl = cur; cur += hw;
    float *fft_ws = cur;

    const float dkx = (float)(SPECTRAL_TWO_PI / (double)desc->lx);
    const float dky = (float)(SPECTRAL_TWO_PI / (double)desc->ly);
    const double dkx_d = SPECTRAL_TWO_PI / (double)desc->lx;
    const double dky_d = SPECTRAL_TWO_PI / (double)desc->ly;
    const double nu_dt = (double)desc->nu * (double)desc->dt;

    // Precompute E1 = exp(-0.5 * nu * k^2 * dt) and E2 = exp(-nu * k^2 * dt)
    for (uint32_t q = 0u; q < ny; q++) {
        int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
        double ky = dky_d * (double)qi;
        double ky2 = ky * ky;
        for (uint32_t p = 0u; p < nxh; p++) {
            double kx = dkx_d * (double)p;
            double k2 = kx * kx + ky2;
            e1_buf[(size_t)q * nxh + p] = (float)exp(-0.5 * nu_dt * k2);
            e2_buf[(size_t)q * nxh + p] = (float)exp(-nu_dt * k2);
        }
    }

    const float dt = desc->dt;
    const float inv_n = 1.0f / (float)((double)nx * (double)ny);
    double ke_sum = 0.0, ens_sum = 0.0, max_abs = 0.0;

    for (uint32_t b = b_start; b < b_end; b++) {
        const float *in_b = omega_in + (size_t)b * hw;
        float *out_b = omega_out + (size_t)b * hw;
        if (!check_finite_f32_slice(in_b, hw)) {
            spectral_scratch_release(slot, mem);
            return BM_ERR_NONFINITE;
        }

        run_r2c_2d(in_b, w_r, w_i, ny, nx, parts, fft_ws, ws_stride);

        for (uint32_t s = 0u; s < desc->n_steps; s++) {
            // Stage 1: k1 = dt * N(w)
            ns2d_eval_nl(w_r, w_i, nl_r, nl_i, uxr, uxi, uyr, uyi, wxr, wxi,
                         wyr, wyi, p_ux, p_uy, p_wx, p_wy, p_nl, ny, nx, dkx,
                         dky, parts, fft_ws, ws_stride);
            for (uint32_t q = 0u; q < ny; q++) {
                int32_t qi =
                    (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
                const int y_ok = ((uint32_t)abs(qi) * 3u < ny);
                const size_t base = (size_t)q * nxh;
                for (uint32_t p = 0u; p < nxh; p++) {
                    const size_t idx = base + p;
                    const float dm = (y_ok && p * 3u < nx) ? dt : 0.0f;
                    const float k1r = nl_r[idx] * dm, k1i = nl_i[idx] * dm;
                    const float e1 = e1_buf[idx], e2 = e2_buf[idx];
                    acc_r[idx] = e2 * (w_r[idx] + (1.0f / 6.0f) * k1r);
                    acc_i[idx] = e2 * (w_i[idx] + (1.0f / 6.0f) * k1i);
                    st_r[idx] = e1 * (w_r[idx] + 0.5f * k1r);
                    st_i[idx] = e1 * (w_i[idx] + 0.5f * k1i);
                }
            }

            // Stage 2: k2 = dt * N(st)
            ns2d_eval_nl(st_r, st_i, nl_r, nl_i, uxr, uxi, uyr, uyi, wxr, wxi,
                         wyr, wyi, p_ux, p_uy, p_wx, p_wy, p_nl, ny, nx, dkx,
                         dky, parts, fft_ws, ws_stride);
            for (uint32_t q = 0u; q < ny; q++) {
                int32_t qi =
                    (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
                const int y_ok = ((uint32_t)abs(qi) * 3u < ny);
                const size_t base = (size_t)q * nxh;
                for (uint32_t p = 0u; p < nxh; p++) {
                    const size_t idx = base + p;
                    const float dm = (y_ok && p * 3u < nx) ? dt : 0.0f;
                    const float k2r = nl_r[idx] * dm, k2i = nl_i[idx] * dm;
                    const float e1 = e1_buf[idx];
                    acc_r[idx] += (1.0f / 3.0f) * e1 * k2r;
                    acc_i[idx] += (1.0f / 3.0f) * e1 * k2i;
                    st_r[idx] = e1 * w_r[idx] + 0.5f * k2r;
                    st_i[idx] = e1 * w_i[idx] + 0.5f * k2i;
                }
            }

            // Stage 3: k3 = dt * N(st)
            ns2d_eval_nl(st_r, st_i, nl_r, nl_i, uxr, uxi, uyr, uyi, wxr, wxi,
                         wyr, wyi, p_ux, p_uy, p_wx, p_wy, p_nl, ny, nx, dkx,
                         dky, parts, fft_ws, ws_stride);
            for (uint32_t q = 0u; q < ny; q++) {
                int32_t qi =
                    (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
                const int y_ok = ((uint32_t)abs(qi) * 3u < ny);
                const size_t base = (size_t)q * nxh;
                for (uint32_t p = 0u; p < nxh; p++) {
                    const size_t idx = base + p;
                    const float dm = (y_ok && p * 3u < nx) ? dt : 0.0f;
                    const float k3r = nl_r[idx] * dm, k3i = nl_i[idx] * dm;
                    const float e1 = e1_buf[idx], e2 = e2_buf[idx];
                    acc_r[idx] += (1.0f / 3.0f) * e1 * k3r;
                    acc_i[idx] += (1.0f / 3.0f) * e1 * k3i;
                    st_r[idx] = e2 * w_r[idx] + e1 * k3r;
                    st_i[idx] = e2 * w_i[idx] + e1 * k3i;
                }
            }

            // Stage 4: k4 = dt * N(st)
            ns2d_eval_nl(st_r, st_i, nl_r, nl_i, uxr, uxi, uyr, uyi, wxr, wxi,
                         wyr, wyi, p_ux, p_uy, p_wx, p_wy, p_nl, ny, nx, dkx,
                         dky, parts, fft_ws, ws_stride);
            for (uint32_t q = 0u; q < ny; q++) {
                int32_t qi =
                    (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
                const int y_ok = ((uint32_t)abs(qi) * 3u < ny);
                const size_t base = (size_t)q * nxh;
                for (uint32_t p = 0u; p < nxh; p++) {
                    const size_t idx = base + p;
                    const float dm = (y_ok && p * 3u < nx) ? dt : 0.0f;
                    w_r[idx] = acc_r[idx] + (1.0f / 6.0f) * nl_r[idx] * dm;
                    w_i[idx] = acc_i[idx] + (1.0f / 6.0f) * nl_i[idx] * dm;
                }
            }
        }

        // Exact Parseval kinetic energy from final vorticity spectrum (and
        // optional physical velocity output u = (dpsi/dy, -dpsi/dx))
        double ke_b = 0.0;
        const double inv_n2 = 1.0 / ((double)hw * (double)hw);
        for (uint32_t q = 0u; q < ny; q++) {
            int32_t qi =
                (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
            const double ky = (q == ny / 2u) ? 0.0 : (dky_d * (double)qi);
            const float kyf = (float)ky;
            const size_t base = (size_t)q * nxh;
            for (uint32_t p = 0u; p < nxh; p++) {
                const size_t idx = base + p;
                const double kx = (p == nx / 2u) ? 0.0 : (dkx_d * (double)p);
                const float kxf = (float)kx;
                const double k2 = kx * kx + ky * ky;
                const double wr = (double)w_r[idx], wi = (double)w_i[idx];
                if (!isfinite(wr) || !isfinite(wi)) {
                    spectral_scratch_release(slot, mem);
                    return BM_ERR_NONFINITE;
                }
                if (k2 > 0.0) {
                    const double mult = (p == 0u || p == nx / 2u) ? 1.0 : 2.0;
                    ke_b += mult * (wr * wr + wi * wi) / k2;
                }
                if (ux_out != NULL) {
                    if (k2 > 0.0) {
                        const float inv_k2 = (float)(1.0 / k2);
                        const float pr = w_r[idx] * inv_k2;
                        const float pi = w_i[idx] * inv_k2;
                        uxr[idx] = -kyf * pi;
                        uxi[idx] = kyf * pr;
                        uyr[idx] = kxf * pi;
                        uyi[idx] = -kxf * pr;
                    } else {
                        uxr[idx] = 0.0f; uxi[idx] = 0.0f;
                        uyr[idx] = 0.0f; uyi[idx] = 0.0f;
                    }
                }
            }
        }
        ke_sum += 0.5 * ke_b * inv_n2;

        if (ux_out != NULL) {
            run_c2r_2d(uxr, uxi, ux_out + (size_t)b * hw, ny, nx, inv_n, parts,
                       fft_ws, ws_stride);
            run_c2r_2d(uyr, uyi, uy_out + (size_t)b * hw, ny, nx, inv_n, parts,
                       fft_ws, ws_stride);
            if (!check_finite_f32_slice(ux_out + (size_t)b * hw, hw) ||
                !check_finite_f32_slice(uy_out + (size_t)b * hw, hw)) {
                spectral_scratch_release(slot, mem);
                return BM_ERR_NONFINITE;
            }
        }

        // Inverse transform final vorticity back to physical space
        memcpy(st_r, w_r, spec_sz * sizeof(float));
        memcpy(st_i, w_i, spec_sz * sizeof(float));
        run_c2r_2d(st_r, st_i, out_b, ny, nx, inv_n, parts, fft_ws, ws_stride);

        double w2_b = 0.0;
        for (size_t i = 0u; i < hw; i++) {
            float v = out_b[i];
            if (!isfinite(v)) {
                spectral_scratch_release(slot, mem);
                return BM_ERR_NONFINITE;
            }
            double dv = (double)v;
            double av = fabs(dv);
            if (av > max_abs) max_abs = av;
            w2_b += dv * dv;
        }
        ens_sum += 0.5 * w2_b / (double)hw;
    }

    spectral_scratch_release(slot, mem);
    if (!isfinite(ke_sum) || !isfinite(ens_sum) || !isfinite(max_abs)) {
        return BM_ERR_NONFINITE;
    }
    if (ke_sum_out) *ke_sum_out = ke_sum;
    if (ens_sum_out) *ens_sum_out = ens_sum;
    if (max_abs_out) *max_abs_out = max_abs;
    return BM_OK;
}

bm_status bm_cpu_spectral_ns2d_f32(const bm_spectral_ns2d_desc *desc,
                                   const float *omega_in, float *omega_out,
                                   float *ux_out, float *uy_out,
                                   const bm_spectral_params *params,
                                   bm_spectral_ns2d_info *info)
{
    bm_status st = bm_spectral_ns2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (omega_in == NULL || omega_out == NULL) return BM_ERR_ARG;
    if ((ux_out == NULL) != (uy_out == NULL)) return BM_ERR_ARG;

    const size_t bytes =
        (size_t)desc->batch * desc->ny * desc->nx * sizeof(float);
    if (ptr_ranges_overlap(omega_in, bytes, omega_out, bytes)) {
        return BM_ERR_ARG;
    }
    if (ux_out != NULL) {
        if (ptr_ranges_overlap(omega_in, bytes, ux_out, bytes) ||
            ptr_ranges_overlap(omega_in, bytes, uy_out, bytes) ||
            ptr_ranges_overlap(omega_out, bytes, ux_out, bytes) ||
            ptr_ranges_overlap(omega_out, bytes, uy_out, bytes) ||
            ptr_ranges_overlap(ux_out, bytes, uy_out, bytes)) {
            return BM_ERR_ARG;
        }
    }

    const uint32_t threads = params ? params->threads : 0u;
    double ke_sum = 0.0, ens_sum = 0.0, max_abs = 0.0;
    st = bm_cpu_spectral_ns2d_range_f32(desc, omega_in, omega_out, ux_out,
                                        uy_out, 0u, desc->batch, &ke_sum,
                                        &ens_sum, &max_abs, threads);
    if (st == BM_OK && info != NULL) {
        info->kinetic_energy = ke_sum / (double)desc->batch;
        info->enstrophy = ens_sum / (double)desc->batch;
        info->max_abs_omega = max_abs;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4A: 2D Split-Step Fourier Nonlinear Schrodinger / Gross-Pitaevskii
// ---------------------------------------------------------------------------

typedef struct nls2d_pass_job {
    float *pr; // [ny * nx] split-complex working state
    float *pi;
    const float *pot; // optional [ny * nx]
    const float *kin_r; // [ny * nx] cos(-0.5*k^2*dt)
    const float *kin_i; // [ny * nx] sin(-0.5*k^2*dt)
    uint32_t ny, nx, parts;
    float dt_nl; // -0.5*dt (half) or -dt (full)
    float g;
    float inv_n;
    int pass; // 0 = nl + row_fwd, 1 = col_fwd + kinetic + col_inv, 2 = row_inv + nl + row_fwd, 3 = row_inv + half_nl
    float *ws_base;
    size_t ws_stride;
} nls2d_pass_job;

static inline void apply_nl_row(float *rr, float *ri, const float *pot_row,
                                uint32_t nx, float dt_nl, float g)
{
    for (uint32_t x = 0u; x < nx; x++) {
        float a = rr[x], b = ri[x];
        float v = (pot_row != NULL) ? pot_row[x] : 0.0f;
        float theta = dt_nl * fmaf(g, fmaf(a, a, b * b), v);
        float c = cosf(theta), s = sinf(theta);
        rr[x] = fmaf(a, c, -b * s);
        ri[x] = fmaf(a, s, b * c);
    }
}

static void nls2d_pass_worker(void *arg, uint32_t tid)
{
    nls2d_pass_job *j = (nls2d_pass_job *)arg;
    const uint32_t ny = j->ny, nx = j->nx;
    float *ws = j->ws_base + (size_t)tid * j->ws_stride;

    if (j->pass == 0 || j->pass == 2 || j->pass == 3) {
        const uint32_t lo = ((uint32_t)(((uint64_t)ny * tid) / j->parts) & ~3u);
        const uint32_t hi =
            (tid + 1u == j->parts)
                ? ny
                : ((uint32_t)(((uint64_t)ny * (tid + 1u)) / j->parts) & ~3u);
        float *ar = ws;
        float *ai = ar + 4u * nx;
        float *br = ai + 4u * nx;
        float *bi = br + 4u * nx;

        for (uint32_t y = lo; y < hi; y += 4u) {
            if (j->pass == 0) {
                for (uint32_t c = 0u; c < 4u; c++) {
                    const uint32_t row = y + c;
                    apply_nl_row(j->pr + (size_t)row * nx,
                                 j->pi + (size_t)row * nx,
                                 j->pot ? (j->pot + (size_t)row * nx) : NULL,
                                 nx, j->dt_nl, j->g);
                }
                for (uint32_t x = 0u; x < nx; x++) {
                    float *dr = ar + x * 4u, *di = ai + x * 4u;
                    for (uint32_t c = 0u; c < 4u; c++) {
                        dr[c] = j->pr[(size_t)(y + c) * nx + x];
                        di[c] = j->pi[(size_t)(y + c) * nx + x];
                    }
                }
                int par = fft_c2c_4x_neon(ar, ai, br, bi, nx, 0);
                const float *or_ = par ? br : ar, *oi = par ? bi : ai;
                for (uint32_t x = 0u; x < nx; x++) {
                    const float *sr = or_ + x * 4u, *si = oi + x * 4u;
                    for (uint32_t c = 0u; c < 4u; c++) {
                        j->pr[(size_t)(y + c) * nx + x] = sr[c];
                        j->pi[(size_t)(y + c) * nx + x] = si[c];
                    }
                }
            } else {
                // Inverse row FFT
                for (uint32_t x = 0u; x < nx; x++) {
                    float *dr = ar + x * 4u, *di = ai + x * 4u;
                    for (uint32_t c = 0u; c < 4u; c++) {
                        dr[c] = j->pr[(size_t)(y + c) * nx + x];
                        di[c] = j->pi[(size_t)(y + c) * nx + x];
                    }
                }
                int par = fft_c2c_4x_neon(ar, ai, br, bi, nx, 1);
                float *sr = par ? br : ar, *si = par ? bi : ai;
                float *dr = par ? ar : br, *di = par ? ai : bi;
                const float inv_n = j->inv_n;
                for (uint32_t x = 0u; x < nx; x++) {
                    float *pr4 = sr + x * 4u, *pi4 = si + x * 4u;
                    for (uint32_t c = 0u; c < 4u; c++) {
                        float a = pr4[c] * inv_n, b = pi4[c] * inv_n;
                        float v =
                            j->pot ? j->pot[(size_t)(y + c) * nx + x] : 0.0f;
                        float theta =
                            j->dt_nl * fmaf(j->g, fmaf(a, a, b * b), v);
                        float cs = cosf(theta), sn = sinf(theta);
                        pr4[c] = fmaf(a, cs, -b * sn);
                        pi4[c] = fmaf(a, sn, b * cs);
                    }
                }
                if (j->pass == 2) {
                    int par2 = fft_c2c_4x_neon(sr, si, dr, di, nx, 0);
                    const float *or_ = par2 ? dr : sr, *oi = par2 ? di : si;
                    for (uint32_t x = 0u; x < nx; x++) {
                        const float *fr4 = or_ + x * 4u, *fi4 = oi + x * 4u;
                        for (uint32_t c = 0u; c < 4u; c++) {
                            j->pr[(size_t)(y + c) * nx + x] = fr4[c];
                            j->pi[(size_t)(y + c) * nx + x] = fi4[c];
                        }
                    }
                } else {
                    for (uint32_t x = 0u; x < nx; x++) {
                        const float *fr4 = sr + x * 4u, *fi4 = si + x * 4u;
                        for (uint32_t c = 0u; c < 4u; c++) {
                            j->pr[(size_t)(y + c) * nx + x] = fr4[c];
                            j->pi[(size_t)(y + c) * nx + x] = fi4[c];
                        }
                    }
                }
            }
        }
    } else {
        // pass == 1: col_fwd + kinetic phase + col_inv (4 columns at a time)
        const uint32_t lo = ((uint32_t)(((uint64_t)nx * tid) / j->parts) & ~3u);
        const uint32_t hi =
            (tid + 1u == j->parts)
                ? nx
                : ((uint32_t)(((uint64_t)nx * (tid + 1u)) / j->parts) & ~3u);
        float *ar = ws;
        float *ai = ar + 4u * ny;
        float *br = ai + 4u * ny;
        float *bi = br + 4u * ny;

        for (uint32_t x = lo; x < hi; x += 4u) {
            for (uint32_t y = 0u; y < ny; y++) {
                vst1q_f32(ar + y * 4u, vld1q_f32(j->pr + (size_t)y * nx + x));
                vst1q_f32(ai + y * 4u, vld1q_f32(j->pi + (size_t)y * nx + x));
            }
            int par = fft_c2c_4x_neon(ar, ai, br, bi, ny, 0);
            float *sr = par ? br : ar, *si = par ? bi : ai;
            float *dr = par ? ar : br, *di = par ? ai : bi;
            for (uint32_t q = 0u; q < ny; q++) {
                float32x4_t xr = vld1q_f32(sr + q * 4u);
                float32x4_t xi = vld1q_f32(si + q * 4u);
                float32x4_t kr = vld1q_f32(j->kin_r + (size_t)q * nx + x);
                float32x4_t ki = vld1q_f32(j->kin_i + (size_t)q * nx + x);
                vst1q_f32(sr + q * 4u, vfmsq_f32(vmulq_f32(xr, kr), xi, ki));
                vst1q_f32(si + q * 4u, vfmaq_f32(vmulq_f32(xr, ki), xi, kr));
            }
            int par2 = fft_c2c_4x_neon(sr, si, dr, di, ny, 1);
            const float *or_ = par2 ? dr : sr, *oi = par2 ? di : si;
            for (uint32_t y = 0u; y < ny; y++) {
                vst1q_f32(j->pr + (size_t)y * nx + x, vld1q_f32(or_ + y * 4u));
                vst1q_f32(j->pi + (size_t)y * nx + x, vld1q_f32(oi + y * 4u));
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_spectral_nls2d_range_f32(const bm_spectral_nls2d_desc *desc,
                                const float *psi_in, const float *potential,
                                float *psi_out, uint32_t b_start,
                                uint32_t b_end, double *mass_sum_out,
                                double *max_abs_out, uint32_t threads)
{
    ensure_twiddles();
    const uint32_t count = b_end - b_start;
    if (count == 0u) {
        if (mass_sum_out) *mass_sum_out = 0.0;
        if (max_abs_out) *max_abs_out = 0.0;
        return BM_OK;
    }

    const uint32_t ny = desc->ny, nx = desc->nx;
    const size_t hw = (size_t)ny * nx;
    if (potential != NULL && !check_finite_f32_slice(potential, hw)) {
        return BM_ERR_NONFINITE;
    }

    const uint32_t min_dim = (nx < ny) ? nx : ny;
    const uint32_t max_dim = (nx > ny) ? nx : ny;
    const uint32_t parts = resolve_threads(threads, min_dim, 4u);
    const size_t ws_stride = (size_t)16u * max_dim + 32u;
    const size_t tot_f = 4u * hw + (size_t)parts * ws_stride + 64u;

    int slot = -1;
    float *mem =
        (float *)spectral_scratch_borrow(tot_f * sizeof(float), &slot);
    if (mem == NULL) return BM_ERR_MEMORY;

    float *pr = mem;
    float *pi = pr + hw;
    float *kin_r = pi + hw;
    float *kin_i = kin_r + hw;
    float *ws = kin_i + hw;

    const double dkx = SPECTRAL_TWO_PI / (double)desc->lx;
    const double dky = SPECTRAL_TWO_PI / (double)desc->ly;
    const double half_dt = 0.5 * (double)desc->dt;
    for (uint32_t q = 0u; q < ny; q++) {
        int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
        double ky = dky * (double)qi;
        double ky2 = ky * ky;
        for (uint32_t p = 0u; p < nx; p++) {
            int32_t pi_i =
                (p <= nx / 2u) ? (int32_t)p : (int32_t)p - (int32_t)nx;
            double kx = dkx * (double)pi_i;
            double ang = -half_dt * (kx * kx + ky2);
            kin_r[(size_t)q * nx + p] = (float)cos(ang);
            kin_i[(size_t)q * nx + p] = (float)sin(ang);
        }
    }

    const float inv_n = 1.0f / (float)((double)nx * (double)ny);
    const double darea =
        ((double)desc->lx / (double)nx) * ((double)desc->ly / (double)ny);
    double mass_sum = 0.0, max_abs = 0.0;

    for (uint32_t b = b_start; b < b_end; b++) {
        const float *in_b = psi_in + (size_t)b * hw * 2u;
        float *out_b = psi_out + (size_t)b * hw * 2u;
        if (!check_finite_f32_slice(in_b, hw * 2u)) {
            spectral_scratch_release(slot, mem);
            return BM_ERR_NONFINITE;
        }
        for (size_t i = 0u; i < hw; i++) {
            pr[i] = in_b[2u * i];
            pi[i] = in_b[2u * i + 1u];
        }

        nls2d_pass_job job = {pr,
                              pi,
                              potential,
                              kin_r,
                              kin_i,
                              ny,
                              nx,
                              parts,
                              -0.5f * desc->dt,
                              desc->g,
                              inv_n,
                              0,
                              ws,
                              ws_stride};
        // Leading half-step nonlinear + forward row FFT
        if (parts == 1u) nls2d_pass_worker(&job, 0u);
        else bm_sme_pool_run(nls2d_pass_worker, &job, parts);

        for (uint32_t s = 0u; s < desc->n_steps; s++) {
            job.pass = 1;
            if (parts == 1u) nls2d_pass_worker(&job, 0u);
            else bm_sme_pool_run(nls2d_pass_worker, &job, parts);

            if (s + 1u < desc->n_steps) {
                job.pass = 2;
                job.dt_nl = -desc->dt;
            } else {
                job.pass = 3;
                job.dt_nl = -0.5f * desc->dt;
            }
            if (parts == 1u) nls2d_pass_worker(&job, 0u);
            else bm_sme_pool_run(nls2d_pass_worker, &job, parts);
        }

        double m2 = 0.0;
        for (size_t i = 0u; i < hw; i++) {
            float a = pr[i], c = pi[i];
            if (!isfinite(a) || !isfinite(c)) {
                spectral_scratch_release(slot, mem);
                return BM_ERR_NONFINITE;
            }
            out_b[2u * i] = a;
            out_b[2u * i + 1u] = c;
            double da = (double)a, dc = (double)c;
            double mag = hypot(da, dc);
            if (mag > max_abs) max_abs = mag;
            m2 += da * da + dc * dc;
        }
        mass_sum += m2 * darea;
    }

    spectral_scratch_release(slot, mem);
    if (!isfinite(mass_sum) || !isfinite(max_abs)) return BM_ERR_NONFINITE;
    if (mass_sum_out) *mass_sum_out = mass_sum;
    if (max_abs_out) *max_abs_out = max_abs;
    return BM_OK;
}

bm_status bm_cpu_spectral_nls2d_f32(const bm_spectral_nls2d_desc *desc,
                                    const float *psi_in, const float *potential,
                                    float *psi_out,
                                    const bm_spectral_params *params,
                                    bm_spectral_nls2d_info *info)
{
    bm_status st = bm_spectral_nls2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (psi_in == NULL || psi_out == NULL) return BM_ERR_ARG;

    const size_t hw = (size_t)desc->ny * desc->nx;
    const size_t psi_bytes = (size_t)desc->batch * hw * 2u * sizeof(float);
    const size_t pot_bytes = hw * sizeof(float);
    if (ptr_ranges_overlap(psi_in, psi_bytes, psi_out, psi_bytes)) {
        return BM_ERR_ARG;
    }
    if (potential != NULL &&
        ptr_ranges_overlap(potential, pot_bytes, psi_out, psi_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t threads = params ? params->threads : 0u;
    double mass_sum = 0.0, max_abs = 0.0;
    st = bm_cpu_spectral_nls2d_range_f32(desc, psi_in, potential, psi_out, 0u,
                                         desc->batch, &mass_sum, &max_abs,
                                         threads);
    if (st == BM_OK && info != NULL) {
        info->mass_l2 = mass_sum / (double)desc->batch;
        info->max_abs = max_abs;
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4B: Batched 1D Kuramoto-Sivashinsky ETDRK4 (Kassam-Trefethen)
// ---------------------------------------------------------------------------

typedef struct ks1d_job {
    const bm_spectral_ks1d_desc *desc;
    const spectral_ks_w *weights;
    const float *u_in;
    float *u_out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    float *ws_base;
    size_t ws_stride_f;
    double mass_sum[BM_SME_MAX_THREADS];
    double l2_sq[BM_SME_MAX_THREADS];
    double max_abs[BM_SME_MAX_THREADS];
    _Atomic int err;
} ks1d_job;

static inline void ks1d_nl_1x(const float *sr, const float *si, float *nr,
                              float *ni, float *phys, const spectral_ks_w *w,
                              uint32_t n, float inv_n, float *fft_ws)
{
    const uint32_t nh = n / 2u + 1u;
    c2r_1x(sr, si, phys, n, inv_n, fft_ws);
    for (uint32_t i = 0u; i < n; i++) phys[i] = phys[i] * phys[i];
    r2c_1x(phys, nr, ni, n, fft_ws);
    for (uint32_t k = 0u; k < nh; k++) {
        // N_k = i * (-0.5 * k) * (u^2)_hat_k = (+0.5*k * im, -0.5*k * re)
        float f = w[k].neg_half_k * w[k].dealias;
        float a = nr[k], b = ni[k];
        nr[k] = -f * b;
        ni[k] = f * a;
    }
}

static inline void ks1d_nl_4x(const float *sr, const float *si, float *nr,
                              float *ni, float *phys4, const spectral_ks_w *w,
                              uint32_t n, float inv_n, float *fft_ws)
{
    const uint32_t nh = n / 2u + 1u;
    float *p0 = phys4 + 0u * n;
    float *p1 = phys4 + 1u * n;
    float *p2 = phys4 + 2u * n;
    float *p3 = phys4 + 3u * n;
    c2r_4x_neon(sr, si, p0, p1, p2, p3, n, inv_n, fft_ws);
    const size_t n4 = (size_t)4u * n;
    for (size_t i = 0u; i < n4; i += 4u) {
        float32x4_t v = vld1q_f32(p0 + i);
        vst1q_f32(p0 + i, vmulq_f32(v, v));
    }
    r2c_4x_neon(p0, p1, p2, p3, nr, ni, n, fft_ws);
    for (uint32_t k = 0u; k < nh; k++) {
        float f = w[k].neg_half_k * w[k].dealias;
        float32x4_t a = vld1q_f32(nr + k * 4u);
        float32x4_t b = vld1q_f32(ni + k * 4u);
        vst1q_f32(nr + k * 4u, vmulq_n_f32(b, -f));
        vst1q_f32(ni + k * 4u, vmulq_n_f32(a, f));
    }
}

static void ks1d_worker(void *arg, uint32_t tid)
{
    ks1d_job *job = (ks1d_job *)arg;
    const bm_spectral_ks1d_desc *d = job->desc;
    const uint32_t n = d->n;
    const uint32_t nh = n / 2u + 1u;
    const uint32_t total = job->b_end - job->b_start;
    const uint32_t lo =
        job->b_start + (uint32_t)(((uint64_t)total * tid) / job->parts);
    const uint32_t hi =
        job->b_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / job->parts);
    if (lo >= hi) return;

    float *ws = job->ws_base + (size_t)tid * job->ws_stride_f;
    // 4-wide AoSoA4 buffers: vr, vi, ar, ai, br, bi, nvr, nvi, nar, nai,
    // nbr, nbi, ncr, nci (14 * 4 * nh) + phys4 (4 * n) + fft_ws (8 * n)
    float *cur = ws;
    float *vr = cur; cur += 4u * nh;
    float *vi = cur; cur += 4u * nh;
    float *ar = cur; cur += 4u * nh;
    float *ai = cur; cur += 4u * nh;
    float *sr = cur; cur += 4u * nh;
    float *si = cur; cur += 4u * nh;
    float *nvr = cur; cur += 4u * nh;
    float *nvi = cur; cur += 4u * nh;
    float *nar = cur; cur += 4u * nh;
    float *nai = cur; cur += 4u * nh;
    float *nbr = cur; cur += 4u * nh;
    float *nbi = cur; cur += 4u * nh;
    float *phys4 = cur; cur += 4u * n;
    float *fft_ws = cur;

    const spectral_ks_w *w = job->weights;
    const float inv_n = 1.0f / (float)n;
    const double dx = (double)d->lx / (double)n;
    double loc_mass = 0.0, loc_sq = 0.0, loc_max = 0.0;

    uint32_t b = lo;
    for (; b + 4u <= hi; b += 4u) {
        const float *u0 = job->u_in + (size_t)(b + 0u) * n;
        const float *u1 = job->u_in + (size_t)(b + 1u) * n;
        const float *u2 = job->u_in + (size_t)(b + 2u) * n;
        const float *u3 = job->u_in + (size_t)(b + 3u) * n;
        if (!check_finite_f32_slice(u0, (size_t)4u * n)) {
            atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                  memory_order_relaxed);
            return;
        }
        r2c_4x_neon(u0, u1, u2, u3, vr, vi, n, fft_ws);

        for (uint32_t step = 0u; step < d->n_steps; step++) {
            ks1d_nl_4x(vr, vi, nvr, nvi, phys4, w, n, inv_n, fft_ws);
            for (uint32_t k = 0u; k < nh; k++) {
                float e2 = w[k].E2, q = w[k].Q;
                vst1q_f32(ar + k * 4u,
                          vfmaq_n_f32(vmulq_n_f32(vld1q_f32(vr + k * 4u), e2),
                                      vld1q_f32(nvr + k * 4u), q));
                vst1q_f32(ai + k * 4u,
                          vfmaq_n_f32(vmulq_n_f32(vld1q_f32(vi + k * 4u), e2),
                                      vld1q_f32(nvi + k * 4u), q));
            }
            ks1d_nl_4x(ar, ai, nar, nai, phys4, w, n, inv_n, fft_ws);
            for (uint32_t k = 0u; k < nh; k++) {
                float e2 = w[k].E2, q = w[k].Q;
                vst1q_f32(sr + k * 4u,
                          vfmaq_n_f32(vmulq_n_f32(vld1q_f32(vr + k * 4u), e2),
                                      vld1q_f32(nar + k * 4u), q));
                vst1q_f32(si + k * 4u,
                          vfmaq_n_f32(vmulq_n_f32(vld1q_f32(vi + k * 4u), e2),
                                      vld1q_f32(nai + k * 4u), q));
            }
            ks1d_nl_4x(sr, si, nbr, nbi, phys4, w, n, inv_n, fft_ws);
            for (uint32_t k = 0u; k < nh; k++) {
                float e2 = w[k].E2, q = w[k].Q;
                float32x4_t tmr = vsubq_f32(
                    vmulq_n_f32(vld1q_f32(nbr + k * 4u), 2.0f),
                    vld1q_f32(nvr + k * 4u));
                float32x4_t tmi = vsubq_f32(
                    vmulq_n_f32(vld1q_f32(nbi + k * 4u), 2.0f),
                    vld1q_f32(nvi + k * 4u));
                vst1q_f32(sr + k * 4u,
                          vfmaq_n_f32(vmulq_n_f32(vld1q_f32(ar + k * 4u), e2),
                                      tmr, q));
                vst1q_f32(si + k * 4u,
                          vfmaq_n_f32(vmulq_n_f32(vld1q_f32(ai + k * 4u), e2),
                                      tmi, q));
            }
            // Reuse (ar, ai) for Nc
            ks1d_nl_4x(sr, si, ar, ai, phys4, w, n, inv_n, fft_ws);
            for (uint32_t k = 0u; k < nh; k++) {
                float E = w[k].E, f1 = w[k].f1, f22 = 2.0f * w[k].f2,
                      f3 = w[k].f3;
                float32x4_t r = vmulq_n_f32(vld1q_f32(vr + k * 4u), E);
                r = vfmaq_n_f32(r, vld1q_f32(nvr + k * 4u), f1);
                r = vfmaq_n_f32(r,
                                vaddq_f32(vld1q_f32(nar + k * 4u),
                                          vld1q_f32(nbr + k * 4u)),
                                f22);
                r = vfmaq_n_f32(r, vld1q_f32(ar + k * 4u), f3);
                vst1q_f32(vr + k * 4u, r);

                float32x4_t im = vmulq_n_f32(vld1q_f32(vi + k * 4u), E);
                im = vfmaq_n_f32(im, vld1q_f32(nvi + k * 4u), f1);
                im = vfmaq_n_f32(im,
                                 vaddq_f32(vld1q_f32(nai + k * 4u),
                                           vld1q_f32(nbi + k * 4u)),
                                 f22);
                im = vfmaq_n_f32(im, vld1q_f32(ai + k * 4u), f3);
                vst1q_f32(vi + k * 4u, im);
            }
        }

        float *o0 = job->u_out + (size_t)(b + 0u) * n;
        float *o1 = job->u_out + (size_t)(b + 1u) * n;
        float *o2 = job->u_out + (size_t)(b + 2u) * n;
        float *o3 = job->u_out + (size_t)(b + 3u) * n;
        c2r_4x_neon(vr, vi, o0, o1, o2, o3, n, inv_n, fft_ws);
        const size_t cnt = (size_t)4u * n;
        for (size_t i = 0u; i < cnt; i++) {
            float v = o0[i];
            if (!isfinite(v)) {
                atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                      memory_order_relaxed);
                return;
            }
            double dv = (double)v;
            double av = fabs(dv);
            if (av > loc_max) loc_max = av;
            loc_sq += dv * dv;
            loc_mass += dv * dx;
        }
    }

    for (; b < hi; b++) {
        const float *u0 = job->u_in + (size_t)b * n;
        float *o0 = job->u_out + (size_t)b * n;
        if (!check_finite_f32_slice(u0, n)) {
            atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                  memory_order_relaxed);
            return;
        }
        r2c_1x(u0, vr, vi, n, fft_ws);
        for (uint32_t step = 0u; step < d->n_steps; step++) {
            ks1d_nl_1x(vr, vi, nvr, nvi, phys4, w, n, inv_n, fft_ws);
            for (uint32_t k = 0u; k < nh; k++) {
                ar[k] = fmaf(w[k].E2, vr[k], w[k].Q * nvr[k]);
                ai[k] = fmaf(w[k].E2, vi[k], w[k].Q * nvi[k]);
            }
            ks1d_nl_1x(ar, ai, nar, nai, phys4, w, n, inv_n, fft_ws);
            for (uint32_t k = 0u; k < nh; k++) {
                sr[k] = fmaf(w[k].E2, vr[k], w[k].Q * nar[k]);
                si[k] = fmaf(w[k].E2, vi[k], w[k].Q * nai[k]);
            }
            ks1d_nl_1x(sr, si, nbr, nbi, phys4, w, n, inv_n, fft_ws);
            for (uint32_t k = 0u; k < nh; k++) {
                sr[k] = fmaf(w[k].E2, ar[k], w[k].Q * (2.0f * nbr[k] - nvr[k]));
                si[k] = fmaf(w[k].E2, ai[k], w[k].Q * (2.0f * nbi[k] - nvi[k]));
            }
            ks1d_nl_1x(sr, si, ar, ai, phys4, w, n, inv_n, fft_ws);
            for (uint32_t k = 0u; k < nh; k++) {
                float f22 = 2.0f * w[k].f2;
                vr[k] = fmaf(w[k].E, vr[k],
                             fmaf(w[k].f1, nvr[k],
                                  fmaf(f22, nar[k] + nbr[k], w[k].f3 * ar[k])));
                vi[k] = fmaf(w[k].E, vi[k],
                             fmaf(w[k].f1, nvi[k],
                                  fmaf(f22, nai[k] + nbi[k], w[k].f3 * ai[k])));
            }
        }
        c2r_1x(vr, vi, o0, n, inv_n, fft_ws);
        for (uint32_t i = 0u; i < n; i++) {
            float v = o0[i];
            if (!isfinite(v)) {
                atomic_store_explicit(&job->err, (int)BM_ERR_NONFINITE,
                                      memory_order_relaxed);
                return;
            }
            double dv = (double)v;
            double av = fabs(dv);
            if (av > loc_max) loc_max = av;
            loc_sq += dv * dv;
            loc_mass += dv * dx;
        }
    }

    job->mass_sum[tid] = loc_mass;
    job->l2_sq[tid] = loc_sq;
    job->max_abs[tid] = loc_max;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_spectral_ks1d_range_f32(const bm_spectral_ks1d_desc *desc,
                               const float *u_in, float *u_out,
                               uint32_t b_start, uint32_t b_end,
                               double *mass_sum_out, double *l2_sq_out,
                               double *max_abs_out, uint32_t threads)
{
    ensure_twiddles();
    const uint32_t count = b_end - b_start;
    if (count == 0u) {
        if (mass_sum_out) *mass_sum_out = 0.0;
        if (l2_sq_out) *l2_sq_out = 0.0;
        if (max_abs_out) *max_abs_out = 0.0;
        return BM_OK;
    }

    const uint32_t n = desc->n;
    const uint32_t nh = n / 2u + 1u;
    const uint32_t parts = resolve_threads(threads, count, 1u);
    const size_t ws_stride_f = (size_t)48u * nh + (size_t)12u * n + 64u;
    const size_t w_f = (size_t)nh * 8u;
    const size_t tot_f = w_f + (size_t)parts * ws_stride_f + 32u;

    int slot = -1;
    float *mem =
        (float *)spectral_scratch_borrow(tot_f * sizeof(float), &slot);
    if (mem == NULL) return BM_ERR_MEMORY;

    bm_spectral_ks1d_etdrk4_weights(n, desc->dt, desc->lx, desc->flags, mem);
    const spectral_ks_w *weights = (const spectral_ks_w *)mem;
    float *ws_base = mem + w_f;

    ks1d_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.weights = weights;
    job.u_in = u_in;
    job.u_out = u_out;
    job.b_start = b_start;
    job.b_end = b_end;
    job.parts = parts;
    job.ws_base = ws_base;
    job.ws_stride_f = ws_stride_f;
    atomic_init(&job.err, (int)BM_OK);

    if (parts == 1u) ks1d_worker(&job, 0u);
    else bm_sme_pool_run(ks1d_worker, &job, parts);

    spectral_scratch_release(slot, mem);

    bm_status st =
        (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
    if (st != BM_OK) return st;

    double tot_mass = 0.0, tot_sq = 0.0, tot_max = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        tot_mass += job.mass_sum[t];
        tot_sq += job.l2_sq[t];
        if (job.max_abs[t] > tot_max) tot_max = job.max_abs[t];
    }
    if (!isfinite(tot_mass) || !isfinite(tot_sq) || !isfinite(tot_max)) {
        return BM_ERR_NONFINITE;
    }
    if (mass_sum_out) *mass_sum_out = tot_mass;
    if (l2_sq_out) *l2_sq_out = tot_sq;
    if (max_abs_out) *max_abs_out = tot_max;
    return BM_OK;
}

bm_status bm_cpu_spectral_ks1d_f32(const bm_spectral_ks1d_desc *desc,
                                   const float *u_in, float *u_out,
                                   const bm_spectral_params *params,
                                   bm_spectral_ks1d_info *info)
{
    bm_status st = bm_spectral_ks1d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (u_in == NULL || u_out == NULL) return BM_ERR_ARG;

    const size_t bytes = (size_t)desc->batch * desc->n * sizeof(float);
    if (ptr_ranges_overlap(u_in, bytes, u_out, bytes)) return BM_ERR_ARG;

    const uint32_t threads = params ? params->threads : 0u;
    double mass_sum = 0.0, l2_sq = 0.0, max_abs = 0.0;
    st = bm_cpu_spectral_ks1d_range_f32(desc, u_in, u_out, 0u, desc->batch,
                                        &mass_sum, &l2_sq, &max_abs, threads);
    if (st == BM_OK && info != NULL) {
        info->mean_mass = mass_sum / (double)desc->batch;
        info->out_l2 = sqrt(l2_sq);
        info->max_abs = max_abs;
        info->gpu_ns = 0.0;
    }
    return st;
}
