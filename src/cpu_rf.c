// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/rf.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON + Dual-SME2 (via bm_sme_sgemm) phased-array
// radar and sonar signal processing engine. Emits zero SVE instructions
// outside streaming mode.

#define RF_PI 3.14159265358979323846264338327950288
#define RF_TWO_PI 6.28318530717958647692528676655900576
#define RF_CPU_SCRATCH_SLOTS 4u
#define RF_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define RF_MAX_BUFFER_BYTES ((size_t)4u << 30)
#define RF_MIN_FLOOR_EPS 1.0e-30f
#define RF_MAX_FLOOR_EPS 1.0e12f
#define RF_DEFAULT_FLOOR_EPS 1.0e-12f
#define RF_DEFAULT_JACOBI_SWEEPS 12u
#define RF_CHOL_REL_TOL 1.0e-18f
#define RF_JACOBI_TOL 1.0e-7f

// ---------------------------------------------------------------------------
// Performance-Core Detection & Bounded Global CPU Scratch Pool (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_rf_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_rf_pcores = 1u;

static void detect_rf_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_RF_MAX_THREADS) cores = BM_RF_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_rf_pcores = cores;
}

static uint32_t rf_pcores(void)
{
    pthread_once(&g_rf_pcores_once, detect_rf_pcores);
    return g_rf_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? rf_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct rf_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} rf_scratch_slot;

static pthread_mutex_t g_rf_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static rf_scratch_slot g_rf_scratch[RF_CPU_SCRATCH_SLOTS];
static size_t g_rf_scratch_total = 0u;

static void *rf_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= RF_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_rf_scratch_lock);
        for (uint32_t i = 0u; i < RF_CPU_SCRATCH_SLOTS; i++) {
            if (!g_rf_scratch[i].in_use && g_rf_scratch[i].cap >= bytes) {
                g_rf_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_rf_scratch[i].ptr;
                pthread_mutex_unlock(&g_rf_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < RF_CPU_SCRATCH_SLOTS; i++) {
            if (!g_rf_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_rf_scratch[i].cap;
                if (g_rf_scratch_total - cur_cap + new_cap <=
                    RF_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_rf_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_rf_scratch_lock);
                        return NULL;
                    }
                    g_rf_scratch_total =
                        g_rf_scratch_total - cur_cap + new_cap;
                    g_rf_scratch[i].ptr = np;
                    g_rf_scratch[i].cap = new_cap;
                    g_rf_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_rf_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_rf_scratch_lock);
    }
    return malloc(bytes);
}

static void rf_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_rf_scratch_lock);
        g_rf_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_rf_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_rf_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_rf_scratch_lock);
    for (uint32_t i = 0u; i < RF_CPU_SCRATCH_SLOTS; i++) {
        free(g_rf_scratch[i].ptr);
        g_rf_scratch[i].ptr = NULL;
        g_rf_scratch[i].cap = 0u;
        g_rf_scratch[i].in_use = 0;
    }
    g_rf_scratch_total = 0u;
    pthread_mutex_unlock(&g_rf_scratch_lock);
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
        bm_status next = merge_err((bm_status)cur, st);
        if ((int)next == cur) return;
        if (__atomic_compare_exchange_n(err_slot, &cur, (int)next, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            return;
        }
    }
}

uint32_t bm_rf_next_pow2(uint32_t n, uint32_t min_pow2)
{
    uint32_t p = (min_pow2 >= 1u && is_pow2_u32(min_pow2)) ? min_pow2 : 1u;
    if (n <= p) return p;
    if (n > (1u << 31)) return 0u;
    while (p < n) {
        p <<= 1u;
    }
    return p;
}

uint32_t bm_rf_cfar2d_train_count(uint32_t guard_d, uint32_t guard_r,
                                  uint32_t train_d, uint32_t train_r)
{
    if (guard_d > BM_RF_CFAR_MAX_HALF_WIN ||
        guard_r > BM_RF_CFAR_MAX_HALF_WIN ||
        train_d > BM_RF_CFAR_MAX_HALF_WIN ||
        train_r > BM_RF_CFAR_MAX_HALF_WIN) {
        return 0u;
    }
    const uint32_t hd = guard_d + train_d;
    const uint32_t hr = guard_r + train_r;
    if (hd > BM_RF_CFAR_MAX_HALF_WIN || hr > BM_RF_CFAR_MAX_HALF_WIN) {
        return 0u;
    }
    const uint32_t outer = (2u * hd + 1u) * (2u * hr + 1u);
    const uint32_t inner = (2u * guard_d + 1u) * (2u * guard_r + 1u);
    return outer >= inner ? (outer - inner) : 0u;
}

static int valid_window(bm_rf_window w)
{
    return w >= BM_RF_WIN_RECT && w <= BM_RF_WIN_TAYLOR;
}

bm_status bm_rf_pulse_compress_params_check(
    const bm_rf_pulse_compress_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    if (params->batch == 0u || params->n_samples == 0u ||
        params->ref_len == 0u || !valid_window(params->window) ||
        params->threads > BM_RF_MAX_THREADS ||
        (params->flags & ~BM_RF_FLAG_REF_IS_SPECTRUM) != 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t need_n =
        params->n_samples > params->ref_len ? params->n_samples : params->ref_len;
    if (need_n > BM_RF_MAX_FFT) return BM_ERR_RANGE;
    uint32_t n_fft = params->n_fft;
    if (n_fft == 0u) {
        n_fft = bm_rf_next_pow2(need_n, BM_RF_MIN_FFT);
    } else if (!is_pow2_u32(n_fft) || n_fft < BM_RF_MIN_FFT ||
               n_fft > BM_RF_MAX_FFT || n_fft < need_n) {
        return BM_ERR_ARG;
    }
    if ((params->flags & BM_RF_FLAG_REF_IS_SPECTRUM) != 0u &&
        params->ref_len != n_fft) {
        return BM_ERR_ARG;
    }
    const uint32_t out_len =
        params->out_len == 0u ? params->n_samples : params->out_len;
    if (out_len == 0u || out_len > n_fft) return BM_ERR_ARG;

    size_t in_b = 0u, out_b = 0u, ref_b = 0u;
    if (mul_ov_sz((size_t)params->batch, (size_t)params->n_samples, &in_b) ||
        mul_ov_sz(in_b, 2u * sizeof(float), &in_b) ||
        mul_ov_sz((size_t)params->batch, (size_t)out_len, &out_b) ||
        mul_ov_sz(out_b, 2u * sizeof(float), &out_b) ||
        mul_ov_sz((size_t)params->ref_len, 2u * sizeof(float), &ref_b) ||
        in_b > RF_MAX_BUFFER_BYTES || out_b > RF_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_rf_range_doppler_params_check(
    const bm_rf_range_doppler_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    const uint32_t allowed = BM_RF_FLAG_REF_IS_SPECTRUM |
                             BM_RF_FLAG_SKIP_PULSE_COMPRESS |
                             BM_RF_FLAG_DOPPLER_SHIFT;
    if (params->n_rx == 0u || params->n_pulses == 0u ||
        params->n_samples == 0u || !valid_window(params->fast_window) ||
        !valid_window(params->slow_window) ||
        params->combine < BM_RF_RD_NONCOHERENT ||
        params->combine > BM_RF_RD_PER_RX ||
        params->output < BM_RF_OUT_POWER ||
        params->output > BM_RF_OUT_LOG_DB ||
        params->threads > BM_RF_MAX_THREADS ||
        (params->flags & ~allowed) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->log_floor) || params->log_floor < 0.0f) {
        return BM_ERR_ARG;
    }
    if (params->log_floor > 0.0f &&
        (params->log_floor < RF_MIN_FLOOR_EPS ||
         params->log_floor > RF_MAX_FLOOR_EPS)) {
        return BM_ERR_RANGE;
    }
    const int skip_pc = (params->flags & BM_RF_FLAG_SKIP_PULSE_COMPRESS) != 0u;
    uint32_t n_range =
        params->n_range == 0u ? params->n_samples : params->n_range;
    if (skip_pc) {
        if (params->ref_len != 0u ||
            (params->flags & BM_RF_FLAG_REF_IS_SPECTRUM) != 0u ||
            n_range == 0u || n_range > params->n_samples) {
            return BM_ERR_ARG;
        }
    } else {
        if (params->ref_len == 0u) return BM_ERR_ARG;
        const uint32_t need_r = params->n_samples > params->ref_len
                                    ? params->n_samples
                                    : params->ref_len;
        if (need_r > BM_RF_MAX_FFT) return BM_ERR_RANGE;
        uint32_t n_fft_r = params->n_fft_range;
        if (n_fft_r == 0u) {
            n_fft_r = bm_rf_next_pow2(need_r, BM_RF_MIN_FFT);
        } else if (!is_pow2_u32(n_fft_r) || n_fft_r < BM_RF_MIN_FFT ||
                   n_fft_r > BM_RF_MAX_FFT || n_fft_r < need_r) {
            return BM_ERR_ARG;
        }
        if ((params->flags & BM_RF_FLAG_REF_IS_SPECTRUM) != 0u &&
            params->ref_len != n_fft_r) {
            return BM_ERR_ARG;
        }
        if (n_range == 0u || n_range > n_fft_r) return BM_ERR_ARG;
    }
    if (params->n_pulses > BM_RF_MAX_DOPPLER_FFT) return BM_ERR_RANGE;
    uint32_t n_dop = params->n_doppler;
    if (n_dop == 0u) {
        n_dop = bm_rf_next_pow2(params->n_pulses, BM_RF_MIN_FFT);
    } else if (!is_pow2_u32(n_dop) || n_dop < BM_RF_MIN_FFT ||
               n_dop > BM_RF_MAX_DOPPLER_FFT || n_dop < params->n_pulses) {
        return BM_ERR_ARG;
    }

    size_t cpi_el = 0u, cpi_b = 0u, out_el = 0u, out_b = 0u;
    const size_t maps =
        params->combine == BM_RF_RD_PER_RX ? (size_t)params->n_rx : 1u;
    if (mul_ov_sz((size_t)params->n_rx, (size_t)params->n_pulses, &cpi_el) ||
        mul_ov_sz(cpi_el, (size_t)params->n_samples, &cpi_el) ||
        mul_ov_sz(cpi_el, 2u * sizeof(float), &cpi_b) ||
        mul_ov_sz(maps, (size_t)n_dop, &out_el) ||
        mul_ov_sz(out_el, (size_t)n_range, &out_el) ||
        mul_ov_sz(out_el, sizeof(float), &out_b) ||
        cpi_b > RF_MAX_BUFFER_BYTES || out_b > RF_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_rf_cfar2d_params_check(const bm_rf_cfar2d_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    if (params->n_maps == 0u || params->n_doppler == 0u ||
        params->n_range == 0u || params->method < BM_RF_CFAR_CA ||
        params->method > BM_RF_CFAR_SO ||
        params->range_bc < BM_RF_RANGE_BC_MIRROR ||
        params->range_bc > BM_RF_RANGE_BC_ZERO ||
        params->threads > BM_RF_MAX_THREADS ||
        (params->flags & ~BM_RF_FLAG_CFAR_NMS_3X3) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->alpha) || params->alpha <= 0.0f) return BM_ERR_ARG;
    if (params->alpha < 1.0e-12f || params->alpha > 1.0e12f) {
        return BM_ERR_RANGE;
    }
    if (params->train_doppler == 0u && params->train_range == 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t n_train =
        bm_rf_cfar2d_train_count(params->guard_doppler, params->guard_range,
                                 params->train_doppler, params->train_range);
    if (n_train == 0u) return BM_ERR_RANGE;
    if (params->method == BM_RF_CFAR_OS) {
        if (n_train > BM_RF_CFAR_OS_MAX_TRAIN) return BM_ERR_RANGE;
        if (params->os_rank >= n_train) return BM_ERR_ARG;
    }
    size_t cells = 0u, bytes = 0u, det_b = 0u;
    if (mul_ov_sz((size_t)params->n_maps, (size_t)params->n_doppler, &cells) ||
        mul_ov_sz(cells, (size_t)params->n_range, &cells) ||
        mul_ov_sz(cells, sizeof(float), &bytes) ||
        mul_ov_sz((size_t)params->max_dets, sizeof(bm_rf_cfar_det), &det_b) ||
        bytes > RF_MAX_BUFFER_BYTES || det_b > RF_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_rf_das_params_check(const bm_rf_das_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    const uint32_t allowed = BM_RF_FLAG_DAS_TWO_WAY | BM_RF_FLAG_PER_POINT_APOD;
    if (params->n_rx == 0u || params->n_samples == 0u || params->n_pts == 0u ||
        params->signal_kind < BM_RF_SIGNAL_REAL ||
        params->signal_kind > BM_RF_SIGNAL_COMPLEX ||
        params->interp < BM_RF_INTERP_LINEAR ||
        params->interp > BM_RF_INTERP_CUBIC ||
        params->threads > BM_RF_MAX_THREADS ||
        (params->flags & ~allowed) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->fs) || params->fs <= 0.0f ||
        !isfinite(params->c_sound) || params->c_sound <= 0.0f ||
        !isfinite(params->t0) || !isfinite(params->f_carrier) ||
        !isfinite(params->tx_pos[0]) || !isfinite(params->tx_pos[1]) ||
        !isfinite(params->tx_pos[2])) {
        return BM_ERR_ARG;
    }
    const float inv_c_fs = params->fs / params->c_sound;
    const float t0_fs = params->t0 * params->fs;
    const float fc_inv_c = params->f_carrier / params->c_sound;
    if (!isfinite(inv_c_fs) || inv_c_fs <= 0.0f || inv_c_fs > 1.0e18f ||
        !isfinite(t0_fs) || fabsf(t0_fs) > 1.0e15f ||
        !isfinite(fc_inv_c) || fabsf(fc_inv_c) > 1.0e18f) {
        return BM_ERR_RANGE;
    }
    const size_t el_bytes =
        params->signal_kind == BM_RF_SIGNAL_COMPLEX ? 8u : 4u;
    size_t rx_b = 0u, pos_b = 0u, pts_b = 0u, out_b = 0u, apod_b = 0u;
    if (mul_ov_sz((size_t)params->n_rx, (size_t)params->n_samples, &rx_b) ||
        mul_ov_sz(rx_b, el_bytes, &rx_b) ||
        mul_ov_sz((size_t)params->n_rx, 3u * sizeof(float), &pos_b) ||
        mul_ov_sz((size_t)params->n_pts, 3u * sizeof(float), &pts_b) ||
        mul_ov_sz((size_t)params->n_pts, el_bytes, &out_b) ||
        rx_b > RF_MAX_BUFFER_BYTES || out_b > RF_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & BM_RF_FLAG_PER_POINT_APOD) != 0u) {
        if (mul_ov_sz((size_t)params->n_pts, (size_t)params->n_rx, &apod_b) ||
            mul_ov_sz(apod_b, sizeof(float), &apod_b) ||
            apod_b > RF_MAX_BUFFER_BYTES) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_rf_beamform_freq_params_check(
    const bm_rf_beamform_freq_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    if (params->n_freq == 0u || params->n_beams == 0u || params->n_rx == 0u ||
        params->n_snap == 0u || params->threads > BM_RF_MAX_THREADS ||
        (params->flags & ~BM_RF_FLAG_NO_CONJ_W) != 0u) {
        return BM_ERR_ARG;
    }
    size_t w_b = 0u, x_b = 0u, y_b = 0u;
    if (mul_ov_sz((size_t)params->n_freq, (size_t)params->n_beams, &w_b) ||
        mul_ov_sz(w_b, (size_t)params->n_rx, &w_b) ||
        mul_ov_sz(w_b, 8u, &w_b) ||
        mul_ov_sz((size_t)params->n_freq, (size_t)params->n_rx, &x_b) ||
        mul_ov_sz(x_b, (size_t)params->n_snap, &x_b) ||
        mul_ov_sz(x_b, 8u, &x_b) ||
        mul_ov_sz((size_t)params->n_freq, (size_t)params->n_beams, &y_b) ||
        mul_ov_sz(y_b, (size_t)params->n_snap, &y_b) ||
        mul_ov_sz(y_b, 8u, &y_b) || w_b > RF_MAX_BUFFER_BYTES ||
        x_b > RF_MAX_BUFFER_BYTES || y_b > RF_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_rf_doa_params_check(const bm_rf_doa_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    const uint32_t allowed = BM_RF_FLAG_DOA_FBSS | BM_RF_FLAG_PER_BIN_STEERING |
                             BM_RF_FLAG_OUT_LOG_DB;
    if (params->n_bins == 0u || params->n_rx == 0u || params->n_snap == 0u ||
        params->n_grid == 0u || params->method < BM_RF_DOA_MVDR ||
        params->method > BM_RF_DOA_MUSIC ||
        params->threads > BM_RF_MAX_THREADS ||
        params->max_jacobi_sweeps > BM_RF_DOA_MAX_JACOBI_SWEEPS ||
        (params->flags & ~allowed) != 0u) {
        return BM_ERR_ARG;
    }
    if (params->n_rx > BM_RF_DOA_MAX_RX) return BM_ERR_RANGE;
    if (params->method == BM_RF_DOA_MUSIC) {
        if (params->n_rx < 2u || params->n_sources == 0u ||
            params->n_sources >= params->n_rx) {
            return BM_ERR_ARG;
        }
    }
    if (!isfinite(params->diag_load) || params->diag_load < 0.0f ||
        !isfinite(params->floor_eps) || params->floor_eps < 0.0f) {
        return BM_ERR_ARG;
    }
    if (params->diag_load > 1.0e18f) return BM_ERR_RANGE;
    if (params->floor_eps > 0.0f &&
        (params->floor_eps < RF_MIN_FLOOR_EPS ||
         params->floor_eps > RF_MAX_FLOOR_EPS)) {
        return BM_ERR_RANGE;
    }
    size_t x_b = 0u, st_b = 0u, sp_b = 0u, w_b = 0u;
    const size_t st_bins =
        (params->flags & BM_RF_FLAG_PER_BIN_STEERING) ? (size_t)params->n_bins
                                                      : 1u;
    if (mul_ov_sz((size_t)params->n_bins, (size_t)params->n_rx, &x_b) ||
        mul_ov_sz(x_b, (size_t)params->n_snap, &x_b) ||
        mul_ov_sz(x_b, 8u, &x_b) ||
        mul_ov_sz(st_bins, (size_t)params->n_grid, &st_b) ||
        mul_ov_sz(st_b, (size_t)params->n_rx, &st_b) ||
        mul_ov_sz(st_b, 8u, &st_b) ||
        mul_ov_sz((size_t)params->n_bins, (size_t)params->n_grid, &sp_b) ||
        mul_ov_sz(sp_b, sizeof(float), &sp_b) ||
        mul_ov_sz((size_t)params->n_bins, (size_t)params->n_grid, &w_b) ||
        mul_ov_sz(w_b, (size_t)params->n_rx, &w_b) ||
        mul_ov_sz(w_b, 8u, &w_b) || x_b > RF_MAX_BUFFER_BYTES ||
        st_b > RF_MAX_BUFFER_BYTES || sp_b > RF_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Spectral Taper Window Table & Static Power-of-2 Twiddle Cache (N <= 16384)
// ---------------------------------------------------------------------------

// Exact 4-bar -35 dB Taylor window cosine-series weights (nbar = 4, sll = 35 dB).
static void rf_taylor_coeffs(double F[3], double *inv_peak)
{
    const double B = pow(10.0, 35.0 / 20.0);
    const double A = acosh(B) / RF_PI;
    const double sigma2 = 16.0 / (A * A + 12.25);
    for (int m = 1; m <= 3; m++) {
        double num = 1.0, den = 1.0;
        const double m2 = (double)(m * m);
        for (int n = 1; n <= 3; n++) {
            const double zn = (double)n - 0.5;
            num *= (1.0 - m2 / (sigma2 * (A * A + zn * zn)));
            if (n != m) den *= (1.0 - m2 / (double)(n * n));
        }
        F[m - 1] = ((m & 1) ? 0.5 : -0.5) * (num / den);
    }
    const double pk = 1.0 + 2.0 * (F[0] + F[1] + F[2]);
    *inv_peak = 1.0 / pk;
}

static void rf_build_window(float *w, uint32_t len, bm_rf_window kind)
{
    if (kind == BM_RF_WIN_RECT || len <= 1u) {
        for (uint32_t i = 0u; i < len; i++) w[i] = 1.0f;
        return;
    }
    const double inv_l = 1.0 / (double)len;
    if (kind == BM_RF_WIN_HANN) {
        for (uint32_t i = 0u; i < len; i++) {
            w[i] = (float)(0.5 - 0.5 * cos(RF_TWO_PI * (double)i * inv_l));
        }
    } else if (kind == BM_RF_WIN_HAMMING) {
        for (uint32_t i = 0u; i < len; i++) {
            w[i] = (float)(0.54 - 0.46 * cos(RF_TWO_PI * (double)i * inv_l));
        }
    } else if (kind == BM_RF_WIN_BLACKMAN) {
        for (uint32_t i = 0u; i < len; i++) {
            const double ph = RF_TWO_PI * (double)i * inv_l;
            w[i] = (float)(0.42 - 0.5 * cos(ph) + 0.08 * cos(2.0 * ph));
        }
    } else {
        double F[3], inv_pk = 1.0;
        rf_taylor_coeffs(F, &inv_pk);
        for (uint32_t i = 0u; i < len; i++) {
            const double ph = RF_TWO_PI * ((double)i + 0.5) * inv_l;
            const double val =
                1.0 + 2.0 * (-F[0] * cos(ph) + F[1] * cos(2.0 * ph) -
                             F[2] * cos(3.0 * ph));
            w[i] = (float)(val * inv_pk);
        }
    }
}

// Static twiddle table for exp(-i * 2*pi * k / 16384) for k = 0..16383.
// Any pow2 N <= 16384 indexes with stride = 16384 / N; inverse flips sign of im.
static pthread_once_t g_rf_tw_once = PTHREAD_ONCE_INIT;
static float g_rf_tw_re[BM_RF_MAX_FFT];
static float g_rf_tw_im[BM_RF_MAX_FFT];

static void init_rf_twiddles(void)
{
    const double step = -RF_TWO_PI / (double)BM_RF_MAX_FFT;
    for (uint32_t k = 0u; k < BM_RF_MAX_FFT; k++) {
        const double ang = step * (double)k;
        g_rf_tw_re[k] = (float)cos(ang);
        g_rf_tw_im[k] = (float)sin(ang);
    }
}

static inline void rf_ensure_twiddles(void)
{
    pthread_once(&g_rf_tw_once, init_rf_twiddles);
}

// ---------------------------------------------------------------------------
// High-Speed Normal-Mode ARM64 NEON Stockham 1D FFT (Split Complex, N = 16..16384)
// ---------------------------------------------------------------------------

static void rf_fft_1d_split_neon(float *re, float *im, float *tmp_re,
                                 float *tmp_im, uint32_t n, int inv)
{
    float *sr = re, *si = im;
    float *dr = tmp_re, *di = tmp_im;
    uint32_t m = 1u;
    uint32_t s = n >> 2u; // radix-4 start

    // Stage 0: m == 1 radix-4 (zero twiddle multiplies)
    if (n >= 4u) {
        const uint32_t s1 = s, s2 = 2u * s, s3 = 3u * s;
        if (!inv) {
            for (uint32_t j = 0u; j < s; j++) {
                const float x0r = sr[j], x0i = si[j];
                const float x1r = sr[j + s1], x1i = si[j + s1];
                const float x2r = sr[j + s2], x2i = si[j + s2];
                const float x3r = sr[j + s3], x3i = si[j + s3];
                const float a0r = x0r + x2r, a0i = x0i + x2i;
                const float a1r = x0r - x2r, a1i = x0i - x2i;
                const float a2r = x1r + x3r, a2i = x1i + x3i;
                const float a3r = x1r - x3r, a3i = x1i - x3i;
                const uint32_t o = j << 2u;
                dr[o] = a0r + a2r;
                di[o] = a0i + a2i;
                dr[o + 1u] = a1r + a3i;
                di[o + 1u] = a1i - a3r;
                dr[o + 2u] = a0r - a2r;
                di[o + 2u] = a0i - a2i;
                dr[o + 3u] = a1r - a3i;
                di[o + 3u] = a1i + a3r;
            }
        } else {
            for (uint32_t j = 0u; j < s; j++) {
                const float x0r = sr[j], x0i = si[j];
                const float x1r = sr[j + s1], x1i = si[j + s1];
                const float x2r = sr[j + s2], x2i = si[j + s2];
                const float x3r = sr[j + s3], x3i = si[j + s3];
                const float a0r = x0r + x2r, a0i = x0i + x2i;
                const float a1r = x0r - x2r, a1i = x0i - x2i;
                const float a2r = x1r + x3r, a2i = x1i + x3i;
                const float a3r = x1r - x3r, a3i = x1i - x3i;
                const uint32_t o = j << 2u;
                dr[o] = a0r + a2r;
                di[o] = a0i + a2i;
                dr[o + 1u] = a1r - a3i;
                di[o + 1u] = a1i + a3r;
                dr[o + 2u] = a0r - a2r;
                di[o + 2u] = a0i - a2i;
                dr[o + 3u] = a1r + a3i;
                di[o + 3u] = a1i - a3r;
            }
        }
        float *tr = sr; sr = dr; dr = tr;
        float *ti = si; si = di; di = ti;
        m = 4u;
    }

    const uint32_t tw_base_stride = BM_RF_MAX_FFT / n;
    const uint32_t tw_mask = BM_RF_MAX_FFT - 1u;

    // Radix-4 stages for m >= 4 using 4-wide ARM64 NEON
    while ((m << 2u) <= n) {
        const uint32_t sc = n / (m << 2u);
        const uint32_t step = sc * tw_base_stride;
        const uint32_t q1 = sc * m;
        const uint32_t q2 = 2u * q1;
        const uint32_t q3 = 3u * q1;

        for (uint32_t k = 0u; k < m; k += 4u) {
            float w1r_a[4], w1i_a[4], w2r_a[4], w2i_a[4], w3r_a[4], w3i_a[4];
            for (uint32_t u = 0u; u < 4u; u++) {
                const uint32_t idx1 = ((k + u) * step) & tw_mask;
                const uint32_t idx2 = (2u * idx1) & tw_mask;
                const uint32_t idx3 = (3u * idx1) & tw_mask;
                w1r_a[u] = g_rf_tw_re[idx1];
                w1i_a[u] = inv ? -g_rf_tw_im[idx1] : g_rf_tw_im[idx1];
                w2r_a[u] = g_rf_tw_re[idx2];
                w2i_a[u] = inv ? -g_rf_tw_im[idx2] : g_rf_tw_im[idx2];
                w3r_a[u] = g_rf_tw_re[idx3];
                w3i_a[u] = inv ? -g_rf_tw_im[idx3] : g_rf_tw_im[idx3];
            }
            const float32x4_t w1r = vld1q_f32(w1r_a), w1i = vld1q_f32(w1i_a);
            const float32x4_t w2r = vld1q_f32(w2r_a), w2i = vld1q_f32(w2i_a);
            const float32x4_t w3r = vld1q_f32(w3r_a), w3i = vld1q_f32(w3i_a);

            for (uint32_t j = 0u; j < sc; j++) {
                const uint32_t ib = j * m + k;
                const float32x4_t x0r = vld1q_f32(sr + ib);
                const float32x4_t x0i = vld1q_f32(si + ib);
                const float32x4_t t1r = vld1q_f32(sr + ib + q1);
                const float32x4_t t1i = vld1q_f32(si + ib + q1);
                const float32x4_t t2r = vld1q_f32(sr + ib + q2);
                const float32x4_t t2i = vld1q_f32(si + ib + q2);
                const float32x4_t t3r = vld1q_f32(sr + ib + q3);
                const float32x4_t t3i = vld1q_f32(si + ib + q3);

                const float32x4_t x1r = vfmsq_f32(vmulq_f32(t1r, w1r), t1i, w1i);
                const float32x4_t x1i = vfmaq_f32(vmulq_f32(t1r, w1i), t1i, w1r);
                const float32x4_t x2r = vfmsq_f32(vmulq_f32(t2r, w2r), t2i, w2i);
                const float32x4_t x2i = vfmaq_f32(vmulq_f32(t2r, w2i), t2i, w2r);
                const float32x4_t x3r = vfmsq_f32(vmulq_f32(t3r, w3r), t3i, w3i);
                const float32x4_t x3i = vfmaq_f32(vmulq_f32(t3r, w3i), t3i, w3r);

                const float32x4_t a0r = vaddq_f32(x0r, x2r);
                const float32x4_t a0i = vaddq_f32(x0i, x2i);
                const float32x4_t a1r = vsubq_f32(x0r, x2r);
                const float32x4_t a1i = vsubq_f32(x0i, x2i);
                const float32x4_t a2r = vaddq_f32(x1r, x3r);
                const float32x4_t a2i = vaddq_f32(x1i, x3i);
                const float32x4_t a3r = vsubq_f32(x1r, x3r);
                const float32x4_t a3i = vsubq_f32(x1i, x3i);

                const uint32_t ob = j * (m << 2u) + k;
                vst1q_f32(dr + ob, vaddq_f32(a0r, a2r));
                vst1q_f32(di + ob, vaddq_f32(a0i, a2i));
                vst1q_f32(dr + ob + 2u * m, vsubq_f32(a0r, a2r));
                vst1q_f32(di + ob + 2u * m, vsubq_f32(a0i, a2i));
                if (!inv) {
                    vst1q_f32(dr + ob + m, vaddq_f32(a1r, a3i));
                    vst1q_f32(di + ob + m, vsubq_f32(a1i, a3r));
                    vst1q_f32(dr + ob + 3u * m, vsubq_f32(a1r, a3i));
                    vst1q_f32(di + ob + 3u * m, vaddq_f32(a1i, a3r));
                } else {
                    vst1q_f32(dr + ob + m, vsubq_f32(a1r, a3i));
                    vst1q_f32(di + ob + m, vaddq_f32(a1i, a3r));
                    vst1q_f32(dr + ob + 3u * m, vaddq_f32(a1r, a3i));
                    vst1q_f32(di + ob + 3u * m, vsubq_f32(a1i, a3r));
                }
            }
        }
        float *tr = sr; sr = dr; dr = tr;
        float *ti = si; si = di; di = ti;
        m <<= 2u;
    }

    // Optional final radix-2 stage when log2(N) is odd (e.g. 32, 128, 512, 2048, 8192)
    if (m < n) {
        const uint32_t step = tw_base_stride;
        for (uint32_t k = 0u; k < m; k += 4u) {
            float wr_a[4], wi_a[4];
            for (uint32_t u = 0u; u < 4u; u++) {
                const uint32_t idx = ((k + u) * step) & tw_mask;
                wr_a[u] = g_rf_tw_re[idx];
                wi_a[u] = inv ? -g_rf_tw_im[idx] : g_rf_tw_im[idx];
            }
            const float32x4_t wr = vld1q_f32(wr_a), wi = vld1q_f32(wi_a);
            const float32x4_t x0r = vld1q_f32(sr + k);
            const float32x4_t x0i = vld1q_f32(si + k);
            const float32x4_t t1r = vld1q_f32(sr + k + m);
            const float32x4_t t1i = vld1q_f32(si + k + m);
            const float32x4_t x1r = vfmsq_f32(vmulq_f32(t1r, wr), t1i, wi);
            const float32x4_t x1i = vfmaq_f32(vmulq_f32(t1r, wi), t1i, wr);
            vst1q_f32(dr + k, vaddq_f32(x0r, x1r));
            vst1q_f32(di + k, vaddq_f32(x0i, x1i));
            vst1q_f32(dr + k + m, vsubq_f32(x0r, x1r));
            vst1q_f32(di + k + m, vsubq_f32(x0i, x1i));
        }
        float *tr = sr; sr = dr; dr = tr;
        float *ti = si; si = di; di = ti;
    }

    if (sr != re) {
        memcpy(re, sr, (size_t)n * sizeof(float));
        memcpy(im, si, (size_t)n * sizeof(float));
    }
}

static bm_status rf_prepare_ref_conj_spec(const float *ref, uint32_t ref_len,
                                          uint32_t n_fft, int ref_is_spec,
                                          float *h_re, float *h_im)
{
    const float inv_n = 1.0f / (float)n_fft;
    for (uint32_t i = 0u; i < ref_len; i++) {
        const float r = ref[2u * i];
        const float im = ref[2u * i + 1u];
        if (!isfinite(r) || !isfinite(im)) return BM_ERR_NONFINITE;
        h_re[i] = r;
        h_im[i] = im;
    }
    for (uint32_t i = ref_len; i < n_fft; i++) {
        h_re[i] = 0.0f;
        h_im[i] = 0.0f;
    }
    if (!ref_is_spec) {
        float *tmp = (float *)malloc(2u * (size_t)n_fft * sizeof(float));
        if (tmp == NULL) return BM_ERR_MEMORY;
        rf_fft_1d_split_neon(h_re, h_im, tmp, tmp + n_fft, n_fft, 0);
        free(tmp);
    }
    // Store conj(H) * (1 / n_fft) so matched-filter product folds IFFT scaling.
    for (uint32_t k = 0u; k < n_fft; k++) {
        const float hr = h_re[k] * inv_n;
        const float hi = -h_im[k] * inv_n;
        if (!isfinite(hr) || !isfinite(hi)) return BM_ERR_NONFINITE;
        h_re[k] = hr;
        h_im[k] = hi;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1a. Batched Fast-Time Pulse Compression (CPU + Hidden HETERO Range Worker)
// ---------------------------------------------------------------------------

typedef struct cpu_pc_ctx {
    const float *x;
    float *out;
    const float *h_re;
    const float *h_im;
    const float *win;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t n_samples;
    uint32_t n_fft;
    uint32_t out_len;
    uint32_t parts;
    int has_win;
    int err;
} cpu_pc_ctx;

static void cpu_pc_worker(void *vctx, uint32_t idx)
{
    cpu_pc_ctx *c = (cpu_pc_ctx *)vctx;
    const uint32_t chunk = (c->b_count + c->parts - 1u) / c->parts;
    const uint32_t lo = idx * chunk;
    if (lo >= c->b_count) return;
    const uint32_t hi = (lo + chunk < c->b_count) ? (lo + chunk) : c->b_count;

    const uint32_t nf = c->n_fft;
    const uint32_t ns = c->n_samples;
    const uint32_t ol = c->out_len;
    float *buf = (float *)malloc(4u * (size_t)nf * sizeof(float));
    if (buf == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    float *re = buf;
    float *im = buf + nf;
    float *tr = buf + 2u * nf;
    float *ti = buf + 3u * nf;
    const float *hr = c->h_re;
    const float *hi_arr = c->h_im;
    const float *win = c->win;

    for (uint32_t i = lo; i < hi; i++) {
        const size_t b = (size_t)(c->b_start + i);
        const float *xb = c->x + b * (size_t)ns * 2u;
        float *ob = c->out + b * (size_t)ol * 2u;
        int bad = 0;

        uint32_t s = 0u;
        const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
        uint32x4_t nf_acc = vdupq_n_u32(0u);
        if (c->has_win) {
            for (; s + 4u <= ns; s += 4u) {
                float32x4x2_t z = vld2q_f32(xb + 2u * s);
                const float32x4_t wv = vld1q_f32(win + s);
                nf_acc = vorrq_u32(
                    nf_acc,
                    vceqq_u32(vandq_u32(vreinterpretq_u32_f32(z.val[0]), exp_m),
                              exp_m));
                nf_acc = vorrq_u32(
                    nf_acc,
                    vceqq_u32(vandq_u32(vreinterpretq_u32_f32(z.val[1]), exp_m),
                              exp_m));
                vst1q_f32(re + s, vmulq_f32(z.val[0], wv));
                vst1q_f32(im + s, vmulq_f32(z.val[1], wv));
            }
            for (; s < ns; s++) {
                const float xr = xb[2u * s], xi = xb[2u * s + 1u];
                if (!isfinite(xr) || !isfinite(xi)) bad = 1;
                re[s] = xr * win[s];
                im[s] = xi * win[s];
            }
        } else {
            for (; s + 4u <= ns; s += 4u) {
                float32x4x2_t z = vld2q_f32(xb + 2u * s);
                nf_acc = vorrq_u32(
                    nf_acc,
                    vceqq_u32(vandq_u32(vreinterpretq_u32_f32(z.val[0]), exp_m),
                              exp_m));
                nf_acc = vorrq_u32(
                    nf_acc,
                    vceqq_u32(vandq_u32(vreinterpretq_u32_f32(z.val[1]), exp_m),
                              exp_m));
                vst1q_f32(re + s, z.val[0]);
                vst1q_f32(im + s, z.val[1]);
            }
            for (; s < ns; s++) {
                const float xr = xb[2u * s], xi = xb[2u * s + 1u];
                if (!isfinite(xr) || !isfinite(xi)) bad = 1;
                re[s] = xr;
                im[s] = xi;
            }
        }
        if (vmaxvq_u32(nf_acc) != 0u || bad) {
            atomic_record_err(&c->err, BM_ERR_NONFINITE);
            free(buf);
            return;
        }
        if (ns < nf) {
            memset(re + ns, 0, (size_t)(nf - ns) * sizeof(float));
            memset(im + ns, 0, (size_t)(nf - ns) * sizeof(float));
        }

        rf_fft_1d_split_neon(re, im, tr, ti, nf, 0);

        for (uint32_t k = 0u; k < nf; k += 4u) {
            const float32x4_t xr = vld1q_f32(re + k);
            const float32x4_t xi = vld1q_f32(im + k);
            const float32x4_t hrv = vld1q_f32(hr + k);
            const float32x4_t hiv = vld1q_f32(hi_arr + k);
            vst1q_f32(re + k, vfmsq_f32(vmulq_f32(xr, hrv), xi, hiv));
            vst1q_f32(im + k, vfmaq_f32(vmulq_f32(xr, hiv), xi, hrv));
        }

        rf_fft_1d_split_neon(re, im, tr, ti, nf, 1);

        nf_acc = vdupq_n_u32(0u);
        uint32_t k = 0u;
        for (; k + 4u <= ol; k += 4u) {
            float32x4x2_t z;
            z.val[0] = vld1q_f32(re + k);
            z.val[1] = vld1q_f32(im + k);
            nf_acc = vorrq_u32(
                nf_acc,
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(z.val[0]), exp_m),
                          exp_m));
            nf_acc = vorrq_u32(
                nf_acc,
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(z.val[1]), exp_m),
                          exp_m));
            vst2q_f32(ob + 2u * k, z);
        }
        for (; k < ol; k++) {
            const float yr = re[k], yi = im[k];
            if (!isfinite(yr) || !isfinite(yi)) bad = 1;
            ob[2u * k] = yr;
            ob[2u * k + 1u] = yi;
        }
        if (vmaxvq_u32(nf_acc) != 0u || bad) {
            atomic_record_err(&c->err, BM_ERR_NONFINITE);
            free(buf);
            return;
        }
    }
    free(buf);
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_pulse_compress_range(
    const float *x, const float *ref, float *out,
    const bm_rf_pulse_compress_params *params, uint32_t b_start, uint32_t b_end)
{
    if (b_start >= b_end) return BM_OK;
    rf_ensure_twiddles();
    const uint32_t need_n =
        params->n_samples > params->ref_len ? params->n_samples : params->ref_len;
    const uint32_t n_fft =
        params->n_fft == 0u ? bm_rf_next_pow2(need_n, BM_RF_MIN_FFT)
                            : params->n_fft;
    const uint32_t out_len =
        params->out_len == 0u ? params->n_samples : params->out_len;

    int slot = -1;
    const size_t sc_bytes =
        (2u * (size_t)n_fft + (size_t)params->n_samples) * sizeof(float);
    float *sc = (float *)rf_scratch_borrow(sc_bytes, &slot);
    if (sc == NULL) return BM_ERR_MEMORY;
    float *h_re = sc;
    float *h_im = sc + n_fft;
    float *win = sc + 2u * n_fft;

    bm_status st = rf_prepare_ref_conj_spec(
        ref, params->ref_len, n_fft,
        (params->flags & BM_RF_FLAG_REF_IS_SPECTRUM) != 0u, h_re, h_im);
    if (st != BM_OK) {
        rf_scratch_release(slot, sc);
        return st;
    }
    const int has_win = (params->window != BM_RF_WIN_RECT);
    if (has_win) rf_build_window(win, params->n_samples, params->window);

    const uint32_t b_cnt = b_end - b_start;
    const uint32_t parts = resolve_threads(params->threads, b_cnt, 1u);
    cpu_pc_ctx ctx = {x,     out,     h_re,  h_im,    win, b_start, b_cnt,
                      params->n_samples, n_fft, out_len, parts, has_win, BM_OK};
    if (parts <= 1u) {
        cpu_pc_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_pc_worker, &ctx, parts);
    }
    rf_scratch_release(slot, sc);
    return (bm_status)__atomic_load_n(&ctx.err, __ATOMIC_RELAXED);
}

bm_status bm_cpu_rf_pulse_compress_f32(const float *x, const float *ref,
                                       float *out,
                                       const bm_rf_pulse_compress_params *params,
                                       bm_rf_info *info)
{
    bm_status st = bm_rf_pulse_compress_params_check(params);
    if (st != BM_OK) return st;
    if (x == NULL || ref == NULL || out == NULL) return BM_ERR_ARG;

    const uint32_t out_len =
        params->out_len == 0u ? params->n_samples : params->out_len;
    const size_t x_b = (size_t)params->batch * (size_t)params->n_samples * 8u;
    const size_t ref_b = (size_t)params->ref_len * 8u;
    const size_t out_b = (size_t)params->batch * (size_t)out_len * 8u;
    if (ptrs_overlap(out, out_b, ref, ref_b)) return BM_ERR_ARG;
    if (out_len == params->n_samples) {
        if (ptrs_partial_overlap(out, x, x_b)) return BM_ERR_ARG;
    } else {
        if (ptrs_overlap(out, out_b, x, x_b)) return BM_ERR_ARG;
    }

    st = bm_cpu_rf_pulse_compress_range(x, ref, out, params, 0u, params->batch);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 1b. Fused Range-Doppler Map (CPU + Hidden HETERO RX-Slice Worker)
// ---------------------------------------------------------------------------

typedef struct cpu_rd_rx_ctx {
    const float *cpi;
    const float *h_re;
    const float *h_im;
    const float *w_fast;
    const float *w_slow;
    float *rd_out; // PER_RX: [n_rx, n_dop, n_range]; else per-worker partials
    float *part_maps; // [parts, map_floats] for NONCOHERENT/COHERENT reduction
    uint32_t rx_start;
    uint32_t rx_count;
    uint32_t n_pulses;
    uint32_t n_samples;
    uint32_t n_fft_r;
    uint32_t n_range;
    uint32_t n_doppler;
    bm_rf_rd_combine combine;
    int skip_pc;
    int has_wfast;
    int has_wslow;
    int dop_shift;
    uint32_t parts;
    int err;
} cpu_rd_rx_ctx;

static void cpu_rd_rx_worker(void *vctx, uint32_t idx)
{
    cpu_rd_rx_ctx *c = (cpu_rd_rx_ctx *)vctx;
    const uint32_t lo =
        (uint32_t)(((uint64_t)idx * (uint64_t)c->rx_count) / (uint64_t)c->parts);
    const uint32_t hi =
        (uint32_t)(((uint64_t)(idx + 1u) * (uint64_t)c->rx_count) /
                   (uint64_t)c->parts);
    if (lo >= hi) return;

    const uint32_t np = c->n_pulses;
    const uint32_t ns = c->n_samples;
    const uint32_t nfr = c->n_fft_r;
    const uint32_t nr = c->n_range;
    const uint32_t nd = c->n_doppler;
    const uint32_t half_d = c->dop_shift ? (nd >> 1u) : 0u;
    const size_t pc_elems = (size_t)np * (size_t)nr;
    const size_t fft_sz = nfr > nd ? (size_t)nfr : (size_t)nd;

    float *pc_re = (float *)malloc(pc_elems * sizeof(float));
    float *pc_im = (float *)malloc(pc_elems * sizeof(float));
    float *work = (float *)malloc(4u * fft_sz * sizeof(float));
    if (pc_re == NULL || pc_im == NULL || work == NULL) {
        free(pc_re);
        free(pc_im);
        free(work);
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    float *re = work;
    float *im = work + fft_sz;
    float *tr = work + 2u * fft_sz;
    float *ti = work + 3u * fft_sz;

    const size_t map_elems = (size_t)nd * (size_t)nr;
    float *acc = NULL;
    if (c->combine == BM_RF_RD_NONCOHERENT) {
        acc = c->part_maps + (size_t)idx * map_elems;
        memset(acc, 0, map_elems * sizeof(float));
    } else if (c->combine == BM_RF_RD_COHERENT) {
        acc = c->part_maps + (size_t)idx * (2u * map_elems);
        memset(acc, 0, 2u * map_elems * sizeof(float));
    }

    for (uint32_t rxi = lo; rxi < hi; rxi++) {
        const uint32_t rx = c->rx_start + rxi;
        const float *cpi_rx =
            c->cpi + (size_t)rx * (size_t)np * (size_t)ns * 2u;

        // Pass 1: Fast-time pulse compression (or direct windowed copy)
        for (uint32_t p = 0u; p < np; p++) {
            const float *xp = cpi_rx + (size_t)p * (size_t)ns * 2u;
            float *pr = pc_re + (size_t)p * (size_t)nr;
            float *pi = pc_im + (size_t)p * (size_t)nr;
            if (c->skip_pc) {
                for (uint32_t s = 0u; s < nr; s++) {
                    const float xr = xp[2u * s], xi = xp[2u * s + 1u];
                    if (!isfinite(xr) || !isfinite(xi)) {
                        atomic_record_err(&c->err, BM_ERR_NONFINITE);
                        goto cleanup;
                    }
                    const float wf = c->has_wfast ? c->w_fast[s] : 1.0f;
                    pr[s] = xr * wf;
                    pi[s] = xi * wf;
                }
            } else {
                for (uint32_t s = 0u; s < ns; s++) {
                    const float xr = xp[2u * s], xi = xp[2u * s + 1u];
                    if (!isfinite(xr) || !isfinite(xi)) {
                        atomic_record_err(&c->err, BM_ERR_NONFINITE);
                        goto cleanup;
                    }
                    const float wf = c->has_wfast ? c->w_fast[s] : 1.0f;
                    re[s] = xr * wf;
                    im[s] = xi * wf;
                }
                if (ns < nfr) {
                    memset(re + ns, 0, (size_t)(nfr - ns) * sizeof(float));
                    memset(im + ns, 0, (size_t)(nfr - ns) * sizeof(float));
                }
                rf_fft_1d_split_neon(re, im, tr, ti, nfr, 0);
                for (uint32_t k = 0u; k < nfr; k += 4u) {
                    const float32x4_t xr = vld1q_f32(re + k);
                    const float32x4_t xi = vld1q_f32(im + k);
                    const float32x4_t hr = vld1q_f32(c->h_re + k);
                    const float32x4_t hi_v = vld1q_f32(c->h_im + k);
                    vst1q_f32(re + k, vfmsq_f32(vmulq_f32(xr, hr), xi, hi_v));
                    vst1q_f32(im + k, vfmaq_f32(vmulq_f32(xr, hi_v), xi, hr));
                }
                rf_fft_1d_split_neon(re, im, tr, ti, nfr, 1);
                memcpy(pr, re, (size_t)nr * sizeof(float));
                memcpy(pi, im, (size_t)nr * sizeof(float));
            }
        }

        // Pass 2: Slow-time windowed Doppler FFT across each range bin
        float *per_rx_dst =
            c->combine == BM_RF_RD_PER_RX
                ? (c->rd_out + (size_t)rx * map_elems)
                : NULL;
        for (uint32_t r = 0u; r < nr; r++) {
            for (uint32_t p = 0u; p < np; p++) {
                const float ws = c->has_wslow ? c->w_slow[p] : 1.0f;
                const size_t pos = (size_t)p * (size_t)nr + r;
                re[p] = pc_re[pos] * ws;
                im[p] = pc_im[pos] * ws;
            }
            if (np < nd) {
                memset(re + np, 0, (size_t)(nd - np) * sizeof(float));
                memset(im + np, 0, (size_t)(nd - np) * sizeof(float));
            }
            rf_fft_1d_split_neon(re, im, tr, ti, nd, 0);

            if (c->combine == BM_RF_RD_PER_RX) {
                for (uint32_t d = 0u; d < nd; d++) {
                    const uint32_t dout = (d + half_d) & (nd - 1u);
                    const float dr_v = re[d], di_v = im[d];
                    const float pw = dr_v * dr_v + di_v * di_v;
                    if (!isfinite(pw)) {
                        atomic_record_err(&c->err, BM_ERR_NONFINITE);
                        goto cleanup;
                    }
                    per_rx_dst[(size_t)dout * (size_t)nr + r] = pw;
                }
            } else if (c->combine == BM_RF_RD_NONCOHERENT) {
                for (uint32_t d = 0u; d < nd; d++) {
                    const uint32_t dout = (d + half_d) & (nd - 1u);
                    const float dr_v = re[d], di_v = im[d];
                    const float pw = dr_v * dr_v + di_v * di_v;
                    if (!isfinite(pw)) {
                        atomic_record_err(&c->err, BM_ERR_NONFINITE);
                        goto cleanup;
                    }
                    acc[(size_t)dout * (size_t)nr + r] += pw;
                }
            } else {
                for (uint32_t d = 0u; d < nd; d++) {
                    const uint32_t dout = (d + half_d) & (nd - 1u);
                    const size_t o = ((size_t)dout * (size_t)nr + r) * 2u;
                    const float dr_v = re[d], di_v = im[d];
                    if (!isfinite(dr_v) || !isfinite(di_v)) {
                        atomic_record_err(&c->err, BM_ERR_NONFINITE);
                        goto cleanup;
                    }
                    acc[o] += dr_v;
                    acc[o + 1u] += di_v;
                }
            }
        }
    }

cleanup:
    free(pc_re);
    free(pc_im);
    free(work);
}

// Hidden helper: computes linear power (NONCOHERENT / PER_RX) or complex sum
// (COHERENT, 2 * nd * nr floats) over RX slice [rx_start, rx_end).
// When apply_output == 1, converts to final output format (power or log dB).
__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_range_doppler_rx_range(
    const float *cpi, const float *ref, float *rd_out,
    const bm_rf_range_doppler_params *params, uint32_t rx_start, uint32_t rx_end,
    int apply_output)
{
    if (rx_start >= rx_end) return BM_OK;
    rf_ensure_twiddles();
    const int skip_pc = (params->flags & BM_RF_FLAG_SKIP_PULSE_COMPRESS) != 0u;
    const uint32_t n_range =
        params->n_range == 0u ? params->n_samples : params->n_range;
    const uint32_t n_dop =
        params->n_doppler == 0u
            ? bm_rf_next_pow2(params->n_pulses, BM_RF_MIN_FFT)
            : params->n_doppler;
    uint32_t n_fft_r = 16u;
    if (!skip_pc) {
        const uint32_t need_r = params->n_samples > params->ref_len
                                    ? params->n_samples
                                    : params->ref_len;
        n_fft_r = params->n_fft_range == 0u
                      ? bm_rf_next_pow2(need_r, BM_RF_MIN_FFT)
                      : params->n_fft_range;
    }
    const float log_floor =
        params->log_floor > 0.0f ? params->log_floor : RF_DEFAULT_FLOOR_EPS;
    const uint32_t rx_cnt = rx_end - rx_start;
    const uint32_t parts = resolve_threads(params->threads, rx_cnt, 1u);
    const size_t map_elems = (size_t)n_dop * (size_t)n_range;

    float *h_re = NULL, *h_im = NULL, *w_fast = NULL, *w_slow = NULL;
    float *part_maps = NULL;
    const size_t aux_floats =
        (skip_pc ? 0u : 2u * (size_t)n_fft_r) + (size_t)params->n_samples +
        (size_t)params->n_pulses;
    float *aux = (float *)malloc((aux_floats > 0u ? aux_floats : 1u) *
                                 sizeof(float));
    if (aux == NULL) return BM_ERR_MEMORY;
    size_t pos = 0u;
    if (!skip_pc) {
        h_re = aux + pos;
        pos += n_fft_r;
        h_im = aux + pos;
        pos += n_fft_r;
        bm_status st = rf_prepare_ref_conj_spec(
            ref, params->ref_len, n_fft_r,
            (params->flags & BM_RF_FLAG_REF_IS_SPECTRUM) != 0u, h_re, h_im);
        if (st != BM_OK) {
            free(aux);
            return st;
        }
    }
    w_fast = aux + pos;
    pos += params->n_samples;
    w_slow = aux + pos;
    const int has_wfast = (params->fast_window != BM_RF_WIN_RECT);
    const int has_wslow = (params->slow_window != BM_RF_WIN_RECT);
    if (has_wfast) rf_build_window(w_fast, params->n_samples, params->fast_window);
    if (has_wslow) rf_build_window(w_slow, params->n_pulses, params->slow_window);

    if (params->combine != BM_RF_RD_PER_RX) {
        const size_t mult = params->combine == BM_RF_RD_COHERENT ? 2u : 1u;
        size_t pb = 0u;
        if (mul_ov_sz((size_t)parts, map_elems * mult, &pb) ||
            mul_ov_sz(pb, sizeof(float), &pb)) {
            free(aux);
            return BM_ERR_RANGE;
        }
        part_maps = (float *)calloc(1u, pb);
        if (part_maps == NULL) {
            free(aux);
            return BM_ERR_MEMORY;
        }
    }

    cpu_rd_rx_ctx ctx = {
        cpi,
        h_re,
        h_im,
        w_fast,
        w_slow,
        rd_out,
        part_maps,
        rx_start,
        rx_cnt,
        params->n_pulses,
        params->n_samples,
        n_fft_r,
        n_range,
        n_dop,
        params->combine,
        skip_pc,
        has_wfast,
        has_wslow,
        (params->flags & BM_RF_FLAG_DOPPLER_SHIFT) != 0u,
        parts,
        BM_OK};
    if (parts <= 1u) {
        cpu_rd_rx_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_rd_rx_worker, &ctx, parts);
    }
    bm_status st = (bm_status)__atomic_load_n(&ctx.err, __ATOMIC_RELAXED);
    if (st == BM_OK) {
        if (params->combine == BM_RF_RD_NONCOHERENT) {
            for (size_t i = 0u; i < map_elems; i++) {
                float s = 0.0f;
                for (uint32_t p = 0u; p < parts; p++) {
                    s += part_maps[(size_t)p * map_elems + i];
                }
                if (!isfinite(s)) {
                    st = BM_ERR_NONFINITE;
                    break;
                }
                if (apply_output && params->output == BM_RF_OUT_LOG_DB) {
                    rd_out[i] = 10.0f * log10f(s > log_floor ? s : log_floor);
                } else {
                    rd_out[i] = s;
                }
            }
        } else if (params->combine == BM_RF_RD_COHERENT) {
            for (size_t i = 0u; i < map_elems; i++) {
                float sr = 0.0f, si = 0.0f;
                for (uint32_t p = 0u; p < parts; p++) {
                    const size_t o = ((size_t)p * map_elems + i) * 2u;
                    sr += part_maps[o];
                    si += part_maps[o + 1u];
                }
                if (!isfinite(sr) || !isfinite(si)) {
                    st = BM_ERR_NONFINITE;
                    break;
                }
                if (apply_output) {
                    const float pw = sr * sr + si * si;
                    if (!isfinite(pw)) {
                        st = BM_ERR_NONFINITE;
                        break;
                    }
                    rd_out[i] =
                        params->output == BM_RF_OUT_LOG_DB
                            ? (10.0f * log10f(pw > log_floor ? pw : log_floor))
                            : pw;
                } else {
                    rd_out[2u * i] = sr;
                    rd_out[2u * i + 1u] = si;
                }
            }
        } else if (apply_output && params->output == BM_RF_OUT_LOG_DB) {
            const size_t tot = (size_t)rx_cnt * map_elems;
            float *dst = rd_out + (size_t)rx_start * map_elems;
            for (size_t i = 0u; i < tot; i++) {
                const float pw = dst[i];
                dst[i] = 10.0f * log10f(pw > log_floor ? pw : log_floor);
            }
        }
    }
    free(part_maps);
    free(aux);
    return st;
}

bm_status bm_cpu_rf_range_doppler_f32(const float *cpi, const float *ref,
                                      float *rd_out,
                                      const bm_rf_range_doppler_params *params,
                                      bm_rf_info *info)
{
    bm_status st = bm_rf_range_doppler_params_check(params);
    if (st != BM_OK) return st;
    const int skip_pc = (params->flags & BM_RF_FLAG_SKIP_PULSE_COMPRESS) != 0u;
    if (cpi == NULL || rd_out == NULL || (!skip_pc && ref == NULL) ||
        (skip_pc && ref != NULL)) {
        return BM_ERR_ARG;
    }

    const uint32_t n_range =
        params->n_range == 0u ? params->n_samples : params->n_range;
    const uint32_t n_dop =
        params->n_doppler == 0u
            ? bm_rf_next_pow2(params->n_pulses, BM_RF_MIN_FFT)
            : params->n_doppler;
    const size_t cpi_b = (size_t)params->n_rx * (size_t)params->n_pulses *
                         (size_t)params->n_samples * 8u;
    const size_t ref_b = (size_t)params->ref_len * 8u;
    const size_t maps =
        params->combine == BM_RF_RD_PER_RX ? (size_t)params->n_rx : 1u;
    const size_t out_b = maps * (size_t)n_dop * (size_t)n_range * sizeof(float);
    if (ptrs_overlap(rd_out, out_b, cpi, cpi_b) ||
        (!skip_pc && ptrs_overlap(rd_out, out_b, ref, ref_b))) {
        return BM_ERR_ARG;
    }

    st = bm_cpu_rf_range_doppler_rx_range(cpi, ref, rd_out, params, 0u,
                                          params->n_rx, 1);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_rx;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 2. 2D Constant False Alarm Rate Target Detector (CA, OS, GO, SO)
// ---------------------------------------------------------------------------

static inline int cfar_mirror_idx(int idx, int n)
{
    if (n <= 1) return 0;
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return idx;
}

static inline int cfar_wrap_idx(int idx, int n)
{
    int r = idx % n;
    return r < 0 ? r + n : r;
}

// Exact O(1)-per-cell 2D integral table over padded map
// height = D + 2*hd, width = R + 2*hr, using double for exact cancellation-free
// box sums even on high dynamic range radar maps.
static inline double cfar_rect_sum(const double *sat, uint32_t sat_w,
                                   uint32_t y0, uint32_t x0, uint32_t y1,
                                   uint32_t x1)
{
    return sat[(size_t)(y1 + 1u) * sat_w + (x1 + 1u)] -
           sat[(size_t)y0 * sat_w + (x1 + 1u)] -
           sat[(size_t)(y1 + 1u) * sat_w + x0] + sat[(size_t)y0 * sat_w + x0];
}

// Exact top-m / bottom-m order-statistic selection for OS-CFAR.
static float cfar_select_os(const float *vals, uint32_t n, uint32_t k)
{
    const uint32_t from_top = n - 1u - k;
    if (from_top < 16u && from_top <= k) {
        // Maintain (from_top + 1) largest values sorted ascending: top[0] is answer.
        const uint32_t m = from_top + 1u;
        float top[16];
        for (uint32_t i = 0u; i < m; i++) top[i] = -INFINITY;
        for (uint32_t i = 0u; i < n; i++) {
            const float v = vals[i];
            if (v > top[0]) {
                uint32_t j = 0u;
                while (j + 1u < m && v > top[j + 1u]) {
                    top[j] = top[j + 1u];
                    j++;
                }
                top[j] = v;
            }
        }
        return top[0];
    }
    if (k < 16u) {
        // Maintain (k + 1) smallest values sorted descending: bot[0] is answer.
        const uint32_t m = k + 1u;
        float bot[16];
        for (uint32_t i = 0u; i < m; i++) bot[i] = INFINITY;
        for (uint32_t i = 0u; i < n; i++) {
            const float v = vals[i];
            if (v < bot[0]) {
                uint32_t j = 0u;
                while (j + 1u < m && v < bot[j + 1u]) {
                    bot[j] = bot[j + 1u];
                    j++;
                }
                bot[j] = v;
            }
        }
        return bot[0];
    }
    // General iterative Floyd-Rivest / Hoare quickselect on local copy (n <= 256).
    float a[BM_RF_CFAR_OS_MAX_TRAIN];
    memcpy(a, vals, (size_t)n * sizeof(float));
    uint32_t lo = 0u, hi = n - 1u;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (a[mid] < a[lo]) { float t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
        if (a[hi] < a[lo]) { float t = a[lo]; a[lo] = a[hi]; a[hi] = t; }
        if (a[mid] < a[hi]) { float t = a[mid]; a[mid] = a[hi]; a[hi] = t; }
        const float piv = a[hi];
        uint32_t i = lo;
        for (uint32_t j = lo; j < hi; j++) {
            if (a[j] < piv) {
                float t = a[i]; a[i] = a[j]; a[j] = t;
                i++;
            }
        }
        float t = a[i]; a[i] = a[hi]; a[hi] = t;
        if (i == k) return a[i];
        if (i < k) lo = i + 1u;
        else hi = i - 1u;
    }
    return a[lo];
}

static inline int cfar_is_nms_peak(const float *pmap, uint32_t D, uint32_t R,
                                   uint32_t d, uint32_t r, float p_cut)
{
    for (int dd = -1; dd <= 1; dd++) {
        const uint32_t nd = (uint32_t)cfar_wrap_idx((int)d + dd, (int)D);
        for (int dr = -1; dr <= 1; dr++) {
            if (dd == 0 && dr == 0) continue;
            const int rr = (int)r + dr;
            if (rr < 0 || rr >= (int)R) continue;
            const float pn = pmap[(size_t)nd * (size_t)R + (uint32_t)rr];
            if (dd < 0 || (dd == 0 && dr < 0)) {
                if (!(p_cut > pn)) return 0;
            } else {
                if (!(p_cut >= pn)) return 0;
            }
        }
    }
    return 1;
}

typedef struct cpu_cfar_ctx {
    const float *power;
    uint8_t *mask;
    float *thresh;
    bm_rf_cfar_det *dets;
    uint32_t *per_map_counts;
    bm_rf_cfar_det **per_map_dets;
    uint32_t *per_map_caps;
    const bm_rf_cfar2d_params *params;
    uint32_t m_start;
    uint32_t m_count;
    uint32_t parts;
    int collect_dets;
    int err;
} cpu_cfar_ctx;

static void cpu_cfar_worker(void *vctx, uint32_t idx)
{
    cpu_cfar_ctx *c = (cpu_cfar_ctx *)vctx;
    const uint32_t chunk = (c->m_count + c->parts - 1u) / c->parts;
    const uint32_t lo = idx * chunk;
    if (lo >= c->m_count) return;
    const uint32_t hi = (lo + chunk < c->m_count) ? (lo + chunk) : c->m_count;

    const bm_rf_cfar2d_params *P = c->params;
    const uint32_t D = P->n_doppler;
    const uint32_t R = P->n_range;
    const uint32_t gd = P->guard_doppler;
    const uint32_t gr = P->guard_range;
    const uint32_t td = P->train_doppler;
    const uint32_t tr = P->train_range;
    const uint32_t hd = gd + td;
    const uint32_t hr = gr + tr;
    const uint32_t n_train = bm_rf_cfar2d_train_count(gd, gr, td, tr);
    const double inv_train = 1.0 / (double)n_train;
    const float alpha = P->alpha;
    const int nms = (P->flags & BM_RF_FLAG_CFAR_NMS_3X3) != 0u;
    const int zero_bc = (P->range_bc == BM_RF_RANGE_BC_ZERO);
    const size_t map_elems = (size_t)D * (size_t)R;

    const uint32_t pad_h = D + 2u * hd;
    const uint32_t pad_w = R + 2u * hr;
    double *sat = NULL;
    float *pad_map = NULL;
    if (P->method == BM_RF_CFAR_OS) {
        pad_map = (float *)malloc((size_t)pad_h * (size_t)pad_w * sizeof(float));
        if (pad_map == NULL) {
            atomic_record_err(&c->err, BM_ERR_MEMORY);
            return;
        }
    } else {
        sat = (double *)malloc((size_t)(pad_h + 1u) * (size_t)(pad_w + 1u) *
                               sizeof(double));
        if (sat == NULL) {
            atomic_record_err(&c->err, BM_ERR_MEMORY);
            return;
        }
    }

    const uint32_t lr_cnt = tr * (2u * hd + 1u);
    const uint32_t tb_cnt = td * (2u * hr + 1u);
    const double inv_lr = lr_cnt > 0u ? (1.0 / (double)lr_cnt) : 0.0;
    const double inv_tb = tb_cnt > 0u ? (1.0 / (double)tb_cnt) : 0.0;

    for (uint32_t mi = lo; mi < hi; mi++) {
        const uint32_t m = c->m_start + mi;
        const float *pmap = c->power + (size_t)m * map_elems;
        uint8_t *mmap =
            c->mask != NULL ? (c->mask + (size_t)m * map_elems) : NULL;
        float *tmap =
            c->thresh != NULL ? (c->thresh + (size_t)m * map_elems) : NULL;

        // Validate input map finiteness & non-negativity.
        for (size_t k = 0u; k < map_elems; k++) {
            const float v = pmap[k];
            if (!isfinite(v)) {
                atomic_record_err(&c->err, BM_ERR_NONFINITE);
                goto cleanup;
            }
            if (v < 0.0f) {
                atomic_record_err(&c->err, BM_ERR_RANGE);
                goto cleanup;
            }
        }

        if (P->method == BM_RF_CFAR_OS) {
            for (uint32_t py = 0u; py < pad_h; py++) {
                const uint32_t sd =
                    (uint32_t)cfar_wrap_idx((int)py - (int)hd, (int)D);
                const float *srow = pmap + (size_t)sd * (size_t)R;
                float *drow = pad_map + (size_t)py * (size_t)pad_w;
                for (uint32_t px = 0u; px < pad_w; px++) {
                    const int sr = (int)px - (int)hr;
                    if (sr < 0 || sr >= (int)R) {
                        drow[px] =
                            zero_bc ? 0.0f
                                    : srow[cfar_mirror_idx(sr, (int)R)];
                    } else {
                        drow[px] = srow[sr];
                    }
                }
            }
        } else {
            const uint32_t sat_w = pad_w + 1u;
            memset(sat, 0, (size_t)sat_w * sizeof(double));
            for (uint32_t py = 0u; py < pad_h; py++) {
                const uint32_t sd =
                    (uint32_t)cfar_wrap_idx((int)py - (int)hd, (int)D);
                const float *srow = pmap + (size_t)sd * (size_t)R;
                double *dst = sat + (size_t)(py + 1u) * sat_w;
                const double *prv = sat + (size_t)py * sat_w;
                dst[0] = 0.0;
                double run = 0.0;
                for (uint32_t px = 0u; px < pad_w; px++) {
                    const int sr = (int)px - (int)hr;
                    double v = 0.0;
                    if (sr < 0 || sr >= (int)R) {
                        v = zero_bc ? 0.0
                                    : (double)srow[cfar_mirror_idx(sr, (int)R)];
                    } else {
                        v = (double)srow[sr];
                    }
                    run += v;
                    dst[px + 1u] = prv[px + 1u] + run;
                }
            }
        }

        uint32_t m_cnt = 0u;
        bm_rf_cfar_det *md = NULL;
        uint32_t m_cap = 0u;
        const uint32_t sat_w = pad_w + 1u;
        float ring[BM_RF_CFAR_OS_MAX_TRAIN];

        for (uint32_t d = 0u; d < D; d++) {
            for (uint32_t r = 0u; r < R; r++) {
                float noise_est = 0.0f;
                if (P->method == BM_RF_CFAR_CA) {
                    const double outer = cfar_rect_sum(
                        sat, sat_w, d, r, d + 2u * hd, r + 2u * hr);
                    const double inner = cfar_rect_sum(
                        sat, sat_w, d + td, r + tr, d + td + 2u * gd,
                        r + tr + 2u * gr);
                    double diff = outer - inner;
                    if (diff < 0.0) diff = 0.0;
                    noise_est = (float)(diff * inv_train);
                } else if (P->method == BM_RF_CFAR_GO ||
                           P->method == BM_RF_CFAR_SO) {
                    const int is_go = (P->method == BM_RF_CFAR_GO);
                    double best = is_go ? -1.0 : INFINITY;
                    if (tr > 0u) {
                        const double ml =
                            cfar_rect_sum(sat, sat_w, d, r, d + 2u * hd,
                                          r + tr - 1u) *
                            inv_lr;
                        const double mr =
                            cfar_rect_sum(sat, sat_w, d, r + hr + gr + 1u,
                                          d + 2u * hd, r + 2u * hr) *
                            inv_lr;
                        if (is_go) {
                            if (ml > best) best = ml;
                            if (mr > best) best = mr;
                        } else {
                            if (ml < best) best = ml;
                            if (mr < best) best = mr;
                        }
                    }
                    if (td > 0u) {
                        const double mt =
                            cfar_rect_sum(sat, sat_w, d, r, d + td - 1u,
                                          r + 2u * hr) *
                            inv_tb;
                        const double mb =
                            cfar_rect_sum(sat, sat_w, d + hd + gd + 1u, r,
                                          d + 2u * hd, r + 2u * hr) *
                            inv_tb;
                        if (is_go) {
                            if (mt > best) best = mt;
                            if (mb > best) best = mb;
                        } else {
                            if (mt < best) best = mt;
                            if (mb < best) best = mb;
                        }
                    }
                    if (best < 0.0) best = 0.0;
                    noise_est = (float)best;
                } else {
                    uint32_t cnt = 0u;
                    const uint32_t y_base = d;
                    const uint32_t x_base = r;
                    for (uint32_t dy = 0u; dy <= 2u * hd; dy++) {
                        const int in_gd = (dy >= td && dy <= td + 2u * gd);
                        const float *prow =
                            pad_map + (size_t)(y_base + dy) * pad_w + x_base;
                        if (!in_gd) {
                            for (uint32_t dx = 0u; dx <= 2u * hr; dx++) {
                                ring[cnt++] = prow[dx];
                            }
                        } else {
                            for (uint32_t dx = 0u; dx < tr; dx++) {
                                ring[cnt++] = prow[dx];
                            }
                            for (uint32_t dx = tr + 2u * gr + 1u;
                                 dx <= 2u * hr; dx++) {
                                ring[cnt++] = prow[dx];
                            }
                        }
                    }
                    noise_est = cfar_select_os(ring, cnt, P->os_rank);
                }

                const float thr = alpha * noise_est;
                if (!isfinite(thr)) {
                    free(md);
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    goto cleanup;
                }
                const size_t idx_c = (size_t)d * (size_t)R + r;
                const float p_cut = pmap[idx_c];
                if (tmap != NULL) tmap[idx_c] = thr;

                uint8_t hit = (p_cut > thr) ? 1u : 0u;
                if (hit && nms) {
                    hit = cfar_is_nms_peak(pmap, D, R, d, r, p_cut) ? 1u : 0u;
                }
                if (mmap != NULL) mmap[idx_c] = hit;
                if (hit) {
                    if (c->collect_dets && m_cnt < P->max_dets) {
                        if (m_cnt == m_cap) {
                            uint32_t ncap = m_cap == 0u ? 64u : m_cap * 2u;
                            if (ncap > P->max_dets) ncap = P->max_dets;
                            bm_rf_cfar_det *nd = (bm_rf_cfar_det *)realloc(
                                md, (size_t)ncap * sizeof(bm_rf_cfar_det));
                            if (nd == NULL) {
                                free(md);
                                atomic_record_err(&c->err, BM_ERR_MEMORY);
                                goto cleanup;
                            }
                            md = nd;
                            m_cap = ncap;
                        }
                        const float denom =
                            noise_est > 1.0e-30f ? noise_est : 1.0e-30f;
                        const float snr = p_cut / denom;
                        md[m_cnt].map_idx = m;
                        md[m_cnt].doppler_idx = d;
                        md[m_cnt].range_idx = r;
                        md[m_cnt].power = p_cut;
                        md[m_cnt].snr = isfinite(snr) ? snr : 1.0e30f;
                    }
                    m_cnt++;
                }
            }
        }
        c->per_map_counts[mi] = m_cnt;
        if (c->collect_dets) {
            c->per_map_dets[mi] = md;
            c->per_map_caps[mi] = m_cnt < P->max_dets ? m_cnt : P->max_dets;
        }
    }

cleanup:
    free(sat);
    free(pad_map);
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_cfar2d_map_range(
    const float *power_maps, uint8_t *det_mask_out, float *threshold_out,
    bm_rf_cfar_det *dets_out, uint32_t *det_count_out,
    const bm_rf_cfar2d_params *params, uint32_t m_start, uint32_t m_end)
{
    if (m_start >= m_end) {
        if (det_count_out != NULL) *det_count_out = 0u;
        return BM_OK;
    }
    const uint32_t m_cnt = m_end - m_start;
    const int collect = (dets_out != NULL && params->max_dets > 0u);
    uint32_t *pm_cnt = (uint32_t *)calloc(m_cnt, sizeof(uint32_t));
    bm_rf_cfar_det **pm_dets =
        collect ? (bm_rf_cfar_det **)calloc(m_cnt, sizeof(bm_rf_cfar_det *))
                : NULL;
    uint32_t *pm_caps =
        collect ? (uint32_t *)calloc(m_cnt, sizeof(uint32_t)) : NULL;
    if (pm_cnt == NULL || (collect && (pm_dets == NULL || pm_caps == NULL))) {
        free(pm_cnt);
        free(pm_dets);
        free(pm_caps);
        return BM_ERR_MEMORY;
    }

    const uint32_t parts = resolve_threads(params->threads, m_cnt, 1u);
    cpu_cfar_ctx ctx = {power_maps, det_mask_out, threshold_out, dets_out,
                        pm_cnt,     pm_dets,      pm_caps,       params,
                        m_start,    m_cnt,        parts,         collect,
                        BM_OK};
    if (parts <= 1u) {
        cpu_cfar_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_cfar_worker, &ctx, parts);
    }
    bm_status st = (bm_status)__atomic_load_n(&ctx.err, __ATOMIC_RELAXED);

    uint64_t total_dets = 0ull;
    uint32_t written = 0u;
    for (uint32_t i = 0u; i < m_cnt; i++) {
        total_dets += pm_cnt[i];
        if (st == BM_OK && collect && pm_dets[i] != NULL) {
            const uint32_t avail = pm_caps[i];
            const uint32_t room =
                written < params->max_dets ? (params->max_dets - written) : 0u;
            const uint32_t take = avail < room ? avail : room;
            if (take > 0u) {
                memcpy(dets_out + written, pm_dets[i],
                       (size_t)take * sizeof(bm_rf_cfar_det));
                written += take;
            }
        }
        if (collect) free(pm_dets[i]);
    }
    free(pm_cnt);
    free(pm_dets);
    free(pm_caps);
    if (st == BM_OK && det_count_out != NULL) {
        *det_count_out =
            total_dets > UINT32_MAX ? UINT32_MAX : (uint32_t)total_dets;
    }
    return st;
}

bm_status bm_cpu_rf_cfar2d_f32(const float *power_maps, uint8_t *det_mask_out,
                               float *threshold_out, bm_rf_cfar_det *dets_out,
                               uint32_t *det_count_out,
                               const bm_rf_cfar2d_params *params,
                               bm_rf_info *info)
{
    bm_status st = bm_rf_cfar2d_params_check(params);
    if (st != BM_OK) return st;
    if (power_maps == NULL) return BM_ERR_ARG;
    if (det_mask_out == NULL && threshold_out == NULL && dets_out == NULL &&
        det_count_out == NULL) {
        return BM_ERR_ARG;
    }
    if (dets_out != NULL && (det_count_out == NULL || params->max_dets == 0u)) {
        return BM_ERR_ARG;
    }

    const size_t cells = (size_t)params->n_maps * (size_t)params->n_doppler *
                         (size_t)params->n_range;
    const size_t p_b = cells * sizeof(float);
    const size_t m_b = det_mask_out != NULL ? cells : 0u;
    const size_t t_b = threshold_out != NULL ? p_b : 0u;
    const size_t d_b =
        dets_out != NULL ? (size_t)params->max_dets * sizeof(bm_rf_cfar_det)
                         : 0u;
    const size_t c_b = det_count_out != NULL ? sizeof(uint32_t) : 0u;

    const void *outs[4] = {det_mask_out, threshold_out, dets_out,
                           det_count_out};
    const size_t olens[4] = {m_b, t_b, d_b, c_b};
    for (int i = 0; i < 4; i++) {
        if (olens[i] == 0u) continue;
        if (ptrs_overlap(outs[i], olens[i], power_maps, p_b)) return BM_ERR_ARG;
        for (int j = i + 1; j < 4; j++) {
            if (olens[j] == 0u) continue;
            if (ptrs_overlap(outs[i], olens[i], outs[j], olens[j])) {
                return BM_ERR_ARG;
            }
        }
    }

    uint32_t det_cnt = 0u;
    st = bm_cpu_rf_cfar2d_map_range(power_maps, det_mask_out, threshold_out,
                                    dets_out, &det_cnt, params, 0u,
                                    params->n_maps);
    if (st == BM_OK) {
        if (det_count_out != NULL) *det_count_out = det_cnt;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = params->n_maps;
            info->det_count = det_cnt;
        }
    }
    return st;
}

// ---------------------------------------------------------------------------
// 3a. Zero-Materialization 3D Delay-and-Sum (DAS) Beamforming (NEON 4-Wide)
// ---------------------------------------------------------------------------

static inline int das_clamp_i(int v, int hi)
{
    if (v < 0) return 0;
    return v > hi ? hi : v;
}

static inline float das_sample_real(const float *row, uint32_t n_samples,
                                    float s, bm_rf_das_interp interp)
{
    const float max_s = (float)(n_samples - 1u);
    if (s < 0.0f || s > max_s) return 0.0f;
    // Pre-clamp before float-to-int cast to stay 100% UBSan-clean.
    const float fl = floorf(s);
    const float cl = fl < 0.0f ? 0.0f : (fl > max_s ? max_s : fl);
    const int i0 = (int)cl;
    const float f = s - (float)i0;
    if (interp == BM_RF_INTERP_LINEAR) {
        const int i1 = i0 + 1 < (int)n_samples ? i0 + 1 : (int)n_samples - 1;
        return (1.0f - f) * row[i0] + f * row[i1];
    }
    const int hi = (int)n_samples - 1;
    const float y0 = row[das_clamp_i(i0 - 1, hi)];
    const float y1 = row[das_clamp_i(i0, hi)];
    const float y2 = row[das_clamp_i(i0 + 1, hi)];
    const float y3 = row[das_clamp_i(i0 + 2, hi)];
    const float w0 = ((-0.5f * f + 1.0f) * f - 0.5f) * f;
    const float w1 = ((1.5f * f - 2.5f) * f) * f + 1.0f;
    const float w2 = ((-1.5f * f + 2.0f) * f + 0.5f) * f;
    const float w3 = ((0.5f * f - 0.5f) * f) * f;
    return w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;
}

static inline void das_sample_cplx(const float *row, uint32_t n_samples,
                                   float s, bm_rf_das_interp interp,
                                   float *out_r, float *out_i)
{
    const float max_s = (float)(n_samples - 1u);
    if (s < 0.0f || s > max_s) {
        *out_r = 0.0f;
        *out_i = 0.0f;
        return;
    }
    const float fl = floorf(s);
    const float cl = fl < 0.0f ? 0.0f : (fl > max_s ? max_s : fl);
    const int i0 = (int)cl;
    const float f = s - (float)i0;
    if (interp == BM_RF_INTERP_LINEAR) {
        const int i1 = i0 + 1 < (int)n_samples ? i0 + 1 : (int)n_samples - 1;
        const float omf = 1.0f - f;
        *out_r = omf * row[2 * i0] + f * row[2 * i1];
        *out_i = omf * row[2 * i0 + 1] + f * row[2 * i1 + 1];
        return;
    }
    const int hi = (int)n_samples - 1;
    const int im1 = das_clamp_i(i0 - 1, hi);
    const int ip0 = das_clamp_i(i0, hi);
    const int ip1 = das_clamp_i(i0 + 1, hi);
    const int ip2 = das_clamp_i(i0 + 2, hi);
    const float w0 = ((-0.5f * f + 1.0f) * f - 0.5f) * f;
    const float w1 = ((1.5f * f - 2.5f) * f) * f + 1.0f;
    const float w2 = ((-1.5f * f + 2.0f) * f + 0.5f) * f;
    const float w3 = ((0.5f * f - 0.5f) * f) * f;
    *out_r = w0 * row[2 * im1] + w1 * row[2 * ip0] + w2 * row[2 * ip1] +
             w3 * row[2 * ip2];
    *out_i = w0 * row[2 * im1 + 1] + w1 * row[2 * ip0 + 1] +
             w2 * row[2 * ip1 + 1] + w3 * row[2 * ip2 + 1];
}

typedef struct cpu_das_ctx {
    const float *rx_data;
    const float *rx_pos;
    const float *focal_pts;
    const float *apod;
    float *out;
    const bm_rf_das_params *params;
    uint32_t p_start;
    uint32_t p_count;
    uint32_t parts;
    int err;
} cpu_das_ctx;

static void cpu_das_worker(void *vctx, uint32_t idx)
{
    cpu_das_ctx *c = (cpu_das_ctx *)vctx;
    const uint32_t chunk = (c->p_count + c->parts - 1u) / c->parts;
    const uint32_t lo = idx * chunk;
    if (lo >= c->p_count) return;
    const uint32_t hi = (lo + chunk < c->p_count) ? (lo + chunk) : c->p_count;

    const bm_rf_das_params *P = c->params;
    const uint32_t n_rx = P->n_rx;
    const uint32_t ns = P->n_samples;
    const float inv_c = (float)(1.0 / (double)P->c_sound);
    const float inv_c_fs = (float)((double)P->fs / (double)P->c_sound);
    const float t0_fs = (float)((double)P->t0 * (double)P->fs);
    const float two_pi_fc = (float)(RF_TWO_PI * (double)P->f_carrier);
    const int has_demod =
        (P->signal_kind == BM_RF_SIGNAL_COMPLEX && P->f_carrier != 0.0f);
    const int two_way = (P->flags & BM_RF_FLAG_DAS_TWO_WAY) != 0u;
    const int per_pt_apod = (P->flags & BM_RF_FLAG_PER_POINT_APOD) != 0u;
    const float txx = P->tx_pos[0], txy = P->tx_pos[1], txz = P->tx_pos[2];

    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const float32x4_t v_inv_c_fs = vdupq_n_f32(inv_c_fs);
    const float32x4_t v_t0_fs = vdupq_n_f32(t0_fs);
    const float32x4_t v_txx = vdupq_n_f32(txx);
    const float32x4_t v_txy = vdupq_n_f32(txy);
    const float32x4_t v_txz = vdupq_n_f32(txz);

    uint32_t pi = lo;
    // Fast 4-point NEON path for real RF (and complex without demod)
    if (P->signal_kind == BM_RF_SIGNAL_REAL) {
        for (; pi + 4u <= hi; pi += 4u) {
            const uint32_t p0 = c->p_start + pi;
            float px_a[4], py_a[4], pz_a[4];
            for (uint32_t u = 0u; u < 4u; u++) {
                const float *pt = c->focal_pts + (size_t)(p0 + u) * 3u;
                px_a[u] = pt[0];
                py_a[u] = pt[1];
                pz_a[u] = pt[2];
            }
            const float32x4_t px = vld1q_f32(px_a);
            const float32x4_t py = vld1q_f32(py_a);
            const float32x4_t pz = vld1q_f32(pz_a);
            uint32x4_t bad_v = vceqq_u32(
                vandq_u32(vreinterpretq_u32_f32(px), exp_m), exp_m);
            bad_v = vorrq_u32(
                bad_v, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(py), exp_m),
                                 exp_m));
            bad_v = vorrq_u32(
                bad_v, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(pz), exp_m),
                                 exp_m));
            if (vmaxvq_u32(bad_v) != 0u) {
                atomic_record_err(&c->err, BM_ERR_NONFINITE);
                return;
            }
            float32x4_t d_tx = vdupq_n_f32(0.0f);
            if (two_way) {
                const float32x4_t dx = vsubq_f32(px, v_txx);
                const float32x4_t dy = vsubq_f32(py, v_txy);
                const float32x4_t dz = vsubq_f32(pz, v_txz);
                d_tx = vsqrtq_f32(
                    vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz));
            }
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t r = 0u; r < n_rx; r++) {
                const float *rp = c->rx_pos + (size_t)r * 3u;
                const float32x4_t dx = vsubq_f32(px, vdupq_n_f32(rp[0]));
                const float32x4_t dy = vsubq_f32(py, vdupq_n_f32(rp[1]));
                const float32x4_t dz = vsubq_f32(pz, vdupq_n_f32(rp[2]));
                const float32x4_t dist = vaddq_f32(
                    d_tx,
                    vsqrtq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy),
                                         dz, dz)));
                const float32x4_t sv =
                    vfmsq_f32(vmulq_f32(dist, v_inv_c_fs), v_t0_fs,
                              vdupq_n_f32(1.0f));
                float s_a[4];
                vst1q_f32(s_a, sv);
                const float *row = c->rx_data + (size_t)r * (size_t)ns;
                for (uint32_t u = 0u; u < 4u; u++) {
                    if (!isfinite(s_a[u])) {
                        atomic_record_err(&c->err, BM_ERR_NONFINITE);
                        return;
                    }
                    const float w =
                        c->apod == NULL
                            ? 1.0f
                            : (per_pt_apod
                                   ? c->apod[(size_t)(p0 + u) * (size_t)n_rx + r]
                                   : c->apod[r]);
                    if (!isfinite(w)) {
                        atomic_record_err(&c->err, BM_ERR_NONFINITE);
                        return;
                    }
                    acc[u] += w * das_sample_real(row, ns, s_a[u], P->interp);
                }
            }
            for (uint32_t u = 0u; u < 4u; u++) {
                if (!isfinite(acc[u])) {
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    return;
                }
                c->out[p0 + u] = acc[u];
            }
        }
    }

    // Tail (or COMPLEX) loop
    for (; pi < hi; pi++) {
        const uint32_t p = c->p_start + pi;
        const float *pt = c->focal_pts + (size_t)p * 3u;
        const float px = pt[0], py = pt[1], pz = pt[2];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) {
            atomic_record_err(&c->err, BM_ERR_NONFINITE);
            return;
        }
        float d_tx = 0.0f;
        if (two_way) {
            const float dx = px - txx, dy = py - txy, dz = pz - txz;
            d_tx = sqrtf(dx * dx + dy * dy + dz * dz);
        }
        if (P->signal_kind == BM_RF_SIGNAL_REAL) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < n_rx; r++) {
                const float *rp = c->rx_pos + (size_t)r * 3u;
                const float dx = px - rp[0], dy = py - rp[1], dz = pz - rp[2];
                const float dist = d_tx + sqrtf(dx * dx + dy * dy + dz * dz);
                const float s = dist * inv_c_fs - t0_fs;
                if (!isfinite(s)) {
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    return;
                }
                const float w =
                    c->apod == NULL
                        ? 1.0f
                        : (per_pt_apod ? c->apod[(size_t)p * (size_t)n_rx + r]
                                       : c->apod[r]);
                if (!isfinite(w)) {
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    return;
                }
                acc += w * das_sample_real(c->rx_data + (size_t)r * (size_t)ns,
                                           ns, s, P->interp);
            }
            if (!isfinite(acc)) {
                atomic_record_err(&c->err, BM_ERR_NONFINITE);
                return;
            }
            c->out[p] = acc;
        } else {
            float ar = 0.0f, ai = 0.0f;
            for (uint32_t r = 0u; r < n_rx; r++) {
                const float *rp = c->rx_pos + (size_t)r * 3u;
                const float dx = px - rp[0], dy = py - rp[1], dz = pz - rp[2];
                const float dist = d_tx + sqrtf(dx * dx + dy * dy + dz * dz);
                const float tau = dist * inv_c;
                const float s = dist * inv_c_fs - t0_fs;
                if (!isfinite(s) || !isfinite(tau)) {
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    return;
                }
                const float w =
                    c->apod == NULL
                        ? 1.0f
                        : (per_pt_apod ? c->apod[(size_t)p * (size_t)n_rx + r]
                                       : c->apod[r]);
                if (!isfinite(w)) {
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    return;
                }
                float vr = 0.0f, vi = 0.0f;
                das_sample_cplx(c->rx_data + (size_t)r * (size_t)ns * 2u, ns, s,
                                P->interp, &vr, &vi);
                if (has_demod) {
                    const float ph = two_pi_fc * tau;
                    const float cs = cosf(ph), sn = sinf(ph);
                    const float nr = vr * cs - vi * sn;
                    const float ni = vr * sn + vi * cs;
                    vr = nr;
                    vi = ni;
                }
                ar += w * vr;
                ai += w * vi;
            }
            if (!isfinite(ar) || !isfinite(ai)) {
                atomic_record_err(&c->err, BM_ERR_NONFINITE);
                return;
            }
            c->out[2u * p] = ar;
            c->out[2u * p + 1u] = ai;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_das_pts_range(
    const float *rx_data, const float *rx_pos, const float *focal_pts,
    const float *apod, float *out, const bm_rf_das_params *params,
    uint32_t p_start, uint32_t p_end)
{
    if (p_start >= p_end) return BM_OK;
    // Validate rx_data, rx_pos, and shared apod finiteness up front once.
    const size_t rx_floats = (size_t)params->n_rx * (size_t)params->n_samples *
                             (params->signal_kind == BM_RF_SIGNAL_COMPLEX ? 2u
                                                                          : 1u);
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    size_t i = 0u;
    for (; i + 4u <= rx_floats; i += 4u) {
        const uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(rx_data + i));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(u, exp_m), exp_m));
    }
    if (vmaxvq_u32(bad) != 0u) return BM_ERR_NONFINITE;
    for (; i < rx_floats; i++) {
        if (!isfinite(rx_data[i])) return BM_ERR_NONFINITE;
    }
    for (size_t k = 0u; k < (size_t)params->n_rx * 3u; k++) {
        if (!isfinite(rx_pos[k])) return BM_ERR_NONFINITE;
    }
    if (apod != NULL && (params->flags & BM_RF_FLAG_PER_POINT_APOD) == 0u) {
        for (uint32_t r = 0u; r < params->n_rx; r++) {
            if (!isfinite(apod[r])) return BM_ERR_NONFINITE;
        }
    }

    const uint32_t p_cnt = p_end - p_start;
    const uint32_t parts = resolve_threads(params->threads, p_cnt, 16u);
    cpu_das_ctx ctx = {rx_data, rx_pos, focal_pts, apod, out, params,
                       p_start, p_cnt,  parts,     BM_OK};
    if (parts <= 1u) {
        cpu_das_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_das_worker, &ctx, parts);
    }
    return (bm_status)__atomic_load_n(&ctx.err, __ATOMIC_RELAXED);
}

bm_status bm_cpu_rf_beamform_das_f32(const float *rx_data, const float *rx_pos,
                                     const float *focal_pts, const float *apod,
                                     float *out, const bm_rf_das_params *params,
                                     bm_rf_info *info)
{
    bm_status st = bm_rf_das_params_check(params);
    if (st != BM_OK) return st;
    if (rx_data == NULL || rx_pos == NULL || focal_pts == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t el_b = params->signal_kind == BM_RF_SIGNAL_COMPLEX ? 8u : 4u;
    const size_t rx_b = (size_t)params->n_rx * (size_t)params->n_samples * el_b;
    const size_t pos_b = (size_t)params->n_rx * 3u * sizeof(float);
    const size_t pts_b = (size_t)params->n_pts * 3u * sizeof(float);
    const size_t out_b = (size_t)params->n_pts * el_b;
    const size_t apod_b =
        apod == NULL
            ? 0u
            : ((params->flags & BM_RF_FLAG_PER_POINT_APOD)
                   ? (size_t)params->n_pts * (size_t)params->n_rx * sizeof(float)
                   : (size_t)params->n_rx * sizeof(float));
    if (ptrs_overlap(out, out_b, rx_data, rx_b) ||
        ptrs_overlap(out, out_b, rx_pos, pos_b) ||
        ptrs_overlap(out, out_b, focal_pts, pts_b) ||
        (apod != NULL && ptrs_overlap(out, out_b, apod, apod_b))) {
        return BM_ERR_ARG;
    }

    st = bm_cpu_rf_das_pts_range(rx_data, rx_pos, focal_pts, apod, out, params,
                                 0u, params->n_pts);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_pts;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 3b. Narrowband Frequency-Domain Beamforming (NEON + Dual-SME2 bm_sme_sgemm)
// ---------------------------------------------------------------------------

static bm_status bf_freq_one_bin_sme(const float *Wf, const float *Xf,
                                     float *Yf, uint32_t B, uint32_t M,
                                     uint32_t K, int conj_w, uint32_t threads)
{
    const size_t sz_w = (size_t)B * (size_t)M;
    const size_t sz_x = (size_t)M * (size_t)K;
    const size_t sz_y = (size_t)B * (size_t)K;
    float *buf =
        (float *)malloc((2u * sz_w + 2u * sz_x + 3u * sz_y) * sizeof(float));
    if (buf == NULL) return BM_ERR_MEMORY;
    float *wr = buf;
    float *wi = wr + sz_w;
    float *xr = wi + sz_w;
    float *xi = xr + sz_x;
    float *t0 = xi + sz_x;
    float *t1 = t0 + sz_y;
    float *yr = t1 + sz_y;

    for (size_t i = 0u; i < sz_w; i++) {
        const float a = Wf[2u * i], b = Wf[2u * i + 1u];
        if (!isfinite(a) || !isfinite(b)) { free(buf); return BM_ERR_NONFINITE; }
        wr[i] = a;
        wi[i] = conj_w ? -b : b;
    }
    for (size_t i = 0u; i < sz_x; i++) {
        const float a = Xf[2u * i], b = Xf[2u * i + 1u];
        if (!isfinite(a) || !isfinite(b)) { free(buf); return BM_ERR_NONFINITE; }
        xr[i] = a;
        xi[i] = b;
    }
    // Y_re = wr*xr - wi*xi; Y_im = wr*xi + wi*xr (note wi already negated if conj_w)
    bm_status st = bm_sme_sgemm(B, K, M, wr, xr, t0, threads);
    if (st == BM_OK) st = bm_sme_sgemm(B, K, M, wi, xi, t1, threads);
    if (st != BM_OK) { free(buf); return st; }
    for (size_t i = 0u; i < sz_y; i++) yr[i] = t0[i] - t1[i];
    st = bm_sme_sgemm(B, K, M, wr, xi, t0, threads);
    if (st == BM_OK) st = bm_sme_sgemm(B, K, M, wi, xr, t1, threads);
    if (st != BM_OK) { free(buf); return st; }
    for (size_t i = 0u; i < sz_y; i++) {
        const float r = yr[i], im = t0[i] + t1[i];
        if (!isfinite(r) || !isfinite(im)) { free(buf); return BM_ERR_NONFINITE; }
        Yf[2u * i] = r;
        Yf[2u * i + 1u] = im;
    }
    free(buf);
    return BM_OK;
}

typedef struct cpu_bf_freq_ctx {
    const float *W;
    const float *X;
    float *Y;
    uint32_t f_start;
    uint32_t f_count;
    uint32_t n_beams;
    uint32_t n_rx;
    uint32_t n_snap;
    int conj_w;
    int use_sme;
    uint32_t parts;
    int err;
} cpu_bf_freq_ctx;

static void cpu_bf_freq_worker(void *vctx, uint32_t idx)
{
    cpu_bf_freq_ctx *c = (cpu_bf_freq_ctx *)vctx;
    const uint32_t B = c->n_beams, M = c->n_rx, K = c->n_snap;
    const size_t sw = (size_t)B * (size_t)M * 2u;
    const size_t sx = (size_t)M * (size_t)K * 2u;
    const size_t sy = (size_t)B * (size_t)K * 2u;

    if (c->f_count == 1u) {
        // Parallelize across beams for single-frequency calls.
        const uint32_t chunk = (B + c->parts - 1u) / c->parts;
        const uint32_t lo = idx * chunk;
        if (lo >= B) return;
        const uint32_t hi = (lo + chunk < B) ? (lo + chunk) : B;
        const float *Wf = c->W + (size_t)c->f_start * sw;
        const float *Xf = c->X + (size_t)c->f_start * sx;
        float *Yf = c->Y + (size_t)c->f_start * sy;
        for (uint32_t b = lo; b < hi; b++) {
            const float *wb = Wf + (size_t)b * (size_t)M * 2u;
            float *yb = Yf + (size_t)b * (size_t)K * 2u;
            for (uint32_t s = 0u; s < K; s++) {
                float ar = 0.0f, ai = 0.0f;
                for (uint32_t r = 0u; r < M; r++) {
                    const float wr = wb[2u * r];
                    const float wi = c->conj_w ? -wb[2u * r + 1u]
                                               : wb[2u * r + 1u];
                    const size_t xo = ((size_t)r * (size_t)K + s) * 2u;
                    const float xr = Xf[xo], xi = Xf[xo + 1u];
                    if (!isfinite(wr) || !isfinite(wi) || !isfinite(xr) ||
                        !isfinite(xi)) {
                        atomic_record_err(&c->err, BM_ERR_NONFINITE);
                        return;
                    }
                    ar += wr * xr - wi * xi;
                    ai += wr * xi + wi * xr;
                }
                if (!isfinite(ar) || !isfinite(ai)) {
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    return;
                }
                yb[2u * s] = ar;
                yb[2u * s + 1u] = ai;
            }
        }
        return;
    }

    const uint32_t chunk = (c->f_count + c->parts - 1u) / c->parts;
    const uint32_t lo = idx * chunk;
    if (lo >= c->f_count) return;
    const uint32_t hi = (lo + chunk < c->f_count) ? (lo + chunk) : c->f_count;

    for (uint32_t fi = lo; fi < hi; fi++) {
        const uint32_t f = c->f_start + fi;
        const float *Wf = c->W + (size_t)f * sw;
        const float *Xf = c->X + (size_t)f * sx;
        float *Yf = c->Y + (size_t)f * sy;
        if (c->use_sme) {
            bm_status st =
                bf_freq_one_bin_sme(Wf, Xf, Yf, B, M, K, c->conj_w, 1u);
            if (st != BM_OK) {
                atomic_record_err(&c->err, st);
                return;
            }
            continue;
        }
        for (uint32_t b = 0u; b < B; b++) {
            const float *wb = Wf + (size_t)b * (size_t)M * 2u;
            float *yb = Yf + (size_t)b * (size_t)K * 2u;
            for (uint32_t s = 0u; s < K; s++) {
                float ar = 0.0f, ai = 0.0f;
                for (uint32_t r = 0u; r < M; r++) {
                    const float wr = wb[2u * r];
                    const float wi = c->conj_w ? -wb[2u * r + 1u]
                                               : wb[2u * r + 1u];
                    const size_t xo = ((size_t)r * (size_t)K + s) * 2u;
                    const float xr = Xf[xo], xi = Xf[xo + 1u];
                    if (!isfinite(wr) || !isfinite(wi) || !isfinite(xr) ||
                        !isfinite(xi)) {
                        atomic_record_err(&c->err, BM_ERR_NONFINITE);
                        return;
                    }
                    ar += wr * xr - wi * xi;
                    ai += wr * xi + wi * xr;
                }
                if (!isfinite(ar) || !isfinite(ai)) {
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    return;
                }
                yb[2u * s] = ar;
                yb[2u * s + 1u] = ai;
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_beamform_freq_range(
    const float *W, const float *X, float *Y,
    const bm_rf_beamform_freq_params *params, uint32_t f_start, uint32_t f_end)
{
    if (f_start >= f_end) return BM_OK;
    const uint32_t f_cnt = f_end - f_start;
    const uint32_t B = params->n_beams, M = params->n_rx, K = params->n_snap;
    const int conj_w = (params->flags & BM_RF_FLAG_NO_CONJ_W) == 0u;
    const int can_sme = bm_sme_present() && B >= 16u && M >= 16u && K >= 16u &&
                        (uint64_t)B * (uint64_t)M * (uint64_t)K >= 65536ull;

    if (f_cnt == 1u && can_sme) {
        const size_t sw = (size_t)B * (size_t)M * 2u;
        const size_t sx = (size_t)M * (size_t)K * 2u;
        const size_t sy = (size_t)B * (size_t)K * 2u;
        return bf_freq_one_bin_sme(W + (size_t)f_start * sw,
                                   X + (size_t)f_start * sx,
                                   Y + (size_t)f_start * sy, B, M, K, conj_w,
                                   params->threads);
    }

    const uint32_t work = f_cnt == 1u ? B : f_cnt;
    const uint32_t parts = resolve_threads(params->threads, work, 1u);
    cpu_bf_freq_ctx ctx = {W, X,       Y,       f_start, f_cnt, B,
                           M, K,       conj_w,  can_sme, parts, BM_OK};
    if (parts <= 1u) {
        cpu_bf_freq_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_bf_freq_worker, &ctx, parts);
    }
    return (bm_status)__atomic_load_n(&ctx.err, __ATOMIC_RELAXED);
}

bm_status bm_cpu_rf_beamform_freq_f32(const float *W, const float *X, float *Y,
                                      const bm_rf_beamform_freq_params *params,
                                      bm_rf_info *info)
{
    bm_status st = bm_rf_beamform_freq_params_check(params);
    if (st != BM_OK) return st;
    if (W == NULL || X == NULL || Y == NULL) return BM_ERR_ARG;

    const size_t w_b = (size_t)params->n_freq * (size_t)params->n_beams *
                       (size_t)params->n_rx * 8u;
    const size_t x_b = (size_t)params->n_freq * (size_t)params->n_rx *
                       (size_t)params->n_snap * 8u;
    const size_t y_b = (size_t)params->n_freq * (size_t)params->n_beams *
                       (size_t)params->n_snap * 8u;
    if (ptrs_overlap(Y, y_b, W, w_b) || ptrs_overlap(Y, y_b, X, x_b)) {
        return BM_ERR_ARG;
    }

    st = bm_cpu_rf_beamform_freq_range(W, X, Y, params, 0u, params->n_freq);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_freq;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 4. Batched Adaptive MVDR (Capon) & Subspace MUSIC DoA Engine (n_rx <= 64)
// ---------------------------------------------------------------------------

typedef struct cpu_doa_ctx {
    const float *X;
    const float *steering;
    float *spectrum;
    float *weights;
    float *eigvals;
    const bm_rf_doa_params *params;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t parts;
    uint32_t max_sweeps;
    int err;
} cpu_doa_ctx;

static bm_status doa_build_cov_f32(const float *Xb, uint32_t M, uint32_t K,
                                   int fbss, float diag_load, float *Rr,
                                   float *Ri)
{
    const float inv_k = 1.0f / (float)K;
    // Validate Xb finiteness up front.
    const size_t x_floats = (size_t)M * (size_t)K * 2u;
    for (size_t i = 0u; i < x_floats; i++) {
        if (!isfinite(Xb[i])) return BM_ERR_NONFINITE;
    }
    for (uint32_t i = 0u; i < M; i++) {
        const float *xi = Xb + (size_t)i * (size_t)K * 2u;
        for (uint32_t j = 0u; j <= i; j++) {
            const float *xj = Xb + (size_t)j * (size_t)K * 2u;
            float32x4_t acc_r = vdupq_n_f32(0.0f);
            float32x4_t acc_i = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                const float32x4x2_t a = vld2q_f32(xi + 2u * k);
                const float32x4x2_t b = vld2q_f32(xj + 2u * k);
                // a * conj(b) = (ar*br + ai*bi) + i*(ai*br - ar*bi)
                acc_r = vfmaq_f32(acc_r, a.val[0], b.val[0]);
                acc_r = vfmaq_f32(acc_r, a.val[1], b.val[1]);
                acc_i = vfmaq_f32(acc_i, a.val[1], b.val[0]);
                acc_i = vfmsq_f32(acc_i, a.val[0], b.val[1]);
            }
            float sr = vaddvq_f32(acc_r);
            float si = vaddvq_f32(acc_i);
            for (; k < K; k++) {
                const float ar = xi[2u * k], ai = xi[2u * k + 1u];
                const float br = xj[2u * k], bi = xj[2u * k + 1u];
                sr += ar * br + ai * bi;
                si += ai * br - ar * bi;
            }
            sr *= inv_k;
            si = (i == j) ? 0.0f : (si * inv_k);
            if (!isfinite(sr) || !isfinite(si)) return BM_ERR_NONFINITE;
            Rr[i * M + j] = sr;
            Ri[i * M + j] = si;
            Rr[j * M + i] = sr;
            Ri[j * M + i] = -si;
        }
    }
    if (fbss) {
        float tr[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
        float ti[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
        for (uint32_t i = 0u; i < M; i++) {
            const uint32_t mi = M - 1u - i;
            for (uint32_t j = 0u; j < M; j++) {
                const uint32_t mj = M - 1u - j;
                tr[i * M + j] = 0.5f * (Rr[i * M + j] + Rr[mi * M + mj]);
                ti[i * M + j] =
                    (i == j) ? 0.0f : 0.5f * (Ri[i * M + j] - Ri[mi * M + mj]);
            }
        }
        memcpy(Rr, tr, (size_t)M * (size_t)M * sizeof(float));
        memcpy(Ri, ti, (size_t)M * (size_t)M * sizeof(float));
    }
    for (uint32_t i = 0u; i < M; i++) {
        Rr[i * M + i] += diag_load;
        Ri[i * M + i] = 0.0f;
        if (!isfinite(Rr[i * M + i])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

static bm_status doa_herm_cholesky_f32(uint32_t M, const float *Rr,
                                       const float *Ri, float *Lr, float *Li)
{
    memset(Lr, 0, (size_t)M * (size_t)M * sizeof(float));
    memset(Li, 0, (size_t)M * (size_t)M * sizeof(float));
    float tr_scale = 0.0f;
    for (uint32_t i = 0u; i < M; i++) {
        if (Rr[i * M + i] > tr_scale) tr_scale = Rr[i * M + i];
    }
    const float piv_floor =
        RF_CHOL_REL_TOL * (tr_scale > 1.0f ? tr_scale : 1.0f);

    for (uint32_t k = 0u; k < M; k++) {
        float sum = 0.0f;
        for (uint32_t p = 0u; p < k; p++) {
            const float r = Lr[k * M + p], im = Li[k * M + p];
            sum += r * r + im * im;
        }
        const float d = Rr[k * M + k] - sum;
        if (!isfinite(d)) return BM_ERR_NONFINITE;
        if (d <= piv_floor) return BM_ERR_RANGE;
        const float lkk = sqrtf(d);
        const float inv_lkk = 1.0f / lkk;
        if (!isfinite(inv_lkk)) return BM_ERR_NONFINITE;
        Lr[k * M + k] = lkk;
        Li[k * M + k] = 0.0f;
        for (uint32_t i = k + 1u; i < M; i++) {
            float sr = Rr[i * M + k], si = Ri[i * M + k];
            for (uint32_t p = 0u; p < k; p++) {
                const float ar = Lr[i * M + p], ai = Li[i * M + p];
                const float br = Lr[k * M + p], bi = Li[k * M + p];
                // -= a * conj(b)
                sr -= (ar * br + ai * bi);
                si -= (ai * br - ar * bi);
            }
            const float vr = sr * inv_lkk;
            const float vi = si * inv_lkk;
            if (!isfinite(vr) || !isfinite(vi)) return BM_ERR_NONFINITE;
            Lr[i * M + k] = vr;
            Li[i * M + k] = vi;
        }
    }
    return BM_OK;
}

static bm_status doa_herm_jacobi_f32(uint32_t M, float *Ar, float *Ai,
                                     float *Ur, float *Ui, float *eig_out,
                                     uint32_t max_sweeps, uint32_t *sweeps_used)
{
    memset(Ur, 0, (size_t)M * (size_t)M * sizeof(float));
    memset(Ui, 0, (size_t)M * (size_t)M * sizeof(float));
    for (uint32_t i = 0u; i < M; i++) Ur[i * M + i] = 1.0f;

    float scale = 0.0f;
    for (uint32_t i = 0u; i < M; i++) {
        const float d = fabsf(Ar[i * M + i]);
        if (d > scale) scale = d;
    }
    const float tol = RF_JACOBI_TOL * (scale > 1.0f ? scale : 1.0f);

    uint32_t sw = 0u;
    for (; sw < max_sweeps; sw++) {
        int rotated = 0;
        for (uint32_t p = 0u; p + 1u < M; p++) {
            for (uint32_t q = p + 1u; q < M; q++) {
                const float apr = Ar[p * M + q];
                const float api = Ai[p * M + q];
                const float r = hypotf(apr, api);
                if (!isfinite(r)) return BM_ERR_NONFINITE;
                if (r <= tol) continue;
                rotated = 1;
                const float app = Ar[p * M + p];
                const float aqq = Ar[q * M + q];
                const float tau = (aqq - app) / (2.0f * r);
                const float t =
                    (tau >= 0.0f)
                        ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
                        : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
                const float c = 1.0f / sqrtf(1.0f + t * t);
                const float s = t * c;
                const float inv_r = 1.0f / r;
                // e^{i phi} = a_pq / |a_pq|; s_c = s * e^{i phi}
                const float scr = s * (apr * inv_r);
                const float sci = s * (api * inv_r);

                // Column transform A <- A * G and U <- U * G
                for (uint32_t k = 0u; k < M; k++) {
                    const float akpr = Ar[k * M + p], akpi = Ai[k * M + p];
                    const float akqr = Ar[k * M + q], akqi = Ai[k * M + q];
                    // A'[k,p] = c*A[k,p] - conj(s_c)*A[k,q]
                    Ar[k * M + p] =
                        c * akpr - (scr * akqr + sci * akqi);
                    Ai[k * M + p] =
                        c * akpi - (scr * akqi - sci * akqr);
                    // A'[k,q] = s_c*A[k,p] + c*A[k,q]
                    Ar[k * M + q] =
                        (scr * akpr - sci * akpi) + c * akqr;
                    Ai[k * M + q] =
                        (scr * akpi + sci * akpr) + c * akqi;

                    const float ukpr = Ur[k * M + p], ukpi = Ui[k * M + p];
                    const float ukqr = Ur[k * M + q], ukqi = Ui[k * M + q];
                    Ur[k * M + p] =
                        c * ukpr - (scr * ukqr + sci * ukqi);
                    Ui[k * M + p] =
                        c * ukpi - (scr * ukqi - sci * ukqr);
                    Ur[k * M + q] =
                        (scr * ukpr - sci * ukpi) + c * ukqr;
                    Ui[k * M + q] =
                        (scr * ukpi + sci * ukpr) + c * ukqi;
                }
                // Row transform A <- G^H * A
                for (uint32_t k = 0u; k < M; k++) {
                    const float apkr = Ar[p * M + k], apki = Ai[p * M + k];
                    const float aqkr = Ar[q * M + k], aqki = Ai[q * M + k];
                    // A'[p,k] = c*A[p,k] - s_c*A[q,k]
                    Ar[p * M + k] =
                        c * apkr - (scr * aqkr - sci * aqki);
                    Ai[p * M + k] =
                        c * apki - (scr * aqki + sci * aqkr);
                    // A'[q,k] = conj(s_c)*A[p,k] + c*A[q,k]
                    Ar[q * M + k] =
                        (scr * apkr + sci * apki) + c * aqkr;
                    Ai[q * M + k] =
                        (scr * apki - sci * apkr) + c * aqki;
                }
                Ar[p * M + q] = 0.0f;
                Ai[p * M + q] = 0.0f;
                Ar[q * M + p] = 0.0f;
                Ai[q * M + p] = 0.0f;
                Ai[p * M + p] = 0.0f;
                Ai[q * M + q] = 0.0f;
            }
        }
        if (!rotated) break;
    }
    if (sweeps_used != NULL) *sweeps_used = sw + (sw < max_sweeps ? 1u : 0u);

    // Sort eigenvalues ascending and reorder columns of U accordingly.
    uint32_t perm[BM_RF_DOA_MAX_RX];
    float ev[BM_RF_DOA_MAX_RX];
    for (uint32_t i = 0u; i < M; i++) {
        ev[i] = Ar[i * M + i];
        if (!isfinite(ev[i])) return BM_ERR_NONFINITE;
        perm[i] = i;
    }
    for (uint32_t i = 1u; i < M; i++) {
        const float key = ev[i];
        const uint32_t kp = perm[i];
        uint32_t j = i;
        while (j > 0u && ev[j - 1u] > key) {
            ev[j] = ev[j - 1u];
            perm[j] = perm[j - 1u];
            j--;
        }
        ev[j] = key;
        perm[j] = kp;
    }
    float tr[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
    float ti[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
    for (uint32_t row = 0u; row < M; row++) {
        for (uint32_t col = 0u; col < M; col++) {
            tr[row * M + col] = Ur[row * M + perm[col]];
            ti[row * M + col] = Ui[row * M + perm[col]];
        }
    }
    memcpy(Ur, tr, (size_t)M * (size_t)M * sizeof(float));
    memcpy(Ui, ti, (size_t)M * (size_t)M * sizeof(float));
    memcpy(eig_out, ev, (size_t)M * sizeof(float));
    return BM_OK;
}

static void cpu_doa_worker(void *vctx, uint32_t idx)
{
    cpu_doa_ctx *c = (cpu_doa_ctx *)vctx;
    const uint32_t chunk = (c->b_count + c->parts - 1u) / c->parts;
    const uint32_t lo = idx * chunk;
    if (lo >= c->b_count) return;
    const uint32_t hi = (lo + chunk < c->b_count) ? (lo + chunk) : c->b_count;

    const bm_rf_doa_params *P = c->params;
    const uint32_t M = P->n_rx;
    const uint32_t K = P->n_snap;
    const uint32_t G = P->n_grid;
    const int fbss = (P->flags & BM_RF_FLAG_DOA_FBSS) != 0u;
    const int per_bin_st = (P->flags & BM_RF_FLAG_PER_BIN_STEERING) != 0u;
    const int out_db = (P->flags & BM_RF_FLAG_OUT_LOG_DB) != 0u;
    const float floor_eps =
        P->floor_eps > 0.0f ? P->floor_eps : RF_DEFAULT_FLOOR_EPS;
    const uint32_t max_sw =
        P->max_jacobi_sweeps == 0u ? RF_DEFAULT_JACOBI_SWEEPS
                                   : P->max_jacobi_sweeps;

    float Rr[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
    float Ri[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
    float Lr[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
    float Li[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
    float yr[BM_RF_DOA_MAX_RX], yi[BM_RF_DOA_MAX_RX];
    float zr[BM_RF_DOA_MAX_RX], zi[BM_RF_DOA_MAX_RX];
    float ev[BM_RF_DOA_MAX_RX];
    uint32_t local_max_sw = 0u;

    for (uint32_t bi = lo; bi < hi; bi++) {
        const uint32_t b = c->b_start + bi;
        const float *Xb = c->X + (size_t)b * (size_t)M * (size_t)K * 2u;
        const float *Sb =
            per_bin_st ? (c->steering + (size_t)b * (size_t)G * (size_t)M * 2u)
                       : c->steering;
        float *spec_b = c->spectrum + (size_t)b * (size_t)G;

        bm_status st = doa_build_cov_f32(Xb, M, K, fbss, P->diag_load, Rr, Ri);
        if (st != BM_OK) {
            atomic_record_err(&c->err, st);
            return;
        }

        if (P->method == BM_RF_DOA_MVDR) {
            st = doa_herm_cholesky_f32(M, Rr, Ri, Lr, Li);
            if (st != BM_OK) {
                atomic_record_err(&c->err, st);
                return;
            }
            float *wb_base =
                c->weights != NULL
                    ? (c->weights + (size_t)b * (size_t)G * (size_t)M * 2u)
                    : NULL;
            for (uint32_t g = 0u; g < G; g++) {
                const float *ag = Sb + (size_t)g * (size_t)M * 2u;
                // Forward substitution L y = a_g
                float norm2 = 0.0f;
                for (uint32_t i = 0u; i < M; i++) {
                    float sr = ag[2u * i], si = ag[2u * i + 1u];
                    if (!isfinite(sr) || !isfinite(si)) {
                        atomic_record_err(&c->err, BM_ERR_NONFINITE);
                        return;
                    }
                    for (uint32_t j = 0u; j < i; j++) {
                        const float lr = Lr[i * M + j], li = Li[i * M + j];
                        sr -= (lr * yr[j] - li * yi[j]);
                        si -= (lr * yi[j] + li * yr[j]);
                    }
                    const float inv_d = 1.0f / Lr[i * M + i];
                    yr[i] = sr * inv_d;
                    yi[i] = si * inv_d;
                    norm2 += yr[i] * yr[i] + yi[i] * yi[i];
                }
                if (!isfinite(norm2)) {
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    return;
                }
                const float denom = norm2 > floor_eps ? norm2 : floor_eps;
                const float p_val = 1.0f / denom;
                if (!isfinite(p_val)) {
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    return;
                }
                spec_b[g] = out_db ? (10.0f * log10f(p_val > floor_eps
                                                         ? p_val
                                                         : floor_eps))
                                   : p_val;
                if (wb_base != NULL) {
                    // Back-substitution L^H z = y (L^H[i,j] = conj(L[j,i]))
                    for (int i = (int)M - 1; i >= 0; i--) {
                        float sr = yr[i], si = yi[i];
                        for (uint32_t j = (uint32_t)i + 1u; j < M; j++) {
                            const float lr = Lr[j * M + (uint32_t)i];
                            const float li = -Li[j * M + (uint32_t)i];
                            sr -= (lr * zr[j] - li * zi[j]);
                            si -= (lr * zi[j] + li * zr[j]);
                        }
                        const float inv_d = 1.0f / Lr[(uint32_t)i * M + (uint32_t)i];
                        zr[i] = sr * inv_d;
                        zi[i] = si * inv_d;
                    }
                    float *wg = wb_base + (size_t)g * (size_t)M * 2u;
                    for (uint32_t i = 0u; i < M; i++) {
                        const float wr_v = zr[i] * p_val;
                        const float wi_v = zi[i] * p_val;
                        if (!isfinite(wr_v) || !isfinite(wi_v)) {
                            atomic_record_err(&c->err, BM_ERR_NONFINITE);
                            return;
                        }
                        wg[2u * i] = wr_v;
                        wg[2u * i + 1u] = wi_v;
                    }
                }
            }
        } else {
            uint32_t sw = 0u;
            st = doa_herm_jacobi_f32(M, Rr, Ri, Lr, Li, ev, max_sw, &sw);
            if (st != BM_OK) {
                atomic_record_err(&c->err, st);
                return;
            }
            if (sw > local_max_sw) local_max_sw = sw;
            if (c->eigvals != NULL) {
                memcpy(c->eigvals + (size_t)b * (size_t)M, ev,
                       (size_t)M * sizeof(float));
            }
            // Noise subspace: first n_noise = M - n_sources columns of U (Lr, Li).
            const uint32_t n_noise = M - P->n_sources;
            for (uint32_t g = 0u; g < G; g++) {
                const float *ag = Sb + (size_t)g * (size_t)M * 2u;
                for (uint32_t i = 0u; i < M; i++) {
                    if (!isfinite(ag[2u * i]) || !isfinite(ag[2u * i + 1u])) {
                        atomic_record_err(&c->err, BM_ERR_NONFINITE);
                        return;
                    }
                }
                float denom = 0.0f;
                for (uint32_t col = 0u; col < n_noise; col++) {
                    float pr = 0.0f, pi = 0.0f;
                    for (uint32_t row = 0u; row < M; row++) {
                        // conj(U[row, col]) * a[row]
                        const float ur = Lr[row * M + col];
                        const float ui = Li[row * M + col];
                        const float ar = ag[2u * row], ai = ag[2u * row + 1u];
                        pr += ur * ar + ui * ai;
                        pi += ur * ai - ui * ar;
                    }
                    denom += pr * pr + pi * pi;
                }
                if (!isfinite(denom)) {
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    return;
                }
                const float safe_d = denom > floor_eps ? denom : floor_eps;
                const float p_val = 1.0f / safe_d;
                if (!isfinite(p_val)) {
                    atomic_record_err(&c->err, BM_ERR_NONFINITE);
                    return;
                }
                spec_b[g] = out_db ? (10.0f * log10f(p_val > floor_eps
                                                         ? p_val
                                                         : floor_eps))
                                   : p_val;
            }
        }
    }

    uint32_t cur = __atomic_load_n(&c->max_sweeps, __ATOMIC_RELAXED);
    while (local_max_sw > cur) {
        if (__atomic_compare_exchange_n(&c->max_sweeps, &cur, local_max_sw, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_doa_bin_range(
    const float *X, const float *steering, float *spectrum_out,
    float *weights_out, float *eigenvalues_out, const bm_rf_doa_params *params,
    uint32_t b_start, uint32_t b_end, uint32_t *max_sweeps_out)
{
    if (b_start >= b_end) {
        if (max_sweeps_out != NULL) *max_sweeps_out = 0u;
        return BM_OK;
    }
    const uint32_t b_cnt = b_end - b_start;
    const uint32_t parts = resolve_threads(params->threads, b_cnt, 1u);
    cpu_doa_ctx ctx = {X,      steering, spectrum_out, weights_out,
                       eigenvalues_out,  params,       b_start,
                       b_cnt,  parts,    0u,           BM_OK};
    if (parts <= 1u) {
        cpu_doa_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(cpu_doa_worker, &ctx, parts);
    }
    if (max_sweeps_out != NULL) {
        *max_sweeps_out = __atomic_load_n(&ctx.max_sweeps, __ATOMIC_RELAXED);
    }
    return (bm_status)__atomic_load_n(&ctx.err, __ATOMIC_RELAXED);
}

bm_status bm_cpu_rf_mvdr_music_f32(const float *X, const float *steering,
                                   float *spectrum_out, float *weights_out,
                                   float *eigenvalues_out,
                                   const bm_rf_doa_params *params,
                                   bm_rf_info *info)
{
    bm_status st = bm_rf_doa_params_check(params);
    if (st != BM_OK) return st;
    if (X == NULL || steering == NULL || spectrum_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->method == BM_RF_DOA_MUSIC && weights_out != NULL) {
        return BM_ERR_ARG;
    }
    if (params->method == BM_RF_DOA_MVDR && eigenvalues_out != NULL) {
        return BM_ERR_ARG;
    }

    const size_t x_b = (size_t)params->n_bins * (size_t)params->n_rx *
                       (size_t)params->n_snap * 8u;
    const size_t st_bins =
        (params->flags & BM_RF_FLAG_PER_BIN_STEERING) ? (size_t)params->n_bins
                                                      : 1u;
    const size_t st_b = st_bins * (size_t)params->n_grid *
                        (size_t)params->n_rx * 8u;
    const size_t sp_b =
        (size_t)params->n_bins * (size_t)params->n_grid * sizeof(float);
    const size_t w_b =
        weights_out != NULL
            ? (size_t)params->n_bins * (size_t)params->n_grid *
                  (size_t)params->n_rx * 8u
            : 0u;
    const size_t ev_b =
        eigenvalues_out != NULL
            ? (size_t)params->n_bins * (size_t)params->n_rx * sizeof(float)
            : 0u;

    const void *outs[3] = {spectrum_out, weights_out, eigenvalues_out};
    const size_t olens[3] = {sp_b, w_b, ev_b};
    for (int i = 0; i < 3; i++) {
        if (olens[i] == 0u) continue;
        if (ptrs_overlap(outs[i], olens[i], X, x_b) ||
            ptrs_overlap(outs[i], olens[i], steering, st_b)) {
            return BM_ERR_ARG;
        }
        for (int j = i + 1; j < 3; j++) {
            if (olens[j] == 0u) continue;
            if (ptrs_overlap(outs[i], olens[i], outs[j], olens[j])) {
                return BM_ERR_ARG;
            }
        }
    }

    uint32_t max_sw = 0u;
    st = bm_cpu_rf_doa_bin_range(X, steering, spectrum_out, weights_out,
                                 eigenvalues_out, params, 0u, params->n_bins,
                                 &max_sw);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_bins;
        info->jacobi_sweeps = max_sw;
    }
    return st;
}
