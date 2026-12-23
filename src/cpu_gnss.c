// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/gnss.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON GNSS engine.
// Emits zero SVE instructions and contains zero Apple compute framework calls.

#define GN_HIDDEN __attribute__((visibility("hidden")))
#define GN_NOINLINE __attribute__((noinline))

#define GN_PI 3.14159265358979323846264338327950288
#define GN_TWO_PI 6.28318530717958647692528676655900577
#define GN_C_LIGHT 299792458.0
#define GN_MU_EARTH 3.986005e14
#define GN_OMEGA_E 7.2921151467e-5
#define GN_F_REL (-4.442807633e-10)
#define GN_WGS84_A 6378137.0
#define GN_WGS84_F (1.0 / 298.257223563)
#define GN_WGS84_E2 (GN_WGS84_F * (2.0 - GN_WGS84_F))
#define GN_WGS84_B (GN_WGS84_A * (1.0 - GN_WGS84_F))
#define GN_WGS84_EP2 (GN_WGS84_E2 / (1.0 - GN_WGS84_E2))
#define GN_L1_LAMBDA (GN_C_LIGHT / 1575.42e6)
#define GN_CA_RATE_DEFAULT 1.023e6

#define GN_ST_NONFINITE 1u
#define GN_ST_RANGE 2u
#define GN_ST_MEMORY 4u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_gn_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_gn_pcores = 1u;

static void detect_gn_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_GNSS_MAX_THREADS) cores = BM_GNSS_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_gn_pcores = cores;
}

GN_HIDDEN uint32_t bm_gnss_pcores(void)
{
    pthread_once(&g_gn_pcores_once, detect_gn_pcores);
    return g_gn_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_gnss_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define GN_TLS_SLOTS 8u

typedef struct gn_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} gn_tls_slot;

typedef struct gn_tls_pool {
    gn_tls_slot slots[GN_TLS_SLOTS];
} gn_tls_pool;

static pthread_once_t g_gn_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_gn_tls_key;

static void gn_tls_destroy(void *p)
{
    gn_tls_pool *tp = (gn_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < GN_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void gn_tls_key_init(void)
{
    pthread_key_create(&g_gn_tls_key, gn_tls_destroy);
}

static void *gn_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_gn_tls_once, gn_tls_key_init);
        gn_tls_pool *tp = (gn_tls_pool *)pthread_getspecific(g_gn_tls_key);
        if (tp == NULL) {
            tp = (gn_tls_pool *)calloc(1u, sizeof(gn_tls_pool));
            if (tp != NULL) pthread_setspecific(g_gn_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < GN_TLS_SLOTS; i++) {
                if (!tp->slots[i].in_use) {
                    if (tp->slots[i].cap < bytes) {
                        void *np = realloc(tp->slots[i].ptr, bytes);
                        if (np == NULL) return NULL;
                        tp->slots[i].ptr = np;
                        tp->slots[i].cap = bytes;
                    }
                    tp->slots[i].in_use = 1;
                    *slot_out = (int)i;
                    return tp->slots[i].ptr;
                }
            }
        }
    }
    return malloc(bytes);
}

static void gn_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < GN_TLS_SLOTS) {
        gn_tls_pool *tp = (gn_tls_pool *)pthread_getspecific(g_gn_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & GN_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & GN_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & GN_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

typedef struct gn_cpu_range {
    const void *ptr;
    size_t len;
} gn_cpu_range;

static inline int cpu_ranges_overlap(gn_cpu_range a, gn_cpu_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t ua = (uintptr_t)a.ptr;
    uintptr_t ub = (uintptr_t)b.ptr;
    if (ua < ub) return (ub - ua) < a.len;
    return (ua - ub) < b.len;
}

static int check_cpu_overlaps(const gn_cpu_range *outs, size_t n_outs,
                              const gn_cpu_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (cpu_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (cpu_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline void ssq_add_d(double x, double *sc, double *ss)
{
    double ax = fabs(x);
    if (ax == 0.0 || !isfinite(ax)) return;
    if (*sc < ax) {
        double r = *sc / ax;
        *ss = 1.0 + (*ss) * r * r;
        *sc = ax;
    } else {
        double r = ax / (*sc);
        *ss += r * r;
    }
}

static inline void ssq_merge_d(double sc0, double ss0, double sc1, double ss1,
                               double *sc_out, double *ss_out)
{
    if (sc1 == 0.0) {
        *sc_out = sc0;
        *ss_out = ss0;
        return;
    }
    if (sc0 == 0.0) {
        *sc_out = sc1;
        *ss_out = ss1;
        return;
    }
    if (sc0 >= sc1) {
        double r = sc1 / sc0;
        *sc_out = sc0;
        *ss_out = ss0 + ss1 * r * r;
    } else {
        double r = sc0 / sc1;
        *sc_out = sc1;
        *ss_out = ss1 + ss0 * r * r;
    }
}

static inline double ssq_rms_d(double sc, double ss, size_t count)
{
    if (count == 0u || sc == 0.0) return 0.0;
    return sc * sqrt(ss / (double)count);
}

// ---------------------------------------------------------------------------
// Exact IS-GPS-200N Table 3-Ia GPS L1 C/A Gold-Code Generator (PRN 1..32)
// ---------------------------------------------------------------------------

static const uint8_t k_ca_taps[32][2] = {
    {2, 6},  {3, 7},  {4, 8},  {5, 9},  {1, 9},  {2, 10}, {1, 8},  {2, 9},
    {3, 10}, {2, 3},  {3, 4},  {5, 6},  {6, 7},  {7, 8},  {8, 9},  {9, 10},
    {1, 4},  {2, 5},  {3, 6},  {4, 7},  {5, 8},  {6, 9},  {1, 3},  {4, 6},
    {5, 7},  {6, 8},  {7, 9},  {8, 10}, {1, 6},  {2, 7},  {3, 8},  {4, 9},
};

bm_status bm_gnss_ca_code(uint32_t prn, int8_t *out_bpsk, uint8_t *out_bits)
{
    if (prn < 1u || prn > BM_GNSS_MAX_PRN_ID) return BM_ERR_RANGE;
    if (out_bpsk == NULL && out_bits == NULL) return BM_ERR_ARG;
    const uint32_t s1 = (uint32_t)k_ca_taps[prn - 1u][0] - 1u;
    const uint32_t s2 = (uint32_t)k_ca_taps[prn - 1u][1] - 1u;
    uint32_t g1 = 0x3FFu;
    uint32_t g2 = 0x3FFu;
    for (uint32_t k = 0u; k < BM_GNSS_CA_LEN; k++) {
        uint32_t b1 = (g1 >> 9u) & 1u;
        uint32_t b2 = ((g2 >> s1) ^ (g2 >> s2)) & 1u;
        uint32_t chip = b1 ^ b2;
        if (out_bits != NULL) out_bits[k] = (uint8_t)chip;
        if (out_bpsk != NULL) out_bpsk[k] = chip ? (int8_t)-1 : (int8_t)1;
        uint32_t fb1 = ((g1 >> 2u) ^ (g1 >> 9u)) & 1u;
        g1 = ((g1 << 1u) | fb1) & 0x3FFu;
        uint32_t fb2 = ((g2 >> 1u) ^ (g2 >> 2u) ^ (g2 >> 5u) ^ (g2 >> 7u) ^
                        (g2 >> 8u) ^ (g2 >> 9u)) &
                       1u;
        g2 = ((g2 << 1u) | fb2) & 0x3FFu;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Strict Parameter Validators (NONFINITE > RANGE priority)
// ---------------------------------------------------------------------------

bm_status bm_gnss_acquire_params_check(const bm_gnss_acquire_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->fs_hz) || !isfinite(p->doppler_start_hz) ||
        !isfinite(p->doppler_step_hz) || !isfinite(p->code_rate_hz)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n_prn == 0u || p->n_prn > BM_GNSS_MAX_ACQ_PRNS ||
        p->n_doppler == 0u || p->n_doppler > BM_GNSS_MAX_DOPPLER ||
        p->n_samples < 64u || p->n_samples > BM_GNSS_MAX_ACQ_SAMPLES ||
        p->n_epochs == 0u || p->n_epochs > BM_GNSS_MAX_ACQ_EPOCHS ||
        p->fs_hz <= 0.0f || p->code_rate_hz < 0.0f ||
        (p->n_doppler > 1u ? p->doppler_step_hz <= 0.0f
                           : p->doppler_step_hz < 0.0f) ||
        p->excl_samples >= p->n_samples / 2u ||
        p->threads > BM_GNSS_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t tmp = 0ull;
    if (mul_u64_ovf(p->n_prn, p->n_doppler, &tmp) ||
        mul_u64_ovf(tmp, p->n_samples, &tmp) || tmp > (UINT64_MAX / 8ull)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gnss_track_params_check(const bm_gnss_track_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->fs_hz) || !isfinite(p->spacing_chips) ||
        !isfinite(p->dll_bw_hz) || !isfinite(p->pll_bw_hz) ||
        !isfinite(p->damping)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n_chan == 0u || p->n_chan > BM_GNSS_MAX_TRACK_CHANS ||
        p->n_epochs == 0u || p->n_epochs > BM_GNSS_MAX_TRACK_EPOCHS ||
        p->n_samples < 32u || p->n_samples > BM_GNSS_MAX_TRACK_SAMPLES ||
        p->fs_hz <= 0.0f || p->spacing_chips < 0.0f ||
        p->spacing_chips > 1.0f || p->dll_bw_hz < 0.0f ||
        p->dll_bw_hz > 100.0f || p->pll_bw_hz < 0.0f ||
        p->pll_bw_hz > 200.0f || p->damping < 0.0f || p->damping > 10.0f ||
        p->threads > BM_GNSS_MAX_THREADS ||
        (p->flags & ~BM_GNSS_TRACK_FLAG_PER_CHAN_IQ) != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gnss_ephem_params_check(const bm_gnss_ephem_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->batch == 0u || p->n_sat == 0u ||
        p->n_sat > BM_GNSS_MAX_EPHEM_SATS ||
        p->threads > BM_GNSS_MAX_THREADS ||
        (p->flags & ~BM_GNSS_EPHEM_FLAG_SHARED_EPHEM) != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t tmp = 0ull;
    if (mul_u64_ovf(p->batch, p->n_sat, &tmp) ||
        tmp > (UINT64_MAX / (BM_GNSS_EPHEM_STRIDE * sizeof(float)))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gnss_pvt_params_check(const bm_gnss_pvt_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->huber_k) || !isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->batch == 0u || p->n_sat < 4u || p->n_sat > BM_GNSS_MAX_PVT_SATS ||
        p->max_iters > 100u ||
        (p->loss != BM_GNSS_LOSS_L2 && p->loss != BM_GNSS_LOSS_HUBER &&
         p->loss != BM_GNSS_LOSS_TUKEY) ||
        p->huber_k < 0.0f || p->tol < 0.0f || p->tol > 1.0f ||
        p->threads > BM_GNSS_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t tmp = 0ull;
    if (mul_u64_ovf(p->batch, p->n_sat, &tmp) ||
        tmp > (UINT64_MAX / (3u * sizeof(float)))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gnss_lambda_params_check(const bm_gnss_lambda_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->batch == 0u || p->n_amb < 2u || p->n_amb > BM_GNSS_MAX_LAMBDA_DIM ||
        p->max_nodes > 20000000u || p->threads > BM_GNSS_MAX_THREADS ||
        p->flags != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t nn = (uint64_t)p->n_amb * (uint64_t)p->n_amb;
    uint64_t tmp = 0ull;
    if (mul_u64_ovf(p->batch, nn, &tmp) || tmp > (UINT64_MAX / sizeof(float))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gnss_rtk_params_check(const bm_gnss_rtk_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->wavelength_m) || !isfinite(p->sigma_code) ||
        !isfinite(p->sigma_phase) || !isfinite(p->chi2_thresh) ||
        !isfinite(p->pbias)) {
        return BM_ERR_NONFINITE;
    }
    if (p->batch == 0u || p->n_sat < 5u || p->n_sat > BM_GNSS_MAX_RTK_SATS ||
        p->n_epochs == 0u || p->n_epochs > BM_GNSS_MAX_RTK_EPOCHS ||
        p->wavelength_m < 0.0f || p->sigma_code < 0.0f ||
        p->sigma_phase < 0.0f || p->chi2_thresh < 0.0f || p->pbias < 0.0f ||
        p->threads > BM_GNSS_MAX_THREADS ||
        (p->flags & ~BM_GNSS_RTK_FLAG_STATIC_LOS) != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t tmp = 0ull;
    if (mul_u64_ovf(p->batch, p->n_epochs, &tmp) ||
        mul_u64_ovf(tmp, p->n_sat, &tmp) ||
        tmp > (UINT64_MAX / (3u * sizeof(float)))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Common Geodetic & Linear Algebra Helpers
// ---------------------------------------------------------------------------

// Exact WGS84 ECEF (x, y, z) -> geodetic (lat, lon, h) via Bowring + polish
// with pole-safe height formula h = p*cos(lat) + z*sin(lat) - a*sqrt(1 - e2*sin^2).
static inline void ecef_to_geodetic_d(double x, double y, double z,
                                      double *lat_out, double *lon_out,
                                      double *h_out)
{
    double p = hypot(x, y);
    double lon = (p > 0.0) ? atan2(y, x) : 0.0;
    if (p < 1e-12 * fabs(z) || p == 0.0) {
        double lat = (z >= 0.0) ? (0.5 * GN_PI) : (-0.5 * GN_PI);
        double h = fabs(z) - GN_WGS84_B;
        *lat_out = lat;
        *lon_out = lon;
        *h_out = h;
        return;
    }
    double th = atan2(GN_WGS84_A * z, GN_WGS84_B * p);
    double sth = sin(th), cth = cos(th);
    double lat = atan2(z + GN_WGS84_EP2 * GN_WGS84_B * sth * sth * sth,
                       p - GN_WGS84_E2 * GN_WGS84_A * cth * cth * cth);
    for (int it = 0; it < 3; it++) {
        double sl = sin(lat);
        double w = sqrt(1.0 - GN_WGS84_E2 * sl * sl);
        double N = GN_WGS84_A / w;
        lat = atan2(z + N * GN_WGS84_E2 * sl, p);
    }
    double sl = sin(lat), cl = cos(lat);
    double w = sqrt(1.0 - GN_WGS84_E2 * sl * sl);
    double h = p * cl + z * sl - GN_WGS84_A * w;
    *lat_out = lat;
    *lon_out = lon;
    *h_out = h;
}

static inline void enu_rot_d(double lat, double lon, double R[9])
{
    double sl = sin(lat), cl = cos(lat);
    double so = sin(lon), co = cos(lon);
    R[0] = -so;      R[1] = co;       R[2] = 0.0;
    R[3] = -sl * co; R[4] = -sl * so; R[5] = cl;
    R[6] = cl * co;  R[7] = cl * so;  R[8] = sl;
}

static inline uint32_t next_pow2_u32(uint32_t x)
{
    uint32_t p = 1u;
    while (p < x) p <<= 1u;
    return p;
}

// ---------------------------------------------------------------------------
// Pillar 1: Exact Gold-Code PRN & 2D Doppler-Delay PCPS FFT Acquisition
// ---------------------------------------------------------------------------

// Radix-2 Stockham / Cooley-Tukey in-place complex float FFT (interleaved).
// dir = -1 for forward DFT, +1 for inverse (unscaled).
static void fft_pow2_c32(float *buf, uint32_t n, int dir, const float *tw)
{
    // Bit-reversal permutation
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t bit = n >> 1u;
        while ((j & bit) != 0u) {
            j ^= bit;
            bit >>= 1u;
        }
        j ^= bit;
        if (i < j) {
            float tr = buf[2u * i];
            float ti = buf[2u * i + 1u];
            buf[2u * i] = buf[2u * j];
            buf[2u * i + 1u] = buf[2u * j + 1u];
            buf[2u * j] = tr;
            buf[2u * j + 1u] = ti;
        }
    }
    const float sgn = (dir < 0) ? -1.0f : 1.0f;
    // Stage 1 (len = 2, twiddle = 1)
    for (uint32_t i = 0u; i < n; i += 2u) {
        float ar = buf[2u * i], ai = buf[2u * i + 1u];
        float br = buf[2u * i + 2u], bi = buf[2u * i + 3u];
        buf[2u * i] = ar + br;
        buf[2u * i + 1u] = ai + bi;
        buf[2u * i + 2u] = ar - br;
        buf[2u * i + 3u] = ai - bi;
    }
    // Stage 2 (len = 4, twiddles = {1, ±i})
    for (uint32_t i = 0u; i < n; i += 4u) {
        float a0r = buf[2u * i], a0i = buf[2u * i + 1u];
        float a1r = buf[2u * i + 2u], a1i = buf[2u * i + 3u];
        float a2r = buf[2u * i + 4u], a2i = buf[2u * i + 5u];
        float a3r = buf[2u * i + 6u], a3i = buf[2u * i + 7u];
        float t3r = -sgn * a3i;
        float t3i = sgn * a3r;
        buf[2u * i] = a0r + a2r;
        buf[2u * i + 1u] = a0i + a2i;
        buf[2u * i + 2u] = a1r + t3r;
        buf[2u * i + 3u] = a1i + t3i;
        buf[2u * i + 4u] = a0r - a2r;
        buf[2u * i + 5u] = a0i - a2i;
        buf[2u * i + 6u] = a1r - t3r;
        buf[2u * i + 7u] = a1i - t3i;
    }
    // Higher stages (half >= 4, NEON 4-wide butterflies on interleaved float32x4x2)
    const float32x4_t vsgn = vdupq_n_f32(sgn);
    for (uint32_t half = 4u; half < n; half <<= 1u) {
        uint32_t step = half << 1u;
        uint32_t tw_stride = n / step;
        for (uint32_t i = 0u; i < n; i += step) {
            uint32_t k = 0u;
            for (; k + 4u <= half; k += 4u) {
                float wr_arr[4], wi_arr[4];
                for (uint32_t u = 0u; u < 4u; u++) {
                    uint32_t ti = (k + u) * tw_stride;
                    wr_arr[u] = tw[2u * ti];
                    wi_arr[u] = tw[2u * ti + 1u];
                }
                float32x4_t wr = vld1q_f32(wr_arr);
                float32x4_t wi = vmulq_f32(vld1q_f32(wi_arr), vsgn);
                float32x4x2_t va = vld2q_f32(&buf[2u * (i + k)]);
                float32x4x2_t vb = vld2q_f32(&buf[2u * (i + k + half)]);
                float32x4_t tr =
                    vfmsq_f32(vmulq_f32(vb.val[0], wr), vb.val[1], wi);
                float32x4_t ti =
                    vfmaq_f32(vmulq_f32(vb.val[0], wi), vb.val[1], wr);
                float32x4x2_t oa, ob;
                oa.val[0] = vaddq_f32(va.val[0], tr);
                oa.val[1] = vaddq_f32(va.val[1], ti);
                ob.val[0] = vsubq_f32(va.val[0], tr);
                ob.val[1] = vsubq_f32(va.val[1], ti);
                vst2q_f32(&buf[2u * (i + k)], oa);
                vst2q_f32(&buf[2u * (i + k + half)], ob);
            }
            for (; k < half; k++) {
                uint32_t ti = k * tw_stride;
                float wr = tw[2u * ti];
                float wi = sgn * tw[2u * ti + 1u];
                float ar = buf[2u * (i + k)], ai = buf[2u * (i + k) + 1u];
                float br = buf[2u * (i + k + half)];
                float bi = buf[2u * (i + k + half) + 1u];
                float tr = br * wr - bi * wi;
                float tv = br * wi + bi * wr;
                buf[2u * (i + k)] = ar + tr;
                buf[2u * (i + k) + 1u] = ai + tv;
                buf[2u * (i + k + half)] = ar - tr;
                buf[2u * (i + k + half) + 1u] = ai - tv;
            }
        }
    }
}

typedef struct gn_bluestein_plan {
    uint32_t N;
    uint32_t M;
    int is_pow2;
    float *tw;      // [M * 2] cos(2*pi*k/M), sin(2*pi*k/M)
    float *chirp;   // [N * 2] exp(-i*pi*n^2/N) (only for !is_pow2)
    float *b_fft;   // [M * 2] DFT_M(conj_chirp) (only for !is_pow2)
} gn_bluestein_plan;

static int gn_fft_plan_init(gn_bluestein_plan *pl, uint32_t N)
{
    memset(pl, 0, sizeof *pl);
    pl->N = N;
    pl->is_pow2 = (N & (N - 1u)) == 0u;
    pl->M = pl->is_pow2 ? N : next_pow2_u32(2u * N - 1u);
    pl->tw = (float *)malloc((size_t)pl->M * 2u * sizeof(float));
    if (pl->tw == NULL) return 0;
    for (uint32_t k = 0u; k < pl->M; k++) {
        double ang = GN_TWO_PI * (double)k / (double)pl->M;
        pl->tw[2u * k] = (float)cos(ang);
        pl->tw[2u * k + 1u] = (float)sin(ang);
    }
    if (!pl->is_pow2) {
        pl->chirp = (float *)malloc((size_t)N * 2u * sizeof(float));
        pl->b_fft = (float *)calloc((size_t)pl->M * 2u, sizeof(float));
        if (pl->chirp == NULL || pl->b_fft == NULL) {
            free(pl->tw);
            free(pl->chirp);
            free(pl->b_fft);
            memset(pl, 0, sizeof *pl);
            return 0;
        }
        for (uint32_t n = 0u; n < N; n++) {
            uint64_t n2 = ((uint64_t)n * (uint64_t)n) % (2ull * (uint64_t)N);
            double ang = GN_PI * (double)n2 / (double)N;
            double c = cos(ang), s = sin(ang);
            pl->chirp[2u * n] = (float)c;
            pl->chirp[2u * n + 1u] = (float)(-s);
            pl->b_fft[2u * n] = (float)c;
            pl->b_fft[2u * n + 1u] = (float)s;
            if (n > 0u) {
                pl->b_fft[2u * (pl->M - n)] = (float)c;
                pl->b_fft[2u * (pl->M - n) + 1u] = (float)s;
            }
        }
        fft_pow2_c32(pl->b_fft, pl->M, -1, pl->tw);
    }
    return 1;
}

static void gn_fft_plan_free(gn_bluestein_plan *pl)
{
    free(pl->tw);
    free(pl->chirp);
    free(pl->b_fft);
    memset(pl, 0, sizeof *pl);
}

// Forward or unscaled inverse DFT of length N (buf has length >= 2*M).
static void gn_fft_exec(const gn_bluestein_plan *pl, const float *in,
                        float *out, int dir, float *work)
{
    const uint32_t N = pl->N;
    if (pl->is_pow2) {
        if (in != out) memcpy(out, in, (size_t)N * 2u * sizeof(float));
        fft_pow2_c32(out, N, dir, pl->tw);
        return;
    }
    const uint32_t M = pl->M;
    // Forward Bluestein; for inverse (dir > 0), conjugate input & output
    for (uint32_t n = 0u; n < N; n++) {
        float xr = in[2u * n];
        float xi = (dir > 0) ? -in[2u * n + 1u] : in[2u * n + 1u];
        float wr = pl->chirp[2u * n], wi = pl->chirp[2u * n + 1u];
        work[2u * n] = xr * wr - xi * wi;
        work[2u * n + 1u] = xr * wi + xi * wr;
    }
    memset(&work[2u * N], 0, (size_t)(M - N) * 2u * sizeof(float));
    fft_pow2_c32(work, M, -1, pl->tw);
    const float invM = 1.0f / (float)M;
    for (uint32_t k = 0u; k < M; k++) {
        float ar = work[2u * k], ai = work[2u * k + 1u];
        float br = pl->b_fft[2u * k], bi = pl->b_fft[2u * k + 1u];
        work[2u * k] = (ar * br - ai * bi) * invM;
        work[2u * k + 1u] = (ar * bi + ai * br) * invM;
    }
    fft_pow2_c32(work, M, +1, pl->tw);
    for (uint32_t k = 0u; k < N; k++) {
        float ar = work[2u * k], ai = work[2u * k + 1u];
        float wr = pl->chirp[2u * k], wi = pl->chirp[2u * k + 1u];
        float yr = ar * wr - ai * wi;
        float yi = ar * wi + ai * wr;
        out[2u * k] = yr;
        out[2u * k + 1u] = (dir > 0) ? -yi : yi;
    }
}

typedef struct acq_iq_job {
    const float *iq_in;
    float *x_fft; // [D * K * N * 2]
    const gn_bluestein_plan *plan;
    uint32_t D, K, N;
    double fs_hz, f_start, f_step;
    uint32_t parts;
    _Atomic uint32_t err_flags;
} acq_iq_job;

static GN_NOINLINE void acq_iq_worker(void *vctx, uint32_t idx)
{
    acq_iq_job *j = (acq_iq_job *)vctx;
    const uint32_t total = j->D * j->K;
    const uint32_t start = (uint32_t)(((uint64_t)total * idx) / j->parts);
    const uint32_t end = (uint32_t)(((uint64_t)total * (idx + 1u)) / j->parts);
    if (start >= end) return;
    int slot = -1;
    float *work = (float *)gn_scratch_alloc(
        ((size_t)j->plan->M * 2u + (size_t)j->N * 2u) * sizeof(float), &slot);
    if (work == NULL) {
        atomic_fetch_or_explicit(&j->err_flags, GN_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }
    float *buf = work + (size_t)j->plan->M * 2u;
    const uint32_t N = j->N;
    for (uint32_t dk = start; dk < end; dk++) {
        uint32_t d = dk / j->K;
        uint32_t ep = dk % j->K;
        double fd = j->f_start + (double)d * j->f_step;
        double w_step = -GN_TWO_PI * fd / j->fs_hz;
        const float *iq = j->iq_in + (size_t)ep * N * 2u;
        // Re-anchored phasor wipeoff every 64 samples (exact to < 1e-6)
        double dcr = cos(w_step), dci = sin(w_step);
        for (uint32_t n0 = 0u; n0 < N; n0 += 64u) {
            uint32_t n1 = (n0 + 64u < N) ? (n0 + 64u) : N;
            double ang0 = w_step * (double)n0;
            double cr = cos(ang0), ci = sin(ang0);
            for (uint32_t n = n0; n < n1; n++) {
                float ir = iq[2u * n], ii = iq[2u * n + 1u];
                float c = (float)cr, s = (float)ci;
                buf[2u * n] = ir * c - ii * s;
                buf[2u * n + 1u] = ir * s + ii * c;
                double ncr = cr * dcr - ci * dci;
                double nci = cr * dci + ci * dcr;
                cr = ncr;
                ci = nci;
            }
        }
        float *dst = j->x_fft + (size_t)dk * N * 2u;
        gn_fft_exec(j->plan, buf, dst, -1, work);
    }
    gn_scratch_free(work, slot);
}

typedef struct acq_sat_job {
    const float *x_fft; // [D * K * N * 2]
    const uint32_t *prn_ids;
    float *corr_grid_out;
    float *peak_code_out;
    float *peak_doppler_out;
    float *peak_snr_out;
    float *peak_power_out;
    const gn_bluestein_plan *plan;
    uint32_t s0, s1, D, K, N, excl;
    double fs_hz, f_start, f_step, code_rate;
    uint32_t parts;
    _Atomic uint32_t err_flags;
    double tot_part[BM_SME_MAX_THREADS];
    double ssq_sc[BM_SME_MAX_THREADS];
    double ssq_ss[BM_SME_MAX_THREADS];
    double peak_part[BM_SME_MAX_THREADS];
} acq_sat_job;

static GN_NOINLINE void acq_sat_worker(void *vctx, uint32_t idx)
{
    acq_sat_job *j = (acq_sat_job *)vctx;
    const uint32_t cnt = j->s1 - j->s0;
    const uint32_t start = j->s0 + (uint32_t)(((uint64_t)cnt * idx) / j->parts);
    const uint32_t end =
        j->s0 + (uint32_t)(((uint64_t)cnt * (idx + 1u)) / j->parts);
    if (start >= end) return;
    const uint32_t N = j->N, D = j->D, K = j->K;
    const size_t need_floats = (size_t)j->plan->M * 2u + (size_t)N * 5u +
                               (size_t)D * (size_t)N;
    int slot = -1;
    float *mem = (float *)gn_scratch_alloc(need_floats * sizeof(float), &slot);
    if (mem == NULL) {
        atomic_fetch_or_explicit(&j->err_flags, GN_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }
    float *work = mem;
    float *r_fft = work + (size_t)j->plan->M * 2u;
    float *prod = r_fft + (size_t)N * 2u;
    float *acc = prod + (size_t)N * 2u;
    float *sgrid = acc + (size_t)N;
    const float inv_n2 = 1.0f / ((float)N * (float)N);
    const float inv_k = 1.0f / (float)K;
    const double chip_step = j->code_rate / j->fs_hz;

    double loc_tot = 0.0, loc_sc = 0.0, loc_ss = 0.0, loc_pk = 0.0;
    uint32_t loc_err = 0u;

    for (uint32_t s = start; s < end; s++) {
        int8_t ca[BM_GNSS_CA_LEN];
        bm_gnss_ca_code(j->prn_ids[s], ca, NULL);
        for (uint32_t n = 0u; n < N; n++) {
            double cm =
                fmod(floor((double)n * chip_step), (double)BM_GNSS_CA_LEN);
            uint32_t cidx = (cm >= 0.0 && cm < (double)BM_GNSS_CA_LEN)
                                ? (uint32_t)cm
                                : 0u;
            prod[2u * n] = (float)ca[cidx];
            prod[2u * n + 1u] = 0.0f;
        }
        gn_fft_exec(j->plan, prod, r_fft, -1, work);
        // Conjugate R_fft once
        for (uint32_t k = 0u; k < N; k++) r_fft[2u * k + 1u] = -r_fft[2u * k + 1u];

        float best_p = -1.0f;
        uint32_t best_d = 0u, best_tau = 0u;
        float *grid_s = (j->corr_grid_out != NULL)
                            ? (j->corr_grid_out + (size_t)s * D * N)
                            : sgrid;

        for (uint32_t d = 0u; d < D; d++) {
            float *row = grid_s + (size_t)d * N;
            for (uint32_t ep = 0u; ep < K; ep++) {
                const float *xf =
                    j->x_fft + ((size_t)d * K + (size_t)ep) * N * 2u;
                // Vectorized complex multiply X * R_conj
                uint32_t k = 0u;
                for (; k + 4u <= N; k += 4u) {
                    float32x4x2_t vx = vld2q_f32(&xf[2u * k]);
                    float32x4x2_t vr = vld2q_f32(&r_fft[2u * k]);
                    float32x4x2_t vp;
                    vp.val[0] = vfmsq_f32(vmulq_f32(vx.val[0], vr.val[0]),
                                          vx.val[1], vr.val[1]);
                    vp.val[1] = vfmaq_f32(vmulq_f32(vx.val[0], vr.val[1]),
                                          vx.val[1], vr.val[0]);
                    vst2q_f32(&prod[2u * k], vp);
                }
                for (; k < N; k++) {
                    float xr = xf[2u * k], xi = xf[2u * k + 1u];
                    float rr = r_fft[2u * k], ri = r_fft[2u * k + 1u];
                    prod[2u * k] = xr * rr - xi * ri;
                    prod[2u * k + 1u] = xr * ri + xi * rr;
                }
                gn_fft_exec(j->plan, prod, prod, +1, work);
                // Power accumulation |(1/N^2) * IFFT_unscaled(X * R*)|^2 / K
                // = |(1/N) * sum_n x[(n+tau)%N] r[n]|^2 / K.
                if (ep == 0u) {
                    for (uint32_t tau = 0u; tau < N; tau++) {
                        float yr = prod[2u * tau] * inv_n2;
                        float yi = prod[2u * tau + 1u] * inv_n2;
                        float p = (yr * yr + yi * yi) * inv_k;
                        if (!isfinite(p)) loc_err |= GN_ST_RANGE;
                        row[tau] = p;
                    }
                } else {
                    for (uint32_t tau = 0u; tau < N; tau++) {
                        float yr = prod[2u * tau] * inv_n2;
                        float yi = prod[2u * tau + 1u] * inv_n2;
                        float p = row[tau] + (yr * yr + yi * yi) * inv_k;
                        if (!isfinite(p)) loc_err |= GN_ST_RANGE;
                        row[tau] = p;
                    }
                }
            }
            for (uint32_t tau = 0u; tau < N; tau++) {
                float p = row[tau];
                if (p > best_p) {
                    best_p = p;
                    best_d = d;
                    best_tau = tau;
                }
            }
        }
        // Parabolic sub-sample code phase refinement on sqrt(P)
        const float *best_row = grid_s + (size_t)best_d * N;
        uint32_t tm = (best_tau == 0u) ? (N - 1u) : (best_tau - 1u);
        uint32_t tp = (best_tau + 1u == N) ? 0u : (best_tau + 1u);
        double mm = sqrt(fmax(0.0, (double)best_row[tm]));
        double m0 = sqrt(fmax(0.0, (double)best_row[best_tau]));
        double mp = sqrt(fmax(0.0, (double)best_row[tp]));
        double den = mm - 2.0 * m0 + mp;
        double dtau = 0.0;
        if (den < -1e-12 * m0 && m0 > 0.0) {
            dtau = 0.5 * (mm - mp) / den;
            if (dtau < -0.5) dtau = -0.5;
            if (dtau > 0.5) dtau = 0.5;
        }
        double code_chips = fmod(((double)best_tau + dtau) * chip_step,
                                 (double)BM_GNSS_CA_LEN);
        if (code_chips < 0.0) code_chips += (double)BM_GNSS_CA_LEN;
        if (code_chips >= (double)BM_GNSS_CA_LEN) code_chips = 0.0;

        // Parabolic Doppler refinement
        double ddop = 0.0;
        if (D >= 3u && best_d > 0u && best_d + 1u < D) {
            double dm = sqrt(
                fmax(0.0, (double)grid_s[(size_t)(best_d - 1u) * N + best_tau]));
            double dp = sqrt(
                fmax(0.0, (double)grid_s[(size_t)(best_d + 1u) * N + best_tau]));
            double dden = dm - 2.0 * m0 + dp;
            if (dden < -1e-12 * m0 && m0 > 0.0) {
                ddop = 0.5 * (dm - dp) / dden;
                if (ddop < -0.5) ddop = -0.5;
                if (ddop > 0.5) ddop = 0.5;
            }
        }
        double peak_dop = j->f_start + ((double)best_d + ddop) * j->f_step;
        if (!isfinite((float)code_chips) || !isfinite((float)peak_dop)) {
            loc_err |= GN_ST_RANGE;
        }

        // Second peak outside exclusion zone in best Doppler bin
        float sec_p = 0.0f;
        for (uint32_t tau = 0u; tau < N; tau++) {
            uint32_t diff =
                tau >= best_tau ? (tau - best_tau) : (best_tau - tau);
            uint32_t cdist = (N - diff < diff) ? (N - diff) : diff;
            if (cdist > j->excl && best_row[tau] > sec_p) sec_p = best_row[tau];
        }
        float snr = (sec_p > 0.0f)
                        ? (best_p / sec_p)
                        : (best_p > 0.0f ? 1.0e30f : 0.0f);
        if (!isfinite(snr)) snr = 1.0e30f;

        j->peak_code_out[s] = (float)code_chips;
        j->peak_doppler_out[s] = (float)peak_dop;
        j->peak_snr_out[s] = snr;
        if (j->peak_power_out != NULL) j->peak_power_out[s] = best_p;

        loc_tot += (double)snr;
        ssq_add_d((double)snr, &loc_sc, &loc_ss);
        if ((double)snr > loc_pk) loc_pk = (double)snr;
    }
    if (loc_err != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, loc_err, memory_order_relaxed);
    }
    j->tot_part[idx] = loc_tot;
    j->ssq_sc[idx] = loc_sc;
    j->ssq_ss[idx] = loc_ss;
    j->peak_part[idx] = loc_pk;
    gn_scratch_free(mem, slot);
}

GN_HIDDEN bm_status bm_gnss_cpu_acquire_range(
    const float *iq_in, const uint32_t *prn_ids, float *corr_grid_out,
    float *peak_code_out, float *peak_doppler_out, float *peak_snr_out,
    float *peak_power_out, const bm_gnss_acquire_params *params, uint32_t s0,
    uint32_t s1, double *tot_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out)
{
    if (s0 >= s1) {
        if (tot_out != NULL) *tot_out = 0.0;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    const uint32_t D = params->n_doppler;
    const uint32_t N = params->n_samples;
    const uint32_t K = params->n_epochs;
    const double code_rate = (params->code_rate_hz == 0.0f)
                                 ? GN_CA_RATE_DEFAULT
                                 : (double)params->code_rate_hz;
    uint32_t excl = params->excl_samples;
    if (excl == 0u) {
        double spc = ceil((double)params->fs_hz / code_rate);
        if (!isfinite(spc) || spc >= (double)(N / 2u)) excl = N / 2u - 1u;
        else if (spc < 1.0) excl = 1u;
        else excl = (uint32_t)spc;
    }

    // Strict NONFINITE > RANGE data validation
    uint32_t bad = 0u;
    const size_t iq_cnt = (size_t)K * (size_t)N * 2u;
    for (size_t i = 0u; i < iq_cnt; i++) {
        if (!isfinite(iq_in[i])) {
            bad |= GN_ST_NONFINITE;
            break;
        }
    }
    for (uint32_t s = s0; s < s1; s++) {
        if (prn_ids[s] < 1u || prn_ids[s] > BM_GNSS_MAX_PRN_ID) {
            bad |= GN_ST_RANGE;
        }
    }
    const double fd_end = (double)params->doppler_start_hz +
                          (double)(D - 1u) * (double)params->doppler_step_hz;
    if (!isfinite((float)(code_rate / (double)params->fs_hz)) ||
        !isfinite((float)fd_end) ||
        !isfinite((float)((double)params->doppler_start_hz /
                          (double)params->fs_hz)) ||
        !isfinite((float)(fd_end / (double)params->fs_hz))) {
        bad |= GN_ST_RANGE;
    }
    if (bad != 0u) return flags_to_status(bad);

    gn_bluestein_plan plan;
    if (!gn_fft_plan_init(&plan, N)) return BM_ERR_MEMORY;

    int xslot = -1;
    float *x_fft = (float *)gn_scratch_alloc(
        (size_t)D * (size_t)K * (size_t)N * 2u * sizeof(float), &xslot);
    if (x_fft == NULL) {
        gn_fft_plan_free(&plan);
        return BM_ERR_MEMORY;
    }

    // Phase 1: Doppler wipeoff + forward FFT of IQ shared across all PRNs
    uint32_t iq_parts = resolve_threads(params->threads, D * K, 1u);
    acq_iq_job iq_job;
    memset(&iq_job, 0, sizeof iq_job);
    iq_job.iq_in = iq_in;
    iq_job.x_fft = x_fft;
    iq_job.plan = &plan;
    iq_job.D = D;
    iq_job.K = K;
    iq_job.N = N;
    iq_job.fs_hz = (double)params->fs_hz;
    iq_job.f_start = (double)params->doppler_start_hz;
    iq_job.f_step = (double)params->doppler_step_hz;
    iq_job.parts = iq_parts;
    atomic_init(&iq_job.err_flags, 0u);
    if (iq_parts <= 1u) {
        acq_iq_worker(&iq_job, 0u);
    } else {
        bm_sme_pool_run(acq_iq_worker, &iq_job, iq_parts);
    }
    uint32_t ef = atomic_load(&iq_job.err_flags);
    if (ef != 0u) {
        gn_scratch_free(x_fft, xslot);
        gn_fft_plan_free(&plan);
        return flags_to_status(ef);
    }

    // Phase 2: Per-PRN conjugate multiply + IFFT + non-coherent accumulation
    uint32_t sat_parts = resolve_threads(params->threads, s1 - s0, 1u);
    acq_sat_job sat_job;
    memset(&sat_job, 0, sizeof sat_job);
    sat_job.x_fft = x_fft;
    sat_job.prn_ids = prn_ids;
    sat_job.corr_grid_out = corr_grid_out;
    sat_job.peak_code_out = peak_code_out;
    sat_job.peak_doppler_out = peak_doppler_out;
    sat_job.peak_snr_out = peak_snr_out;
    sat_job.peak_power_out = peak_power_out;
    sat_job.plan = &plan;
    sat_job.s0 = s0;
    sat_job.s1 = s1;
    sat_job.D = D;
    sat_job.K = K;
    sat_job.N = N;
    sat_job.excl = excl;
    sat_job.fs_hz = (double)params->fs_hz;
    sat_job.f_start = (double)params->doppler_start_hz;
    sat_job.f_step = (double)params->doppler_step_hz;
    sat_job.code_rate = code_rate;
    sat_job.parts = sat_parts;
    atomic_init(&sat_job.err_flags, 0u);
    if (sat_parts <= 1u) {
        acq_sat_worker(&sat_job, 0u);
    } else {
        bm_sme_pool_run(acq_sat_worker, &sat_job, sat_parts);
    }
    ef = atomic_load(&sat_job.err_flags);
    gn_scratch_free(x_fft, xslot);
    gn_fft_plan_free(&plan);
    if (ef != 0u) return flags_to_status(ef);

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < sat_parts; t++) {
        tot += sat_job.tot_part[t];
        ssq_merge_d(sc, ss, sat_job.ssq_sc[t], sat_job.ssq_ss[t], &sc, &ss);
        if (sat_job.peak_part[t] > pk) pk = sat_job.peak_part[t];
    }
    if (tot_out != NULL) *tot_out = tot;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_gnss_acquire_f32(
    const float *iq_in, const uint32_t *prn_ids, float *corr_grid_out,
    float *peak_code_out, float *peak_doppler_out, float *peak_snr_out,
    float *peak_power_out, const bm_gnss_acquire_params *params,
    bm_gnss_info *info)
{
    bm_status st = bm_gnss_acquire_params_check(params);
    if (st != BM_OK) return st;
    if (iq_in == NULL || prn_ids == NULL || peak_code_out == NULL ||
        peak_doppler_out == NULL || peak_snr_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t iq_bytes =
        (size_t)params->n_epochs * params->n_samples * 2u * sizeof(float);
    const size_t prn_bytes = (size_t)params->n_prn * sizeof(uint32_t);
    const size_t grid_bytes = (size_t)params->n_prn * params->n_doppler *
                              params->n_samples * sizeof(float);
    const size_t s_bytes = (size_t)params->n_prn * sizeof(float);
    gn_cpu_range outs[5] = {
        {corr_grid_out, corr_grid_out != NULL ? grid_bytes : 0u},
        {peak_code_out, s_bytes},
        {peak_doppler_out, s_bytes},
        {peak_snr_out, s_bytes},
        {peak_power_out, peak_power_out != NULL ? s_bytes : 0u},
    };
    gn_cpu_range ins[2] = {{iq_in, iq_bytes}, {prn_ids, prn_bytes}};
    if (check_cpu_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_gnss_cpu_acquire_range(iq_in, prn_ids, corr_grid_out, peak_code_out,
                                   peak_doppler_out, peak_snr_out,
                                   peak_power_out, params, 0u, params->n_prn,
                                   &tot, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_prn;
        info->total_value = tot;
        info->output_rms = ssq_rms_d(sc, ss, params->n_prn);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Multi-Channel EPL Code/Carrier Tracking Correlators & Loop Update
// ---------------------------------------------------------------------------

typedef struct track_job {
    const float *iq_in;
    const uint32_t *prn_ids;
    const float *init_state;
    float *corr_out;
    float *disc_out;
    float *final_state_out;
    uint32_t c0, c1, T, N, per_chan_iq;
    double fs_hz, spacing, k1_dll, k2_dll, k1_pll, k2_pll;
    uint32_t parts;
    _Atomic uint32_t err_flags;
    double tot_part[BM_SME_MAX_THREADS];
    double ssq_sc[BM_SME_MAX_THREADS];
    double ssq_ss[BM_SME_MAX_THREADS];
    double peak_part[BM_SME_MAX_THREADS];
} track_job;

static inline uint32_t wrap_chip_idx(double ph)
{
    double fl = floor(ph);
    double m = fmod(fl, (double)BM_GNSS_CA_LEN);
    int32_t idx = (int32_t)m;
    if (idx < 0) idx += (int32_t)BM_GNSS_CA_LEN;
    if (idx >= (int32_t)BM_GNSS_CA_LEN) idx -= (int32_t)BM_GNSS_CA_LEN;
    return (uint32_t)idx;
}

static GN_NOINLINE void track_worker(void *vctx, uint32_t idx)
{
    track_job *j = (track_job *)vctx;
    const uint32_t cnt = j->c1 - j->c0;
    const uint32_t start = j->c0 + (uint32_t)(((uint64_t)cnt * idx) / j->parts);
    const uint32_t end =
        j->c0 + (uint32_t)(((uint64_t)cnt * (idx + 1u)) / j->parts);
    if (start >= end) return;

    const uint32_t T = j->T, N = j->N;
    const double inv_n = 1.0 / (double)N;
    const double t_coh = (double)N / j->fs_hz;
    const double half_d = 0.5 * j->spacing;
    const double dll_scale = 1.0 - half_d;

    double loc_tot = 0.0, loc_sc = 0.0, loc_ss = 0.0, loc_pk = 0.0;
    uint32_t loc_err = 0u;

    for (uint32_t c = start; c < end; c++) {
        int8_t ca[BM_GNSS_CA_LEN];
        bm_gnss_ca_code(j->prn_ids[c], ca, NULL);

        const float *st0 = j->init_state + (size_t)c * BM_GNSS_TRACK_STATE_STRIDE;
        double code_ph = fmod((double)st0[0], (double)BM_GNSS_CA_LEN);
        if (code_ph < 0.0) code_ph += (double)BM_GNSS_CA_LEN;
        double code_rate = (double)st0[1];
        double carr_ph = remainder((double)st0[2], GN_TWO_PI);
        double carr_freq = (double)st0[3];
        double prev_dll = (double)st0[4];
        double prev_pll = (double)st0[5];

        const float *iq_base =
            j->per_chan_iq
                ? (j->iq_in + (size_t)c * (size_t)T * (size_t)N * 2u)
                : j->iq_in;

        for (uint32_t ep = 0u; ep < T; ep++) {
            const float *iq = iq_base + (size_t)ep * (size_t)N * 2u;
            double w_step = -GN_TWO_PI * carr_freq / j->fs_hz;
            double c_step = code_rate / j->fs_hz;
            if (!isfinite((float)w_step) || !isfinite((float)c_step)) {
                loc_err |= GN_ST_RANGE;
                break;
            }
            double dcr = cos(w_step), dci = sin(w_step);

            double ie = 0.0, qe = 0.0, ip = 0.0, qp = 0.0, il = 0.0, ql = 0.0;
            for (uint32_t n0 = 0u; n0 < N; n0 += 32u) {
                uint32_t n1 = (n0 + 32u < N) ? (n0 + 32u) : N;
                double ang0 =
                    -carr_ph + remainder(w_step * (double)n0, GN_TWO_PI);
                double cr = cos(ang0), ci = sin(ang0);
                double ph = code_ph + (double)n0 * c_step;
                for (uint32_t n = n0; n < n1; n++) {
                    double ir = (double)iq[2u * n];
                    double ii = (double)iq[2u * n + 1u];
                    double zr = ir * cr - ii * ci;
                    double zi = ir * ci + ii * cr;
                    double ce = (double)ca[wrap_chip_idx(ph + half_d)];
                    double cp = (double)ca[wrap_chip_idx(ph)];
                    double cl = (double)ca[wrap_chip_idx(ph - half_d)];
                    ie += zr * ce;
                    qe += zi * ce;
                    ip += zr * cp;
                    qp += zi * cp;
                    il += zr * cl;
                    ql += zi * cl;
                    double ncr = cr * dcr - ci * dci;
                    double nci = cr * dci + ci * dcr;
                    cr = ncr;
                    ci = nci;
                    ph += c_step;
                }
            }
            ie *= inv_n;
            qe *= inv_n;
            ip *= inv_n;
            qp *= inv_n;
            il *= inv_n;
            ql *= inv_n;
            if (!isfinite((float)ie) || !isfinite((float)qe) ||
                !isfinite((float)ip) || !isfinite((float)qp) ||
                !isfinite((float)il) || !isfinite((float)ql)) {
                loc_err |= GN_ST_RANGE;
            }
            float *co = j->corr_out + ((size_t)c * T + ep) * 6u;
            co[0] = (float)ie;
            co[1] = (float)qe;
            co[2] = (float)ip;
            co[3] = (float)qp;
            co[4] = (float)il;
            co[5] = (float)ql;

            double mag_e = hypot(ie, qe);
            double mag_l = hypot(il, ql);
            double el_sum = mag_e + mag_l;
            double e_dll = (el_sum > 0.0) ? (dll_scale * (mag_e - mag_l) / el_sum)
                                          : 0.0;
            double e_pll = 0.0;
            if (ip != 0.0 || qp != 0.0) {
                e_pll = (ip == 0.0)
                            ? (qp > 0.0 ? 0.25 : -0.25)
                            : (atan(qp / ip) / GN_TWO_PI);
            }
            if (j->disc_out != NULL) {
                if (!isfinite((float)e_dll) || !isfinite((float)e_pll)) {
                    loc_err |= GN_ST_RANGE;
                }
                float *dout = j->disc_out + ((size_t)c * T + ep) * 2u;
                dout[0] = (float)e_dll;
                dout[1] = (float)e_pll;
            }

            // Advance NCO phases to end of epoch, then update 2nd-order PI loops
            code_ph = fmod(code_ph + code_rate * t_coh, (double)BM_GNSS_CA_LEN);
            if (code_ph < 0.0) code_ph += (double)BM_GNSS_CA_LEN;
            if (code_ph >= (double)BM_GNSS_CA_LEN) code_ph = 0.0;
            double dphi = fmod(carr_freq * t_coh, 1.0) * GN_TWO_PI;
            carr_ph = remainder(carr_ph + dphi, GN_TWO_PI);

            if (j->k1_dll > 0.0 || j->k2_dll > 0.0) {
                code_rate +=
                    j->k1_dll * e_dll + j->k2_dll * (e_dll - prev_dll);
                if (code_rate < 1.0) code_rate = 1.0;
                prev_dll = e_dll;
            }
            if (j->k1_pll > 0.0 || j->k2_pll > 0.0) {
                carr_freq +=
                    j->k1_pll * e_pll + j->k2_pll * (e_pll - prev_pll);
                prev_pll = e_pll;
            }

            double pmag = hypot(ip, qp);
            loc_tot += pmag;
            ssq_add_d(pmag, &loc_sc, &loc_ss);
            if (pmag > loc_pk) loc_pk = pmag;
        }
        if (j->final_state_out != NULL) {
            if (!isfinite((float)code_ph) || !isfinite((float)code_rate) ||
                !isfinite((float)carr_ph) || !isfinite((float)carr_freq) ||
                !isfinite((float)prev_dll) || !isfinite((float)prev_pll)) {
                loc_err |= GN_ST_RANGE;
            }
            float *fo =
                j->final_state_out + (size_t)c * BM_GNSS_TRACK_STATE_STRIDE;
            fo[0] = (float)code_ph;
            fo[1] = (float)code_rate;
            fo[2] = (float)carr_ph;
            fo[3] = (float)carr_freq;
            fo[4] = (float)prev_dll;
            fo[5] = (float)prev_pll;
        }
    }
    if (loc_err != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, loc_err, memory_order_relaxed);
    }
    j->tot_part[idx] = loc_tot;
    j->ssq_sc[idx] = loc_sc;
    j->ssq_ss[idx] = loc_ss;
    j->peak_part[idx] = loc_pk;
}

GN_HIDDEN bm_status bm_gnss_cpu_track_range(
    const float *iq_in, const uint32_t *prn_ids, const float *init_state,
    float *corr_out, float *disc_out, float *final_state_out,
    const bm_gnss_track_params *params, uint32_t c0, uint32_t c1,
    double *tot_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    if (c0 >= c1) {
        if (tot_out != NULL) *tot_out = 0.0;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    const uint32_t per_chan =
        (params->flags & BM_GNSS_TRACK_FLAG_PER_CHAN_IQ) != 0u ? 1u : 0u;
    const size_t ep_iq = (size_t)params->n_epochs * params->n_samples * 2u;

    uint32_t bad = 0u;
    if (per_chan) {
        for (uint32_t c = c0; c < c1; c++) {
            const float *iq = iq_in + (size_t)c * ep_iq;
            for (size_t i = 0u; i < ep_iq; i++) {
                if (!isfinite(iq[i])) {
                    bad |= GN_ST_NONFINITE;
                    break;
                }
            }
            if ((bad & GN_ST_NONFINITE) != 0u) break;
        }
    } else {
        for (size_t i = 0u; i < ep_iq; i++) {
            if (!isfinite(iq_in[i])) {
                bad |= GN_ST_NONFINITE;
                break;
            }
        }
    }
    for (uint32_t c = c0; c < c1; c++) {
        if (prn_ids[c] < 1u || prn_ids[c] > BM_GNSS_MAX_PRN_ID) {
            bad |= GN_ST_RANGE;
        }
        const float *s = init_state + (size_t)c * BM_GNSS_TRACK_STATE_STRIDE;
        for (uint32_t k = 0u; k < BM_GNSS_TRACK_STATE_STRIDE; k++) {
            if (!isfinite(s[k])) bad |= GN_ST_NONFINITE;
        }
        if (isfinite(s[1]) && s[1] <= 0.0f) bad |= GN_ST_RANGE;
    }
    if (bad != 0u) return flags_to_status(bad);

    const double spacing =
        (params->spacing_chips == 0.0f) ? 0.5 : (double)params->spacing_chips;
    const double zeta =
        (params->damping == 0.0f) ? 0.7071067811865475 : (double)params->damping;
    const double t_coh = (double)params->n_samples / (double)params->fs_hz;
    const double wn_factor = (8.0 * zeta) / (4.0 * zeta * zeta + 1.0);
    const double wn_dll = wn_factor * (double)params->dll_bw_hz;
    const double wn_pll = wn_factor * (double)params->pll_bw_hz;
    if (!isfinite((float)(wn_dll * wn_dll * t_coh)) ||
        !isfinite((float)(2.0 * zeta * wn_dll)) ||
        !isfinite((float)(wn_pll * wn_pll * t_coh)) ||
        !isfinite((float)(2.0 * zeta * wn_pll))) {
        return BM_ERR_RANGE;
    }

    uint32_t parts = resolve_threads(params->threads, c1 - c0, 1u);
    track_job job;
    memset(&job, 0, sizeof job);
    job.iq_in = iq_in;
    job.prn_ids = prn_ids;
    job.init_state = init_state;
    job.corr_out = corr_out;
    job.disc_out = disc_out;
    job.final_state_out = final_state_out;
    job.c0 = c0;
    job.c1 = c1;
    job.T = params->n_epochs;
    job.N = params->n_samples;
    job.per_chan_iq = per_chan;
    job.fs_hz = (double)params->fs_hz;
    job.spacing = spacing;
    job.k1_dll = wn_dll * wn_dll * t_coh;
    job.k2_dll = 2.0 * zeta * wn_dll;
    job.k1_pll = wn_pll * wn_pll * t_coh;
    job.k2_pll = 2.0 * zeta * wn_pll;
    job.parts = parts;
    atomic_init(&job.err_flags, 0u);

    if (parts <= 1u) {
        track_worker(&job, 0u);
    } else {
        bm_sme_pool_run(track_worker, &job, parts);
    }
    uint32_t ef = atomic_load(&job.err_flags);
    if (ef != 0u) return flags_to_status(ef);

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        tot += job.tot_part[t];
        ssq_merge_d(sc, ss, job.ssq_sc[t], job.ssq_ss[t], &sc, &ss);
        if (job.peak_part[t] > pk) pk = job.peak_part[t];
    }
    if (tot_out != NULL) *tot_out = tot;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_gnss_track_f32(
    const float *iq_in, const uint32_t *prn_ids, const float *init_state,
    float *corr_out, float *disc_out, float *final_state_out,
    const bm_gnss_track_params *params, bm_gnss_info *info)
{
    bm_status st = bm_gnss_track_params_check(params);
    if (st != BM_OK) return st;
    if (iq_in == NULL || prn_ids == NULL || init_state == NULL ||
        corr_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t iq_ch =
        (params->flags & BM_GNSS_TRACK_FLAG_PER_CHAN_IQ) ? params->n_chan : 1u;
    const size_t iq_bytes = iq_ch * params->n_epochs * params->n_samples * 2u *
                            sizeof(float);
    const size_t prn_bytes = (size_t)params->n_chan * sizeof(uint32_t);
    const size_t st_bytes =
        (size_t)params->n_chan * BM_GNSS_TRACK_STATE_STRIDE * sizeof(float);
    const size_t co_bytes =
        (size_t)params->n_chan * params->n_epochs * 6u * sizeof(float);
    const size_t di_bytes =
        (size_t)params->n_chan * params->n_epochs * 2u * sizeof(float);
    gn_cpu_range outs[3] = {
        {corr_out, co_bytes},
        {disc_out, disc_out != NULL ? di_bytes : 0u},
        {final_state_out, final_state_out != NULL ? st_bytes : 0u},
    };
    gn_cpu_range ins[3] = {
        {iq_in, iq_bytes}, {prn_ids, prn_bytes}, {init_state, st_bytes}};
    if (check_cpu_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_gnss_cpu_track_range(iq_in, prn_ids, init_state, corr_out, disc_out,
                                 final_state_out, params, 0u, params->n_chan,
                                 &tot, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_chan;
        info->total_value = tot;
        info->output_rms =
            ssq_rms_d(sc, ss, (size_t)params->n_chan * params->n_epochs);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Broadcast Ephemeris Keplerian Orbit, Sagnac & Atmospheric Delays
// ---------------------------------------------------------------------------

typedef struct ephem_job {
    const float *ephem;
    const float *t_tx;
    const float *rx_ecef;
    const float *meteo;
    double alpha[4];
    double beta[4];
    float *sat_ecef_out;
    float *sat_clk_out;
    float *atmos_out;
    float *el_az_out;
    uint32_t b0, b1, S, shared_ephem;
    uint32_t parts;
    _Atomic uint32_t err_flags;
    double tot_part[BM_SME_MAX_THREADS];
    double ssq_sc[BM_SME_MAX_THREADS];
    double ssq_ss[BM_SME_MAX_THREADS];
    double peak_part[BM_SME_MAX_THREADS];
} ephem_job;

static GN_NOINLINE void ephem_worker(void *vctx, uint32_t idx)
{
    ephem_job *j = (ephem_job *)vctx;
    const uint32_t cnt = j->b1 - j->b0;
    const uint32_t start = j->b0 + (uint32_t)(((uint64_t)cnt * idx) / j->parts);
    const uint32_t end =
        j->b0 + (uint32_t)(((uint64_t)cnt * (idx + 1u)) / j->parts);
    if (start >= end) return;

    const uint32_t S = j->S;
    double loc_tot = 0.0, loc_sc = 0.0, loc_ss = 0.0, loc_pk = 0.0;
    uint32_t loc_err = 0u;

    for (uint32_t b = start; b < end; b++) {
        const float *rx = j->rx_ecef + (size_t)b * 3u;
        double rx_x = (double)rx[0], rx_y = (double)rx[1], rx_z = (double)rx[2];
        double lat = 0.0, lon = 0.0, h = 0.0;
        ecef_to_geodetic_d(rx_x, rx_y, rx_z, &lat, &lon, &h);
        double R_enu[9];
        enu_rot_d(lat, lon, R_enu);

        // Surface meteorology (caller-supplied or standard atmosphere)
        double P_hPa, T_K, rh;
        if (j->meteo != NULL) {
            P_hPa = (double)j->meteo[(size_t)b * 3u + 0u];
            T_K = (double)j->meteo[(size_t)b * 3u + 1u];
            rh = (double)j->meteo[(size_t)b * 3u + 2u];
        } else {
            double hc = h < 0.0 ? 0.0 : (h > 40000.0 ? 40000.0 : h);
            double tf = 1.0 - 2.2557e-5 * hc;
            if (tf < 0.05) tf = 0.05;
            P_hPa = 1013.25 * pow(tf, 5.2568);
            T_K = 288.15 - 0.0065 * hc;
            if (T_K < 180.0) T_K = 180.0;
            rh = 0.5;
        }
        double ew = 6.108 * rh * exp((17.15 * T_K - 4684.0) / (T_K - 38.45));
        double h_pos = h > 0.0 ? h : 0.0;
        double z_den = 1.0 - 0.00266 * cos(2.0 * lat) - 2.8e-7 * h_pos;
        if (z_den < 0.1) z_den = 0.1;
        double z_trop =
            (0.0022768 * P_hPa) / z_den + 0.002277 * (1255.0 / T_K + 0.05) * ew;

        double phi_u = lat / GN_PI;
        double lam_u = lon / GN_PI;

        for (uint32_t s = 0u; s < S; s++) {
            const size_t bs = (size_t)b * S + s;
            const float *ep = j->ephem + (j->shared_ephem ? (size_t)s : bs) *
                                             BM_GNSS_EPHEM_STRIDE;
            double t_tx = (double)j->t_tx[bs];
            double t_oe = (double)ep[0];
            double sq_a = (double)ep[1];
            double ecc = (double)ep[2];
            double m0 = (double)ep[3];
            double dn = (double)ep[4];
            double om = (double)ep[5];
            double om0 = (double)ep[6];
            double omd = (double)ep[7];
            double i0 = (double)ep[8];
            double idot = (double)ep[9];
            double cuc = (double)ep[10], cus = (double)ep[11];
            double crc = (double)ep[12], crs = (double)ep[13];
            double cic = (double)ep[14], cis = (double)ep[15];
            double t_oc = (double)ep[16];
            double af0 = (double)ep[17], af1 = (double)ep[18],
                   af2 = (double)ep[19];
            double t_gd = (double)ep[20];

            double tk = t_tx - t_oe;
            if (tk > 302400.0) tk -= 604800.0;
            if (tk < -302400.0) tk += 604800.0;

            double A = sq_a * sq_a;
            double n0 = sqrt(GN_MU_EARTH / (A * A * A));
            double n = n0 + dn;
            double Mk = remainder(m0 + n * tk, GN_TWO_PI);

            // Damped Newton-Raphson for Kepler's equation E - e*sin(E) = Mk
            double Ek = Mk + ecc * sin(Mk);
            for (int it = 0; it < 12; it++) {
                double f = Ek - ecc * sin(Ek) - Mk;
                double df = 1.0 - ecc * cos(Ek);
                double dE = f / df;
                Ek -= dE;
                if (fabs(dE) < 1e-13) break;
            }
            double sE = sin(Ek), cE = cos(Ek);
            double one_m_ec = 1.0 - ecc * cE;
            double nu = atan2(sqrt(1.0 - ecc * ecc) * sE, cE - ecc);
            double phi_k = nu + om;
            double s2p = sin(2.0 * phi_k), c2p = cos(2.0 * phi_k);

            double uk = phi_k + cus * s2p + cuc * c2p;
            double rk = A * one_m_ec + crs * s2p + crc * c2p;
            double ik = i0 + cis * s2p + cic * c2p + idot * tk;

            double xp = rk * cos(uk), yp = rk * sin(uk);
            double omk = om0 + (omd - GN_OMEGA_E) * tk - GN_OMEGA_E * t_oe;
            double som = sin(omk), com = cos(omk);
            double si = sin(ik), ci = cos(ik);

            double x0 = xp * com - yp * ci * som;
            double y0 = xp * som + yp * ci * com;
            double z0 = yp * si;

            // Relativistic + broadcast clock correction
            double dt_c = t_tx - t_oc;
            if (dt_c > 302400.0) dt_c -= 604800.0;
            if (dt_c < -302400.0) dt_c += 604800.0;
            double dtr = GN_F_REL * ecc * sq_a * sE;
            double clk = af0 + af1 * dt_c + af2 * dt_c * dt_c + dtr - t_gd;

            // Earth-rotation Sagnac correction during transit time tau
            double dx0 = x0 - rx_x, dy0 = y0 - rx_y, dz0 = z0 - rx_z;
            double rng = sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
            double th_e = GN_OMEGA_E * (rng / GN_C_LIGHT);
            double ce = cos(th_e), se = sin(th_e);
            double sx = x0 * ce + y0 * se;
            double sy = -x0 * se + y0 * ce;
            double sz = z0;

            // Local ENU elevation & azimuth
            double dx = sx - rx_x, dy = sy - rx_y, dz = sz - rx_z;
            double e_e = R_enu[0] * dx + R_enu[1] * dy + R_enu[2] * dz;
            double e_n = R_enu[3] * dx + R_enu[4] * dy + R_enu[5] * dz;
            double e_u = R_enu[6] * dx + R_enu[7] * dy + R_enu[8] * dz;
            double horiz = hypot(e_e, e_n);
            double el = atan2(e_u, horiz);
            double az = atan2(e_e, e_n);
            if (az < 0.0) az += GN_TWO_PI;

            // Klobuchar ionospheric slant delay (IS-GPS-200N Table 20-X)
            double e_sc = (el > 0.0 ? el : 0.0) / GN_PI;
            double psi = 0.0137 / (e_sc + 0.11) - 0.022;
            double phi_i = phi_u + psi * cos(az);
            if (phi_i > 0.416) phi_i = 0.416;
            if (phi_i < -0.416) phi_i = -0.416;
            double lam_i = lam_u + (psi * sin(az)) / cos(GN_PI * phi_i);
            double phi_m = phi_i + 0.064 * cos(GN_PI * (lam_i - 1.617));
            double t_loc = fmod(43200.0 * lam_i + t_tx, 86400.0);
            if (t_loc < 0.0) t_loc += 86400.0;
            double f_iono = 1.0 + 16.0 * pow(0.53 - e_sc, 3.0);
            double per = j->beta[0] +
                         phi_m * (j->beta[1] +
                                  phi_m * (j->beta[2] + phi_m * j->beta[3]));
            if (per < 72000.0) per = 72000.0;
            double amp = j->alpha[0] +
                         phi_m * (j->alpha[1] +
                                  phi_m * (j->alpha[2] + phi_m * j->alpha[3]));
            if (amp < 0.0) amp = 0.0;
            double x_ph = GN_TWO_PI * (t_loc - 50400.0) / per;
            double t_iono = 5.0e-9;
            if (fabs(x_ph) < 1.57) {
                double x2 = x_ph * x_ph;
                t_iono += amp * (1.0 - 0.5 * x2 + (x2 * x2) / 24.0);
            }
            double iono_m = GN_C_LIGHT * f_iono * t_iono;

            // Saastamoinen + Black-Eisner monotonic elevation mapping
            const double el_min = 5.0 * (GN_PI / 180.0);
            double el_c = el > el_min ? el : el_min;
            double sel = sin(el_c);
            double map_t = 1.001 / sqrt(0.002001 + sel * sel);
            double trop_m = map_t * z_trop;

            if (!isfinite(per) || !isfinite(amp) || !isfinite((float)sx) ||
                !isfinite((float)sy) || !isfinite((float)sz) ||
                !isfinite((float)clk) || !isfinite((float)iono_m) ||
                !isfinite((float)trop_m) || !isfinite((float)el) ||
                !isfinite((float)az)) {
                loc_err |= GN_ST_RANGE;
            }
            j->sat_ecef_out[bs * 3u + 0u] = (float)sx;
            j->sat_ecef_out[bs * 3u + 1u] = (float)sy;
            j->sat_ecef_out[bs * 3u + 2u] = (float)sz;
            j->sat_clk_out[bs] = (float)clk;
            j->atmos_out[bs * 2u + 0u] = (float)iono_m;
            j->atmos_out[bs * 2u + 1u] = (float)trop_m;
            if (j->el_az_out != NULL) {
                j->el_az_out[bs * 2u + 0u] = (float)el;
                j->el_az_out[bs * 2u + 1u] = (float)az;
            }

            double delay = iono_m + trop_m;
            loc_tot += delay;
            ssq_add_d(delay, &loc_sc, &loc_ss);
            if (delay > loc_pk) loc_pk = delay;
        }
    }
    if (loc_err != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, loc_err, memory_order_relaxed);
    }
    j->tot_part[idx] = loc_tot;
    j->ssq_sc[idx] = loc_sc;
    j->ssq_ss[idx] = loc_ss;
    j->peak_part[idx] = loc_pk;
}

GN_HIDDEN bm_status bm_gnss_cpu_ephem_range(
    const float *ephem, const float *t_tx, const float *rx_ecef,
    const float *klob_alpha, const float *klob_beta, const float *meteo,
    float *sat_ecef_out, float *sat_clk_out, float *atmos_out, float *el_az_out,
    const bm_gnss_ephem_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    if (b0 >= b1) {
        if (tot_out != NULL) *tot_out = 0.0;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    const uint32_t S = params->n_sat;
    const uint32_t shared_ep =
        (params->flags & BM_GNSS_EPHEM_FLAG_SHARED_EPHEM) != 0u ? 1u : 0u;

    // Strict NONFINITE > RANGE validation
    uint32_t bad = 0u;
    const uint32_t ep_start = shared_ep ? 0u : (b0 * S);
    const uint32_t ep_end = shared_ep ? S : (b1 * S);
    for (uint32_t r = ep_start; r < ep_end; r++) {
        const float *ep = ephem + (size_t)r * BM_GNSS_EPHEM_STRIDE;
        for (uint32_t k = 0u; k < BM_GNSS_EPHEM_STRIDE; k++) {
            if (!isfinite(ep[k])) bad |= GN_ST_NONFINITE;
        }
        if (isfinite(ep[1]) && ep[1] <= 0.0f) bad |= GN_ST_RANGE;
        if (isfinite(ep[2]) && (ep[2] < 0.0f || ep[2] >= 0.99f)) {
            bad |= GN_ST_RANGE;
        }
    }
    for (uint32_t b = b0; b < b1; b++) {
        const float *rx = rx_ecef + (size_t)b * 3u;
        int rx_fin = isfinite(rx[0]) && isfinite(rx[1]) && isfinite(rx[2]);
        if (!rx_fin) {
            bad |= GN_ST_NONFINITE;
        } else if (rx[0] == 0.0f && rx[1] == 0.0f && rx[2] == 0.0f) {
            bad |= GN_ST_RANGE;
        }
        for (uint32_t s = 0u; s < S; s++) {
            if (!isfinite(t_tx[(size_t)b * S + s])) bad |= GN_ST_NONFINITE;
        }
        if (meteo != NULL) {
            const float *m = meteo + (size_t)b * 3u;
            if (!isfinite(m[0]) || !isfinite(m[1]) || !isfinite(m[2])) {
                bad |= GN_ST_NONFINITE;
            } else if (m[0] <= 0.0f || m[1] <= 100.0f || m[2] < 0.0f ||
                       m[2] > 1.0f) {
                bad |= GN_ST_RANGE;
            }
        }
    }
    double alpha[4] = {1.1176e-8, 2.2352e-8, -5.9605e-8, -1.1921e-7};
    double beta[4] = {1.1674e5, 3.2768e4, -1.9661e5, -1.9661e5};
    if (klob_alpha != NULL) {
        for (int k = 0; k < 4; k++) {
            if (!isfinite(klob_alpha[k])) bad |= GN_ST_NONFINITE;
            alpha[k] = (double)klob_alpha[k];
        }
    }
    if (klob_beta != NULL) {
        for (int k = 0; k < 4; k++) {
            if (!isfinite(klob_beta[k])) bad |= GN_ST_NONFINITE;
            beta[k] = (double)klob_beta[k];
        }
    }
    if (bad != 0u) return flags_to_status(bad);

    uint32_t parts = resolve_threads(params->threads, b1 - b0, 16u);
    ephem_job job;
    memset(&job, 0, sizeof job);
    job.ephem = ephem;
    job.t_tx = t_tx;
    job.rx_ecef = rx_ecef;
    job.meteo = meteo;
    memcpy(job.alpha, alpha, sizeof alpha);
    memcpy(job.beta, beta, sizeof beta);
    job.sat_ecef_out = sat_ecef_out;
    job.sat_clk_out = sat_clk_out;
    job.atmos_out = atmos_out;
    job.el_az_out = el_az_out;
    job.b0 = b0;
    job.b1 = b1;
    job.S = S;
    job.shared_ephem = shared_ep;
    job.parts = parts;
    atomic_init(&job.err_flags, 0u);

    if (parts <= 1u) {
        ephem_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ephem_worker, &job, parts);
    }
    uint32_t ef = atomic_load(&job.err_flags);
    if (ef != 0u) return flags_to_status(ef);

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        tot += job.tot_part[t];
        ssq_merge_d(sc, ss, job.ssq_sc[t], job.ssq_ss[t], &sc, &ss);
        if (job.peak_part[t] > pk) pk = job.peak_part[t];
    }
    if (tot_out != NULL) *tot_out = tot;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_gnss_ephem_atmos_f32(
    const float *ephem, const float *t_tx, const float *rx_ecef,
    const float *klob_alpha, const float *klob_beta, const float *meteo,
    float *sat_ecef_out, float *sat_clk_out, float *atmos_out, float *el_az_out,
    const bm_gnss_ephem_params *params, bm_gnss_info *info)
{
    bm_status st = bm_gnss_ephem_params_check(params);
    if (st != BM_OK) return st;
    if (ephem == NULL || t_tx == NULL || rx_ecef == NULL ||
        sat_ecef_out == NULL || sat_clk_out == NULL || atmos_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t bs = (size_t)params->batch * params->n_sat;
    const size_t ep_rows = (params->flags & BM_GNSS_EPHEM_FLAG_SHARED_EPHEM)
                               ? (size_t)params->n_sat
                               : bs;
    gn_cpu_range outs[4] = {
        {sat_ecef_out, bs * 3u * sizeof(float)},
        {sat_clk_out, bs * sizeof(float)},
        {atmos_out, bs * 2u * sizeof(float)},
        {el_az_out, el_az_out != NULL ? bs * 2u * sizeof(float) : 0u},
    };
    gn_cpu_range ins[6] = {
        {ephem, ep_rows * BM_GNSS_EPHEM_STRIDE * sizeof(float)},
        {t_tx, bs * sizeof(float)},
        {rx_ecef, (size_t)params->batch * 3u * sizeof(float)},
        {klob_alpha, klob_alpha != NULL ? 4u * sizeof(float) : 0u},
        {klob_beta, klob_beta != NULL ? 4u * sizeof(float) : 0u},
        {meteo, meteo != NULL ? (size_t)params->batch * 3u * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 6u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_gnss_cpu_ephem_range(ephem, t_tx, rx_ecef, klob_alpha, klob_beta,
                                 meteo, sat_ecef_out, sat_clk_out, atmos_out,
                                 el_az_out, params, 0u, params->batch, &tot,
                                 &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->total_value = tot;
        info->output_rms = ssq_rms_d(sc, ss, bs);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Weighted Gauss-Newton / IRLS ECEF Positioning & Exact DOP
// ---------------------------------------------------------------------------

// 4x4 SPD Cholesky factorization A = L * L^T (lower triangle).
static int chol4_factor_d(const double A[16], double L[16])
{
    memset(L, 0, 16u * sizeof(double));
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i * 4 + j];
            for (int k = 0; k < j; k++) s -= L[i * 4 + k] * L[j * 4 + k];
            if (i == j) {
                if (!(s > 1e-18) || !isfinite(s)) return 0;
                L[i * 4 + i] = sqrt(s);
            } else {
                L[i * 4 + j] = s / L[j * 4 + j];
            }
        }
    }
    return 1;
}

static void chol4_solve_d(const double L[16], const double b[4], double x[4])
{
    double y[4];
    for (int i = 0; i < 4; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i * 4 + k] * y[k];
        y[i] = s / L[i * 4 + i];
    }
    for (int i = 3; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < 4; k++) s -= L[k * 4 + i] * x[k];
        x[i] = s / L[i * 4 + i];
    }
}

static void chol4_inv_d(const double L[16], double Q[16])
{
    for (int col = 0; col < 4; col++) {
        double e[4] = {0.0, 0.0, 0.0, 0.0};
        e[col] = 1.0;
        double x[4];
        chol4_solve_d(L, e, x);
        for (int r = 0; r < 4; r++) Q[r * 4 + col] = x[r];
    }
}

typedef struct pvt_job {
    const float *sat_ecef;
    const float *pseudorange;
    const float *pr_lo;
    const float *weights;
    const float *sat_vel;
    const float *range_rate;
    const float *init_ecef;
    float *pos_out;
    float *delta_out;
    float *geodetic_out;
    float *dop_out;
    float *vel_out;
    float *residual_out;
    uint32_t b0, b1, S, max_iters;
    bm_gnss_irls_loss loss;
    double huber_k, tol;
    uint32_t parts;
    _Atomic uint32_t err_flags;
    double tot_part[BM_SME_MAX_THREADS];
    uint32_t iters_part[BM_SME_MAX_THREADS];
    double ssq_sc[BM_SME_MAX_THREADS];
    double ssq_ss[BM_SME_MAX_THREADS];
    double peak_part[BM_SME_MAX_THREADS];
} pvt_job;

static GN_NOINLINE void pvt_worker(void *vctx, uint32_t idx)
{
    pvt_job *j = (pvt_job *)vctx;
    const uint32_t cnt = j->b1 - j->b0;
    const uint32_t start = j->b0 + (uint32_t)(((uint64_t)cnt * idx) / j->parts);
    const uint32_t end =
        j->b0 + (uint32_t)(((uint64_t)cnt * (idx + 1u)) / j->parts);
    if (start >= end) return;

    const uint32_t S = j->S;
    double loc_tot = 0.0, loc_sc = 0.0, loc_ss = 0.0, loc_pk = 0.0;
    uint32_t loc_itmax = 0u, loc_err = 0u;

    for (uint32_t b = start; b < end; b++) {
        const float *sat = j->sat_ecef + (size_t)b * S * 3u;
        const float *pr = j->pseudorange + (size_t)b * S;
        const float *plo = (j->pr_lo != NULL) ? (j->pr_lo + (size_t)b * S) : NULL;
        const float *w_in =
            (j->weights != NULL) ? (j->weights + (size_t)b * S) : NULL;

        double x0 = 0.0, y0 = 0.0, z0 = 0.0, b0v = 0.0;
        if (j->init_ecef != NULL) {
            const float *ini = j->init_ecef + (size_t)b * 4u;
            x0 = (double)ini[0];
            y0 = (double)ini[1];
            z0 = (double)ini[2];
            b0v = (double)ini[3];
        }
        double dx = 0.0, dy = 0.0, dz = 0.0, db = 0.0;
        double ux[BM_GNSS_MAX_PVT_SATS], uy[BM_GNSS_MAX_PVT_SATS],
            uz[BM_GNSS_MAX_PVT_SATS];
        double res[BM_GNSS_MAX_PVT_SATS], weff[BM_GNSS_MAX_PVT_SATS];
        double L[16];
        int chol_ok = 0;
        uint32_t it_used = 0u;

        // Warmup L2 iterations before robust IRLS so cold start from (0,0,0)
        // lands inside the basin of attraction before outlier downweighting.
        const uint32_t warmup = (j->init_ecef == NULL) ? 2u : 0u;

        for (uint32_t it = 0u; it < j->max_iters; it++) {
            it_used = it + 1u;
            double rx = x0 + dx, ry = y0 + dy, rz = z0 + dz, rb = b0v + db;
            double N[16];
            double g[4] = {0.0, 0.0, 0.0, 0.0};
            memset(N, 0, sizeof N);

            uint32_t inliers = 0u;
            for (uint32_t s = 0u; s < S; s++) {
                double sx = (double)sat[s * 3u + 0u];
                double sy = (double)sat[s * 3u + 1u];
                double sz = (double)sat[s * 3u + 2u];
                double vx = sx - rx, vy = sy - ry, vz = sz - rz;
                double rng = sqrt(vx * vx + vy * vy + vz * vz);
                if (!(rng > 1e-6) || !isfinite(rng)) {
                    loc_err |= GN_ST_RANGE;
                    chol_ok = 0;
                    break;
                }
                ux[s] = -vx / rng;
                uy[s] = -vy / rng;
                uz[s] = -vz / rng;
                double pr_val = (double)pr[s] + (plo != NULL ? (double)plo[s] : 0.0);
                double r = pr_val - (rng + rb);
                res[s] = r;

                double wp = (w_in != NULL) ? (double)w_in[s] : 1.0;
                double wr = 1.0;
                if (it >= warmup && j->loss != BM_GNSS_LOSS_L2) {
                    double ar = fabs(r);
                    if (j->loss == BM_GNSS_LOSS_HUBER ||
                        (j->loss == BM_GNSS_LOSS_TUKEY && it < warmup + 3u)) {
                        if (ar > j->huber_k) wr = j->huber_k / ar;
                    } else {
                        if (ar < j->huber_k) {
                            double q = r / j->huber_k;
                            double t = 1.0 - q * q;
                            wr = t * t;
                            inliers++;
                        } else {
                            wr = 0.0;
                        }
                    }
                }
                weff[s] = wp * wr;
            }
            if ((loc_err & GN_ST_RANGE) != 0u) break;

            // Tukey guard if < 4 inliers survive: fall back to Huber for this step
            if (it >= warmup + 3u && j->loss == BM_GNSS_LOSS_TUKEY &&
                inliers < 4u) {
                for (uint32_t s = 0u; s < S; s++) {
                    double wp = (w_in != NULL) ? (double)w_in[s] : 1.0;
                    double ar = fabs(res[s]);
                    double wr = (ar > j->huber_k) ? (j->huber_k / ar) : 1.0;
                    weff[s] = wp * wr;
                }
            }

            for (uint32_t s = 0u; s < S; s++) {
                double w = weff[s];
                if (w == 0.0) continue;
                double h0 = ux[s], h1 = uy[s], h2 = uz[s];
                double r = res[s];
                N[0] += w * h0 * h0;
                N[4] += w * h1 * h0;
                N[5] += w * h1 * h1;
                N[8] += w * h2 * h0;
                N[9] += w * h2 * h1;
                N[10] += w * h2 * h2;
                N[12] += w * h0;
                N[13] += w * h1;
                N[14] += w * h2;
                N[15] += w;
                g[0] += w * h0 * r;
                g[1] += w * h1 * r;
                g[2] += w * h2 * r;
                g[3] += w * r;
            }
            N[1] = N[4];
            N[2] = N[8];
            N[3] = N[12];
            N[6] = N[9];
            N[7] = N[13];
            N[11] = N[14];

            chol_ok = chol4_factor_d(N, L);
            if (!chol_ok) {
                loc_err |= GN_ST_RANGE;
                break;
            }
            double step[4];
            chol4_solve_d(L, g, step);
            dx += step[0];
            dy += step[1];
            dz += step[2];
            db += step[3];
            double sn = sqrt(step[0] * step[0] + step[1] * step[1] +
                             step[2] * step[2] + step[3] * step[3]);
            uint32_t min_it =
                (j->loss == BM_GNSS_LOSS_TUKEY)
                    ? (warmup + 4u)
                    : (j->loss == BM_GNSS_LOSS_HUBER ? (warmup + 1u) : 1u);
            if (sn <= j->tol && it + 1u >= min_it) break;
        }
        if (!chol_ok) continue;

        double fx = x0 + dx, fy = y0 + dy, fz = z0 + dz, fb = b0v + db;
        // Recompute final geometry, residuals, and normal factor at converged point
        double N_fin[16];
        memset(N_fin, 0, sizeof N_fin);
        uint32_t inliers = 0u;
        for (uint32_t s = 0u; s < S; s++) {
            double sx = (double)sat[s * 3u + 0u];
            double sy = (double)sat[s * 3u + 1u];
            double sz = (double)sat[s * 3u + 2u];
            double vx = sx - fx, vy = sy - fy, vz = sz - fz;
            double rng = sqrt(vx * vx + vy * vy + vz * vz);
            if (!(rng > 1e-6) || !isfinite(rng)) {
                loc_err |= GN_ST_RANGE;
                chol_ok = 0;
                break;
            }
            ux[s] = -vx / rng;
            uy[s] = -vy / rng;
            uz[s] = -vz / rng;
            double pr_val = (double)pr[s] + (plo != NULL ? (double)plo[s] : 0.0);
            res[s] = pr_val - (rng + fb);
            double wp = (w_in != NULL) ? (double)w_in[s] : 1.0;
            double wr = 1.0;
            if (j->loss == BM_GNSS_LOSS_HUBER) {
                double ar = fabs(res[s]);
                if (ar > j->huber_k) wr = j->huber_k / ar;
            } else if (j->loss == BM_GNSS_LOSS_TUKEY) {
                double ar = fabs(res[s]);
                if (ar < j->huber_k) {
                    double q = res[s] / j->huber_k;
                    double t = 1.0 - q * q;
                    wr = t * t;
                    inliers++;
                } else {
                    wr = 0.0;
                }
            }
            weff[s] = wp * wr;
        }
        if (!chol_ok) continue;
        if (j->loss == BM_GNSS_LOSS_TUKEY && inliers < 4u) {
            for (uint32_t s = 0u; s < S; s++) {
                double wp = (w_in != NULL) ? (double)w_in[s] : 1.0;
                double ar = fabs(res[s]);
                weff[s] = wp * ((ar > j->huber_k) ? (j->huber_k / ar) : 1.0);
            }
        }
        for (uint32_t s = 0u; s < S; s++) {
            double w = weff[s];
            if (w == 0.0) continue;
            double h0 = ux[s], h1 = uy[s], h2 = uz[s];
            N_fin[0] += w * h0 * h0;
            N_fin[4] += w * h1 * h0;
            N_fin[5] += w * h1 * h1;
            N_fin[8] += w * h2 * h0;
            N_fin[9] += w * h2 * h1;
            N_fin[10] += w * h2 * h2;
            N_fin[12] += w * h0;
            N_fin[13] += w * h1;
            N_fin[14] += w * h2;
            N_fin[15] += w;
        }
        N_fin[1] = N_fin[4];
        N_fin[2] = N_fin[8];
        N_fin[3] = N_fin[12];
        N_fin[6] = N_fin[9];
        N_fin[7] = N_fin[13];
        N_fin[11] = N_fin[14];
        if (!chol4_factor_d(N_fin, L)) {
            loc_err |= GN_ST_RANGE;
            continue;
        }

        if (!isfinite((float)fx) || !isfinite((float)fy) ||
            !isfinite((float)fz) || !isfinite((float)fb)) {
            loc_err |= GN_ST_RANGE;
            continue;
        }
        if (it_used > loc_itmax) loc_itmax = it_used;
        j->pos_out[(size_t)b * 4u + 0u] = (float)fx;
        j->pos_out[(size_t)b * 4u + 1u] = (float)fy;
        j->pos_out[(size_t)b * 4u + 2u] = (float)fz;
        j->pos_out[(size_t)b * 4u + 3u] = (float)fb;
        if (j->delta_out != NULL) {
            if (!isfinite((float)dx) || !isfinite((float)dy) ||
                !isfinite((float)dz) || !isfinite((float)db)) {
                loc_err |= GN_ST_RANGE;
            }
            j->delta_out[(size_t)b * 4u + 0u] = (float)dx;
            j->delta_out[(size_t)b * 4u + 1u] = (float)dy;
            j->delta_out[(size_t)b * 4u + 2u] = (float)dz;
            j->delta_out[(size_t)b * 4u + 3u] = (float)db;
        }
        double lat = 0.0, lon = 0.0, h = 0.0;
        if (j->geodetic_out != NULL || j->dop_out != NULL) {
            ecef_to_geodetic_d(fx, fy, fz, &lat, &lon, &h);
        }
        if (j->geodetic_out != NULL) {
            if (!isfinite((float)lat) || !isfinite((float)lon) ||
                !isfinite((float)h)) {
                loc_err |= GN_ST_RANGE;
            }
            j->geodetic_out[(size_t)b * 3u + 0u] = (float)lat;
            j->geodetic_out[(size_t)b * 3u + 1u] = (float)lon;
            j->geodetic_out[(size_t)b * 3u + 2u] = (float)h;
        }
        if (j->dop_out != NULL) {
            double Q[16];
            chol4_inv_d(L, Q);
            double pdop2 = fmax(0.0, Q[0] + Q[5] + Q[10]);
            double tdop2 = fmax(0.0, Q[15]);
            double gdop = sqrt(pdop2 + tdop2);
            double pdop = sqrt(pdop2);
            double tdop = sqrt(tdop2);
            double R[9];
            enu_rot_d(lat, lon, R);
            // Q_enu = R * Q_pos * R^T, diagonal entries only
            double q_enu[3] = {0.0, 0.0, 0.0};
            for (int r = 0; r < 3; r++) {
                double acc = 0.0;
                for (int c1 = 0; c1 < 3; c1++) {
                    double t = 0.0;
                    for (int c2 = 0; c2 < 3; c2++) {
                        t += Q[c1 * 4 + c2] * R[r * 3 + c2];
                    }
                    acc += R[r * 3 + c1] * t;
                }
                q_enu[r] = acc > 0.0 ? acc : 0.0;
            }
            double hdop = sqrt(q_enu[0] + q_enu[1]);
            double vdop = sqrt(q_enu[2]);
            if (!isfinite((float)gdop) || !isfinite((float)pdop) ||
                !isfinite((float)hdop) || !isfinite((float)vdop) ||
                !isfinite((float)tdop)) {
                loc_err |= GN_ST_RANGE;
            }
            float *dp = j->dop_out + (size_t)b * 5u;
            dp[0] = (float)gdop;
            dp[1] = (float)pdop;
            dp[2] = (float)hdop;
            dp[3] = (float)vdop;
            dp[4] = (float)tdop;
        }
        if (j->vel_out != NULL) {
            const float *sv = j->sat_vel + (size_t)b * S * 3u;
            const float *rr = j->range_rate + (size_t)b * S;
            double gv[4] = {0.0, 0.0, 0.0, 0.0};
            for (uint32_t s = 0u; s < S; s++) {
                double w = weff[s];
                if (w == 0.0) continue;
                double yv = (double)rr[s] + ux[s] * (double)sv[s * 3u + 0u] +
                            uy[s] * (double)sv[s * 3u + 1u] +
                            uz[s] * (double)sv[s * 3u + 2u];
                gv[0] += w * ux[s] * yv;
                gv[1] += w * uy[s] * yv;
                gv[2] += w * uz[s] * yv;
                gv[3] += w * yv;
            }
            double vsol[4];
            chol4_solve_d(L, gv, vsol);
            if (!isfinite((float)vsol[0]) || !isfinite((float)vsol[1]) ||
                !isfinite((float)vsol[2]) || !isfinite((float)vsol[3])) {
                loc_err |= GN_ST_RANGE;
            }
            float *vo = j->vel_out + (size_t)b * 4u;
            vo[0] = (float)vsol[0];
            vo[1] = (float)vsol[1];
            vo[2] = (float)vsol[2];
            vo[3] = (float)vsol[3];
        }
        if (j->residual_out != NULL) {
            float *ro = j->residual_out + (size_t)b * S;
            for (uint32_t s = 0u; s < S; s++) {
                if (!isfinite((float)res[s])) loc_err |= GN_ST_RANGE;
                ro[s] = (float)res[s];
            }
        }

        double pnorm = sqrt(fx * fx + fy * fy + fz * fz);
        loc_tot += pnorm;
        ssq_add_d(pnorm, &loc_sc, &loc_ss);
        if (pnorm > loc_pk) loc_pk = pnorm;
    }
    if (loc_err != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, loc_err, memory_order_relaxed);
    }
    j->tot_part[idx] = loc_tot;
    j->iters_part[idx] = loc_itmax;
    j->ssq_sc[idx] = loc_sc;
    j->ssq_ss[idx] = loc_ss;
    j->peak_part[idx] = loc_pk;
}

GN_HIDDEN bm_status bm_gnss_cpu_pvt_range(
    const float *sat_ecef, const float *pseudorange, const float *pr_lo,
    const float *weights, const float *sat_vel, const float *range_rate,
    const float *init_ecef, float *pos_out, float *delta_out,
    float *geodetic_out, float *dop_out, float *vel_out, float *residual_out,
    const bm_gnss_pvt_params *params, uint32_t b0, uint32_t b1, double *tot_out,
    uint32_t *iters_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out)
{
    if (b0 >= b1) {
        if (tot_out != NULL) *tot_out = 0.0;
        if (iters_out != NULL) *iters_out = 0u;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    const uint32_t S = params->n_sat;
    uint32_t bad = 0u;
    for (uint32_t b = b0; b < b1; b++) {
        const float *sat = sat_ecef + (size_t)b * S * 3u;
        const float *pr = pseudorange + (size_t)b * S;
        for (uint32_t s = 0u; s < S; s++) {
            if (!isfinite(sat[s * 3u]) || !isfinite(sat[s * 3u + 1u]) ||
                !isfinite(sat[s * 3u + 2u]) || !isfinite(pr[s])) {
                bad |= GN_ST_NONFINITE;
            }
            if (pr_lo != NULL && !isfinite(pr_lo[(size_t)b * S + s])) {
                bad |= GN_ST_NONFINITE;
            }
            if (weights != NULL) {
                float w = weights[(size_t)b * S + s];
                if (!isfinite(w)) bad |= GN_ST_NONFINITE;
                else if (w <= 0.0f) bad |= GN_ST_RANGE;
            }
            if (vel_out != NULL) {
                const float *sv = sat_vel + (size_t)b * S * 3u;
                if (!isfinite(sv[s * 3u]) || !isfinite(sv[s * 3u + 1u]) ||
                    !isfinite(sv[s * 3u + 2u]) ||
                    !isfinite(range_rate[(size_t)b * S + s])) {
                    bad |= GN_ST_NONFINITE;
                }
            }
        }
        if (init_ecef != NULL) {
            const float *ini = init_ecef + (size_t)b * 4u;
            for (int k = 0; k < 4; k++) {
                if (!isfinite(ini[k])) bad |= GN_ST_NONFINITE;
            }
        }
    }
    if (bad != 0u) return flags_to_status(bad);

    uint32_t parts = resolve_threads(params->threads, b1 - b0, 16u);
    pvt_job job;
    memset(&job, 0, sizeof job);
    job.sat_ecef = sat_ecef;
    job.pseudorange = pseudorange;
    job.pr_lo = pr_lo;
    job.weights = weights;
    job.sat_vel = sat_vel;
    job.range_rate = range_rate;
    job.init_ecef = init_ecef;
    job.pos_out = pos_out;
    job.delta_out = delta_out;
    job.geodetic_out = geodetic_out;
    job.dop_out = dop_out;
    job.vel_out = vel_out;
    job.residual_out = residual_out;
    job.b0 = b0;
    job.b1 = b1;
    job.S = S;
    job.max_iters = params->max_iters == 0u ? 20u : params->max_iters;
    job.loss = params->loss;
    job.huber_k = params->huber_k == 0.0f ? 10.0 : (double)params->huber_k;
    job.tol = params->tol == 0.0f ? 1e-5 : (double)params->tol;
    job.parts = parts;
    atomic_init(&job.err_flags, 0u);

    if (parts <= 1u) {
        pvt_worker(&job, 0u);
    } else {
        bm_sme_pool_run(pvt_worker, &job, parts);
    }
    uint32_t ef = atomic_load(&job.err_flags);
    if (ef != 0u) return flags_to_status(ef);

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t itmax = 0u;
    for (uint32_t t = 0u; t < parts; t++) {
        tot += job.tot_part[t];
        if (job.iters_part[t] > itmax) itmax = job.iters_part[t];
        ssq_merge_d(sc, ss, job.ssq_sc[t], job.ssq_ss[t], &sc, &ss);
        if (job.peak_part[t] > pk) pk = job.peak_part[t];
    }
    if (tot_out != NULL) *tot_out = tot;
    if (iters_out != NULL) *iters_out = itmax;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_gnss_pvt_f32(
    const float *sat_ecef, const float *pseudorange, const float *pr_lo,
    const float *weights, const float *sat_vel, const float *range_rate,
    const float *init_ecef, float *pos_out, float *delta_out,
    float *geodetic_out, float *dop_out, float *vel_out, float *residual_out,
    const bm_gnss_pvt_params *params, bm_gnss_info *info)
{
    bm_status st = bm_gnss_pvt_params_check(params);
    if (st != BM_OK) return st;
    if (sat_ecef == NULL || pseudorange == NULL || pos_out == NULL) {
        return BM_ERR_ARG;
    }
    if (vel_out != NULL && (sat_vel == NULL || range_rate == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t B = params->batch, S = params->n_sat;
    gn_cpu_range outs[6] = {
        {pos_out, B * 4u * sizeof(float)},
        {delta_out, delta_out != NULL ? B * 4u * sizeof(float) : 0u},
        {geodetic_out, geodetic_out != NULL ? B * 3u * sizeof(float) : 0u},
        {dop_out, dop_out != NULL ? B * 5u * sizeof(float) : 0u},
        {vel_out, vel_out != NULL ? B * 4u * sizeof(float) : 0u},
        {residual_out, residual_out != NULL ? B * S * sizeof(float) : 0u},
    };
    gn_cpu_range ins[7] = {
        {sat_ecef, B * S * 3u * sizeof(float)},
        {pseudorange, B * S * sizeof(float)},
        {pr_lo, pr_lo != NULL ? B * S * sizeof(float) : 0u},
        {weights, weights != NULL ? B * S * sizeof(float) : 0u},
        {sat_vel, (vel_out != NULL && sat_vel != NULL)
                      ? B * S * 3u * sizeof(float)
                      : 0u},
        {range_rate, (vel_out != NULL && range_rate != NULL)
                         ? B * S * sizeof(float)
                         : 0u},
        {init_ecef, init_ecef != NULL ? B * 4u * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 6u, ins, 7u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t itmax = 0u;
    st = bm_gnss_cpu_pvt_range(sat_ecef, pseudorange, pr_lo, weights, sat_vel,
                               range_rate, init_ecef, pos_out, delta_out,
                               geodetic_out, dop_out, vel_out, residual_out,
                               params, 0u, params->batch, &tot, &itmax, &sc,
                               &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iters_used = itmax;
        info->total_value = tot;
        info->output_rms = ssq_rms_d(sc, ss, params->batch);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Exact LAMBDA RTK Integer Ambiguity Resolution
// (Reverse Q = L^T D L + Unimodular Z-Decorrelation + Schnorr-Euchner Search)
// ---------------------------------------------------------------------------

// Single-problem exact LAMBDA solver in double precision (shared by Pillar 5
// and Pillar 6 internal fixing).
static uint32_t lambda_solve_one_d(const double *a_hat, const double *Q_in,
                                   uint32_t n, uint32_t max_nodes,
                                   int32_t *a_best_out, int32_t *a_sec_out,
                                   double *d1_out, double *d2_out,
                                   int32_t *z_mat_out, double *cond_before_out,
                                   double *cond_after_out, uint32_t *nodes_out)
{
    double A[BM_GNSS_MAX_LAMBDA_DIM * BM_GNSS_MAX_LAMBDA_DIM];
    double L[BM_GNSS_MAX_LAMBDA_DIM * BM_GNSS_MAX_LAMBDA_DIM];
    double D[BM_GNSS_MAX_LAMBDA_DIM];
    int64_t Z[BM_GNSS_MAX_LAMBDA_DIM * BM_GNSS_MAX_LAMBDA_DIM];
    int64_t U[BM_GNSS_MAX_LAMBDA_DIM * BM_GNSS_MAX_LAMBDA_DIM]; // U = Z^{-T}

    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            A[i * n + j] = 0.5 * (Q_in[i * n + j] + Q_in[j * n + i]);
            L[i * n + j] = (i == j) ? 1.0 : 0.0;
            Z[i * n + j] = (i == j) ? 1ll : 0ll;
            U[i * n + j] = (i == j) ? 1ll : 0ll;
        }
    }

    // 1. Reverse-order Q = L^T D L factorization (k = n-1 down to 0)
    for (int k = (int)n - 1; k >= 0; k--) {
        double dk = A[k * (int)n + k];
        if (!(dk > 1e-18) || !isfinite(dk)) return GN_ST_RANGE;
        D[k] = dk;
        for (int j = 0; j < k; j++) {
            L[k * (int)n + j] = A[k * (int)n + j] / dk;
        }
        for (int i = 0; i < k; i++) {
            double aki = A[k * (int)n + i];
            for (int j = 0; j <= i; j++) {
                A[i * (int)n + j] -= aki * L[k * (int)n + j];
            }
        }
    }

    double dmin0 = D[0], dmax0 = D[0];
    for (uint32_t i = 1u; i < n; i++) {
        if (D[i] < dmin0) dmin0 = D[i];
        if (D[i] > dmax0) dmax0 = D[i];
    }
    if (cond_before_out != NULL) *cond_before_out = dmax0 / dmin0;

    // 2. LAMBDA integer Gauss reduction + adjacent symmetric permutation
    // Iterates k from n-2 down to 0, restarting upward on swap (MLAMBDA order).
    int k = (int)n - 2;
    int k1 = (int)n - 2;
    uint32_t swap_guard = 0u;
    const uint32_t max_swaps = 200u * n * n;
    while (k >= 0 && swap_guard < max_swaps) {
        if (k <= k1) {
            // Integer Gauss reduction on column k using rows i = k+1..n-1
            for (int i = k + 1; i < (int)n; i++) {
                double lij = L[i * (int)n + k];
                double mu_d = rint(lij);
                if (mu_d != 0.0) {
                    if (fabs(mu_d) > 1e9) return GN_ST_RANGE;
                    int64_t mu = (int64_t)mu_d;
                    for (int r = i; r < (int)n; r++) {
                        L[r * (int)n + k] -= mu_d * L[r * (int)n + i];
                    }
                    for (uint32_t r = 0u; r < n; r++) {
                        int64_t zn = Z[r * n + (uint32_t)k] -
                                     mu * Z[r * n + (uint32_t)i];
                        int64_t un = U[r * n + (uint32_t)i] +
                                     mu * U[r * n + (uint32_t)k];
                        if (llabs(zn) > (1ll << 40) || llabs(un) > (1ll << 40)) {
                            return GN_ST_RANGE;
                        }
                        Z[r * n + (uint32_t)k] = zn;
                        U[r * n + (uint32_t)i] = un;
                    }
                }
            }
        }
        double eta = L[(k + 1) * (int)n + k];
        double delta = D[k] + eta * eta * D[k + 1];
        if (delta < 0.999999 * D[k + 1]) {
            swap_guard++;
            double lam = D[k + 1] / delta;
            double eta_new = eta * lam;
            D[k] = D[k] * lam;
            D[k + 1] = delta;
            L[(k + 1) * (int)n + k] = eta_new;
            // Columns c < k of rows k, k+1
            for (int c = 0; c < k; c++) {
                double lk = L[k * (int)n + c];
                double lk1 = L[(k + 1) * (int)n + c];
                double new_lk = lk1 - eta * lk;
                L[k * (int)n + c] = new_lk;
                L[(k + 1) * (int)n + c] = lk + eta_new * new_lk;
            }
            // Rows r > k+1 of columns k, k+1
            for (int r = k + 2; r < (int)n; r++) {
                double tmp = L[r * (int)n + k];
                L[r * (int)n + k] = L[r * (int)n + k + 1];
                L[r * (int)n + k + 1] = tmp;
            }
            // Swap columns k, k+1 of Z and U
            for (uint32_t r = 0u; r < n; r++) {
                int64_t tz = Z[r * n + (uint32_t)k];
                Z[r * n + (uint32_t)k] = Z[r * n + (uint32_t)k + 1u];
                Z[r * n + (uint32_t)k + 1u] = tz;
                int64_t tu = U[r * n + (uint32_t)k];
                U[r * n + (uint32_t)k] = U[r * n + (uint32_t)k + 1u];
                U[r * n + (uint32_t)k + 1u] = tu;
            }
            k1 = k;
            if (k < (int)n - 2) k++;
        } else {
            k--;
        }
    }
    // Final full size-reduction sweep ensuring |L_ij| <= 0.5 everywhere
    for (int col = (int)n - 2; col >= 0; col--) {
        for (int row = col + 1; row < (int)n; row++) {
            double mu_d = rint(L[row * (int)n + col]);
            if (mu_d != 0.0) {
                if (fabs(mu_d) > 1e9) return GN_ST_RANGE;
                int64_t mu = (int64_t)mu_d;
                for (int r = row; r < (int)n; r++) {
                    L[r * (int)n + col] -= mu_d * L[r * (int)n + row];
                }
                for (uint32_t r = 0u; r < n; r++) {
                    int64_t zn = Z[r * n + (uint32_t)col] -
                                 mu * Z[r * n + (uint32_t)row];
                    int64_t un = U[r * n + (uint32_t)row] +
                                 mu * U[r * n + (uint32_t)col];
                    if (llabs(zn) > (1ll << 40) || llabs(un) > (1ll << 40)) {
                        return GN_ST_RANGE;
                    }
                    Z[r * n + (uint32_t)col] = zn;
                    U[r * n + (uint32_t)row] = un;
                }
            }
        }
    }

    double dmin1 = D[0], dmax1 = D[0];
    for (uint32_t i = 1u; i < n; i++) {
        if (D[i] < dmin1) dmin1 = D[i];
        if (D[i] > dmax1) dmax1 = D[i];
    }
    if (cond_after_out != NULL) *cond_after_out = dmax1 / dmin1;

    // 3. Transform float ambiguities z_hat = Z^T * a_hat
    double z_hat[BM_GNSS_MAX_LAMBDA_DIM];
    for (uint32_t j = 0u; j < n; j++) {
        double s = 0.0;
        for (uint32_t i = 0u; i < n; i++) s += (double)Z[i * n + j] * a_hat[i];
        if (!isfinite(s) || fabs(s) > 1e15) return GN_ST_RANGE;
        z_hat[j] = s;
    }

    // 4. Exact Schnorr-Euchner depth-first sphere decoding for best & 2nd-best
    double dist[BM_GNSS_MAX_LAMBDA_DIM];
    double zb[BM_GNSS_MAX_LAMBDA_DIM];
    double zc[BM_GNSS_MAX_LAMBDA_DIM];
    double step[BM_GNSS_MAX_LAMBDA_DIM];
    double best_d[2] = {INFINITY, INFINITY};
    double best_z[2][BM_GNSS_MAX_LAMBDA_DIM];
    memset(best_z, 0, sizeof best_z);

    int lev = (int)n - 1;
    dist[lev] = 0.0;
    zb[lev] = z_hat[lev];
    zc[lev] = rint(zb[lev]);
    step[lev] = (zb[lev] >= zc[lev]) ? 1.0 : -1.0;

    uint32_t nodes = 0u;
    int found = 0;
    while (nodes < max_nodes) {
        nodes++;
        double y = zc[lev] - zb[lev];
        double nd = dist[lev] + (y * y) / D[lev];
        if (nd < best_d[1]) {
            if (lev != 0) {
                lev--;
                dist[lev] = nd;
                double s = z_hat[lev];
                for (int j = lev + 1; j < (int)n; j++) {
                    s += L[j * (int)n + lev] * (zc[j] - zb[j]);
                }
                zb[lev] = s;
                zc[lev] = rint(s);
                step[lev] = (s >= zc[lev]) ? 1.0 : -1.0;
            } else {
                // Leaf candidate strictly inside current 2nd-best sphere
                if (nd < best_d[0]) {
                    best_d[1] = best_d[0];
                    memcpy(best_z[1], best_z[0], n * sizeof(double));
                    best_d[0] = nd;
                    memcpy(best_z[0], zc, n * sizeof(double));
                } else {
                    best_d[1] = nd;
                    memcpy(best_z[1], zc, n * sizeof(double));
                }
                if (found < 2) found++;
                zc[0] += step[0];
                step[0] = -step[0] - (step[0] > 0.0 ? 1.0 : -1.0);
            }
        } else {
            if (lev == (int)n - 1) break;
            lev++;
            zc[lev] += step[lev];
            step[lev] = -step[lev] - (step[lev] > 0.0 ? 1.0 : -1.0);
        }
    }
    if (found < 2 || !isfinite(best_d[0]) || !isfinite(best_d[1])) {
        return GN_ST_RANGE;
    }

    // 5. Back-transform a = U * z = Z^{-T} * z in exact integer arithmetic
    for (uint32_t j = 0u; j < n; j++) {
        if (!isfinite(best_z[0][j]) || fabs(best_z[0][j]) > 1e15 ||
            !isfinite(best_z[1][j]) || fabs(best_z[1][j]) > 1e15) {
            return GN_ST_RANGE;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        int64_t a1 = 0ll, a2 = 0ll;
        for (uint32_t j = 0u; j < n; j++) {
            a1 += U[i * n + j] * (int64_t)llround(best_z[0][j]);
            a2 += U[i * n + j] * (int64_t)llround(best_z[1][j]);
        }
        if (a1 < INT32_MIN || a1 > INT32_MAX || a2 < INT32_MIN ||
            a2 > INT32_MAX) {
            return GN_ST_RANGE;
        }
        a_best_out[i] = (int32_t)a1;
        if (a_sec_out != NULL) a_sec_out[i] = (int32_t)a2;
    }
    if (z_mat_out != NULL) {
        for (uint32_t k_idx = 0u; k_idx < n * n; k_idx++) {
            if (Z[k_idx] < INT32_MIN || Z[k_idx] > INT32_MAX) {
                return GN_ST_RANGE;
            }
            z_mat_out[k_idx] = (int32_t)Z[k_idx];
        }
    }
    *d1_out = best_d[0];
    *d2_out = best_d[1];
    if (nodes_out != NULL) *nodes_out = nodes;
    return 0u;
}

typedef struct lambda_job {
    const float *a_float;
    const float *q_a;
    int32_t *a_best_out;
    int32_t *a_second_out;
    float *dist_out;
    float *ratio_out;
    int32_t *z_mat_out;
    float *cond_out;
    uint32_t b0, b1, n, max_nodes;
    uint32_t parts;
    _Atomic uint32_t err_flags;
    double tot_part[BM_SME_MAX_THREADS];
    uint32_t nodes_part[BM_SME_MAX_THREADS];
    double ssq_sc[BM_SME_MAX_THREADS];
    double ssq_ss[BM_SME_MAX_THREADS];
    double peak_part[BM_SME_MAX_THREADS];
} lambda_job;

static GN_NOINLINE void lambda_worker(void *vctx, uint32_t idx)
{
    lambda_job *j = (lambda_job *)vctx;
    const uint32_t cnt = j->b1 - j->b0;
    const uint32_t start = j->b0 + (uint32_t)(((uint64_t)cnt * idx) / j->parts);
    const uint32_t end =
        j->b0 + (uint32_t)(((uint64_t)cnt * (idx + 1u)) / j->parts);
    if (start >= end) return;

    const uint32_t n = j->n;
    double loc_tot = 0.0, loc_sc = 0.0, loc_ss = 0.0, loc_pk = 0.0;
    uint32_t loc_nodes = 0u, loc_err = 0u;

    for (uint32_t b = start; b < end; b++) {
        double a_d[BM_GNSS_MAX_LAMBDA_DIM];
        double q_d[BM_GNSS_MAX_LAMBDA_DIM * BM_GNSS_MAX_LAMBDA_DIM];
        const float *af = j->a_float + (size_t)b * n;
        const float *qf = j->q_a + (size_t)b * n * n;
        for (uint32_t i = 0u; i < n; i++) a_d[i] = (double)af[i];
        for (uint32_t k = 0u; k < n * n; k++) q_d[k] = (double)qf[k];

        double d1 = 0.0, d2 = 0.0, cb = 0.0, ca = 0.0;
        uint32_t nd = 0u;
        uint32_t err = lambda_solve_one_d(
            a_d, q_d, n, j->max_nodes, j->a_best_out + (size_t)b * n,
            j->a_second_out != NULL ? (j->a_second_out + (size_t)b * n) : NULL,
            &d1, &d2,
            j->z_mat_out != NULL ? (j->z_mat_out + (size_t)b * n * n) : NULL,
            &cb, &ca, &nd);
        if (err != 0u) {
            loc_err |= err;
            continue;
        }
        if (!isfinite((float)d1) || !isfinite((float)d2)) {
            loc_err |= GN_ST_RANGE;
            continue;
        }
        j->dist_out[(size_t)b * 2u + 0u] = (float)d1;
        j->dist_out[(size_t)b * 2u + 1u] = (float)d2;
        double rat = (d1 > 0.0) ? (d2 / d1) : (d2 > 0.0 ? 1e30 : 1.0);
        if (!isfinite(rat) || rat > 1e30) rat = 1e30;
        if (j->ratio_out != NULL) j->ratio_out[b] = (float)rat;
        if (j->cond_out != NULL) {
            if (!isfinite((float)cb) || !isfinite((float)ca)) {
                loc_err |= GN_ST_RANGE;
                continue;
            }
            j->cond_out[(size_t)b * 2u + 0u] = (float)cb;
            j->cond_out[(size_t)b * 2u + 1u] = (float)ca;
        }
        if (nd > loc_nodes) loc_nodes = nd;
        loc_tot += d1;
        ssq_add_d(d1, &loc_sc, &loc_ss);
        if (d1 > loc_pk) loc_pk = d1;
    }
    if (loc_err != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, loc_err, memory_order_relaxed);
    }
    j->tot_part[idx] = loc_tot;
    j->nodes_part[idx] = loc_nodes;
    j->ssq_sc[idx] = loc_sc;
    j->ssq_ss[idx] = loc_ss;
    j->peak_part[idx] = loc_pk;
}

static GN_NOINLINE void lambda_val_worker(void *vctx, uint32_t idx)
{
    lambda_job *j = (lambda_job *)vctx;
    const uint32_t cnt = j->b1 - j->b0;
    const uint32_t start = j->b0 + (uint32_t)(((uint64_t)cnt * idx) / j->parts);
    const uint32_t end =
        j->b0 + (uint32_t)(((uint64_t)cnt * (idx + 1u)) / j->parts);
    if (start >= end) return;
    const uint32_t n = j->n, nn = n * n;
    uint32_t bad = 0u;
    for (uint32_t b = start; b < end; b++) {
        const float *af = j->a_float + (size_t)b * n;
        const float *qf = j->q_a + (size_t)b * nn;
        for (uint32_t i = 0u; i < n; i++) {
            if (!isfinite(af[i])) bad |= GN_ST_NONFINITE;
        }
        double qmax = 1.0;
        int q_fin = 1;
        for (uint32_t k = 0u; k < nn; k++) {
            float v = qf[k];
            if (!isfinite(v)) {
                bad |= GN_ST_NONFINITE;
                q_fin = 0;
            } else {
                double av = fabs((double)v);
                if (av > qmax) qmax = av;
            }
        }
        if (q_fin) {
            for (uint32_t i = 0u; i < n; i++) {
                if (qf[i * n + i] <= 0.0f) bad |= GN_ST_RANGE;
                for (uint32_t c = i + 1u; c < n; c++) {
                    double d = fabs(0.5 * (double)qf[i * n + c] -
                                    0.5 * (double)qf[c * n + i]);
                    if (d > 0.5e-3 * qmax) bad |= GN_ST_RANGE;
                }
            }
        }
    }
    if (bad != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, bad, memory_order_relaxed);
    }
}

GN_HIDDEN bm_status bm_gnss_cpu_lambda_range(
    const float *a_float, const float *q_a, int32_t *a_best_out,
    int32_t *a_second_out, float *dist_out, float *ratio_out,
    int32_t *z_mat_out, float *cond_out, const bm_gnss_lambda_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, uint32_t *nodes_out,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    if (b0 >= b1) {
        if (tot_out != NULL) *tot_out = 0.0;
        if (nodes_out != NULL) *nodes_out = 0u;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    const uint32_t n = params->n_amb;
    uint32_t parts = resolve_threads(params->threads, b1 - b0, 8u);
    lambda_job job;
    memset(&job, 0, sizeof job);
    job.a_float = a_float;
    job.q_a = q_a;
    job.a_best_out = a_best_out;
    job.a_second_out = a_second_out;
    job.dist_out = dist_out;
    job.ratio_out = ratio_out;
    job.z_mat_out = z_mat_out;
    job.cond_out = cond_out;
    job.b0 = b0;
    job.b1 = b1;
    job.n = n;
    job.max_nodes = params->max_nodes == 0u ? 200000u : params->max_nodes;
    job.parts = parts;
    atomic_init(&job.err_flags, 0u);

    if (parts <= 1u) {
        lambda_val_worker(&job, 0u);
    } else {
        bm_sme_pool_run(lambda_val_worker, &job, parts);
    }
    uint32_t vf = atomic_load(&job.err_flags);
    if (vf != 0u) return flags_to_status(vf);

    if (parts <= 1u) {
        lambda_worker(&job, 0u);
    } else {
        bm_sme_pool_run(lambda_worker, &job, parts);
    }
    uint32_t ef = atomic_load(&job.err_flags);
    if (ef != 0u) return flags_to_status(ef);

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t ndmax = 0u;
    for (uint32_t t = 0u; t < parts; t++) {
        tot += job.tot_part[t];
        if (job.nodes_part[t] > ndmax) ndmax = job.nodes_part[t];
        ssq_merge_d(sc, ss, job.ssq_sc[t], job.ssq_ss[t], &sc, &ss);
        if (job.peak_part[t] > pk) pk = job.peak_part[t];
    }
    if (tot_out != NULL) *tot_out = tot;
    if (nodes_out != NULL) *nodes_out = ndmax;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_gnss_lambda_f32(
    const float *a_float, const float *q_a, int32_t *a_best_out,
    int32_t *a_second_out, float *dist_out, float *ratio_out,
    int32_t *z_mat_out, float *cond_out, const bm_gnss_lambda_params *params,
    bm_gnss_info *info)
{
    bm_status st = bm_gnss_lambda_params_check(params);
    if (st != BM_OK) return st;
    if (a_float == NULL || q_a == NULL || a_best_out == NULL ||
        dist_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = params->batch, n = params->n_amb;
    gn_cpu_range outs[6] = {
        {a_best_out, B * n * sizeof(int32_t)},
        {a_second_out, a_second_out != NULL ? B * n * sizeof(int32_t) : 0u},
        {dist_out, B * 2u * sizeof(float)},
        {ratio_out, ratio_out != NULL ? B * sizeof(float) : 0u},
        {z_mat_out, z_mat_out != NULL ? B * n * n * sizeof(int32_t) : 0u},
        {cond_out, cond_out != NULL ? B * 2u * sizeof(float) : 0u},
    };
    gn_cpu_range ins[2] = {
        {a_float, B * n * sizeof(float)},
        {q_a, B * n * n * sizeof(float)},
    };
    if (check_cpu_overlaps(outs, 6u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t ndmax = 0u;
    st = bm_gnss_cpu_lambda_range(a_float, q_a, a_best_out, a_second_out,
                                  dist_out, ratio_out, z_mat_out, cond_out,
                                  params, 0u, params->batch, &tot, &ndmax, &sc,
                                  &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iters_used = ndmax;
        info->total_value = tot;
        info->output_rms = ssq_rms_d(sc, ss, params->batch);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Multi-Epoch Double-Difference RTK Baseline & RAIM Integrity
// ---------------------------------------------------------------------------

static int chol3_inv_d(const double A[9], double Ainv[9])
{
    double L[9] = {0};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i * 3 + j];
            for (int k = 0; k < j; k++) s -= L[i * 3 + k] * L[j * 3 + k];
            if (i == j) {
                if (!(s > 1e-18) || !isfinite(s)) return 0;
                L[i * 3 + i] = sqrt(s);
            } else {
                L[i * 3 + j] = s / L[j * 3 + j];
            }
        }
    }
    for (int col = 0; col < 3; col++) {
        double y[3], x[3];
        for (int i = 0; i < 3; i++) {
            double s = (i == col) ? 1.0 : 0.0;
            for (int k = 0; k < i; k++) s -= L[i * 3 + k] * y[k];
            y[i] = s / L[i * 3 + i];
        }
        for (int i = 2; i >= 0; i--) {
            double s = y[i];
            for (int k = i + 1; k < 3; k++) s -= L[k * 3 + i] * x[k];
            x[i] = s / L[i * 3 + i];
        }
        for (int i = 0; i < 3; i++) Ainv[i * 3 + col] = x[i];
    }
    return 1;
}

static int choln_factor_d(const double *A, double *L, uint32_t m)
{
    memset(L, 0, (size_t)m * m * sizeof(double));
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = A[i * m + j];
            for (uint32_t k = 0u; k < j; k++) s -= L[i * m + k] * L[j * m + k];
            if (i == j) {
                if (!(s > 1e-18) || !isfinite(s)) return 0;
                L[i * m + i] = sqrt(s);
            } else {
                L[i * m + j] = s / L[j * m + j];
            }
        }
    }
    return 1;
}

static void choln_solve_d(const double *L, const double *b, double *x,
                          uint32_t m)
{
    double y[BM_GNSS_MAX_RTK_SATS];
    for (uint32_t i = 0u; i < m; i++) {
        double s = b[i];
        for (uint32_t k = 0u; k < i; k++) s -= L[i * m + k] * y[k];
        y[i] = s / L[i * m + i];
    }
    for (int i = (int)m - 1; i >= 0; i--) {
        double s = y[i];
        for (uint32_t k = (uint32_t)i + 1u; k < m; k++) s -= L[k * m + i] * x[k];
        x[i] = s / L[i * (int)m + i];
    }
}

// Wilson-Hilferty chi-square upper quantile approximation for P_fa = 1e-5
static double raim_default_chi2_thresh(uint32_t dof)
{
    const double d = (double)(dof > 0u ? dof : 1u);
    const double z = 4.264890793922825; // Phi^{-1}(1 - 1e-5)
    double t = 1.0 - 2.0 / (9.0 * d) + z * sqrt(2.0 / (9.0 * d));
    return d * t * t * t;
}

typedef struct rtk_job {
    const float *los_ecef;
    const float *dd_code;
    const float *dd_phase;
    const float *sat_var;
    const float *base_ecef;
    const int32_t *a_fixed_in;
    float *b_float_out;
    float *b_fixed_out;
    float *a_float_out;
    int32_t *a_fixed_out;
    float *q_a_out;
    float *raim_out;
    uint32_t *fault_idx_out;
    float *w_test_out;
    uint32_t b0, b1, S, E, static_los;
    double lam, inv_var_p, inv_var_phi, chi2_th, pbias;
    uint32_t parts;
    _Atomic uint32_t err_flags;
    double tot_part[BM_SME_MAX_THREADS];
    uint32_t faults_part[BM_SME_MAX_THREADS];
    double ssq_sc[BM_SME_MAX_THREADS];
    double ssq_ss[BM_SME_MAX_THREADS];
    double peak_part[BM_SME_MAX_THREADS];
} rtk_job;

static GN_NOINLINE void rtk_worker(void *vctx, uint32_t idx)
{
    rtk_job *j = (rtk_job *)vctx;
    const uint32_t cnt = j->b1 - j->b0;
    const uint32_t start = j->b0 + (uint32_t)(((uint64_t)cnt * idx) / j->parts);
    const uint32_t end =
        j->b0 + (uint32_t)(((uint64_t)cnt * (idx + 1u)) / j->parts);
    if (start >= end) return;

    const uint32_t S = j->S, m = S - 1u, E = j->E;
    const double lam = j->lam;
    const double wp_s = j->inv_var_p;
    const double wph_s = j->inv_var_phi;
    const double w_both = wp_s + wph_s;

    double loc_tot = 0.0, loc_sc = 0.0, loc_ss = 0.0, loc_pk = 0.0;
    uint32_t loc_faults = 0u, loc_err = 0u;

    for (uint32_t b = start; b < end; b++) {
        // Exact Sherman-Morrison inverse of D_dd = diag(v_1..v_m) + v_0 * 1 1^T
        double wi[BM_GNSS_MAX_RTK_SATS];
        double wsum = 0.0;
        for (uint32_t s = 0u; s < S; s++) {
            double v = (j->sat_var != NULL)
                           ? (double)j->sat_var[(size_t)b * S + s]
                           : 1.0;
            wi[s] = 1.0 / v;
            wsum += wi[s];
        }
        double inv_wsum = 1.0 / wsum;
        double Wdd[BM_GNSS_MAX_RTK_SATS * BM_GNSS_MAX_RTK_SATS];
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < m; c++) {
                double val = -wi[r + 1u] * wi[c + 1u] * inv_wsum;
                if (r == c) val += wi[r + 1u];
                Wdd[r * m + c] = val;
            }
        }

        // Accumulate multi-epoch normal equations:
        //   N_bb (3x3), N_ba (3xm), N_aa (mxm), g_b (3), g_a (m)
        // Plus epoch-0 code-only geometry & measurements for RAIM
        double Nbb[9] = {0};
        double Nba[3 * BM_GNSS_MAX_RTK_SATS];
        double Naa[BM_GNSS_MAX_RTK_SATS * BM_GNSS_MAX_RTK_SATS];
        double gb[3] = {0};
        double ga[BM_GNSS_MAX_RTK_SATS];
        memset(Nba, 0, sizeof Nba);
        memset(ga, 0, sizeof ga);

        double H0[BM_GNSS_MAX_RTK_SATS * 3u];
        double yp0[BM_GNSS_MAX_RTK_SATS];
        double Nbb_code[9] = {0};
        double gb_code[3] = {0};

        for (uint32_t ep = 0u; ep < E; ep++) {
            const float *los =
                j->static_los
                    ? (j->los_ecef + (size_t)b * S * 3u)
                    : (j->los_ecef + ((size_t)b * E + ep) * S * 3u);
            double e0x = (double)los[0], e0y = (double)los[1],
                   e0z = (double)los[2];
            double n0 = sqrt(e0x * e0x + e0y * e0y + e0z * e0z);
            e0x /= n0;
            e0y /= n0;
            e0z /= n0;

            double Ht[BM_GNSS_MAX_RTK_SATS * 3u];
            for (uint32_t k = 0u; k < m; k++) {
                double ex = (double)los[(k + 1u) * 3u + 0u];
                double ey = (double)los[(k + 1u) * 3u + 1u];
                double ez = (double)los[(k + 1u) * 3u + 2u];
                double nk = sqrt(ex * ex + ey * ey + ez * ez);
                Ht[k * 3u + 0u] = -(ex / nk - e0x);
                Ht[k * 3u + 1u] = -(ey / nk - e0y);
                Ht[k * 3u + 2u] = -(ez / nk - e0z);
            }
            const float *yp = j->dd_code + ((size_t)b * E + ep) * m;
            const float *yph = j->dd_phase + ((size_t)b * E + ep) * m;

            // W_H = Wdd * Ht (m x 3), W_yp = Wdd * yp, W_yph = Wdd * yph
            double WH[BM_GNSS_MAX_RTK_SATS * 3u];
            double Wyp[BM_GNSS_MAX_RTK_SATS], Wyph[BM_GNSS_MAX_RTK_SATS];
            for (uint32_t r = 0u; r < m; r++) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, sp = 0.0, sph = 0.0;
                for (uint32_t c = 0u; c < m; c++) {
                    double w = Wdd[r * m + c];
                    s0 += w * Ht[c * 3u + 0u];
                    s1 += w * Ht[c * 3u + 1u];
                    s2 += w * Ht[c * 3u + 2u];
                    sp += w * (double)yp[c];
                    sph += w * (double)yph[c];
                }
                WH[r * 3u + 0u] = s0;
                WH[r * 3u + 1u] = s1;
                WH[r * 3u + 2u] = s2;
                Wyp[r] = sp;
                Wyph[r] = sph;
            }
            for (uint32_t r = 0u; r < m; r++) {
                double h0 = Ht[r * 3u + 0u], h1 = Ht[r * 3u + 1u],
                       h2 = Ht[r * 3u + 2u];
                double wh0 = WH[r * 3u + 0u], wh1 = WH[r * 3u + 1u],
                       wh2 = WH[r * 3u + 2u];
                Nbb[0] += w_both * h0 * wh0;
                Nbb[1] += w_both * h0 * wh1;
                Nbb[2] += w_both * h0 * wh2;
                Nbb[4] += w_both * h1 * wh1;
                Nbb[5] += w_both * h1 * wh2;
                Nbb[8] += w_both * h2 * wh2;

                Nba[0u * m + r] += (lam * wph_s) * wh0;
                Nba[1u * m + r] += (lam * wph_s) * wh1;
                Nba[2u * m + r] += (lam * wph_s) * wh2;

                double rhs_b = wp_s * Wyp[r] + wph_s * Wyph[r];
                gb[0] += h0 * rhs_b;
                gb[1] += h1 * rhs_b;
                gb[2] += h2 * rhs_b;
                ga[r] += (lam * wph_s) * Wyph[r];

                if (ep == 0u) {
                    H0[r * 3u + 0u] = h0;
                    H0[r * 3u + 1u] = h1;
                    H0[r * 3u + 2u] = h2;
                    yp0[r] = (double)yp[r];
                    Nbb_code[0] += wp_s * h0 * wh0;
                    Nbb_code[1] += wp_s * h0 * wh1;
                    Nbb_code[2] += wp_s * h0 * wh2;
                    Nbb_code[4] += wp_s * h1 * wh1;
                    Nbb_code[5] += wp_s * h1 * wh2;
                    Nbb_code[8] += wp_s * h2 * wh2;
                    gb_code[0] += wp_s * h0 * Wyp[r];
                    gb_code[1] += wp_s * h1 * Wyp[r];
                    gb_code[2] += wp_s * h2 * Wyp[r];
                }
            }
        }
        Nbb[3] = Nbb[1];
        Nbb[6] = Nbb[2];
        Nbb[7] = Nbb[5];
        Nbb_code[3] = Nbb_code[1];
        Nbb_code[6] = Nbb_code[2];
        Nbb_code[7] = Nbb_code[5];

        const double c_aa = (double)E * lam * lam * wph_s;
        for (uint32_t k = 0u; k < m * m; k++) Naa[k] = c_aa * Wdd[k];

        // Exact block Schur complement:
        //   Nbb_inv = Nbb^{-1}
        //   M_ba = Nbb_inv * Nba (3 x m)
        //   S_aa = Naa - Nba^T * M_ba (m x m, SPD)
        double Nbb_inv[9];
        if (!chol3_inv_d(Nbb, Nbb_inv)) {
            loc_err |= GN_ST_RANGE;
            continue;
        }
        double Mba[3 * BM_GNSS_MAX_RTK_SATS];
        for (uint32_t c = 0u; c < m; c++) {
            for (int r = 0; r < 3; r++) {
                Mba[(uint32_t)r * m + c] =
                    Nbb_inv[r * 3 + 0] * Nba[0u * m + c] +
                    Nbb_inv[r * 3 + 1] * Nba[1u * m + c] +
                    Nbb_inv[r * 3 + 2] * Nba[2u * m + c];
            }
        }
        double Saa[BM_GNSS_MAX_RTK_SATS * BM_GNSS_MAX_RTK_SATS];
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < m; c++) {
                double t = Nba[0u * m + r] * Mba[0u * m + c] +
                           Nba[1u * m + r] * Mba[1u * m + c] +
                           Nba[2u * m + r] * Mba[2u * m + c];
                Saa[r * m + c] = Naa[r * m + c] - t;
            }
        }
        double Laa[BM_GNSS_MAX_RTK_SATS * BM_GNSS_MAX_RTK_SATS];
        if (!choln_factor_d(Saa, Laa, m)) {
            loc_err |= GN_ST_RANGE;
            continue;
        }

        // Float solution:
        //   b0 = Nbb_inv * gb
        //   rhs_a = ga - Nba^T * b0
        //   a_hat = Saa^{-1} * rhs_a
        //   b_hat = b0 - Mba * a_hat
        double b0_vec[3];
        for (int r = 0; r < 3; r++) {
            b0_vec[r] = Nbb_inv[r * 3 + 0] * gb[0] +
                        Nbb_inv[r * 3 + 1] * gb[1] +
                        Nbb_inv[r * 3 + 2] * gb[2];
        }
        double rhs_a[BM_GNSS_MAX_RTK_SATS];
        for (uint32_t r = 0u; r < m; r++) {
            rhs_a[r] = ga[r] - (Nba[0u * m + r] * b0_vec[0] +
                                Nba[1u * m + r] * b0_vec[1] +
                                Nba[2u * m + r] * b0_vec[2]);
        }
        double a_hat[BM_GNSS_MAX_RTK_SATS];
        choln_solve_d(Laa, rhs_a, a_hat, m);
        double b_hat[3];
        for (int r = 0; r < 3; r++) {
            double s = b0_vec[r];
            for (uint32_t c = 0u; c < m; c++) {
                s -= Mba[(uint32_t)r * m + c] * a_hat[c];
            }
            b_hat[r] = s;
        }

        // Compute Q_a = Saa^{-1} if requested OR if internal LAMBDA is needed
        double Qa[BM_GNSS_MAX_RTK_SATS * BM_GNSS_MAX_RTK_SATS];
        if (j->q_a_out != NULL || j->a_fixed_in == NULL) {
            for (uint32_t col = 0u; col < m; col++) {
                double e_col[BM_GNSS_MAX_RTK_SATS];
                double q_col[BM_GNSS_MAX_RTK_SATS];
                memset(e_col, 0, m * sizeof(double));
                e_col[col] = 1.0;
                choln_solve_d(Laa, e_col, q_col, m);
                for (uint32_t r = 0u; r < m; r++) Qa[r * m + col] = q_col[r];
            }
            if (j->q_a_out != NULL) {
                float *qo = j->q_a_out + (size_t)b * m * m;
                for (uint32_t k = 0u; k < m * m; k++) qo[k] = (float)Qa[k];
            }
        }

        int32_t a_fix[BM_GNSS_MAX_RTK_SATS];
        if (j->a_fixed_in != NULL) {
            memcpy(a_fix, j->a_fixed_in + (size_t)b * m, m * sizeof(int32_t));
        } else {
            double d1 = 0.0, d2 = 0.0;
            uint32_t lerr = lambda_solve_one_d(
                a_hat, Qa, m, 200000u, a_fix, NULL, &d1, &d2, NULL, NULL, NULL,
                NULL);
            if (lerr != 0u) {
                loc_err |= lerr;
                continue;
            }
        }

        // Exact fixed-ambiguity baseline update:
        //   b_fix = b_hat - Q_ba * Q_a^{-1} * (a_hat - a_fix)
        //         = b_hat + M_ba * (a_hat - a_fix)
        double b_fix[3];
        for (int r = 0; r < 3; r++) {
            double s = b_hat[r];
            for (uint32_t c = 0u; c < m; c++) {
                s += Mba[(uint32_t)r * m + c] * (a_hat[c] - (double)a_fix[c]);
            }
            b_fix[r] = s;
        }

        // RAIM fault detection, Baarda w-test, and Sturza HPL/VPL on epoch-0 code DD
        double P_code[9];
        if (!chol3_inv_d(Nbb_code, P_code)) {
            loc_err |= GN_ST_RANGE;
            continue;
        }
        double bp[3];
        for (int r = 0; r < 3; r++) {
            bp[r] = P_code[r * 3 + 0] * gb_code[0] +
                    P_code[r * 3 + 1] * gb_code[1] +
                    P_code[r * 3 + 2] * gb_code[2];
        }
        double v_res[BM_GNSS_MAX_RTK_SATS];
        for (uint32_t k = 0u; k < m; k++) {
            v_res[k] = yp0[k] - (H0[k * 3u + 0u] * bp[0] +
                                 H0[k * 3u + 1u] * bp[1] +
                                 H0[k * 3u + 2u] * bp[2]);
        }
        // W_v = W_P * v_res = wp_s * Wdd * v_res; T_chi2 = v^T W_v
        double Wv[BM_GNSS_MAX_RTK_SATS];
        double chi2 = 0.0;
        for (uint32_t r = 0u; r < m; r++) {
            double s = 0.0;
            for (uint32_t c = 0u; c < m; c++) s += Wdd[r * m + c] * v_res[c];
            Wv[r] = wp_s * s;
            chi2 += v_res[r] * Wv[r];
        }
        if (chi2 < 0.0) chi2 = 0.0;

        // K = P_code * H0^T * W_P (3 x m), M_diag[k] = (W_P - W_P*H0*P_code*H0^T*W_P)_kk
        double WH0[BM_GNSS_MAX_RTK_SATS * 3u];
        for (uint32_t r = 0u; r < m; r++) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            for (uint32_t c = 0u; c < m; c++) {
                double w = wp_s * Wdd[r * m + c];
                s0 += w * H0[c * 3u + 0u];
                s1 += w * H0[c * 3u + 1u];
                s2 += w * H0[c * 3u + 2u];
            }
            WH0[r * 3u + 0u] = s0;
            WH0[r * 3u + 1u] = s1;
            WH0[r * 3u + 2u] = s2;
        }
        double R_enu[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        if (j->base_ecef != NULL) {
            double lat = 0.0, lon = 0.0, h = 0.0;
            const float *be = j->base_ecef + (size_t)b * 3u;
            ecef_to_geodetic_d((double)be[0], (double)be[1], (double)be[2],
                               &lat, &lon, &h);
            enu_rot_d(lat, lon, R_enu);
        }

        double max_w = 0.0;
        uint32_t max_w_idx = 0u;
        double max_hs = 0.0, max_vs = 0.0;
        for (uint32_t k = 0u; k < m; k++) {
            double a0 = WH0[k * 3u + 0u], a1 = WH0[k * 3u + 1u],
                   a2 = WH0[k * 3u + 2u];
            double Kk[3];
            for (int r = 0; r < 3; r++) {
                Kk[r] = P_code[r * 3 + 0] * a0 + P_code[r * 3 + 1] * a1 +
                        P_code[r * 3 + 2] * a2;
            }
            double quad = a0 * Kk[0] + a1 * Kk[1] + a2 * Kk[2];
            double mkk = wp_s * Wdd[k * m + k] - quad;
            double wk = 0.0;
            if (mkk > 1e-12 * wp_s * Wdd[k * m + k]) {
                double smkk = sqrt(mkk);
                wk = fabs(Wv[k]) / smkk;
                double ke =
                    R_enu[0] * Kk[0] + R_enu[1] * Kk[1] + R_enu[2] * Kk[2];
                double kn =
                    R_enu[3] * Kk[0] + R_enu[4] * Kk[1] + R_enu[5] * Kk[2];
                double ku =
                    R_enu[6] * Kk[0] + R_enu[7] * Kk[1] + R_enu[8] * Kk[2];
                double hs = hypot(ke, kn) / smkk;
                double vs = fabs(ku) / smkk;
                if (hs > max_hs) max_hs = hs;
                if (vs > max_vs) max_vs = vs;
            }
            if (j->w_test_out != NULL) {
                if (!isfinite((float)wk)) loc_err |= GN_ST_RANGE;
                j->w_test_out[(size_t)b * m + k] = (float)wk;
            }
            if (wk > max_w) {
                max_w = wk;
                max_w_idx = k;
            }
        }
        uint32_t fault_id = (chi2 > j->chi2_th) ? max_w_idx : BM_GNSS_NO_FAULT;
        if (fault_id != BM_GNSS_NO_FAULT) loc_faults++;

        if (!isfinite((float)b_hat[0]) || !isfinite((float)b_hat[1]) ||
            !isfinite((float)b_hat[2]) || !isfinite((float)b_fix[0]) ||
            !isfinite((float)b_fix[1]) || !isfinite((float)b_fix[2]) ||
            !isfinite((float)chi2) || !isfinite((float)max_w) ||
            !isfinite((float)(max_hs * j->pbias)) ||
            !isfinite((float)(max_vs * j->pbias))) {
            loc_err |= GN_ST_RANGE;
        }
        float *bfo = j->b_float_out + (size_t)b * 3u;
        bfo[0] = (float)b_hat[0];
        bfo[1] = (float)b_hat[1];
        bfo[2] = (float)b_hat[2];
        float *bxo = j->b_fixed_out + (size_t)b * 3u;
        bxo[0] = (float)b_fix[0];
        bxo[1] = (float)b_fix[1];
        bxo[2] = (float)b_fix[2];
        if (j->a_float_out != NULL) {
            float *afo = j->a_float_out + (size_t)b * m;
            for (uint32_t k = 0u; k < m; k++) {
                if (!isfinite((float)a_hat[k])) loc_err |= GN_ST_RANGE;
                afo[k] = (float)a_hat[k];
            }
        }
        if (j->a_fixed_out != NULL) {
            memcpy(j->a_fixed_out + (size_t)b * m, a_fix, m * sizeof(int32_t));
        }
        float *ro = j->raim_out + (size_t)b * 4u;
        ro[0] = (float)chi2;
        ro[1] = (float)max_w;
        ro[2] = (float)(max_hs * j->pbias);
        ro[3] = (float)(max_vs * j->pbias);
        if (j->fault_idx_out != NULL) j->fault_idx_out[b] = fault_id;

        double bnorm = sqrt(b_fix[0] * b_fix[0] + b_fix[1] * b_fix[1] +
                            b_fix[2] * b_fix[2]);
        loc_tot += bnorm;
        ssq_add_d(bnorm, &loc_sc, &loc_ss);
        if (bnorm > loc_pk) loc_pk = bnorm;
    }
    if (loc_err != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, loc_err, memory_order_relaxed);
    }
    j->tot_part[idx] = loc_tot;
    j->faults_part[idx] = loc_faults;
    j->ssq_sc[idx] = loc_sc;
    j->ssq_ss[idx] = loc_ss;
    j->peak_part[idx] = loc_pk;
}

static GN_NOINLINE void rtk_val_worker(void *vctx, uint32_t idx)
{
    rtk_job *j = (rtk_job *)vctx;
    const uint32_t cnt = j->b1 - j->b0;
    const uint32_t start = j->b0 + (uint32_t)(((uint64_t)cnt * idx) / j->parts);
    const uint32_t end =
        j->b0 + (uint32_t)(((uint64_t)cnt * (idx + 1u)) / j->parts);
    if (start >= end) return;
    const uint32_t S = j->S, m = S - 1u, E = j->E;
    const uint32_t le_cnt = j->static_los ? 1u : E;
    uint32_t bad = 0u;
    for (uint32_t b = start; b < end; b++) {
        for (uint32_t ep = 0u; ep < le_cnt; ep++) {
            const float *los =
                j->static_los ? (j->los_ecef + (size_t)b * S * 3u)
                              : (j->los_ecef + ((size_t)b * E + ep) * S * 3u);
            for (uint32_t s = 0u; s < S; s++) {
                float x = los[s * 3u + 0u], y = los[s * 3u + 1u],
                      z = los[s * 3u + 2u];
                if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
                    bad |= GN_ST_NONFINITE;
                } else if (x == 0.0f && y == 0.0f && z == 0.0f) {
                    bad |= GN_ST_RANGE;
                }
            }
        }
        for (uint32_t ep = 0u; ep < E; ep++) {
            const float *yp = j->dd_code + ((size_t)b * E + ep) * m;
            const float *yph = j->dd_phase + ((size_t)b * E + ep) * m;
            for (uint32_t k = 0u; k < m; k++) {
                if (!isfinite(yp[k]) || !isfinite(yph[k])) {
                    bad |= GN_ST_NONFINITE;
                }
            }
        }
        if (j->sat_var != NULL) {
            const float *sv = j->sat_var + (size_t)b * S;
            for (uint32_t s = 0u; s < S; s++) {
                if (!isfinite(sv[s])) bad |= GN_ST_NONFINITE;
                else if (sv[s] <= 0.0f) bad |= GN_ST_RANGE;
            }
        }
        if (j->base_ecef != NULL) {
            const float *be = j->base_ecef + (size_t)b * 3u;
            if (!isfinite(be[0]) || !isfinite(be[1]) || !isfinite(be[2])) {
                bad |= GN_ST_NONFINITE;
            } else if (be[0] == 0.0f && be[1] == 0.0f && be[2] == 0.0f) {
                bad |= GN_ST_RANGE;
            }
        }
    }
    if (bad != 0u) {
        atomic_fetch_or_explicit(&j->err_flags, bad, memory_order_relaxed);
    }
}

GN_HIDDEN bm_status bm_gnss_cpu_rtk_range(
    const float *los_ecef, const float *dd_code, const float *dd_phase,
    const float *sat_var, const float *base_ecef, const int32_t *a_fixed_in,
    float *b_float_out, float *b_fixed_out, float *a_float_out,
    int32_t *a_fixed_out, float *q_a_out, float *raim_out,
    uint32_t *fault_idx_out, float *w_test_out,
    const bm_gnss_rtk_params *params, uint32_t b0, uint32_t b1, double *tot_out,
    uint32_t *faults_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out)
{
    if (b0 >= b1) {
        if (tot_out != NULL) *tot_out = 0.0;
        if (faults_out != NULL) *faults_out = 0u;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    const uint32_t S = params->n_sat, m = S - 1u, E = params->n_epochs;
    const uint32_t static_los =
        (params->flags & BM_GNSS_RTK_FLAG_STATIC_LOS) != 0u ? 1u : 0u;

    const double lam = (params->wavelength_m == 0.0f)
                           ? GN_L1_LAMBDA
                           : (double)params->wavelength_m;
    const double sig_p =
        (params->sigma_code == 0.0f) ? 0.30 : (double)params->sigma_code;
    const double sig_ph =
        (params->sigma_phase == 0.0f) ? 0.003 : (double)params->sigma_phase;
    const double chi2_th = (params->chi2_thresh == 0.0f)
                               ? raim_default_chi2_thresh(m - 3u)
                               : (double)params->chi2_thresh;
    const double pbias =
        (params->pbias == 0.0f) ? 5.33 : (double)params->pbias;

    uint32_t parts = resolve_threads(params->threads, b1 - b0, 8u);
    rtk_job job;
    memset(&job, 0, sizeof job);
    job.los_ecef = los_ecef;
    job.dd_code = dd_code;
    job.dd_phase = dd_phase;
    job.sat_var = sat_var;
    job.base_ecef = base_ecef;
    job.a_fixed_in = a_fixed_in;
    job.b_float_out = b_float_out;
    job.b_fixed_out = b_fixed_out;
    job.a_float_out = a_float_out;
    job.a_fixed_out = a_fixed_out;
    job.q_a_out = q_a_out;
    job.raim_out = raim_out;
    job.fault_idx_out = fault_idx_out;
    job.w_test_out = w_test_out;
    job.b0 = b0;
    job.b1 = b1;
    job.S = S;
    job.E = E;
    job.static_los = static_los;
    job.lam = lam;
    job.inv_var_p = 1.0 / (sig_p * sig_p);
    job.inv_var_phi = 1.0 / (sig_ph * sig_ph);
    if (!isfinite((float)job.inv_var_p) || !isfinite((float)job.inv_var_phi) ||
        (float)job.inv_var_p <= 0.0f || (float)job.inv_var_phi <= 0.0f) {
        return BM_ERR_RANGE;
    }
    job.chi2_th = chi2_th;
    job.pbias = pbias;
    job.parts = parts;
    atomic_init(&job.err_flags, 0u);

    if (parts <= 1u) {
        rtk_val_worker(&job, 0u);
    } else {
        bm_sme_pool_run(rtk_val_worker, &job, parts);
    }
    uint32_t vf = atomic_load(&job.err_flags);
    if (vf != 0u) return flags_to_status(vf);

    if (parts <= 1u) {
        rtk_worker(&job, 0u);
    } else {
        bm_sme_pool_run(rtk_worker, &job, parts);
    }
    uint32_t ef = atomic_load(&job.err_flags);
    if (ef != 0u) return flags_to_status(ef);

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t faults = 0u;
    for (uint32_t t = 0u; t < parts; t++) {
        tot += job.tot_part[t];
        faults += job.faults_part[t];
        ssq_merge_d(sc, ss, job.ssq_sc[t], job.ssq_ss[t], &sc, &ss);
        if (job.peak_part[t] > pk) pk = job.peak_part[t];
    }
    if (tot_out != NULL) *tot_out = tot;
    if (faults_out != NULL) *faults_out = faults;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_gnss_rtk_raim_f32(
    const float *los_ecef, const float *dd_code, const float *dd_phase,
    const float *sat_var, const float *base_ecef, const int32_t *a_fixed_in,
    float *b_float_out, float *b_fixed_out, float *a_float_out,
    int32_t *a_fixed_out, float *q_a_out, float *raim_out,
    uint32_t *fault_idx_out, float *w_test_out,
    const bm_gnss_rtk_params *params, bm_gnss_info *info)
{
    bm_status st = bm_gnss_rtk_params_check(params);
    if (st != BM_OK) return st;
    if (los_ecef == NULL || dd_code == NULL || dd_phase == NULL ||
        b_float_out == NULL || b_fixed_out == NULL || raim_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = params->batch, S = params->n_sat, m = S - 1u,
                 E = params->n_epochs;
    const size_t los_ep =
        (params->flags & BM_GNSS_RTK_FLAG_STATIC_LOS) ? 1u : E;
    gn_cpu_range outs[8] = {
        {b_float_out, B * 3u * sizeof(float)},
        {b_fixed_out, B * 3u * sizeof(float)},
        {a_float_out, a_float_out != NULL ? B * m * sizeof(float) : 0u},
        {a_fixed_out, a_fixed_out != NULL ? B * m * sizeof(int32_t) : 0u},
        {q_a_out, q_a_out != NULL ? B * m * m * sizeof(float) : 0u},
        {raim_out, B * 4u * sizeof(float)},
        {fault_idx_out, fault_idx_out != NULL ? B * sizeof(uint32_t) : 0u},
        {w_test_out, w_test_out != NULL ? B * m * sizeof(float) : 0u},
    };
    gn_cpu_range ins[6] = {
        {los_ecef, B * los_ep * S * 3u * sizeof(float)},
        {dd_code, B * E * m * sizeof(float)},
        {dd_phase, B * E * m * sizeof(float)},
        {sat_var, sat_var != NULL ? B * S * sizeof(float) : 0u},
        {base_ecef, base_ecef != NULL ? B * 3u * sizeof(float) : 0u},
        {a_fixed_in, a_fixed_in != NULL ? B * m * sizeof(int32_t) : 0u},
    };
    if (check_cpu_overlaps(outs, 8u, ins, 6u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t faults = 0u;
    st = bm_gnss_cpu_rtk_range(los_ecef, dd_code, dd_phase, sat_var, base_ecef,
                               a_fixed_in, b_float_out, b_fixed_out,
                               a_float_out, a_fixed_out, q_a_out, raim_out,
                               fault_idx_out, w_test_out, params, 0u,
                               params->batch, &tot, &faults, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->aux_count = faults;
        info->total_value = tot;
        info->output_rms = ssq_rms_d(sc, ss, params->batch);
        info->output_peak = pk;
    }
    return BM_OK;
}
