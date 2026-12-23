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

#include <baremetal/acoustics.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Acoustics engine.
// Emits zero SVE instructions outside streaming mode and makes zero Apple
// compute framework calls.

#define AC_HIDDEN __attribute__((visibility("hidden")))
#define AC_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define AC_ST_NONFINITE 1u
#define AC_ST_RANGE 2u
#define AC_ST_MEMORY 4u
#define AC_PI 3.14159265358979323846264338327950288
#define AC_TWO_PI 6.28318530717958647692528676655900577
#define AC_INV_FOUR_PI 0.07957747154594766788444188168625718

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_ac_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_ac_pcores = 1u;

static void detect_ac_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_ACOUSTICS_MAX_THREADS) cores = BM_ACOUSTICS_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_ac_pcores = cores;
}

AC_HIDDEN uint32_t bm_acoustics_pcores(void)
{
    pthread_once(&g_ac_pcores_once, detect_ac_pcores);
    return g_ac_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_acoustics_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define AC_TLS_SLOTS 16u

typedef struct ac_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} ac_tls_slot;

typedef struct ac_tls_pool {
    ac_tls_slot slots[AC_TLS_SLOTS];
} ac_tls_pool;

static pthread_once_t g_ac_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_ac_tls_key;

static void ac_tls_destroy(void *p)
{
    ac_tls_pool *tp = (ac_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < AC_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void ac_tls_key_init(void)
{
    pthread_key_create(&g_ac_tls_key, ac_tls_destroy);
}

static void *ac_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_ac_tls_once, ac_tls_key_init);
        ac_tls_pool *tp = (ac_tls_pool *)pthread_getspecific(g_ac_tls_key);
        if (tp == NULL) {
            tp = (ac_tls_pool *)calloc(1u, sizeof(ac_tls_pool));
            if (tp != NULL) pthread_setspecific(g_ac_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < AC_TLS_SLOTS; i++) {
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

static void ac_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < AC_TLS_SLOTS) {
        ac_tls_pool *tp = (ac_tls_pool *)pthread_getspecific(g_ac_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap, Safe Math, Scaled SSQ & Philox4x32-10
// ---------------------------------------------------------------------------

typedef struct ac_ptr_range {
    const void *ptr;
    size_t len;
} ac_ptr_range;

static inline int ptr_ranges_overlap(ac_ptr_range a, ac_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const ac_ptr_range *outs, size_t n_outs,
                              const ac_ptr_range *ins, size_t n_ins)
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

static inline int is_pow2_u32(uint32_t n)
{
    return n > 0u && (n & (n - 1u)) == 0u;
}

static inline uint32_t next_pow2_u32(uint32_t n)
{
    if (n <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < n && p < 0x80000000u) p <<= 1u;
    return p;
}

static inline bm_status flags_to_status(uint32_t fl)
{
    if ((fl & AC_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & AC_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & AC_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline float hypot_safe_f32(float a, float b)
{
    if (!isfinite(a) || !isfinite(b)) return NAN;
    float aa = fabsf(a), ab = fabsf(b);
    float m = aa > ab ? aa : ab;
    if (m == 0.0f) return 0.0f;
    float ra = a / m, rb = b / m;
    return m * sqrtf(ra * ra + rb * rb);
}

static inline double norm3_safe_f64(double x, double y, double z)
{
    if (!isfinite(x) || !isfinite(y) || !isfinite(z)) return NAN;
    double ax = fabs(x), ay = fabs(y), az = fabs(z);
    double m = ax > ay ? ax : ay;
    if (az > m) m = az;
    if (m == 0.0) return 0.0;
    double rx = x / m, ry = y / m, rz = z / m;
    return m * sqrt(rx * rx + ry * ry + rz * rz);
}

static inline void ssq_add_d(double *sc, double *ss, double x)
{
    double ax = fabs(x);
    if (ax == 0.0) return;
    if (!isfinite(ax)) {
        *sc = ax;
        *ss = 1.0;
        return;
    }
    if (!isfinite(*sc)) return;
    if (*sc == 0.0) {
        *sc = ax;
        *ss = 1.0;
    } else if (ax > *sc) {
        double r = *sc / ax;
        *ss = 1.0 + (*ss) * (r * r);
        *sc = ax;
    } else {
        double r = ax / (*sc);
        *ss += r * r;
    }
}

static inline void ssq_merge_d(double *sc, double *ss, double b_sc, double b_ss)
{
    if (b_sc == 0.0) return;
    if (!isfinite(b_sc) || !isfinite(b_ss)) {
        *sc = b_sc;
        *ss = b_ss;
        return;
    }
    if (!isfinite(*sc)) return;
    if (*sc == 0.0) {
        *sc = b_sc;
        *ss = b_ss;
    } else if (b_sc >= *sc) {
        double r = (*sc) / b_sc;
        *ss = b_ss + (*ss) * (r * r);
        *sc = b_sc;
    } else {
        double r = b_sc / (*sc);
        *ss += b_ss * (r * r);
    }
}

static inline double ssq_rms_d(double sc, double ss, size_t n)
{
    if (n == 0u || sc == 0.0 || !isfinite(sc) || !isfinite(ss)) return 0.0;
    return sc * sqrt(ss / (double)n);
}

// Vectorized finiteness check via NEON (guards all float arrays before vminq/vmaxq).
static inline int neon_all_finite_f32(float32x4_t v)
{
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bits = vreinterpretq_u32_f32(v);
    uint32x4_t inf_nan = vceqq_u32(vandq_u32(bits, exp_mask), exp_mask);
    return vmaxvq_u32(inf_nan) == 0u;
}

static int ac_all_finite_f32(const float *a, size_t n)
{
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        if (!neon_all_finite_f32(vld1q_f32(a + i))) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

// Bit-identical Philox4x32-10 PRNG (matches MSL shader bit for bit).
static inline void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                 uint32_t c3, uint32_t k0, uint32_t k1,
                                 uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;
    for (uint32_t r = 0u; r < 10u; r++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)p1;
        uint32_t nc0 = hi1 ^ c1 ^ k0;
        uint32_t nc1 = lo1;
        uint32_t nc2 = hi0 ^ c3 ^ k1;
        uint32_t nc3 = lo0;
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

// Centered Irwin-Hall(4) sample with mean 0 and variance 1 (exact dyadic FP32,
// bit-identical across CPU and GPU).
static inline float philox_gauss_f32(uint32_t mic, uint32_t sample_idx,
                                     uint64_t seed)
{
    uint32_t r[4];
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    uint32_t k1 = (uint32_t)(seed >> 32) ^ 0x9E3779B9u;
    philox4x32_10(sample_idx, mic, 0xA5A55A5Au, 0x13579BDFu, k0, k1, r);
    const float sc = 1.0f / 16777216.0f;
    float u0 = (float)(r[0] >> 8) * sc - 0.5f;
    float u1 = (float)(r[1] >> 8) * sc - 0.5f;
    float u2 = (float)(r[2] >> 8) * sc - 0.5f;
    float u3 = (float)(r[3] >> 8) * sc - 0.5f;
    return ((u0 + u1) + (u2 + u3)) * 1.7320508075688772f;
}

// ---------------------------------------------------------------------------
// 1D Radix-2/4 Cooley-Tukey C2C FFT, R2C/C2R & Exact DST-II / DST-III
// ---------------------------------------------------------------------------

// Precomputed twiddles for fast repeated 1D C2C FFTs of fixed power-of-2 size.
typedef struct ac_fft_plan {
    uint32_t n;
    uint32_t *bitrev;
    float *tw_re;
    float *tw_im;
    float *dst_c;
    float *dst_s;
} ac_fft_plan;

static int ac_fft_plan_init(ac_fft_plan *pl, uint32_t n)
{
    memset(pl, 0, sizeof *pl);
    pl->n = n;
    pl->bitrev = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    pl->tw_re = (float *)malloc((size_t)n * sizeof(float));
    pl->tw_im = (float *)malloc((size_t)n * sizeof(float));
    pl->dst_c = (float *)malloc((size_t)n * sizeof(float));
    pl->dst_s = (float *)malloc((size_t)n * sizeof(float));
    if (pl->bitrev == NULL || pl->tw_re == NULL || pl->tw_im == NULL ||
        pl->dst_c == NULL || pl->dst_s == NULL) {
        free(pl->bitrev);
        free(pl->tw_re);
        free(pl->tw_im);
        free(pl->dst_c);
        free(pl->dst_s);
        memset(pl, 0, sizeof *pl);
        return 0;
    }
    uint32_t lg = 0u;
    while ((1u << lg) < n) lg++;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t r = 0u, v = i;
        for (uint32_t b = 0u; b < lg; b++) {
            r = (r << 1u) | (v & 1u);
            v >>= 1u;
        }
        pl->bitrev[i] = r;
    }
    // Store twiddles per stage: stage len has half = len/2 entries at offset half
    pl->tw_re[0] = 1.0f;
    pl->tw_im[0] = 0.0f;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        for (uint32_t k = 0u; k < half; k++) {
            double a = -AC_TWO_PI * (double)k / (double)len;
            pl->tw_re[half + k] = (float)cos(a);
            pl->tw_im[half + k] = (float)sin(a);
        }
    }
    // DST-II / DST-III quarter-shift twiddles exp(-i * pi * m / (2 * n))
    for (uint32_t m = 0u; m < n; m++) {
        double a = AC_PI * (double)m / (2.0 * (double)n);
        pl->dst_c[m] = (float)cos(a);
        pl->dst_s[m] = (float)sin(a);
    }
    return 1;
}

static void ac_fft_plan_free(ac_fft_plan *pl)
{
    free(pl->bitrev);
    free(pl->tw_re);
    free(pl->tw_im);
    free(pl->dst_c);
    free(pl->dst_s);
    memset(pl, 0, sizeof *pl);
}

static void fft_exec_plan(const ac_fft_plan *pl, float *re, float *im,
                          int inverse)
{
    const uint32_t n = pl->n;
    const uint32_t *br = pl->bitrev;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t j = br[i];
        if (i < j) {
            float tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            float ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
    }
    // len == 2
    for (uint32_t i = 0u; i < n; i += 2u) {
        float ur = re[i], ui = im[i], vr = re[i + 1u], vi = im[i + 1u];
        re[i] = ur + vr;
        im[i] = ui + vi;
        re[i + 1u] = ur - vr;
        im[i + 1u] = ui - vi;
    }
    // len == 4
    if (n >= 4u) {
        for (uint32_t i = 0u; i < n; i += 4u) {
            float ur0 = re[i], ui0 = im[i], vr0 = re[i + 2u], vi0 = im[i + 2u];
            float ur1 = re[i + 1u], ui1 = im[i + 1u];
            float vr1 = re[i + 3u], vi1 = im[i + 3u];
            float tr1 = inverse ? -vi1 : vi1;
            float ti1 = inverse ? vr1 : -vr1;
            re[i] = ur0 + vr0;
            im[i] = ui0 + vi0;
            re[i + 2u] = ur0 - vr0;
            im[i + 2u] = ui0 - vi0;
            re[i + 1u] = ur1 + tr1;
            im[i + 1u] = ui1 + ti1;
            re[i + 3u] = ur1 - tr1;
            im[i + 3u] = ui1 - ti1;
        }
    }
    // len >= 8 vectorized with NEON
    const float32x4_t vsgn = vdupq_n_f32(inverse ? -1.0f : 1.0f);
    for (uint32_t len = 8u; len <= n; len <<= 1u) {
        const uint32_t half = len >> 1u;
        const float *twr = pl->tw_re + half;
        const float *twi = pl->tw_im + half;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < half; k += 4u) {
                float32x4_t wr = vld1q_f32(twr + k);
                float32x4_t wi = vmulq_f32(vld1q_f32(twi + k), vsgn);
                float32x4_t ur = vld1q_f32(re + i + k);
                float32x4_t ui = vld1q_f32(im + i + k);
                float32x4_t vr = vld1q_f32(re + i + k + half);
                float32x4_t vi = vld1q_f32(im + i + k + half);
                float32x4_t tr = vfmsq_f32(vmulq_f32(vr, wr), vi, wi);
                float32x4_t ti = vfmaq_f32(vmulq_f32(vr, wi), vi, wr);
                vst1q_f32(re + i + k, vaddq_f32(ur, tr));
                vst1q_f32(im + i + k, vaddq_f32(ui, ti));
                vst1q_f32(re + i + k + half, vsubq_f32(ur, tr));
                vst1q_f32(im + i + k + half, vsubq_f32(ui, ti));
            }
        }
    }
    if (inverse) {
        const float inv_n = 1.0f / (float)n;
        const float32x4_t vinv = vdupq_n_f32(inv_n);
        for (uint32_t i = 0u; i < n; i += 4u) {
            vst1q_f32(re + i, vmulq_f32(vld1q_f32(re + i), vinv));
            vst1q_f32(im + i, vmulq_f32(vld1q_f32(im + i), vinv));
        }
    }
}

// Forward complex DST-II via single length-N complex FFT (Makhoul 1980).
// Input: psi_r[0..N-1], psi_i[0..N-1]. Output: S_r[0..N-1], S_i[0..N-1]
// where index m in [0..N-1] stores DST mode (m + 1) (wavenumber k_z = pi*(m+1)/(N*dz)).
static void dst2_complex_f32(const ac_fft_plan *pl, const float *psi_r,
                             const float *psi_i, float *out_r, float *out_i,
                             float *tmp_r, float *tmp_i)
{
    const uint32_t n = pl->n, half = n >> 1u;
    for (uint32_t k = 0u; k < half; k++) {
        tmp_r[k] = psi_r[2u * k];
        tmp_i[k] = psi_i[2u * k];
        tmp_r[n - 1u - k] = -psi_r[2u * k + 1u];
        tmp_i[n - 1u - k] = -psi_i[2u * k + 1u];
    }
    fft_exec_plan(pl, tmp_r, tmp_i, 0);
    // Mode m = N (stored at index n - 1): U[0]
    out_r[n - 1u] = tmp_r[0];
    out_i[n - 1u] = tmp_i[0];
    for (uint32_t m = 1u; m < n; m++) {
        uint32_t nm = n - m;
        float ur_re = 0.5f * (tmp_r[m] + tmp_r[nm]);
        float ur_im = 0.5f * (tmp_i[m] - tmp_i[nm]);
        float ui_re = 0.5f * (tmp_i[m] + tmp_i[nm]);
        float ui_im = 0.5f * (tmp_r[nm] - tmp_r[m]);
        float c = pl->dst_c[m], s = pl->dst_s[m];
        // -Im(exp(-i*a) * (a + i*b)) = a*sin(a) - b*cos(a)
        out_r[m - 1u] = ur_re * s - ur_im * c;
        out_i[m - 1u] = ui_re * s - ui_im * c;
    }
}

// Inverse complex DST-III (exact inverse of dst2_complex_f32, with 2/N scaling).
// Input: S_r[0..N-1], S_i[0..N-1] where index m-1 holds mode m (m = 1..N).
static void dst3_complex_f32(const ac_fft_plan *pl, const float *in_r,
                             const float *in_i, float *psi_r, float *psi_i,
                             float *tmp_r, float *tmp_i)
{
    const uint32_t n = pl->n, half = n >> 1u;
    // Z_r[0] = S_r[N], Z_i[0] = S_i[N], packed as Z = Z_r + i * Z_i
    tmp_r[0] = in_r[n - 1u];
    tmp_i[0] = in_i[n - 1u];
    for (uint32_t m = 1u; m < n; m++) {
        float sr_m = in_r[m - 1u], sr_nm = in_r[n - m - 1u];
        float si_m = in_i[m - 1u], si_nm = in_i[n - m - 1u];
        float c = pl->dst_c[m], s = pl->dst_s[m];
        // Z_c[m] = (c + i*s) * (S_c[N-m] - i*S_c[m])
        float zr_re = c * sr_nm + s * sr_m;
        float zr_im = s * sr_nm - c * sr_m;
        float zi_re = c * si_nm + s * si_m;
        float zi_im = s * si_nm - c * si_m;
        // Pack Z = Z_r + i * Z_i
        tmp_r[m] = zr_re - zi_im;
        tmp_i[m] = zr_im + zi_re;
    }
    fft_exec_plan(pl, tmp_r, tmp_i, 1);
    for (uint32_t k = 0u; k < half; k++) {
        psi_r[2u * k] = tmp_r[k];
        psi_i[2u * k] = tmp_i[k];
        psi_r[2u * k + 1u] = -tmp_r[n - 1u - k];
        psi_i[2u * k + 1u] = -tmp_i[n - 1u - k];
    }
}

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_acoustics_kwave_params bm_acoustics_kwave_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dx,
    float dt, float c_ref)
{
    bm_acoustics_kwave_params p;
    memset(&p, 0, sizeof p);
    p.batch = 1u;
    p.nx = nx;
    p.ny = ny;
    p.nz = nz == 0u ? 1u : nz;
    p.n_steps = n_steps;
    p.dx = dx;
    p.dy = dx;
    p.dz = dx;
    p.dt = dt;
    p.c_ref = c_ref;
    p.pml_alpha = 2.0f;
    p.alpha_coeff = 0.0f;
    p.alpha_power = 2.0f;
    return p;
}

bm_acoustics_ultrasound_bf_params bm_acoustics_ultrasound_bf_params_default(
    uint32_t batch, uint32_t nx_img, uint32_t nz_img, uint32_t n_elements,
    uint32_t n_samples, float c0, float fs)
{
    bm_acoustics_ultrasound_bf_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.nx_img = nx_img;
    p.nz_img = nz_img;
    p.n_elements = n_elements;
    p.n_samples = n_samples;
    p.tx_mode = BM_ACOUSTICS_TX_PLANE_WAVE;
    p.interp_mode = BM_ACOUSTICS_INTERP_LINEAR;
    p.use_cf = 1u;
    p.c0 = c0;
    p.fs = fs;
    p.f_number = 1.5f;
    p.dynamic_range_db = 60.0f;
    p.ref_amp = 1.0f;
    return p;
}

bm_acoustics_room_rir_params bm_acoustics_room_rir_params_default(
    uint32_t n_mics, uint32_t ism_order, uint32_t n_samples, float lx, float ly,
    float lz, float fs)
{
    bm_acoustics_room_rir_params p;
    memset(&p, 0, sizeof p);
    p.n_mics = n_mics;
    p.ism_order = ism_order;
    p.n_samples = n_samples;
    p.sinc_half_width = 8u;
    p.room_dims[0] = lx;
    p.room_dims[1] = ly;
    p.room_dims[2] = lz;
    for (int i = 0; i < 6; i++) p.wall_alpha[i] = 0.25f;
    p.src_pos[0] = 0.5f * lx;
    p.src_pos[1] = 0.5f * ly;
    p.src_pos[2] = 0.5f * lz;
    p.c0 = 343.0f;
    p.fs = fs;
    p.late_tail_gain = 1.0f;
    p.seed = 0x5179AC00571C5ull;
    return p;
}

bm_acoustics_ambisonics_params bm_acoustics_ambisonics_params_default(
    uint32_t batch, uint32_t n_samples, uint32_t n_sources, uint32_t order,
    uint32_t n_speakers)
{
    bm_acoustics_ambisonics_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_samples = n_samples;
    p.n_sources = n_sources;
    p.order = order;
    p.n_speakers = n_speakers;
    p.sh_norm = BM_ACOUSTICS_SH_SN3D;
    return p;
}

bm_acoustics_underwater_pe_params bm_acoustics_underwater_pe_params_default(
    uint32_t nz, uint32_t n_ranges, uint32_t n_freqs, float dz, float dr,
    float c_ref)
{
    bm_acoustics_underwater_pe_params p;
    memset(&p, 0, sizeof p);
    p.nz = nz;
    p.n_ranges = n_ranges;
    p.n_freqs = n_freqs;
    p.c_is_2d = 0u;
    p.prop_mode = BM_ACOUSTICS_PE_THOMSON_CHAPMAN;
    p.dz = dz;
    p.dr = dr;
    p.r0 = dr;
    p.c_ref = c_ref;
    p.sponge_cells = nz >= 32u ? (nz >> 3u) : 0u;
    p.sponge_alpha = 0.05f;
    return p;
}

bm_acoustics_ray_trace_params bm_acoustics_ray_trace_params_default(
    uint32_t n_rays, uint32_t n_steps, uint32_t n_z, uint32_t dim, float dz,
    float ds)
{
    bm_acoustics_ray_trace_params p;
    memset(&p, 0, sizeof p);
    p.n_rays = n_rays;
    p.n_steps = n_steps;
    p.n_z = n_z;
    p.dim = dim;
    p.dz = dz;
    p.ds = ds;
    p.refl_surf = 1.0f;
    p.refl_bot = 0.8f;
    p.vol_atten = 0.0f;
    p.q_min = 1e-3f;
    return p;
}

bm_status bm_acoustics_kwave_params_check(const bm_acoustics_kwave_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_ACOUSTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->dz) ||
        !isfinite(p->dt) || !isfinite(p->c_ref) || !isfinite(p->pml_alpha) ||
        !isfinite(p->alpha_coeff) || !isfinite(p->alpha_power)) {
        return BM_ERR_NONFINITE;
    }
    if (p->batch == 0u || p->n_steps == 0u || p->n_steps > 100000u) {
        return BM_ERR_RANGE;
    }
    if (!is_pow2_u32(p->nx) || p->nx < 8u || p->nx > BM_ACOUSTICS_MAX_KWAVE_2D ||
        !is_pow2_u32(p->ny) || p->ny < 8u || p->ny > BM_ACOUSTICS_MAX_KWAVE_2D) {
        return BM_ERR_RANGE;
    }
    if (p->nz != 1u &&
        (!is_pow2_u32(p->nz) || p->nz < 4u ||
         p->nz > BM_ACOUSTICS_MAX_KWAVE_3D_Z)) {
        return BM_ERR_RANGE;
    }
    if (p->dx <= 0.0f || p->dy <= 0.0f || p->dz <= 0.0f || p->dt <= 0.0f ||
        p->c_ref <= 0.0f || p->pml_alpha < 0.0f || p->alpha_coeff < 0.0f ||
        p->alpha_power < 1.0f || p->alpha_power > 2.0f) {
        return BM_ERR_RANGE;
    }
    if (!isfinite((float)(AC_TWO_PI / ((double)p->nx * (double)p->dx))) ||
        !isfinite((float)(AC_TWO_PI / ((double)p->ny * (double)p->dy))) ||
        (p->nz > 1u &&
         !isfinite((float)(AC_TWO_PI / ((double)p->nz * (double)p->dz))))) {
        return BM_ERR_RANGE;
    }
    uint32_t min_d = p->nx < p->ny ? p->nx : p->ny;
    if (p->nz > 1u && p->nz < min_d) min_d = p->nz;
    if (p->pml_size > (min_d >> 1u)) return BM_ERR_RANGE;
    uint64_t n = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    if (n > (uint64_t)UINT32_MAX / 16u) return BM_ERR_RANGE;
    if ((uint64_t)p->batch * n * 4ull > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (p->n_sources > 0u) {
        uint64_t sbytes = (uint64_t)p->batch * (uint64_t)p->n_sources *
                          (uint64_t)p->n_steps * 4ull;
        if (sbytes > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
    }
    if (p->n_sensors > 0u) {
        uint64_t obytes = (uint64_t)p->batch * (uint64_t)p->n_sensors *
                          (uint64_t)p->n_steps * 4ull;
        if (obytes > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
    }
    if ((uint64_t)p->batch * n * 32ull > AC_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_acoustics_ultrasound_bf_params_check(
    const bm_acoustics_ultrasound_bf_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_ACOUSTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->c0) || !isfinite(p->fs) || !isfinite(p->t0) ||
        !isfinite(p->tx_angle) || !isfinite(p->tx_x) || !isfinite(p->tx_z) ||
        !isfinite(p->f_number) || !isfinite(p->dynamic_range_db) ||
        !isfinite(p->ref_amp)) {
        return BM_ERR_NONFINITE;
    }
    if (p->batch == 0u || p->nx_img == 0u || p->nz_img == 0u ||
        p->nz_img > BM_ACOUSTICS_MAX_BF_NZ || p->n_elements == 0u ||
        p->n_elements > BM_ACOUSTICS_MAX_BF_ELEMS || p->n_samples < 2u ||
        (p->tx_mode != BM_ACOUSTICS_TX_PLANE_WAVE &&
         p->tx_mode != BM_ACOUSTICS_TX_SYNTHETIC_APERTURE) ||
        (p->interp_mode != BM_ACOUSTICS_INTERP_LINEAR &&
         p->interp_mode != BM_ACOUSTICS_INTERP_CUBIC) ||
        p->use_cf > 1u) {
        return BM_ERR_RANGE;
    }
    if (p->c0 <= 0.0f || p->fs <= 0.0f || p->f_number < 0.0f ||
        p->dynamic_range_db <= 0.0f || p->ref_amp <= 0.0f ||
        !isfinite(p->fs / p->c0) || !isfinite(p->t0 * p->fs)) {
        return BM_ERR_RANGE;
    }
    uint64_t npix = (uint64_t)p->nx_img * (uint64_t)p->nz_img;
    uint64_t rf_b = (uint64_t)p->batch * (uint64_t)p->n_elements *
                    (uint64_t)p->n_samples * 4ull;
    uint64_t img_b = (uint64_t)p->batch * npix * 4ull;
    if (npix > (uint64_t)UINT32_MAX / 4u || rf_b > (uint64_t)UINT32_MAX ||
        img_b > (uint64_t)UINT32_MAX || rf_b + 4ull * img_b > AC_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_acoustics_room_rir_params_check(
    const bm_acoustics_room_rir_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_ACOUSTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    for (int i = 0; i < 3; i++) {
        if (!isfinite(p->room_dims[i]) || !isfinite(p->src_pos[i])) {
            return BM_ERR_NONFINITE;
        }
    }
    for (int i = 0; i < 6; i++) {
        if (!isfinite(p->wall_alpha[i])) return BM_ERR_NONFINITE;
    }
    if (!isfinite(p->c0) || !isfinite(p->fs) || !isfinite(p->late_tail_gain)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n_mics == 0u || p->ism_order > BM_ACOUSTICS_MAX_ISM_ORDER ||
        p->n_samples < 16u || p->sinc_half_width == 0u ||
        p->sinc_half_width > BM_ACOUSTICS_MAX_SINC_HALF) {
        return BM_ERR_RANGE;
    }
    for (int i = 0; i < 3; i++) {
        if (p->room_dims[i] <= 0.0f) return BM_ERR_RANGE;
        if (p->src_pos[i] < 0.0f || p->src_pos[i] > p->room_dims[i]) {
            return BM_ERR_RANGE;
        }
    }
    for (int i = 0; i < 6; i++) {
        if (p->wall_alpha[i] < 0.0f || p->wall_alpha[i] > 1.0f) {
            return BM_ERR_RANGE;
        }
    }
    if (p->c0 <= 0.0f || p->fs <= 0.0f || p->late_tail_gain < 0.0f ||
        !isfinite(p->fs / p->c0)) {
        return BM_ERR_RANGE;
    }
    for (int i = 0; i < 3; i++) {
        if (!isfinite((float)p->ism_order * p->room_dims[i])) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t rir_b = (uint64_t)p->n_mics * (uint64_t)p->n_samples * 4ull;
    if (rir_b > (uint64_t)UINT32_MAX || 2ull * rir_b > AC_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_acoustics_ambisonics_params_check(
    const bm_acoustics_ambisonics_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_ACOUSTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->n_samples == 0u || p->n_sources == 0u ||
        p->n_sources > BM_ACOUSTICS_MAX_HOA_SRCS ||
        p->order > BM_ACOUSTICS_MAX_HOA_ORDER ||
        (p->sh_norm != BM_ACOUSTICS_SH_SN3D &&
         p->sh_norm != BM_ACOUSTICS_SH_ORTHO)) {
        return BM_ERR_RANGE;
    }
    uint64_t C = (uint64_t)(p->order + 1u) * (uint64_t)(p->order + 1u);
    uint64_t src_b = (uint64_t)p->batch * (uint64_t)p->n_sources *
                     (uint64_t)p->n_samples * 4ull;
    uint64_t hoa_b = (uint64_t)p->batch * C * (uint64_t)p->n_samples * 4ull;
    uint64_t spk_b = (uint64_t)p->batch * (uint64_t)p->n_speakers *
                     (uint64_t)p->n_samples * 4ull;
    if (src_b > (uint64_t)UINT32_MAX || hoa_b > (uint64_t)UINT32_MAX ||
        spk_b > (uint64_t)UINT32_MAX ||
        src_b + hoa_b + spk_b > AC_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_acoustics_underwater_pe_params_check(
    const bm_acoustics_underwater_pe_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_ACOUSTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dz) || !isfinite(p->dr) || !isfinite(p->r0) ||
        !isfinite(p->c_ref) || !isfinite(p->sponge_alpha)) {
        return BM_ERR_NONFINITE;
    }
    if (!is_pow2_u32(p->nz) || p->nz < 16u || p->nz > BM_ACOUSTICS_MAX_PE_NZ ||
        p->n_ranges == 0u || p->n_ranges > 65536u || p->n_freqs == 0u ||
        p->n_freqs > 1024u || p->c_is_2d > 1u ||
        (p->prop_mode != BM_ACOUSTICS_PE_TAPPERT &&
         p->prop_mode != BM_ACOUSTICS_PE_THOMSON_CHAPMAN) ||
        p->sponge_cells >= p->nz) {
        return BM_ERR_RANGE;
    }
    if (p->dz <= 0.0f || p->dr <= 0.0f || p->r0 <= 0.0f || p->c_ref <= 0.0f ||
        p->sponge_alpha < 0.0f ||
        !isfinite(p->r0 + (float)p->n_ranges * p->dr) ||
        !isfinite((float)(AC_PI / ((double)p->nz * (double)p->dz)))) {
        return BM_ERR_RANGE;
    }
    uint64_t tl_b = (uint64_t)p->n_freqs * (uint64_t)p->n_ranges *
                    (uint64_t)p->nz * 4ull;
    uint64_t cp_b = (p->c_is_2d ? (uint64_t)p->n_ranges : 1ull) *
                    (uint64_t)p->nz * 4ull;
    if (tl_b > (uint64_t)UINT32_MAX || cp_b > (uint64_t)UINT32_MAX ||
        tl_b + cp_b > AC_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_acoustics_ray_trace_params_check(
    const bm_acoustics_ray_trace_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_ACOUSTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dz) || !isfinite(p->ds) || !isfinite(p->refl_surf) ||
        !isfinite(p->refl_bot) || !isfinite(p->vol_atten) ||
        !isfinite(p->q_min)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n_rays == 0u || p->n_steps == 0u || p->n_steps > 65536u ||
        p->n_z < 2u || p->n_z > BM_ACOUSTICS_MAX_RAY_NZ ||
        (p->dim != 2u && p->dim != 3u)) {
        return BM_ERR_RANGE;
    }
    if (p->dz <= 0.0f || p->ds <= 0.0f || p->refl_surf <= 0.0f ||
        p->refl_surf > 1.0f || p->refl_bot <= 0.0f || p->refl_bot > 1.0f ||
        p->vol_atten < 0.0f || p->q_min <= 0.0f ||
        !isfinite((float)(p->n_z - 1u) * p->dz) ||
        !isfinite((float)p->n_steps * p->ds)) {
        return BM_ERR_RANGE;
    }
    uint64_t end_b = (uint64_t)p->n_rays * 32ull;
    uint64_t init_b = (uint64_t)p->n_rays * 20ull;
    if (end_b > (uint64_t)UINT32_MAX || init_b > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 1: 2D/3D k-Space Pseudospectral Nonlinear Westervelt Ultrasound
// ===========================================================================

static void kwave_build_pml(uint32_t n, uint32_t pml_sz, float pml_alpha,
                            float c_ref, float dx, float dt, float *pml_rho,
                            float *pml_u)
{
    for (uint32_t i = 0u; i < n; i++) {
        pml_rho[i] = 1.0f;
        pml_u[i] = 1.0f;
    }
    if (pml_sz == 0u || pml_alpha <= 0.0f) return;
    const double base = (double)pml_alpha * ((double)c_ref / (double)dx);
    const double inv_p = 1.0 / (double)pml_sz;
    for (uint32_t i = 0u; i < pml_sz; i++) {
        double d_r = ((double)pml_sz - (double)i) * inv_p;
        double s_r = base * d_r * d_r * d_r * d_r;
        float e_r = (float)exp(-0.5 * s_r * (double)dt);
        pml_rho[i] = e_r;
        pml_rho[n - 1u - i] = e_r;

        double d_u_lo = ((double)pml_sz - ((double)i + 0.5)) * inv_p;
        if (d_u_lo < 0.0) d_u_lo = 0.0;
        double s_u_lo = base * d_u_lo * d_u_lo * d_u_lo * d_u_lo;
        pml_u[i] = (float)exp(-0.5 * s_u_lo * (double)dt);

        // Upper staggered grid point n-1-i + 0.5 has distance i + 0.5 from upper edge
        double d_u_hi = ((double)pml_sz - ((double)i + 0.5)) * inv_p;
        if (d_u_hi < 0.0) d_u_hi = 0.0;
        double s_u_hi = base * d_u_hi * d_u_hi * d_u_hi * d_u_hi;
        if (n - 1u - i < n) pml_u[n - 1u - i] = (float)exp(-0.5 * s_u_hi * (double)dt);
    }
}

static void kwave_r2c_row(const ac_fft_plan *px, const float *in, float *out_re,
                          float *out_im, float *wr, float *wi)
{
    const uint32_t nx = px->n;
    for (uint32_t x = 0u; x < nx; x++) {
        wr[x] = in[x];
        wi[x] = 0.0f;
    }
    fft_exec_plan(px, wr, wi, 0);
    const uint32_t nxh = (nx >> 1u) + 1u;
    memcpy(out_re, wr, (size_t)nxh * sizeof(float));
    memcpy(out_im, wi, (size_t)nxh * sizeof(float));
}

static void kwave_c2r_row(const ac_fft_plan *px, const float *in_re,
                          const float *in_im, float *out, float *wr, float *wi)
{
    const uint32_t nx = px->n, half = nx >> 1u;
    wr[0] = in_re[0];
    wi[0] = 0.0f;
    wr[half] = in_re[half];
    wi[half] = 0.0f;
    for (uint32_t k = 1u; k < half; k++) {
        wr[k] = in_re[k];
        wi[k] = in_im[k];
        wr[nx - k] = in_re[k];
        wi[nx - k] = -in_im[k];
    }
    fft_exec_plan(px, wr, wi, 1);
    memcpy(out, wr, (size_t)nx * sizeof(float));
}

static void kwave_fft3d_r2c(const ac_fft_plan *px, const ac_fft_plan *py,
                            const ac_fft_plan *pz, uint32_t nx, uint32_t ny,
                            uint32_t nz, const float *in, float *spec_re,
                            float *spec_im, float *tmp_r, float *tmp_i)
{
    const uint32_t nxh = (nx >> 1u) + 1u;
    // 1. Rows along x
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            size_t r_off = ((size_t)z * ny + y) * nx;
            size_t c_off = ((size_t)z * ny + y) * nxh;
            kwave_r2c_row(px, in + r_off, spec_re + c_off, spec_im + c_off,
                          tmp_r, tmp_i);
        }
    }
    // 2. Columns along y
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t x = 0u; x < nxh; x++) {
            for (uint32_t y = 0u; y < ny; y++) {
                size_t idx = ((size_t)z * ny + y) * nxh + x;
                tmp_r[y] = spec_re[idx];
                tmp_i[y] = spec_im[idx];
            }
            fft_exec_plan(py, tmp_r, tmp_i, 0);
            for (uint32_t y = 0u; y < ny; y++) {
                size_t idx = ((size_t)z * ny + y) * nxh + x;
                spec_re[idx] = tmp_r[y];
                spec_im[idx] = tmp_i[y];
            }
        }
    }
    // 3. Pencils along z (3D only)
    if (nz > 1u && pz != NULL) {
        const size_t slice = (size_t)ny * nxh;
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nxh; x++) {
                size_t yx = (size_t)y * nxh + x;
                for (uint32_t z = 0u; z < nz; z++) {
                    tmp_r[z] = spec_re[(size_t)z * slice + yx];
                    tmp_i[z] = spec_im[(size_t)z * slice + yx];
                }
                fft_exec_plan(pz, tmp_r, tmp_i, 0);
                for (uint32_t z = 0u; z < nz; z++) {
                    spec_re[(size_t)z * slice + yx] = tmp_r[z];
                    spec_im[(size_t)z * slice + yx] = tmp_i[z];
                }
            }
        }
    }
}

static void kwave_ifft3d_c2r(const ac_fft_plan *px, const ac_fft_plan *py,
                             const ac_fft_plan *pz, uint32_t nx, uint32_t ny,
                             uint32_t nz, float *spec_re, float *spec_im,
                             float *out, float *tmp_r, float *tmp_i)
{
    const uint32_t nxh = (nx >> 1u) + 1u;
    if (nz > 1u && pz != NULL) {
        const size_t slice = (size_t)ny * nxh;
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nxh; x++) {
                size_t yx = (size_t)y * nxh + x;
                for (uint32_t z = 0u; z < nz; z++) {
                    tmp_r[z] = spec_re[(size_t)z * slice + yx];
                    tmp_i[z] = spec_im[(size_t)z * slice + yx];
                }
                fft_exec_plan(pz, tmp_r, tmp_i, 1);
                for (uint32_t z = 0u; z < nz; z++) {
                    spec_re[(size_t)z * slice + yx] = tmp_r[z];
                    spec_im[(size_t)z * slice + yx] = tmp_i[z];
                }
            }
        }
    }
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t x = 0u; x < nxh; x++) {
            for (uint32_t y = 0u; y < ny; y++) {
                size_t idx = ((size_t)z * ny + y) * nxh + x;
                tmp_r[y] = spec_re[idx];
                tmp_i[y] = spec_im[idx];
            }
            fft_exec_plan(py, tmp_r, tmp_i, 1);
            for (uint32_t y = 0u; y < ny; y++) {
                size_t idx = ((size_t)z * ny + y) * nxh + x;
                spec_re[idx] = tmp_r[y];
                spec_im[idx] = tmp_i[y];
            }
        }
    }
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            size_t r_off = ((size_t)z * ny + y) * nx;
            size_t c_off = ((size_t)z * ny + y) * nxh;
            kwave_c2r_row(px, spec_re + c_off, spec_im + c_off, out + r_off,
                          tmp_r, tmp_i);
        }
    }
}

typedef struct kwave_batch_ctx {
    const float *p_init, *u_init, *c0, *rho0, *bon_a, *src_signal;
    const uint32_t *src_indices, *sensor_indices;
    float *p_out, *p_max_out, *sensor_out;
    const bm_acoustics_kwave_params *params;
    const ac_fft_plan *px, *py, *pz;
    const float *kx, *ky, *kz, *pml_rx, *pml_ux, *pml_ry, *pml_uy, *pml_rz,
        *pml_uz;
    uint32_t b0, b1, parts;
    _Atomic uint32_t status_flags;
    double part_tot[BM_SME_MAX_THREADS];
    double part_aux[BM_SME_MAX_THREADS];
    double part_sc[BM_SME_MAX_THREADS];
    double part_ss[BM_SME_MAX_THREADS];
    double part_pk[BM_SME_MAX_THREADS];
    int want_stats;
} kwave_batch_ctx;

static void kwave_worker(void *vctx, uint32_t tid)
{
    kwave_batch_ctx *c = (kwave_batch_ctx *)vctx;
    const bm_acoustics_kwave_params *p = c->params;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const uint32_t nxh = (nx >> 1u) + 1u;
    const uint32_t is3d = (nz > 1u) ? 1u : 0u;
    const uint32_t nd = is3d ? 3u : 2u;
    const size_t N = (size_t)nx * ny * nz;
    const size_t Nc = (size_t)nxh * ny * nz;
    const uint32_t nb = c->b1 - c->b0;
    const uint32_t b_lo = c->b0 + (uint32_t)((uint64_t)nb * tid / c->parts);
    const uint32_t b_hi =
        c->b0 + (uint32_t)((uint64_t)nb * (tid + 1u) / c->parts);
    if (b_lo >= b_hi) return;

    uint32_t max_axis = nx > ny ? nx : ny;
    if (nz > max_axis) max_axis = nz;
    const int do_frac_abs =
        (p->alpha_coeff > 0.0f && fabsf(p->alpha_power - 2.0f) > 1e-6f);

    // Allocate per-thread workspace
    const size_t nf_real = (size_t)(2u * nd + 3u + (do_frac_abs ? 1u : 0u)) * N;
    const size_t nf_spec = (size_t)(4u + (do_frac_abs ? 2u : 0u)) * Nc;
    const size_t nf_tmp = (size_t)(2u * max_axis);
    int slot = -1;
    float *ws = (float *)ac_scratch_alloc(
        (nf_real + nf_spec + nf_tmp) * sizeof(float), &slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->status_flags, AC_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }

    float *ptr = ws;
    float *ux = ptr; ptr += N;
    float *uy = ptr; ptr += N;
    float *uz = is3d ? ptr : NULL; if (is3d) ptr += N;
    float *rhox = ptr; ptr += N;
    float *rhoy = ptr; ptr += N;
    float *rhoz = is3d ? ptr : NULL; if (is3d) ptr += N;
    float *pcur = ptr; ptr += N;
    float *dp = ptr; ptr += N;
    float *du_sum = ptr; ptr += N;
    float *d_abs = do_frac_abs ? ptr : NULL; if (do_frac_abs) ptr += N;
    float *sp_re = ptr; ptr += Nc;
    float *sp_im = ptr; ptr += Nc;
    float *wk_re = ptr; ptr += Nc;
    float *wk_im = ptr; ptr += Nc;
    float *ab_re = do_frac_abs ? ptr : NULL; if (do_frac_abs) ptr += Nc;
    float *ab_im = do_frac_abs ? ptr : NULL; if (do_frac_abs) ptr += Nc;
    float *tmp_r = ptr; ptr += max_axis;
    float *tmp_i = ptr;

    const float dt = p->dt, c_ref = p->c_ref;
    const float inv_nd = 1.0f / (float)nd;
    const float dx = p->dx, dy = p->dy, dz = p->dz;
    const float abs_c = p->alpha_coeff, abs_y = p->alpha_power;
    const int do_abs = (abs_c > 0.0f);

    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    for (uint32_t b = b_lo; b < b_hi; b++) {
        if ((atomic_load_explicit(&c->status_flags, memory_order_relaxed) &
             (AC_ST_MEMORY | AC_ST_NONFINITE | AC_ST_RANGE)) != 0u) {
            break;
        }
        const float *pi_b = c->p_init + (size_t)b * N;
        float *po_b = c->p_out + (size_t)b * N;
        float *pm_b = c->p_max_out != NULL ? (c->p_max_out + (size_t)b * N) : NULL;

        // Validate p_init and initialize rho_j, u_j, p_max
        for (size_t i = 0u; i < N; i++) {
            float pv = pi_b[i];
            if (!isfinite(pv)) {
                atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                         memory_order_relaxed);
                goto done_worker;
            }
            pcur[i] = pv;
            float c0v = c->c0[i];
            float r0_each = (pv / c0v) / c0v * inv_nd;
            if (!isfinite(r0_each)) {
                atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                         memory_order_relaxed);
                goto done_worker;
            }
            rhox[i] = r0_each;
            rhoy[i] = r0_each;
            if (is3d) rhoz[i] = r0_each;
            if (pm_b != NULL) pm_b[i] = fabsf(pv);
        }
        if (c->u_init != NULL) {
            const float *ui_b = c->u_init + (size_t)b * nd * N;
            for (size_t i = 0u; i < N; i++) {
                float vx = ui_b[i], vy = ui_b[N + i];
                if (!isfinite(vx) || !isfinite(vy)) {
                    atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                             memory_order_relaxed);
                    goto done_worker;
                }
                ux[i] = vx;
                uy[i] = vy;
                if (is3d) {
                    float vz = ui_b[2u * N + i];
                    if (!isfinite(vz)) {
                        atomic_fetch_or_explicit(
                            &c->status_flags, AC_ST_NONFINITE,
                            memory_order_relaxed);
                        goto done_worker;
                    }
                    uz[i] = vz;
                }
            }
        } else {
            memset(ux, 0, N * sizeof(float));
            memset(uy, 0, N * sizeof(float));
            if (is3d) memset(uz, 0, N * sizeof(float));
        }

        // Time-marching loop
        for (uint32_t step = 0u; step < p->n_steps; step++) {
            // 1. FFT(p) -> sp
            kwave_fft3d_r2c(c->px, c->py, c->pz, nx, ny, nz, pcur, sp_re, sp_im,
                            tmp_r, tmp_i);

            // 2. For each axis j: dp/dx_j = IFFT(D_j+ * sp), update u_j
            for (uint32_t ax = 0u; ax < nd; ax++) {
                const float h_ax = (ax == 0u) ? dx : (ax == 1u ? dy : dz);
                for (uint32_t z = 0u; z < nz; z++) {
                    float kzv = is3d ? c->kz[z] : 0.0f;
                    for (uint32_t y = 0u; y < ny; y++) {
                        float kyv = c->ky[y];
                        size_t row = ((size_t)z * ny + y) * nxh;
                        for (uint32_t x = 0u; x < nxh; x++) {
                            float kxv = c->kx[x];
                            float kmag = sqrtf(kxv * kxv + kyv * kyv + kzv * kzv);
                            float arg = 0.5f * c_ref * kmag * dt;
                            float kap = (arg > 1e-6f) ? (sinf(arg) / arg) : 1.0f;
                            float kj = (ax == 0u) ? kxv : (ax == 1u ? kyv : kzv);
                            float ph = 0.5f * kj * h_ax;
                            // D_j+ = i * kj * kap * (cos(ph) + i * sin(ph))
                            //      = kap * (-kj * sin(ph) + i * kj * cos(ph))
                            float dr = -kj * kap * sinf(ph);
                            float di = kj * kap * cosf(ph);
                            float pr = sp_re[row + x], pi = sp_im[row + x];
                            wk_re[row + x] = pr * dr - pi * di;
                            wk_im[row + x] = pr * di + pi * dr;
                        }
                    }
                }
                kwave_ifft3d_c2r(c->px, c->py, c->pz, nx, ny, nz, wk_re, wk_im,
                                 dp, tmp_r, tmp_i);
                float *u_ax = (ax == 0u) ? ux : (ax == 1u ? uy : uz);
                for (uint32_t z = 0u; z < nz; z++) {
                    float pz_u = is3d ? c->pml_uz[z] : 1.0f;
                    for (uint32_t y = 0u; y < ny; y++) {
                        float py_u = c->pml_uy[y];
                        size_t r0 = ((size_t)z * ny + y) * nx;
                        for (uint32_t x = 0u; x < nx; x++) {
                            float pml =
                                (ax == 0u) ? c->pml_ux[x]
                                           : (ax == 1u ? py_u : pz_u);
                            size_t idx = r0 + x;
                            float un = pml * (pml * u_ax[idx] -
                                              (dt * dp[idx]) / c->rho0[idx]);
                            if (!isfinite(un)) {
                                atomic_fetch_or_explicit(&c->status_flags,
                                                         AC_ST_NONFINITE,
                                                         memory_order_relaxed);
                                goto done_worker;
                            }
                            u_ax[idx] = un;
                        }
                    }
                }
            }

            // 3. For each axis j: du_j/dx_j = IFFT(D_j- * FFT(u_j))
            if (do_abs && !do_frac_abs) memset(du_sum, 0, N * sizeof(float));
            if (do_frac_abs) {
                memset(ab_re, 0, Nc * sizeof(float));
                memset(ab_im, 0, Nc * sizeof(float));
            }
            // Save pre-step total density for nonlinear mass term
            for (size_t i = 0u; i < N; i++) {
                dp[i] = rhox[i] + rhoy[i] + (is3d ? rhoz[i] : 0.0f);
            }
            for (uint32_t ax = 0u; ax < nd; ax++) {
                const float *u_ax = (ax == 0u) ? ux : (ax == 1u ? uy : uz);
                float *r_ax = (ax == 0u) ? rhox : (ax == 1u ? rhoy : rhoz);
                const float h_ax = (ax == 0u) ? dx : (ax == 1u ? dy : dz);
                kwave_fft3d_r2c(c->px, c->py, c->pz, nx, ny, nz, u_ax, sp_re,
                                sp_im, tmp_r, tmp_i);
                for (uint32_t z = 0u; z < nz; z++) {
                    float kzv = is3d ? c->kz[z] : 0.0f;
                    for (uint32_t y = 0u; y < ny; y++) {
                        float kyv = c->ky[y];
                        size_t row = ((size_t)z * ny + y) * nxh;
                        for (uint32_t x = 0u; x < nxh; x++) {
                            float kxv = c->kx[x];
                            float kmag = sqrtf(kxv * kxv + kyv * kyv + kzv * kzv);
                            float arg = 0.5f * c_ref * kmag * dt;
                            float kap = (arg > 1e-6f) ? (sinf(arg) / arg) : 1.0f;
                            float kj = (ax == 0u) ? kxv : (ax == 1u ? kyv : kzv);
                            float ph = 0.5f * kj * h_ax;
                            // D_j- = i * kj * kap * (cos(ph) - i * sin(ph))
                            //      = kap * (+kj * sin(ph) + i * kj * cos(ph))
                            float dr = kj * kap * sinf(ph);
                            float di = kj * kap * cosf(ph);
                            float ur = sp_re[row + x], ui = sp_im[row + x];
                            float vr = ur * dr - ui * di;
                            float vi = ur * di + ui * dr;
                            wk_re[row + x] = vr;
                            wk_im[row + x] = vi;
                            if (do_frac_abs && kmag > 0.0f) {
                                float kpow = powf(kmag, abs_y - 2.0f);
                                ab_re[row + x] += vr * kpow;
                                ab_im[row + x] += vi * kpow;
                            }
                        }
                    }
                }
                kwave_ifft3d_c2r(c->px, c->py, c->pz, nx, ny, nz, wk_re, wk_im,
                                 pcur, tmp_r, tmp_i);
                for (uint32_t z = 0u; z < nz; z++) {
                    float pz_r = is3d ? c->pml_rz[z] : 1.0f;
                    for (uint32_t y = 0u; y < ny; y++) {
                        float py_r = c->pml_ry[y];
                        size_t r0 = ((size_t)z * ny + y) * nx;
                        for (uint32_t x = 0u; x < nx; x++) {
                            float pml =
                                (ax == 0u) ? c->pml_rx[x]
                                           : (ax == 1u ? py_r : pz_r);
                            size_t idx = r0 + x;
                            float div_j = pcur[idx];
                            if (do_abs && !do_frac_abs) du_sum[idx] += div_j;
                            float rho_eff = c->rho0[idx];
                            if (c->bon_a != NULL && c->bon_a[idx] > 0.0f) {
                                rho_eff += 2.0f * dp[idx];
                            }
                            float rn = pml * (pml * r_ax[idx] -
                                              dt * rho_eff * div_j);
                            if (!isfinite(rn)) {
                                atomic_fetch_or_explicit(&c->status_flags,
                                                         AC_ST_NONFINITE,
                                                         memory_order_relaxed);
                                goto done_worker;
                            }
                            r_ax[idx] = rn;
                        }
                    }
                }
            }
            if (do_frac_abs) {
                kwave_ifft3d_c2r(c->px, c->py, c->pz, nx, ny, nz, ab_re, ab_im,
                                 d_abs, tmp_r, tmp_i);
            }

            // 4. Optional additive pressure sources
            if (p->n_sources > 0u) {
                const float *sig_b =
                    c->src_signal +
                    (size_t)b * p->n_sources * p->n_steps;
                for (uint32_t s = 0u; s < p->n_sources; s++) {
                    uint32_t idx = c->src_indices[s];
                    float sv = sig_b[(size_t)s * p->n_steps + step];
                    if (!isfinite(sv)) {
                        atomic_fetch_or_explicit(&c->status_flags,
                                                 AC_ST_NONFINITE,
                                                 memory_order_relaxed);
                        goto done_worker;
                    }
                    float c0v = c->c0[idx];
                    float drho = ((sv / c0v) / c0v) * inv_nd;
                    rhox[idx] += drho;
                    rhoy[idx] += drho;
                    if (is3d) rhoz[idx] += drho;
                }
            }

            // 5. Equation of state: p = c0^2*(rho + (B/2A)*rho^2/rho0) + p_abs
            for (size_t i = 0u; i < N; i++) {
                float rho_tot = rhox[i] + rhoy[i] + (is3d ? rhoz[i] : 0.0f);
                float c0v = c->c0[i];
                float eos = rho_tot;
                if (c->bon_a != NULL && c->bon_a[i] > 0.0f) {
                    eos += 0.5f * c->bon_a[i] * ((rho_tot * rho_tot) / c->rho0[i]);
                }
                float pv = (c0v * c0v) * eos;
                if (do_abs) {
                    float da = do_frac_abs ? d_abs[i] : du_sum[i];
                    float cy = powf(c0v, abs_y + 1.0f);
                    pv -= 2.0f * abs_c * cy * c->rho0[i] * da;
                }
                if (!isfinite(pv)) {
                    atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                             memory_order_relaxed);
                    goto done_worker;
                }
                pcur[i] = pv;
                if (pm_b != NULL) {
                    float ap = fabsf(pv);
                    if (ap > pm_b[i]) pm_b[i] = ap;
                }
            }

            // 6. Optional sensor recording
            if (p->n_sensors > 0u) {
                float *so_b =
                    c->sensor_out + (size_t)b * p->n_sensors * p->n_steps;
                for (uint32_t s = 0u; s < p->n_sensors; s++) {
                    so_b[(size_t)s * p->n_steps + step] =
                        pcur[c->sensor_indices[s]];
                }
            }
        }

        memcpy(po_b, pcur, N * sizeof(float));
        if (c->want_stats) {
            for (size_t i = 0u; i < N; i++) {
                double v = (double)po_b[i];
                l_tot += v * v;
                double av = fabs(v);
                if (av > l_pk) l_pk = av;
                ssq_add_d(&l_sc, &l_ss, v);
            }
            if (pm_b != NULL) {
                for (size_t i = 0u; i < N; i++) {
                    double av = (double)pm_b[i];
                    if (av > l_aux) l_aux = av;
                }
            }
        }
    }

done_worker:
    c->part_tot[tid] = l_tot;
    c->part_aux[tid] = l_aux;
    c->part_sc[tid] = l_sc;
    c->part_ss[tid] = l_ss;
    c->part_pk[tid] = l_pk;
    ac_scratch_free(ws, slot);
}

AC_HIDDEN bm_status bm_acoustics_cpu_kwave_range(
    const float *p_init, const float *u_init, const float *c0,
    const float *rho0, const float *bon_a, const uint32_t *src_indices,
    const float *src_signal, const uint32_t *sensor_indices, float *p_out,
    float *p_max_out, float *sensor_out,
    const bm_acoustics_kwave_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const size_t N = (size_t)nx * ny * nz;
    // Validate medium arrays and indices (NONFINITE > RANGE)
    uint32_t fl = 0u;
    for (size_t i = 0u; i < N; i++) {
        if (!isfinite(c0[i]) || !isfinite(rho0[i])) {
            fl |= AC_ST_NONFINITE;
        } else if (c0[i] <= 0.0f || rho0[i] <= 0.0f) {
            fl |= AC_ST_RANGE;
        }
        if (bon_a != NULL) {
            if (!isfinite(bon_a[i])) fl |= AC_ST_NONFINITE;
            else if (bon_a[i] < 0.0f) fl |= AC_ST_RANGE;
        }
    }
    for (uint32_t s = 0u; s < params->n_sources; s++) {
        if (src_indices[s] >= N) fl |= AC_ST_RANGE;
    }
    for (uint32_t s = 0u; s < params->n_sensors; s++) {
        if (sensor_indices[s] >= N) fl |= AC_ST_RANGE;
    }
    if (fl != 0u) return flags_to_status(fl);

    ac_fft_plan px, py, pz;
    memset(&px, 0, sizeof px);
    memset(&py, 0, sizeof py);
    memset(&pz, 0, sizeof pz);
    if (!ac_fft_plan_init(&px, nx) || !ac_fft_plan_init(&py, ny) ||
        (nz > 1u && !ac_fft_plan_init(&pz, nz))) {
        ac_fft_plan_free(&px);
        ac_fft_plan_free(&py);
        ac_fft_plan_free(&pz);
        return BM_ERR_MEMORY;
    }

    const uint32_t nxh = (nx >> 1u) + 1u;
    float *kx = (float *)malloc((size_t)nxh * sizeof(float));
    float *ky = (float *)malloc((size_t)ny * sizeof(float));
    float *kz = (float *)malloc((size_t)nz * sizeof(float));
    float *pml_rx = (float *)malloc((size_t)nx * sizeof(float));
    float *pml_ux = (float *)malloc((size_t)nx * sizeof(float));
    float *pml_ry = (float *)malloc((size_t)ny * sizeof(float));
    float *pml_uy = (float *)malloc((size_t)ny * sizeof(float));
    float *pml_rz = (float *)malloc((size_t)nz * sizeof(float));
    float *pml_uz = (float *)malloc((size_t)nz * sizeof(float));
    if (kx == NULL || ky == NULL || kz == NULL || pml_rx == NULL ||
        pml_ux == NULL || pml_ry == NULL || pml_uy == NULL ||
        pml_rz == NULL || pml_uz == NULL) {
        free(kx); free(ky); free(kz);
        free(pml_rx); free(pml_ux); free(pml_ry); free(pml_uy);
        free(pml_rz); free(pml_uz);
        ac_fft_plan_free(&px); ac_fft_plan_free(&py); ac_fft_plan_free(&pz);
        return BM_ERR_MEMORY;
    }

    for (uint32_t x = 0u; x < nxh; x++) {
        kx[x] = (float)((AC_TWO_PI * (double)x) / ((double)nx * (double)params->dx));
    }
    for (uint32_t y = 0u; y < ny; y++) {
        int32_t iy = (y <= (ny >> 1u)) ? (int32_t)y : (int32_t)y - (int32_t)ny;
        ky[y] = (float)((AC_TWO_PI * (double)iy) / ((double)ny * (double)params->dy));
    }
    if (nz > 1u) {
        for (uint32_t z = 0u; z < nz; z++) {
            int32_t iz =
                (z <= (nz >> 1u)) ? (int32_t)z : (int32_t)z - (int32_t)nz;
            kz[z] = (float)((AC_TWO_PI * (double)iz) /
                            ((double)nz * (double)params->dz));
        }
    } else {
        kz[0] = 0.0f;
    }
    kwave_build_pml(nx, params->pml_size, params->pml_alpha, params->c_ref,
                    params->dx, params->dt, pml_rx, pml_ux);
    kwave_build_pml(ny, params->pml_size, params->pml_alpha, params->c_ref,
                    params->dy, params->dt, pml_ry, pml_uy);
    if (nz > 1u) {
        kwave_build_pml(nz, params->pml_size, params->pml_alpha, params->c_ref,
                        params->dz, params->dt, pml_rz, pml_uz);
    } else {
        pml_rz[0] = 1.0f;
        pml_uz[0] = 1.0f;
    }

    const uint32_t nb = b1 - b0;
    const uint32_t parts = resolve_threads(params->threads, nb, 1u);
    kwave_batch_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.p_init = p_init;
    ctx.u_init = u_init;
    ctx.c0 = c0;
    ctx.rho0 = rho0;
    ctx.bon_a = bon_a;
    ctx.src_indices = src_indices;
    ctx.src_signal = src_signal;
    ctx.sensor_indices = sensor_indices;
    ctx.p_out = p_out;
    ctx.p_max_out = p_max_out;
    ctx.sensor_out = sensor_out;
    ctx.params = params;
    ctx.px = &px;
    ctx.py = &py;
    ctx.pz = nz > 1u ? &pz : NULL;
    ctx.kx = kx; ctx.ky = ky; ctx.kz = kz;
    ctx.pml_rx = pml_rx; ctx.pml_ux = pml_ux;
    ctx.pml_ry = pml_ry; ctx.pml_uy = pml_uy;
    ctx.pml_rz = pml_rz; ctx.pml_uz = pml_uz;
    ctx.b0 = b0; ctx.b1 = b1; ctx.parts = parts;
    ctx.want_stats = (tot_out != NULL || sc_out != NULL || pk_out != NULL);
    atomic_init(&ctx.status_flags, 0u);

    if (parts == 1u) {
        kwave_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(kwave_worker, &ctx, parts);
    }

    uint32_t sfl = atomic_load_explicit(&ctx.status_flags, memory_order_relaxed);
    if (sfl == 0u && ctx.want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < parts; i++) {
            tot += ctx.part_tot[i];
            if (ctx.part_aux[i] > aux) aux = ctx.part_aux[i];
            if (ctx.part_pk[i] > pk) pk = ctx.part_pk[i];
            ssq_merge_d(&sc, &ss, ctx.part_sc[i], ctx.part_ss[i]);
        }
        if (tot_out != NULL) *tot_out = tot;
        if (aux_out != NULL) *aux_out = aux;
        if (sc_out != NULL) *sc_out = sc;
        if (ss_out != NULL) *ss_out = ss;
        if (pk_out != NULL) *pk_out = pk;
    }

    free(kx); free(ky); free(kz);
    free(pml_rx); free(pml_ux); free(pml_ry); free(pml_uy);
    free(pml_rz); free(pml_uz);
    ac_fft_plan_free(&px); ac_fft_plan_free(&py); ac_fft_plan_free(&pz);
    return flags_to_status(sfl);
}

bm_status bm_cpu_acoustics_kwave_f32(
    const float *p_init, const float *u_init, const float *c0,
    const float *rho0, const float *bon_a, const uint32_t *src_indices,
    const float *src_signal, const uint32_t *sensor_indices, float *p_out,
    float *p_max_out, float *sensor_out,
    const bm_acoustics_kwave_params *params, bm_acoustics_info *info)
{
    bm_status st = bm_acoustics_kwave_params_check(params);
    if (st != BM_OK) return st;
    if (p_init == NULL || c0 == NULL || rho0 == NULL || p_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->n_sources > 0u &&
        (src_indices == NULL || src_signal == NULL)) {
        return BM_ERR_ARG;
    }
    if (params->n_sensors > 0u &&
        (sensor_indices == NULL || sensor_out == NULL)) {
        return BM_ERR_ARG;
    }

    const size_t N = (size_t)params->nx * params->ny * params->nz;
    const size_t nd = params->nz > 1u ? 3u : 2u;
    const size_t sz_bn = (size_t)params->batch * N * sizeof(float);
    const size_t sz_n = N * sizeof(float);
    const size_t sz_src =
        (size_t)params->batch * params->n_sources * params->n_steps * sizeof(float);
    const size_t sz_sen =
        (size_t)params->batch * params->n_sensors * params->n_steps * sizeof(float);
    const ac_ptr_range ins[8] = {
        {p_init, sz_bn},
        {u_init, u_init != NULL ? sz_bn * nd : 0u},
        {c0, sz_n},
        {rho0, sz_n},
        {bon_a, bon_a != NULL ? sz_n : 0u},
        {src_indices, params->n_sources * sizeof(uint32_t)},
        {src_signal, sz_src},
        {sensor_indices, params->n_sensors * sizeof(uint32_t)},
    };
    const ac_ptr_range outs[3] = {
        {p_out, sz_bn},
        {p_max_out, p_max_out != NULL ? sz_bn : 0u},
        {sensor_out, params->n_sensors > 0u ? sz_sen : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 8u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_acoustics_cpu_kwave_range(
        p_init, u_init, c0, rho0, bon_a, src_indices, src_signal,
        sensor_indices, p_out, p_max_out, sensor_out, params, 0u, params->batch,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = params->n_steps;
        info->counts[0] = params->batch;
        info->counts[1] = params->nx;
        info->counts[2] = params->ny;
        info->counts[3] = params->nz;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)params->batch * N);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 2: Medical Ultrasound DAS + Coherence-Factor (CF) B-Mode Beamformer
// ===========================================================================

static inline float bf_interp_f32(const float *sig, uint32_t S, float s_idx,
                                  bm_acoustics_interp_mode mode)
{
    int32_t i0 = (int32_t)floorf(s_idx);
    if (i0 < 0 || (uint32_t)i0 >= S - 1u) {
        if (i0 == (int32_t)(S - 1u) && s_idx <= (float)(S - 1u)) {
            return sig[S - 1u];
        }
        return 0.0f;
    }
    float a = s_idx - (float)i0;
    float y1 = sig[i0], y2 = sig[i0 + 1];
    if (mode == BM_ACOUSTICS_INTERP_LINEAR) {
        return fmaf(a, y2 - y1, y1);
    }
    // Catmull-Rom cubic Hermite interpolation
    float y0 = sig[i0 > 0 ? i0 - 1 : 0];
    float y3 = sig[(uint32_t)(i0 + 2) < S ? i0 + 2 : (int32_t)(S - 1u)];
    float c0 = y1;
    float c1 = 0.5f * (y2 - y0);
    float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
    float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
    return fmaf(fmaf(fmaf(c3, a, c2), a, c1), a, c0);
}

typedef struct bf_ctx {
    const float *rf_data, *elem_x, *elem_z, *grid_x, *grid_z;
    float *rf_out, *env_out, *bmode_out, *cf_out;
    const bm_acoustics_ultrasound_bf_params *params;
    const ac_fft_plan *hplan;
    uint32_t b0, b1, parts;
    _Atomic uint32_t status_flags;
    double part_tot[BM_SME_MAX_THREADS];
    double part_aux[BM_SME_MAX_THREADS];
    double part_sc[BM_SME_MAX_THREADS];
    double part_ss[BM_SME_MAX_THREADS];
    double part_pk[BM_SME_MAX_THREADS];
    int want_stats;
} bf_ctx;

static void bf_worker(void *vctx, uint32_t tid)
{
    bf_ctx *c = (bf_ctx *)vctx;
    const bm_acoustics_ultrasound_bf_params *p = c->params;
    const uint32_t nx = p->nx_img, nz = p->nz_img;
    const uint32_t M = p->n_elements, S = p->n_samples;
    const uint32_t nb = c->b1 - c->b0;
    const uint32_t total_lines = nb * nx;
    const uint32_t l_lo = (uint32_t)((uint64_t)total_lines * tid / c->parts);
    const uint32_t l_hi =
        (uint32_t)((uint64_t)total_lines * (tid + 1u) / c->parts);
    if (l_lo >= l_hi) return;

    const int do_hilbert = (c->env_out != NULL || c->bmode_out != NULL);
    const uint32_t nfft = (do_hilbert && nz >= 2u) ? c->hplan->n : 1u;
    int slot = -1;
    float *ws = NULL;
    if (do_hilbert && nz >= 2u) {
        ws = (float *)ac_scratch_alloc(2u * (size_t)nfft * sizeof(float), &slot);
        if (ws == NULL) {
            atomic_fetch_or_explicit(&c->status_flags, AC_ST_MEMORY,
                                     memory_order_relaxed);
            return;
        }
    }
    float *hr = ws;
    float *hi = ws != NULL ? (ws + nfft) : NULL;

    const float fs_over_c = p->fs / p->c0;
    const float t0_samp = p->t0 * p->fs;
    const float sin_tx = sinf(p->tx_angle);
    const float cos_tx = cosf(p->tx_angle);
    const float fnum = p->f_number;
    const float s_max = (float)(S - 1u);
    const float db_floor = -p->dynamic_range_db;
    const float ref_amp = p->ref_amp;
    const size_t frame_pix = (size_t)nx * nz;
    const size_t frame_rf = (size_t)M * S;

    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    for (uint32_t line = l_lo; line < l_hi; line++) {
        uint32_t b = c->b0 + line / nx;
        uint32_t ix = line % nx;
        float xp = c->grid_x[ix];
        const float *rf_b = c->rf_data + (size_t)b * frame_rf;
        size_t line_off = (size_t)b * frame_pix + (size_t)ix * nz;
        float *rf_o = c->rf_out + line_off;
        float *cf_o = c->cf_out != NULL ? (c->cf_out + line_off) : NULL;
        float *env_o = c->env_out != NULL ? (c->env_out + line_off) : NULL;
        float *bm_o = c->bmode_out != NULL ? (c->bmode_out + line_off) : NULL;

        // Beamform all nz depths of scanline (b, ix)
        for (uint32_t iz = 0u; iz < nz; iz++) {
            float zp = c->grid_z[iz];
            float d_tx;
            if (p->tx_mode == BM_ACOUSTICS_TX_PLANE_WAVE) {
                d_tx = xp * sin_tx + zp * cos_tx;
            } else {
                float tdx = xp - p->tx_x, tdz = zp - p->tx_z;
                float atx = fabsf(tdx), atz = fabsf(tdz);
                float mxt = atx > atz ? atx : atz;
                d_tx = (mxt > 1e-18f && mxt < 1e18f)
                           ? sqrtf(fmaf(tdx, tdx, tdz * tdz))
                           : hypot_safe_f32(tdx, tdz);
            }
            float half_ap =
                (fnum > 0.0f) ? ((0.5f * fabsf(zp)) / fnum) : 0.0f;

            float sum_w = 0.0f;
            float sum_wv = 0.0f;
            float y_max = 0.0f;
            uint32_t m_act = 0u;

            // Pass 1 for overflow/FTZ-safe CF scaling + DAS sum
            // Store per-element active samples on stack (M <= 1024)
            float y_buf[BM_ACOUSTICS_MAX_BF_ELEMS];
            for (uint32_t m = 0u; m < M; m++) {
                float dxm = xp - c->elem_x[m];
                float w = 1.0f;
                if (fnum > 0.0f) {
                    if (half_ap <= 0.0f) {
                        w = (dxm == 0.0f) ? 1.0f : 0.0f;
                        if (w <= 0.0f) continue;
                    } else {
                        float adx_m = fabsf(dxm);
                        if (adx_m >= half_ap) continue;
                        float u = adx_m / half_ap;
                        float ch = cosf((float)(0.5 * AC_PI) * u);
                        w = ch * ch;
                    }
                }
                float dzm = zp - c->elem_z[m];
                float adx = fabsf(dxm), adz = fabsf(dzm);
                float mx_d = adx > adz ? adx : adz;
                float d_rx = (mx_d > 1e-18f && mx_d < 1e18f)
                                 ? sqrtf(fmaf(dxm, dxm, dzm * dzm))
                                 : hypot_safe_f32(dxm, dzm);
                float s_idx = fmaf(d_tx + d_rx, fs_over_c, -t0_samp);
                if (!isfinite(s_idx)) {
                    atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                             memory_order_relaxed);
                    goto done_bf;
                }
                if (s_idx < 0.0f || s_idx > s_max) continue;
                float val = bf_interp_f32(rf_b + (size_t)m * S, S, s_idx,
                                          p->interp_mode);
                if (!isfinite(val)) {
                    atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                             memory_order_relaxed);
                    goto done_bf;
                }
                sum_w += w;
                sum_wv += w * val;
                y_buf[m_act++] = val;
                float av = fabsf(val);
                if (av > y_max) y_max = av;
            }

            float rf_das = (sum_w > 0.0f) ? (sum_wv / sum_w) : 0.0f;
            float cf = 0.0f;
            if (m_act > 0u && y_max > 0.0f) {
                float q_sum = 0.0f, q_sq = 0.0f;
                for (uint32_t k = 0u; k < m_act; k++) {
                    float q = y_buf[k] / y_max;
                    q_sum += q;
                    q_sq += q * q;
                }
                cf = (q_sum * q_sum) / ((float)m_act * q_sq);
                if (!isfinite(cf)) {
                    atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                             memory_order_relaxed);
                    goto done_bf;
                }
                if (cf < 0.0f) cf = 0.0f;
                if (cf > 1.0f) cf = 1.0f;
            }
            float rf_val = p->use_cf ? (cf * rf_das) : rf_das;
            if (!isfinite(rf_val)) {
                atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                         memory_order_relaxed);
                goto done_bf;
            }
            rf_o[iz] = rf_val;
            if (cf_o != NULL) cf_o[iz] = cf;
            if (c->want_stats) {
                l_aux += (double)cf;
                l_tot += (double)rf_val * (double)rf_val;
                double av = fabs((double)rf_val);
                if (av > l_pk) l_pk = av;
                ssq_add_d(&l_sc, &l_ss, (double)rf_val);
            }
        }

        // Analytic Hilbert envelope & log-compressed B-mode
        if (do_hilbert) {
            if (nz == 1u) {
                float ev = fabsf(rf_o[0]);
                if (env_o != NULL) env_o[0] = ev;
                if (bm_o != NULL) {
                    float ratio = ev / ref_amp;
                    float db = (ratio > 0.0f) ? (20.0f * log10f(ratio)) : db_floor;
                    if (!isfinite(db)) {
                        atomic_fetch_or_explicit(&c->status_flags,
                                                 AC_ST_NONFINITE,
                                                 memory_order_relaxed);
                        goto done_bf;
                    }
                    if (db < db_floor) db = db_floor;
                    bm_o[0] = db;
                }
            } else {
                for (uint32_t k = 0u; k < nz; k++) {
                    hr[k] = rf_o[k];
                    hi[k] = 0.0f;
                }
                for (uint32_t k = nz; k < nfft; k++) {
                    hr[k] = 0.0f;
                    hi[k] = 0.0f;
                }
                fft_exec_plan(c->hplan, hr, hi, 0);
                const uint32_t half = nfft >> 1u;
                for (uint32_t k = 1u; k < half; k++) {
                    hr[k] *= 2.0f;
                    hi[k] *= 2.0f;
                }
                for (uint32_t k = half + 1u; k < nfft; k++) {
                    hr[k] = 0.0f;
                    hi[k] = 0.0f;
                }
                fft_exec_plan(c->hplan, hr, hi, 1);
                for (uint32_t k = 0u; k < nz; k++) {
                    float ev = hypot_safe_f32(hr[k], hi[k]);
                    if (!isfinite(ev)) {
                        atomic_fetch_or_explicit(&c->status_flags,
                                                 AC_ST_NONFINITE,
                                                 memory_order_relaxed);
                        goto done_bf;
                    }
                    if (env_o != NULL) env_o[k] = ev;
                    if (bm_o != NULL) {
                        float ratio = ev / ref_amp;
                        float db = (ratio > 0.0f) ? (20.0f * log10f(ratio))
                                                  : db_floor;
                        if (!isfinite(db)) {
                            atomic_fetch_or_explicit(&c->status_flags,
                                                     AC_ST_NONFINITE,
                                                     memory_order_relaxed);
                            goto done_bf;
                        }
                        if (db < db_floor) db = db_floor;
                        bm_o[k] = db;
                    }
                }
            }
        }
    }

done_bf:
    c->part_tot[tid] = l_tot;
    c->part_aux[tid] = l_aux;
    c->part_sc[tid] = l_sc;
    c->part_ss[tid] = l_ss;
    c->part_pk[tid] = l_pk;
    ac_scratch_free(ws, slot);
}

AC_HIDDEN bm_status bm_acoustics_cpu_ultrasound_bf_range(
    const float *rf_data, const float *elem_x, const float *elem_z,
    const float *grid_x, const float *grid_z, float *rf_out, float *env_out,
    float *bmode_out, float *cf_out,
    const bm_acoustics_ultrasound_bf_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    for (uint32_t m = 0u; m < params->n_elements; m++) {
        if (!isfinite(elem_x[m]) || !isfinite(elem_z[m])) {
            return BM_ERR_NONFINITE;
        }
    }
    for (uint32_t ix = 0u; ix < params->nx_img; ix++) {
        if (!isfinite(grid_x[ix])) return BM_ERR_NONFINITE;
    }
    for (uint32_t iz = 0u; iz < params->nz_img; iz++) {
        if (!isfinite(grid_z[iz])) return BM_ERR_NONFINITE;
    }
    // Validate full active RF input range for finiteness with NEON
    const size_t rf_start =
        (size_t)b0 * params->n_elements * params->n_samples;
    const size_t rf_end =
        (size_t)b1 * params->n_elements * params->n_samples;
    if (!ac_all_finite_f32(rf_data + rf_start, rf_end - rf_start)) {
        return BM_ERR_NONFINITE;
    }

    const int do_hilbert = (env_out != NULL || bmode_out != NULL);
    ac_fft_plan hplan;
    memset(&hplan, 0, sizeof hplan);
    if (do_hilbert && params->nz_img >= 2u) {
        if (!ac_fft_plan_init(&hplan, next_pow2_u32(params->nz_img))) {
            return BM_ERR_MEMORY;
        }
    }

    const uint32_t total_lines = (b1 - b0) * params->nx_img;
    const uint32_t parts = resolve_threads(params->threads, total_lines, 1u);
    bf_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.rf_data = rf_data;
    ctx.elem_x = elem_x;
    ctx.elem_z = elem_z;
    ctx.grid_x = grid_x;
    ctx.grid_z = grid_z;
    ctx.rf_out = rf_out;
    ctx.env_out = env_out;
    ctx.bmode_out = bmode_out;
    ctx.cf_out = cf_out;
    ctx.params = params;
    ctx.hplan = (do_hilbert && params->nz_img >= 2u) ? &hplan : NULL;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;
    ctx.want_stats = (tot_out != NULL || sc_out != NULL || pk_out != NULL);
    atomic_init(&ctx.status_flags, 0u);

    if (parts == 1u) {
        bf_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(bf_worker, &ctx, parts);
    }

    uint32_t sfl = atomic_load_explicit(&ctx.status_flags, memory_order_relaxed);
    if (sfl == 0u && ctx.want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < parts; i++) {
            tot += ctx.part_tot[i];
            aux += ctx.part_aux[i];
            if (ctx.part_pk[i] > pk) pk = ctx.part_pk[i];
            ssq_merge_d(&sc, &ss, ctx.part_sc[i], ctx.part_ss[i]);
        }
        if (tot_out != NULL) *tot_out = tot;
        if (aux_out != NULL) *aux_out = aux;
        if (sc_out != NULL) *sc_out = sc;
        if (ss_out != NULL) *ss_out = ss;
        if (pk_out != NULL) *pk_out = pk;
    }

    ac_fft_plan_free(&hplan);
    return flags_to_status(sfl);
}

bm_status bm_cpu_acoustics_ultrasound_bf_f32(
    const float *rf_data, const float *elem_x, const float *elem_z,
    const float *grid_x, const float *grid_z, float *rf_out, float *env_out,
    float *bmode_out, float *cf_out,
    const bm_acoustics_ultrasound_bf_params *params, bm_acoustics_info *info)
{
    bm_status st = bm_acoustics_ultrasound_bf_params_check(params);
    if (st != BM_OK) return st;
    if (rf_data == NULL || elem_x == NULL || elem_z == NULL || grid_x == NULL ||
        grid_z == NULL || rf_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t npix = (size_t)params->nx_img * params->nz_img;
    const size_t sz_rf =
        (size_t)params->batch * params->n_elements * params->n_samples *
        sizeof(float);
    const size_t sz_img = (size_t)params->batch * npix * sizeof(float);
    const ac_ptr_range ins[5] = {
        {rf_data, sz_rf},
        {elem_x, params->n_elements * sizeof(float)},
        {elem_z, params->n_elements * sizeof(float)},
        {grid_x, params->nx_img * sizeof(float)},
        {grid_z, params->nz_img * sizeof(float)},
    };
    const ac_ptr_range outs[4] = {
        {rf_out, sz_img},
        {env_out, env_out != NULL ? sz_img : 0u},
        {bmode_out, bmode_out != NULL ? sz_img : 0u},
        {cf_out, cf_out != NULL ? sz_img : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_acoustics_cpu_ultrasound_bf_range(
        rf_data, elem_x, elem_z, grid_x, grid_z, rf_out, env_out, bmode_out,
        cf_out, params, 0u, params->batch, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = params->n_elements;
        info->counts[0] = params->batch;
        info->counts[1] = params->nx_img;
        info->counts[2] = params->nz_img;
        info->counts[3] = params->n_elements;
        info->total_value = tot;
        info->aux_value = aux / (double)((size_t)params->batch * npix);
        info->output_rms = ssq_rms_d(sc, ss, (size_t)params->batch * npix);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3: 3D Image-Source Method + Philox Late-Tail Room RIR & Schroeder
// ===========================================================================

typedef struct ac_ism_img {
    float x, y, z, gain;
} ac_ism_img;

static uint32_t ism_count_for_order(uint32_t K)
{
    return (4u * K * K * K + 6u * K * K + 8u * K) / 3u + 1u;
}

static inline float ipow_f32(float base, int32_t exp)
{
    float res = 1.0f;
    float b = base;
    int32_t e = exp;
    while (e > 0) {
        if (e & 1) res *= b;
        b *= b;
        e >>= 1;
    }
    return res;
}

static void ism_build_images(const bm_acoustics_room_rir_params *p,
                             ac_ism_img *imgs, uint32_t *count_out)
{
    const int32_t K = (int32_t)p->ism_order;
    const float Lx = p->room_dims[0], Ly = p->room_dims[1], Lz = p->room_dims[2];
    const float sx = p->src_pos[0], sy = p->src_pos[1], sz = p->src_pos[2];
    float bx0 = sqrtf(1.0f - p->wall_alpha[0]);
    float bx1 = sqrtf(1.0f - p->wall_alpha[1]);
    float by0 = sqrtf(1.0f - p->wall_alpha[2]);
    float by1 = sqrtf(1.0f - p->wall_alpha[3]);
    float bz0 = sqrtf(1.0f - p->wall_alpha[4]);
    float bz1 = sqrtf(1.0f - p->wall_alpha[5]);
    uint32_t cnt = 0u;

    for (int32_t ix = -K; ix <= K; ix++) {
        int32_t ax = ix < 0 ? -ix : ix;
        float px = ((ix & 1) == 0) ? ((float)ix * Lx + sx)
                                   : ((float)(ix + 1) * Lx - sx);
        int32_t bx_lo = (ix >= 0) ? (ix / 2) : ((ax + 1) / 2);
        int32_t bx_hi = (ix >= 0) ? ((ix + 1) / 2) : (ax / 2);
        float gx = ipow_f32(bx0, bx_lo) * ipow_f32(bx1, bx_hi);
        int32_t rem_y = K - ax;
        for (int32_t iy = -rem_y; iy <= rem_y; iy++) {
            int32_t ay = iy < 0 ? -iy : iy;
            float py = ((iy & 1) == 0) ? ((float)iy * Ly + sy)
                                       : ((float)(iy + 1) * Ly - sy);
            int32_t by_lo = (iy >= 0) ? (iy / 2) : ((ay + 1) / 2);
            int32_t by_hi = (iy >= 0) ? ((iy + 1) / 2) : (ay / 2);
            float gxy = gx * ipow_f32(by0, by_lo) * ipow_f32(by1, by_hi);
            int32_t rem_z = rem_y - ay;
            for (int32_t iz = -rem_z; iz <= rem_z; iz++) {
                int32_t az = iz < 0 ? -iz : iz;
                float pz = ((iz & 1) == 0) ? ((float)iz * Lz + sz)
                                           : ((float)(iz + 1) * Lz - sz);
                int32_t bz_lo = (iz >= 0) ? (iz / 2) : ((az + 1) / 2);
                int32_t bz_hi = (iz >= 0) ? ((iz + 1) / 2) : (az / 2);
                float g = gxy * ipow_f32(bz0, bz_lo) * ipow_f32(bz1, bz_hi);
                imgs[cnt].x = px;
                imgs[cnt].y = py;
                imgs[cnt].z = pz;
                imgs[cnt].gain = g;
                cnt++;
            }
        }
    }
    *count_out = cnt;
}

static float schroeder_fit_rt60(const float *edc, uint32_t t0, uint32_t T,
                                float fs, float db_hi, float db_lo)
{
    uint32_t i_start = t0;
    while (i_start < T && edc[i_start] > db_hi) i_start++;
    uint32_t i_end = i_start;
    while (i_end < T && edc[i_end] > db_lo) i_end++;
    if (i_end <= i_start + 1u) return 0.0f;
    double n = (double)(i_end - i_start);
    double st = 0.0, sy = 0.0, stt = 0.0, sty = 0.0;
    for (uint32_t i = i_start; i < i_end; i++) {
        double t = (double)(i - i_start) / (double)fs;
        double y = (double)edc[i];
        st += t;
        sy += y;
        stt += t * t;
        sty += t * y;
    }
    double den = n * stt - st * st;
    if (den <= 1e-24) return 0.0f;
    double slope = (n * sty - st * sy) / den;
    if (!(slope < -1e-6)) return 0.0f;
    return (float)(-60.0 / slope);
}

typedef struct rir_ctx {
    const float *mic_pos;
    float *rir_out, *edc_db_out, *metrics_out;
    const bm_acoustics_room_rir_params *params;
    const ac_ism_img *imgs;
    uint32_t n_imgs;
    float late_amp, late_decay, t_mix_lo, t_mix_hi;
    uint32_t m0, m1, parts;
    _Atomic uint32_t status_flags;
    double part_tot[BM_SME_MAX_THREADS];
    double part_aux[BM_SME_MAX_THREADS];
    double part_sc[BM_SME_MAX_THREADS];
    double part_ss[BM_SME_MAX_THREADS];
    double part_pk[BM_SME_MAX_THREADS];
    int want_stats;
} rir_ctx;

static void rir_worker(void *vctx, uint32_t tid)
{
    rir_ctx *c = (rir_ctx *)vctx;
    const bm_acoustics_room_rir_params *p = c->params;
    const uint32_t T = p->n_samples;
    const int32_t H = (int32_t)p->sinc_half_width;
    const uint32_t nm = c->m1 - c->m0;
    const uint32_t lo = c->m0 + (uint32_t)((uint64_t)nm * tid / c->parts);
    const uint32_t hi =
        c->m0 + (uint32_t)((uint64_t)nm * (tid + 1u) / c->parts);
    if (lo >= hi) return;

    const double fs_over_c_d = (double)p->fs / (double)p->c0;
    const float inv_fs = 1.0f / p->fs;
    const float inv_H = 1.0f / (float)H;
    const int do_late = (c->late_amp > 0.0f);
    const int need_edc = (c->edc_db_out != NULL || c->metrics_out != NULL);

    int slot = -1;
    float *edc_tmp = NULL;
    if (need_edc && c->edc_db_out == NULL) {
        edc_tmp = (float *)ac_scratch_alloc((size_t)T * sizeof(float), &slot);
        if (edc_tmp == NULL) {
            atomic_fetch_or_explicit(&c->status_flags, AC_ST_MEMORY,
                                     memory_order_relaxed);
            return;
        }
    }

    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    for (uint32_t m = lo; m < hi; m++) {
        float mx = c->mic_pos[3u * m + 0u];
        float my = c->mic_pos[3u * m + 1u];
        float mz = c->mic_pos[3u * m + 2u];
        float *rir = c->rir_out + (size_t)m * T;
        memset(rir, 0, (size_t)T * sizeof(float));

        // 1. Exact Allen-Berkley ISM with double-precision delay & Hann-windowed sinc
        for (uint32_t ii = 0u; ii < c->n_imgs; ii++) {
            float g = c->imgs[ii].gain;
            if (g == 0.0f) continue;
            double ddx = (double)c->imgs[ii].x - (double)mx;
            double ddy = (double)c->imgs[ii].y - (double)my;
            double ddz = (double)c->imgs[ii].z - (double)mz;
            double d_d = norm3_safe_f64(ddx, ddy, ddz);
            if (!isfinite(d_d)) {
                atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                         memory_order_relaxed);
                goto done_rir;
            }
            if (d_d < 1e-6) {
                atomic_fetch_or_explicit(&c->status_flags, AC_ST_RANGE,
                                         memory_order_relaxed);
                goto done_rir;
            }
            double tau_d = d_d * fs_over_c_d;
            if (tau_d - (double)H >= (double)T) continue;
            float amp = (float)(((double)g * AC_INV_FOUR_PI) / d_d);
            double n0_d = floor(tau_d);
            int32_t n0 = (int32_t)n0_d;
            float f = (float)(tau_d - n0_d);
            int32_t j_lo = -H + 1;
            int32_t j_hi = H;
            if (n0 + j_lo < 0) j_lo = -n0;
            if (n0 + j_hi >= (int32_t)T) j_hi = (int32_t)T - 1 - n0;
            if (j_lo > j_hi) continue;

            if (f < 1e-6f) {
                if (n0 >= 0 && n0 < (int32_t)T) rir[n0] += amp;
            } else if (f > 1.0f - 1e-6f) {
                if (n0 + 1 >= 0 && n0 + 1 < (int32_t)T) rir[n0 + 1] += amp;
            } else {
                // sin(pi*(j - f)) = (-1)^j * (-sin(pi*f))
                float s_base = -sinf((float)AC_PI * f);
                float sin_sgn = ((j_lo & 1) != 0) ? -s_base : s_base;
                for (int32_t j = j_lo; j <= j_hi; j++) {
                    float u = (float)j - f;
                    float au = fabsf(u);
                    if (au < (float)H) {
                        float w_hann =
                            0.5f * (1.0f + cosf((float)AC_PI * u * inv_H));
                        float sc_val = sin_sgn / ((float)AC_PI * u);
                        rir[n0 + j] += amp * w_hann * sc_val;
                    }
                    sin_sgn = -sin_sgn;
                }
            }
        }

        // 2. Deterministic bit-identical Philox4x32-10 diffuse late tail
        if (do_late) {
            const float t_lo = c->t_mix_lo, t_hi = c->t_mix_hi;
            const float span = t_hi - t_lo;
            const float decay = c->late_decay;
            const float base_a = c->late_amp;
            for (uint32_t t = 0u; t < T; t++) {
                float ts = (float)t * inv_fs;
                if (ts <= t_lo) continue;
                float env = 1.0f;
                if (ts < t_hi && span > 0.0f) {
                    float x = (ts - t_lo) / span;
                    env = 0.5f * (1.0f - cosf((float)AC_PI * x));
                }
                float g_late = base_a * env * expf(-decay * ts);
                rir[t] += g_late * philox_gauss_f32(m, t, p->seed);
            }
        }

        // 3. Exact backward-integrated Schroeder EDC & ISO-3382 room metrics
        float h_max = 0.0f;
        uint32_t t_peak = 0u;
        for (uint32_t t = 0u; t < T; t++) {
            float v = rir[t];
            if (!isfinite(v)) {
                atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                         memory_order_relaxed);
                goto done_rir;
            }
            float av = fabsf(v);
            if (av > h_max) {
                h_max = av;
                t_peak = t;
            }
            if (c->want_stats) {
                l_tot += (double)v * (double)v;
                if ((double)av > l_pk) l_pk = (double)av;
                ssq_add_d(&l_sc, &l_ss, (double)v);
            }
        }

        if (need_edc) {
            float *edc =
                c->edc_db_out != NULL ? (c->edc_db_out + (size_t)m * T) : edc_tmp;
            if (h_max == 0.0f) {
                for (uint32_t t = 0u; t < T; t++) edc[t] = -120.0f;
                if (c->metrics_out != NULL) {
                    float *mo = c->metrics_out + (size_t)m * 4u;
                    mo[0] = 0.0f; mo[1] = 0.0f; mo[2] = 0.0f; mo[3] = 0.0f;
                }
            } else {
                // Backward cumulative sum in double scaled by h_max -> exact non-increasing
                double e_tot = 0.0;
                for (int32_t t = (int32_t)T - 1; t >= 0; t--) {
                    double q = (double)rir[t] / (double)h_max;
                    e_tot += q * q;
                    edc[t] = (float)e_tot;
                }
                // Re-normalize to dB cleanly using double backward scan to keep monotonicity
                double running = 0.0;
                double e_peak_total = 0.0;
                double e_50 = 0.0, e_80 = 0.0;
                double d50 = (double)t_peak + floor(0.050 * (double)p->fs);
                double d80 = (double)t_peak + floor(0.080 * (double)p->fs);
                uint32_t n50 = (d50 >= (double)T) ? T : (uint32_t)d50;
                uint32_t n80 = (d80 >= (double)T) ? T : (uint32_t)d80;
                for (int32_t t = (int32_t)T - 1; t >= 0; t--) {
                    double q = (double)rir[t] / (double)h_max;
                    double q2 = q * q;
                    running += q2;
                    double rel = running / e_tot;
                    double db = rel > 1e-12 ? (10.0 * log10(rel)) : -120.0;
                    if (db > 0.0) db = 0.0;
                    if (db < -120.0) db = -120.0;
                    edc[t] = (float)db;
                    if ((uint32_t)t >= t_peak) {
                        e_peak_total += q2;
                        if ((uint32_t)t < n50) e_50 += q2;
                        if ((uint32_t)t < n80) e_80 += q2;
                    }
                }
                if (c->metrics_out != NULL) {
                    float rt60 =
                        schroeder_fit_rt60(edc, t_peak, T, p->fs, -5.0f, -35.0f);
                    if (rt60 == 0.0f) {
                        rt60 = schroeder_fit_rt60(edc, t_peak, T, p->fs, -5.0f,
                                                  -25.0f);
                    }
                    if (rt60 == 0.0f) {
                        rt60 = schroeder_fit_rt60(edc, t_peak, T, p->fs, -2.0f,
                                                  -12.0f);
                    }
                    float edt =
                        schroeder_fit_rt60(edc, t_peak, T, p->fs, 0.0f, -10.0f);
                    double e_late = e_peak_total - e_80;
                    float c80;
                    if (e_late <= 1e-12 * e_peak_total) {
                        c80 = 60.0f;
                    } else if (e_80 <= 1e-12 * e_peak_total) {
                        c80 = -60.0f;
                    } else {
                        c80 = (float)(10.0 * log10(e_80 / e_late));
                    }
                    float d50 = e_peak_total > 0.0
                                    ? (float)(e_50 / e_peak_total)
                                    : 0.0f;
                    if (d50 < 0.0f) d50 = 0.0f;
                    if (d50 > 1.0f) d50 = 1.0f;
                    float *mo = c->metrics_out + (size_t)m * 4u;
                    mo[0] = rt60;
                    mo[1] = edt;
                    mo[2] = c80;
                    mo[3] = d50;
                    if (c->want_stats) l_aux += (double)rt60;
                }
            }
        }
    }

done_rir:
    c->part_tot[tid] = l_tot;
    c->part_aux[tid] = l_aux;
    c->part_sc[tid] = l_sc;
    c->part_ss[tid] = l_ss;
    c->part_pk[tid] = l_pk;
    ac_scratch_free(edc_tmp, slot);
}

AC_HIDDEN void bm_acoustics_rir_late_params(
    const bm_acoustics_room_rir_params *p, float *amp_out, float *decay_out,
    float *t_lo_out, float *t_hi_out)
{
    const double Lx = p->room_dims[0], Ly = p->room_dims[1], Lz = p->room_dims[2];
    const double V = Lx * Ly * Lz;
    const double Sx = Ly * Lz, Sy = Lx * Lz, Sz = Lx * Ly;
    const double Stot = 2.0 * (Sx + Sy + Sz);
    const double a_bar =
        ((double)(p->wall_alpha[0] + p->wall_alpha[1]) * Sx +
         (double)(p->wall_alpha[2] + p->wall_alpha[3]) * Sy +
         (double)(p->wall_alpha[4] + p->wall_alpha[5]) * Sz) /
        Stot;
    if (p->late_tail_gain <= 0.0f || a_bar >= 1.0 - 1e-7) {
        *amp_out = 0.0f;
        *decay_out = 0.0f;
        *t_lo_out = 0.0f;
        *t_hi_out = 0.0f;
        return;
    }
    const double mfp = (4.0 * V) / Stot;
    const double decay = (a_bar > 0.0)
                             ? ((double)p->c0 * Stot * (-log(1.0 - a_bar)) /
                                (8.0 * V))
                             : 0.0;
    const double t_mix = ((double)(p->ism_order + 1u) * mfp) / (double)p->c0;
    const double base_a =
        (double)p->late_tail_gain *
        sqrt(1.0 / (4.0 * AC_PI * V * (double)p->fs));
    *amp_out = (float)base_a;
    *decay_out = (float)decay;
    *t_lo_out = (float)(0.85 * t_mix);
    *t_hi_out = (float)(1.15 * t_mix);
}

AC_HIDDEN bm_status bm_acoustics_cpu_room_rir_range(
    const float *mic_pos, float *rir_out, float *edc_db_out, float *metrics_out,
    const bm_acoustics_room_rir_params *params, uint32_t m0, uint32_t m1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    uint32_t fl = 0u;
    for (uint32_t m = m0; m < m1; m++) {
        for (int a = 0; a < 3; a++) {
            float v = mic_pos[3u * m + (uint32_t)a];
            if (!isfinite(v)) fl |= AC_ST_NONFINITE;
            else if (v < 0.0f || v > params->room_dims[a]) fl |= AC_ST_RANGE;
        }
    }
    if (fl != 0u) return flags_to_status(fl);

    const uint32_t max_imgs = ism_count_for_order(params->ism_order);
    ac_ism_img *imgs = (ac_ism_img *)malloc((size_t)max_imgs * sizeof(ac_ism_img));
    if (imgs == NULL) return BM_ERR_MEMORY;
    uint32_t n_imgs = 0u;
    ism_build_images(params, imgs, &n_imgs);

    float late_amp = 0.0f, late_decay = 0.0f, t_lo = 0.0f, t_hi = 0.0f;
    bm_acoustics_rir_late_params(params, &late_amp, &late_decay, &t_lo, &t_hi);

    const uint32_t nm = m1 - m0;
    const uint32_t parts = resolve_threads(params->threads, nm, 1u);
    rir_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.mic_pos = mic_pos;
    ctx.rir_out = rir_out;
    ctx.edc_db_out = edc_db_out;
    ctx.metrics_out = metrics_out;
    ctx.params = params;
    ctx.imgs = imgs;
    ctx.n_imgs = n_imgs;
    ctx.late_amp = late_amp;
    ctx.late_decay = late_decay;
    ctx.t_mix_lo = t_lo;
    ctx.t_mix_hi = t_hi;
    ctx.m0 = m0;
    ctx.m1 = m1;
    ctx.parts = parts;
    ctx.want_stats = (tot_out != NULL || sc_out != NULL || pk_out != NULL);
    atomic_init(&ctx.status_flags, 0u);

    if (parts == 1u) {
        rir_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(rir_worker, &ctx, parts);
    }

    uint32_t sfl = atomic_load_explicit(&ctx.status_flags, memory_order_relaxed);
    if (sfl == 0u && ctx.want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < parts; i++) {
            tot += ctx.part_tot[i];
            aux += ctx.part_aux[i];
            if (ctx.part_pk[i] > pk) pk = ctx.part_pk[i];
            ssq_merge_d(&sc, &ss, ctx.part_sc[i], ctx.part_ss[i]);
        }
        if (tot_out != NULL) *tot_out = tot;
        if (aux_out != NULL) *aux_out = aux;
        if (sc_out != NULL) *sc_out = sc;
        if (ss_out != NULL) *ss_out = ss;
        if (pk_out != NULL) *pk_out = pk;
    }

    free(imgs);
    return flags_to_status(sfl);
}

bm_status bm_cpu_acoustics_room_rir_f32(
    const float *mic_pos, float *rir_out, float *edc_db_out, float *metrics_out,
    const bm_acoustics_room_rir_params *params, bm_acoustics_info *info)
{
    bm_status st = bm_acoustics_room_rir_params_check(params);
    if (st != BM_OK) return st;
    if (mic_pos == NULL || rir_out == NULL) return BM_ERR_ARG;

    const size_t sz_mic = (size_t)params->n_mics * 3u * sizeof(float);
    const size_t sz_rir =
        (size_t)params->n_mics * params->n_samples * sizeof(float);
    const size_t sz_met = (size_t)params->n_mics * 4u * sizeof(float);
    const ac_ptr_range ins[1] = {{mic_pos, sz_mic}};
    const ac_ptr_range outs[3] = {
        {rir_out, sz_rir},
        {edc_db_out, edc_db_out != NULL ? sz_rir : 0u},
        {metrics_out, metrics_out != NULL ? sz_met : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_acoustics_cpu_room_rir_range(
        mic_pos, rir_out, edc_db_out, metrics_out, params, 0u, params->n_mics,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_mics;
        info->iterations = ism_count_for_order(params->ism_order);
        info->counts[0] = params->n_mics;
        info->counts[1] = params->ism_order;
        info->counts[2] = params->n_samples;
        info->counts[3] = ism_count_for_order(params->ism_order);
        info->total_value = tot;
        info->aux_value = aux / (double)params->n_mics;
        info->output_rms =
            ssq_rms_d(sc, ss, (size_t)params->n_mics * params->n_samples);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4: High-Order Ambisonics (HOA, Order L <= 7), Exact Wigner-D & Decode
// ===========================================================================

// Evaluate real spherical harmonics Y_n^m(az, el) up to order L <= 7 in ACN
// ordering c = n*(n+1) + m. Factorial-free normalized Legendre recurrence.
AC_HIDDEN void bm_acoustics_eval_sh_f32(float az, float el, uint32_t order,
                                        bm_acoustics_sh_norm norm, float *y_out)
{
    double ce = cos((double)el), se = sin((double)el);
    double z = se;
    double rxy = ce;
    double cos_m[8], sin_m[8];
    cos_m[0] = 1.0;
    sin_m[0] = 0.0;
    double c1 = cos((double)az), s1 = sin((double)az);
    for (uint32_t m = 1u; m <= order; m++) {
        cos_m[m] = cos_m[m - 1u] * c1 - sin_m[m - 1u] * s1;
        sin_m[m] = sin_m[m - 1u] * c1 + cos_m[m - 1u] * s1;
    }

    // Normalized associated Legendre table P_tilde[n][m] (SN3D scale)
    double pt[8][8];
    pt[0][0] = 1.0;
    if (order >= 1u) {
        pt[1][1] = rxy;
        for (uint32_t m = 2u; m <= order; m++) {
            pt[m][m] =
                sqrt((double)(2u * m - 1u) / (double)(2u * m)) * rxy *
                pt[m - 1u][m - 1u];
        }
    }
    for (uint32_t m = 0u; m <= order; m++) {
        if (m + 1u <= order) {
            pt[m + 1u][m] = sqrt((double)(2u * m + 1u)) * z * pt[m][m];
        }
        for (uint32_t n = m + 2u; n <= order; n++) {
            double a = (double)(2u * n - 1u) * z * pt[n - 1u][m];
            double b =
                sqrt((double)((n - 1u) * (n - 1u) - m * m)) * pt[n - 2u][m];
            pt[n][m] = (a - b) / sqrt((double)(n * n - m * m));
        }
    }

    for (uint32_t n = 0u; n <= order; n++) {
        double scale =
            (norm == BM_ACOUSTICS_SH_ORTHO)
                ? sqrt((double)(2u * n + 1u) * AC_INV_FOUR_PI)
                : 1.0;
        uint32_t c0 = n * (n + 1u);
        y_out[c0] = (float)(scale * pt[n][0]);
        for (uint32_t m = 1u; m <= n; m++) {
            double v = scale * pt[n][m];
            y_out[c0 + m] = (float)(v * cos_m[m]);
            y_out[c0 - m] = (float)(v * sin_m[m]);
        }
    }
}

static inline double ir_get(const double D[8][15][15], int l, int m, int mp)
{
    return D[l][m + l][mp + l];
}

static inline double ir_P(const double D[8][15][15], int i, int l, int a, int b)
{
    if (b == l) {
        return ir_get(D, 1, i, 1) * ir_get(D, l - 1, a, l - 1) -
               ir_get(D, 1, i, -1) * ir_get(D, l - 1, a, -(l - 1));
    }
    if (b == -l) {
        return ir_get(D, 1, i, 1) * ir_get(D, l - 1, a, -(l - 1)) +
               ir_get(D, 1, i, -1) * ir_get(D, l - 1, a, l - 1);
    }
    return ir_get(D, 1, i, 0) * ir_get(D, l - 1, a, b);
}

// Build exact block-diagonal Ivanic-Ruedenberg orthogonal Wigner-D rotation
// matrix for Z-Y-Z Euler angles R = Rz(alpha) * Ry(beta) * Rz(gamma).
// Writes dense C x C matrix (or block-diagonal D_blk[8][15][15]).
AC_HIDDEN void bm_acoustics_build_wigner_d_f32(float alpha, float beta,
                                               float gamma, uint32_t order,
                                               float *d_full_out)
{
    double ca = cos((double)alpha), sa = sin((double)alpha);
    double cb = cos((double)beta), sb = sin((double)beta);
    double cg = cos((double)gamma), sg = sin((double)gamma);
    // R = Rz(alpha) * Ry(beta) * Rz(gamma)
    double R[3][3];
    R[0][0] = ca * cb * cg - sa * sg;
    R[0][1] = -ca * cb * sg - sa * cg;
    R[0][2] = ca * sb;
    R[1][0] = sa * cb * cg + ca * sg;
    R[1][1] = -sa * cb * sg + ca * cg;
    R[1][2] = sa * sb;
    R[2][0] = -sb * cg;
    R[2][1] = sb * sg;
    R[2][2] = cb;

    double D[8][15][15];
    memset(D, 0, sizeof D);
    D[0][0][0] = 1.0;

    if (order >= 1u) {
        // ACN order for l = 1 is (m = -1, 0, +1) <-> Cartesian (y=1, z=2, x=0)
        static const int ax[3] = {1, 2, 0};
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                D[1][r][c] = R[ax[r]][ax[c]];
            }
        }
    }

    for (int l = 2; l <= (int)order; l++) {
        for (int m = -l; m <= l; m++) {
            int am = m < 0 ? -m : m;
            for (int mp = -l; mp <= l; mp++) {
                int amp = mp < 0 ? -mp : mp;
                double den = (amp < l) ? (double)((l + mp) * (l - mp))
                                       : (double)(2 * l * (2 * l - 1));
                double u = sqrt((double)((l + m) * (l - m)) / den);
                double d0 = (m == 0) ? 1.0 : 0.0;
                double v =
                    0.5 *
                    sqrt((1.0 + d0) * (double)((l + am - 1) * (l + am)) / den) *
                    (1.0 - 2.0 * d0);
                double w =
                    -0.5 * sqrt((double)((l - am - 1) * (l - am)) / den) *
                    (1.0 - d0);

                double val = 0.0;
                if (u != 0.0) {
                    val += u * ir_P(D, 0, l, m, mp);
                }
                if (v != 0.0) {
                    double V = 0.0;
                    if (m == 0) {
                        V = ir_P(D, 1, l, 1, mp) + ir_P(D, -1, l, -1, mp);
                    } else if (m == 1) {
                        V = sqrt(2.0) * ir_P(D, 1, l, 0, mp);
                    } else if (m == -1) {
                        V = sqrt(2.0) * ir_P(D, -1, l, 0, mp);
                    } else if (m > 1) {
                        V = ir_P(D, 1, l, m - 1, mp) -
                            ir_P(D, -1, l, -(m - 1), mp);
                    } else {
                        V = ir_P(D, 1, l, m + 1, mp) +
                            ir_P(D, -1, l, -(m + 1), mp);
                    }
                    val += v * V;
                }
                if (w != 0.0) {
                    double W = 0.0;
                    if (m > 0) {
                        W = ir_P(D, 1, l, m + 1, mp) +
                            ir_P(D, -1, l, -(m + 1), mp);
                    } else {
                        W = ir_P(D, 1, l, m - 1, mp) -
                            ir_P(D, -1, l, -(m - 1), mp);
                    }
                    val += w * W;
                }
                D[l][m + l][mp + l] = val;
            }
        }
    }

    const uint32_t C = (order + 1u) * (order + 1u);
    memset(d_full_out, 0, (size_t)C * C * sizeof(float));
    for (uint32_t l = 0u; l <= order; l++) {
        uint32_t base = l * l;
        uint32_t dim = 2u * l + 1u;
        for (uint32_t r = 0u; r < dim; r++) {
            for (uint32_t c = 0u; c < dim; c++) {
                d_full_out[(base + r) * C + (base + c)] = (float)D[l][r][c];
            }
        }
    }
}

// Fast 4x16 register-blocked L1-tiled normal-mode ARM64 NEON GEMM:
// Out[M, N] = A[M, K] * B[K, N]
static void neon_gemm_f32(uint32_t M, uint32_t N, uint32_t K, const float *A,
                          const float *B, float *Out)
{
    const uint32_t N_TILE = 256u;
    for (uint32_t j0 = 0u; j0 < N; j0 += N_TILE) {
        const uint32_t j_end = (j0 + N_TILE < N) ? (j0 + N_TILE) : N;
        uint32_t i = 0u;
        for (; i + 4u <= M; i += 4u) {
            const float *a0 = A + (size_t)(i + 0u) * K;
            const float *a1 = A + (size_t)(i + 1u) * K;
            const float *a2 = A + (size_t)(i + 2u) * K;
            const float *a3 = A + (size_t)(i + 3u) * K;
            float *o0 = Out + (size_t)(i + 0u) * N;
            float *o1 = Out + (size_t)(i + 1u) * N;
            float *o2 = Out + (size_t)(i + 2u) * N;
            float *o3 = Out + (size_t)(i + 3u) * N;

            uint32_t j = j0;
            for (; j + 16u <= j_end; j += 16u) {
                float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
                float32x4_t c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
                float32x4_t c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
                float32x4_t c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
                float32x4_t c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                for (uint32_t k = 0u; k < K; k++) {
                    const float *bk = B + (size_t)k * N + j;
                    float32x4_t b0 = vld1q_f32(bk + 0u);
                    float32x4_t b1 = vld1q_f32(bk + 4u);
                    float32x4_t b2 = vld1q_f32(bk + 8u);
                    float32x4_t b3 = vld1q_f32(bk + 12u);
                    float32x4_t v0 = vdupq_n_f32(a0[k]);
                    float32x4_t v1 = vdupq_n_f32(a1[k]);
                    float32x4_t v2 = vdupq_n_f32(a2[k]);
                    float32x4_t v3 = vdupq_n_f32(a3[k]);
                    c00 = vfmaq_f32(c00, v0, b0); c01 = vfmaq_f32(c01, v0, b1);
                    c02 = vfmaq_f32(c02, v0, b2); c03 = vfmaq_f32(c03, v0, b3);
                    c10 = vfmaq_f32(c10, v1, b0); c11 = vfmaq_f32(c11, v1, b1);
                    c12 = vfmaq_f32(c12, v1, b2); c13 = vfmaq_f32(c13, v1, b3);
                    c20 = vfmaq_f32(c20, v2, b0); c21 = vfmaq_f32(c21, v2, b1);
                    c22 = vfmaq_f32(c22, v2, b2); c23 = vfmaq_f32(c23, v2, b3);
                    c30 = vfmaq_f32(c30, v3, b0); c31 = vfmaq_f32(c31, v3, b1);
                    c32 = vfmaq_f32(c32, v3, b2); c33 = vfmaq_f32(c33, v3, b3);
                }
                vst1q_f32(o0 + j + 0u, c00); vst1q_f32(o0 + j + 4u, c01);
                vst1q_f32(o0 + j + 8u, c02); vst1q_f32(o0 + j + 12u, c03);
                vst1q_f32(o1 + j + 0u, c10); vst1q_f32(o1 + j + 4u, c11);
                vst1q_f32(o1 + j + 8u, c12); vst1q_f32(o1 + j + 12u, c13);
                vst1q_f32(o2 + j + 0u, c20); vst1q_f32(o2 + j + 4u, c21);
                vst1q_f32(o2 + j + 8u, c22); vst1q_f32(o2 + j + 12u, c23);
                vst1q_f32(o3 + j + 0u, c30); vst1q_f32(o3 + j + 4u, c31);
                vst1q_f32(o3 + j + 8u, c32); vst1q_f32(o3 + j + 12u, c33);
            }
            for (; j + 4u <= j_end; j += 4u) {
                float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
                float32x4_t c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
                for (uint32_t k = 0u; k < K; k++) {
                    float32x4_t b0 = vld1q_f32(B + (size_t)k * N + j);
                    c0 = vfmaq_f32(c0, vdupq_n_f32(a0[k]), b0);
                    c1 = vfmaq_f32(c1, vdupq_n_f32(a1[k]), b0);
                    c2 = vfmaq_f32(c2, vdupq_n_f32(a2[k]), b0);
                    c3 = vfmaq_f32(c3, vdupq_n_f32(a3[k]), b0);
                }
                vst1q_f32(o0 + j, c0); vst1q_f32(o1 + j, c1);
                vst1q_f32(o2 + j, c2); vst1q_f32(o3 + j, c3);
            }
            for (; j < j_end; j++) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint32_t k = 0u; k < K; k++) {
                    float bv = B[(size_t)k * N + j];
                    s0 += a0[k] * bv; s1 += a1[k] * bv;
                    s2 += a2[k] * bv; s3 += a3[k] * bv;
                }
                o0[j] = s0; o1[j] = s1; o2[j] = s2; o3[j] = s3;
            }
        }
        for (; i < M; i++) {
            const float *ai = A + (size_t)i * K;
            float *oi = Out + (size_t)i * N;
            uint32_t j = j0;
            for (; j + 8u <= j_end; j += 8u) {
                float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
                for (uint32_t k = 0u; k < K; k++) {
                    const float *bk = B + (size_t)k * N + j;
                    float32x4_t va = vdupq_n_f32(ai[k]);
                    c0 = vfmaq_f32(c0, va, vld1q_f32(bk));
                    c1 = vfmaq_f32(c1, va, vld1q_f32(bk + 4u));
                }
                vst1q_f32(oi + j, c0); vst1q_f32(oi + j + 4u, c1);
            }
            for (; j < j_end; j++) {
                float s = 0.0f;
                for (uint32_t k = 0u; k < K; k++) s += ai[k] * B[(size_t)k * N + j];
                oi[j] = s;
            }
        }
    }
}

// L1-packed 4x16 normal-mode ARM64 NEON GEMM tile:
// Out[0..M-1, j0..j0+j_cnt-1] = A[M, K] * B_pack[K, 64]
// Eliminates 16 KiB L1D set-associative conflict misses when N is a large
// power of two (e.g. N = 4096) and checks output finiteness in registers.
static int neon_gemm_packed_tile_f32(uint32_t M, uint32_t N, uint32_t j0,
                                     uint32_t j_cnt, uint32_t K,
                                     const float *A, const float *B_pack,
                                     float *Out)
{
    const uint32x4_t v_exp = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad_v = vdupq_n_u32(0u);
    int bad_s = 0;

#define AC_HOA_KSTEP(U)                                                        \
    do {                                                                       \
        const float *bk_ = B_pack + (size_t)(k + (U)) * 64u + jj;              \
        float32x4_t b0_ = vld1q_f32(bk_ + 0u);                                 \
        float32x4_t b1_ = vld1q_f32(bk_ + 4u);                                 \
        float32x4_t b2_ = vld1q_f32(bk_ + 8u);                                 \
        float32x4_t b3_ = vld1q_f32(bk_ + 12u);                                \
        c00 = vfmaq_laneq_f32(c00, b0_, a0v, (U));                             \
        c01 = vfmaq_laneq_f32(c01, b1_, a0v, (U));                             \
        c02 = vfmaq_laneq_f32(c02, b2_, a0v, (U));                             \
        c03 = vfmaq_laneq_f32(c03, b3_, a0v, (U));                             \
        c10 = vfmaq_laneq_f32(c10, b0_, a1v, (U));                             \
        c11 = vfmaq_laneq_f32(c11, b1_, a1v, (U));                             \
        c12 = vfmaq_laneq_f32(c12, b2_, a1v, (U));                             \
        c13 = vfmaq_laneq_f32(c13, b3_, a1v, (U));                             \
        c20 = vfmaq_laneq_f32(c20, b0_, a2v, (U));                             \
        c21 = vfmaq_laneq_f32(c21, b1_, a2v, (U));                             \
        c22 = vfmaq_laneq_f32(c22, b2_, a2v, (U));                             \
        c23 = vfmaq_laneq_f32(c23, b3_, a2v, (U));                             \
        c30 = vfmaq_laneq_f32(c30, b0_, a3v, (U));                             \
        c31 = vfmaq_laneq_f32(c31, b1_, a3v, (U));                             \
        c32 = vfmaq_laneq_f32(c32, b2_, a3v, (U));                             \
        c33 = vfmaq_laneq_f32(c33, b3_, a3v, (U));                             \
    } while (0)

#define AC_CHK_V4(V)                                                           \
    bad_v = vorrq_u32(                                                         \
        bad_v, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(V), v_exp), v_exp))

    uint32_t i = 0u;
    for (; i + 4u <= M; i += 4u) {
        const float *a0 = A + (size_t)(i + 0u) * K;
        const float *a1 = A + (size_t)(i + 1u) * K;
        const float *a2 = A + (size_t)(i + 2u) * K;
        const float *a3 = A + (size_t)(i + 3u) * K;
        float *o0 = Out + (size_t)(i + 0u) * N + j0;
        float *o1 = Out + (size_t)(i + 1u) * N + j0;
        float *o2 = Out + (size_t)(i + 2u) * N + j0;
        float *o3 = Out + (size_t)(i + 3u) * N + j0;

        uint32_t jj = 0u;
        for (; jj + 16u <= j_cnt; jj += 16u) {
            float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
            float32x4_t c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
            float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
            float32x4_t c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
            float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
            float32x4_t c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
            float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
            float32x4_t c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                float32x4_t a0v = vld1q_f32(a0 + k);
                float32x4_t a1v = vld1q_f32(a1 + k);
                float32x4_t a2v = vld1q_f32(a2 + k);
                float32x4_t a3v = vld1q_f32(a3 + k);
                AC_HOA_KSTEP(0);
                AC_HOA_KSTEP(1);
                AC_HOA_KSTEP(2);
                AC_HOA_KSTEP(3);
            }
            for (; k < K; k++) {
                const float *bk = B_pack + (size_t)k * 64u + jj;
                float32x4_t b0 = vld1q_f32(bk + 0u);
                float32x4_t b1 = vld1q_f32(bk + 4u);
                float32x4_t b2 = vld1q_f32(bk + 8u);
                float32x4_t b3 = vld1q_f32(bk + 12u);
                float32x4_t v0 = vdupq_n_f32(a0[k]);
                float32x4_t v1 = vdupq_n_f32(a1[k]);
                float32x4_t v2 = vdupq_n_f32(a2[k]);
                float32x4_t v3 = vdupq_n_f32(a3[k]);
                c00 = vfmaq_f32(c00, v0, b0); c01 = vfmaq_f32(c01, v0, b1);
                c02 = vfmaq_f32(c02, v0, b2); c03 = vfmaq_f32(c03, v0, b3);
                c10 = vfmaq_f32(c10, v1, b0); c11 = vfmaq_f32(c11, v1, b1);
                c12 = vfmaq_f32(c12, v1, b2); c13 = vfmaq_f32(c13, v1, b3);
                c20 = vfmaq_f32(c20, v2, b0); c21 = vfmaq_f32(c21, v2, b1);
                c22 = vfmaq_f32(c22, v2, b2); c23 = vfmaq_f32(c23, v2, b3);
                c30 = vfmaq_f32(c30, v3, b0); c31 = vfmaq_f32(c31, v3, b1);
                c32 = vfmaq_f32(c32, v3, b2); c33 = vfmaq_f32(c33, v3, b3);
            }
            AC_CHK_V4(c00); AC_CHK_V4(c01); AC_CHK_V4(c02); AC_CHK_V4(c03);
            AC_CHK_V4(c10); AC_CHK_V4(c11); AC_CHK_V4(c12); AC_CHK_V4(c13);
            AC_CHK_V4(c20); AC_CHK_V4(c21); AC_CHK_V4(c22); AC_CHK_V4(c23);
            AC_CHK_V4(c30); AC_CHK_V4(c31); AC_CHK_V4(c32); AC_CHK_V4(c33);
            vst1q_f32(o0 + jj + 0u, c00); vst1q_f32(o0 + jj + 4u, c01);
            vst1q_f32(o0 + jj + 8u, c02); vst1q_f32(o0 + jj + 12u, c03);
            vst1q_f32(o1 + jj + 0u, c10); vst1q_f32(o1 + jj + 4u, c11);
            vst1q_f32(o1 + jj + 8u, c12); vst1q_f32(o1 + jj + 12u, c13);
            vst1q_f32(o2 + jj + 0u, c20); vst1q_f32(o2 + jj + 4u, c21);
            vst1q_f32(o2 + jj + 8u, c22); vst1q_f32(o2 + jj + 12u, c23);
            vst1q_f32(o3 + jj + 0u, c30); vst1q_f32(o3 + jj + 4u, c31);
            vst1q_f32(o3 + jj + 8u, c32); vst1q_f32(o3 + jj + 12u, c33);
        }
        for (; jj < j_cnt; jj++) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                float bv = B_pack[(size_t)k * 64u + jj];
                s0 += a0[k] * bv; s1 += a1[k] * bv;
                s2 += a2[k] * bv; s3 += a3[k] * bv;
            }
            if (!isfinite(s0) || !isfinite(s1) || !isfinite(s2) || !isfinite(s3)) {
                bad_s = 1;
            }
            o0[jj] = s0; o1[jj] = s1; o2[jj] = s2; o3[jj] = s3;
        }
    }
    for (; i < M; i++) {
        const float *ai = A + (size_t)i * K;
        float *oi = Out + (size_t)i * N + j0;
        uint32_t jj = 0u;
        for (; jj + 8u <= j_cnt; jj += 8u) {
            float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < K; k++) {
                const float *bk = B_pack + (size_t)k * 64u + jj;
                float32x4_t va = vdupq_n_f32(ai[k]);
                c0 = vfmaq_f32(c0, va, vld1q_f32(bk));
                c1 = vfmaq_f32(c1, va, vld1q_f32(bk + 4u));
            }
            AC_CHK_V4(c0); AC_CHK_V4(c1);
            vst1q_f32(oi + jj, c0); vst1q_f32(oi + jj + 4u, c1);
        }
        for (; jj < j_cnt; jj++) {
            float s = 0.0f;
            for (uint32_t k = 0u; k < K; k++) s += ai[k] * B_pack[(size_t)k * 64u + jj];
            if (!isfinite(s)) bad_s = 1;
            oi[jj] = s;
        }
    }
#undef AC_HOA_KSTEP
#undef AC_CHK_V4
    return bad_s || (vmaxvq_u32(bad_v) != 0u);
}

typedef struct hoa_ctx {
    const float *src_audio, *src_dirs, *euler_zyz, *decode_mat;
    float *hoa_out, *spk_out, *sh_out, *wigner_d_out;
    const bm_acoustics_ambisonics_params *params;
    uint32_t b0, b1, parts;
    _Atomic uint32_t status_flags;
    double part_tot[BM_SME_MAX_THREADS];
    double part_aux[BM_SME_MAX_THREADS];
    double part_sc[BM_SME_MAX_THREADS];
    double part_ss[BM_SME_MAX_THREADS];
    double part_pk[BM_SME_MAX_THREADS];
    int want_stats;
} hoa_ctx;

static void hoa_worker(void *vctx, uint32_t tid)
{
    hoa_ctx *c = (hoa_ctx *)vctx;
    const bm_acoustics_ambisonics_params *p = c->params;
    const uint32_t S = p->n_samples, K = p->n_sources;
    const uint32_t L = p->order;
    const uint32_t C = (L + 1u) * (L + 1u);
    const uint32_t M = p->n_speakers;
    const uint32_t nb = c->b1 - c->b0;
    const uint32_t lo = c->b0 + (uint32_t)((uint64_t)nb * tid / c->parts);
    const uint32_t hi =
        c->b0 + (uint32_t)((uint64_t)nb * (tid + 1u) / c->parts);
    if (lo >= hi) return;

    const int do_spk = (c->spk_out != NULL && c->decode_mat != NULL && M > 0u);
    const size_t w_sz = (size_t)C * K;
    const size_t d_sz = (size_t)C * C;
    const size_t wd_sz = do_spk ? (size_t)M * K : 0u;
    const size_t bp_sz = (size_t)K * 64u;
    int slot = -1;
    float *ws = (float *)ac_scratch_alloc(
        (2u * w_sz + d_sz + wd_sz + bp_sz) * sizeof(float), &slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->status_flags, AC_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }
    float *Y = ws;
    float *W_rot = Y + w_sz;
    float *D_mat = W_rot + w_sz;
    float *W_dec = do_spk ? (D_mat + d_sz) : NULL;
    float *B_pack = D_mat + d_sz + wd_sz;

    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;
    const uint32x4_t v_exp = vdupq_n_u32(0x7F800000u);

    for (uint32_t b = lo; b < hi; b++) {
        const float *dirs_b = c->src_dirs + (size_t)b * K * 2u;
        const float *aud_b = c->src_audio + (size_t)b * K * S;
        float *hoa_b = c->hoa_out + (size_t)b * C * S;
        float *spk_b = do_spk ? (c->spk_out + (size_t)b * M * S) : NULL;

        float y_col[BM_ACOUSTICS_MAX_HOA_CHANNELS];
        for (uint32_t k = 0u; k < K; k++) {
            float az = dirs_b[2u * k + 0u];
            float el = dirs_b[2u * k + 1u];
            if (!isfinite(az) || !isfinite(el)) {
                atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                         memory_order_relaxed);
                goto done_hoa;
            }
            bm_acoustics_eval_sh_f32(az, el, L, p->sh_norm, y_col);
            for (uint32_t ch = 0u; ch < C; ch++) Y[(size_t)ch * K + k] = y_col[ch];
        }
        if (c->sh_out != NULL) {
            memcpy(c->sh_out + (size_t)b * w_sz, Y, w_sz * sizeof(float));
        }

        // Build exact block-diagonal Wigner-D rotation matrix
        float ea = 0.0f, eb = 0.0f, eg = 0.0f;
        if (c->euler_zyz != NULL) {
            ea = c->euler_zyz[3u * b + 0u];
            eb = c->euler_zyz[3u * b + 1u];
            eg = c->euler_zyz[3u * b + 2u];
            if (!isfinite(ea) || !isfinite(eb) || !isfinite(eg)) {
                atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                         memory_order_relaxed);
                goto done_hoa;
            }
        }
        bm_acoustics_build_wigner_d_f32(ea, eb, eg, L, D_mat);
        if (c->wigner_d_out != NULL) {
            memcpy(c->wigner_d_out + (size_t)b * d_sz, D_mat,
                   d_sz * sizeof(float));
        }

        // Block-diagonal composition W_rot[C, K] = D[C, C] * Y[C, K]
        for (uint32_t l = 0u; l <= L; l++) {
            uint32_t base = l * l, dim = 2u * l + 1u;
            for (uint32_t r = 0u; r < dim; r++) {
                float *wr = W_rot + (size_t)(base + r) * K;
                for (uint32_t k = 0u; k < K; k++) {
                    float acc = 0.0f;
                    for (uint32_t col = 0u; col < dim; col++) {
                        acc += D_mat[(base + r) * C + (base + col)] *
                               Y[(size_t)(base + col) * K + k];
                    }
                    wr[k] = acc;
                }
            }
        }

        if (do_spk) {
            // Pre-compose W_dec[M, K] = decode_mat[M, C] * W_rot[C, K]
            neon_gemm_f32(M, K, C, c->decode_mat, W_rot, W_dec);
        }

        // Single-pass L1-packed GEMM: pack aud_b[K, j0..j0+63] into contiguous
        // L1-hot B_pack[K, 64] (zero 16 KiB set aliasing!) while checking
        // finiteness, then compute BOTH hoa_b and spk_b from B_pack.
        for (uint32_t j0 = 0u; j0 < S; j0 += 64u) {
            const uint32_t j_cnt = (j0 + 64u <= S) ? 64u : (S - j0);
            uint32x4_t in_bad = vdupq_n_u32(0u);
            int in_bad_s = 0;
            if (j_cnt == 64u) {
                for (uint32_t k = 0u; k < K; k++) {
                    const float *src = aud_b + (size_t)k * S + j0;
                    float *dst = B_pack + (size_t)k * 64u;
                    for (uint32_t jj = 0u; jj < 64u; jj += 16u) {
                        float32x4_t v0 = vld1q_f32(src + jj + 0u);
                        float32x4_t v1 = vld1q_f32(src + jj + 4u);
                        float32x4_t v2 = vld1q_f32(src + jj + 8u);
                        float32x4_t v3 = vld1q_f32(src + jj + 12u);
                        in_bad = vorrq_u32(in_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), v_exp), v_exp));
                        in_bad = vorrq_u32(in_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), v_exp), v_exp));
                        in_bad = vorrq_u32(in_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v2), v_exp), v_exp));
                        in_bad = vorrq_u32(in_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v3), v_exp), v_exp));
                        vst1q_f32(dst + jj + 0u, v0);
                        vst1q_f32(dst + jj + 4u, v1);
                        vst1q_f32(dst + jj + 8u, v2);
                        vst1q_f32(dst + jj + 12u, v3);
                    }
                }
            } else {
                for (uint32_t k = 0u; k < K; k++) {
                    const float *src = aud_b + (size_t)k * S + j0;
                    float *dst = B_pack + (size_t)k * 64u;
                    for (uint32_t jj = 0u; jj < j_cnt; jj++) {
                        float v = src[jj];
                        if (!isfinite(v)) in_bad_s = 1;
                        dst[jj] = v;
                    }
                }
            }
            if (in_bad_s || vmaxvq_u32(in_bad) != 0u) {
                atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                         memory_order_relaxed);
                goto done_hoa;
            }
            if (neon_gemm_packed_tile_f32(C, S, j0, j_cnt, K, W_rot, B_pack, hoa_b)) {
                atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                         memory_order_relaxed);
                goto done_hoa;
            }
            if (do_spk) {
                if (neon_gemm_packed_tile_f32(M, S, j0, j_cnt, K, W_dec, B_pack, spk_b)) {
                    atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                             memory_order_relaxed);
                    goto done_hoa;
                }
            }
        }

        if (c->want_stats) {
            for (size_t i = 0u; i < (size_t)C * S; i++) {
                float v = hoa_b[i];
                l_tot += (double)v * (double)v;
                double av = fabs((double)v);
                if (av > l_pk) l_pk = av;
                ssq_add_d(&l_sc, &l_ss, (double)v);
            }
            if (do_spk) {
                for (size_t i = 0u; i < (size_t)M * S; i++) {
                    float v = spk_b[i];
                    l_aux += (double)v * (double)v;
                }
            }
        }
    }

done_hoa:
    c->part_tot[tid] = l_tot;
    c->part_aux[tid] = l_aux;
    c->part_sc[tid] = l_sc;
    c->part_ss[tid] = l_ss;
    c->part_pk[tid] = l_pk;
    ac_scratch_free(ws, slot);
}

AC_HIDDEN bm_status bm_acoustics_cpu_ambisonics_range(
    const float *src_audio, const float *src_dirs, const float *euler_zyz,
    const float *decode_mat, float *hoa_out, float *spk_out, float *sh_out,
    float *wigner_d_out, const bm_acoustics_ambisonics_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    const uint32_t C = (params->order + 1u) * (params->order + 1u);
    if (spk_out != NULL) {
        if (decode_mat == NULL || params->n_speakers == 0u) return BM_ERR_ARG;
        for (size_t i = 0u; i < (size_t)params->n_speakers * C; i++) {
            if (!isfinite(decode_mat[i])) return BM_ERR_NONFINITE;
        }
    }

    const uint32_t nb = b1 - b0;
    const uint32_t parts = resolve_threads(params->threads, nb, 1u);
    hoa_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.src_audio = src_audio;
    ctx.src_dirs = src_dirs;
    ctx.euler_zyz = euler_zyz;
    ctx.decode_mat = decode_mat;
    ctx.hoa_out = hoa_out;
    ctx.spk_out = spk_out;
    ctx.sh_out = sh_out;
    ctx.wigner_d_out = wigner_d_out;
    ctx.params = params;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;
    ctx.want_stats = (tot_out != NULL || sc_out != NULL || pk_out != NULL);
    atomic_init(&ctx.status_flags, 0u);

    if (parts == 1u) {
        hoa_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(hoa_worker, &ctx, parts);
    }

    uint32_t sfl = atomic_load_explicit(&ctx.status_flags, memory_order_relaxed);
    if (sfl == 0u && ctx.want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < parts; i++) {
            tot += ctx.part_tot[i];
            aux += ctx.part_aux[i];
            if (ctx.part_pk[i] > pk) pk = ctx.part_pk[i];
            ssq_merge_d(&sc, &ss, ctx.part_sc[i], ctx.part_ss[i]);
        }
        if (tot_out != NULL) *tot_out = tot;
        if (aux_out != NULL) *aux_out = aux;
        if (sc_out != NULL) *sc_out = sc;
        if (ss_out != NULL) *ss_out = ss;
        if (pk_out != NULL) *pk_out = pk;
    }
    return flags_to_status(sfl);
}

bm_status bm_cpu_acoustics_ambisonics_f32(
    const float *src_audio, const float *src_dirs, const float *euler_zyz,
    const float *decode_mat, float *hoa_out, float *spk_out, float *sh_out,
    float *wigner_d_out, const bm_acoustics_ambisonics_params *params,
    bm_acoustics_info *info)
{
    bm_status st = bm_acoustics_ambisonics_params_check(params);
    if (st != BM_OK) return st;
    if (src_audio == NULL || src_dirs == NULL || hoa_out == NULL) {
        return BM_ERR_ARG;
    }
    if (spk_out != NULL && (decode_mat == NULL || params->n_speakers == 0u)) {
        return BM_ERR_ARG;
    }
    const uint32_t C = (params->order + 1u) * (params->order + 1u);
    const size_t sz_src =
        (size_t)params->batch * params->n_sources * params->n_samples *
        sizeof(float);
    const size_t sz_dir =
        (size_t)params->batch * params->n_sources * 2u * sizeof(float);
    const size_t sz_eul = (size_t)params->batch * 3u * sizeof(float);
    const size_t sz_dec = (size_t)params->n_speakers * C * sizeof(float);
    const size_t sz_hoa =
        (size_t)params->batch * C * params->n_samples * sizeof(float);
    const size_t sz_spk =
        (size_t)params->batch * params->n_speakers * params->n_samples *
        sizeof(float);
    const size_t sz_sh =
        (size_t)params->batch * C * params->n_sources * sizeof(float);
    const size_t sz_wd = (size_t)params->batch * C * C * sizeof(float);
    const ac_ptr_range ins[4] = {
        {src_audio, sz_src},
        {src_dirs, sz_dir},
        {euler_zyz, euler_zyz != NULL ? sz_eul : 0u},
        {decode_mat, (spk_out != NULL && decode_mat != NULL) ? sz_dec : 0u},
    };
    const ac_ptr_range outs[4] = {
        {hoa_out, sz_hoa},
        {spk_out, spk_out != NULL ? sz_spk : 0u},
        {sh_out, sh_out != NULL ? sz_sh : 0u},
        {wigner_d_out, wigner_d_out != NULL ? sz_wd : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_acoustics_cpu_ambisonics_range(
        src_audio, src_dirs, euler_zyz, decode_mat, hoa_out, spk_out, sh_out,
        wigner_d_out, params, 0u, params->batch, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = params->order + 1u;
        info->counts[0] = params->batch;
        info->counts[1] = C;
        info->counts[2] = params->n_sources;
        info->counts[3] = params->n_speakers;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms =
            ssq_rms_d(sc, ss, (size_t)params->batch * C * params->n_samples);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 5: Underwater Split-Step Fourier / Thomson-Chapman Parabolic Equation
// ===========================================================================

typedef struct pe_ctx {
    const float *freqs, *c_profile, *alpha_profile, *psi_init;
    float *tl_out, *psi_out;
    const bm_acoustics_underwater_pe_params *params;
    const ac_fft_plan *plan;
    const float *sponge;
    uint32_t f0, f1, parts;
    _Atomic uint32_t status_flags;
    double part_tot[BM_SME_MAX_THREADS];
    double part_aux[BM_SME_MAX_THREADS];
    double part_sc[BM_SME_MAX_THREADS];
    double part_ss[BM_SME_MAX_THREADS];
    double part_pk[BM_SME_MAX_THREADS];
    int want_stats;
} pe_ctx;

static void pe_worker(void *vctx, uint32_t tid)
{
    pe_ctx *c = (pe_ctx *)vctx;
    const bm_acoustics_underwater_pe_params *p = c->params;
    const uint32_t nz = p->nz, R = p->n_ranges;
    const uint32_t nf = c->f1 - c->f0;
    const uint32_t lo = c->f0 + (uint32_t)((uint64_t)nf * tid / c->parts);
    const uint32_t hi =
        c->f0 + (uint32_t)((uint64_t)nf * (tid + 1u) / c->parts);
    if (lo >= hi) return;

    int slot = -1;
    float *ws = (float *)ac_scratch_alloc(8u * (size_t)nz * sizeof(float), &slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->status_flags, AC_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }
    float *pr = ws;
    float *pi = pr + nz;
    float *sr = pi + nz;
    float *si = sr + nz;
    float *tr = si + nz;
    float *ti = tr + nz;
    float *dr_re = ti + nz;
    float *dr_im = dr_re + nz;

    const float dz = p->dz, dr = p->dr, r0 = p->r0, c_ref = p->c_ref;
    const double dkz = AC_PI / ((double)nz * (double)dz);

    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    for (uint32_t f = lo; f < hi; f++) {
        const float freq = c->freqs[f];
        const double k0 = (AC_TWO_PI * (double)freq) / (double)c_ref;
        const float k0f = (float)k0;

        // Precompute spectral diffraction propagator D(k_z[m]) for m = 1..nz
        for (uint32_t m = 1u; m <= nz; m++) {
            double kz = dkz * (double)m;
            if (p->prop_mode == BM_ACOUSTICS_PE_TAPPERT) {
                double ph = -(double)dr * (kz * kz) / (2.0 * k0);
                dr_re[m - 1u] = (float)cos(ph);
                dr_im[m - 1u] = (float)sin(ph);
            } else {
                // Wide-angle Thomson-Chapman diffraction operator
                double diff = k0 * k0 - kz * kz;
                if (diff >= 0.0) {
                    double ph = (double)dr * (sqrt(diff) - k0);
                    dr_re[m - 1u] = (float)cos(ph);
                    dr_im[m - 1u] = (float)sin(ph);
                } else {
                    double damp = exp(-(double)dr * sqrt(-diff));
                    double ph = -(double)dr * k0;
                    dr_re[m - 1u] = (float)(damp * cos(ph));
                    dr_im[m - 1u] = (float)(damp * sin(ph));
                }
            }
        }

        // Load initial field psi_init[f, nz, 2]
        const float *pin = c->psi_init + (size_t)f * nz * 2u;
        for (uint32_t j = 0u; j < nz; j++) {
            float xr = pin[2u * j + 0u], xi = pin[2u * j + 1u];
            if (!isfinite(xr) || !isfinite(xi)) {
                atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                         memory_order_relaxed);
                goto done_pe;
            }
            pr[j] = xr;
            pi[j] = xi;
        }

        float *tl_f = c->tl_out + (size_t)f * R * nz;

        for (uint32_t step = 0u; step < R; step++) {
            const float *cp =
                p->c_is_2d ? (c->c_profile + (size_t)step * nz) : c->c_profile;
            const float half_dr = 0.5f * dr;

            // 1. Half refraction + attenuation
            for (uint32_t j = 0u; j < nz; j++) {
                float n = c_ref / cp[j];
                float ph;
                if (p->prop_mode == BM_ACOUSTICS_PE_TAPPERT) {
                    ph = k0f * half_dr * 0.5f * (n * n - 1.0f);
                } else {
                    ph = k0f * half_dr * (n - 1.0f);
                }
                float att =
                    c->sponge[j] +
                    (c->alpha_profile != NULL ? c->alpha_profile[j] : 0.0f);
                float damp = att > 0.0f ? expf(-att * half_dr) : 1.0f;
                float cr = damp * cosf(ph), ci = damp * sinf(ph);
                float xr = pr[j], xi = pi[j];
                pr[j] = xr * cr - xi * ci;
                pi[j] = xr * ci + xi * cr;
            }

            // 2. Forward DST-II
            dst2_complex_f32(c->plan, pr, pi, sr, si, tr, ti);

            // 3. Full diffraction step in vertical wavenumber domain
            for (uint32_t m = 0u; m < nz; m++) {
                float xr = sr[m], xi = si[m];
                float cr = dr_re[m], ci = dr_im[m];
                sr[m] = xr * cr - xi * ci;
                si[m] = xr * ci + xi * cr;
            }

            // 4. Inverse DST-III
            dst3_complex_f32(c->plan, sr, si, pr, pi, tr, ti);

            // 5. Second half refraction + attenuation & Transmission Loss
            float r_cur = r0 + (float)(step + 1u) * dr;
            float r_db = 10.0f * log10f(r_cur);
            float *tl_row = tl_f + (size_t)step * nz;
            for (uint32_t j = 0u; j < nz; j++) {
                float n = c_ref / cp[j];
                float ph;
                if (p->prop_mode == BM_ACOUSTICS_PE_TAPPERT) {
                    ph = k0f * half_dr * 0.5f * (n * n - 1.0f);
                } else {
                    ph = k0f * half_dr * (n - 1.0f);
                }
                float att =
                    c->sponge[j] +
                    (c->alpha_profile != NULL ? c->alpha_profile[j] : 0.0f);
                float damp = att > 0.0f ? expf(-att * half_dr) : 1.0f;
                float cr = damp * cosf(ph), ci = damp * sinf(ph);
                float xr = pr[j], xi = pi[j];
                float nr = xr * cr - xi * ci;
                float ni = xr * ci + xi * cr;
                if (!isfinite(nr) || !isfinite(ni)) {
                    atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                             memory_order_relaxed);
                    goto done_pe;
                }
                pr[j] = nr;
                pi[j] = ni;
                float mag = hypot_safe_f32(nr, ni);
                float tl = (mag > 1e-20f) ? (r_db - 20.0f * log10f(mag))
                                          : (r_db + 400.0f);
                if (!isfinite(tl)) {
                    atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                             memory_order_relaxed);
                    goto done_pe;
                }
                tl_row[j] = tl;
                if (c->want_stats) {
                    l_tot += (double)tl;
                    double av = fabs((double)tl);
                    if (av > l_pk) l_pk = av;
                    ssq_add_d(&l_sc, &l_ss, (double)tl);
                }
            }
        }

        if (c->psi_out != NULL) {
            float *po = c->psi_out + (size_t)f * nz * 2u;
            for (uint32_t j = 0u; j < nz; j++) {
                po[2u * j + 0u] = pr[j];
                po[2u * j + 1u] = pi[j];
            }
        }
        if (c->want_stats) {
            double e_fin = 0.0;
            for (uint32_t j = 0u; j < nz; j++) {
                e_fin += ((double)pr[j] * pr[j] + (double)pi[j] * pi[j]) *
                         (double)dz;
            }
            l_aux += e_fin;
        }
    }

done_pe:
    c->part_tot[tid] = l_tot;
    c->part_aux[tid] = l_aux;
    c->part_sc[tid] = l_sc;
    c->part_ss[tid] = l_ss;
    c->part_pk[tid] = l_pk;
    ac_scratch_free(ws, slot);
}

AC_HIDDEN bm_status bm_acoustics_cpu_underwater_pe_range(
    const float *freqs, const float *c_profile, const float *alpha_profile,
    const float *psi_init, float *tl_out, float *psi_out,
    const bm_acoustics_underwater_pe_params *params, uint32_t f0, uint32_t f1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    uint32_t fl = 0u;
    for (uint32_t f = f0; f < f1; f++) {
        if (!isfinite(freqs[f])) fl |= AC_ST_NONFINITE;
        else if (freqs[f] <= 0.0f) fl |= AC_ST_RANGE;
    }
    const size_t cp_n =
        (params->c_is_2d ? (size_t)params->n_ranges : 1u) * params->nz;
    for (size_t i = 0u; i < cp_n; i++) {
        if (!isfinite(c_profile[i])) fl |= AC_ST_NONFINITE;
        else if (c_profile[i] <= 0.0f) fl |= AC_ST_RANGE;
    }
    if (alpha_profile != NULL) {
        for (uint32_t j = 0u; j < params->nz; j++) {
            if (!isfinite(alpha_profile[j])) fl |= AC_ST_NONFINITE;
            else if (alpha_profile[j] < 0.0f) fl |= AC_ST_RANGE;
        }
    }
    if (fl != 0u) return flags_to_status(fl);

    ac_fft_plan plan;
    if (!ac_fft_plan_init(&plan, params->nz)) return BM_ERR_MEMORY;

    float *sponge = (float *)calloc((size_t)params->nz, sizeof(float));
    if (sponge == NULL) {
        ac_fft_plan_free(&plan);
        return BM_ERR_MEMORY;
    }
    if (params->sponge_cells > 0u && params->sponge_alpha > 0.0f) {
        uint32_t z_start = params->nz - params->sponge_cells;
        for (uint32_t j = z_start; j < params->nz; j++) {
            double u = (double)(j - z_start + 1u) / (double)params->sponge_cells;
            double s = sin(0.5 * AC_PI * u);
            sponge[j] = (float)((double)params->sponge_alpha * s * s);
        }
    }

    const uint32_t nf = f1 - f0;
    const uint32_t parts = resolve_threads(params->threads, nf, 1u);
    pe_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.freqs = freqs;
    ctx.c_profile = c_profile;
    ctx.alpha_profile = alpha_profile;
    ctx.psi_init = psi_init;
    ctx.tl_out = tl_out;
    ctx.psi_out = psi_out;
    ctx.params = params;
    ctx.plan = &plan;
    ctx.sponge = sponge;
    ctx.f0 = f0;
    ctx.f1 = f1;
    ctx.parts = parts;
    ctx.want_stats = (tot_out != NULL || sc_out != NULL || pk_out != NULL);
    atomic_init(&ctx.status_flags, 0u);

    if (parts == 1u) {
        pe_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(pe_worker, &ctx, parts);
    }

    uint32_t sfl = atomic_load_explicit(&ctx.status_flags, memory_order_relaxed);
    if (sfl == 0u && ctx.want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < parts; i++) {
            tot += ctx.part_tot[i];
            aux += ctx.part_aux[i];
            if (ctx.part_pk[i] > pk) pk = ctx.part_pk[i];
            ssq_merge_d(&sc, &ss, ctx.part_sc[i], ctx.part_ss[i]);
        }
        if (tot_out != NULL) *tot_out = tot;
        if (aux_out != NULL) *aux_out = aux;
        if (sc_out != NULL) *sc_out = sc;
        if (ss_out != NULL) *ss_out = ss;
        if (pk_out != NULL) *pk_out = pk;
    }

    free(sponge);
    ac_fft_plan_free(&plan);
    return flags_to_status(sfl);
}

bm_status bm_cpu_acoustics_underwater_pe_f32(
    const float *freqs, const float *c_profile, const float *alpha_profile,
    const float *psi_init, float *tl_out, float *psi_out,
    const bm_acoustics_underwater_pe_params *params, bm_acoustics_info *info)
{
    bm_status st = bm_acoustics_underwater_pe_params_check(params);
    if (st != BM_OK) return st;
    if (freqs == NULL || c_profile == NULL || psi_init == NULL ||
        tl_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t sz_f = (size_t)params->n_freqs * sizeof(float);
    const size_t sz_cp =
        (params->c_is_2d ? (size_t)params->n_ranges : 1u) * params->nz *
        sizeof(float);
    const size_t sz_al = (size_t)params->nz * sizeof(float);
    const size_t sz_psi = (size_t)params->n_freqs * params->nz * 2u * sizeof(float);
    const size_t sz_tl =
        (size_t)params->n_freqs * params->n_ranges * params->nz * sizeof(float);
    const ac_ptr_range ins[4] = {
        {freqs, sz_f},
        {c_profile, sz_cp},
        {alpha_profile, alpha_profile != NULL ? sz_al : 0u},
        {psi_init, sz_psi},
    };
    const ac_ptr_range outs[2] = {
        {tl_out, sz_tl},
        {psi_out, psi_out != NULL ? sz_psi : 0u},
    };
    if (check_cpu_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_acoustics_cpu_underwater_pe_range(
        freqs, c_profile, alpha_profile, psi_init, tl_out, psi_out, params, 0u,
        params->n_freqs, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_freqs;
        info->iterations = params->n_ranges;
        info->counts[0] = params->nz;
        info->counts[1] = params->n_ranges;
        info->counts[2] = params->n_freqs;
        info->counts[3] = (uint32_t)params->prop_mode;
        info->total_value =
            tot / (double)((size_t)params->n_freqs * params->n_ranges * params->nz);
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(
            sc, ss, (size_t)params->n_freqs * params->n_ranges * params->nz);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6: Stratified-Medium RK4 Hamiltonian Acoustic Ray Tracing & TL
// ===========================================================================

// Build C^2 natural cubic spline coefficients on uniform grid z_k = k * dz.
// On segment k in [0..n_z-2], u = (z - k*dz) / dz in [0, 1]:
//   c(z)   = a + b*u + c*u^2 + d*u^3
//   c'(z)  = (b + 2*c*u + 3*d*u^2) / dz
//   c''(z) = (2*c + 6*d*u) / dz^2
// Linear profiles yield c = d = 0 identically.
AC_HIDDEN bm_status bm_acoustics_build_c_spline(const float *c_tab,
                                                uint32_t n_z, float *coef4_out)
{
    uint32_t fl = 0u;
    for (uint32_t k = 0u; k < n_z; k++) {
        if (!isfinite(c_tab[k])) fl |= AC_ST_NONFINITE;
        else if (c_tab[k] <= 0.0f) fl |= AC_ST_RANGE;
    }
    if (fl != 0u) return flags_to_status(fl);

    const uint32_t segs = n_z - 1u;
    if (n_z == 2u) {
        coef4_out[0] = c_tab[0];
        coef4_out[1] = c_tab[1] - c_tab[0];
        coef4_out[2] = 0.0f;
        coef4_out[3] = 0.0f;
        return BM_OK;
    }

    double *m2 = (double *)malloc((size_t)n_z * sizeof(double));
    double *cp = (double *)malloc((size_t)n_z * sizeof(double));
    double *dp = (double *)malloc((size_t)n_z * sizeof(double));
    if (m2 == NULL || cp == NULL || dp == NULL) {
        free(m2); free(cp); free(dp);
        return BM_ERR_MEMORY;
    }
    // Natural spline: m2[0] = m2[n_z - 1] = 0; for interior k = 1..n_z-2:
    //   m2[k-1] + 4*m2[k] + m2[k+1] = 6 * (y[k+1] - 2*y[k] + y[k-1])
    m2[0] = 0.0;
    m2[n_z - 1u] = 0.0;
    cp[0] = 0.0;
    dp[0] = 0.0;
    for (uint32_t k = 1u; k < n_z - 1u; k++) {
        double rhs =
            6.0 * ((double)c_tab[k + 1u] - 2.0 * (double)c_tab[k] +
                   (double)c_tab[k - 1u]);
        double denom = 4.0 - cp[k - 1u];
        cp[k] = (k < n_z - 2u) ? (1.0 / denom) : 0.0;
        dp[k] = (rhs - dp[k - 1u]) / denom;
    }
    for (int32_t k = (int32_t)n_z - 2; k >= 1; k--) {
        m2[k] = dp[k] - cp[k] * m2[k + 1];
    }
    for (uint32_t k = 0u; k < segs; k++) {
        double y0 = (double)c_tab[k], y1 = (double)c_tab[k + 1u];
        double mk0 = m2[k], mk1 = m2[k + 1u];
        coef4_out[4u * k + 0u] = (float)y0;
        coef4_out[4u * k + 1u] = (float)((y1 - y0) - (2.0 * mk0 + mk1) / 6.0);
        coef4_out[4u * k + 2u] = (float)(0.5 * mk0);
        coef4_out[4u * k + 3u] = (float)((mk1 - mk0) / 6.0);
    }
    free(m2); free(cp); free(dp);
    return BM_OK;
}

static inline void eval_c_spline(const float *coef4, uint32_t segs, float dz,
                                 float z, float *c_out, float *dc_out,
                                 float *d2c_out)
{
    float z_max = (float)segs * dz;
    float zc = z < 0.0f ? 0.0f : (z > z_max ? z_max : z);
    float s = zc / dz;
    uint32_t k = (uint32_t)floorf(s);
    if (k >= segs) k = segs - 1u;
    float u = s - (float)k;
    const float *cf = coef4 + 4u * k;
    float a = cf[0], b = cf[1], cc = cf[2], d = cf[3];
    float cv = ((d * u + cc) * u + b) * u + a;
    if (cv < 1e-6f) cv = 1e-6f;
    *c_out = cv;
    *dc_out = ((3.0f * d * u + 2.0f * cc) * u + b) / dz;
    *d2c_out = ((6.0f * d * u + 2.0f * cc) / dz) / dz;
}

static inline void ray_rk4_substep(const float *coef4, uint32_t segs, float dz,
                                   float h, float xi_x, float xi_y, float xi_h2,
                                   float *x, float *y, float *z, float *xi_z,
                                   float *q, float *p_dyn, float *tau)
{
    float c1, dc1, d2c1;
    eval_c_spline(coef4, segs, dz, *z, &c1, &dc1, &d2c1);
    float k1x = c1 * xi_x, k1y = c1 * xi_y, k1z = c1 * (*xi_z);
    float k1xz = (-dc1 / c1) / c1;
    float k1q = c1 * (*p_dyn);
    float k1p = -(d2c1 * xi_h2) * (*q);
    float k1t = 1.0f / c1;

    float c2, dc2, d2c2;
    eval_c_spline(coef4, segs, dz, *z + 0.5f * h * k1z, &c2, &dc2, &d2c2);
    float k2x = c2 * xi_x, k2y = c2 * xi_y, k2z = c2 * (*xi_z + 0.5f * h * k1xz);
    float k2xz = (-dc2 / c2) / c2;
    float k2q = c2 * (*p_dyn + 0.5f * h * k1p);
    float k2p = -(d2c2 * xi_h2) * (*q + 0.5f * h * k1q);
    float k2t = 1.0f / c2;

    float c3, dc3, d2c3;
    eval_c_spline(coef4, segs, dz, *z + 0.5f * h * k2z, &c3, &dc3, &d2c3);
    float k3x = c3 * xi_x, k3y = c3 * xi_y, k3z = c3 * (*xi_z + 0.5f * h * k2xz);
    float k3xz = (-dc3 / c3) / c3;
    float k3q = c3 * (*p_dyn + 0.5f * h * k2p);
    float k3p = -(d2c3 * xi_h2) * (*q + 0.5f * h * k2q);
    float k3t = 1.0f / c3;

    float c4, dc4, d2c4;
    eval_c_spline(coef4, segs, dz, *z + h * k3z, &c4, &dc4, &d2c4);
    float k4x = c4 * xi_x, k4y = c4 * xi_y, k4z = c4 * (*xi_z + h * k3xz);
    float k4xz = (-dc4 / c4) / c4;
    float k4q = c4 * (*p_dyn + h * k3p);
    float k4p = -(d2c4 * xi_h2) * (*q + h * k3q);
    float k4t = 1.0f / c4;

    const float h6 = h * (1.0f / 6.0f);
    *x += h6 * (k1x + 2.0f * (k2x + k3x) + k4x);
    *y += h6 * (k1y + 2.0f * (k2y + k3y) + k4y);
    *z += h6 * (k1z + 2.0f * (k2z + k3z) + k4z);
    *xi_z += h6 * (k1xz + 2.0f * (k2xz + k3xz) + k4xz);
    *q += h6 * (k1q + 2.0f * (k2q + k3q) + k4q);
    *p_dyn += h6 * (k1p + 2.0f * (k2p + k3p) + k4p);
    *tau += h6 * (k1t + 2.0f * (k2t + k3t) + k4t);
}

typedef struct ray_ctx {
    const float *coef4, *ray_init;
    float *end_state_out, *traj_out;
    uint32_t *bounces_out;
    const bm_acoustics_ray_trace_params *params;
    uint32_t r0, r1, parts;
    _Atomic uint32_t status_flags;
    double part_tot[BM_SME_MAX_THREADS];
    double part_aux[BM_SME_MAX_THREADS];
    double part_sc[BM_SME_MAX_THREADS];
    double part_ss[BM_SME_MAX_THREADS];
    double part_pk[BM_SME_MAX_THREADS];
    int want_stats;
} ray_ctx;

static void ray_worker(void *vctx, uint32_t tid)
{
    ray_ctx *c = (ray_ctx *)vctx;
    const bm_acoustics_ray_trace_params *p = c->params;
    const uint32_t segs = p->n_z - 1u;
    const float dz = p->dz, ds = p->ds;
    const float z_max = (float)segs * dz;
    const uint32_t n_steps = p->n_steps;
    const uint32_t is3d = (p->dim == 3u) ? 1u : 0u;
    const uint32_t nr = c->r1 - c->r0;
    const uint32_t lo = c->r0 + (uint32_t)((uint64_t)nr * tid / c->parts);
    const uint32_t hi =
        c->r0 + (uint32_t)((uint64_t)nr * (tid + 1u) / c->parts);
    if (lo >= hi) return;

    double l_tot = 0.0, l_aux = 0.0, l_sc = 0.0, l_ss = 0.0, l_pk = 0.0;

    for (uint32_t i = lo; i < hi; i++) {
        const float *ri = c->ray_init + (size_t)i * 5u;
        float x0 = ri[0], y0 = is3d ? ri[1] : 0.0f, z0 = ri[2];
        float th0 = ri[3], ph0 = is3d ? ri[4] : 0.0f;
        float x = x0, y = y0, z = z0;
        float c0, dc0, d2c0;
        eval_c_spline(c->coef4, segs, dz, z, &c0, &dc0, &d2c0);
        float cth = cosf(th0), sth = sinf(th0);
        float cph = is3d ? cosf(ph0) : 1.0f;
        float sph = is3d ? sinf(ph0) : 0.0f;
        float xi_x = (cth * cph) / c0;
        float xi_y = is3d ? ((cth * sph) / c0) : 0.0f;
        float xi_z = sth / c0;
        float xi_h2 = xi_x * xi_x + xi_y * xi_y;
        float q = 0.0f, p_dyn = 1.0f / c0, tau = 0.0f;
        float refl_amp = 1.0f;
        uint32_t n_surf = 0u, n_bot = 0u;

        float *trj =
            c->traj_out != NULL
                ? (c->traj_out + (size_t)i * (n_steps + 1u) * 3u)
                : NULL;
        if (trj != NULL) {
            trj[0] = x; trj[1] = y; trj[2] = z;
        }

        for (uint32_t step = 0u; step < n_steps; step++) {
            float rem = ds;
            for (int sub = 0; sub < 8 && rem > 1e-9f * ds; sub++) {
                float ox = x, oy = y, oz = z, oxz = xi_z, oq = q, op = p_dyn,
                      ot = tau;
                ray_rk4_substep(c->coef4, segs, dz, rem, xi_x, xi_y, xi_h2, &x,
                                &y, &z, &xi_z, &q, &p_dyn, &tau);
                if (z < 0.0f || z > z_max) {
                    float zb = z < 0.0f ? 0.0f : z_max;
                    float denom = z - oz;
                    float frac = (fabsf(denom) > 1e-12f)
                                     ? ((zb - oz) / denom)
                                     : 0.0f;
                    if (frac < 0.0f) frac = 0.0f;
                    if (frac > 1.0f) frac = 1.0f;
                    float h1 = rem * frac;
                    x = ox; y = oy; z = oz; xi_z = oxz; q = oq; p_dyn = op;
                    tau = ot;
                    if (h1 > 0.0f) {
                        ray_rk4_substep(c->coef4, segs, dz, h1, xi_x, xi_y,
                                        xi_h2, &x, &y, &z, &xi_z, &q, &p_dyn,
                                        &tau);
                    }
                    z = zb;
                    if (zb == 0.0f) {
                        if (xi_z < 0.0f) xi_z = -xi_z;
                        n_surf++;
                        refl_amp *= p->refl_surf;
                    } else {
                        if (xi_z > 0.0f) xi_z = -xi_z;
                        n_bot++;
                        refl_amp *= p->refl_bot;
                    }
                    rem -= h1;
                } else {
                    rem = 0.0f;
                }
            }
            if (z < 0.0f) z = 0.0f;
            if (z > z_max) z = z_max;
            if (trj != NULL) {
                trj[3u * (step + 1u) + 0u] = x;
                trj[3u * (step + 1u) + 1u] = y;
                trj[3u * (step + 1u) + 2u] = z;
            }
        }

        // Compute geometric-spreading Transmission Loss
        float c_end, dc_e, d2c_e;
        eval_c_spline(c->coef4, segs, dz, z, &c_end, &dc_e, &d2c_e);
        float r_horiz = hypot_safe_f32(x - x0, y - y0);
        float s_tot = (float)n_steps * ds;
        float q_eff = fabsf(q) > p->q_min ? fabsf(q) : p->q_min;
        float r_eff = r_horiz > p->q_min ? r_horiz : p->q_min;
        float cos_eff = fabsf(cth) > 1e-6f ? fabsf(cth) : 1e-6f;
        float spread = sqrtf(c_end / c0) * sqrtf(cos_eff / r_eff) / sqrtf(q_eff);
        float att = p->vol_atten > 0.0f ? expf(-p->vol_atten * s_tot) : 1.0f;
        float amp = refl_amp * att * spread;
        float tl_db = (amp > 1e-20f) ? (-20.0f * log10f(amp)) : 400.0f;

        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(xi_z) ||
            !isfinite(tau) || !isfinite(tl_db)) {
            atomic_fetch_or_explicit(&c->status_flags, AC_ST_NONFINITE,
                                     memory_order_relaxed);
            return;
        }
        float *eo = c->end_state_out + (size_t)i * 8u;
        eo[0] = x; eo[1] = y; eo[2] = z;
        eo[3] = xi_x; eo[4] = xi_y; eo[5] = xi_z;
        eo[6] = tau; eo[7] = tl_db;
        if (c->bounces_out != NULL) {
            c->bounces_out[2u * i + 0u] = n_surf;
            c->bounces_out[2u * i + 1u] = n_bot;
        }
        if (c->want_stats) {
            l_tot += (double)tl_db;
            l_aux += (double)(n_surf + n_bot);
            double av = fabs((double)tl_db);
            if (av > l_pk) l_pk = av;
            ssq_add_d(&l_sc, &l_ss, (double)tl_db);
        }
    }

    c->part_tot[tid] = l_tot;
    c->part_aux[tid] = l_aux;
    c->part_sc[tid] = l_sc;
    c->part_ss[tid] = l_ss;
    c->part_pk[tid] = l_pk;
}

AC_HIDDEN bm_status bm_acoustics_cpu_ray_trace_range(
    const float *c_tab, const float *ray_init, float *end_state_out,
    uint32_t *bounces_out, float *traj_out,
    const bm_acoustics_ray_trace_params *params, uint32_t r0, uint32_t r1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    const float z_max = (float)(params->n_z - 1u) * params->dz;
    uint32_t fl = 0u;
    for (uint32_t k = 0u; k < params->n_z; k++) {
        if (!isfinite(c_tab[k])) fl |= AC_ST_NONFINITE;
        else if (c_tab[k] <= 0.0f) fl |= AC_ST_RANGE;
    }
    for (uint32_t i = r0; i < r1; i++) {
        const float *ri = ray_init + (size_t)i * 5u;
        for (int j = 0; j < 5; j++) {
            if (!isfinite(ri[j])) fl |= AC_ST_NONFINITE;
        }
        if (isfinite(ri[2]) && (ri[2] < 0.0f || ri[2] > z_max)) {
            fl |= AC_ST_RANGE;
        }
    }
    if (fl != 0u) return flags_to_status(fl);

    float *coef4 =
        (float *)malloc((size_t)(params->n_z - 1u) * 4u * sizeof(float));
    if (coef4 == NULL) return BM_ERR_MEMORY;
    bm_status st = bm_acoustics_build_c_spline(c_tab, params->n_z, coef4);
    if (st != BM_OK) {
        free(coef4);
        return st;
    }

    const uint32_t nr = r1 - r0;
    const uint32_t parts = resolve_threads(params->threads, nr, 64u);
    ray_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.coef4 = coef4;
    ctx.ray_init = ray_init;
    ctx.end_state_out = end_state_out;
    ctx.bounces_out = bounces_out;
    ctx.traj_out = traj_out;
    ctx.params = params;
    ctx.r0 = r0;
    ctx.r1 = r1;
    ctx.parts = parts;
    ctx.want_stats = (tot_out != NULL || sc_out != NULL || pk_out != NULL);
    atomic_init(&ctx.status_flags, 0u);

    if (parts == 1u) {
        ray_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(ray_worker, &ctx, parts);
    }

    uint32_t sfl = atomic_load_explicit(&ctx.status_flags, memory_order_relaxed);
    if (sfl == 0u && ctx.want_stats) {
        double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < parts; i++) {
            tot += ctx.part_tot[i];
            aux += ctx.part_aux[i];
            if (ctx.part_pk[i] > pk) pk = ctx.part_pk[i];
            ssq_merge_d(&sc, &ss, ctx.part_sc[i], ctx.part_ss[i]);
        }
        if (tot_out != NULL) *tot_out = tot;
        if (aux_out != NULL) *aux_out = aux;
        if (sc_out != NULL) *sc_out = sc;
        if (ss_out != NULL) *ss_out = ss;
        if (pk_out != NULL) *pk_out = pk;
    }

    free(coef4);
    return flags_to_status(sfl);
}

bm_status bm_cpu_acoustics_ray_trace_f32(
    const float *c_tab, const float *ray_init, float *end_state_out,
    uint32_t *bounces_out, float *traj_out,
    const bm_acoustics_ray_trace_params *params, bm_acoustics_info *info)
{
    bm_status st = bm_acoustics_ray_trace_params_check(params);
    if (st != BM_OK) return st;
    if (c_tab == NULL || ray_init == NULL || end_state_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t sz_ct = (size_t)params->n_z * sizeof(float);
    const size_t sz_ri = (size_t)params->n_rays * 5u * sizeof(float);
    const size_t sz_eo = (size_t)params->n_rays * 8u * sizeof(float);
    const size_t sz_bo = (size_t)params->n_rays * 2u * sizeof(uint32_t);
    uint64_t trj_b64 = (uint64_t)params->n_rays *
                       ((uint64_t)params->n_steps + 1ull) * 12ull;
    if (traj_out != NULL &&
        (trj_b64 > (uint64_t)UINT32_MAX || trj_b64 > AC_MAX_RAM_BYTES)) {
        return BM_ERR_RANGE;
    }
    const ac_ptr_range ins[2] = {
        {c_tab, sz_ct},
        {ray_init, sz_ri},
    };
    const ac_ptr_range outs[3] = {
        {end_state_out, sz_eo},
        {bounces_out, bounces_out != NULL ? sz_bo : 0u},
        {traj_out, traj_out != NULL ? (size_t)trj_b64 : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_acoustics_cpu_ray_trace_range(
        c_tab, ray_init, end_state_out, bounces_out, traj_out, params, 0u,
        params->n_rays, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_rays;
        info->iterations = params->n_steps;
        info->counts[0] = params->n_rays;
        info->counts[1] = params->n_steps;
        info->counts[2] = params->n_z;
        info->counts[3] = params->dim;
        info->total_value = tot / (double)params->n_rays;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, params->n_rays);
        info->output_peak = pk;
    }
    return BM_OK;
}
