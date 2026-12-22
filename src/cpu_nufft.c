// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/nufft.h>

#include "sme_pool.h"

#define NUFFT_HIDDEN __attribute__((visibility("hidden")))
#define NUFFT_NOINLINE __attribute__((noinline))

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define NUFFT_TWO_PI (2.0 * M_PI)
#define NUFFT_INV_TWO_PI (1.0 / (2.0 * M_PI))
#define NUFFT_C8 0.70710678118654752440084436210484904f
#define NUFFT_CZT_LOG_LIMIT 80.0
#define NUFFT_CONT_LUT_N 512u
#define NUFFT_GL_N 32u

// ---------------------------------------------------------------------------
// Core Detection, Overflow, Alignment, and pthread_key_t Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_nufft_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_nufft_pcores = 2u;

static void nufft_detect_pcores(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        g_nufft_pcores = 2u;
        return;
    }
    uint32_t c = (uint32_t)raw;
    if (c > BM_NUFFT_MAX_THREADS) c = BM_NUFFT_MAX_THREADS;
    g_nufft_pcores = c;
}

static uint32_t nufft_pcores(void)
{
    pthread_once(&g_nufft_pcores_once, nufft_detect_pcores);
    return g_nufft_pcores;
}

NUFFT_HIDDEN uint32_t bm_nufft_resolve_threads(uint32_t requested)
{
    const uint32_t pc = nufft_pcores();
    if (requested == 0u) return pc;
    return requested < pc ? requested : pc;
}

typedef struct nufft_tls_buf {
    void *ptr;
    size_t cap;
} nufft_tls_buf;

static pthread_once_t g_nufft_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_nufft_tls_key;

static void nufft_tls_destroy(void *p)
{
    nufft_tls_buf *b = (nufft_tls_buf *)p;
    if (b != NULL) {
        free(b->ptr);
        free(b);
    }
}

static void nufft_tls_init(void)
{
    (void)pthread_key_create(&g_nufft_tls_key, nufft_tls_destroy);
}

static void *nufft_tls_acquire(size_t bytes)
{
    pthread_once(&g_nufft_tls_once, nufft_tls_init);
    nufft_tls_buf *b = (nufft_tls_buf *)pthread_getspecific(g_nufft_tls_key);
    if (b == NULL) {
        b = (nufft_tls_buf *)calloc(1u, sizeof(nufft_tls_buf));
        if (b == NULL) return NULL;
        if (pthread_setspecific(g_nufft_tls_key, b) != 0) {
            free(b);
            return NULL;
        }
    }
    const size_t need = bytes > 64u ? bytes : 64u;
    if (need > b->cap) {
        void *np = NULL;
        if (posix_memalign(&np, 64u, need) != 0 || np == NULL) return NULL;
        free(b->ptr);
        b->ptr = np;
        b->cap = need;
    }
    return b->ptr;
}

static void *nufft_aligned_alloc(size_t bytes)
{
    void *p = NULL;
    const size_t sz = bytes > 64u ? bytes : 64u;
    if (posix_memalign(&p, 64u, sz) != 0) return NULL;
    return p;
}

static inline int nufft_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int nufft_is_pow2_u32(uint32_t n)
{
    return n != 0u && (n & (n - 1u)) == 0u;
}

static inline uint32_t nufft_next_pow2_u32(uint32_t n)
{
    if (n <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < n) {
        if (p >= (1u << 31)) return 0u;
        p <<= 1;
    }
    return p;
}

static inline int nufft_ranges_overlap(const void *a, size_t a_bytes,
                                       const void *b, size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) return 0;
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

static inline int nufft_valid_width(uint32_t w)
{
    return w == 4u || w == 6u || w == 8u || w == 10u || w == 12u;
}

static inline uint32_t nufft_resolve_width(uint32_t w)
{
    return w == 0u ? BM_NUFFT_DEFAULT_WIDTH : w;
}

static inline int nufft_valid_sign(bm_nufft_sign s)
{
    return s == BM_NUFFT_SIGN_POS || s == BM_NUFFT_SIGN_NEG;
}

// ---------------------------------------------------------------------------
// Public Pure Validation & Sizing Helpers
// ---------------------------------------------------------------------------

bm_status bm_nufft_params_check(const bm_nufft_params *params,
                                uint32_t allowed_flags, int allow_type3_hints)
{
    if (params == NULL) return BM_OK;
    if (params->reserved != 0u) return BM_ERR_ARG;
    if ((params->flags & ~allowed_flags) != 0u) return BM_ERR_ARG;
    if (params->threads > BM_NUFFT_MAX_THREADS) return BM_ERR_RANGE;
    if (params->kernel_width != 0u && !nufft_valid_width(params->kernel_width)) {
        return BM_ERR_RANGE;
    }
    if (!allow_type3_hints) {
        if (params->type3_nf_x != 0u || params->type3_nf_y != 0u) {
            return BM_ERR_ARG;
        }
    } else {
        if (params->type3_nf_x != 0u) {
            if (!nufft_is_pow2_u32(params->type3_nf_x) ||
                params->type3_nf_x < 32u ||
                params->type3_nf_x > BM_NUFFT_MAX_TYPE3_1D) {
                return BM_ERR_RANGE;
            }
        }
        if (params->type3_nf_y != 0u) {
            if (!nufft_is_pow2_u32(params->type3_nf_y) ||
                params->type3_nf_y < 32u ||
                params->type3_nf_y > BM_NUFFT_MAX_TYPE3_2D) {
                return BM_ERR_RANGE;
            }
        }
    }
    return BM_OK;
}

bm_status bm_nufft_recon_params_check(const bm_nufft_recon_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->reserved != 0u) return BM_ERR_ARG;
    const uint32_t allowed = BM_NUFFT_FLAG_FFT_ORDER |
                             BM_NUFFT_FLAG_PER_BATCH_COORDS |
                             BM_NUFFT_FLAG_RECON_FIXED_ITERS;
    if ((params->flags & ~allowed) != 0u) return BM_ERR_ARG;
    // Strict NONFINITE > RANGE priority on float parameters
    if (!isfinite(params->lambda) || !isfinite(params->cg_tol)) {
        return BM_ERR_NONFINITE;
    }
    if (params->threads > BM_NUFFT_MAX_THREADS) return BM_ERR_RANGE;
    if (params->kernel_width != 0u && !nufft_valid_width(params->kernel_width)) {
        return BM_ERR_RANGE;
    }
    if (params->pm_iters > BM_NUFFT_MAX_PM_ITERS ||
        params->cg_iters > BM_NUFFT_MAX_CG_ITERS ||
        params->lambda < 0.0f || params->cg_tol < 0.0f ||
        params->cg_tol > 0.5f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

uint32_t bm_nufft_fine_len(uint32_t n, uint32_t kernel_width)
{
    if (n == 0u || n > BM_NUFFT_MAX_1D) return 0u;
    const uint32_t w = nufft_resolve_width(kernel_width);
    if (!nufft_valid_width(w)) return 0u;
    uint32_t target = 2u * n;
    if (target < 16u) target = 16u;
    if (target < w + 4u) target = w + 4u;
    return nufft_next_pow2_u32(target);
}

uint32_t bm_nufft_czt_fft_len(uint32_t n_in, uint32_t n_out)
{
    if (n_in == 0u || n_out == 0u || n_in > BM_NUFFT_MAX_CZT_LEN ||
        n_out > BM_NUFFT_MAX_CZT_LEN) {
        return 0u;
    }
    const uint64_t need = (uint64_t)n_in + (uint64_t)n_out - 1ull;
    if (need > (uint64_t)BM_NUFFT_MAX_CZT_FFT) return 0u;
    uint32_t L = nufft_next_pow2_u32((uint32_t)need);
    if (L < 16u) L = 16u;
    if (L > BM_NUFFT_MAX_CZT_FFT) return 0u;
    return L;
}

double bm_nufft_es_beta(uint32_t kernel_width)
{
    const uint32_t w = nufft_resolve_width(kernel_width);
    if (!nufft_valid_width(w)) return 0.0;
    return 2.30 * (double)w;
}

// ---------------------------------------------------------------------------
// Exponential-of-Semicircle (ES) Kernel Horner Tables & 32-Pt GL Quadrature
// ---------------------------------------------------------------------------

typedef struct nufft_es_table {
    uint32_t w;
    uint32_t deg;
    uint32_t w_pad;
    // Transposed [k * w_pad + r] monomial Horner coeffs on t = 2*u - 1 in [-1,1]
    float coeffs[16 * 12];
    // Continuous 1 / psi_hat(xi) LUT on xi in [0, pi*w/4] for Type-3
    float inv_cont_lut[NUFFT_CONT_LUT_N + 1u];
} nufft_es_table;

static pthread_once_t g_es_once = PTHREAD_ONCE_INIT;
static double g_gl_theta[NUFFT_GL_N];
static double g_gl_weight[NUFFT_GL_N];
static double g_gl_cos[NUFFT_GL_N];
static double g_gl_sin[NUFFT_GL_N];
static nufft_es_table g_es_tables[5]; // indices 0..4 for w = 4, 6, 8, 10, 12

static inline uint32_t es_width_index(uint32_t w)
{
    return (w - 4u) >> 1;
}

static void init_gl32_and_es_tables(void)
{
    // 32-point Gauss-Legendre nodes/weights mapped onto [0, pi/2]
    const int n = (int)NUFFT_GL_N;
    for (int i = 1; i <= n; i++) {
        double z = cos(M_PI * ((double)i - 0.25) / ((double)n + 0.5));
        double pp = 1.0;
        for (int it = 0; it < 32; it++) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; j++) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * (double)j - 1.0) * z * p2 -
                      ((double)j - 1.0) * p3) /
                     (double)j;
            }
            pp = (double)n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) < 1e-16) break;
        }
        const double th = 0.25 * M_PI * (z + 1.0);
        const double wt = 0.25 * M_PI * (2.0 / ((1.0 - z * z) * pp * pp));
        g_gl_theta[i - 1] = th;
        g_gl_weight[i - 1] = wt;
        g_gl_cos[i - 1] = cos(th);
        g_gl_sin[i - 1] = sin(th);
    }

    const uint32_t widths[5] = {4u, 6u, 8u, 10u, 12u};
    for (int wi = 0; wi < 5; wi++) {
        const uint32_t w = widths[wi];
        const uint32_t deg = w + 2u;
        const uint32_t m = deg + 1u;
        const uint32_t w_pad = (w + 3u) & ~3u;
        const double beta = 2.30 * (double)w;
        nufft_es_table *tb = &g_es_tables[wi];
        memset(tb, 0, sizeof *tb);
        tb->w = w;
        tb->deg = deg;
        tb->w_pad = w_pad;

        double T[16][16];
        memset(T, 0, sizeof T);
        T[0][0] = 1.0;
        T[1][1] = 1.0;
        for (uint32_t j = 2u; j < m; j++) {
            for (uint32_t k = 0u; k < m; k++) {
                if (k > 0u) T[j][k] += 2.0 * T[j - 1u][k - 1u];
                T[j][k] -= T[j - 2u][k];
            }
        }

        const double half_w = 0.5 * (double)w;
        const int half_wi = (int)(w >> 1);
        for (uint32_t r = 0u; r < w; r++) {
            double vals[16];
            for (uint32_t k = 0u; k < m; k++) {
                const double t = cos(M_PI * ((double)k + 0.5) / (double)m);
                const double u = 0.5 * (t + 1.0);
                const double z = ((double)((int)r - half_wi + 1) - u) / half_w;
                if (fabs(z) <= 1.0) {
                    const double rad = 1.0 - z * z;
                    vals[k] = exp(beta * (sqrt(rad > 0.0 ? rad : 0.0) - 1.0));
                } else {
                    vals[k] = 0.0;
                }
            }
            double cheb[16];
            for (uint32_t j = 0u; j < m; j++) {
                double s = 0.0;
                for (uint32_t k = 0u; k < m; k++) {
                    s += vals[k] *
                         cos(M_PI * (double)j * ((double)k + 0.5) / (double)m);
                }
                cheb[j] = (2.0 / (double)m) * s;
            }
            cheb[0] *= 0.5;
            for (uint32_t k = 0u; k < m; k++) {
                double pk = 0.0;
                for (uint32_t j = 0u; j < m; j++) pk += cheb[j] * T[j][k];
                tb->coeffs[k * w_pad + r] = (float)pk;
            }
        }

        // Precompute continuous 1 / psi_hat(xi) on [0, pi*w/4]
        double gl_ker[NUFFT_GL_N];
        for (uint32_t q = 0u; q < NUFFT_GL_N; q++) {
            gl_ker[q] = (double)w * g_gl_weight[q] *
                        exp(beta * (g_gl_sin[q] - 1.0)) * g_gl_sin[q];
        }
        const double xi_max = 0.25 * M_PI * (double)w;
        for (uint32_t i = 0u; i <= NUFFT_CONT_LUT_N; i++) {
            const double xi = xi_max * ((double)i / (double)NUFFT_CONT_LUT_N);
            double s = 0.0;
            for (uint32_t q = 0u; q < NUFFT_GL_N; q++) {
                s += gl_ker[q] * cos(xi * g_gl_cos[q]);
            }
            tb->inv_cont_lut[i] = (float)(1.0 / s);
        }
    }
}

static const nufft_es_table *get_es_table(uint32_t w)
{
    pthread_once(&g_es_once, init_gl32_and_es_tables);
    return &g_es_tables[es_width_index(w)];
}

NUFFT_HIDDEN const float *bm_nufft_es_horner_coeffs(uint32_t w,
                                                    uint32_t *deg_out,
                                                    uint32_t *w_pad_out)
{
    const nufft_es_table *tb = get_es_table(w);
    if (deg_out != NULL) *deg_out = tb->deg;
    if (w_pad_out != NULL) *w_pad_out = tb->w_pad;
    return tb->coeffs;
}

NUFFT_HIDDEN const float *bm_nufft_es_cont_inv_lut(uint32_t w, uint32_t *n_out)
{
    const nufft_es_table *tb = get_es_table(w);
    if (n_out != NULL) *n_out = NUFFT_CONT_LUT_N;
    return tb->inv_cont_lut;
}

// Builds exact 1 / psi_hat(k) for k in [-floor(n/2), ceil(n/2)-1] on fine grid
// nf, stored in centered order (index m -> k = m - floor(n/2)) when fft_order
// == 0, or in wrap-around FFT order when fft_order != 0.
NUFFT_HIDDEN void bm_nufft_build_deconv_1d(uint32_t n, uint32_t nf, uint32_t w,
                                           int fft_order, float *inv_phi_out)
{
    pthread_once(&g_es_once, init_gl32_and_es_tables);
    const double beta = 2.30 * (double)w;
    double gl_ker[NUFFT_GL_N];
    for (uint32_t q = 0u; q < NUFFT_GL_N; q++) {
        gl_ker[q] = (double)w * g_gl_weight[q] *
                    exp(beta * (g_gl_sin[q] - 1.0)) * g_gl_sin[q];
    }
    const int half_n = (int)(n >> 1);
    const int pos_n = (int)((n + 1u) >> 1);
    const double xi_step = M_PI * (double)w / (double)nf;
    for (uint32_t m = 0u; m < n; m++) {
        int k;
        if (!fft_order) {
            k = (int)m - half_n;
        } else {
            k = ((int)m < pos_n) ? (int)m : ((int)m - (int)n);
        }
        const double xi = xi_step * fabs((double)k);
        double s = 0.0;
        for (uint32_t q = 0u; q < NUFFT_GL_N; q++) {
            s += gl_ker[q] * cos(xi * g_gl_cos[q]);
        }
        inv_phi_out[m] = (float)(1.0 / s);
    }
}

// Evaluates w ES kernel weights using pure NEON monomial Horner FMA in t=2u-1.
static inline void eval_es_weights(const nufft_es_table *tb, float u,
                                   float *w_out)
{
    const float t = 2.0f * u - 1.0f;
    const float32x4_t vt = vdupq_n_f32(t);
    const float32x4_t vz = vdupq_n_f32(0.0f);
    const float *C = tb->coeffs;
    const uint32_t deg = tb->deg;
    const uint32_t wp = tb->w_pad;
    if (wp == 4u) {
        float32x4_t a0 = vld1q_f32(C + deg * 4u);
        for (int k = (int)deg - 1; k >= 0; k--) {
            a0 = vfmaq_f32(vld1q_f32(C + (uint32_t)k * 4u), a0, vt);
        }
        vst1q_f32(w_out, vmaxq_f32(a0, vz));
    } else if (wp == 8u) {
        float32x4_t a0 = vld1q_f32(C + deg * 8u);
        float32x4_t a1 = vld1q_f32(C + deg * 8u + 4u);
        for (int k = (int)deg - 1; k >= 0; k--) {
            const float *row = C + (uint32_t)k * 8u;
            a0 = vfmaq_f32(vld1q_f32(row), a0, vt);
            a1 = vfmaq_f32(vld1q_f32(row + 4u), a1, vt);
        }
        vst1q_f32(w_out, vmaxq_f32(a0, vz));
        vst1q_f32(w_out + 4u, vmaxq_f32(a1, vz));
    } else {
        float32x4_t a0 = vld1q_f32(C + deg * 12u);
        float32x4_t a1 = vld1q_f32(C + deg * 12u + 4u);
        float32x4_t a2 = vld1q_f32(C + deg * 12u + 8u);
        for (int k = (int)deg - 1; k >= 0; k--) {
            const float *row = C + (uint32_t)k * 12u;
            a0 = vfmaq_f32(vld1q_f32(row), a0, vt);
            a1 = vfmaq_f32(vld1q_f32(row + 4u), a1, vt);
            a2 = vfmaq_f32(vld1q_f32(row + 8u), a2, vt);
        }
        vst1q_f32(w_out, vmaxq_f32(a0, vz));
        vst1q_f32(w_out + 4u, vmaxq_f32(a1, vz));
        vst1q_f32(w_out + 8u, vmaxq_f32(a2, vz));
    }
}

// Exact double-precision periodic coordinate reduction x -> p in [0, nf).
static inline double wrap_to_grid(float x, uint32_t nf)
{
    double t = (double)x * NUFFT_INV_TWO_PI;
    t -= floor(t);
    if (t < 0.0 || t >= 1.0) t = 0.0;
    double p = t * (double)nf;
    if (p >= (double)nf) p = 0.0;
    return p;
}

// Exact double-precision phase cos/sin mod 2*pi for arbitrary angle in radians.
static inline void sincos_mod2pi(double angle, double *c_out, double *s_out)
{
    double turns = angle * NUFFT_INV_TWO_PI;
    turns -= floor(turns);
    const double rad = turns * NUFFT_TWO_PI;
    *c_out = cos(rad);
    *s_out = sin(rad);
}

// Overflow-free complex peak magnitude |re, im| in double + finiteness check.
static bm_status check_finite_and_peak_c32(const float *buf, size_t n_cpx,
                                           double *peak_out)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n_cpx; i++) {
        const float re = buf[2u * i];
        const float im = buf[2u * i + 1u];
        if (!isfinite(re) || !isfinite(im)) return BM_ERR_NONFINITE;
        const double ar = fabs((double)re);
        const double ai = fabs((double)im);
        const double m = ar > ai ? ar : ai;
        if (m > mx) mx = m;
    }
    if (peak_out != NULL) {
        if (mx == 0.0) {
            *peak_out = 0.0;
        } else {
            double best_s2 = 0.0;
            for (size_t i = 0u; i < n_cpx; i++) {
                const double xr = (double)buf[2u * i] / mx;
                const double xi = (double)buf[2u * i + 1u] / mx;
                const double s2 = xr * xr + xi * xi;
                if (s2 > best_s2) best_s2 = s2;
            }
            *peak_out = mx * sqrt(best_s2);
        }
    }
    return BM_OK;
}

static bm_status check_finite_f32(const float *buf, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(buf[i])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

static bm_status check_weights_nonneg_f32(const float *w, size_t n)
{
    int has_neg = 0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(w[i])) return BM_ERR_NONFINITE;
        if (w[i] < 0.0f) has_neg = 1;
    }
    return has_neg ? BM_ERR_RANGE : BM_OK;
}

// ---------------------------------------------------------------------------
// Self-Contained Pure Normal-Mode ARM64 NEON Power-of-Two Stockham FFT
// ---------------------------------------------------------------------------

typedef struct cpu_fft1d_plan {
    uint32_t n;
    int inv;
    uint32_t nstages;
    uint32_t rad[12];
    uint32_t tw_off[12];
    float *tw_re;
    float *tw_im;
} cpu_fft1d_plan;

static void cpu_fft1d_free(cpu_fft1d_plan *p)
{
    free(p->tw_re);
    free(p->tw_im);
    memset(p, 0, sizeof *p);
}

static bm_status cpu_fft1d_init(cpu_fft1d_plan *p, uint32_t n, int inv)
{
    memset(p, 0, sizeof *p);
    p->n = n;
    p->inv = inv ? 1 : 0;
    uint32_t rem = (uint32_t)__builtin_ctz(n);
    uint32_t ns = 0u;
    while (rem > 0u) {
        if (rem >= 3u && rem != 4u) {
            p->rad[ns++] = 8u;
            rem -= 3u;
        } else if (rem >= 2u) {
            p->rad[ns++] = 4u;
            rem -= 2u;
        } else {
            p->rad[ns++] = 2u;
            rem -= 1u;
        }
    }
    p->nstages = ns;
    size_t tot = 0u;
    uint32_t m = 1u;
    for (uint32_t st = 0u; st < ns; st++) {
        p->tw_off[st] = (uint32_t)tot;
        if (st > 0u) tot += (size_t)(p->rad[st] - 1u) * m;
        m *= p->rad[st];
    }
    if (tot > 0u) {
        p->tw_re = (float *)nufft_aligned_alloc(tot * sizeof(float));
        p->tw_im = (float *)nufft_aligned_alloc(tot * sizeof(float));
        if (p->tw_re == NULL || p->tw_im == NULL) {
            cpu_fft1d_free(p);
            return BM_ERR_MEMORY;
        }
        const double sign = inv ? 1.0 : -1.0;
        m = 1u;
        for (uint32_t st = 0u; st < ns; st++) {
            const uint32_t rad = p->rad[st];
            if (st > 0u) {
                const uint32_t off = p->tw_off[st];
                const double base = sign * NUFFT_TWO_PI / (double)(m * rad);
                for (uint32_t q = 1u; q < rad; q++) {
                    for (uint32_t r = 0u; r < m; r++) {
                        const double ang = base * (double)(r * q);
                        p->tw_re[off + (q - 1u) * m + r] = (float)cos(ang);
                        p->tw_im[off + (q - 1u) * m + r] = (float)sin(ang);
                    }
                }
            }
            m *= rad;
        }
    }
    return BM_OK;
}

static inline void cpx_mul_f32(float ar, float ai, float br, float bi,
                               float *or_, float *oi)
{
    *or_ = fmaf(ar, br, -ai * bi);
    *oi = fmaf(ar, bi, ai * br);
}

static inline void radix4_f32(float *r0, float *i0, float *r1, float *i1,
                              float *r2, float *i2, float *r3, float *i3,
                              int inv)
{
    const float a0r = *r0 + *r2, a0i = *i0 + *i2;
    const float a1r = *r0 - *r2, a1i = *i0 - *i2;
    const float a2r = *r1 + *r3, a2i = *i1 + *i3;
    const float a3r = *r1 - *r3, a3i = *i1 - *i3;
    *r0 = a0r + a2r;
    *i0 = a0i + a2i;
    *r2 = a0r - a2r;
    *i2 = a0i - a2i;
    if (!inv) {
        *r1 = a1r + a3i;
        *i1 = a1i - a3r;
        *r3 = a1r - a3i;
        *i3 = a1i + a3r;
    } else {
        *r1 = a1r - a3i;
        *i1 = a1i + a3r;
        *r3 = a1r + a3i;
        *i3 = a1i - a3r;
    }
}

static inline void radix8_f32(float r[8], float i[8], int inv)
{
    float ar0 = r[0], ai0 = i[0], ar1 = r[2], ai1 = i[2];
    float ar2 = r[4], ai2 = i[4], ar3 = r[6], ai3 = i[6];
    radix4_f32(&ar0, &ai0, &ar1, &ai1, &ar2, &ai2, &ar3, &ai3, inv);
    float br0 = r[1], bi0 = i[1], br1 = r[3], bi1 = i[3];
    float br2 = r[5], bi2 = i[5], br3 = r[7], bi3 = i[7];
    radix4_f32(&br0, &bi0, &br1, &bi1, &br2, &bi2, &br3, &bi3, inv);
    r[0] = ar0 + br0; i[0] = ai0 + bi0;
    r[4] = ar0 - br0; i[4] = ai0 - bi0;
    float t1r, t1i, t2r, t2i, t3r, t3i;
    if (!inv) {
        t1r = (br1 + bi1) * NUFFT_C8;  t1i = (bi1 - br1) * NUFFT_C8;
        t2r = bi2;                     t2i = -br2;
        t3r = (bi3 - br3) * NUFFT_C8;  t3i = -(br3 + bi3) * NUFFT_C8;
    } else {
        t1r = (br1 - bi1) * NUFFT_C8;  t1i = (br1 + bi1) * NUFFT_C8;
        t2r = -bi2;                    t2i = br2;
        t3r = -(br3 + bi3) * NUFFT_C8; t3i = (br3 - bi3) * NUFFT_C8;
    }
    r[1] = ar1 + t1r; i[1] = ai1 + t1i;
    r[5] = ar1 - t1r; i[5] = ai1 - t1i;
    r[2] = ar2 + t2r; i[2] = ai2 + t2i;
    r[6] = ar2 - t2r; i[6] = ai2 - t2i;
    r[3] = ar3 + t3r; i[3] = ai3 + t3i;
    r[7] = ar3 - t3r; i[7] = ai3 - t3i;
}

// 4-way NEON split-complex radix-4 butterfly
static inline void radix4_neon(float32x4_t *r0, float32x4_t *i0,
                               float32x4_t *r1, float32x4_t *i1,
                               float32x4_t *r2, float32x4_t *i2,
                               float32x4_t *r3, float32x4_t *i3, int inv)
{
    const float32x4_t a0r = vaddq_f32(*r0, *r2), a0i = vaddq_f32(*i0, *i2);
    const float32x4_t a1r = vsubq_f32(*r0, *r2), a1i = vsubq_f32(*i0, *i2);
    const float32x4_t a2r = vaddq_f32(*r1, *r3), a2i = vaddq_f32(*i1, *i3);
    const float32x4_t a3r = vsubq_f32(*r1, *r3), a3i = vsubq_f32(*i1, *i3);
    *r0 = vaddq_f32(a0r, a2r);
    *i0 = vaddq_f32(a0i, a2i);
    *r2 = vsubq_f32(a0r, a2r);
    *i2 = vsubq_f32(a0i, a2i);
    if (!inv) {
        *r1 = vaddq_f32(a1r, a3i);
        *i1 = vsubq_f32(a1i, a3r);
        *r3 = vsubq_f32(a1r, a3i);
        *i3 = vaddq_f32(a1i, a3r);
    } else {
        *r1 = vsubq_f32(a1r, a3i);
        *i1 = vaddq_f32(a1i, a3r);
        *r3 = vaddq_f32(a1r, a3i);
        *i3 = vsubq_f32(a1i, a3r);
    }
}

static inline void radix8_neon(float32x4_t r[8], float32x4_t i[8], int inv)
{
    const float32x4_t vc8 = vdupq_n_f32(NUFFT_C8);
    float32x4_t ar0 = r[0], ai0 = i[0], ar1 = r[2], ai1 = i[2];
    float32x4_t ar2 = r[4], ai2 = i[4], ar3 = r[6], ai3 = i[6];
    radix4_neon(&ar0, &ai0, &ar1, &ai1, &ar2, &ai2, &ar3, &ai3, inv);
    float32x4_t br0 = r[1], bi0 = i[1], br1 = r[3], bi1 = i[3];
    float32x4_t br2 = r[5], bi2 = i[5], br3 = r[7], bi3 = i[7];
    radix4_neon(&br0, &bi0, &br1, &bi1, &br2, &bi2, &br3, &bi3, inv);
    r[0] = vaddq_f32(ar0, br0); i[0] = vaddq_f32(ai0, bi0);
    r[4] = vsubq_f32(ar0, br0); i[4] = vsubq_f32(ai0, bi0);
    float32x4_t t1r, t1i, t2r, t2i, t3r, t3i;
    if (!inv) {
        t1r = vmulq_f32(vaddq_f32(br1, bi1), vc8);
        t1i = vmulq_f32(vsubq_f32(bi1, br1), vc8);
        t2r = bi2;
        t2i = vnegq_f32(br2);
        t3r = vmulq_f32(vsubq_f32(bi3, br3), vc8);
        t3i = vnegq_f32(vmulq_f32(vaddq_f32(br3, bi3), vc8));
    } else {
        t1r = vmulq_f32(vsubq_f32(br1, bi1), vc8);
        t1i = vmulq_f32(vaddq_f32(br1, bi1), vc8);
        t2r = vnegq_f32(bi2);
        t2i = br2;
        t3r = vnegq_f32(vmulq_f32(vaddq_f32(br3, bi3), vc8));
        t3i = vmulq_f32(vsubq_f32(br3, bi3), vc8);
    }
    r[1] = vaddq_f32(ar1, t1r); i[1] = vaddq_f32(ai1, t1i);
    r[5] = vsubq_f32(ar1, t1r); i[5] = vsubq_f32(ai1, t1i);
    r[2] = vaddq_f32(ar2, t2r); i[2] = vaddq_f32(ai2, t2i);
    r[6] = vsubq_f32(ar2, t2r); i[6] = vsubq_f32(ai2, t2i);
    r[3] = vaddq_f32(ar3, t3r); i[3] = vaddq_f32(ai3, t3i);
    r[7] = vsubq_f32(ar3, t3r); i[7] = vsubq_f32(ai3, t3i);
}

static inline void transpose4x4_f32(float32x4_t a0, float32x4_t a1,
                                    float32x4_t a2, float32x4_t a3,
                                    float32x4_t *b0, float32x4_t *b1,
                                    float32x4_t *b2, float32x4_t *b3)
{
    const float32x4_t t0 = vtrn1q_f32(a0, a1);
    const float32x4_t t1 = vtrn2q_f32(a0, a1);
    const float32x4_t t2 = vtrn1q_f32(a2, a3);
    const float32x4_t t3 = vtrn2q_f32(a2, a3);
    *b0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
    *b1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
    *b2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
    *b3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
}

// Executes a single 1D Stockham FFT on split-complex (ar, ai) using scratch
// (br, bi). Returns 1 if final output is in (br, bi), 0 if in (ar, ai).
static int cpu_fft1d_split_exec_raw(const cpu_fft1d_plan *p, float *ar,
                                    float *ai, float *br, float *bi)
{
    const uint32_t n = p->n;
    const int inv = p->inv;
    float *sr = ar, *si = ai, *dr = br, *di = bi;
    uint32_t m = 1u;
    for (uint32_t st = 0u; st < p->nstages; st++) {
        const uint32_t rad = p->rad[st];
        const uint32_t s = n / (m * rad);
        const float *twr = p->tw_re + p->tw_off[st];
        const float *twi = p->tw_im + p->tw_off[st];
        if (rad == 8u) {
            if (m >= 4u) {
                for (uint32_t j = 0u; j < s; j++) {
                    for (uint32_t r = 0u; r < m; r += 4u) {
                        float32x4_t xr[8], xi[8];
                        for (uint32_t q = 0u; q < 8u; q++) {
                            const uint32_t idx = (j + q * s) * m + r;
                            xr[q] = vld1q_f32(sr + idx);
                            xi[q] = vld1q_f32(si + idx);
                        }
                        if (st > 0u) {
                            for (uint32_t q = 1u; q < 8u; q++) {
                                const float32x4_t wr =
                                    vld1q_f32(twr + (q - 1u) * m + r);
                                const float32x4_t wi =
                                    vld1q_f32(twi + (q - 1u) * m + r);
                                const float32x4_t tr =
                                    vfmsq_f32(vmulq_f32(xr[q], wr), xi[q], wi);
                                const float32x4_t ti =
                                    vfmaq_f32(vmulq_f32(xr[q], wi), xi[q], wr);
                                xr[q] = tr;
                                xi[q] = ti;
                            }
                        }
                        radix8_neon(xr, xi, inv);
                        const uint32_t ob = j * (8u * m) + r;
                        for (uint32_t q = 0u; q < 8u; q++) {
                            vst1q_f32(dr + ob + q * m, xr[q]);
                            vst1q_f32(di + ob + q * m, xi[q]);
                        }
                    }
                }
            } else if (m == 1u && s >= 4u) {
                // Stage 0 (st==0, m==1): 4-wide NEON across adjacent j + 4x4 transpose
                for (uint32_t j = 0u; j < s; j += 4u) {
                    float32x4_t xr[8], xi[8];
                    for (uint32_t q = 0u; q < 8u; q++) {
                        xr[q] = vld1q_f32(sr + q * s + j);
                        xi[q] = vld1q_f32(si + q * s + j);
                    }
                    radix8_neon(xr, xi, inv);
                    float32x4_t lr0, lr1, lr2, lr3, hr0, hr1, hr2, hr3;
                    float32x4_t li0, li1, li2, li3, hi0, hi1, hi2, hi3;
                    transpose4x4_f32(xr[0], xr[1], xr[2], xr[3], &lr0, &lr1,
                                     &lr2, &lr3);
                    transpose4x4_f32(xr[4], xr[5], xr[6], xr[7], &hr0, &hr1,
                                     &hr2, &hr3);
                    transpose4x4_f32(xi[0], xi[1], xi[2], xi[3], &li0, &li1,
                                     &li2, &li3);
                    transpose4x4_f32(xi[4], xi[5], xi[6], xi[7], &hi0, &hi1,
                                     &hi2, &hi3);
                    const uint32_t ob = j * 8u;
                    vst1q_f32(dr + ob + 0u, lr0);  vst1q_f32(dr + ob + 4u, hr0);
                    vst1q_f32(dr + ob + 8u, lr1);  vst1q_f32(dr + ob + 12u, hr1);
                    vst1q_f32(dr + ob + 16u, lr2); vst1q_f32(dr + ob + 20u, hr2);
                    vst1q_f32(dr + ob + 24u, lr3); vst1q_f32(dr + ob + 28u, hr3);
                    vst1q_f32(di + ob + 0u, li0);  vst1q_f32(di + ob + 4u, hi0);
                    vst1q_f32(di + ob + 8u, li1);  vst1q_f32(di + ob + 12u, hi1);
                    vst1q_f32(di + ob + 16u, li2); vst1q_f32(di + ob + 20u, hi2);
                    vst1q_f32(di + ob + 24u, li3); vst1q_f32(di + ob + 28u, hi3);
                }
            } else {
                for (uint32_t j = 0u; j < s; j++) {
                    for (uint32_t r = 0u; r < m; r++) {
                        float xr[8], xi[8];
                        for (uint32_t q = 0u; q < 8u; q++) {
                            const uint32_t idx = (j + q * s) * m + r;
                            xr[q] = sr[idx];
                            xi[q] = si[idx];
                        }
                        if (st > 0u) {
                            for (uint32_t q = 1u; q < 8u; q++) {
                                cpx_mul_f32(xr[q], xi[q],
                                            twr[(q - 1u) * m + r],
                                            twi[(q - 1u) * m + r], &xr[q],
                                            &xi[q]);
                            }
                        }
                        radix8_f32(xr, xi, inv);
                        const uint32_t ob = j * (8u * m) + r;
                        for (uint32_t q = 0u; q < 8u; q++) {
                            dr[ob + q * m] = xr[q];
                            di[ob + q * m] = xi[q];
                        }
                    }
                }
            }
        } else if (rad == 4u) {
            if (m >= 4u) {
                for (uint32_t j = 0u; j < s; j++) {
                    for (uint32_t r = 0u; r < m; r += 4u) {
                        float32x4_t xr[4], xi[4];
                        for (uint32_t q = 0u; q < 4u; q++) {
                            const uint32_t idx = (j + q * s) * m + r;
                            xr[q] = vld1q_f32(sr + idx);
                            xi[q] = vld1q_f32(si + idx);
                        }
                        if (st > 0u) {
                            for (uint32_t q = 1u; q < 4u; q++) {
                                const float32x4_t wr =
                                    vld1q_f32(twr + (q - 1u) * m + r);
                                const float32x4_t wi =
                                    vld1q_f32(twi + (q - 1u) * m + r);
                                const float32x4_t tr =
                                    vfmsq_f32(vmulq_f32(xr[q], wr), xi[q], wi);
                                const float32x4_t ti =
                                    vfmaq_f32(vmulq_f32(xr[q], wi), xi[q], wr);
                                xr[q] = tr;
                                xi[q] = ti;
                            }
                        }
                        radix4_neon(&xr[0], &xi[0], &xr[1], &xi[1], &xr[2],
                                    &xi[2], &xr[3], &xi[3], inv);
                        const uint32_t ob = j * (4u * m) + r;
                        for (uint32_t q = 0u; q < 4u; q++) {
                            vst1q_f32(dr + ob + q * m, xr[q]);
                            vst1q_f32(di + ob + q * m, xi[q]);
                        }
                    }
                }
            } else if (m == 1u && s >= 4u) {
                for (uint32_t j = 0u; j < s; j += 4u) {
                    float32x4_t x0r = vld1q_f32(sr + 0u * s + j),
                                x0i = vld1q_f32(si + 0u * s + j);
                    float32x4_t x1r = vld1q_f32(sr + 1u * s + j),
                                x1i = vld1q_f32(si + 1u * s + j);
                    float32x4_t x2r = vld1q_f32(sr + 2u * s + j),
                                x2i = vld1q_f32(si + 2u * s + j);
                    float32x4_t x3r = vld1q_f32(sr + 3u * s + j),
                                x3i = vld1q_f32(si + 3u * s + j);
                    radix4_neon(&x0r, &x0i, &x1r, &x1i, &x2r, &x2i, &x3r, &x3i,
                                inv);
                    float32x4_t br0, br1, br2, br3, bi0, bi1, bi2, bi3;
                    transpose4x4_f32(x0r, x1r, x2r, x3r, &br0, &br1, &br2, &br3);
                    transpose4x4_f32(x0i, x1i, x2i, x3i, &bi0, &bi1, &bi2, &bi3);
                    const uint32_t ob = j * 4u;
                    vst1q_f32(dr + ob + 0u, br0);  vst1q_f32(dr + ob + 4u, br1);
                    vst1q_f32(dr + ob + 8u, br2);  vst1q_f32(dr + ob + 12u, br3);
                    vst1q_f32(di + ob + 0u, bi0);  vst1q_f32(di + ob + 4u, bi1);
                    vst1q_f32(di + ob + 8u, bi2);  vst1q_f32(di + ob + 12u, bi3);
                }
            } else {
                for (uint32_t j = 0u; j < s; j++) {
                    for (uint32_t r = 0u; r < m; r++) {
                        float x0r = sr[(j + 0u * s) * m + r],
                              x0i = si[(j + 0u * s) * m + r];
                        float x1r = sr[(j + 1u * s) * m + r],
                              x1i = si[(j + 1u * s) * m + r];
                        float x2r = sr[(j + 2u * s) * m + r],
                              x2i = si[(j + 2u * s) * m + r];
                        float x3r = sr[(j + 3u * s) * m + r],
                              x3i = si[(j + 3u * s) * m + r];
                        if (st > 0u) {
                            cpx_mul_f32(x1r, x1i, twr[0u * m + r],
                                        twi[0u * m + r], &x1r, &x1i);
                            cpx_mul_f32(x2r, x2i, twr[1u * m + r],
                                        twi[1u * m + r], &x2r, &x2i);
                            cpx_mul_f32(x3r, x3i, twr[2u * m + r],
                                        twi[2u * m + r], &x3r, &x3i);
                        }
                        radix4_f32(&x0r, &x0i, &x1r, &x1i, &x2r, &x2i, &x3r,
                                   &x3i, inv);
                        const uint32_t ob = j * (4u * m) + r;
                        dr[ob + 0u * m] = x0r; di[ob + 0u * m] = x0i;
                        dr[ob + 1u * m] = x1r; di[ob + 1u * m] = x1i;
                        dr[ob + 2u * m] = x2r; di[ob + 2u * m] = x2i;
                        dr[ob + 3u * m] = x3r; di[ob + 3u * m] = x3i;
                    }
                }
            }
        } else {
            // radix-2 (4-wide NEON when m >= 4)
            if (m >= 4u) {
                for (uint32_t j = 0u; j < s; j++) {
                    for (uint32_t r = 0u; r < m; r += 4u) {
                        const uint32_t i0 = (j + 0u * s) * m + r;
                        const uint32_t i1 = (j + 1u * s) * m + r;
                        float32x4_t x0r = vld1q_f32(sr + i0);
                        float32x4_t x0i = vld1q_f32(si + i0);
                        float32x4_t x1r = vld1q_f32(sr + i1);
                        float32x4_t x1i = vld1q_f32(si + i1);
                        if (st > 0u) {
                            const float32x4_t wr = vld1q_f32(twr + r);
                            const float32x4_t wi = vld1q_f32(twi + r);
                            const float32x4_t tr =
                                vfmsq_f32(vmulq_f32(x1r, wr), x1i, wi);
                            const float32x4_t ti =
                                vfmaq_f32(vmulq_f32(x1r, wi), x1i, wr);
                            x1r = tr;
                            x1i = ti;
                        }
                        const uint32_t ob = j * (2u * m) + r;
                        vst1q_f32(dr + ob, vaddq_f32(x0r, x1r));
                        vst1q_f32(di + ob, vaddq_f32(x0i, x1i));
                        vst1q_f32(dr + ob + m, vsubq_f32(x0r, x1r));
                        vst1q_f32(di + ob + m, vsubq_f32(x0i, x1i));
                    }
                }
            } else {
                for (uint32_t j = 0u; j < s; j++) {
                    for (uint32_t r = 0u; r < m; r++) {
                        const uint32_t i0 = (j + 0u * s) * m + r;
                        const uint32_t i1 = (j + 1u * s) * m + r;
                        float x0r = sr[i0], x0i = si[i0];
                        float x1r = sr[i1], x1i = si[i1];
                        if (st > 0u) {
                            cpx_mul_f32(x1r, x1i, twr[r], twi[r], &x1r, &x1i);
                        }
                        const uint32_t ob = j * (2u * m) + r;
                        dr[ob] = x0r + x1r; di[ob] = x0i + x1i;
                        dr[ob + m] = x0r - x1r; di[ob + m] = x0i - x1i;
                    }
                }
            }
        }
        float *tr = sr; sr = dr; dr = tr;
        float *ti = si; si = di; di = ti;
        m *= rad;
    }
    return (sr != ar) ? 1 : 0;
}

static void cpu_fft1d_split_exec(const cpu_fft1d_plan *p, float *ar, float *ai,
                                 float *br, float *bi)
{
    if (cpu_fft1d_split_exec_raw(p, ar, ai, br, bi)) {
        memcpy(ar, br, (size_t)p->n * sizeof(float));
        memcpy(ai, bi, (size_t)p->n * sizeof(float));
    }
}

// 4-column simultaneous NEON 1D Stockham FFT on split-complex [n][4] arrays
// (each point i holds 4 adjacent columns contiguously). 100% NEON on every stage!
static void cpu_fft1d_col4_neon(const cpu_fft1d_plan *p, float *ar, float *ai,
                                float *br, float *bi)
{
    const uint32_t n = p->n;
    const int inv = p->inv;
    float *sr = ar, *si = ai, *dr = br, *di = bi;
    uint32_t m = 1u;
    for (uint32_t st = 0u; st < p->nstages; st++) {
        const uint32_t rad = p->rad[st];
        const uint32_t s = n / (m * rad);
        const float *twr = p->tw_re + p->tw_off[st];
        const float *twi = p->tw_im + p->tw_off[st];
        if (rad == 8u) {
            for (uint32_t j = 0u; j < s; j++) {
                for (uint32_t r = 0u; r < m; r++) {
                    float32x4_t xr[8], xi[8];
                    for (uint32_t q = 0u; q < 8u; q++) {
                        const uint32_t idx = ((j + q * s) * m + r) * 4u;
                        xr[q] = vld1q_f32(sr + idx);
                        xi[q] = vld1q_f32(si + idx);
                    }
                    if (st > 0u) {
                        for (uint32_t q = 1u; q < 8u; q++) {
                            const float32x4_t wr =
                                vdupq_n_f32(twr[(q - 1u) * m + r]);
                            const float32x4_t wi =
                                vdupq_n_f32(twi[(q - 1u) * m + r]);
                            const float32x4_t tr =
                                vfmsq_f32(vmulq_f32(xr[q], wr), xi[q], wi);
                            const float32x4_t ti =
                                vfmaq_f32(vmulq_f32(xr[q], wi), xi[q], wr);
                            xr[q] = tr;
                            xi[q] = ti;
                        }
                    }
                    radix8_neon(xr, xi, inv);
                    const uint32_t ob = (j * (8u * m) + r) * 4u;
                    for (uint32_t q = 0u; q < 8u; q++) {
                        vst1q_f32(dr + ob + q * m * 4u, xr[q]);
                        vst1q_f32(di + ob + q * m * 4u, xi[q]);
                    }
                }
            }
        } else if (rad == 4u) {
            for (uint32_t j = 0u; j < s; j++) {
                for (uint32_t r = 0u; r < m; r++) {
                    float32x4_t xr[4], xi[4];
                    for (uint32_t q = 0u; q < 4u; q++) {
                        const uint32_t idx = ((j + q * s) * m + r) * 4u;
                        xr[q] = vld1q_f32(sr + idx);
                        xi[q] = vld1q_f32(si + idx);
                    }
                    if (st > 0u) {
                        for (uint32_t q = 1u; q < 4u; q++) {
                            const float32x4_t wr =
                                vdupq_n_f32(twr[(q - 1u) * m + r]);
                            const float32x4_t wi =
                                vdupq_n_f32(twi[(q - 1u) * m + r]);
                            const float32x4_t tr =
                                vfmsq_f32(vmulq_f32(xr[q], wr), xi[q], wi);
                            const float32x4_t ti =
                                vfmaq_f32(vmulq_f32(xr[q], wi), xi[q], wr);
                            xr[q] = tr;
                            xi[q] = ti;
                        }
                    }
                    radix4_neon(&xr[0], &xi[0], &xr[1], &xi[1], &xr[2], &xi[2],
                                &xr[3], &xi[3], inv);
                    const uint32_t ob = (j * (4u * m) + r) * 4u;
                    for (uint32_t q = 0u; q < 4u; q++) {
                        vst1q_f32(dr + ob + q * m * 4u, xr[q]);
                        vst1q_f32(di + ob + q * m * 4u, xi[q]);
                    }
                }
            }
        } else {
            for (uint32_t j = 0u; j < s; j++) {
                for (uint32_t r = 0u; r < m; r++) {
                    const uint32_t i0 = ((j + 0u * s) * m + r) * 4u;
                    const uint32_t i1 = ((j + 1u * s) * m + r) * 4u;
                    float32x4_t x0r = vld1q_f32(sr + i0),
                                x0i = vld1q_f32(si + i0);
                    float32x4_t x1r = vld1q_f32(sr + i1),
                                x1i = vld1q_f32(si + i1);
                    if (st > 0u) {
                        const float32x4_t wr = vdupq_n_f32(twr[r]);
                        const float32x4_t wi = vdupq_n_f32(twi[r]);
                        const float32x4_t tr =
                            vfmsq_f32(vmulq_f32(x1r, wr), x1i, wi);
                        const float32x4_t ti =
                            vfmaq_f32(vmulq_f32(x1r, wi), x1i, wr);
                        x1r = tr;
                        x1i = ti;
                    }
                    const uint32_t ob = (j * (2u * m) + r) * 4u;
                    vst1q_f32(dr + ob, vaddq_f32(x0r, x1r));
                    vst1q_f32(di + ob, vaddq_f32(x0i, x1i));
                    vst1q_f32(dr + ob + m * 4u, vsubq_f32(x0r, x1r));
                    vst1q_f32(di + ob + m * 4u, vsubq_f32(x0i, x1i));
                }
            }
        }
        float *tr = sr; sr = dr; dr = tr;
        float *ti = si; si = di; di = ti;
        m *= rad;
    }
    if (sr != ar) {
        memcpy(ar, sr, (size_t)n * 4u * sizeof(float));
        memcpy(ai, si, (size_t)n * 4u * sizeof(float));
    }
}

// Interleaved complex 1D FFT helper (n >= 16, power of two).
static void cpu_fft1d_interleaved(const cpu_fft1d_plan *p, float *buf,
                                  float *ws4)
{
    const uint32_t n = p->n;
    float *ar = ws4;
    float *ai = ws4 + n;
    float *br = ws4 + 2u * n;
    float *bi = ws4 + 3u * n;
    for (uint32_t i = 0u; i < n; i += 4u) {
        float32x4x2_t v = vld2q_f32(buf + 2u * i);
        vst1q_f32(ar + i, v.val[0]);
        vst1q_f32(ai + i, v.val[1]);
    }
    cpu_fft1d_split_exec(p, ar, ai, br, bi);
    for (uint32_t i = 0u; i < n; i += 4u) {
        float32x4x2_t v;
        v.val[0] = vld1q_f32(ar + i);
        v.val[1] = vld1q_f32(ai + i);
        vst2q_f32(buf + 2u * i, v);
    }
}

// Multi-threaded 4-step Bailey 1D FFT for large n (> 4096) on interleaved buf.
typedef struct bailey_pass_ctx {
    const cpu_fft1d_plan *p1;
    const cpu_fft1d_plan *p2;
    float *data;
    float *tmp;
    uint32_t n1;
    uint32_t n2;
    int inv;
    uint32_t threads;
} bailey_pass_ctx;

static void bailey_col_worker(void *vctx, uint32_t tid)
{
    const bailey_pass_ctx *ctx = (const bailey_pass_ctx *)vctx;
    const uint32_t n1 = ctx->n1, n2 = ctx->n2;
    const uint32_t c0 = (uint32_t)(((uint64_t)n2 * tid) / ctx->threads);
    const uint32_t c1 = (uint32_t)(((uint64_t)n2 * (tid + 1u)) / ctx->threads);
    if (c0 >= c1) return;
    float *ws = (float *)nufft_tls_acquire((size_t)n1 * 4u * sizeof(float));
    if (ws == NULL) return;
    float *ar = ws, *ai = ws + n1, *br = ws + 2u * n1, *bi = ws + 3u * n1;
    const double base =
        (ctx->inv ? 1.0 : -1.0) * NUFFT_TWO_PI / ((double)n1 * (double)n2);
    for (uint32_t c = c0; c < c1; c++) {
        for (uint32_t r = 0u; r < n1; r++) {
            const size_t idx = ((size_t)r * n2 + c) * 2u;
            ar[r] = ctx->data[idx];
            ai[r] = ctx->data[idx + 1u];
        }
        cpu_fft1d_split_exec(ctx->p1, ar, ai, br, bi);
        const double step = base * (double)c;
        const double wc = cos(step), ws_ = sin(step);
        double cr = 1.0, ci = 0.0;
        for (uint32_t r = 0u; r < n1; r++) {
            float or_, oi;
            cpx_mul_f32(ar[r], ai[r], (float)cr, (float)ci, &or_, &oi);
            const size_t oidx = ((size_t)r * n2 + c) * 2u;
            ctx->tmp[oidx] = or_;
            ctx->tmp[oidx + 1u] = oi;
            const double nr = cr * wc - ci * ws_;
            const double ni = cr * ws_ + ci * wc;
            cr = nr;
            ci = ni;
        }
    }
}

static void bailey_row_worker(void *vctx, uint32_t tid)
{
    const bailey_pass_ctx *ctx = (const bailey_pass_ctx *)vctx;
    const uint32_t n1 = ctx->n1, n2 = ctx->n2;
    const uint32_t r0 = (uint32_t)(((uint64_t)n1 * tid) / ctx->threads);
    const uint32_t r1 = (uint32_t)(((uint64_t)n1 * (tid + 1u)) / ctx->threads);
    if (r0 >= r1) return;
    float *ws = (float *)nufft_tls_acquire((size_t)n2 * 4u * sizeof(float));
    if (ws == NULL) return;
    for (uint32_t r = r0; r < r1; r++) {
        float *row = ctx->tmp + (size_t)r * n2 * 2u;
        cpu_fft1d_interleaved(ctx->p2, row, ws);
        for (uint32_t c = 0u; c < n2; c++) {
            const size_t dst = ((size_t)c * n1 + r) * 2u;
            ctx->data[dst] = row[2u * c];
            ctx->data[dst + 1u] = row[2u * c + 1u];
        }
    }
}

static bm_status cpu_fft1d_any(float *data, uint32_t n, int inv,
                               uint32_t threads)
{
    if (n <= 4096u || threads <= 1u) {
        cpu_fft1d_plan p;
        bm_status st = cpu_fft1d_init(&p, n, inv);
        if (st != BM_OK) return st;
        float *ws = (float *)nufft_aligned_alloc((size_t)n * 4u * sizeof(float));
        if (ws == NULL) {
            cpu_fft1d_free(&p);
            return BM_ERR_MEMORY;
        }
        cpu_fft1d_interleaved(&p, data, ws);
        free(ws);
        cpu_fft1d_free(&p);
        return BM_OK;
    }
    const uint32_t lg = (uint32_t)__builtin_ctz(n);
    const uint32_t lg1 = lg >> 1;
    const uint32_t n1 = 1u << lg1;
    const uint32_t n2 = n >> lg1;
    cpu_fft1d_plan p1, p2;
    bm_status st = cpu_fft1d_init(&p1, n1, inv);
    if (st != BM_OK) return st;
    st = cpu_fft1d_init(&p2, n2, inv);
    if (st != BM_OK) {
        cpu_fft1d_free(&p1);
        return st;
    }
    float *tmp = (float *)nufft_aligned_alloc((size_t)n * 2u * sizeof(float));
    if (tmp == NULL) {
        cpu_fft1d_free(&p1);
        cpu_fft1d_free(&p2);
        return BM_ERR_MEMORY;
    }
    bailey_pass_ctx ctx = {&p1, &p2, data, tmp, n1, n2, inv, threads};
    bm_sme_pool_run(bailey_col_worker, &ctx, threads);
    bm_sme_pool_run(bailey_row_worker, &ctx, threads);
    free(tmp);
    cpu_fft1d_free(&p1);
    cpu_fft1d_free(&p2);
    return BM_OK;
}

// Parallel 2D FFT (ny rows of nx) in-place on interleaved buf.
typedef struct fft2d_ctx {
    const cpu_fft1d_plan *px;
    const cpu_fft1d_plan *py;
    float *data;
    uint32_t nx;
    uint32_t ny;
    uint32_t threads;
} fft2d_ctx;

static void fft2d_rows_worker(void *vctx, uint32_t tid)
{
    const fft2d_ctx *ctx = (const fft2d_ctx *)vctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)ctx->ny * tid) / ctx->threads);
    const uint32_t r1 =
        (uint32_t)(((uint64_t)ctx->ny * (tid + 1u)) / ctx->threads);
    if (r0 >= r1) return;
    float *ws = (float *)nufft_tls_acquire((size_t)ctx->nx * 4u * sizeof(float));
    if (ws == NULL) return;
    for (uint32_t y = r0; y < r1; y++) {
        cpu_fft1d_interleaved(ctx->px, ctx->data + (size_t)y * ctx->nx * 2u, ws);
    }
}

static void fft2d_cols_worker(void *vctx, uint32_t tid)
{
    const fft2d_ctx *ctx = (const fft2d_ctx *)vctx;
    const uint32_t nx = ctx->nx, ny = ctx->ny;
    const uint32_t c0 = (uint32_t)(((uint64_t)nx * tid) / ctx->threads);
    const uint32_t c1 = (uint32_t)(((uint64_t)nx * (tid + 1u)) / ctx->threads);
    if (c0 >= c1) return;
    // Process columns in strips of 8 for L1-friendly contiguous row reads
    float *ws = (float *)nufft_tls_acquire((size_t)ny * 4u * sizeof(float));
    if (ws == NULL) return;
    float *ar = ws, *ai = ws + ny, *br = ws + 2u * ny, *bi = ws + 3u * ny;
    for (uint32_t x = c0; x < c1; x++) {
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t idx = ((size_t)y * nx + x) * 2u;
            ar[y] = ctx->data[idx];
            ai[y] = ctx->data[idx + 1u];
        }
        cpu_fft1d_split_exec(ctx->py, ar, ai, br, bi);
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t idx = ((size_t)y * nx + x) * 2u;
            ctx->data[idx] = ar[y];
            ctx->data[idx + 1u] = ai[y];
        }
    }
}

static bm_status cpu_fft2d_inplace(float *data, uint32_t nx, uint32_t ny,
                                   int inv, uint32_t threads)
{
    cpu_fft1d_plan px, py;
    bm_status st = cpu_fft1d_init(&px, nx, inv);
    if (st != BM_OK) return st;
    st = cpu_fft1d_init(&py, ny, inv);
    if (st != BM_OK) {
        cpu_fft1d_free(&px);
        return st;
    }
    fft2d_ctx ctx = {&px, &py, data, nx, ny, threads > 0u ? threads : 1u};
    if (ctx.threads <= 1u) {
        fft2d_rows_worker(&ctx, 0u);
        fft2d_cols_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(fft2d_rows_worker, &ctx, ctx.threads);
        bm_sme_pool_run(fft2d_cols_worker, &ctx, ctx.threads);
    }
    cpu_fft1d_free(&px);
    cpu_fft1d_free(&py);
    return BM_OK;
}

// Parallel 3D FFT (nz * ny * nx) in-place on interleaved buf.
typedef struct fft3d_ctx {
    const cpu_fft1d_plan *px;
    const cpu_fft1d_plan *py;
    const cpu_fft1d_plan *pz;
    float *data;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t threads;
} fft3d_ctx;

static void fft3d_xy_worker(void *vctx, uint32_t tid)
{
    const fft3d_ctx *ctx = (const fft3d_ctx *)vctx;
    const uint32_t nx = ctx->nx, ny = ctx->ny, nz = ctx->nz;
    const uint32_t z0 = (uint32_t)(((uint64_t)nz * tid) / ctx->threads);
    const uint32_t z1 = (uint32_t)(((uint64_t)nz * (tid + 1u)) / ctx->threads);
    if (z0 >= z1) return;
    const uint32_t max_n = nx > ny ? nx : ny;
    float *ws = (float *)nufft_tls_acquire((size_t)max_n * 4u * sizeof(float));
    if (ws == NULL) return;
    float *ar = ws, *ai = ws + ny, *br = ws + 2u * ny, *bi = ws + 3u * ny;
    for (uint32_t z = z0; z < z1; z++) {
        float *slab = ctx->data + (size_t)z * ny * nx * 2u;
        for (uint32_t y = 0u; y < ny; y++) {
            cpu_fft1d_interleaved(ctx->px, slab + (size_t)y * nx * 2u, ws);
        }
        for (uint32_t x = 0u; x < nx; x++) {
            for (uint32_t y = 0u; y < ny; y++) {
                const size_t idx = ((size_t)y * nx + x) * 2u;
                ar[y] = slab[idx];
                ai[y] = slab[idx + 1u];
            }
            cpu_fft1d_split_exec(ctx->py, ar, ai, br, bi);
            for (uint32_t y = 0u; y < ny; y++) {
                const size_t idx = ((size_t)y * nx + x) * 2u;
                slab[idx] = ar[y];
                slab[idx + 1u] = ai[y];
            }
        }
    }
}

static void fft3d_z_worker(void *vctx, uint32_t tid)
{
    const fft3d_ctx *ctx = (const fft3d_ctx *)vctx;
    const uint32_t nx = ctx->nx, ny = ctx->ny, nz = ctx->nz;
    const uint32_t xy = nx * ny;
    const uint32_t p0 = (uint32_t)(((uint64_t)xy * tid) / ctx->threads);
    const uint32_t p1 = (uint32_t)(((uint64_t)xy * (tid + 1u)) / ctx->threads);
    if (p0 >= p1) return;
    float *ws = (float *)nufft_tls_acquire((size_t)nz * 4u * sizeof(float));
    if (ws == NULL) return;
    float *ar = ws, *ai = ws + nz, *br = ws + 2u * nz, *bi = ws + 3u * nz;
    const size_t slab_floats = (size_t)xy * 2u;
    for (uint32_t p = p0; p < p1; p++) {
        const size_t off = (size_t)p * 2u;
        for (uint32_t z = 0u; z < nz; z++) {
            ar[z] = ctx->data[(size_t)z * slab_floats + off];
            ai[z] = ctx->data[(size_t)z * slab_floats + off + 1u];
        }
        cpu_fft1d_split_exec(ctx->pz, ar, ai, br, bi);
        for (uint32_t z = 0u; z < nz; z++) {
            ctx->data[(size_t)z * slab_floats + off] = ar[z];
            ctx->data[(size_t)z * slab_floats + off + 1u] = ai[z];
        }
    }
}

static bm_status cpu_fft3d_inplace(float *data, uint32_t nx, uint32_t ny,
                                   uint32_t nz, int inv, uint32_t threads)
{
    cpu_fft1d_plan px, py, pz;
    bm_status st = cpu_fft1d_init(&px, nx, inv);
    if (st != BM_OK) return st;
    st = cpu_fft1d_init(&py, ny, inv);
    if (st != BM_OK) {
        cpu_fft1d_free(&px);
        return st;
    }
    st = cpu_fft1d_init(&pz, nz, inv);
    if (st != BM_OK) {
        cpu_fft1d_free(&px);
        cpu_fft1d_free(&py);
        return st;
    }
    fft3d_ctx ctx = {&px, &py, &pz, data, nx, ny, nz, threads > 0u ? threads : 1u};
    if (ctx.threads <= 1u) {
        fft3d_xy_worker(&ctx, 0u);
        fft3d_z_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(fft3d_xy_worker, &ctx, ctx.threads);
        bm_sme_pool_run(fft3d_z_worker, &ctx, ctx.threads);
    }
    cpu_fft1d_free(&px);
    cpu_fft1d_free(&py);
    cpu_fft1d_free(&pz);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Type-1 Spreading & Deconvolution (1D / 2D / 3D)
// ---------------------------------------------------------------------------

static inline void spread_row_neon(float *dst_row, uint32_t i0, uint32_t nfx,
                                   uint32_t w, const float *wx, float cr,
                                   float ci)
{
    const uint32_t mask = nfx - 1u;
    if (i0 + w <= nfx) {
        // Contiguous fast path (no wraparound)
        float *p = dst_row + 2u * i0;
        const float32x4_t vcr = vdupq_n_f32(cr);
        const float32x4_t vci = vdupq_n_f32(ci);
        uint32_t r = 0u;
        for (; r + 4u <= w; r += 4u) {
            const float32x4_t vw = vld1q_f32(wx + r);
            float32x4x2_t g = vld2q_f32(p + 2u * r);
            g.val[0] = vfmaq_f32(g.val[0], vw, vcr);
            g.val[1] = vfmaq_f32(g.val[1], vw, vci);
            vst2q_f32(p + 2u * r, g);
        }
        for (; r < w; r++) {
            p[2u * r] = fmaf(wx[r], cr, p[2u * r]);
            p[2u * r + 1u] = fmaf(wx[r], ci, p[2u * r + 1u]);
        }
    } else {
        for (uint32_t r = 0u; r < w; r++) {
            const uint32_t ix = (i0 + r) & mask;
            dst_row[2u * ix] = fmaf(wx[r], cr, dst_row[2u * ix]);
            dst_row[2u * ix + 1u] = fmaf(wx[r], ci, dst_row[2u * ix + 1u]);
        }
    }
}

static inline void interp_row_neon(const float *src_row, uint32_t i0,
                                   uint32_t nfx, uint32_t w, const float *wx,
                                   float *ar_out, float *ai_out)
{
    const uint32_t mask = nfx - 1u;
    if (i0 + w <= nfx) {
        const float *p = src_row + 2u * i0;
        float32x4_t vr = vdupq_n_f32(0.0f);
        float32x4_t vi = vdupq_n_f32(0.0f);
        uint32_t r = 0u;
        for (; r + 4u <= w; r += 4u) {
            const float32x4_t vw = vld1q_f32(wx + r);
            const float32x4x2_t g = vld2q_f32(p + 2u * r);
            vr = vfmaq_f32(vr, vw, g.val[0]);
            vi = vfmaq_f32(vi, vw, g.val[1]);
        }
        float sr = vaddvq_f32(vr);
        float si = vaddvq_f32(vi);
        for (; r < w; r++) {
            sr = fmaf(wx[r], p[2u * r], sr);
            si = fmaf(wx[r], p[2u * r + 1u], si);
        }
        *ar_out = sr;
        *ai_out = si;
    } else {
        float sr = 0.0f, si = 0.0f;
        for (uint32_t r = 0u; r < w; r++) {
            const uint32_t ix = (i0 + r) & mask;
            sr = fmaf(wx[r], src_row[2u * ix], sr);
            si = fmaf(wx[r], src_row[2u * ix + 1u], si);
        }
        *ar_out = sr;
        *ai_out = si;
    }
}

// Mode index mapping: logical output index m in [0, n) -> fine grid FFT bin
static inline uint32_t mode_to_fine_bin(uint32_t m, uint32_t n, uint32_t nf,
                                        int fft_order)
{
    int k;
    if (!fft_order) {
        k = (int)m - (int)(n >> 1);
    } else {
        const int pos = (int)((n + 1u) >> 1);
        k = ((int)m < pos) ? (int)m : ((int)m - (int)n);
    }
    return (uint32_t)(k < 0 ? (k + (int)nf) : k);
}

// --- 1D Type-1 single slice ---
static bm_status type1_1d_slice(const float *x, const float *c, uint32_t m,
                                uint32_t nx, uint32_t nfx, uint32_t w,
                                int inv_fft, int fft_order,
                                const float *inv_phi_x, float *f_out,
                                uint32_t inner_threads)
{
    const nufft_es_table *tb = get_es_table(w);
    const int half_w = (int)(w >> 1);
    const uint32_t mask_x = nfx - 1u;
    float *grid = (float *)nufft_aligned_alloc((size_t)nfx * 2u * sizeof(float));
    if (grid == NULL) return BM_ERR_MEMORY;
    memset(grid, 0, (size_t)nfx * 2u * sizeof(float));

    float wx[12];
    for (uint32_t j = 0u; j < m; j++) {
        const double px = wrap_to_grid(x[j], nfx);
        const int fx = (int)floor(px);
        const float ux = (float)(px - (double)fx);
        const uint32_t i0 = (uint32_t)((fx - half_w + 1) & (int)mask_x);
        eval_es_weights(tb, ux, wx);
        spread_row_neon(grid, i0, nfx, w, wx, c[2u * j], c[2u * j + 1u]);
    }
    bm_status st = cpu_fft1d_any(grid, nfx, inv_fft, inner_threads);
    if (st == BM_OK) {
        for (uint32_t ix = 0u; ix < nx; ix++) {
            const uint32_t bx = mode_to_fine_bin(ix, nx, nfx, fft_order);
            const float d = inv_phi_x[ix];
            f_out[2u * ix] = grid[2u * bx] * d;
            f_out[2u * ix + 1u] = grid[2u * bx + 1u] * d;
        }
    }
    free(grid);
    return st;
}

// --- 2D Type-1 colored-slab spreading (zero atomics, lock-free) ---
typedef struct spread2d_slab_ctx {
    const float *x;
    const float *y;
    const float *c;
    const uint32_t *idx;
    const uint32_t *offsets;
    float *grid;
    const nufft_es_table *tb;
    uint32_t nfx;
    uint32_t nfy;
    uint32_t w;
    uint32_t phase;
    uint32_t n_pairs;
} spread2d_slab_ctx;

static void spread2d_slab_worker(void *vctx, uint32_t tid)
{
    const spread2d_slab_ctx *ctx = (const spread2d_slab_ctx *)vctx;
    if (tid >= ctx->n_pairs) return;
    const uint32_t band = 2u * tid + ctx->phase;
    const uint32_t s0 = ctx->offsets[band];
    const uint32_t s1 = ctx->offsets[band + 1u];
    const uint32_t nfx = ctx->nfx, nfy = ctx->nfy, w = ctx->w;
    const uint32_t mask_x = nfx - 1u, mask_y = nfy - 1u;
    const int half_w = (int)(w >> 1);
    float wx[12], wy[12];
    for (uint32_t pos = s0; pos < s1; pos++) {
        const uint32_t j = ctx->idx[pos];
        const double px = wrap_to_grid(ctx->x[j], nfx);
        const double py = wrap_to_grid(ctx->y[j], nfy);
        const int fx = (int)floor(px), fy = (int)floor(py);
        const uint32_t i0x = (uint32_t)((fx - half_w + 1) & (int)mask_x);
        const uint32_t i0y = (uint32_t)((fy - half_w + 1) & (int)mask_y);
        eval_es_weights(ctx->tb, (float)(px - (double)fx), wx);
        eval_es_weights(ctx->tb, (float)(py - (double)fy), wy);
        const float cr = ctx->c[2u * j];
        const float ci = ctx->c[2u * j + 1u];
        for (uint32_t ry = 0u; ry < w; ry++) {
            const uint32_t iy = (i0y + ry) & mask_y;
            const float wr = wy[ry];
            spread_row_neon(ctx->grid + (size_t)iy * nfx * 2u, i0x, nfx, w, wx,
                            cr * wr, ci * wr);
        }
    }
}

static bm_status type1_2d_slice(const float *x, const float *y, const float *c,
                                uint32_t m, uint32_t nx, uint32_t ny,
                                uint32_t nfx, uint32_t nfy, uint32_t w,
                                int inv_fft, int fft_order,
                                const float *inv_phi_x, const float *inv_phi_y,
                                float *f_out, uint32_t inner_threads)
{
    const nufft_es_table *tb = get_es_table(w);
    const size_t g_cpx = (size_t)nfx * nfy;
    float *grid = (float *)nufft_aligned_alloc(g_cpx * 2u * sizeof(float));
    if (grid == NULL) return BM_ERR_MEMORY;
    memset(grid, 0, g_cpx * 2u * sizeof(float));

    const int half_w = (int)(w >> 1);
    const uint32_t mask_x = nfx - 1u, mask_y = nfy - 1u;

    uint32_t n_pairs = inner_threads;
    if (n_pairs > 1u && m >= 2048u && nfy >= 2u * w) {
        const uint32_t max_pairs = nfy / (2u * w);
        if (n_pairs > max_pairs) n_pairs = max_pairs;
    } else {
        n_pairs = 1u;
    }

    if (n_pairs <= 1u) {
        float wx[12], wy[12];
        for (uint32_t j = 0u; j < m; j++) {
            const double px = wrap_to_grid(x[j], nfx);
            const double py = wrap_to_grid(y[j], nfy);
            const int fx = (int)floor(px), fy = (int)floor(py);
            const uint32_t i0x = (uint32_t)((fx - half_w + 1) & (int)mask_x);
            const uint32_t i0y = (uint32_t)((fy - half_w + 1) & (int)mask_y);
            eval_es_weights(tb, (float)(px - (double)fx), wx);
            eval_es_weights(tb, (float)(py - (double)fy), wy);
            const float cr = c[2u * j], ci = c[2u * j + 1u];
            for (uint32_t ry = 0u; ry < w; ry++) {
                const uint32_t iy = (i0y + ry) & mask_y;
                const float wr = wy[ry];
                spread_row_neon(grid + (size_t)iy * nfx * 2u, i0x, nfx, w, wx,
                                cr * wr, ci * wr);
            }
        }
    } else {
        const uint32_t n_bands = 2u * n_pairs;
        uint32_t counts[2u * BM_NUFFT_MAX_THREADS + 1u];
        uint32_t offsets[2u * BM_NUFFT_MAX_THREADS + 1u];
        memset(counts, 0, sizeof counts);
        uint32_t *idx = (uint32_t *)malloc((size_t)m * sizeof(uint32_t));
        uint8_t *band_of = (uint8_t *)malloc((size_t)m);
        if (idx == NULL || band_of == NULL) {
            free(idx);
            free(band_of);
            free(grid);
            return BM_ERR_MEMORY;
        }
        for (uint32_t j = 0u; j < m; j++) {
            const double py = wrap_to_grid(y[j], nfy);
            const uint32_t i0y =
                (uint32_t)(((int)floor(py) - half_w + 1) & (int)mask_y);
            uint32_t b = (uint32_t)(((uint64_t)i0y * n_bands) / nfy);
            if (b >= n_bands) b = n_bands - 1u;
            band_of[j] = (uint8_t)b;
            counts[b]++;
        }
        offsets[0] = 0u;
        for (uint32_t b = 0u; b < n_bands; b++) {
            offsets[b + 1u] = offsets[b] + counts[b];
            counts[b] = offsets[b];
        }
        for (uint32_t j = 0u; j < m; j++) {
            idx[counts[band_of[j]]++] = j;
        }
        free(band_of);
        spread2d_slab_ctx sctx = {x, y, c, idx, offsets, grid, tb, nfx, nfy, w,
                                  0u, n_pairs};
        bm_sme_pool_run(spread2d_slab_worker, &sctx, n_pairs);
        sctx.phase = 1u;
        bm_sme_pool_run(spread2d_slab_worker, &sctx, n_pairs);
        free(idx);
    }

    bm_status st = cpu_fft2d_inplace(grid, nfx, nfy, inv_fft, inner_threads);
    if (st == BM_OK) {
        for (uint32_t iy = 0u; iy < ny; iy++) {
            const uint32_t by = mode_to_fine_bin(iy, ny, nfy, fft_order);
            const float dy = inv_phi_y[iy];
            const float *src_row = grid + (size_t)by * nfx * 2u;
            float *dst_row = f_out + (size_t)iy * nx * 2u;
            for (uint32_t ix = 0u; ix < nx; ix++) {
                const uint32_t bx = mode_to_fine_bin(ix, nx, nfx, fft_order);
                const float d = dy * inv_phi_x[ix];
                dst_row[2u * ix] = src_row[2u * bx] * d;
                dst_row[2u * ix + 1u] = src_row[2u * bx + 1u] * d;
            }
        }
    }
    free(grid);
    return st;
}

// --- 3D Type-1 colored Z-slab spreading ---
typedef struct spread3d_slab_ctx {
    const float *x;
    const float *y;
    const float *z;
    const float *c;
    const uint32_t *idx;
    const uint32_t *offsets;
    float *grid;
    const nufft_es_table *tb;
    uint32_t nfx;
    uint32_t nfy;
    uint32_t nfz;
    uint32_t w;
    uint32_t phase;
    uint32_t n_pairs;
} spread3d_slab_ctx;

static void spread3d_slab_worker(void *vctx, uint32_t tid)
{
    const spread3d_slab_ctx *ctx = (const spread3d_slab_ctx *)vctx;
    if (tid >= ctx->n_pairs) return;
    const uint32_t band = 2u * tid + ctx->phase;
    const uint32_t s0 = ctx->offsets[band];
    const uint32_t s1 = ctx->offsets[band + 1u];
    const uint32_t nfx = ctx->nfx, nfy = ctx->nfy, nfz = ctx->nfz, w = ctx->w;
    const uint32_t mask_x = nfx - 1u, mask_y = nfy - 1u, mask_z = nfz - 1u;
    const int half_w = (int)(w >> 1);
    const size_t xy_floats = (size_t)nfx * nfy * 2u;
    float wx[12], wy[12], wz[12];
    for (uint32_t pos = s0; pos < s1; pos++) {
        const uint32_t j = ctx->idx[pos];
        const double px = wrap_to_grid(ctx->x[j], nfx);
        const double py = wrap_to_grid(ctx->y[j], nfy);
        const double pz = wrap_to_grid(ctx->z[j], nfz);
        const int fx = (int)floor(px), fy = (int)floor(py), fz = (int)floor(pz);
        const uint32_t i0x = (uint32_t)((fx - half_w + 1) & (int)mask_x);
        const uint32_t i0y = (uint32_t)((fy - half_w + 1) & (int)mask_y);
        const uint32_t i0z = (uint32_t)((fz - half_w + 1) & (int)mask_z);
        eval_es_weights(ctx->tb, (float)(px - (double)fx), wx);
        eval_es_weights(ctx->tb, (float)(py - (double)fy), wy);
        eval_es_weights(ctx->tb, (float)(pz - (double)fz), wz);
        const float cr = ctx->c[2u * j], ci = ctx->c[2u * j + 1u];
        for (uint32_t rz = 0u; rz < w; rz++) {
            const uint32_t iz = (i0z + rz) & mask_z;
            const float wrz = wz[rz];
            float *slab = ctx->grid + (size_t)iz * xy_floats;
            for (uint32_t ry = 0u; ry < w; ry++) {
                const uint32_t iy = (i0y + ry) & mask_y;
                const float wr = wrz * wy[ry];
                spread_row_neon(slab + (size_t)iy * nfx * 2u, i0x, nfx, w, wx,
                                cr * wr, ci * wr);
            }
        }
    }
}

static bm_status type1_3d_slice(const float *x, const float *y, const float *z,
                                const float *c, uint32_t m, uint32_t nx,
                                uint32_t ny, uint32_t nz, uint32_t nfx,
                                uint32_t nfy, uint32_t nfz, uint32_t w,
                                int inv_fft, int fft_order,
                                const float *inv_phi_x, const float *inv_phi_y,
                                const float *inv_phi_z, float *f_out,
                                uint32_t inner_threads)
{
    const nufft_es_table *tb = get_es_table(w);
    const size_t g_cpx = (size_t)nfx * nfy * nfz;
    float *grid = (float *)nufft_aligned_alloc(g_cpx * 2u * sizeof(float));
    if (grid == NULL) return BM_ERR_MEMORY;
    memset(grid, 0, g_cpx * 2u * sizeof(float));

    const int half_w = (int)(w >> 1);
    const uint32_t mask_x = nfx - 1u, mask_y = nfy - 1u, mask_z = nfz - 1u;

    uint32_t n_pairs = inner_threads;
    if (n_pairs > 1u && m >= 1024u && nfz >= 2u * w) {
        const uint32_t max_pairs = nfz / (2u * w);
        if (n_pairs > max_pairs) n_pairs = max_pairs;
    } else {
        n_pairs = 1u;
    }

    if (n_pairs <= 1u) {
        const size_t xy_floats = (size_t)nfx * nfy * 2u;
        float wx[12], wy[12], wz[12];
        for (uint32_t j = 0u; j < m; j++) {
            const double px = wrap_to_grid(x[j], nfx);
            const double py = wrap_to_grid(y[j], nfy);
            const double pz = wrap_to_grid(z[j], nfz);
            const int fx = (int)floor(px), fy = (int)floor(py), fz = (int)floor(pz);
            const uint32_t i0x = (uint32_t)((fx - half_w + 1) & (int)mask_x);
            const uint32_t i0y = (uint32_t)((fy - half_w + 1) & (int)mask_y);
            const uint32_t i0z = (uint32_t)((fz - half_w + 1) & (int)mask_z);
            eval_es_weights(tb, (float)(px - (double)fx), wx);
            eval_es_weights(tb, (float)(py - (double)fy), wy);
            eval_es_weights(tb, (float)(pz - (double)fz), wz);
            const float cr = c[2u * j], ci = c[2u * j + 1u];
            for (uint32_t rz = 0u; rz < w; rz++) {
                const uint32_t iz = (i0z + rz) & mask_z;
                const float wrz = wz[rz];
                float *slab = grid + (size_t)iz * xy_floats;
                for (uint32_t ry = 0u; ry < w; ry++) {
                    const uint32_t iy = (i0y + ry) & mask_y;
                    const float wr = wrz * wy[ry];
                    spread_row_neon(slab + (size_t)iy * nfx * 2u, i0x, nfx, w,
                                    wx, cr * wr, ci * wr);
                }
            }
        }
    } else {
        const uint32_t n_bands = 2u * n_pairs;
        uint32_t counts[2u * BM_NUFFT_MAX_THREADS + 1u];
        uint32_t offsets[2u * BM_NUFFT_MAX_THREADS + 1u];
        memset(counts, 0, sizeof counts);
        uint32_t *idx = (uint32_t *)malloc((size_t)m * sizeof(uint32_t));
        uint8_t *band_of = (uint8_t *)malloc((size_t)m);
        if (idx == NULL || band_of == NULL) {
            free(idx);
            free(band_of);
            free(grid);
            return BM_ERR_MEMORY;
        }
        for (uint32_t j = 0u; j < m; j++) {
            const double pz = wrap_to_grid(z[j], nfz);
            const uint32_t i0z =
                (uint32_t)(((int)floor(pz) - half_w + 1) & (int)mask_z);
            uint32_t b = (uint32_t)(((uint64_t)i0z * n_bands) / nfz);
            if (b >= n_bands) b = n_bands - 1u;
            band_of[j] = (uint8_t)b;
            counts[b]++;
        }
        offsets[0] = 0u;
        for (uint32_t b = 0u; b < n_bands; b++) {
            offsets[b + 1u] = offsets[b] + counts[b];
            counts[b] = offsets[b];
        }
        for (uint32_t j = 0u; j < m; j++) {
            idx[counts[band_of[j]]++] = j;
        }
        free(band_of);
        spread3d_slab_ctx sctx = {x, y, z, c, idx, offsets, grid, tb,
                                  nfx, nfy, nfz, w, 0u, n_pairs};
        bm_sme_pool_run(spread3d_slab_worker, &sctx, n_pairs);
        sctx.phase = 1u;
        bm_sme_pool_run(spread3d_slab_worker, &sctx, n_pairs);
        free(idx);
    }

    bm_status st = cpu_fft3d_inplace(grid, nfx, nfy, nfz, inv_fft, inner_threads);
    if (st == BM_OK) {
        for (uint32_t iz = 0u; iz < nz; iz++) {
            const uint32_t bz = mode_to_fine_bin(iz, nz, nfz, fft_order);
            const float dz = inv_phi_z[iz];
            for (uint32_t iy = 0u; iy < ny; iy++) {
                const uint32_t by = mode_to_fine_bin(iy, ny, nfy, fft_order);
                const float dyz = dz * inv_phi_y[iy];
                const float *src_row =
                    grid + (((size_t)bz * nfy + by) * nfx) * 2u;
                float *dst_row = f_out + (((size_t)iz * ny + iy) * nx) * 2u;
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    const uint32_t bx = mode_to_fine_bin(ix, nx, nfx, fft_order);
                    const float d = dyz * inv_phi_x[ix];
                    dst_row[2u * ix] = src_row[2u * bx] * d;
                    dst_row[2u * ix + 1u] = src_row[2u * bx + 1u] * d;
                }
            }
        }
    }
    free(grid);
    return st;
}

// ---------------------------------------------------------------------------
// Type-2 Pre-Deconvolution & Gather-Only Interpolation (1D / 2D / 3D)
// ---------------------------------------------------------------------------

typedef struct interp_ctx {
    const float *grid;
    const float *x;
    const float *y;
    const float *z;
    float *c_out;
    const nufft_es_table *tb;
    uint32_t dim;
    uint32_t nfx;
    uint32_t nfy;
    uint32_t nfz;
    uint32_t w;
    uint32_t j0;
    uint32_t j1;
    uint32_t threads;
} interp_ctx;

static void interp_worker(void *vctx, uint32_t tid)
{
    const interp_ctx *ctx = (const interp_ctx *)vctx;
    const uint32_t total = ctx->j1 - ctx->j0;
    const uint32_t p0 =
        ctx->j0 + (uint32_t)(((uint64_t)total * tid) / ctx->threads);
    const uint32_t p1 =
        ctx->j0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / ctx->threads);
    if (p0 >= p1) return;
    const uint32_t w = ctx->w;
    const int half_w = (int)(w >> 1);
    const uint32_t nfx = ctx->nfx, nfy = ctx->nfy, nfz = ctx->nfz;
    const uint32_t mx = nfx - 1u, my = nfy - 1u, mz = nfz - 1u;
    float wx[12], wy[12], wz[12];

    if (ctx->dim == 1u) {
        for (uint32_t j = p0; j < p1; j++) {
            const double px = wrap_to_grid(ctx->x[j], nfx);
            const int fx = (int)floor(px);
            const uint32_t i0x = (uint32_t)((fx - half_w + 1) & (int)mx);
            eval_es_weights(ctx->tb, (float)(px - (double)fx), wx);
            float ar = 0.0f, ai = 0.0f;
            interp_row_neon(ctx->grid, i0x, nfx, w, wx, &ar, &ai);
            ctx->c_out[2u * j] = ar;
            ctx->c_out[2u * j + 1u] = ai;
        }
    } else if (ctx->dim == 2u) {
        for (uint32_t j = p0; j < p1; j++) {
            const double px = wrap_to_grid(ctx->x[j], nfx);
            const double py = wrap_to_grid(ctx->y[j], nfy);
            const int fx = (int)floor(px), fy = (int)floor(py);
            const uint32_t i0x = (uint32_t)((fx - half_w + 1) & (int)mx);
            const uint32_t i0y = (uint32_t)((fy - half_w + 1) & (int)my);
            eval_es_weights(ctx->tb, (float)(px - (double)fx), wx);
            eval_es_weights(ctx->tb, (float)(py - (double)fy), wy);
            float sr = 0.0f, si = 0.0f;
            for (uint32_t ry = 0u; ry < w; ry++) {
                const uint32_t iy = (i0y + ry) & my;
                float rr = 0.0f, ri = 0.0f;
                interp_row_neon(ctx->grid + (size_t)iy * nfx * 2u, i0x, nfx, w,
                                wx, &rr, &ri);
                sr = fmaf(wy[ry], rr, sr);
                si = fmaf(wy[ry], ri, si);
            }
            ctx->c_out[2u * j] = sr;
            ctx->c_out[2u * j + 1u] = si;
        }
    } else {
        const size_t xy_floats = (size_t)nfx * nfy * 2u;
        for (uint32_t j = p0; j < p1; j++) {
            const double px = wrap_to_grid(ctx->x[j], nfx);
            const double py = wrap_to_grid(ctx->y[j], nfy);
            const double pz = wrap_to_grid(ctx->z[j], nfz);
            const int fx = (int)floor(px), fy = (int)floor(py), fz = (int)floor(pz);
            const uint32_t i0x = (uint32_t)((fx - half_w + 1) & (int)mx);
            const uint32_t i0y = (uint32_t)((fy - half_w + 1) & (int)my);
            const uint32_t i0z = (uint32_t)((fz - half_w + 1) & (int)mz);
            eval_es_weights(ctx->tb, (float)(px - (double)fx), wx);
            eval_es_weights(ctx->tb, (float)(py - (double)fy), wy);
            eval_es_weights(ctx->tb, (float)(pz - (double)fz), wz);
            float sr = 0.0f, si = 0.0f;
            for (uint32_t rz = 0u; rz < w; rz++) {
                const uint32_t iz = (i0z + rz) & mz;
                const float *slab = ctx->grid + (size_t)iz * xy_floats;
                float zr = 0.0f, zi = 0.0f;
                for (uint32_t ry = 0u; ry < w; ry++) {
                    const uint32_t iy = (i0y + ry) & my;
                    float rr = 0.0f, ri = 0.0f;
                    interp_row_neon(slab + (size_t)iy * nfx * 2u, i0x, nfx, w,
                                    wx, &rr, &ri);
                    zr = fmaf(wy[ry], rr, zr);
                    zi = fmaf(wy[ry], ri, zi);
                }
                sr = fmaf(wz[rz], zr, sr);
                si = fmaf(wz[rz], zi, si);
            }
            ctx->c_out[2u * j] = sr;
            ctx->c_out[2u * j + 1u] = si;
        }
    }
}

// Hidden helper for BM_NUFFT_HETERO B == 1 Type-2 M-splitting on a shared grid!
NUFFT_HIDDEN bm_status bm_nufft_cpu_type2_interp_range(
    const float *grid, uint32_t dim, uint32_t nfx, uint32_t nfy, uint32_t nfz,
    const float *x, const float *y, const float *z, float *c_out, uint32_t j0,
    uint32_t j1, uint32_t w, uint32_t threads)
{
    if (j0 >= j1) return BM_OK;
    const uint32_t n = j1 - j0;
    if (check_finite_f32(x + j0, n) != BM_OK) return BM_ERR_NONFINITE;
    if (dim >= 2u && check_finite_f32(y + j0, n) != BM_OK) {
        return BM_ERR_NONFINITE;
    }
    if (dim >= 3u && check_finite_f32(z + j0, n) != BM_OK) {
        return BM_ERR_NONFINITE;
    }
    const uint32_t th = (threads > 1u && n >= 256u) ? threads : 1u;
    interp_ctx ictx = {grid, x, y, z, c_out, get_es_table(w), dim, nfx, nfy,
                       nfz, w, j0, j1, th};
    if (th <= 1u) {
        interp_worker(&ictx, 0u);
    } else {
        bm_sme_pool_run(interp_worker, &ictx, th);
    }
    return check_finite_and_peak_c32(c_out + (size_t)j0 * 2u, n, NULL);
}

static bm_status type2_1d_slice(const float *x, const float *f, uint32_t m,
                                uint32_t nx, uint32_t nfx, uint32_t w,
                                int inv_fft, int fft_order,
                                const float *inv_phi_x, float *c_out,
                                uint32_t inner_threads)
{
    float *grid = (float *)nufft_aligned_alloc((size_t)nfx * 2u * sizeof(float));
    if (grid == NULL) return BM_ERR_MEMORY;
    memset(grid, 0, (size_t)nfx * 2u * sizeof(float));
    for (uint32_t ix = 0u; ix < nx; ix++) {
        const uint32_t bx = mode_to_fine_bin(ix, nx, nfx, fft_order);
        const float d = inv_phi_x[ix];
        grid[2u * bx] = f[2u * ix] * d;
        grid[2u * bx + 1u] = f[2u * ix + 1u] * d;
    }
    bm_status st = cpu_fft1d_any(grid, nfx, inv_fft, inner_threads);
    if (st == BM_OK) {
        const uint32_t th = (inner_threads > 1u && m >= 512u) ? inner_threads : 1u;
        interp_ctx ictx = {grid, x, NULL, NULL, c_out, get_es_table(w), 1u,
                           nfx, 1u, 1u, w, 0u, m, th};
        if (th <= 1u) interp_worker(&ictx, 0u);
        else bm_sme_pool_run(interp_worker, &ictx, th);
    }
    free(grid);
    return st;
}

static bm_status type2_2d_slice(const float *x, const float *y, const float *f,
                                uint32_t m, uint32_t nx, uint32_t ny,
                                uint32_t nfx, uint32_t nfy, uint32_t w,
                                int inv_fft, int fft_order,
                                const float *inv_phi_x, const float *inv_phi_y,
                                float *c_out, uint32_t inner_threads)
{
    const size_t g_cpx = (size_t)nfx * nfy;
    float *grid = (float *)nufft_aligned_alloc(g_cpx * 2u * sizeof(float));
    if (grid == NULL) return BM_ERR_MEMORY;
    memset(grid, 0, g_cpx * 2u * sizeof(float));
    for (uint32_t iy = 0u; iy < ny; iy++) {
        const uint32_t by = mode_to_fine_bin(iy, ny, nfy, fft_order);
        const float dy = inv_phi_y[iy];
        const float *src_row = f + (size_t)iy * nx * 2u;
        float *dst_row = grid + (size_t)by * nfx * 2u;
        for (uint32_t ix = 0u; ix < nx; ix++) {
            const uint32_t bx = mode_to_fine_bin(ix, nx, nfx, fft_order);
            const float d = dy * inv_phi_x[ix];
            dst_row[2u * bx] = src_row[2u * ix] * d;
            dst_row[2u * bx + 1u] = src_row[2u * ix + 1u] * d;
        }
    }
    bm_status st = cpu_fft2d_inplace(grid, nfx, nfy, inv_fft, inner_threads);
    if (st == BM_OK) {
        const uint32_t th = (inner_threads > 1u && m >= 256u) ? inner_threads : 1u;
        interp_ctx ictx = {grid, x, y, NULL, c_out, get_es_table(w), 2u,
                           nfx, nfy, 1u, w, 0u, m, th};
        if (th <= 1u) interp_worker(&ictx, 0u);
        else bm_sme_pool_run(interp_worker, &ictx, th);
    }
    free(grid);
    return st;
}

static bm_status type2_3d_slice(const float *x, const float *y, const float *z,
                                const float *f, uint32_t m, uint32_t nx,
                                uint32_t ny, uint32_t nz, uint32_t nfx,
                                uint32_t nfy, uint32_t nfz, uint32_t w,
                                int inv_fft, int fft_order,
                                const float *inv_phi_x, const float *inv_phi_y,
                                const float *inv_phi_z, float *c_out,
                                uint32_t inner_threads)
{
    const size_t g_cpx = (size_t)nfx * nfy * nfz;
    float *grid = (float *)nufft_aligned_alloc(g_cpx * 2u * sizeof(float));
    if (grid == NULL) return BM_ERR_MEMORY;
    memset(grid, 0, g_cpx * 2u * sizeof(float));
    for (uint32_t iz = 0u; iz < nz; iz++) {
        const uint32_t bz = mode_to_fine_bin(iz, nz, nfz, fft_order);
        const float dz = inv_phi_z[iz];
        for (uint32_t iy = 0u; iy < ny; iy++) {
            const uint32_t by = mode_to_fine_bin(iy, ny, nfy, fft_order);
            const float dyz = dz * inv_phi_y[iy];
            const float *src_row = f + (((size_t)iz * ny + iy) * nx) * 2u;
            float *dst_row = grid + (((size_t)bz * nfy + by) * nfx) * 2u;
            for (uint32_t ix = 0u; ix < nx; ix++) {
                const uint32_t bx = mode_to_fine_bin(ix, nx, nfx, fft_order);
                const float d = dyz * inv_phi_x[ix];
                dst_row[2u * bx] = src_row[2u * ix] * d;
                dst_row[2u * bx + 1u] = src_row[2u * ix + 1u] * d;
            }
        }
    }
    bm_status st = cpu_fft3d_inplace(grid, nfx, nfy, nfz, inv_fft, inner_threads);
    if (st == BM_OK) {
        const uint32_t th = (inner_threads > 1u && m >= 128u) ? inner_threads : 1u;
        interp_ctx ictx = {grid, x, y, z, c_out, get_es_table(w), 3u,
                           nfx, nfy, nfz, w, 0u, m, th};
        if (th <= 1u) interp_worker(&ictx, 0u);
        else bm_sme_pool_run(interp_worker, &ictx, th);
    }
    free(grid);
    return st;
}

// ---------------------------------------------------------------------------
// Type-3 Non-Uniform to Non-Uniform (1D & 2D)
// ---------------------------------------------------------------------------

// 3-point quadratic interpolation into 1 / psi_hat_cont(xi) LUT on [0, pi*w/4].
static inline float eval_cont_inv_lut(const nufft_es_table *tb, float abs_xi)
{
    const float xi_max = (float)(0.25 * M_PI * (double)tb->w);
    float pos = (abs_xi / xi_max) * (float)NUFFT_CONT_LUT_N;
    if (pos <= 0.0f) return tb->inv_cont_lut[0];
    if (pos >= (float)NUFFT_CONT_LUT_N) {
        return tb->inv_cont_lut[NUFFT_CONT_LUT_N];
    }
    uint32_t i = (uint32_t)pos;
    if (i >= NUFFT_CONT_LUT_N - 1u) i = NUFFT_CONT_LUT_N - 2u;
    const float t = pos - (float)i;
    const float y0 = tb->inv_cont_lut[i];
    const float y1 = tb->inv_cont_lut[i + 1u];
    const float y2 = tb->inv_cont_lut[i + 2u];
    const float a = 0.5f * (y0 - 2.0f * y1 + y2);
    const float b = 0.5f * (-3.0f * y0 + 4.0f * y1 - y2);
    return fmaf(fmaf(a, t, b), t, y0);
}

typedef struct type3_axis_plan {
    double x0;
    double s0;
    double X;
    double S;
    double dx;
    uint32_t nf;
} type3_axis_plan;

NUFFT_HIDDEN bm_status bm_nufft_type3_plan_axis(const float *x, uint32_t m,
                                                const float *s, uint32_t k,
                                                uint32_t w, uint32_t nf_hint,
                                                uint32_t max_nf,
                                                type3_axis_plan *out)
{
    double xmin = (double)x[0], xmax = xmin;
    for (uint32_t j = 0u; j < m; j++) {
        if (!isfinite(x[j])) return BM_ERR_NONFINITE;
        const double v = (double)x[j];
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
    }
    double smin = (double)s[0], smax = smin;
    for (uint32_t i = 0u; i < k; i++) {
        if (!isfinite(s[i])) return BM_ERR_NONFINITE;
        const double v = (double)s[i];
        if (v < smin) smin = v;
        if (v > smax) smax = v;
    }
    const double x0 = 0.5 * (xmin + xmax);
    const double X = 0.5 * (xmax - xmin);
    const double s0 = 0.5 * (smin + smax);
    const double S = 0.5 * (smax - smin);
    if (!isfinite(x0) || !isfinite(X) || !isfinite(s0) || !isfinite(S)) {
        return BM_ERR_RANGE;
    }
    const double x_eff = X > 1e-6 ? X : 1e-6;
    const double s_eff = S > 1e-6 ? S : 1e-6;
    const double need_d = (8.0 / M_PI) * x_eff * s_eff + 2.0 * (double)w + 4.0;
    if (!isfinite(need_d) || need_d > (double)max_nf) return BM_ERR_RANGE;
    uint32_t need = (uint32_t)ceil(need_d);
    if (need < 32u) need = 32u;
    uint32_t nf = 0u;
    if (nf_hint != 0u) {
        if (nf_hint < need || nf_hint > max_nf) return BM_ERR_RANGE;
        nf = nf_hint;
    } else {
        nf = nufft_next_pow2_u32(need);
        if (nf == 0u || nf > max_nf) return BM_ERR_RANGE;
    }
    const double h_avail = 0.25 * (double)nf - 1.0 - 0.5 * (double)w;
    const double dx = sqrt((0.5 * M_PI / s_eff) * (x_eff / h_avail));
    out->x0 = x0;
    out->s0 = s0;
    out->X = X;
    out->S = S;
    out->dx = dx;
    out->nf = nf;
    return BM_OK;
}

static bm_status type3_1d_slice(const float *x, const float *c, uint32_t m,
                                const float *s, uint32_t k, uint32_t w,
                                bm_nufft_sign isign, uint32_t nf_hint,
                                float *f_out, uint32_t inner_threads,
                                uint32_t *nf_used)
{
    type3_axis_plan ap;
    bm_status st = bm_nufft_type3_plan_axis(x, m, s, k, w, nf_hint,
                                            BM_NUFFT_MAX_TYPE3_1D, &ap);
    if (st != BM_OK) return st;
    const uint32_t nf = ap.nf;
    const uint32_t n1 = nf >> 1;
    const int half_n1 = (int)(n1 >> 1);
    const int half_w = (int)(w >> 1);
    const uint32_t mask = nf - 1u;
    const double sgn = (isign == BM_NUFFT_SIGN_POS) ? 1.0 : -1.0;
    const int inv_fft = (isign == BM_NUFFT_SIGN_POS) ? 1 : 0;
    const nufft_es_table *tb = get_es_table(w);

    float *grid = (float *)nufft_aligned_alloc((size_t)nf * 2u * sizeof(float));
    float *inv_phi = (float *)malloc((size_t)n1 * sizeof(float));
    if (grid == NULL || inv_phi == NULL) {
        free(grid);
        free(inv_phi);
        return BM_ERR_MEMORY;
    }
    memset(grid, 0, (size_t)nf * 2u * sizeof(float));
    bm_nufft_build_deconv_1d(n1, nf, w, 0, inv_phi);

    // Step 1: pre-modulate & spread onto grid[n mod nf] for n in [-n1/2, n1/2)
    float wx[12];
    const double inv_dx = 1.0 / ap.dx;
    for (uint32_t j = 0u; j < m; j++) {
        const double xt = (double)x[j] - ap.x0;
        double cr_p, ci_p;
        sincos_mod2pi(sgn * ap.s0 * xt, &cr_p, &ci_p);
        const float cr0 = c[2u * j], ci0 = c[2u * j + 1u];
        const float cr = (float)((double)cr0 * cr_p - (double)ci0 * ci_p);
        const float ci = (float)((double)cr0 * ci_p + (double)ci0 * cr_p);
        const double p = xt * inv_dx;
        const int fi = (int)floor(p);
        const float u = (float)(p - (double)fi);
        const uint32_t i0 = (uint32_t)((fi - half_w + 1) & (int)mask);
        eval_es_weights(tb, u, wx);
        spread_row_neon(grid, i0, nf, w, wx, cr, ci);
    }

    // Step 2: Type-2 pre-deconvolution on active modes n in [-n1/2, n1/2 - 1]
    for (uint32_t idx = 0u; idx < n1; idx++) {
        const int n = (int)idx - half_n1;
        const uint32_t b = (uint32_t)(n < 0 ? (n + (int)nf) : n);
        const float d = inv_phi[idx];
        grid[2u * b] *= d;
        grid[2u * b + 1u] *= d;
    }
    free(inv_phi);

    // Step 3: Unnormalized FFT of length nf
    st = cpu_fft1d_any(grid, nf, inv_fft, inner_threads);
    if (st == BM_OK) {
        // Step 4: Interpolate at s'_k = (s_k - s0) * dx, post-deconvolve & post-modulate
        const double scale_q = (double)nf * NUFFT_INV_TWO_PI;
        const float half_w_f = 0.5f * (float)w;
        for (uint32_t i = 0u; i < k; i++) {
            const double st_k = (double)s[i] - ap.s0;
            const double sp = st_k * ap.dx; // in [-pi/2, pi/2]
            double q = sp * scale_q;
            if (q < 0.0) q += (double)nf;
            if (q >= (double)nf) q -= (double)nf;
            const int fi = (int)floor(q);
            const float u = (float)(q - (double)fi);
            const uint32_t i0 = (uint32_t)((fi - half_w + 1) & (int)mask);
            eval_es_weights(tb, u, wx);
            float ar = 0.0f, ai = 0.0f;
            interp_row_neon(grid, i0, nf, w, wx, &ar, &ai);
            const float dec = eval_cont_inv_lut(tb, half_w_f * fabsf((float)sp));
            ar *= dec;
            ai *= dec;
            double cr_p, ci_p;
            sincos_mod2pi(sgn * (double)s[i] * ap.x0, &cr_p, &ci_p);
            f_out[2u * i] = (float)((double)ar * cr_p - (double)ai * ci_p);
            f_out[2u * i + 1u] = (float)((double)ar * ci_p + (double)ai * cr_p);
        }
    }
    free(grid);
    if (nf_used != NULL) *nf_used = nf;
    return st;
}

typedef struct type3_2d_interp_ctx {
    const float *grid;
    const float *sx;
    const float *sy;
    float *f_out;
    const nufft_es_table *tb;
    type3_axis_plan ax;
    type3_axis_plan ay;
    uint32_t w;
    uint32_t k;
    double sgn;
    uint32_t threads;
} type3_2d_interp_ctx;

static void type3_2d_interp_worker(void *vctx, uint32_t tid)
{
    const type3_2d_interp_ctx *ctx = (const type3_2d_interp_ctx *)vctx;
    const uint32_t i0_k = (uint32_t)(((uint64_t)ctx->k * tid) / ctx->threads);
    const uint32_t i1_k =
        (uint32_t)(((uint64_t)ctx->k * (tid + 1u)) / ctx->threads);
    if (i0_k >= i1_k) return;
    const uint32_t nfx = ctx->ax.nf, nfy = ctx->ay.nf, w = ctx->w;
    const uint32_t mx = nfx - 1u, my = nfy - 1u;
    const int half_w = (int)(w >> 1);
    const float half_w_f = 0.5f * (float)w;
    const double sqx = (double)nfx * NUFFT_INV_TWO_PI;
    const double sqy = (double)nfy * NUFFT_INV_TWO_PI;
    float wx[12], wy[12];
    for (uint32_t i = i0_k; i < i1_k; i++) {
        const double spx = ((double)ctx->sx[i] - ctx->ax.s0) * ctx->ax.dx;
        const double spy = ((double)ctx->sy[i] - ctx->ay.s0) * ctx->ay.dx;
        double qx = spx * sqx;
        if (qx < 0.0) qx += (double)nfx;
        if (qx >= (double)nfx) qx -= (double)nfx;
        double qy = spy * sqy;
        if (qy < 0.0) qy += (double)nfy;
        if (qy >= (double)nfy) qy -= (double)nfy;
        const int fix = (int)floor(qx), fiy = (int)floor(qy);
        const uint32_t ix0 = (uint32_t)((fix - half_w + 1) & (int)mx);
        const uint32_t iy0 = (uint32_t)((fiy - half_w + 1) & (int)my);
        eval_es_weights(ctx->tb, (float)(qx - (double)fix), wx);
        eval_es_weights(ctx->tb, (float)(qy - (double)fiy), wy);
        float sr = 0.0f, si = 0.0f;
        for (uint32_t ry = 0u; ry < w; ry++) {
            const uint32_t iy = (iy0 + ry) & my;
            float rr = 0.0f, ri = 0.0f;
            interp_row_neon(ctx->grid + (size_t)iy * nfx * 2u, ix0, nfx, w, wx,
                            &rr, &ri);
            sr = fmaf(wy[ry], rr, sr);
            si = fmaf(wy[ry], ri, si);
        }
        const float dec =
            eval_cont_inv_lut(ctx->tb, half_w_f * fabsf((float)spx)) *
            eval_cont_inv_lut(ctx->tb, half_w_f * fabsf((float)spy));
        sr *= dec;
        si *= dec;
        double cr_p, ci_p;
        sincos_mod2pi(ctx->sgn * ((double)ctx->sx[i] * ctx->ax.x0 +
                                  (double)ctx->sy[i] * ctx->ay.x0),
                      &cr_p, &ci_p);
        ctx->f_out[2u * i] = (float)((double)sr * cr_p - (double)si * ci_p);
        ctx->f_out[2u * i + 1u] = (float)((double)sr * ci_p + (double)si * cr_p);
    }
}

typedef struct type3_2d_spread_ctx {
    const float *x;
    const float *y;
    const float *c;
    const uint32_t *idx;
    const uint32_t *offsets;
    float *grid;
    const nufft_es_table *tb;
    type3_axis_plan ax;
    type3_axis_plan ay;
    uint32_t w;
    double sgn;
    uint32_t phase;
    uint32_t n_pairs;
} type3_2d_spread_ctx;

static void type3_2d_spread_worker(void *vctx, uint32_t tid)
{
    const type3_2d_spread_ctx *ctx = (const type3_2d_spread_ctx *)vctx;
    if (tid >= ctx->n_pairs) return;
    const uint32_t band = 2u * tid + ctx->phase;
    const uint32_t s0 = ctx->offsets[band];
    const uint32_t s1 = ctx->offsets[band + 1u];
    const uint32_t nfx = ctx->ax.nf, nfy = ctx->ay.nf, w = ctx->w;
    const uint32_t mx = nfx - 1u, my = nfy - 1u;
    const int half_w = (int)(w >> 1);
    const double inv_dx = 1.0 / ctx->ax.dx;
    const double inv_dy = 1.0 / ctx->ay.dx;
    float wx[12], wy[12];
    for (uint32_t pos = s0; pos < s1; pos++) {
        const uint32_t j = ctx->idx[pos];
        const double xt = (double)ctx->x[j] - ctx->ax.x0;
        const double yt = (double)ctx->y[j] - ctx->ay.x0;
        double cr_p, ci_p;
        sincos_mod2pi(ctx->sgn * (ctx->ax.s0 * xt + ctx->ay.s0 * yt), &cr_p,
                      &ci_p);
        const float cr0 = ctx->c[2u * j], ci0 = ctx->c[2u * j + 1u];
        const float cr = (float)((double)cr0 * cr_p - (double)ci0 * ci_p);
        const float ci = (float)((double)cr0 * ci_p + (double)ci0 * cr_p);
        const double px = xt * inv_dx, py = yt * inv_dy;
        const int fx = (int)floor(px), fy = (int)floor(py);
        const uint32_t i0x = (uint32_t)((fx - half_w + 1) & (int)mx);
        const uint32_t i0y = (uint32_t)((fy - half_w + 1) & (int)my);
        eval_es_weights(ctx->tb, (float)(px - (double)fx), wx);
        eval_es_weights(ctx->tb, (float)(py - (double)fy), wy);
        for (uint32_t ry = 0u; ry < w; ry++) {
            const uint32_t iy = (i0y + ry) & my;
            const float wr = wy[ry];
            spread_row_neon(ctx->grid + (size_t)iy * nfx * 2u, i0x, nfx, w, wx,
                            cr * wr, ci * wr);
        }
    }
}

static bm_status type3_2d_slice(const float *x, const float *y, const float *c,
                                uint32_t m, const float *sx, const float *sy,
                                uint32_t k, uint32_t w, bm_nufft_sign isign,
                                uint32_t nf_x_hint, uint32_t nf_y_hint,
                                float *f_out, uint32_t inner_threads,
                                uint32_t *nfx_used, uint32_t *nfy_used)
{
    type3_axis_plan ax, ay;
    bm_status st = bm_nufft_type3_plan_axis(x, m, sx, k, w, nf_x_hint,
                                            BM_NUFFT_MAX_TYPE3_2D, &ax);
    if (st != BM_OK) return st;
    st = bm_nufft_type3_plan_axis(y, m, sy, k, w, nf_y_hint,
                                   BM_NUFFT_MAX_TYPE3_2D, &ay);
    if (st != BM_OK) return st;
    const uint32_t nfx = ax.nf, nfy = ay.nf;
    if ((uint64_t)nfx * (uint64_t)nfy * 8ull > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    const uint32_t n1x = nfx >> 1, n1y = nfy >> 1;
    const int half_n1x = (int)(n1x >> 1), half_n1y = (int)(n1y >> 1);
    const int half_w = (int)(w >> 1);
    const uint32_t mx = nfx - 1u, my = nfy - 1u;
    const double sgn = (isign == BM_NUFFT_SIGN_POS) ? 1.0 : -1.0;
    const int inv_fft = (isign == BM_NUFFT_SIGN_POS) ? 1 : 0;
    const nufft_es_table *tb = get_es_table(w);

    const size_t g_cpx = (size_t)nfx * nfy;
    float *grid = (float *)nufft_aligned_alloc(g_cpx * 2u * sizeof(float));
    float *ipx = (float *)malloc((size_t)n1x * sizeof(float));
    float *ipy = (float *)malloc((size_t)n1y * sizeof(float));
    if (grid == NULL || ipx == NULL || ipy == NULL) {
        free(grid);
        free(ipx);
        free(ipy);
        return BM_ERR_MEMORY;
    }
    memset(grid, 0, g_cpx * 2u * sizeof(float));
    bm_nufft_build_deconv_1d(n1x, nfx, w, 0, ipx);
    bm_nufft_build_deconv_1d(n1y, nfy, w, 0, ipy);

    uint32_t n_pairs = inner_threads;
    if (n_pairs > 1u && m >= 2048u && nfy >= 2u * w) {
        const uint32_t mp = nfy / (2u * w);
        if (n_pairs > mp) n_pairs = mp;
    } else {
        n_pairs = 1u;
    }

    if (n_pairs <= 1u) {
        const double inv_dx = 1.0 / ax.dx, inv_dy = 1.0 / ay.dx;
        float wx[12], wy[12];
        for (uint32_t j = 0u; j < m; j++) {
            const double xt = (double)x[j] - ax.x0;
            const double yt = (double)y[j] - ay.x0;
            double cr_p, ci_p;
            sincos_mod2pi(sgn * (ax.s0 * xt + ay.s0 * yt), &cr_p, &ci_p);
            const float cr0 = c[2u * j], ci0 = c[2u * j + 1u];
            const float cr = (float)((double)cr0 * cr_p - (double)ci0 * ci_p);
            const float ci = (float)((double)cr0 * ci_p + (double)ci0 * cr_p);
            const double px = xt * inv_dx, py = yt * inv_dy;
            const int fx = (int)floor(px), fy = (int)floor(py);
            const uint32_t i0x = (uint32_t)((fx - half_w + 1) & (int)mx);
            const uint32_t i0y = (uint32_t)((fy - half_w + 1) & (int)my);
            eval_es_weights(tb, (float)(px - (double)fx), wx);
            eval_es_weights(tb, (float)(py - (double)fy), wy);
            for (uint32_t ry = 0u; ry < w; ry++) {
                const uint32_t iy = (i0y + ry) & my;
                const float wr = wy[ry];
                spread_row_neon(grid + (size_t)iy * nfx * 2u, i0x, nfx, w, wx,
                                cr * wr, ci * wr);
            }
        }
    } else {
        const uint32_t n_bands = 2u * n_pairs;
        uint32_t counts[2u * BM_NUFFT_MAX_THREADS + 1u];
        uint32_t offsets[2u * BM_NUFFT_MAX_THREADS + 1u];
        memset(counts, 0, sizeof counts);
        uint32_t *idx = (uint32_t *)malloc((size_t)m * sizeof(uint32_t));
        uint8_t *bof = (uint8_t *)malloc((size_t)m);
        if (idx == NULL || bof == NULL) {
            free(idx); free(bof); free(grid); free(ipx); free(ipy);
            return BM_ERR_MEMORY;
        }
        const double inv_dy = 1.0 / ay.dx;
        for (uint32_t j = 0u; j < m; j++) {
            const double py = ((double)y[j] - ay.x0) * inv_dy;
            const uint32_t i0y =
                (uint32_t)(((int)floor(py) - half_w + 1) & (int)my);
            uint32_t b = (uint32_t)(((uint64_t)i0y * n_bands) / nfy);
            if (b >= n_bands) b = n_bands - 1u;
            bof[j] = (uint8_t)b;
            counts[b]++;
        }
        offsets[0] = 0u;
        for (uint32_t b = 0u; b < n_bands; b++) {
            offsets[b + 1u] = offsets[b] + counts[b];
            counts[b] = offsets[b];
        }
        for (uint32_t j = 0u; j < m; j++) idx[counts[bof[j]]++] = j;
        free(bof);
        type3_2d_spread_ctx sctx = {x, y, c, idx, offsets, grid, tb, ax, ay,
                                    w, sgn, 0u, n_pairs};
        bm_sme_pool_run(type3_2d_spread_worker, &sctx, n_pairs);
        sctx.phase = 1u;
        bm_sme_pool_run(type3_2d_spread_worker, &sctx, n_pairs);
        free(idx);
    }

    // Type-2 pre-deconvolution on active 2D modes [-n1y/2, n1y/2) x [-n1x/2, n1x/2)
    for (uint32_t iy = 0u; iy < n1y; iy++) {
        const int ny_i = (int)iy - half_n1y;
        const uint32_t by = (uint32_t)(ny_i < 0 ? (ny_i + (int)nfy) : ny_i);
        const float dy = ipy[iy];
        float *row = grid + (size_t)by * nfx * 2u;
        for (uint32_t ix = 0u; ix < n1x; ix++) {
            const int nx_i = (int)ix - half_n1x;
            const uint32_t bx = (uint32_t)(nx_i < 0 ? (nx_i + (int)nfx) : nx_i);
            const float d = dy * ipx[ix];
            row[2u * bx] *= d;
            row[2u * bx + 1u] *= d;
        }
    }
    free(ipx);
    free(ipy);

    st = cpu_fft2d_inplace(grid, nfx, nfy, inv_fft, inner_threads);
    if (st == BM_OK) {
        const uint32_t th = (inner_threads > 1u && k >= 256u) ? inner_threads : 1u;
        type3_2d_interp_ctx ictx = {grid, sx, sy, f_out, tb, ax, ay, w, k, sgn,
                                    th};
        if (th <= 1u) type3_2d_interp_worker(&ictx, 0u);
        else bm_sme_pool_run(type3_2d_interp_worker, &ictx, th);
    }
    free(grid);
    if (nfx_used != NULL) *nfx_used = nfx;
    if (nfy_used != NULL) *nfy_used = nfy;
    return st;
}

// ---------------------------------------------------------------------------
// Batched Prime-Length Chirp-Z / Bluestein Zoom FFT (Shared Chirp Builder)
// ---------------------------------------------------------------------------

// Computes exact phase (n^2 / 2) * tau_turns + lin * alpha_turns mod 1.0 using
// 26+26 split arithmetic so 64-bit n^2 never loses phase bits up to N > 10^6.
static inline double czt_quad_turns(uint64_t n, double tau_hi, double tau_lo,
                                    double tau_26)
{
    const uint64_t n2 = n * n;
    const uint64_t half = n2 >> 1;
    const uint64_t lo = half & ((1ull << 26) - 1ull);
    const uint64_t hi = half >> 26;
    double t = (double)lo * tau_hi;
    t -= floor(t);
    double t2 = (double)hi * tau_26;
    t2 -= floor(t2);
    double t3 = (double)half * tau_lo;
    t3 -= floor(t3);
    double s = t + t2 + t3;
    if ((n2 & 1ull) != 0ull) s += 0.5 * (tau_hi + tau_lo);
    s -= floor(s);
    return s;
}

// Builds pre_chirp[n_in], post_chirp[n_out], and time-domain filter h_buf[L]
// (all interleaved float2). Enforces spiral overflow guard <= exp(+-80).
NUFFT_HIDDEN bm_status bm_nufft_czt_build_chirps(
    uint32_t n_in, uint32_t n_out, uint32_t L, float a_re, float a_im,
    float w_re, float w_im, float *pre_chirp, float *post_chirp, float *h_buf)
{
    if (!isfinite(a_re) || !isfinite(a_im) || !isfinite(w_re) ||
        !isfinite(w_im)) {
        return BM_ERR_NONFINITE;
    }
    const double ar = (double)a_re, ai = (double)a_im;
    const double wr = (double)w_re, wi = (double)w_im;
    const double mag_a = hypot(ar, ai);
    const double mag_w = hypot(wr, wi);
    if (mag_a == 0.0 || mag_w == 0.0) return BM_ERR_RANGE;

    // Snap values within 0.5*FLT_EPSILON of magnitude 1 to exact magnitude 1 so
    // float32 quantization of (cos(theta), sin(theta)) never blows up |W|^(N^2/2)
    // on large prime-length DFTs and zoom contours (e.g. N >= 16381).
    const int mag1_a = (fabs(mag_a - 1.0) <= 6e-8);
    const int mag1_w = (fabs(mag_w - 1.0) <= 6e-8);
    const double log_a = mag1_a ? 0.0 : log(mag_a);
    const double log_w = mag1_w ? 0.0 : log(mag_w);
    const double max_n = (double)(n_in > 1u ? (n_in - 1u) : 0u);
    const double max_k = (double)(n_out > 1u ? (n_out - 1u) : 0u);
    const double max_m = max_n > max_k ? max_n : max_k;
    // Check worst-case chirp magnitudes across pre, filter, and post chirps
    const double lim_h = 0.5 * max_m * max_m * fabs(log_w);
    const double lim_pre =
        fabs(max_n * log_a) + 0.5 * max_n * max_n * fabs(log_w);
    const double lim_post = 0.5 * max_k * max_k * fabs(log_w);
    if (!isfinite(lim_h) || !isfinite(lim_pre) || !isfinite(lim_post) ||
        lim_h > NUFFT_CZT_LOG_LIMIT || lim_pre > NUFFT_CZT_LOG_LIMIT ||
        lim_post > NUFFT_CZT_LOG_LIMIT) {
        return BM_ERR_RANGE;
    }

    const double th_a = atan2(ai, ar);
    const double th_w = atan2(wi, wr);
    const double tau_a = th_a * NUFFT_INV_TWO_PI;
    const double tau_w = th_w * NUFFT_INV_TWO_PI;
    // Split tau_w into 26-bit hi + lo
    const double scale26 = (double)(1ull << 26);
    const double tau_hi = floor(tau_w * scale26) / scale26;
    const double tau_lo = tau_w - tau_hi;
    double tau_26 = tau_hi * scale26;
    tau_26 -= floor(tau_26);

    if (pre_chirp != NULL) {
        for (uint32_t n = 0u; n < n_in; n++) {
            double qt = czt_quad_turns((uint64_t)n, tau_hi, tau_lo, tau_26);
            double lt = -(double)n * tau_a;
            lt -= floor(lt);
            double tr = qt + lt;
            tr -= floor(tr);
            const double ang = tr * NUFFT_TWO_PI;
            const double mag =
                (mag1_a && mag1_w)
                    ? 1.0
                    : exp(-(double)n * log_a +
                          0.5 * (double)n * (double)n * log_w);
            pre_chirp[2u * n] = (float)(mag * cos(ang));
            pre_chirp[2u * n + 1u] = (float)(mag * sin(ang));
        }
    }
    if (post_chirp != NULL) {
        for (uint32_t k = 0u; k < n_out; k++) {
            const double qt =
                czt_quad_turns((uint64_t)k, tau_hi, tau_lo, tau_26);
            const double ang = qt * NUFFT_TWO_PI;
            const double mag =
                mag1_w ? 1.0 : exp(0.5 * (double)k * (double)k * log_w);
            post_chirp[2u * k] = (float)(mag * cos(ang));
            post_chirp[2u * k + 1u] = (float)(mag * sin(ang));
        }
    }
    if (h_buf != NULL) {
        memset(h_buf, 0, (size_t)L * 2u * sizeof(float));
        for (uint32_t k = 0u; k < n_out; k++) {
            const double qt =
                czt_quad_turns((uint64_t)k, tau_hi, tau_lo, tau_26);
            const double ang = -qt * NUFFT_TWO_PI;
            const double mag =
                mag1_w ? 1.0 : exp(-0.5 * (double)k * (double)k * log_w);
            h_buf[2u * k] = (float)(mag * cos(ang));
            h_buf[2u * k + 1u] = (float)(mag * sin(ang));
        }
        for (uint32_t n = 1u; n < n_in; n++) {
            const double qt =
                czt_quad_turns((uint64_t)n, tau_hi, tau_lo, tau_26);
            const double ang = -qt * NUFFT_TWO_PI;
            const double mag =
                mag1_w ? 1.0 : exp(-0.5 * (double)n * (double)n * log_w);
            const uint32_t idx = L - n;
            h_buf[2u * idx] = (float)(mag * cos(ang));
            h_buf[2u * idx + 1u] = (float)(mag * sin(ang));
        }
    }
    return BM_OK;
}

typedef struct cpu_czt_entry {
    uint32_t n_in;
    uint32_t n_out;
    uint32_t L;
    uint32_t a_re_bits;
    uint32_t a_im_bits;
    uint32_t w_re_bits;
    uint32_t w_im_bits;
    uint64_t stamp;
    _Atomic uint32_t refs;
    float *pre;
    float *post;
    float *H_scaled;
    int has_plans;
    cpu_fft1d_plan pfwd;
    cpu_fft1d_plan pinv;
    int has_bailey;
    uint32_t n1;
    uint32_t n2;
    cpu_fft1d_plan p1_fwd;
    cpu_fft1d_plan p1_inv;
    cpu_fft1d_plan p2_fwd;
    cpu_fft1d_plan p2_inv;
    float *pre_re;
    float *pre_im;
    float *post_re;
    float *post_im;
    float *H_re;
    float *H_im;
    float *bw_step_re;
    float *bw_step_im;
    float *bw_blk_re;
    float *bw_blk_im;
} cpu_czt_entry;

#define CPU_CZT_CACHE_MAX 16u
static pthread_mutex_t g_cpu_czt_mu = PTHREAD_MUTEX_INITIALIZER;
static cpu_czt_entry *g_cpu_czt_cache[CPU_CZT_CACHE_MAX];
static uint64_t g_cpu_czt_stamp = 0ull;

static void cpu_czt_entry_release(cpu_czt_entry *e)
{
    if (e == NULL) return;
    if (atomic_fetch_sub_explicit(&e->refs, 1u, memory_order_acq_rel) == 1u) {
        if (e->has_plans) {
            cpu_fft1d_free(&e->pfwd);
            cpu_fft1d_free(&e->pinv);
        }
        if (e->has_bailey) {
            cpu_fft1d_free(&e->p1_fwd);
            cpu_fft1d_free(&e->p1_inv);
            cpu_fft1d_free(&e->p2_fwd);
            cpu_fft1d_free(&e->p2_inv);
        }
        free(e->pre);
        free(e->post);
        free(e->H_scaled);
        free(e->pre_re);
        free(e->pre_im);
        free(e->post_re);
        free(e->post_im);
        free(e->H_re);
        free(e->H_im);
        free(e->bw_step_re);
        free(e->bw_step_im);
        free(e->bw_blk_re);
        free(e->bw_blk_im);
        free(e);
    }
}

__attribute__((destructor)) static void cpu_czt_cache_cleanup(void)
{
    pthread_mutex_lock(&g_cpu_czt_mu);
    for (uint32_t i = 0u; i < CPU_CZT_CACHE_MAX; i++) {
        cpu_czt_entry_release(g_cpu_czt_cache[i]);
        g_cpu_czt_cache[i] = NULL;
    }
    pthread_mutex_unlock(&g_cpu_czt_mu);
}

static inline uint32_t f32_bits(float v)
{
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof u);
    return u;
}

static bm_status cpu_czt_cache_get(uint32_t n_in, uint32_t n_out, uint32_t L,
                                   float a_re, float a_im, float w_re,
                                   float w_im, uint32_t threads,
                                   cpu_czt_entry **out)
{
    const uint32_t arb = f32_bits(a_re), aib = f32_bits(a_im);
    const uint32_t wrb = f32_bits(w_re), wib = f32_bits(w_im);
    pthread_mutex_lock(&g_cpu_czt_mu);
    for (uint32_t i = 0u; i < CPU_CZT_CACHE_MAX; i++) {
        cpu_czt_entry *e = g_cpu_czt_cache[i];
        if (e != NULL && e->n_in == n_in && e->n_out == n_out && e->L == L &&
            e->a_re_bits == arb && e->a_im_bits == aib &&
            e->w_re_bits == wrb && e->w_im_bits == wib) {
            e->stamp = ++g_cpu_czt_stamp;
            atomic_fetch_add_explicit(&e->refs, 1u, memory_order_relaxed);
            pthread_mutex_unlock(&g_cpu_czt_mu);
            *out = e;
            return BM_OK;
        }
    }
    pthread_mutex_unlock(&g_cpu_czt_mu);

    cpu_czt_entry *e = (cpu_czt_entry *)calloc(1u, sizeof(cpu_czt_entry));
    if (e == NULL) return BM_ERR_MEMORY;
    e->n_in = n_in;
    e->n_out = n_out;
    e->L = L;
    e->a_re_bits = arb;
    e->a_im_bits = aib;
    e->w_re_bits = wrb;
    e->w_im_bits = wib;
    atomic_init(&e->refs, 1u);
    e->pre = (float *)nufft_aligned_alloc((size_t)n_in * 2u * sizeof(float));
    e->post = (float *)nufft_aligned_alloc((size_t)n_out * 2u * sizeof(float));
    e->H_scaled = (float *)nufft_aligned_alloc((size_t)L * 2u * sizeof(float));
    if (e->pre == NULL || e->post == NULL || e->H_scaled == NULL) {
        cpu_czt_entry_release(e);
        return BM_ERR_MEMORY;
    }
    bm_status st = bm_nufft_czt_build_chirps(n_in, n_out, L, a_re, a_im, w_re,
                                             w_im, e->pre, e->post,
                                             e->H_scaled);
    if (st == BM_OK) st = cpu_fft1d_any(e->H_scaled, L, 0, threads);
    if (st == BM_OK) {
        const float inv_L = 1.0f / (float)L;
        for (size_t i = 0u; i < (size_t)L * 2u; i++) e->H_scaled[i] *= inv_L;
        if (L >= 4096u && L <= 262144u) {
            const uint32_t n1 = (L <= 65536u) ? 64u : 128u;
            const uint32_t n2 = L / n1;
            const uint32_t nblk = n1 >> 4;
            e->n1 = n1;
            e->n2 = n2;
            e->pre_re = (float *)nufft_aligned_alloc((size_t)n_in * sizeof(float));
            e->pre_im = (float *)nufft_aligned_alloc((size_t)n_in * sizeof(float));
            e->post_re = (float *)nufft_aligned_alloc((size_t)n_out * sizeof(float));
            e->post_im = (float *)nufft_aligned_alloc((size_t)n_out * sizeof(float));
            e->H_re = (float *)nufft_aligned_alloc((size_t)L * sizeof(float));
            e->H_im = (float *)nufft_aligned_alloc((size_t)L * sizeof(float));
            e->bw_step_re = (float *)nufft_aligned_alloc((size_t)n2 * sizeof(float));
            e->bw_step_im = (float *)nufft_aligned_alloc((size_t)n2 * sizeof(float));
            e->bw_blk_re =
                (float *)nufft_aligned_alloc((size_t)nblk * n2 * sizeof(float));
            e->bw_blk_im =
                (float *)nufft_aligned_alloc((size_t)nblk * n2 * sizeof(float));
            if (e->pre_re == NULL || e->pre_im == NULL || e->post_re == NULL ||
                e->post_im == NULL || e->H_re == NULL || e->H_im == NULL ||
                e->bw_step_re == NULL || e->bw_step_im == NULL ||
                e->bw_blk_re == NULL || e->bw_blk_im == NULL) {
                st = BM_ERR_MEMORY;
            } else {
                st = cpu_fft1d_init(&e->p1_fwd, n1, 0);
                if (st == BM_OK) st = cpu_fft1d_init(&e->p1_inv, n1, 1);
                if (st == BM_OK) st = cpu_fft1d_init(&e->p2_fwd, n2, 0);
                if (st == BM_OK) st = cpu_fft1d_init(&e->p2_inv, n2, 1);
                if (st == BM_OK) {
                    e->has_bailey = 1;
                    for (uint32_t i = 0u; i < n_in; i++) {
                        e->pre_re[i] = e->pre[2u * i];
                        e->pre_im[i] = e->pre[2u * i + 1u];
                    }
                    for (uint32_t i = 0u; i < n_out; i++) {
                        e->post_re[i] = e->post[2u * i];
                        e->post_im[i] = e->post[2u * i + 1u];
                    }
                    for (uint32_t r = 0u; r < n1; r++) {
                        for (uint32_t k2 = 0u; k2 < n2; k2++) {
                            const uint32_t src = k2 * n1 + r;
                            e->H_re[(size_t)r * n2 + k2] = e->H_scaled[2u * src];
                            e->H_im[(size_t)r * n2 + k2] =
                                e->H_scaled[2u * src + 1u];
                        }
                    }
                    const double base = -NUFFT_TWO_PI / (double)L;
                    for (uint32_t c = 0u; c < n2; c++) {
                        const double a = base * (double)c;
                        e->bw_step_re[c] = (float)cos(a);
                        e->bw_step_im[c] = (float)sin(a);
                    }
                    for (uint32_t g = 0u; g < nblk; g++) {
                        const double ag = base * (double)(g << 4);
                        for (uint32_t c = 0u; c < n2; c++) {
                            const double a = ag * (double)c;
                            e->bw_blk_re[(size_t)g * n2 + c] = (float)cos(a);
                            e->bw_blk_im[(size_t)g * n2 + c] = (float)sin(a);
                        }
                    }
                } else {
                    cpu_fft1d_free(&e->p1_fwd);
                    cpu_fft1d_free(&e->p1_inv);
                    cpu_fft1d_free(&e->p2_fwd);
                    cpu_fft1d_free(&e->p2_inv);
                }
            }
        } else if (L < 4096u) {
            st = cpu_fft1d_init(&e->pfwd, L, 0);
            if (st == BM_OK) st = cpu_fft1d_init(&e->pinv, L, 1);
            if (st == BM_OK) {
                e->has_plans = 1;
            } else {
                cpu_fft1d_free(&e->pfwd);
                cpu_fft1d_free(&e->pinv);
            }
        }
    }
    if (st != BM_OK) {
        cpu_czt_entry_release(e);
        return st;
    }

    pthread_mutex_lock(&g_cpu_czt_mu);
    uint32_t slot = 0u;
    uint64_t best_st = UINT64_MAX;
    for (uint32_t i = 0u; i < CPU_CZT_CACHE_MAX; i++) {
        if (g_cpu_czt_cache[i] == NULL) {
            slot = i;
            break;
        }
        if (g_cpu_czt_cache[i]->stamp < best_st) {
            best_st = g_cpu_czt_cache[i]->stamp;
            slot = i;
        }
    }
    cpu_czt_entry *evicted = g_cpu_czt_cache[slot];
    e->stamp = ++g_cpu_czt_stamp;
    atomic_fetch_add_explicit(&e->refs, 1u, memory_order_relaxed); // caller ref
    g_cpu_czt_cache[slot] = e;
    pthread_mutex_unlock(&g_cpu_czt_mu);
    cpu_czt_entry_release(evicted);
    *out = e;
    return BM_OK;
}

typedef struct czt_batch_ctx {
    const float *x_in;
    float *y_out;
    const cpu_czt_entry *ce;
    uint32_t b0;
    uint32_t b1;
    uint32_t threads;
    _Atomic int err;
} czt_batch_ctx;

static inline void nufft_atomic_record_err(_Atomic int *dst, bm_status st)
{
    if (st == BM_OK) return;
    int cur = atomic_load_explicit(dst, memory_order_relaxed);
    for (;;) {
        if (cur == (int)BM_ERR_NONFINITE) return;
        if (cur != (int)BM_OK && st != BM_ERR_NONFINITE) return;
        if (atomic_compare_exchange_weak_explicit(
                dst, &cur, (int)st, memory_order_relaxed,
                memory_order_relaxed)) {
            return;
        }
    }
}

static void czt_batch_worker(void *vctx, uint32_t tid)
{
    czt_batch_ctx *ctx = (czt_batch_ctx *)vctx;
    const uint32_t nb = ctx->b1 - ctx->b0;
    const uint32_t s0 =
        ctx->b0 + (uint32_t)(((uint64_t)nb * tid) / ctx->threads);
    const uint32_t s1 =
        ctx->b0 + (uint32_t)(((uint64_t)nb * (tid + 1u)) / ctx->threads);
    if (s0 >= s1) return;
    const cpu_czt_entry *ce = ctx->ce;
    const uint32_t L = ce->L, n_in = ce->n_in, n_out = ce->n_out;
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    float32x4_t bad = vzero;
    float bad_sc = 0.0f;

    if (ce->has_bailey) {
        const uint32_t n1 = ce->n1, n2 = ce->n2;
        const size_t g_str = (size_t)L + 32u;
        const size_t r_str = (size_t)n2 + 32u;
        const size_t c_str = (size_t)n1 * 4u;
        float *ws = (float *)nufft_tls_acquire(
            (2u * g_str + 2u * r_str + 4u * c_str) * sizeof(float));
        if (ws == NULL) {
            nufft_atomic_record_err(&ctx->err, BM_ERR_MEMORY);
            return;
        }
        float *gr = ws;
        float *gi = gr + g_str;
        float *r_br = gi + g_str;
        float *r_bi = r_br + r_str;
        float *c_ar = r_bi + r_str;
        float *c_ai = c_ar + c_str;
        float *c_br = c_ai + c_str;
        float *c_bi = c_br + c_str;
        const float *pre_r = ce->pre_re, *pre_i = ce->pre_im;
        const float *post_r = ce->post_re, *post_i = ce->post_im;
        const float *Hr = ce->H_re, *Hi = ce->H_im;
        const float *sr_tw = ce->bw_step_re, *si_tw = ce->bw_step_im;
        const float *br_tw = ce->bw_blk_re, *bi_tw = ce->bw_blk_im;

        for (uint32_t b = s0; b < s1; b++) {
            const float *xb = ctx->x_in + (size_t)b * n_in * 2u;
            float *yb = ctx->y_out + (size_t)b * n_out * 2u;

            // Pass 1: 4-col NEON Pre-Chirp + Fwd FFT(n1) + Bailey Twiddle -> (gr, gi)
            for (uint32_t c = 0u; c < n2; c += 4u) {
                for (uint32_t r = 0u; r < n1; r++) {
                    const uint32_t idx = r * n2 + c;
                    if (idx + 4u <= n_in) {
                        const float32x4x2_t xv = vld2q_f32(xb + 2u * idx);
                        bad = vfmaq_f32(bad, xv.val[0], vzero);
                        bad = vfmaq_f32(bad, xv.val[1], vzero);
                        const float32x4_t pr = vld1q_f32(pre_r + idx);
                        const float32x4_t pi = vld1q_f32(pre_i + idx);
                        vst1q_f32(c_ar + 4u * r,
                                  vfmsq_f32(vmulq_f32(xv.val[0], pr),
                                            xv.val[1], pi));
                        vst1q_f32(c_ai + 4u * r,
                                  vfmaq_f32(vmulq_f32(xv.val[0], pi),
                                            xv.val[1], pr));
                    } else if (idx >= n_in) {
                        vst1q_f32(c_ar + 4u * r, vzero);
                        vst1q_f32(c_ai + 4u * r, vzero);
                    } else {
                        for (uint32_t q = 0u; q < 4u; q++) {
                            const uint32_t ii = idx + q;
                            if (ii < n_in) {
                                const float xr = xb[2u * ii],
                                            xi = xb[2u * ii + 1u];
                                bad_sc += xr * 0.0f + xi * 0.0f;
                                cpx_mul_f32(xr, xi, pre_r[ii], pre_i[ii],
                                            &c_ar[4u * r + q],
                                            &c_ai[4u * r + q]);
                            } else {
                                c_ar[4u * r + q] = 0.0f;
                                c_ai[4u * r + q] = 0.0f;
                            }
                        }
                    }
                }
                cpu_fft1d_col4_neon(&ce->p1_fwd, c_ar, c_ai, c_br, c_bi);
                const float32x4_t wsr = vld1q_f32(sr_tw + c);
                const float32x4_t wsi = vld1q_f32(si_tw + c);
                float32x4_t wr = vdupq_n_f32(1.0f), wi = vzero;
                for (uint32_t k1 = 0u; k1 < n1; k1++) {
                    if ((k1 & 15u) == 0u) {
                        const size_t bo = (size_t)(k1 >> 4) * n2 + c;
                        wr = vld1q_f32(br_tw + bo);
                        wi = vld1q_f32(bi_tw + bo);
                    }
                    const float32x4_t vr = vld1q_f32(c_ar + 4u * k1);
                    const float32x4_t vi = vld1q_f32(c_ai + 4u * k1);
                    const size_t dst = (size_t)k1 * n2 + c;
                    vst1q_f32(gr + dst, vfmsq_f32(vmulq_f32(vr, wr), vi, wi));
                    vst1q_f32(gi + dst, vfmaq_f32(vmulq_f32(vr, wi), vi, wr));
                    const float32x4_t nwr =
                        vfmsq_f32(vmulq_f32(wr, wsr), wi, wsi);
                    const float32x4_t nwi =
                        vfmaq_f32(vmulq_f32(wr, wsi), wi, wsr);
                    wr = nwr;
                    wi = nwi;
                }
            }

            // Pass 2: L1-hot Row Fwd FFT(n2) + Mul H_bailey/L + Inv FFT(n2) (ZERO memcpy!)
            for (uint32_t r = 0u; r < n1; r++) {
                float *row_r = gr + (size_t)r * n2;
                float *row_i = gi + (size_t)r * n2;
                const float *hrr = Hr + (size_t)r * n2;
                const float *hii = Hi + (size_t)r * n2;
                const int in_b =
                    cpu_fft1d_split_exec_raw(&ce->p2_fwd, row_r, row_i, r_br, r_bi);
                float *mr = in_b ? r_br : row_r;
                float *mi = in_b ? r_bi : row_i;
                float *sr_ = in_b ? row_r : r_br;
                float *si_ = in_b ? row_i : r_bi;
                for (uint32_t i = 0u; i < n2; i += 4u) {
                    const float32x4_t xr = vld1q_f32(mr + i);
                    const float32x4_t xi = vld1q_f32(mi + i);
                    const float32x4_t hr = vld1q_f32(hrr + i);
                    const float32x4_t hi = vld1q_f32(hii + i);
                    vst1q_f32(mr + i, vfmsq_f32(vmulq_f32(xr, hr), xi, hi));
                    vst1q_f32(mi + i, vfmaq_f32(vmulq_f32(xr, hi), xi, hr));
                }
                const int inv_sw =
                    cpu_fft1d_split_exec_raw(&ce->p2_inv, mr, mi, sr_, si_);
                // Since p2_fwd and p2_inv have identical stage count, result always
                // returns to (row_r, row_i) when inv_sw == in_b (0 memcpys!).
                if ((in_b ^ inv_sw) != 0) {
                    memcpy(row_r, r_br, (size_t)n2 * sizeof(float));
                    memcpy(row_i, r_bi, (size_t)n2 * sizeof(float));
                }
            }

            // Pass 3: 4-col NEON Inv Bailey Twiddle + Inv FFT(n1) + Post-Chirp
            for (uint32_t c = 0u; c < n2; c += 4u) {
                const float32x4_t wsr = vld1q_f32(sr_tw + c);
                const float32x4_t wsi = vnegq_f32(vld1q_f32(si_tw + c));
                float32x4_t wr = vdupq_n_f32(1.0f), wi = vzero;
                for (uint32_t k1 = 0u; k1 < n1; k1++) {
                    if ((k1 & 15u) == 0u) {
                        const size_t bo = (size_t)(k1 >> 4) * n2 + c;
                        wr = vld1q_f32(br_tw + bo);
                        wi = vnegq_f32(vld1q_f32(bi_tw + bo));
                    }
                    const size_t src = (size_t)k1 * n2 + c;
                    const float32x4_t vr = vld1q_f32(gr + src);
                    const float32x4_t vi = vld1q_f32(gi + src);
                    vst1q_f32(c_ar + 4u * k1,
                              vfmsq_f32(vmulq_f32(vr, wr), vi, wi));
                    vst1q_f32(c_ai + 4u * k1,
                              vfmaq_f32(vmulq_f32(vr, wi), vi, wr));
                    const float32x4_t nwr =
                        vfmsq_f32(vmulq_f32(wr, wsr), wi, wsi);
                    const float32x4_t nwi =
                        vfmaq_f32(vmulq_f32(wr, wsi), wi, wsr);
                    wr = nwr;
                    wi = nwi;
                }
                cpu_fft1d_col4_neon(&ce->p1_inv, c_ar, c_ai, c_br, c_bi);
                for (uint32_t r = 0u; r < n1; r++) {
                    const uint32_t idx = r * n2 + c;
                    if (idx >= n_out) break;
                    if (idx + 4u <= n_out) {
                        const float32x4_t vr = vld1q_f32(c_ar + 4u * r);
                        const float32x4_t vi = vld1q_f32(c_ai + 4u * r);
                        const float32x4_t pr = vld1q_f32(post_r + idx);
                        const float32x4_t pi = vld1q_f32(post_i + idx);
                        float32x4x2_t ov;
                        ov.val[0] = vfmsq_f32(vmulq_f32(vr, pr), vi, pi);
                        ov.val[1] = vfmaq_f32(vmulq_f32(vr, pi), vi, pr);
                        bad = vfmaq_f32(bad, ov.val[0], vzero);
                        bad = vfmaq_f32(bad, ov.val[1], vzero);
                        vst2q_f32(yb + 2u * idx, ov);
                    } else {
                        for (uint32_t q = 0u; q < 4u; q++) {
                            const uint32_t ii = idx + q;
                            if (ii < n_out) {
                                float or_, oi;
                                cpx_mul_f32(c_ar[4u * r + q], c_ai[4u * r + q],
                                            post_r[ii], post_i[ii], &or_, &oi);
                                bad_sc += or_ * 0.0f + oi * 0.0f;
                                yb[2u * ii] = or_;
                                yb[2u * ii + 1u] = oi;
                            }
                        }
                    }
                }
            }
        }
        if (!isfinite(vaddvq_f32(bad) + bad_sc)) {
            nufft_atomic_record_err(&ctx->err, BM_ERR_NONFINITE);
        }
        return;
    }

    const size_t str = (size_t)L + 32u;
    float *ws = (float *)nufft_tls_acquire(4u * str * sizeof(float));
    if (ws == NULL) {
        nufft_atomic_record_err(&ctx->err, BM_ERR_MEMORY);
        return;
    }
    float *ar = ws, *ai = ws + str, *br = ws + 2u * str, *bi = ws + 3u * str;
    const float *pre = ce->pre, *post = ce->post, *H = ce->H_scaled;
    for (uint32_t b = s0; b < s1; b++) {
        const float *xb = ctx->x_in + (size_t)b * n_in * 2u;
        float *yb = ctx->y_out + (size_t)b * n_out * 2u;
        uint32_t n = 0u;
        for (; n + 4u <= n_in; n += 4u) {
            float32x4x2_t xv = vld2q_f32(xb + 2u * n);
            bad = vfmaq_f32(bad, xv.val[0], vzero);
            bad = vfmaq_f32(bad, xv.val[1], vzero);
            float32x4x2_t pv = vld2q_f32(pre + 2u * n);
            float32x4_t rr = vfmsq_f32(vmulq_f32(xv.val[0], pv.val[0]),
                                       xv.val[1], pv.val[1]);
            float32x4_t ri = vfmaq_f32(vmulq_f32(xv.val[0], pv.val[1]),
                                       xv.val[1], pv.val[0]);
            vst1q_f32(ar + n, rr);
            vst1q_f32(ai + n, ri);
        }
        for (; n < n_in; n++) {
            float xr = xb[2u * n], xi = xb[2u * n + 1u];
            bad_sc += xr * 0.0f + xi * 0.0f;
            cpx_mul_f32(xr, xi, pre[2u * n], pre[2u * n + 1u], &ar[n], &ai[n]);
        }
        memset(ar + n_in, 0, (size_t)(L - n_in) * sizeof(float));
        memset(ai + n_in, 0, (size_t)(L - n_in) * sizeof(float));
        cpu_fft1d_split_exec(&ce->pfwd, ar, ai, br, bi);
        uint32_t i = 0u;
        for (; i + 4u <= L; i += 4u) {
            float32x4_t xr = vld1q_f32(ar + i), xi = vld1q_f32(ai + i);
            float32x4x2_t hv = vld2q_f32(H + 2u * i);
            float32x4_t rr = vfmsq_f32(vmulq_f32(xr, hv.val[0]), xi, hv.val[1]);
            float32x4_t ri = vfmaq_f32(vmulq_f32(xr, hv.val[1]), xi, hv.val[0]);
            vst1q_f32(ar + i, rr);
            vst1q_f32(ai + i, ri);
        }
        for (; i < L; i++) {
            float or_, oi;
            cpx_mul_f32(ar[i], ai[i], H[2u * i], H[2u * i + 1u], &or_, &oi);
            ar[i] = or_;
            ai[i] = oi;
        }
        cpu_fft1d_split_exec(&ce->pinv, ar, ai, br, bi);
        uint32_t k = 0u;
        for (; k + 4u <= n_out; k += 4u) {
            float32x4_t vr = vld1q_f32(ar + k), vi = vld1q_f32(ai + k);
            float32x4x2_t pv = vld2q_f32(post + 2u * k);
            float32x4x2_t ov;
            ov.val[0] = vfmsq_f32(vmulq_f32(vr, pv.val[0]), vi, pv.val[1]);
            ov.val[1] = vfmaq_f32(vmulq_f32(vr, pv.val[1]), vi, pv.val[0]);
            bad = vfmaq_f32(bad, ov.val[0], vzero);
            bad = vfmaq_f32(bad, ov.val[1], vzero);
            vst2q_f32(yb + 2u * k, ov);
        }
        for (; k < n_out; k++) {
            float or_, oi;
            cpx_mul_f32(ar[k], ai[k], post[2u * k], post[2u * k + 1u], &or_,
                        &oi);
            bad_sc += or_ * 0.0f + oi * 0.0f;
            yb[2u * k] = or_;
            yb[2u * k + 1u] = oi;
        }
    }
    if (!isfinite(vaddvq_f32(bad) + bad_sc)) {
        nufft_atomic_record_err(&ctx->err, BM_ERR_NONFINITE);
    }
}

NUFFT_HIDDEN bm_status bm_nufft_cpu_czt_range(
    const float *x_in, uint32_t n_in, uint32_t n_out, uint32_t b0, uint32_t b1,
    float a_re, float a_im, float w_re, float w_im, float *y_out,
    uint32_t threads)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    const uint32_t L = bm_nufft_czt_fft_len(n_in, n_out);
    if (L == 0u) return BM_ERR_RANGE;

    cpu_czt_entry *ce = NULL;
    bm_status st =
        cpu_czt_cache_get(n_in, n_out, L, a_re, a_im, w_re, w_im, threads, &ce);
    if (st != BM_OK) {
        if (st == BM_ERR_RANGE &&
            check_finite_and_peak_c32(x_in + (size_t)b0 * n_in * 2u,
                                      (size_t)nb * n_in, NULL) != BM_OK) {
            return BM_ERR_NONFINITE;
        }
        return st;
    }

    if ((ce->has_bailey || ce->has_plans) && (nb >= 2u || threads <= 1u)) {
        const uint32_t th =
            (nb >= 2u && threads > 1u) ? (nb < threads ? nb : threads) : 1u;
        czt_batch_ctx cctx = {x_in, y_out, ce, b0, b1, th, 0};
        if (th <= 1u) {
            czt_batch_worker(&cctx, 0u);
        } else {
            bm_sme_pool_run(czt_batch_worker, &cctx, th);
        }
        st = (bm_status)atomic_load(&cctx.err);
        cpu_czt_entry_release(ce);
        return st;
    }
    st = check_finite_and_peak_c32(x_in + (size_t)b0 * n_in * 2u,
                                   (size_t)nb * n_in, NULL);
    if (st != BM_OK) {
        cpu_czt_entry_release(ce);
        return st;
    }
    float *buf = (float *)nufft_aligned_alloc((size_t)L * 2u * sizeof(float));
    if (buf == NULL) {
        cpu_czt_entry_release(ce);
        return BM_ERR_MEMORY;
    }
    const float *pre = ce->pre, *post = ce->post, *H = ce->H_scaled;
    for (uint32_t b = b0; b < b1 && st == BM_OK; b++) {
        const float *xb = x_in + (size_t)b * n_in * 2u;
        float *yb = y_out + (size_t)b * n_out * 2u;
        for (uint32_t n = 0u; n < n_in; n++) {
            cpx_mul_f32(xb[2u * n], xb[2u * n + 1u], pre[2u * n],
                        pre[2u * n + 1u], &buf[2u * n], &buf[2u * n + 1u]);
        }
        memset(buf + (size_t)n_in * 2u, 0,
               (size_t)(L - n_in) * 2u * sizeof(float));
        st = cpu_fft1d_any(buf, L, 0, threads);
        if (st != BM_OK) break;
        for (uint32_t i = 0u; i < L; i++) {
            float or_, oi;
            cpx_mul_f32(buf[2u * i], buf[2u * i + 1u], H[2u * i],
                        H[2u * i + 1u], &or_, &oi);
            buf[2u * i] = or_;
            buf[2u * i + 1u] = oi;
        }
        st = cpu_fft1d_any(buf, L, 1, threads);
        if (st != BM_OK) break;
        for (uint32_t k = 0u; k < n_out; k++) {
            cpx_mul_f32(buf[2u * k], buf[2u * k + 1u], post[2u * k],
                        post[2u * k + 1u], &yb[2u * k], &yb[2u * k + 1u]);
        }
    }
    free(buf);
    cpu_czt_entry_release(ce);
    if (st != BM_OK) return st;
    return check_finite_and_peak_c32(y_out + (size_t)b0 * n_out * 2u,
                                     (size_t)nb * n_out, NULL);
}

// ---------------------------------------------------------------------------
// Pipe-Menon Density Compensation & Toeplitz-Embedded CG-NUFFT 2D Recon
// ---------------------------------------------------------------------------

static bm_status cpu_pipe_menon_2d(const float *x, const float *y, uint32_t m,
                                   uint32_t nfx, uint32_t nfy, uint32_t w,
                                   uint32_t pm_iters, float *w_buf)
{
    for (uint32_t j = 0u; j < m; j++) w_buf[j] = 1.0f;
    if (pm_iters == 0u) return BM_OK;
    const size_t g_sz = (size_t)nfx * nfy;
    float *grid = (float *)nufft_aligned_alloc(g_sz * sizeof(float));
    if (grid == NULL) return BM_ERR_MEMORY;
    const nufft_es_table *tb = get_es_table(w);
    const int half_w = (int)(w >> 1);
    const uint32_t mx = nfx - 1u, my = nfy - 1u;
    float wx[12], wy[12];
    for (uint32_t it = 0u; it < pm_iters; it++) {
        memset(grid, 0, g_sz * sizeof(float));
        for (uint32_t j = 0u; j < m; j++) {
            const double px = wrap_to_grid(x[j], nfx);
            const double py = wrap_to_grid(y[j], nfy);
            const int fx = (int)floor(px), fy = (int)floor(py);
            const uint32_t i0x = (uint32_t)((fx - half_w + 1) & (int)mx);
            const uint32_t i0y = (uint32_t)((fy - half_w + 1) & (int)my);
            eval_es_weights(tb, (float)(px - (double)fx), wx);
            eval_es_weights(tb, (float)(py - (double)fy), wy);
            const float wj = w_buf[j];
            for (uint32_t ry = 0u; ry < w; ry++) {
                float *row = grid + (size_t)((i0y + ry) & my) * nfx;
                const float wr = wj * wy[ry];
                for (uint32_t rx = 0u; rx < w; rx++) {
                    const uint32_t ix = (i0x + rx) & mx;
                    row[ix] = fmaf(wx[rx], wr, row[ix]);
                }
            }
        }
        for (uint32_t j = 0u; j < m; j++) {
            const double px = wrap_to_grid(x[j], nfx);
            const double py = wrap_to_grid(y[j], nfy);
            const int fx = (int)floor(px), fy = (int)floor(py);
            const uint32_t i0x = (uint32_t)((fx - half_w + 1) & (int)mx);
            const uint32_t i0y = (uint32_t)((fy - half_w + 1) & (int)my);
            eval_es_weights(tb, (float)(px - (double)fx), wx);
            eval_es_weights(tb, (float)(py - (double)fy), wy);
            float d = 0.0f;
            for (uint32_t ry = 0u; ry < w; ry++) {
                const float *row = grid + (size_t)((i0y + ry) & my) * nfx;
                float rs = 0.0f;
                for (uint32_t rx = 0u; rx < w; rx++) {
                    rs = fmaf(wx[rx], row[(i0x + rx) & mx], rs);
                }
                d = fmaf(wy[ry], rs, d);
            }
            if (!isfinite(d) || d <= 1e-30f) {
                free(grid);
                return BM_ERR_NONFINITE;
            }
            w_buf[j] = w_buf[j] / d;
        }
    }
    free(grid);
    return BM_OK;
}

// Builds real Toeplitz Fourier kernel hat_T_real[py * px] (already divided by
// px * py) from density weights w_buf[m] via ONE Type-1 NUFFT on (2*nx, 2*ny).
static bm_status cpu_build_toeplitz_psf(const float *x, const float *y,
                                        const float *w_buf, uint32_t m,
                                        uint32_t nx, uint32_t ny, uint32_t px,
                                        uint32_t py, uint32_t w,
                                        bm_nufft_sign adj_sign,
                                        float *hat_T_real,
                                        uint32_t inner_threads)
{
    const uint32_t t_nx = 2u * nx;
    const uint32_t t_ny = 2u * ny;
    const uint32_t nfx = bm_nufft_fine_len(t_nx, w);
    const uint32_t nfy = bm_nufft_fine_len(t_ny, w);
    if (nfx == 0u || nfy == 0u) return BM_ERR_RANGE;

    float *wc = (float *)nufft_aligned_alloc((size_t)m * 2u * sizeof(float));
    float *psf =
        (float *)nufft_aligned_alloc((size_t)t_nx * t_ny * 2u * sizeof(float));
    float *circ =
        (float *)nufft_aligned_alloc((size_t)px * py * 2u * sizeof(float));
    float *ipx = (float *)malloc((size_t)t_nx * sizeof(float));
    float *ipy = (float *)malloc((size_t)t_ny * sizeof(float));
    if (!wc || !psf || !circ || !ipx || !ipy) {
        free(wc); free(psf); free(circ); free(ipx); free(ipy);
        return BM_ERR_MEMORY;
    }
    for (uint32_t j = 0u; j < m; j++) {
        wc[2u * j] = w_buf[j];
        wc[2u * j + 1u] = 0.0f;
    }
    bm_nufft_build_deconv_1d(t_nx, nfx, w, 0, ipx);
    bm_nufft_build_deconv_1d(t_ny, nfy, w, 0, ipy);
    const int inv_fft = (adj_sign == BM_NUFFT_SIGN_POS) ? 1 : 0;
    bm_status st = type1_2d_slice(x, y, wc, m, t_nx, t_ny, nfx, nfy, w, inv_fft,
                                  0, ipx, ipy, psf, inner_threads);
    free(wc);
    free(ipx);
    free(ipy);
    if (st != BM_OK) {
        free(psf); free(circ);
        return st;
    }

    // Embed T[dy, dx] for dy in [-(ny-1), ny-1], dx in [-(nx-1), nx-1]
    // into circular px x py array (centered psf index ix = dx + nx).
    memset(circ, 0, (size_t)px * py * 2u * sizeof(float));
    for (int dy = -(int)ny + 1; dy <= (int)ny - 1; dy++) {
        const uint32_t sy = (uint32_t)(dy + (int)ny);
        const uint32_t cy = (uint32_t)(dy < 0 ? (dy + (int)py) : dy);
        const float *srow = psf + (size_t)sy * t_nx * 2u;
        float *drow = circ + (size_t)cy * px * 2u;
        for (int dx = -(int)nx + 1; dx <= (int)nx - 1; dx++) {
            const uint32_t sx = (uint32_t)(dx + (int)nx);
            const uint32_t cx = (uint32_t)(dx < 0 ? (dx + (int)px) : dx);
            drow[2u * cx] = srow[2u * sx];
            drow[2u * cx + 1u] = srow[2u * sx + 1u];
        }
    }
    free(psf);

    st = cpu_fft2d_inplace(circ, px, py, 0, inner_threads);
    if (st == BM_OK) {
        const float inv_p = 1.0f / ((float)px * (float)py);
        const size_t n_p = (size_t)px * py;
        for (size_t i = 0u; i < n_p; i++) {
            hat_T_real[i] = circ[2u * i] * inv_p;
        }
    }
    free(circ);
    return st;
}

static bm_status cpu_toeplitz_cg_solve(const float *b_rhs,
                                       const float *hat_T_real, uint32_t nx,
                                       uint32_t ny, uint32_t px, uint32_t py,
                                       float lambda, uint32_t cg_iters,
                                       float cg_tol, int fixed_iters,
                                       float *x_out, uint32_t inner_threads,
                                       uint32_t *iters_used_out,
                                       double *rel_res_out)
{
    const size_t n_img = (size_t)nx * ny;
    const size_t n_p = (size_t)px * py;

    // Normalize b_rhs by componentwise max so inner products never overflow/underflow
    double sc = 0.0;
    for (size_t i = 0u; i < 2u * n_img; i++) {
        if (!isfinite(b_rhs[i])) return BM_ERR_NONFINITE;
        const double a = fabs((double)b_rhs[i]);
        if (a > sc) sc = a;
    }
    if (sc == 0.0) {
        memset(x_out, 0, n_img * 2u * sizeof(float));
        if (iters_used_out != NULL) *iters_used_out = 0u;
        if (rel_res_out != NULL) *rel_res_out = 0.0;
        return BM_OK;
    }

    float *r = (float *)nufft_aligned_alloc(n_img * 2u * sizeof(float));
    float *p = (float *)nufft_aligned_alloc(n_img * 2u * sizeof(float));
    float *q = (float *)nufft_aligned_alloc(n_img * 2u * sizeof(float));
    float *z = (float *)nufft_aligned_alloc(n_p * 2u * sizeof(float));
    if (!r || !p || !q || !z) {
        free(r); free(p); free(q); free(z);
        return BM_ERR_MEMORY;
    }

    memset(x_out, 0, n_img * 2u * sizeof(float));
    double rho = 0.0;
    for (size_t i = 0u; i < 2u * n_img; i++) {
        const float v = (float)((double)b_rhs[i] / sc);
        r[i] = v;
        p[i] = v;
        rho += (double)v * (double)v;
    }
    const double rho0 = rho;
    const double tol2 =
        (!fixed_iters && cg_tol > 0.0f) ? ((double)cg_tol * (double)cg_tol * rho0)
                                        : -1.0;

    uint32_t it_used = 0u;
    bm_status st = BM_OK;
    for (uint32_t it = 0u; it < cg_iters; it++) {
        if (tol2 >= 0.0 && rho <= tol2) break;
        // Toeplitz matvec: q = Z* F_P^{-1} diag(hat_T_real) F_P Z p + lambda p
        memset(z, 0, n_p * 2u * sizeof(float));
        for (uint32_t iy = 0u; iy < ny; iy++) {
            memcpy(z + (size_t)iy * px * 2u, p + (size_t)iy * nx * 2u,
                   (size_t)nx * 2u * sizeof(float));
        }
        st = cpu_fft2d_inplace(z, px, py, 0, inner_threads);
        if (st != BM_OK) break;
        for (size_t i = 0u; i < n_p; i++) {
            const float t = hat_T_real[i];
            z[2u * i] *= t;
            z[2u * i + 1u] *= t;
        }
        st = cpu_fft2d_inplace(z, px, py, 1, inner_threads);
        if (st != BM_OK) break;

        double gamma = 0.0;
        for (uint32_t iy = 0u; iy < ny; iy++) {
            const float *zr = z + (size_t)iy * px * 2u;
            const float *pr = p + (size_t)iy * nx * 2u;
            float *qr = q + (size_t)iy * nx * 2u;
            for (uint32_t ix = 0u; ix < 2u * nx; ix++) {
                const float qv = fmaf(lambda, pr[ix], zr[ix]);
                qr[ix] = qv;
                gamma += (double)pr[ix] * (double)qv;
            }
        }
        if (!isfinite(gamma)) {
            st = BM_ERR_NONFINITE;
            break;
        }
        if (gamma <= 0.0) break;
        const double alpha = rho / gamma;
        if (!isfinite(alpha)) {
            st = BM_ERR_NONFINITE;
            break;
        }
        const float af = (float)alpha;
        double rho_new = 0.0;
        for (size_t i = 0u; i < 2u * n_img; i++) {
            x_out[i] = fmaf(af, p[i], x_out[i]);
            const float rn = fmaf(-af, q[i], r[i]);
            r[i] = rn;
            rho_new += (double)rn * (double)rn;
        }
        it_used = it + 1u;
        if (!isfinite(rho_new)) {
            st = BM_ERR_NONFINITE;
            break;
        }
        const double beta = rho_new / rho;
        rho = rho_new;
        if (tol2 >= 0.0 && rho <= tol2) break;
        if (!isfinite(beta)) {
            st = BM_ERR_NONFINITE;
            break;
        }
        const float bf = (float)beta;
        for (size_t i = 0u; i < 2u * n_img; i++) {
            p[i] = fmaf(bf, p[i], r[i]);
        }
    }

    free(r);
    free(p);
    free(q);
    free(z);
    if (st != BM_OK) return st;

    // Rescale solution back by sc and verify finiteness
    for (size_t i = 0u; i < 2u * n_img; i++) {
        const double v = (double)x_out[i] * sc;
        const float vf = (float)v;
        if (!isfinite(vf)) return BM_ERR_NONFINITE;
        x_out[i] = vf;
    }
    if (iters_used_out != NULL) *iters_used_out = it_used;
    if (rel_res_out != NULL) *rel_res_out = (rho0 > 0.0) ? sqrt(rho / rho0) : 0.0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Hidden CPU Batch-Range Workers (Shared with src/gpu_nufft.m for HETERO)
// ---------------------------------------------------------------------------

typedef struct batch_t12_ctx {
    int is_type2;
    uint32_t dim;
    const float *x;
    const float *y;
    const float *z;
    const float *in_cpx;
    float *out_cpx;
    const float *ipx;
    const float *ipy;
    const float *ipz;
    uint32_t m;
    uint32_t nx, ny, nz;
    uint32_t nfx, nfy, nfz;
    uint32_t w;
    int inv_fft;
    int fft_order;
    int per_batch_coords;
    uint32_t b0, b1;
    uint32_t threads;
    _Atomic int err;
} batch_t12_ctx;

static void batch_t12_worker(void *vctx, uint32_t tid)
{
    batch_t12_ctx *ctx = (batch_t12_ctx *)vctx;
    const uint32_t nb = ctx->b1 - ctx->b0;
    const uint32_t s0 =
        ctx->b0 + (uint32_t)(((uint64_t)nb * tid) / ctx->threads);
    const uint32_t s1 =
        ctx->b0 + (uint32_t)(((uint64_t)nb * (tid + 1u)) / ctx->threads);
    if (s0 >= s1) return;
    const size_t n_grid = (size_t)ctx->nx * ctx->ny * ctx->nz;
    for (uint32_t b = s0; b < s1; b++) {
        const size_t coff = ctx->per_batch_coords ? (size_t)b * ctx->m : 0u;
        const float *xb = ctx->x + coff;
        const float *yb = ctx->y != NULL ? (ctx->y + coff) : NULL;
        const float *zb = ctx->z != NULL ? (ctx->z + coff) : NULL;
        bm_status st = BM_OK;
        if (!ctx->is_type2) {
            const float *cb = ctx->in_cpx + (size_t)b * ctx->m * 2u;
            float *fb = ctx->out_cpx + (size_t)b * n_grid * 2u;
            if (ctx->dim == 1u) {
                st = type1_1d_slice(xb, cb, ctx->m, ctx->nx, ctx->nfx, ctx->w,
                                    ctx->inv_fft, ctx->fft_order, ctx->ipx, fb,
                                    1u);
            } else if (ctx->dim == 2u) {
                st = type1_2d_slice(xb, yb, cb, ctx->m, ctx->nx, ctx->ny,
                                    ctx->nfx, ctx->nfy, ctx->w, ctx->inv_fft,
                                    ctx->fft_order, ctx->ipx, ctx->ipy, fb, 1u);
            } else {
                st = type1_3d_slice(xb, yb, zb, cb, ctx->m, ctx->nx, ctx->ny,
                                    ctx->nz, ctx->nfx, ctx->nfy, ctx->nfz,
                                    ctx->w, ctx->inv_fft, ctx->fft_order,
                                    ctx->ipx, ctx->ipy, ctx->ipz, fb, 1u);
            }
        } else {
            const float *fb = ctx->in_cpx + (size_t)b * n_grid * 2u;
            float *cb = ctx->out_cpx + (size_t)b * ctx->m * 2u;
            if (ctx->dim == 1u) {
                st = type2_1d_slice(xb, fb, ctx->m, ctx->nx, ctx->nfx, ctx->w,
                                    ctx->inv_fft, ctx->fft_order, ctx->ipx, cb,
                                    1u);
            } else if (ctx->dim == 2u) {
                st = type2_2d_slice(xb, yb, fb, ctx->m, ctx->nx, ctx->ny,
                                    ctx->nfx, ctx->nfy, ctx->w, ctx->inv_fft,
                                    ctx->fft_order, ctx->ipx, ctx->ipy, cb, 1u);
            } else {
                st = type2_3d_slice(xb, yb, zb, fb, ctx->m, ctx->nx, ctx->ny,
                                    ctx->nz, ctx->nfx, ctx->nfy, ctx->nfz,
                                    ctx->w, ctx->inv_fft, ctx->fft_order,
                                    ctx->ipx, ctx->ipy, ctx->ipz, cb, 1u);
            }
        }
        if (st != BM_OK) {
            int expected = (int)BM_OK;
            atomic_compare_exchange_strong(&ctx->err, &expected, (int)st);
            return;
        }
    }
}

NUFFT_HIDDEN bm_status bm_nufft_cpu_type12_range(
    int is_type2, uint32_t dim, const float *x, const float *y, const float *z,
    const float *in_cpx, float *out_cpx, uint32_t m, uint32_t nx, uint32_t ny,
    uint32_t nz, uint32_t b0, uint32_t b1, bm_nufft_sign isign, uint32_t w,
    uint32_t flags, uint32_t threads)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    const int fft_order = (flags & BM_NUFFT_FLAG_FFT_ORDER) != 0u;
    const int inv_fft = (isign == BM_NUFFT_SIGN_POS) ? 1 : 0;
    const size_t n_grid = (size_t)nx * ny * nz;

    // Validate all touched inputs for finiteness
    const size_t coord_off = pbc ? (size_t)b0 * m : 0u;
    const size_t coord_cnt = pbc ? (size_t)nb * m : (size_t)m;
    if (check_finite_f32(x + coord_off, coord_cnt) != BM_OK) {
        return BM_ERR_NONFINITE;
    }
    if (dim >= 2u && check_finite_f32(y + coord_off, coord_cnt) != BM_OK) {
        return BM_ERR_NONFINITE;
    }
    if (dim >= 3u && check_finite_f32(z + coord_off, coord_cnt) != BM_OK) {
        return BM_ERR_NONFINITE;
    }
    const size_t in_slice = is_type2 ? n_grid : (size_t)m;
    const size_t out_slice = is_type2 ? (size_t)m : n_grid;
    if (check_finite_and_peak_c32(in_cpx + (size_t)b0 * in_slice * 2u,
                                  (size_t)nb * in_slice, NULL) != BM_OK) {
        return BM_ERR_NONFINITE;
    }

    const uint32_t nfx = bm_nufft_fine_len(nx, w);
    const uint32_t nfy = dim >= 2u ? bm_nufft_fine_len(ny, w) : 1u;
    const uint32_t nfz = dim >= 3u ? bm_nufft_fine_len(nz, w) : 1u;
    if (nfx == 0u || (dim >= 2u && nfy == 0u) || (dim >= 3u && nfz == 0u)) {
        return BM_ERR_RANGE;
    }

    float *ipx = (float *)malloc((size_t)nx * sizeof(float));
    float *ipy = dim >= 2u ? (float *)malloc((size_t)ny * sizeof(float)) : NULL;
    float *ipz = dim >= 3u ? (float *)malloc((size_t)nz * sizeof(float)) : NULL;
    if (ipx == NULL || (dim >= 2u && ipy == NULL) ||
        (dim >= 3u && ipz == NULL)) {
        free(ipx); free(ipy); free(ipz);
        return BM_ERR_MEMORY;
    }
    bm_nufft_build_deconv_1d(nx, nfx, w, fft_order, ipx);
    if (dim >= 2u) bm_nufft_build_deconv_1d(ny, nfy, w, fft_order, ipy);
    if (dim >= 3u) bm_nufft_build_deconv_1d(nz, nfz, w, fft_order, ipz);

    bm_status st = BM_OK;
    if (nb >= 2u && threads > 1u && nb >= threads) {
        const uint32_t th = nb < threads ? nb : threads;
        batch_t12_ctx bctx = {is_type2, dim, x, y, z, in_cpx, out_cpx, ipx,
                              ipy, ipz, m, nx, ny, nz, nfx, nfy, nfz, w,
                              inv_fft, fft_order, pbc, b0, b1, th, 0};
        bm_sme_pool_run(batch_t12_worker, &bctx, th);
        st = (bm_status)atomic_load(&bctx.err);
    } else {
        // Parallelize within each slice across all P-cores
        for (uint32_t b = b0; b < b1 && st == BM_OK; b++) {
            const size_t coff = pbc ? (size_t)b * m : 0u;
            const float *xb = x + coff;
            const float *yb = y != NULL ? (y + coff) : NULL;
            const float *zb = z != NULL ? (z + coff) : NULL;
            if (!is_type2) {
                const float *cb = in_cpx + (size_t)b * m * 2u;
                float *fb = out_cpx + (size_t)b * n_grid * 2u;
                if (dim == 1u) {
                    st = type1_1d_slice(xb, cb, m, nx, nfx, w, inv_fft,
                                        fft_order, ipx, fb, threads);
                } else if (dim == 2u) {
                    st = type1_2d_slice(xb, yb, cb, m, nx, ny, nfx, nfy, w,
                                        inv_fft, fft_order, ipx, ipy, fb,
                                        threads);
                } else {
                    st = type1_3d_slice(xb, yb, zb, cb, m, nx, ny, nz, nfx, nfy,
                                        nfz, w, inv_fft, fft_order, ipx, ipy,
                                        ipz, fb, threads);
                }
            } else {
                const float *fb = in_cpx + (size_t)b * n_grid * 2u;
                float *cb = out_cpx + (size_t)b * m * 2u;
                if (dim == 1u) {
                    st = type2_1d_slice(xb, fb, m, nx, nfx, w, inv_fft,
                                        fft_order, ipx, cb, threads);
                } else if (dim == 2u) {
                    st = type2_2d_slice(xb, yb, fb, m, nx, ny, nfx, nfy, w,
                                        inv_fft, fft_order, ipx, ipy, cb,
                                        threads);
                } else {
                    st = type2_3d_slice(xb, yb, zb, fb, m, nx, ny, nz, nfx, nfy,
                                        nfz, w, inv_fft, fft_order, ipx, ipy,
                                        ipz, cb, threads);
                }
            }
        }
    }
    free(ipx);
    free(ipy);
    free(ipz);
    if (st != BM_OK) return st;
    return check_finite_and_peak_c32(out_cpx + (size_t)b0 * out_slice * 2u,
                                     (size_t)nb * out_slice, NULL);
}

NUFFT_HIDDEN bm_status bm_nufft_cpu_type3_range(
    uint32_t dim, const float *x, const float *y, const float *c, uint32_t m,
    const float *sx, const float *sy, uint32_t k, uint32_t b0, uint32_t b1,
    bm_nufft_sign isign, uint32_t w, uint32_t flags, uint32_t nfx_hint,
    uint32_t nfy_hint, float *f_out, uint32_t threads, uint32_t *nfx_out,
    uint32_t *nfy_out)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    // Validate strengths c finiteness first (x/y/sx/sy validated inside axis plan)
    if (check_finite_and_peak_c32(c + (size_t)b0 * m * 2u, (size_t)nb * m,
                                  NULL) != BM_OK) {
        return BM_ERR_NONFINITE;
    }
    // Also validate all coordinates for NONFINITE before any RANGE check!
    const size_t x_off = pbc ? (size_t)b0 * m : 0u;
    const size_t x_cnt = pbc ? (size_t)nb * m : (size_t)m;
    const size_t s_off = pbc ? (size_t)b0 * k : 0u;
    const size_t s_cnt = pbc ? (size_t)nb * k : (size_t)k;
    if (check_finite_f32(x + x_off, x_cnt) != BM_OK ||
        check_finite_f32(sx + s_off, s_cnt) != BM_OK) {
        return BM_ERR_NONFINITE;
    }
    if (dim >= 2u && (check_finite_f32(y + x_off, x_cnt) != BM_OK ||
                      check_finite_f32(sy + s_off, s_cnt) != BM_OK)) {
        return BM_ERR_NONFINITE;
    }

    uint32_t max_nfx = 1u, max_nfy = 1u;
    bm_status st = BM_OK;
    for (uint32_t b = b0; b < b1 && st == BM_OK; b++) {
        const size_t mo = pbc ? (size_t)b * m : 0u;
        const size_t ko = pbc ? (size_t)b * k : 0u;
        uint32_t ux = 1u, uy = 1u;
        if (dim == 1u) {
            st = type3_1d_slice(x + mo, c + (size_t)b * m * 2u, m, sx + ko, k,
                                w, isign, nfx_hint,
                                f_out + (size_t)b * k * 2u, threads, &ux);
        } else {
            st = type3_2d_slice(x + mo, y + mo, c + (size_t)b * m * 2u, m,
                                sx + ko, sy + ko, k, w, isign, nfx_hint,
                                nfy_hint, f_out + (size_t)b * k * 2u, threads,
                                &ux, &uy);
        }
        if (ux > max_nfx) max_nfx = ux;
        if (uy > max_nfy) max_nfy = uy;
    }
    if (st != BM_OK) return st;
    if (nfx_out != NULL) *nfx_out = max_nfx;
    if (nfy_out != NULL) *nfy_out = max_nfy;
    return check_finite_and_peak_c32(f_out + (size_t)b0 * k * 2u,
                                     (size_t)nb * k, NULL);
}

// Reorders 2D complex image between centered order and FFT wrap-around order.
static void shift_2d_c32(const float *src, float *dst, uint32_t nx, uint32_t ny,
                         int to_centered)
{
    const uint32_t hx = nx >> 1, hy = ny >> 1;
    const uint32_t pos_x = (nx + 1u) >> 1, pos_y = (ny + 1u) >> 1;
    for (uint32_t iy = 0u; iy < ny; iy++) {
        uint32_t sy;
        if (to_centered) {
            // dst[iy] has k = iy - hy; find src index in FFT order
            const int ky = (int)iy - (int)hy;
            sy = (uint32_t)(ky >= 0 ? ky : (ky + (int)ny));
        } else {
            // dst[iy] is FFT order: k = (iy < pos_y) ? iy : iy - ny
            const int ky = (iy < pos_y) ? (int)iy : ((int)iy - (int)ny);
            sy = (uint32_t)(ky + (int)hy);
        }
        const float *srow = src + (size_t)sy * nx * 2u;
        float *drow = dst + (size_t)iy * nx * 2u;
        for (uint32_t ix = 0u; ix < nx; ix++) {
            uint32_t sx;
            if (to_centered) {
                const int kx = (int)ix - (int)hx;
                sx = (uint32_t)(kx >= 0 ? kx : (kx + (int)nx));
            } else {
                const int kx = (ix < pos_x) ? (int)ix : ((int)ix - (int)nx);
                sx = (uint32_t)(kx + (int)hx);
            }
            drow[2u * ix] = srow[2u * sx];
            drow[2u * ix + 1u] = srow[2u * sx + 1u];
        }
    }
}

NUFFT_HIDDEN bm_status bm_nufft_cpu_recon_2d_range(
    const float *x, const float *y, const float *y_meas, const float *w_in,
    uint32_t m, uint32_t nx, uint32_t ny, uint32_t b0, uint32_t b1,
    bm_nufft_sign isign, float *x_out, float *w_out, int write_shared_w,
    uint32_t w_ker, uint32_t flags, uint32_t pm_iters, uint32_t cg_iters,
    float lambda, float cg_tol, uint32_t threads, uint32_t *iters_used_out,
    double *rel_res_out)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    const int fft_order = (flags & BM_NUFFT_FLAG_FFT_ORDER) != 0u;
    const int fixed_iters = (flags & BM_NUFFT_FLAG_RECON_FIXED_ITERS) != 0u;
    const bm_nufft_sign adj_sign =
        (isign == BM_NUFFT_SIGN_POS) ? BM_NUFFT_SIGN_NEG : BM_NUFFT_SIGN_POS;
    const int adj_inv_fft = (adj_sign == BM_NUFFT_SIGN_POS) ? 1 : 0;

    // Validate NONFINITE strictly before RANGE across all active inputs!
    const size_t coord_off = pbc ? (size_t)b0 * m : 0u;
    const size_t coord_cnt = pbc ? (size_t)nb * m : (size_t)m;
    bm_status wst = BM_OK;
    if (check_finite_f32(x + coord_off, coord_cnt) != BM_OK ||
        check_finite_f32(y + coord_off, coord_cnt) != BM_OK ||
        check_finite_and_peak_c32(y_meas + (size_t)b0 * m * 2u,
                                  (size_t)nb * m, NULL) != BM_OK) {
        return BM_ERR_NONFINITE;
    }
    if (w_in != NULL) {
        wst = check_weights_nonneg_f32(w_in + coord_off, coord_cnt);
        if (wst != BM_OK) return wst;
    }

    const uint32_t nfx = bm_nufft_fine_len(nx, w_ker);
    const uint32_t nfy = bm_nufft_fine_len(ny, w_ker);
    uint32_t px = nufft_next_pow2_u32(2u * nx);
    uint32_t py = nufft_next_pow2_u32(2u * ny);
    if (px < 16u) px = 16u;
    if (py < 16u) py = 16u;
    if (nfx == 0u || nfy == 0u || px == 0u || py == 0u) return BM_ERR_RANGE;

    const size_t n_img = (size_t)nx * ny;
    float *w_buf = (float *)nufft_aligned_alloc((size_t)m * sizeof(float));
    float *wy_buf =
        (float *)nufft_aligned_alloc((size_t)m * 2u * sizeof(float));
    float *b_rhs =
        (float *)nufft_aligned_alloc(n_img * 2u * sizeof(float));
    float *x_tmp =
        fft_order ? (float *)nufft_aligned_alloc(n_img * 2u * sizeof(float))
                  : NULL;
    float *hat_T =
        (float *)nufft_aligned_alloc((size_t)px * py * sizeof(float));
    float *ipx = (float *)malloc((size_t)nx * sizeof(float));
    float *ipy = (float *)malloc((size_t)ny * sizeof(float));
    if (!w_buf || !wy_buf || !b_rhs || !hat_T || !ipx || !ipy ||
        (fft_order && !x_tmp)) {
        free(w_buf); free(wy_buf); free(b_rhs); free(x_tmp);
        free(hat_T); free(ipx); free(ipy);
        return BM_ERR_MEMORY;
    }
    bm_nufft_build_deconv_1d(nx, nfx, w_ker, 0, ipx);
    bm_nufft_build_deconv_1d(ny, nfy, w_ker, 0, ipy);

    bm_status st = BM_OK;
    uint32_t max_it = 0u;
    double max_rr = 0.0;

    // Shared-trajectory fast path: compute weights + Toeplitz PSF ONCE!
    if (!pbc) {
        if (w_in != NULL) {
            memcpy(w_buf, w_in, (size_t)m * sizeof(float));
        } else {
            st = cpu_pipe_menon_2d(x, y, m, nfx, nfy, w_ker, pm_iters, w_buf);
        }
        if (st == BM_OK && w_out != NULL && write_shared_w) {
            memcpy(w_out, w_buf, (size_t)m * sizeof(float));
        }
        if (st == BM_OK) {
            st = cpu_build_toeplitz_psf(x, y, w_buf, m, nx, ny, px, py, w_ker,
                                        adj_sign, hat_T, threads);
        }
        for (uint32_t b = b0; b < b1 && st == BM_OK; b++) {
            const float *ym = y_meas + (size_t)b * m * 2u;
            for (uint32_t j = 0u; j < m; j++) {
                wy_buf[2u * j] = ym[2u * j] * w_buf[j];
                wy_buf[2u * j + 1u] = ym[2u * j + 1u] * w_buf[j];
            }
            st = type1_2d_slice(x, y, wy_buf, m, nx, ny, nfx, nfy, w_ker,
                                adj_inv_fft, 0, ipx, ipy, b_rhs, threads);
            if (st != BM_OK) break;
            float *dst_c = fft_order ? x_tmp : (x_out + (size_t)b * n_img * 2u);
            uint32_t it_u = 0u;
            double rr = 0.0;
            st = cpu_toeplitz_cg_solve(b_rhs, hat_T, nx, ny, px, py, lambda,
                                       cg_iters, cg_tol, fixed_iters, dst_c,
                                       threads, &it_u, &rr);
            if (st != BM_OK) break;
            if (fft_order) {
                shift_2d_c32(x_tmp, x_out + (size_t)b * n_img * 2u, nx, ny, 0);
            }
            if (it_u > max_it) max_it = it_u;
            if (rr > max_rr) max_rr = rr;
        }
    } else {
        for (uint32_t b = b0; b < b1 && st == BM_OK; b++) {
            const float *xb = x + (size_t)b * m;
            const float *yb = y + (size_t)b * m;
            const float *ym = y_meas + (size_t)b * m * 2u;
            if (w_in != NULL) {
                memcpy(w_buf, w_in + (size_t)b * m, (size_t)m * sizeof(float));
            } else {
                st = cpu_pipe_menon_2d(xb, yb, m, nfx, nfy, w_ker, pm_iters,
                                       w_buf);
            }
            if (st != BM_OK) break;
            if (w_out != NULL) {
                memcpy(w_out + (size_t)b * m, w_buf, (size_t)m * sizeof(float));
            }
            st = cpu_build_toeplitz_psf(xb, yb, w_buf, m, nx, ny, px, py, w_ker,
                                        adj_sign, hat_T, threads);
            if (st != BM_OK) break;
            for (uint32_t j = 0u; j < m; j++) {
                wy_buf[2u * j] = ym[2u * j] * w_buf[j];
                wy_buf[2u * j + 1u] = ym[2u * j + 1u] * w_buf[j];
            }
            st = type1_2d_slice(xb, yb, wy_buf, m, nx, ny, nfx, nfy, w_ker,
                                adj_inv_fft, 0, ipx, ipy, b_rhs, threads);
            if (st != BM_OK) break;
            float *dst_c = fft_order ? x_tmp : (x_out + (size_t)b * n_img * 2u);
            uint32_t it_u = 0u;
            double rr = 0.0;
            st = cpu_toeplitz_cg_solve(b_rhs, hat_T, nx, ny, px, py, lambda,
                                       cg_iters, cg_tol, fixed_iters, dst_c,
                                       threads, &it_u, &rr);
            if (st != BM_OK) break;
            if (fft_order) {
                shift_2d_c32(x_tmp, x_out + (size_t)b * n_img * 2u, nx, ny, 0);
            }
            if (it_u > max_it) max_it = it_u;
            if (rr > max_rr) max_rr = rr;
        }
    }

    free(w_buf);
    free(wy_buf);
    free(b_rhs);
    free(x_tmp);
    free(hat_T);
    free(ipx);
    free(ipy);
    if (st != BM_OK) return st;
    if (iters_used_out != NULL) *iters_used_out = max_it;
    if (rel_res_out != NULL) *rel_res_out = max_rr;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public C11 Direct CPU Entry Points
// ---------------------------------------------------------------------------

static bm_status cpu_type12_common(int is_type2, uint32_t dim, const float *x,
                                   const float *y, const float *z,
                                   const float *in_cpx, uint32_t m, uint32_t nx,
                                   uint32_t ny, uint32_t nz, uint32_t batch,
                                   bm_nufft_sign isign, float *out_cpx,
                                   const bm_nufft_params *params,
                                   bm_nufft_info *info)
{
    if (x == NULL || (dim >= 2u && y == NULL) || (dim >= 3u && z == NULL) ||
        in_cpx == NULL || out_cpx == NULL || m == 0u || nx == 0u ||
        (dim >= 2u && ny == 0u) || (dim >= 3u && nz == 0u) || batch == 0u ||
        !nufft_valid_sign(isign)) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed =
        BM_NUFFT_FLAG_FFT_ORDER | BM_NUFFT_FLAG_PER_BATCH_COORDS;
    bm_status pst = bm_nufft_params_check(params, allowed, 0);
    if (pst != BM_OK) return pst;
    if (m > BM_NUFFT_MAX_POINTS || batch > BM_NUFFT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    if (dim == 1u && nx > BM_NUFFT_MAX_1D) return BM_ERR_RANGE;
    if (dim == 2u && (nx > BM_NUFFT_MAX_2D || ny > BM_NUFFT_MAX_2D)) {
        return BM_ERR_RANGE;
    }
    if (dim == 3u &&
        (nx > BM_NUFFT_MAX_3D || ny > BM_NUFFT_MAX_3D || nz > BM_NUFFT_MAX_3D)) {
        return BM_ERR_RANGE;
    }
    const uint32_t w =
        nufft_resolve_width(params != NULL ? params->kernel_width : 0u);
    const uint32_t flags = params != NULL ? params->flags : 0u;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    const uint32_t nfx = bm_nufft_fine_len(nx, w);
    const uint32_t nfy = dim >= 2u ? bm_nufft_fine_len(ny, w) : 1u;
    const uint32_t nfz = dim >= 3u ? bm_nufft_fine_len(nz, w) : 1u;
    if (nfx == 0u || (dim >= 2u && nfy == 0u) || (dim >= 3u && nfz == 0u)) {
        return BM_ERR_RANGE;
    }

    uint64_t g_elems = 0ull, m_bytes = 0ull, g_bytes = 0ull, coord_bytes = 0ull;
    if (nufft_mul_u64_ovf((uint64_t)nx, (uint64_t)ny, &g_elems) ||
        nufft_mul_u64_ovf(g_elems, (uint64_t)nz, &g_elems) ||
        nufft_mul_u64_ovf((uint64_t)batch * m, 8ull, &m_bytes) ||
        nufft_mul_u64_ovf((uint64_t)batch * g_elems, 8ull, &g_bytes) ||
        nufft_mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * m, 4ull,
                          &coord_bytes) ||
        m_bytes > BM_NUFFT_MAX_BYTES || g_bytes > BM_NUFFT_MAX_BYTES ||
        coord_bytes > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    const size_t in_b = (size_t)(is_type2 ? g_bytes : m_bytes);
    const size_t out_b = (size_t)(is_type2 ? m_bytes : g_bytes);
    if (nufft_ranges_overlap(out_cpx, out_b, in_cpx, in_b) ||
        nufft_ranges_overlap(out_cpx, out_b, x, (size_t)coord_bytes) ||
        (dim >= 2u &&
         nufft_ranges_overlap(out_cpx, out_b, y, (size_t)coord_bytes)) ||
        (dim >= 3u &&
         nufft_ranges_overlap(out_cpx, out_b, z, (size_t)coord_bytes))) {
        return BM_ERR_ARG;
    }

    const uint32_t th =
        bm_nufft_resolve_threads(params != NULL ? params->threads : 0u);
    bm_status st = bm_nufft_cpu_type12_range(is_type2, dim, x, y, z, in_cpx,
                                             out_cpx, m, nx, ny, nz, 0u, batch,
                                             isign, w, flags, th);
    if (st == BM_OK && info != NULL) {
        double pk = 0.0;
        (void)check_finite_and_peak_c32(out_cpx, out_b / 8u, &pk);
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->grid_n0 = nfx;
        info->grid_n1 = nfy;
        info->grid_n2 = nfz;
        info->output_peak = pk;
        info->bytes_in = (uint64_t)in_b + (uint64_t)dim * coord_bytes;
        info->bytes_out = (uint64_t)out_b;
    }
    return st;
}

bm_status bm_cpu_nufft_type1_1d_c32(const float *x, const float *c, uint32_t m,
                                    uint32_t nx, uint32_t batch,
                                    bm_nufft_sign isign, float *f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    return cpu_type12_common(0, 1u, x, NULL, NULL, c, m, nx, 1u, 1u, batch,
                             isign, f_out, params, info);
}

bm_status bm_cpu_nufft_type1_2d_c32(const float *x, const float *y,
                                    const float *c, uint32_t m, uint32_t nx,
                                    uint32_t ny, uint32_t batch,
                                    bm_nufft_sign isign, float *f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    return cpu_type12_common(0, 2u, x, y, NULL, c, m, nx, ny, 1u, batch, isign,
                             f_out, params, info);
}

bm_status bm_cpu_nufft_type1_3d_c32(const float *x, const float *y,
                                    const float *z, const float *c, uint32_t m,
                                    uint32_t nx, uint32_t ny, uint32_t nz,
                                    uint32_t batch, bm_nufft_sign isign,
                                    float *f_out, const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    return cpu_type12_common(0, 3u, x, y, z, c, m, nx, ny, nz, batch, isign,
                             f_out, params, info);
}

bm_status bm_cpu_nufft_type2_1d_c32(const float *x, const float *f, uint32_t m,
                                    uint32_t nx, uint32_t batch,
                                    bm_nufft_sign isign, float *c_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    return cpu_type12_common(1, 1u, x, NULL, NULL, f, m, nx, 1u, 1u, batch,
                             isign, c_out, params, info);
}

bm_status bm_cpu_nufft_type2_2d_c32(const float *x, const float *y,
                                    const float *f, uint32_t m, uint32_t nx,
                                    uint32_t ny, uint32_t batch,
                                    bm_nufft_sign isign, float *c_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    return cpu_type12_common(1, 2u, x, y, NULL, f, m, nx, ny, 1u, batch, isign,
                             c_out, params, info);
}

bm_status bm_cpu_nufft_type2_3d_c32(const float *x, const float *y,
                                    const float *z, const float *f, uint32_t m,
                                    uint32_t nx, uint32_t ny, uint32_t nz,
                                    uint32_t batch, bm_nufft_sign isign,
                                    float *c_out, const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    return cpu_type12_common(1, 3u, x, y, z, f, m, nx, ny, nz, batch, isign,
                             c_out, params, info);
}

static bm_status cpu_type3_common(uint32_t dim, const float *x, const float *y,
                                  const float *c, uint32_t m, const float *sx,
                                  const float *sy, uint32_t k, uint32_t batch,
                                  bm_nufft_sign isign, float *f_out,
                                  const bm_nufft_params *params,
                                  bm_nufft_info *info)
{
    if (x == NULL || (dim >= 2u && y == NULL) || c == NULL || sx == NULL ||
        (dim >= 2u && sy == NULL) || f_out == NULL || m == 0u || k == 0u ||
        batch == 0u || !nufft_valid_sign(isign)) {
        return BM_ERR_ARG;
    }
    bm_status pst =
        bm_nufft_params_check(params, BM_NUFFT_FLAG_PER_BATCH_COORDS, 1);
    if (pst != BM_OK) return pst;
    if (dim == 1u && params != NULL && params->type3_nf_y != 0u) {
        return BM_ERR_ARG;
    }
    if (dim == 2u && params != NULL &&
        params->type3_nf_x > BM_NUFFT_MAX_TYPE3_2D) {
        return BM_ERR_RANGE;
    }
    if (m > BM_NUFFT_MAX_POINTS || k > BM_NUFFT_MAX_POINTS ||
        batch > BM_NUFFT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    const uint32_t flags = params != NULL ? params->flags : 0u;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    uint64_t bc = 0ull, bf = 0ull, bx = 0ull, bs = 0ull;
    if (nufft_mul_u64_ovf((uint64_t)batch * m, 8ull, &bc) ||
        nufft_mul_u64_ovf((uint64_t)batch * k, 8ull, &bf) ||
        nufft_mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * m, 4ull, &bx) ||
        nufft_mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * k, 4ull, &bs) ||
        bc > BM_NUFFT_MAX_BYTES || bf > BM_NUFFT_MAX_BYTES ||
        bx > BM_NUFFT_MAX_BYTES || bs > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (nufft_ranges_overlap(f_out, (size_t)bf, c, (size_t)bc) ||
        nufft_ranges_overlap(f_out, (size_t)bf, x, (size_t)bx) ||
        nufft_ranges_overlap(f_out, (size_t)bf, sx, (size_t)bs) ||
        (dim >= 2u &&
         (nufft_ranges_overlap(f_out, (size_t)bf, y, (size_t)bx) ||
          nufft_ranges_overlap(f_out, (size_t)bf, sy, (size_t)bs)))) {
        return BM_ERR_ARG;
    }
    const uint32_t w =
        nufft_resolve_width(params != NULL ? params->kernel_width : 0u);
    const uint32_t th =
        bm_nufft_resolve_threads(params != NULL ? params->threads : 0u);
    const uint32_t hfx = params != NULL ? params->type3_nf_x : 0u;
    const uint32_t hfy = params != NULL ? params->type3_nf_y : 0u;
    uint32_t nfx = 1u, nfy = 1u;
    bm_status st = bm_nufft_cpu_type3_range(dim, x, y, c, m, sx, sy, k, 0u,
                                            batch, isign, w, flags, hfx, hfy,
                                            f_out, th, &nfx, &nfy);
    if (st == BM_OK && info != NULL) {
        double pk = 0.0;
        (void)check_finite_and_peak_c32(f_out, (size_t)batch * k, &pk);
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->grid_n0 = nfx;
        info->grid_n1 = nfy;
        info->grid_n2 = 1u;
        info->output_peak = pk;
        info->bytes_in = bc + (uint64_t)dim * (bx + bs);
        info->bytes_out = bf;
    }
    return st;
}

bm_status bm_cpu_nufft_type3_1d_c32(const float *x, const float *c, uint32_t m,
                                    const float *s, uint32_t k, uint32_t batch,
                                    bm_nufft_sign isign, float *f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    return cpu_type3_common(1u, x, NULL, c, m, s, NULL, k, batch, isign, f_out,
                            params, info);
}

bm_status bm_cpu_nufft_type3_2d_c32(const float *x, const float *y,
                                    const float *c, uint32_t m,
                                    const float *sx, const float *sy,
                                    uint32_t k, uint32_t batch,
                                    bm_nufft_sign isign, float *f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    return cpu_type3_common(2u, x, y, c, m, sx, sy, k, batch, isign, f_out,
                            params, info);
}

bm_status bm_cpu_nufft_czt_c32(const float *x_in, uint32_t n_in, uint32_t n_out,
                               uint32_t batch, float a_re, float a_im,
                               float w_re, float w_im, float *y_out,
                               const bm_nufft_params *params,
                               bm_nufft_info *info)
{
    if (x_in == NULL || y_out == NULL || n_in == 0u || n_out == 0u ||
        batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_nufft_params_check(params, BM_NUFFT_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (!isfinite(a_re) || !isfinite(a_im) || !isfinite(w_re) ||
        !isfinite(w_im)) {
        return BM_ERR_NONFINITE;
    }
    const uint32_t L = bm_nufft_czt_fft_len(n_in, n_out);
    if (L == 0u || batch > BM_NUFFT_MAX_BATCH) return BM_ERR_RANGE;
    uint64_t bi = 0ull, bo = 0ull;
    if (nufft_mul_u64_ovf((uint64_t)batch * n_in, 8ull, &bi) ||
        nufft_mul_u64_ovf((uint64_t)batch * n_out, 8ull, &bo) ||
        bi > BM_NUFFT_MAX_BYTES || bo > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (nufft_ranges_overlap(y_out, (size_t)bo, x_in, (size_t)bi)) {
        return BM_ERR_ARG;
    }
    const uint32_t th =
        bm_nufft_resolve_threads(params != NULL ? params->threads : 0u);
    bm_status st = bm_nufft_cpu_czt_range(x_in, n_in, n_out, 0u, batch, a_re,
                                          a_im, w_re, w_im, y_out, th);
    if (st == BM_OK && info != NULL) {
        double pk = 0.0;
        (void)check_finite_and_peak_c32(y_out, (size_t)batch * n_out, &pk);
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->grid_n0 = L;
        info->grid_n1 = 1u;
        info->grid_n2 = 1u;
        info->output_peak = pk;
        info->bytes_in = bi;
        info->bytes_out = bo;
    }
    return st;
}

bm_status bm_cpu_nufft_recon_2d_c32(const float *x, const float *y,
                                    const float *y_meas, const float *w_in,
                                    uint32_t m, uint32_t nx, uint32_t ny,
                                    uint32_t batch, bm_nufft_sign isign,
                                    float *x_out, float *w_out,
                                    const bm_nufft_recon_params *params,
                                    bm_nufft_info *info)
{
    if (x == NULL || y == NULL || y_meas == NULL || x_out == NULL || m == 0u ||
        nx == 0u || ny == 0u || batch == 0u || !nufft_valid_sign(isign)) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_nufft_recon_params_check(params);
    if (pst != BM_OK) return pst;
    if (m > BM_NUFFT_MAX_POINTS || batch > BM_NUFFT_MAX_BATCH ||
        nx > BM_NUFFT_MAX_2D || ny > BM_NUFFT_MAX_2D) {
        return BM_ERR_RANGE;
    }
    const uint32_t w_ker =
        nufft_resolve_width(params != NULL ? params->kernel_width : 0u);
    const uint32_t flags = params != NULL ? params->flags : 0u;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    const uint32_t pm_iters =
        params != NULL ? params->pm_iters : BM_NUFFT_DEFAULT_PM_ITERS;
    const uint32_t cg_iters =
        (params != NULL && params->cg_iters > 0u) ? params->cg_iters
                                                  : BM_NUFFT_DEFAULT_CG_ITERS;
    const float lambda = params != NULL ? params->lambda : 0.0f;
    const float cg_tol = params != NULL ? params->cg_tol : BM_NUFFT_DEFAULT_CG_TOL;

    uint64_t bm_b = 0ull, bx_b = 0ull, bc_b = 0ull;
    if (nufft_mul_u64_ovf((uint64_t)batch * m, 8ull, &bm_b) ||
        nufft_mul_u64_ovf((uint64_t)batch * nx * ny, 8ull, &bx_b) ||
        nufft_mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * m, 4ull, &bc_b) ||
        bm_b > BM_NUFFT_MAX_BYTES || bx_b > BM_NUFFT_MAX_BYTES ||
        bc_b > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (nufft_ranges_overlap(x_out, (size_t)bx_b, y_meas, (size_t)bm_b) ||
        nufft_ranges_overlap(x_out, (size_t)bx_b, x, (size_t)bc_b) ||
        nufft_ranges_overlap(x_out, (size_t)bx_b, y, (size_t)bc_b) ||
        (w_in != NULL &&
         nufft_ranges_overlap(x_out, (size_t)bx_b, w_in, (size_t)bc_b)) ||
        (w_out != NULL &&
         (nufft_ranges_overlap(w_out, (size_t)bc_b, x_out, (size_t)bx_b) ||
          nufft_ranges_overlap(w_out, (size_t)bc_b, y_meas, (size_t)bm_b) ||
          nufft_ranges_overlap(w_out, (size_t)bc_b, x, (size_t)bc_b) ||
          nufft_ranges_overlap(w_out, (size_t)bc_b, y, (size_t)bc_b) ||
          (w_in != NULL &&
           nufft_ranges_overlap(w_out, (size_t)bc_b, w_in, (size_t)bc_b))))) {
        return BM_ERR_ARG;
    }

    const uint32_t th =
        bm_nufft_resolve_threads(params != NULL ? params->threads : 0u);
    uint32_t it_u = 0u;
    double rr = 0.0;
    bm_status st = bm_nufft_cpu_recon_2d_range(
        x, y, y_meas, w_in, m, nx, ny, 0u, batch, isign, x_out, w_out, 1, w_ker,
        flags, pm_iters, cg_iters, lambda, cg_tol, th, &it_u, &rr);
    if (st == BM_OK && info != NULL) {
        double pk = 0.0;
        (void)check_finite_and_peak_c32(x_out, (size_t)batch * nx * ny, &pk);
        uint32_t px = nufft_next_pow2_u32(2u * nx);
        uint32_t py = nufft_next_pow2_u32(2u * ny);
        if (px < 16u) px = 16u;
        if (py < 16u) py = 16u;
        memset(info, 0, sizeof *info);
        info->cpu_items = batch;
        info->grid_n0 = px;
        info->grid_n1 = py;
        info->grid_n2 = 1u;
        info->iters_used = it_u;
        info->rel_residual = rr;
        info->output_peak = pk;
        info->bytes_in = bm_b + 2ull * bc_b + (w_in != NULL ? bc_b : 0ull);
        info->bytes_out = bx_b + (w_out != NULL ? bc_b : 0ull);
    }
    return st;
}
