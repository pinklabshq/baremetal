// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/dsp.h>
#include <baremetal/sme.h>

#define TEST_PI 3.14159265358979323846264338327950288

static _Atomic int g_fails = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            atomic_fetch_add(&g_fails, 1);                                     \
        }                                                                      \
    } while (0)

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint16_t f32_to_f16(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t b = 0u;
    memcpy(&b, &h, sizeof b);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    __fp16 h;
    memcpy(&h, &b, sizeof h);
    return (float)h;
}

static inline double load_elem_f64(const void *p, size_t i, bm_dsp_dtype dt)
{
    return dt == BM_DSP_F16 ? (double)f16_to_f32(((const uint16_t *)p)[i])
                            : (double)((const float *)p)[i];
}

static inline void store_elem_f32(void *p, size_t i, float v, bm_dsp_dtype dt)
{
    if (dt == BM_DSP_F16) {
        ((uint16_t *)p)[i] = f32_to_f16(v);
    } else {
        ((float *)p)[i] = v;
    }
}

static void fill_rand(void *dst, size_t n, bm_dsp_dtype dt, uint64_t *rng,
                      float scale)
{
    for (size_t i = 0u; i < n; i++) {
        int v = (int)(splitmix64(rng) >> 54) - 512;
        store_elem_f32(dst, i, ((float)v / 512.0f) * scale, dt);
    }
}

static void fill_rand_pos_f32(float *dst, size_t n, uint64_t *rng, float scale)
{
    for (size_t i = 0u; i < n; i++) {
        double u = (double)(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
        dst[i] = (float)(u * scale);
    }
}

// Generates stable DC-normalized resonant low-pass / bandpass biquad sections.
// When identical != 0, every section uses the exact same resonant Q=10 pole.
static void fill_resonant_biquads(float *coeffs, uint32_t batch, uint32_t S,
                                  int per_batch, int identical, double r_pole,
                                  uint64_t *rng)
{
    const uint32_t n_b = per_batch ? batch : 1u;
    for (uint32_t b = 0u; b < n_b; b++) {
        for (uint32_t s = 0u; s < S; s++) {
            double r = r_pole;
            double theta = identical ? 0.37 : (0.14 + 0.17 * (double)((s + b) % 9u));
            if (!identical && rng != NULL) {
                double jitter =
                    ((double)(splitmix64(rng) >> 40) / 16777216.0 - 0.5) * 0.04;
                theta += jitter;
            }
            const double a1 = -2.0 * r * cos(theta);
            const double a2 = r * r;
            // Normalize DC gain to 1.0 so cascades stay well-scaled
            const double gain = (1.0 + a1 + a2) / 4.0;
            float *c = coeffs + ((size_t)b * S + s) * 5u;
            c[0] = (float)gain;
            c[1] = (float)(2.0 * gain);
            c[2] = (float)gain;
            c[3] = (float)a1;
            c[4] = (float)a2;
        }
    }
}

// ---------------------------------------------------------------------------
// 100%-Element Pure-Double Mathematical Reference Implementations
// ---------------------------------------------------------------------------

static void ref_fir_f64(const bm_dsp_fir_desc *d, const void *x, const void *h,
                        double *y_ref, double *y_abs)
{
    const uint32_t B = d->batch, L = d->signal_len, K = d->filter_len;
    const uint32_t out_len = bm_dsp_fir_out_len(d);
    const uint32_t n0 = (d->mode == BM_DSP_CONV_VALID)
                            ? (K - 1u)
                            : ((d->mode == BM_DSP_CONV_SAME) ? ((K - 1u) >> 1)
                                                             : 0u);
    const int pb = (d->flags & BM_DSP_FIR_PER_BATCH_FILTER) != 0u;
    for (uint32_t b = 0u; b < B; b++) {
        const size_t xb = (size_t)b * L;
        const size_t hb = pb ? (size_t)b * K : 0u;
        const size_t yb = (size_t)b * out_len;
        for (uint32_t t = 0u; t < out_len; t++) {
            const int64_t pos = (int64_t)t + (int64_t)n0;
            double acc = 0.0, ab = 0.0;
            uint32_t k0 = (pos >= (int64_t)L) ? (uint32_t)(pos - (int64_t)L + 1)
                                              : 0u;
            uint32_t k1 = (pos < (int64_t)(K - 1u)) ? (uint32_t)(pos + 1) : K;
            for (uint32_t k = k0; k < k1; k++) {
                double xv = load_elem_f64(x, xb + (size_t)(pos - (int64_t)k),
                                          d->dtype);
                double hv = load_elem_f64(h, hb + k, d->dtype);
                acc += hv * xv;
                ab += fabs(hv * xv);
            }
            y_ref[yb + t] = acc;
            if (y_abs != NULL) {
                y_abs[yb + t] = ab;
            }
        }
    }
}

static void ref_biquad_f64(const bm_dsp_biquad_desc *d, const void *x,
                           const float *coeffs, const float *state_in,
                           double *y_ref, double *state_out_ref)
{
    const uint32_t B = d->batch, L = d->signal_len, S = d->sections;
    const int pb = (d->flags & BM_DSP_BIQUAD_PER_BATCH_COEFFS) != 0u;
    for (uint32_t b = 0u; b < B; b++) {
        double w1[BM_DSP_BIQUAD_MAX_SECTIONS];
        double w2[BM_DSP_BIQUAD_MAX_SECTIONS];
        for (uint32_t s = 0u; s < S; s++) {
            if (state_in != NULL) {
                w1[s] = (double)state_in[((size_t)b * S + s) * 2u + 0u];
                w2[s] = (double)state_in[((size_t)b * S + s) * 2u + 1u];
            } else {
                w1[s] = 0.0;
                w2[s] = 0.0;
            }
        }
        const float *cb = coeffs + (pb ? (size_t)b * S * 5u : 0u);
        for (uint32_t t = 0u; t < L; t++) {
            double v = load_elem_f64(x, (size_t)b * L + t, d->dtype);
            for (uint32_t s = 0u; s < S; s++) {
                const double b0 = (double)cb[s * 5u + 0u];
                const double b1 = (double)cb[s * 5u + 1u];
                const double b2 = (double)cb[s * 5u + 2u];
                const double a1 = (double)cb[s * 5u + 3u];
                const double a2 = (double)cb[s * 5u + 4u];
                const double y = b0 * v + w1[s];
                const double nw1 = b1 * v - a1 * y + w2[s];
                w2[s] = b2 * v - a2 * y;
                w1[s] = nw1;
                v = y;
            }
            y_ref[(size_t)b * L + t] = v;
        }
        if (state_out_ref != NULL) {
            for (uint32_t s = 0u; s < S; s++) {
                state_out_ref[((size_t)b * S + s) * 2u + 0u] = w1[s];
                state_out_ref[((size_t)b * S + s) * 2u + 1u] = w2[s];
            }
        }
    }
}

static void ref_build_win_f64(const bm_dsp_stft_desc *d, double *win)
{
    const uint32_t n = d->n_fft, wl = d->win_len;
    const uint32_t pad = (n - wl) >> 1;
    memset(win, 0, n * sizeof(double));
    for (uint32_t i = 0u; i < wl; i++) {
        double v = 1.0;
        if (d->window == BM_DSP_WIN_HANN) {
            v = 0.5 - 0.5 * cos(2.0 * TEST_PI * (double)i / (double)wl);
        } else if (d->window == BM_DSP_WIN_HAMMING) {
            v = 0.54 - 0.46 * cos(2.0 * TEST_PI * (double)i / (double)wl);
        }
        win[pad + i] = v;
    }
}

static int64_t ref_reflect(int64_t idx, int64_t L)
{
    if (L <= 1) {
        return 0;
    }
    while (idx < 0 || idx >= L) {
        if (idx < 0) {
            idx = -idx;
        }
        if (idx >= L) {
            idx = 2 * (L - 1) - idx;
        }
    }
    return idx;
}

// Pure-double radix-2 Cooley-Tukey FFT for exact 100%-element STFT/Log-Mel ref
static void ref_fft_c2c_f64(double *re, double *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            double tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            double ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
    }
    const double sgn = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        const double ang = sgn * 2.0 * TEST_PI / (double)len;
        const double wlr = cos(ang), wli = sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < (len >> 1); j++) {
                const uint32_t u = i + j, v = u + (len >> 1);
                const double vr = re[v] * wr - im[v] * wi;
                const double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                const double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
    if (inv) {
        const double sc = 1.0 / (double)n;
        for (uint32_t i = 0u; i < n; i++) {
            re[i] *= sc;
            im[i] *= sc;
        }
    }
}

static void ref_stft_f64(const bm_dsp_stft_desc *d, const float *x,
                         double *re_out, double *im_out)
{
    const uint32_t B = d->batch, L = d->signal_len, n = d->n_fft;
    const uint32_t nf = bm_dsp_stft_num_frames(d);
    const uint32_t k_bins = (n >> 1) + 1u;
    const int64_t pad = (d->center_pad == BM_DSP_PAD_NONE) ? 0 : (int64_t)(n >> 1);
    double win[BM_DSP_STFT_MAX_FFT];
    double fr[BM_DSP_STFT_MAX_FFT], fi[BM_DSP_STFT_MAX_FFT];
    ref_build_win_f64(d, win);

    for (uint32_t b = 0u; b < B; b++) {
        const float *xb = x + (size_t)b * L;
        for (uint32_t f = 0u; f < nf; f++) {
            const int64_t base = (int64_t)f * (int64_t)d->hop_len - pad;
            for (uint32_t i = 0u; i < n; i++) {
                int64_t idx = base + (int64_t)i;
                double s = 0.0;
                if (idx >= 0 && idx < (int64_t)L) {
                    s = (double)xb[idx];
                } else if (d->center_pad == BM_DSP_PAD_REFLECT) {
                    s = (double)xb[ref_reflect(idx, (int64_t)L)];
                }
                fr[i] = s * win[i];
                fi[i] = 0.0;
            }
            ref_fft_c2c_f64(fr, fi, n, 0);
            const size_t o = ((size_t)b * nf + f) * k_bins;
            for (uint32_t k = 0u; k < k_bins; k++) {
                re_out[o + k] = fr[k];
                im_out[o + k] = fi[k];
            }
        }
    }
}

static void ref_logmel_f64(const bm_dsp_logmel_desc *d, const float *x,
                           const float *mel, double *out_ref)
{
    const bm_dsp_stft_desc *sd = &d->stft;
    const uint32_t nf = bm_dsp_stft_num_frames(sd);
    const uint32_t tot_f = sd->batch * nf;
    const uint32_t k_bins = (sd->n_fft >> 1) + 1u;
    double *re = malloc((size_t)tot_f * k_bins * sizeof(double));
    double *im = malloc((size_t)tot_f * k_bins * sizeof(double));
    ref_stft_f64(sd, x, re, im);

    const int is_log10 = (d->flags & BM_DSP_LOGMEL_LOG10) != 0u;
    for (uint32_t f = 0u; f < tot_f; f++) {
        const double *rf = re + (size_t)f * k_bins;
        const double *if_ = im + (size_t)f * k_bins;
        for (uint32_t m = 0u; m < d->n_mels; m++) {
            const float *mw = mel + (size_t)m * k_bins;
            double sum = 0.0;
            for (uint32_t k = 0u; k < k_bins; k++) {
                sum += (rf[k] * rf[k] + if_[k] * if_[k]) * (double)mw[k];
            }
            if (sum < (double)d->eps) {
                sum = (double)d->eps;
            }
            out_ref[(size_t)f * d->n_mels + m] = is_log10 ? log10(sum) : log(sum);
        }
    }
    free(re);
    free(im);
}

static void ref_xcorr_f64(const bm_dsp_xcorr_desc *d, const void *x,
                          const void *y, double *r_ref, double *r_abs)
{
    const void *yp = (y != NULL) ? y : x;
    const uint32_t B = d->batch, L = d->signal_len, M = d->max_lag;
    for (uint32_t b = 0u; b < B; b++) {
        const size_t xb = (size_t)b * L;
        for (uint32_t lag = 0u; lag < M; lag++) {
            double acc = 0.0, ab = 0.0;
            for (uint32_t t = 0u; t < L - lag; t++) {
                double xv = load_elem_f64(x, xb + t + lag, d->dtype);
                double yv = load_elem_f64(yp, xb + t, d->dtype);
                acc += xv * yv;
                ab += fabs(xv * yv);
            }
            r_ref[(size_t)b * M + lag] = acc;
            if (r_abs != NULL) {
                r_abs[(size_t)b * M + lag] = ab;
            }
        }
    }
}

static double max_rel_err_f64(const void *got, const double *ref, size_t n,
                              bm_dsp_dtype dt, double *max_abs_out)
{
    double max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double g = load_elem_f64(got, i, dt);
        if (!isfinite(g)) {
            if (max_abs_out != NULL) {
                *max_abs_out = INFINITY;
            }
            return INFINITY;
        }
        double e = fabs(g - ref[i]);
        if (e > max_abs) {
            max_abs = e;
        }
        double ar = fabs(ref[i]);
        if (ar > max_ref) {
            max_ref = ar;
        }
    }
    if (max_abs_out != NULL) {
        *max_abs_out = max_abs;
    }
    return max_abs / (max_ref > 1.0 ? max_ref : 1.0);
}

// ---------------------------------------------------------------------------
// Non-HW Tests
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    // FIR validation
    bm_dsp_fir_desc fd = {BM_DSP_F32, BM_DSP_CONV_CAUSAL, 2, 64, 16, 0};
    CHECK(bm_dsp_fir_desc_check(&fd) == BM_OK, "valid fir desc");
    CHECK(bm_dsp_fir_out_len(&fd) == 64u, "fir causal out_len");

    bm_dsp_fir_desc bad_fd = fd;
    bad_fd.batch = 0;
    CHECK(bm_dsp_fir_desc_check(&bad_fd) == BM_ERR_ARG, "fir batch=0");
    bad_fd = fd;
    bad_fd.filter_len = BM_DSP_FIR_MAX_TAPS + 1u;
    CHECK(bm_dsp_fir_desc_check(&bad_fd) == BM_ERR_ARG, "fir K>max");
    bad_fd = fd;
    bad_fd.mode = BM_DSP_CONV_VALID;
    bad_fd.filter_len = 65u;
    CHECK(bm_dsp_fir_desc_check(&bad_fd) == BM_ERR_ARG, "fir valid K>L");
    bad_fd = fd;
    bad_fd.flags = 4u;
    CHECK(bm_dsp_fir_desc_check(&bad_fd) == BM_ERR_ARG, "fir bad flags");
    bad_fd = fd;
    bad_fd.batch = 1000000u;
    bad_fd.signal_len = 1000000u;
    CHECK(bm_dsp_fir_desc_check(&bad_fd) == BM_ERR_ARG, "fir overflow");

    float buf[256] = {0};
    CHECK(bm_cpu_dsp_fir(&fd, NULL, buf, buf + 128, 0) == BM_ERR_ARG,
          "fir NULL x");
    CHECK(bm_cpu_dsp_fir(&fd, buf, buf + 128, buf + 10, 0) == BM_ERR_ARG,
          "fir partial overlap x/y");
    CHECK(bm_cpu_dsp_fir(&fd, buf, buf + 200, buf + 128,
                         BM_SME_MAX_THREADS + 1u) == BM_ERR_RANGE,
          "fir threads>max");

    // Biquad validation
    bm_dsp_biquad_desc bd = {BM_DSP_F32, 2, 64, 4, 0};
    CHECK(bm_dsp_biquad_desc_check(&bd) == BM_OK, "valid biquad desc");
    bm_dsp_biquad_desc bad_bd = bd;
    bad_bd.sections = BM_DSP_BIQUAD_MAX_SECTIONS + 1u;
    CHECK(bm_dsp_biquad_desc_check(&bad_bd) == BM_ERR_ARG, "biquad S>16");
    bad_bd = bd;
    bad_bd.sections = 0u;
    CHECK(bm_dsp_biquad_desc_check(&bad_bd) == BM_ERR_ARG, "biquad S=0");
    float st_buf[64] = {0}, c_buf[64] = {0};
    CHECK(bm_cpu_dsp_biquad(&bd, buf, c_buf, st_buf, buf + 128, st_buf + 1,
                            0) == BM_ERR_ARG,
          "biquad partial overlap state");
    CHECK(bm_cpu_dsp_biquad(&bd, buf, c_buf, st_buf, buf + 128, st_buf, 0) ==
              BM_OK,
          "biquad exact in-place state allowed");
    CHECK(bm_cpu_dsp_biquad(&bd, buf, c_buf, NULL, buf + 128, NULL,
                            BM_SME_MAX_THREADS + 1u) == BM_ERR_RANGE,
          "biquad threads>max");

    // STFT & Log-Mel validation
    bm_dsp_stft_desc sd = {1, 512, 256, 64, 256, BM_DSP_WIN_HANN,
                           BM_DSP_PAD_REFLECT};
    CHECK(bm_dsp_stft_desc_check(&sd) == BM_OK, "valid stft desc");
    CHECK(bm_dsp_stft_num_frames(&sd) == 9u, "stft num_frames");
    bm_dsp_stft_desc bad_sd = sd;
    bad_sd.n_fft = 300u;
    CHECK(bm_dsp_stft_desc_check(&bad_sd) == BM_ERR_ARG, "stft non-pow2");
    bad_sd = sd;
    bad_sd.n_fft = 32u;
    CHECK(bm_dsp_stft_desc_check(&bad_sd) == BM_ERR_ARG, "stft n_fft<64");
    bad_sd = sd;
    bad_sd.n_fft = 8192u;
    CHECK(bm_dsp_stft_desc_check(&bad_sd) == BM_ERR_ARG, "stft n_fft>4096");
    bad_sd = sd;
    bad_sd.win_len = 257u;
    CHECK(bm_dsp_stft_desc_check(&bad_sd) == BM_ERR_ARG, "stft win>n_fft");
    bad_sd = sd;
    bad_sd.center_pad = BM_DSP_PAD_NONE;
    bad_sd.signal_len = 128u;
    CHECK(bm_dsp_stft_desc_check(&bad_sd) == BM_ERR_ARG,
          "stft PAD_NONE L<n_fft");

    bm_dsp_logmel_desc md = {sd, 80, 1e-10f, BM_DSP_LOGMEL_LN};
    CHECK(bm_dsp_logmel_desc_check(&md) == BM_OK, "valid logmel desc");
    bm_dsp_logmel_desc bad_md = md;
    bad_md.eps = 0.0f;
    CHECK(bm_dsp_logmel_desc_check(&bad_md) == BM_ERR_ARG, "logmel eps=0");
    bad_md = md;
    bad_md.eps = NAN;
    CHECK(bm_dsp_logmel_desc_check(&bad_md) == BM_ERR_ARG, "logmel eps=NaN");
    bad_md = md;
    bad_md.n_mels = BM_DSP_LOGMEL_MAX_MELS + 1u;
    CHECK(bm_dsp_logmel_desc_check(&bad_md) == BM_ERR_ARG, "logmel mels>max");

    // XCorr validation
    bm_dsp_xcorr_desc xd = {BM_DSP_F32, 2, 64, 32, 0};
    CHECK(bm_dsp_xcorr_desc_check(&xd) == BM_OK, "valid xcorr desc");
    bm_dsp_xcorr_desc bad_xd = xd;
    bad_xd.max_lag = 65u;
    CHECK(bm_dsp_xcorr_desc_check(&bad_xd) == BM_ERR_ARG, "xcorr lag>L");
    CHECK(bm_cpu_dsp_xcorr(&xd, buf, NULL, buf + 160, 0) == BM_OK,
          "xcorr NULL y autocorr");
    CHECK(bm_cpu_dsp_xcorr(&xd, buf, buf, buf + 160, 0) == BM_OK,
          "xcorr y==x autocorr");
    CHECK(bm_cpu_dsp_xcorr(&xd, buf, buf, buf + 16, 0) == BM_ERR_ARG,
          "xcorr r overlaps x");
}

static void test_cpu_fir(void)
{
    uint64_t rng = 0x1001ull;
    const struct {
        uint32_t B, L, K;
        bm_dsp_conv_mode mode;
        uint32_t flags;
        bm_dsp_dtype dt;
    } cases[] = {
        {1, 1, 1, BM_DSP_CONV_CAUSAL, 0, BM_DSP_F32},
        {3, 7, 3, BM_DSP_CONV_CAUSAL, 0, BM_DSP_F32},
        {2, 63, 15, BM_DSP_CONV_VALID, BM_DSP_FIR_PER_BATCH_FILTER, BM_DSP_F32},
        {2, 65, 48, BM_DSP_CONV_SAME, 0, BM_DSP_F32},
        {2, 257, 49, BM_DSP_CONV_CAUSAL, BM_DSP_FIR_PER_BATCH_FILTER,
         BM_DSP_F32},
        {2, 1021, 64, BM_DSP_CONV_SAME, 0, BM_DSP_F32},
        {2, 1021, 65, BM_DSP_CONV_CAUSAL, 0, BM_DSP_F32},
        {2, 5003, 129, BM_DSP_CONV_VALID, BM_DSP_FIR_PER_BATCH_FILTER,
         BM_DSP_F32},
        {1, 5003, 257, BM_DSP_CONV_SAME, 0, BM_DSP_F32},
        {1, 8192, 1024, BM_DSP_CONV_CAUSAL, 0, BM_DSP_F32},
        {1, 8197, 4097, BM_DSP_CONV_CAUSAL, 0, BM_DSP_F32},
        {2, 257, 31, BM_DSP_CONV_CAUSAL, 0, BM_DSP_F16},
        {2, 1021, 129, BM_DSP_CONV_SAME, BM_DSP_FIR_PER_BATCH_FILTER,
         BM_DSP_F16},
    };
    const size_t nc = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0u; i < nc; i++) {
        bm_dsp_fir_desc d = {cases[i].dt, cases[i].mode, cases[i].B,
                             cases[i].L,  cases[i].K,    cases[i].flags};
        const uint32_t out_len = bm_dsp_fir_out_len(&d);
        const size_t eb = (d.dtype == BM_DSP_F16) ? 2u : 4u;
        const size_t h_cnt =
            (d.flags & BM_DSP_FIR_PER_BATCH_FILTER) ? d.batch : 1u;
        void *x = malloc((size_t)d.batch * d.signal_len * eb);
        void *h = malloc(h_cnt * d.filter_len * eb);
        void *y = calloc((size_t)d.batch * out_len, eb);
        double *ref = malloc((size_t)d.batch * out_len * sizeof(double));
        fill_rand(x, (size_t)d.batch * d.signal_len, d.dtype, &rng, 1.0f);
        fill_rand(h, h_cnt * d.filter_len, d.dtype, &rng, 0.25f);

        CHECK(bm_cpu_dsp_fir(&d, x, h, y, 0u) == BM_OK, "cpu fir ok");
        ref_fir_f64(&d, x, h, ref, NULL);
        double max_abs = 0.0;
        double rel = max_rel_err_f64(y, ref, (size_t)d.batch * out_len, d.dtype,
                                     &max_abs);
        const double tol = (d.dtype == BM_DSP_F16) ? 2e-3 : 5e-5;
        CHECK(rel < tol, "cpu fir parity");

        // vDSP_conv cross-check on shared FP32 VALID mode
        if (d.dtype == BM_DSP_F32 && d.mode == BM_DSP_CONV_VALID &&
            d.flags == 0u) {
            float *vy = calloc((size_t)d.batch * out_len, sizeof(float));
            const float *hf = (const float *)h;
            for (uint32_t b = 0u; b < d.batch; b++) {
                vDSP_conv((const float *)x + (size_t)b * d.signal_len, 1,
                          hf + d.filter_len - 1u, -1,
                          vy + (size_t)b * out_len, 1, out_len, d.filter_len);
            }
            double vrel = max_rel_err_f64(vy, ref, (size_t)d.batch * out_len,
                                          BM_DSP_F32, NULL);
            CHECK(vrel < 5e-5, "vDSP_conv agrees with ref");
            free(vy);
        }
        free(x);
        free(h);
        free(y);
        free(ref);
    }

    // Adversarial FP16 canceling-sum trap (proves strict FP32 accumulation)
    {
        const uint32_t K = 33u, L = 128u;
        bm_dsp_fir_desc d = {BM_DSP_F16, BM_DSP_CONV_VALID, 1u, L, K, 0u};
        const uint32_t out_len = bm_dsp_fir_out_len(&d);
        uint16_t *x = malloc(L * sizeof(uint16_t));
        uint16_t *h = malloc(K * sizeof(uint16_t));
        uint16_t *y = calloc(out_len, sizeof(uint16_t));
        for (uint32_t i = 0u; i < L; i++) {
            x[i] = f32_to_f16(64.0f);
        }
        for (uint32_t k = 0u; k < K - 1u; k++) {
            h[k] = f32_to_f16((k & 1u) ? -64.0f : 64.0f);
        }
        h[K - 1u] = f32_to_f16(0.015625f); // 1/64 -> residual = 64 * 1/64 = 1.0
        CHECK(bm_cpu_dsp_fir(&d, x, h, y, 0u) == BM_OK, "fp16 trap fir ok");
        for (uint32_t t = 0u; t < out_len; t++) {
            CHECK(fabsf(f16_to_f32(y[t]) - 1.0f) < 1e-3f,
                  "fp16 canceling-sum strict f32 acc");
        }
        free(x);
        free(h);
        free(y);
    }
}

static void test_cpu_biquad(void)
{
    uint64_t rng = 0x2002ull;
    const struct {
        uint32_t B, L, S;
        uint32_t flags;
        int identical;
        bm_dsp_dtype dt;
    } cases[] = {
        {1, 1, 1, 0, 0, BM_DSP_F32},
        {2, 7, 2, BM_DSP_BIQUAD_PER_BATCH_COEFFS, 0, BM_DSP_F32},
        {2, 63, 3, 0, 0, BM_DSP_F32},
        {2, 64, 4, 0, 0, BM_DSP_F32},
        {2, 65, 5, BM_DSP_BIQUAD_PER_BATCH_COEFFS, 0, BM_DSP_F32},
        {2, 4096, 8, 0, 0, BM_DSP_F32},
        {2, 8192, 16, BM_DSP_BIQUAD_PER_BATCH_COEFFS, 0, BM_DSP_F32},
        {2, 4096, 4, 0, 1, BM_DSP_F32}, // identical Q=10 r=0.995 resonant poles
        {2, 4096, 8, 0, 1, BM_DSP_F32}, // 8 identical resonant poles
        {2, 513, 4, 0, 0, BM_DSP_F16},
    };
    const size_t nc = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0u; i < nc; i++) {
        bm_dsp_biquad_desc d = {cases[i].dt, cases[i].B, cases[i].L, cases[i].S,
                                cases[i].flags};
        const size_t eb = (d.dtype == BM_DSP_F16) ? 2u : 4u;
        const size_t c_cnt =
            (d.flags & BM_DSP_BIQUAD_PER_BATCH_COEFFS) ? d.batch : 1u;
        void *x = malloc((size_t)d.batch * d.signal_len * eb);
        void *y = calloc((size_t)d.batch * d.signal_len, eb);
        float *c = malloc(c_cnt * d.sections * 5u * sizeof(float));
        float *sin_buf = malloc((size_t)d.batch * d.sections * 2u * sizeof(float));
        float *sout = calloc((size_t)d.batch * d.sections * 2u, sizeof(float));
        double *yref = malloc((size_t)d.batch * d.signal_len * sizeof(double));
        double *sref =
            malloc((size_t)d.batch * d.sections * 2u * sizeof(double));

        fill_rand(x, (size_t)d.batch * d.signal_len, d.dtype, &rng, 1.0f);
        fill_resonant_biquads(c, d.batch, d.sections,
                              (d.flags & BM_DSP_BIQUAD_PER_BATCH_COEFFS) != 0u,
                              cases[i].identical, 0.995, &rng);
        fill_rand(sin_buf, (size_t)d.batch * d.sections * 2u, BM_DSP_F32, &rng,
                  0.1f);

        CHECK(bm_cpu_dsp_biquad(&d, x, c, sin_buf, y, sout, 0u) == BM_OK,
              "cpu biquad ok");
        ref_biquad_f64(&d, x, c, sin_buf, yref, sref);
        double rel = max_rel_err_f64(y, yref, (size_t)d.batch * d.signal_len,
                                     d.dtype, NULL);
        double srel = max_rel_err_f64(
            sout, sref, (size_t)d.batch * d.sections * 2u, BM_DSP_F32, NULL);
        const double tol = (d.dtype == BM_DSP_F16) ? 1e-2 : 2e-4;
        CHECK(rel < tol, "cpu biquad y parity");
        CHECK(srel < 2e-4, "cpu biquad state_out parity");

        // Apple vDSP_biquad parity on shared FP32 zero-state
        if (d.dtype == BM_DSP_F32 && d.flags == 0u && d.signal_len >= 64u) {
            double *dc = malloc((size_t)d.sections * 5u * sizeof(double));
            for (size_t k = 0u; k < (size_t)d.sections * 5u; k++) {
                dc[k] = (double)c[k];
            }
            vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(dc, d.sections);
            float *vy = calloc((size_t)d.batch * d.signal_len, sizeof(float));
            float *delay = calloc(2u * d.sections + 2u, sizeof(float));
            for (uint32_t b = 0u; b < d.batch; b++) {
                memset(delay, 0, (2u * d.sections + 2u) * sizeof(float));
                vDSP_biquad(setup, delay,
                            (const float *)x + (size_t)b * d.signal_len, 1,
                            vy + (size_t)b * d.signal_len, 1, d.signal_len);
            }
            ref_biquad_f64(&d, x, c, NULL, yref, NULL);
            CHECK(bm_cpu_dsp_biquad(&d, x, c, NULL, y, NULL, 0u) == BM_OK,
                  "cpu biquad zero-state ok");
            double vrel = max_rel_err_f64(vy, yref, (size_t)d.batch * d.signal_len,
                                          BM_DSP_F32, NULL);
            double orel = max_rel_err_f64(y, yref, (size_t)d.batch * d.signal_len,
                                          BM_DSP_F32, NULL);
            CHECK(vrel < 2e-4 && orel < 2e-4, "vDSP_biquad & cpu parity");
            vDSP_biquad_DestroySetup(setup);
            free(dc);
            free(vy);
            free(delay);
        }

        free(x);
        free(y);
        free(c);
        free(sin_buf);
        free(sout);
        free(yref);
        free(sref);
    }

    // Exact streaming state-chaining: biquad(L1) -> biquad(L2) == biquad(L1+L2)
    // Tested with both disjoint state_out and exact in-place state_out == state_in
    for (int inplace = 0; inplace < 2; inplace++) {
        const uint32_t B = 3u, L1 = 317u, L2 = 709u, L = L1 + L2, S = 6u;
        bm_dsp_biquad_desc dfull = {BM_DSP_F32, B, L, S,
                                    BM_DSP_BIQUAD_PER_BATCH_COEFFS};
        bm_dsp_biquad_desc d1 = {BM_DSP_F32, B, L1, S,
                                 BM_DSP_BIQUAD_PER_BATCH_COEFFS};
        bm_dsp_biquad_desc d2 = {BM_DSP_F32, B, L2, S,
                                 BM_DSP_BIQUAD_PER_BATCH_COEFFS};
        float *x = malloc((size_t)B * L * sizeof(float));
        float *x1 = malloc((size_t)B * L1 * sizeof(float));
        float *x2 = malloc((size_t)B * L2 * sizeof(float));
        float *c = malloc((size_t)B * S * 5u * sizeof(float));
        float *yfull = calloc((size_t)B * L, sizeof(float));
        float *y1 = calloc((size_t)B * L1, sizeof(float));
        float *y2 = calloc((size_t)B * L2, sizeof(float));
        float *st_full = calloc((size_t)B * S * 2u, sizeof(float));
        float *st1 = calloc((size_t)B * S * 2u, sizeof(float));
        float *st2 = calloc((size_t)B * S * 2u, sizeof(float));

        fill_rand(x, (size_t)B * L, BM_DSP_F32, &rng, 1.0f);
        fill_resonant_biquads(c, B, S, 1, 0, 0.995, &rng);
        for (uint32_t b = 0u; b < B; b++) {
            memcpy(x1 + (size_t)b * L1, x + (size_t)b * L, L1 * sizeof(float));
            memcpy(x2 + (size_t)b * L2, x + (size_t)b * L + L1,
                   L2 * sizeof(float));
        }
        CHECK(bm_cpu_dsp_biquad(&dfull, x, c, NULL, yfull, st_full, 0u) ==
                  BM_OK,
              "stream full ok");
        CHECK(bm_cpu_dsp_biquad(&d1, x1, c, NULL, y1, st1, 0u) == BM_OK,
              "stream part1 ok");
        float *s_out_ptr = inplace ? st1 : st2;
        CHECK(bm_cpu_dsp_biquad(&d2, x2, c, st1, y2, s_out_ptr, 0u) == BM_OK,
              "stream part2 ok");

        double max_y_diff = 0.0, max_s_diff = 0.0, max_y_mag = 1.0,
               max_s_mag = 1.0;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t t = 0u; t < L1; t++) {
                double rf = (double)yfull[(size_t)b * L + t];
                double e = fabs((double)y1[(size_t)b * L1 + t] - rf);
                if (e > max_y_diff) max_y_diff = e;
                if (fabs(rf) > max_y_mag) max_y_mag = fabs(rf);
            }
            for (uint32_t t = 0u; t < L2; t++) {
                double rf = (double)yfull[(size_t)b * L + L1 + t];
                double e = fabs((double)y2[(size_t)b * L2 + t] - rf);
                if (e > max_y_diff) max_y_diff = e;
                if (fabs(rf) > max_y_mag) max_y_mag = fabs(rf);
            }
        }
        for (size_t i = 0u; i < (size_t)B * S * 2u; i++) {
            double rf = (double)st_full[i];
            double e = fabs((double)s_out_ptr[i] - rf);
            if (e > max_s_diff) max_s_diff = e;
            if (fabs(rf) > max_s_mag) max_s_mag = fabs(rf);
        }
        CHECK(max_y_diff / max_y_mag < 5e-5 && max_s_diff / max_s_mag < 5e-5,
              "cpu biquad streaming state-chaining exact");
        free(x);
        free(x1);
        free(x2);
        free(c);
        free(yfull);
        free(y1);
        free(y2);
        free(st_full);
        free(st1);
        free(st2);
    }
}

static void test_cpu_stft_logmel(void)
{
    uint64_t rng = 0x3003ull;
    const uint32_t nffts[7] = {64, 128, 256, 512, 1024, 2048, 4096};
    const bm_dsp_window wins[3] = {BM_DSP_WIN_RECT, BM_DSP_WIN_HANN,
                                   BM_DSP_WIN_HAMMING};
    const uint32_t pads[3] = {BM_DSP_PAD_NONE, BM_DSP_PAD_ZERO,
                              BM_DSP_PAD_REFLECT};

    for (size_t i = 0u; i < 7u; i++) {
        const uint32_t n_fft = nffts[i];
        const uint32_t B = 2u;
        const uint32_t L = n_fft * 3u + 17u;
        const uint32_t hop = n_fft / 4u;
        const uint32_t win_len = (n_fft == 512u) ? 400u : n_fft;
        bm_dsp_stft_desc sd = {B,   L,           n_fft,
                               hop, win_len,     wins[i % 3u],
                               pads[i % 3u]};
        const uint32_t nf = bm_dsp_stft_num_frames(&sd);
        const uint32_t k_bins = (n_fft >> 1) + 1u;
        const size_t spec_n = (size_t)B * nf * k_bins;

        float *x = malloc((size_t)B * L * sizeof(float));
        bm_cfloat *spec = calloc(spec_n, sizeof(bm_cfloat));
        double *rre = malloc(spec_n * sizeof(double));
        double *rim = malloc(spec_n * sizeof(double));
        fill_rand(x, (size_t)B * L, BM_DSP_F32, &rng, 1.0f);

        CHECK(bm_cpu_dsp_stft(&sd, x, spec, 0u) == BM_OK, "cpu stft ok");
        ref_stft_f64(&sd, x, rre, rim);
        double max_e = 0.0, max_r = 0.0;
        for (size_t k = 0u; k < spec_n; k++) {
            double er = fabs((double)spec[k].re - rre[k]);
            double ei = fabs((double)spec[k].im - rim[k]);
            double e = er > ei ? er : ei;
            if (e > max_e) max_e = e;
            double ar = fabs(rre[k]) + fabs(rim[k]);
            if (ar > max_r) max_r = ar;
        }
        CHECK(max_e / (max_r > 1.0 ? max_r : 1.0) < 1e-5, "cpu stft parity");

        // Test Log-Mel (both LN and LOG10)
        const uint32_t n_mels = (i % 2u == 0u) ? 80u : 128u;
        bm_dsp_logmel_desc md = {
            sd, n_mels, 1e-10f,
            (i % 2u == 0u) ? BM_DSP_LOGMEL_LN : BM_DSP_LOGMEL_LOG10};
        float *mel = malloc((size_t)n_mels * k_bins * sizeof(float));
        float *lout = calloc((size_t)B * nf * n_mels, sizeof(float));
        double *lref = malloc((size_t)B * nf * n_mels * sizeof(double));
        fill_rand_pos_f32(mel, (size_t)n_mels * k_bins, &rng, 0.25f);
        CHECK(bm_cpu_dsp_logmel(&md, x, mel, lout, 0u) == BM_OK,
              "cpu logmel ok");
        ref_logmel_f64(&md, x, mel, lref);
        double lrel = max_rel_err_f64(lout, lref, (size_t)B * nf * n_mels,
                                      BM_DSP_F32, NULL);
        CHECK(lrel < 5e-5, "cpu logmel parity");

        free(x);
        free(spec);
        free(rre);
        free(rim);
        free(mel);
        free(lout);
        free(lref);
    }

    // Exact COLA invertibility: ||istft(stft(x)) - x||_inf < 1e-5
    const struct {
        uint32_t n_fft, hop;
        bm_dsp_window win;
        uint32_t cpad;
    } cola_cases[] = {
        {256, 64, BM_DSP_WIN_HANN, BM_DSP_PAD_REFLECT},
        {512, 128, BM_DSP_WIN_HANN, BM_DSP_PAD_ZERO},
        {512, 256, BM_DSP_WIN_HANN, BM_DSP_PAD_REFLECT},
        {1024, 256, BM_DSP_WIN_HAMMING, BM_DSP_PAD_REFLECT},
        {2048, 512, BM_DSP_WIN_HANN, BM_DSP_PAD_ZERO},
    };
    for (size_t i = 0u; i < sizeof(cola_cases) / sizeof(cola_cases[0]); i++) {
        const uint32_t B = 2u, L = 4099u;
        bm_dsp_stft_desc sd = {B,
                               L,
                               cola_cases[i].n_fft,
                               cola_cases[i].hop,
                               cola_cases[i].n_fft,
                               cola_cases[i].win,
                               cola_cases[i].cpad};
        const uint32_t nf = bm_dsp_stft_num_frames(&sd);
        const uint32_t k_bins = (sd.n_fft >> 1) + 1u;
        float *x = malloc((size_t)B * L * sizeof(float));
        bm_cfloat *spec = calloc((size_t)B * nf * k_bins, sizeof(bm_cfloat));
        float *rec = calloc((size_t)B * L, sizeof(float));
        fill_rand(x, (size_t)B * L, BM_DSP_F32, &rng, 1.0f);
        CHECK(bm_cpu_dsp_stft(&sd, x, spec, 0u) == BM_OK, "cola cpu stft");
        CHECK(bm_cpu_dsp_istft(&sd, spec, rec, 0u) == BM_OK, "cola cpu istft");
        double max_err = 0.0;
        for (size_t t = 0u; t < (size_t)B * L; t++) {
            double e = fabs((double)rec[t] - (double)x[t]);
            if (e > max_err) max_err = e;
        }
        CHECK(max_err < 1e-5, "cpu COLA ||istft(stft(x)) - x||_inf < 1e-5");
        free(x);
        free(spec);
        free(rec);
    }

    // Silent frame eps-floor clamping check
    {
        bm_dsp_stft_desc sd = {1, 512, 256, 128, 256, BM_DSP_WIN_HANN,
                               BM_DSP_PAD_ZERO};
        bm_dsp_logmel_desc md = {sd, 16, 1e-6f, BM_DSP_LOGMEL_LOG10};
        const uint32_t nf = bm_dsp_stft_num_frames(&sd);
        float *x = calloc(512, sizeof(float));
        float *mel = calloc(16u * 129u, sizeof(float));
        float *out = calloc((size_t)nf * 16u, sizeof(float));
        CHECK(bm_cpu_dsp_logmel(&md, x, mel, out, 0u) == BM_OK,
              "silent logmel ok");
        for (size_t k = 0u; k < (size_t)nf * 16u; k++) {
            CHECK(fabsf(out[k] - (-6.0f)) < 1e-5f, "silent log10(1e-6) == -6");
        }
        free(x);
        free(mel);
        free(out);
    }
}

static void test_cpu_xcorr(void)
{
    uint64_t rng = 0x4004ull;
    const struct {
        uint32_t B, L, M;
        int mode; // 0 = cross, 1 = y==NULL, 2 = y==x
        bm_dsp_dtype dt;
    } cases[] = {
        {1, 1, 1, 0, BM_DSP_F32},
        {2, 13, 7, 1, BM_DSP_F32},
        {3, 131, 64, 0, BM_DSP_F32},
        {2, 1021, 128, 2, BM_DSP_F32},
        {2, 1021, 129, 0, BM_DSP_F32},
        {2, 1021, 257, 1, BM_DSP_F32},
        {2, 16384, 513, 0, BM_DSP_F32},
        {2, 513, 64, 0, BM_DSP_F16},
        {2, 1021, 257, 1, BM_DSP_F16},
    };
    const size_t nc = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0u; i < nc; i++) {
        bm_dsp_xcorr_desc d = {cases[i].dt, cases[i].B, cases[i].L, cases[i].M,
                               0u};
        const size_t eb = (d.dtype == BM_DSP_F16) ? 2u : 4u;
        void *x = malloc((size_t)d.batch * d.signal_len * eb);
        void *y = malloc((size_t)d.batch * d.signal_len * eb);
        float *r = calloc((size_t)d.batch * d.max_lag, sizeof(float));
        double *ref = malloc((size_t)d.batch * d.max_lag * sizeof(double));
        fill_rand(x, (size_t)d.batch * d.signal_len, d.dtype, &rng, 1.0f);
        fill_rand(y, (size_t)d.batch * d.signal_len, d.dtype, &rng, 1.0f);

        const void *yp = (cases[i].mode == 0) ? y
                         : ((cases[i].mode == 1) ? NULL : x);
        CHECK(bm_cpu_dsp_xcorr(&d, x, yp, r, 0u) == BM_OK, "cpu xcorr ok");
        ref_xcorr_f64(&d, x, yp, ref, NULL);
        double rel = max_rel_err_f64(r, ref, (size_t)d.batch * d.max_lag,
                                     BM_DSP_F32, NULL);
        CHECK(rel < 1e-4, "cpu xcorr parity");
        free(x);
        free(y);
        free(r);
        free(ref);
    }
}

typedef struct cpu_stress_arg {
    uint64_t seed;
} cpu_stress_arg;

static void *cpu_stress_worker(void *arg)
{
    uint64_t rng = ((cpu_stress_arg *)arg)->seed;
    // Run all 6 CPU DSP ops concurrently across threads
    {
        bm_dsp_fir_desc fd = {BM_DSP_F32, BM_DSP_CONV_CAUSAL, 2, 1024, 97, 0};
        float *x = malloc(2048 * sizeof(float));
        float *h = malloc(97 * sizeof(float));
        float *y = calloc(2048, sizeof(float));
        double *ref = malloc(2048 * sizeof(double));
        fill_rand(x, 2048, BM_DSP_F32, &rng, 1.0f);
        fill_rand(h, 97, BM_DSP_F32, &rng, 0.2f);
        CHECK(bm_cpu_dsp_fir(&fd, x, h, y, 2u) == BM_OK, "tsan cpu fir");
        ref_fir_f64(&fd, x, h, ref, NULL);
        CHECK(max_rel_err_f64(y, ref, 2048, BM_DSP_F32, NULL) < 5e-5,
              "tsan cpu fir parity");
        free(x);
        free(h);
        free(y);
        free(ref);
    }
    {
        bm_dsp_biquad_desc bd = {BM_DSP_F32, 2, 1024, 4, 0};
        float *x = malloc(2048 * sizeof(float));
        float *y = calloc(2048, sizeof(float));
        float c[20];
        double *ref = malloc(2048 * sizeof(double));
        fill_rand(x, 2048, BM_DSP_F32, &rng, 1.0f);
        fill_resonant_biquads(c, 2, 4, 0, 0, 0.99, &rng);
        CHECK(bm_cpu_dsp_biquad(&bd, x, c, NULL, y, NULL, 2u) == BM_OK,
              "tsan cpu biquad");
        ref_biquad_f64(&bd, x, c, NULL, ref, NULL);
        CHECK(max_rel_err_f64(y, ref, 2048, BM_DSP_F32, NULL) < 2e-4,
              "tsan cpu biquad parity");
        free(x);
        free(y);
        free(ref);
    }
    {
        bm_dsp_stft_desc sd = {2, 2048, 256, 64, 256, BM_DSP_WIN_HANN,
                               BM_DSP_PAD_REFLECT};
        bm_dsp_logmel_desc md = {sd, 40, 1e-8f, BM_DSP_LOGMEL_LN};
        const uint32_t nf = bm_dsp_stft_num_frames(&sd);
        float *x = malloc(4096 * sizeof(float));
        float *mel = malloc(40u * 129u * sizeof(float));
        bm_cfloat *sp = calloc((size_t)2u * nf * 129u, sizeof(bm_cfloat));
        float *rec = calloc(4096, sizeof(float));
        float *lm = calloc((size_t)2u * nf * 40u, sizeof(float));
        fill_rand(x, 4096, BM_DSP_F32, &rng, 1.0f);
        fill_rand_pos_f32(mel, 40u * 129u, &rng, 0.25f);
        CHECK(bm_cpu_dsp_stft(&sd, x, sp, 2u) == BM_OK, "tsan cpu stft");
        CHECK(bm_cpu_dsp_istft(&sd, sp, rec, 2u) == BM_OK, "tsan cpu istft");
        CHECK(bm_cpu_dsp_logmel(&md, x, mel, lm, 2u) == BM_OK,
              "tsan cpu logmel");
        double max_e = 0.0;
        for (size_t i = 0u; i < 4096u; i++) {
            double e = fabs((double)rec[i] - (double)x[i]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-5, "tsan cpu cola");
        free(x);
        free(mel);
        free(sp);
        free(rec);
        free(lm);
    }
    {
        bm_dsp_xcorr_desc xd = {BM_DSP_F32, 2, 1024, 192, 0};
        float *x = malloc(2048 * sizeof(float));
        float *r = calloc(384, sizeof(float));
        double *ref = malloc(384 * sizeof(double));
        fill_rand(x, 2048, BM_DSP_F32, &rng, 1.0f);
        CHECK(bm_cpu_dsp_xcorr(&xd, x, NULL, r, 2u) == BM_OK, "tsan cpu xcorr");
        ref_xcorr_f64(&xd, x, NULL, ref, NULL);
        CHECK(max_rel_err_f64(r, ref, 384, BM_DSP_F32, NULL) < 1e-4,
              "tsan cpu xcorr parity");
        free(x);
        free(r);
        free(ref);
    }
    return NULL;
}

static void test_cpu_concurrent(void)
{
    pthread_t th[4];
    cpu_stress_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].seed = 0x5000ull + (uint64_t)i * 97ull;
        pthread_create(&th[i], NULL, cpu_stress_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU, Whole-Machine HETERO, Private Storage, MPSGraph, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, size_t bytes)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:bytes > 16u ? bytes : 16u
                         options:MTLResourceStorageModeShared];
    CHECK(b != nil, "alloc shared MTLBuffer");
    return b;
}

static id<MTLBuffer> make_private_buf(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                      const void *src, size_t bytes)
{
    const size_t n = bytes > 16u ? bytes : 16u;
    id<MTLBuffer> priv =
        [dev newBufferWithLength:n options:MTLResourceStorageModePrivate];
    CHECK(priv != nil, "alloc private MTLBuffer");
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg =
            [dev newBufferWithBytes:src
                             length:bytes
                            options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg
                 sourceOffset:0
                     toBuffer:priv
            destinationOffset:0
                         size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return priv;
}

static void read_private_buf(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg = make_shared_buf(dev, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv
             sourceOffset:0
                 toBuffer:stg
        destinationOffset:0
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static int check_canary(const uint8_t *base, size_t off, size_t body_bytes,
                        size_t tail_bytes)
{
    for (size_t i = 0u; i < off; i++) {
        if (base[i] != 0xA5u) {
            return 0;
        }
    }
    for (size_t i = 0u; i < tail_bytes; i++) {
        if (base[off + body_bytes + i] != 0xA5u) {
            return 0;
        }
    }
    return 1;
}

static void test_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint64_t rng = 0x6006ull;
    bm_gpu_dsp *eng = NULL;
    char msg[256] = {0};
    bm_status cst = bm_gpu_dsp_create((__bridge void *)dev, (__bridge void *)q,
                                      BM_DSP_GPU, &eng, msg, sizeof msg);
    if (cst != BM_OK) {
        fprintf(stderr, "bm_gpu_dsp_create error: %s\n", msg);
    }
    CHECK(cst == BM_OK, "create GPU dsp engine");
    if (eng == NULL) {
        return;
    }

    // 1. FIR across Direct (K<=48), Fused OLS (49..4096), Ultra-Long OLS (K=4097)
    const struct {
        uint32_t B, L, K;
        bm_dsp_conv_mode mode;
        uint32_t flags;
        bm_dsp_dtype dt;
    } fir_cases[] = {
        {2, 65, 1, BM_DSP_CONV_CAUSAL, 0, BM_DSP_F32},
        {2, 257, 15, BM_DSP_CONV_VALID, BM_DSP_FIR_PER_BATCH_FILTER, BM_DSP_F32},
        {2, 1021, 48, BM_DSP_CONV_SAME, 0, BM_DSP_F32},
        {2, 1021, 49, BM_DSP_CONV_CAUSAL, BM_DSP_FIR_PER_BATCH_FILTER,
         BM_DSP_F32},
        {2, 4099, 128, BM_DSP_CONV_VALID, 0, BM_DSP_F32},
        {2, 4099, 256, BM_DSP_CONV_SAME, BM_DSP_FIR_PER_BATCH_FILTER,
         BM_DSP_F32},
        {1, 8197, 1024, BM_DSP_CONV_CAUSAL, 0, BM_DSP_F32},
        {1, 8197, 4096, BM_DSP_CONV_SAME, 0, BM_DSP_F32},
        {1, 8197, 4097, BM_DSP_CONV_CAUSAL, 0, BM_DSP_F32}, // Tier 3 bm_gpu_fft!
        {2, 1021, 31, BM_DSP_CONV_CAUSAL, 0, BM_DSP_F16},
        {2, 4099, 129, BM_DSP_CONV_SAME, BM_DSP_FIR_PER_BATCH_FILTER,
         BM_DSP_F16},
        {1, 8197, 4097, BM_DSP_CONV_VALID, 0, BM_DSP_F16},
    };
    for (size_t i = 0u; i < sizeof(fir_cases) / sizeof(fir_cases[0]); i++) {
        bm_dsp_fir_desc d = {fir_cases[i].dt,   fir_cases[i].mode,
                             fir_cases[i].B,    fir_cases[i].L,
                             fir_cases[i].K,    fir_cases[i].flags};
        const uint32_t out_len = bm_dsp_fir_out_len(&d);
        const size_t eb = (d.dtype == BM_DSP_F16) ? 2u : 4u;
        const size_t h_cnt =
            (d.flags & BM_DSP_FIR_PER_BATCH_FILTER) ? d.batch : 1u;
        id<MTLBuffer> xb = make_shared_buf(dev, (size_t)d.batch * d.signal_len * eb);
        id<MTLBuffer> hb = make_shared_buf(dev, h_cnt * d.filter_len * eb);
        id<MTLBuffer> yb = make_shared_buf(dev, (size_t)d.batch * out_len * eb);
        fill_rand(xb.contents, (size_t)d.batch * d.signal_len, d.dtype, &rng,
                  1.0f);
        fill_rand(hb.contents, h_cnt * d.filter_len, d.dtype, &rng, 0.25f);
        memset(yb.contents, 0, (size_t)d.batch * out_len * eb);

        double gns = 0.0;
        CHECK(bm_gpu_dsp_fir(eng, &d, (__bridge void *)xb, (__bridge void *)hb,
                             (__bridge void *)yb, &gns) == BM_OK,
              "gpu fir ok");
        CHECK(gns > 0.0, "gpu fir gpu_ns_out > 0");

        double *ref = malloc((size_t)d.batch * out_len * sizeof(double));
        ref_fir_f64(&d, xb.contents, hb.contents, ref, NULL);
        double rel = max_rel_err_f64(yb.contents, ref,
                                     (size_t)d.batch * out_len, d.dtype, NULL);
        const double tol = (d.dtype == BM_DSP_F16) ? 3e-3 : 5e-5;
        CHECK(rel < tol, "gpu fir parity");
        free(ref);
    }

    // GPU FP16 canceling-sum trap (direct & OLS)
    for (int t = 0; t < 2; t++) {
        const uint32_t K = (t == 0) ? 33u : 65u;
        const uint32_t L = 256u;
        bm_dsp_fir_desc d = {BM_DSP_F16, BM_DSP_CONV_VALID, 1u, L, K, 0u};
        const uint32_t out_len = bm_dsp_fir_out_len(&d);
        id<MTLBuffer> xb = make_shared_buf(dev, L * 2u);
        id<MTLBuffer> hb = make_shared_buf(dev, K * 2u);
        id<MTLBuffer> yb = make_shared_buf(dev, out_len * 2u);
        uint16_t *xp = (uint16_t *)xb.contents, *hp = (uint16_t *)hb.contents;
        for (uint32_t i = 0u; i < L; i++) xp[i] = f32_to_f16(64.0f);
        for (uint32_t k = 0u; k < K - 1u; k++)
            hp[k] = f32_to_f16((k & 1u) ? -64.0f : 64.0f);
        hp[K - 1u] = f32_to_f16(0.015625f);
        CHECK(bm_gpu_dsp_fir(eng, &d, (__bridge void *)xb, (__bridge void *)hb,
                             (__bridge void *)yb, NULL) == BM_OK,
              "gpu fp16 trap fir ok");
        const uint16_t *yp = (const uint16_t *)yb.contents;
        for (uint32_t i = 0u; i < out_len; i++) {
            CHECK(fabsf(f16_to_f32(yp[i]) - 1.0f) < 5e-2f,
                  "gpu fp16 canceling-sum strict f32 acc");
        }
    }

    // 2. Biquad GPU parity (S=1..16, odd lengths, Q=10 r=0.995 distinct & identical, FP16)
    const struct {
        uint32_t B, L, S;
        uint32_t flags;
        int identical;
        bm_dsp_dtype dt;
    } bq_cases[] = {
        {1, 1, 1, 0, 0, BM_DSP_F32},
        {2, 63, 2, BM_DSP_BIQUAD_PER_BATCH_COEFFS, 0, BM_DSP_F32},
        {2, 64, 3, 0, 0, BM_DSP_F32},
        {2, 65, 4, 0, 0, BM_DSP_F32},
        {2, 513, 5, BM_DSP_BIQUAD_PER_BATCH_COEFFS, 0, BM_DSP_F32},
        {2, 8197, 8, 0, 0, BM_DSP_F32},
        {2, 16384, 16, BM_DSP_BIQUAD_PER_BATCH_COEFFS, 0, BM_DSP_F32},
        {2, 8192, 4, 0, 1, BM_DSP_F32}, // identical Q=10 r=0.995 resonant
        {2, 8192, 8, 0, 1, BM_DSP_F32}, // 8 identical resonant
        {2, 1021, 6, 0, 0, BM_DSP_F16},
    };
    for (size_t i = 0u; i < sizeof(bq_cases) / sizeof(bq_cases[0]); i++) {
        bm_dsp_biquad_desc d = {bq_cases[i].dt, bq_cases[i].B, bq_cases[i].L,
                                bq_cases[i].S, bq_cases[i].flags};
        const size_t eb = (d.dtype == BM_DSP_F16) ? 2u : 4u;
        const size_t c_cnt =
            (d.flags & BM_DSP_BIQUAD_PER_BATCH_COEFFS) ? d.batch : 1u;
        id<MTLBuffer> xb = make_shared_buf(dev, (size_t)d.batch * d.signal_len * eb);
        id<MTLBuffer> cb = make_shared_buf(dev, c_cnt * d.sections * 5u * 4u);
        id<MTLBuffer> sib =
            make_shared_buf(dev, (size_t)d.batch * d.sections * 2u * 4u);
        id<MTLBuffer> yb = make_shared_buf(dev, (size_t)d.batch * d.signal_len * eb);
        id<MTLBuffer> sob =
            make_shared_buf(dev, (size_t)d.batch * d.sections * 2u * 4u);

        fill_rand(xb.contents, (size_t)d.batch * d.signal_len, d.dtype, &rng,
                  1.0f);
        fill_resonant_biquads((float *)cb.contents, d.batch, d.sections,
                              (d.flags & BM_DSP_BIQUAD_PER_BATCH_COEFFS) != 0u,
                              bq_cases[i].identical, 0.995, &rng);
        fill_rand(sib.contents, (size_t)d.batch * d.sections * 2u, BM_DSP_F32,
                  &rng, 0.1f);

        CHECK(bm_gpu_dsp_biquad(eng, &d, (__bridge void *)xb,
                                (__bridge void *)cb, (__bridge void *)sib,
                                (__bridge void *)yb, (__bridge void *)sob,
                                NULL) == BM_OK,
              "gpu biquad ok");

        double *yref = malloc((size_t)d.batch * d.signal_len * sizeof(double));
        double *sref =
            malloc((size_t)d.batch * d.sections * 2u * sizeof(double));
        ref_biquad_f64(&d, xb.contents, (const float *)cb.contents,
                       (const float *)sib.contents, yref, sref);
        double rel = max_rel_err_f64(yb.contents, yref,
                                     (size_t)d.batch * d.signal_len, d.dtype,
                                     NULL);
        double srel = max_rel_err_f64(
            sob.contents, sref, (size_t)d.batch * d.sections * 2u, BM_DSP_F32,
            NULL);
        const double tol = (d.dtype == BM_DSP_F16) ? 1e-2 : 5e-4;
        CHECK(rel < tol, "gpu biquad y parity");
        CHECK(srel < 5e-4, "gpu biquad state_out parity");
        free(yref);
        free(sref);
    }

    // GPU streaming state-chaining (both disjoint and in-place state_out == state_in)
    for (int inplace = 0; inplace < 2; inplace++) {
        const uint32_t B = 2u, L1 = 4111u, L2 = 4231u, L = L1 + L2, S = 6u;
        bm_dsp_biquad_desc dfull = {BM_DSP_F32, B, L, S, 0};
        bm_dsp_biquad_desc d1 = {BM_DSP_F32, B, L1, S, 0};
        bm_dsp_biquad_desc d2 = {BM_DSP_F32, B, L2, S, 0};
        id<MTLBuffer> xb = make_shared_buf(dev, (size_t)B * L * 4u);
        id<MTLBuffer> x1 = make_shared_buf(dev, (size_t)B * L1 * 4u);
        id<MTLBuffer> x2 = make_shared_buf(dev, (size_t)B * L2 * 4u);
        id<MTLBuffer> cb = make_shared_buf(dev, S * 5u * 4u);
        id<MTLBuffer> yf = make_shared_buf(dev, (size_t)B * L * 4u);
        id<MTLBuffer> y1 = make_shared_buf(dev, (size_t)B * L1 * 4u);
        id<MTLBuffer> y2 = make_shared_buf(dev, (size_t)B * L2 * 4u);
        id<MTLBuffer> sf = make_shared_buf(dev, (size_t)B * S * 2u * 4u);
        id<MTLBuffer> s1 = make_shared_buf(dev, (size_t)B * S * 2u * 4u);
        id<MTLBuffer> s2 = make_shared_buf(dev, (size_t)B * S * 2u * 4u);

        fill_rand(xb.contents, (size_t)B * L, BM_DSP_F32, &rng, 1.0f);
        fill_resonant_biquads((float *)cb.contents, B, S, 0, 0, 0.995, &rng);
        for (uint32_t b = 0u; b < B; b++) {
            memcpy((float *)x1.contents + (size_t)b * L1,
                   (const float *)xb.contents + (size_t)b * L, L1 * 4u);
            memcpy((float *)x2.contents + (size_t)b * L2,
                   (const float *)xb.contents + (size_t)b * L + L1, L2 * 4u);
        }
        CHECK(bm_gpu_dsp_biquad(eng, &dfull, (__bridge void *)xb,
                                (__bridge void *)cb, NULL, (__bridge void *)yf,
                                (__bridge void *)sf, NULL) == BM_OK,
              "gpu stream full");
        CHECK(bm_gpu_dsp_biquad(eng, &d1, (__bridge void *)x1,
                                (__bridge void *)cb, NULL, (__bridge void *)y1,
                                (__bridge void *)s1, NULL) == BM_OK,
              "gpu stream p1");
        id<MTLBuffer> so = inplace ? s1 : s2;
        CHECK(bm_gpu_dsp_biquad(eng, &d2, (__bridge void *)x2,
                                (__bridge void *)cb, (__bridge void *)s1,
                                (__bridge void *)y2, (__bridge void *)so,
                                NULL) == BM_OK,
              "gpu stream p2");
        double max_y = 0.0, max_s = 0.0, max_ym = 1.0, max_sm = 1.0;
        const float *yfp = (const float *)yf.contents;
        const float *y1p = (const float *)y1.contents;
        const float *y2p = (const float *)y2.contents;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t t = 0u; t < L1; t++) {
                double rf = (double)yfp[(size_t)b * L + t];
                double e = fabs((double)y1p[(size_t)b * L1 + t] - rf);
                if (e > max_y) max_y = e;
                if (fabs(rf) > max_ym) max_ym = fabs(rf);
            }
            for (uint32_t t = 0u; t < L2; t++) {
                double rf = (double)yfp[(size_t)b * L + L1 + t];
                double e = fabs((double)y2p[(size_t)b * L2 + t] - rf);
                if (e > max_y) max_y = e;
                if (fabs(rf) > max_ym) max_ym = fabs(rf);
            }
        }
        const float *sfp = (const float *)sf.contents;
        const float *sop = (const float *)so.contents;
        for (size_t i = 0u; i < (size_t)B * S * 2u; i++) {
            double rf = (double)sfp[i];
            double e = fabs((double)sop[i] - rf);
            if (e > max_s) max_s = e;
            if (fabs(rf) > max_sm) max_sm = fabs(rf);
        }
        CHECK(max_y / max_ym < 5e-5 && max_s / max_sm < 5e-5,
              "gpu biquad streaming state-chaining exact");
    }

    // 3. STFT, ISTFT (COLA), & Log-Mel across all 7 n_fft sizes + 32x64 & 64x64 tiers
    const uint32_t nffts[7] = {64, 128, 256, 512, 1024, 2048, 4096};
    for (size_t i = 0u; i < 7u; i++) {
        const uint32_t n_fft = nffts[i];
        const uint32_t B = (n_fft == 512u) ? 1u : 2u; // odd frame count on 512!
        const uint32_t hop = n_fft / 4u;
        const uint32_t L = n_fft * 3u + 13u;
        const uint32_t wl = (n_fft == 512u) ? 400u : n_fft;
        bm_dsp_stft_desc sd = {B,
                               L,
                               n_fft,
                               hop,
                               wl,
                               (bm_dsp_window)(i % 3u),
                               (uint32_t)(i % 3u)};
        const uint32_t nf = bm_dsp_stft_num_frames(&sd);
        const uint32_t k_bins = (n_fft >> 1) + 1u;
        const size_t spec_n = (size_t)B * nf * k_bins;

        id<MTLBuffer> xb = make_shared_buf(dev, (size_t)B * L * 4u);
        id<MTLBuffer> spb = make_shared_buf(dev, spec_n * sizeof(bm_cfloat));
        fill_rand(xb.contents, (size_t)B * L, BM_DSP_F32, &rng, 1.0f);

        CHECK(bm_gpu_dsp_stft(eng, &sd, (__bridge void *)xb,
                              (__bridge void *)spb, NULL) == BM_OK,
              "gpu stft ok");
        double *rre = malloc(spec_n * sizeof(double));
        double *rim = malloc(spec_n * sizeof(double));
        ref_stft_f64(&sd, (const float *)xb.contents, rre, rim);
        const bm_cfloat *got = (const bm_cfloat *)spb.contents;
        double max_e = 0.0, max_r = 0.0;
        for (size_t k = 0u; k < spec_n; k++) {
            double er = fabs((double)got[k].re - rre[k]);
            double ei = fabs((double)got[k].im - rim[k]);
            double e = er > ei ? er : ei;
            if (e > max_e) max_e = e;
            double ar = fabs(rre[k]) + fabs(rim[k]);
            if (ar > max_r) max_r = ar;
        }
        CHECK(max_e / (max_r > 1.0 ? max_r : 1.0) < 2e-5, "gpu stft parity");

        // GPU Log-Mel (LN & LOG10)
        const uint32_t n_mels = (i % 2u == 0u) ? 80u : 128u;
        bm_dsp_logmel_desc md = {
            sd, n_mels, 1e-10f,
            (i % 2u == 0u) ? BM_DSP_LOGMEL_LN : BM_DSP_LOGMEL_LOG10};
        id<MTLBuffer> mb = make_shared_buf(dev, (size_t)n_mels * k_bins * 4u);
        id<MTLBuffer> lob = make_shared_buf(dev, (size_t)B * nf * n_mels * 4u);
        fill_rand_pos_f32((float *)mb.contents, (size_t)n_mels * k_bins, &rng,
                          0.25f);
        CHECK(bm_gpu_dsp_logmel(eng, &md, (__bridge void *)xb,
                                (__bridge void *)mb, (__bridge void *)lob,
                                NULL) == BM_OK,
              "gpu logmel ok");
        double *lref = malloc((size_t)B * nf * n_mels * sizeof(double));
        ref_logmel_f64(&md, (const float *)xb.contents,
                       (const float *)mb.contents, lref);
        CHECK(max_rel_err_f64(lob.contents, lref, (size_t)B * nf * n_mels,
                              BM_DSP_F32, NULL) < 5e-5,
              "gpu logmel parity");
        free(rre);
        free(rim);
        free(lref);
    }

    // GPU Log-Mel 64x64 + multi-chunk SLC path (f_count > 12 MiB power spectrum)
    {
        bm_dsp_stft_desc sd = {4, 480000, 512, 160, 400, BM_DSP_WIN_HANN,
                               BM_DSP_PAD_REFLECT};
        bm_dsp_logmel_desc md = {sd, 128, 1e-10f, BM_DSP_LOGMEL_LN};
        const uint32_t nf = bm_dsp_stft_num_frames(&sd); // 3001 -> 12004 frames > 11520 chunk!
        id<MTLBuffer> xb = make_shared_buf(dev, (size_t)4u * 480000u * 4u);
        id<MTLBuffer> mb = make_shared_buf(dev, (size_t)128u * 257u * 4u);
        id<MTLBuffer> gob = make_shared_buf(dev, (size_t)4u * nf * 128u * 4u);
        float *cob = calloc((size_t)4u * nf * 128u, sizeof(float));
        fill_rand(xb.contents, (size_t)4u * 480000u, BM_DSP_F32, &rng, 1.0f);
        fill_rand_pos_f32((float *)mb.contents, 128u * 257u, &rng, 0.1f);
        CHECK(bm_gpu_dsp_logmel(eng, &md, (__bridge void *)xb,
                                (__bridge void *)mb, (__bridge void *)gob,
                                NULL) == BM_OK,
              "gpu logmel multi-chunk ok");
        CHECK(bm_cpu_dsp_logmel(&md, (const float *)xb.contents,
                                (const float *)mb.contents, cob, 0u) == BM_OK,
              "cpu logmel multi-chunk ref");
        const float *gp = (const float *)gob.contents;
        double max_e = 0.0, max_v = 1.0;
        for (size_t k = 0u; k < (size_t)4u * nf * 128u; k++) {
            double e = fabs((double)gp[k] - (double)cob[k]);
            if (e > max_e) max_e = e;
            double av = fabs((double)cob[k]);
            if (av > max_v) max_v = av;
        }
        CHECK(max_e / max_v < 5e-5, "gpu logmel 64x64 multi-chunk parity");
        free(cob);
    }

    // GPU COLA invertibility: ||istft(stft(x)) - x||_inf < 1e-5
    {
        bm_dsp_stft_desc sd = {2, 4099, 512, 128, 512, BM_DSP_WIN_HANN,
                               BM_DSP_PAD_REFLECT};
        const uint32_t nf = bm_dsp_stft_num_frames(&sd);
        id<MTLBuffer> xb = make_shared_buf(dev, (size_t)2u * 4099u * 4u);
        id<MTLBuffer> spb =
            make_shared_buf(dev, (size_t)2u * nf * 257u * sizeof(bm_cfloat));
        id<MTLBuffer> rb = make_shared_buf(dev, (size_t)2u * 4099u * 4u);
        fill_rand(xb.contents, 2u * 4099u, BM_DSP_F32, &rng, 1.0f);
        CHECK(bm_gpu_dsp_stft(eng, &sd, (__bridge void *)xb,
                              (__bridge void *)spb, NULL) == BM_OK,
              "gpu cola stft");
        CHECK(bm_gpu_dsp_istft(eng, &sd, (__bridge void *)spb,
                               (__bridge void *)rb, NULL) == BM_OK,
              "gpu cola istft");
        const float *xp = (const float *)xb.contents;
        const float *rp = (const float *)rb.contents;
        double max_e = 0.0;
        for (size_t i = 0u; i < 2u * 4099u; i++) {
            double e = fabs((double)rp[i] - (double)xp[i]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-5, "gpu COLA ||istft(stft(x)) - x||_inf < 1e-5");
    }

    // 4. XCorr GPU parity: direct (<=128), single-FFT, blocked-FFT (n_blocks > 1), FP16
    const struct {
        uint32_t B, L, M;
        int mode; // 0=cross, 1=NULL, 2=y==x
        bm_dsp_dtype dt;
    } xc_cases[] = {
        {2, 65, 17, 0, BM_DSP_F32},
        {2, 2048, 128, 1, BM_DSP_F32},
        {2, 1021, 257, 0, BM_DSP_F32},
        {2, 1021, 257, 2, BM_DSP_F32},
        {2, 513, 64, 0, BM_DSP_F16},
        {2, 1021, 257, 1, BM_DSP_F16},
    };
    for (size_t i = 0u; i < sizeof(xc_cases) / sizeof(xc_cases[0]); i++) {
        bm_dsp_xcorr_desc d = {xc_cases[i].dt, xc_cases[i].B, xc_cases[i].L,
                               xc_cases[i].M, 0u};
        const size_t eb = (d.dtype == BM_DSP_F16) ? 2u : 4u;
        id<MTLBuffer> xb = make_shared_buf(dev, (size_t)d.batch * d.signal_len * eb);
        id<MTLBuffer> yb = make_shared_buf(dev, (size_t)d.batch * d.signal_len * eb);
        id<MTLBuffer> rb = make_shared_buf(dev, (size_t)d.batch * d.max_lag * 4u);
        fill_rand(xb.contents, (size_t)d.batch * d.signal_len, d.dtype, &rng,
                  1.0f);
        fill_rand(yb.contents, (size_t)d.batch * d.signal_len, d.dtype, &rng,
                  1.0f);
        void *yarg = (xc_cases[i].mode == 0)
                         ? (__bridge void *)yb
                         : ((xc_cases[i].mode == 1) ? NULL
                                                    : (__bridge void *)xb);
        CHECK(bm_gpu_dsp_xcorr(eng, &d, (__bridge void *)xb, yarg,
                               (__bridge void *)rb, NULL) == BM_OK,
              "gpu xcorr ok");
        double *ref = malloc((size_t)d.batch * d.max_lag * sizeof(double));
        ref_xcorr_f64(&d, xb.contents,
                      (xc_cases[i].mode == 0)
                          ? yb.contents
                          : ((xc_cases[i].mode == 1) ? NULL : xb.contents),
                      ref, NULL);
        CHECK(max_rel_err_f64(rb.contents, ref, (size_t)d.batch * d.max_lag,
                              BM_DSP_F32, NULL) < 1e-4,
              "gpu xcorr parity");
        free(ref);
    }

    // GPU blocked-FFT xcorr (B=5, L=262144, max_lag=513 -> full_len > 262144 -> n_blocks > 1!)
    {
        bm_dsp_xcorr_desc d = {BM_DSP_F32, 5u, 262144u, 513u, 0u};
        id<MTLBuffer> xb = make_shared_buf(dev, (size_t)5u * 262144u * 4u);
        id<MTLBuffer> yb = make_shared_buf(dev, (size_t)5u * 262144u * 4u);
        id<MTLBuffer> rb = make_shared_buf(dev, (size_t)5u * 513u * 4u);
        float *cref = calloc((size_t)5u * 513u, sizeof(float));
        fill_rand(xb.contents, (size_t)5u * 262144u, BM_DSP_F32, &rng, 0.5f);
        fill_rand(yb.contents, (size_t)5u * 262144u, BM_DSP_F32, &rng, 0.5f);
        CHECK(bm_gpu_dsp_xcorr(eng, &d, (__bridge void *)xb,
                               (__bridge void *)yb, (__bridge void *)rb,
                               NULL) == BM_OK,
              "gpu blocked-fft xcorr ok");
        CHECK(bm_cpu_dsp_xcorr(&d, xb.contents, yb.contents, cref, 0u) == BM_OK,
              "cpu blocked-fft xcorr ref");
        const float *gp = (const float *)rb.contents;
        double max_e = 0.0, max_v = 1.0;
        for (size_t i = 0u; i < 5u * 513u; i++) {
            double e = fabs((double)gp[i] - (double)cref[i]);
            if (e > max_e) max_e = e;
            double av = fabs((double)cref[i]);
            if (av > max_v) max_v = av;
        }
        CHECK(max_e / max_v < 2e-4, "gpu blocked-fft xcorr parity");
        free(cref);
    }

    bm_gpu_dsp_free(eng);
}

static void test_gpu_offsets_and_chaining(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    uint64_t rng = 0x7007ull;
    bm_gpu_dsp *eng = NULL;
    CHECK(bm_gpu_dsp_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DSP_GPU, &eng, NULL, 0u) == BM_OK,
          "create offset eng");
    if (eng == NULL) {
        return;
    }

    // 1. Non-zero {4, 16, 64}-byte offsets with 0xA5 guard canaries on all 6 _encode ops
    const size_t offs[3] = {4u, 16u, 64u};
    const size_t tail = 64u;
    for (size_t oi = 0u; oi < 3u; oi++) {
        const size_t off = offs[oi];

        // FIR encode
        {
            bm_dsp_fir_desc fd = {BM_DSP_F32, BM_DSP_CONV_SAME, 2, 513, 65, 0};
            const size_t xbytes = 2u * 513u * 4u, hbytes = 65u * 4u,
                         ybytes = 2u * 513u * 4u;
            id<MTLBuffer> xb = make_shared_buf(dev, off + xbytes + tail);
            id<MTLBuffer> hb = make_shared_buf(dev, off + hbytes + tail);
            id<MTLBuffer> yb = make_shared_buf(dev, off + ybytes + tail);
            memset(xb.contents, 0xA5, xb.length);
            memset(hb.contents, 0xA5, hb.length);
            memset(yb.contents, 0xA5, yb.length);
            fill_rand((uint8_t *)xb.contents + off, 2u * 513u, BM_DSP_F32, &rng,
                      1.0f);
            fill_rand((uint8_t *)hb.contents + off, 65u, BM_DSP_F32, &rng, 0.2f);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_dsp_fir_encode(eng, (__bridge void *)cb, &fd,
                                        (__bridge void *)xb, off,
                                        (__bridge void *)hb, off,
                                        (__bridge void *)yb, off) == BM_OK,
                  "fir_encode offset ok");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(check_canary((const uint8_t *)yb.contents, off, ybytes, tail),
                  "fir_encode 0xA5 canary intact");
            double *ref = malloc(2u * 513u * sizeof(double));
            ref_fir_f64(&fd, (uint8_t *)xb.contents + off,
                        (uint8_t *)hb.contents + off, ref, NULL);
            CHECK(max_rel_err_f64((uint8_t *)yb.contents + off, ref, 2u * 513u,
                                  BM_DSP_F32, NULL) < 5e-5,
                  "fir_encode offset parity");
            free(ref);
        }

        // Biquad encode (with in-place state_out == state_in)
        {
            bm_dsp_biquad_desc bd = {BM_DSP_F32, 2, 513, 4, 0};
            const size_t xbytes = 2u * 513u * 4u, cbytes = 4u * 5u * 4u,
                         sbytes = 2u * 4u * 2u * 4u;
            id<MTLBuffer> xb = make_shared_buf(dev, off + xbytes + tail);
            id<MTLBuffer> cbuf = make_shared_buf(dev, off + cbytes + tail);
            id<MTLBuffer> sb = make_shared_buf(dev, off + sbytes + tail);
            id<MTLBuffer> yb = make_shared_buf(dev, off + xbytes + tail);
            memset(xb.contents, 0xA5, xb.length);
            memset(cbuf.contents, 0xA5, cbuf.length);
            memset(sb.contents, 0xA5, sb.length);
            memset(yb.contents, 0xA5, yb.length);
            fill_rand((uint8_t *)xb.contents + off, 2u * 513u, BM_DSP_F32, &rng,
                      1.0f);
            fill_resonant_biquads((float *)((uint8_t *)cbuf.contents + off), 2,
                                  4, 0, 0, 0.99, &rng);
            fill_rand((uint8_t *)sb.contents + off, 16u, BM_DSP_F32, &rng, 0.1f);
            float saved_in[16];
            memcpy(saved_in, (uint8_t *)sb.contents + off, sbytes);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_dsp_biquad_encode(
                      eng, (__bridge void *)cb, &bd, (__bridge void *)xb, off,
                      (__bridge void *)cbuf, off, (__bridge void *)sb, off,
                      (__bridge void *)yb, off, (__bridge void *)sb, off) ==
                      BM_OK,
                  "biquad_encode offset ok");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(check_canary((const uint8_t *)yb.contents, off, xbytes, tail),
                  "biquad_encode y 0xA5 canary intact");
            CHECK(check_canary((const uint8_t *)sb.contents, off, sbytes, tail),
                  "biquad_encode state 0xA5 canary intact");
            double *yref = malloc(2u * 513u * sizeof(double));
            double *sref = malloc(16u * sizeof(double));
            ref_biquad_f64(&bd, (uint8_t *)xb.contents + off,
                           (const float *)((uint8_t *)cbuf.contents + off),
                           saved_in, yref, sref);
            CHECK(max_rel_err_f64((uint8_t *)yb.contents + off, yref, 2u * 513u,
                                  BM_DSP_F32, NULL) < 2e-4,
                  "biquad_encode offset y parity");
            CHECK(max_rel_err_f64((uint8_t *)sb.contents + off, sref, 16u,
                                  BM_DSP_F32, NULL) < 2e-4,
                  "biquad_encode offset state parity");
            free(yref);
            free(sref);
        }

        // STFT, ISTFT, Log-Mel, XCorr offsets + canaries
        {
            bm_dsp_stft_desc sd = {1, 1024, 256, 64, 256, BM_DSP_WIN_HANN,
                                   BM_DSP_PAD_REFLECT};
            bm_dsp_logmel_desc md = {sd, 32, 1e-10f, BM_DSP_LOGMEL_LN};
            bm_dsp_xcorr_desc xd = {BM_DSP_F32, 1, 1024, 192, 0};
            const uint32_t nf = bm_dsp_stft_num_frames(&sd);
            const size_t xbytes = 1024u * 4u;
            const size_t spbytes = (size_t)nf * 129u * sizeof(bm_cfloat);
            const size_t mbytes = 32u * 129u * 4u;
            const size_t lbytes = (size_t)nf * 32u * 4u;
            const size_t rbytes = 192u * 4u;

            id<MTLBuffer> xb = make_shared_buf(dev, off + xbytes + tail);
            id<MTLBuffer> spb = make_shared_buf(dev, off + spbytes + tail);
            id<MTLBuffer> recb = make_shared_buf(dev, off + xbytes + tail);
            id<MTLBuffer> mb = make_shared_buf(dev, off + mbytes + tail);
            id<MTLBuffer> lb = make_shared_buf(dev, off + lbytes + tail);
            id<MTLBuffer> rb = make_shared_buf(dev, off + rbytes + tail);
            memset(xb.contents, 0xA5, xb.length);
            memset(spb.contents, 0xA5, spb.length);
            memset(recb.contents, 0xA5, recb.length);
            memset(mb.contents, 0xA5, mb.length);
            memset(lb.contents, 0xA5, lb.length);
            memset(rb.contents, 0xA5, rb.length);
            fill_rand((uint8_t *)xb.contents + off, 1024u, BM_DSP_F32, &rng,
                      1.0f);
            fill_rand_pos_f32((float *)((uint8_t *)mb.contents + off),
                              32u * 129u, &rng, 0.25f);

            // Single-CB chained encode!
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_dsp_stft_encode(eng, (__bridge void *)cb, &sd,
                                         (__bridge void *)xb, off,
                                         (__bridge void *)spb, off) == BM_OK,
                  "stft_encode off");
            CHECK(bm_gpu_dsp_istft_encode(eng, (__bridge void *)cb, &sd,
                                          (__bridge void *)spb, off,
                                          (__bridge void *)recb, off) == BM_OK,
                  "istft_encode off");
            CHECK(bm_gpu_dsp_logmel_encode(
                      eng, (__bridge void *)cb, &md, (__bridge void *)xb, off,
                      (__bridge void *)mb, off, (__bridge void *)lb, off) ==
                      BM_OK,
                  "logmel_encode off");
            CHECK(bm_gpu_dsp_xcorr_encode(eng, (__bridge void *)cb, &xd,
                                          (__bridge void *)xb, off, NULL, 0u,
                                          (__bridge void *)rb, off) == BM_OK,
                  "xcorr_encode off");
            [cb commit];
            [cb waitUntilCompleted];

            CHECK(check_canary((const uint8_t *)spb.contents, off, spbytes,
                               tail),
                  "stft canary");
            CHECK(check_canary((const uint8_t *)recb.contents, off, xbytes,
                               tail),
                  "istft canary");
            CHECK(check_canary((const uint8_t *)lb.contents, off, lbytes, tail),
                  "logmel canary");
            CHECK(check_canary((const uint8_t *)rb.contents, off, rbytes, tail),
                  "xcorr canary");

            const float *xp = (const float *)((uint8_t *)xb.contents + off);
            const float *rp = (const float *)((uint8_t *)recb.contents + off);
            double max_cola = 0.0;
            for (uint32_t t = 0u; t < 1024u; t++) {
                double e = fabs((double)rp[t] - (double)xp[t]);
                if (e > max_cola) max_cola = e;
            }
            CHECK(max_cola < 1e-5, "chained single-CB stft->istft COLA");
        }
    }

    // 2. Full 4-op single-CB composable chain: FIR -> Biquad -> STFT -> ISTFT
    {
        const uint32_t B = 2u, L = 1024u, K = 65u, S = 4u;
        bm_dsp_fir_desc fd = {BM_DSP_F32, BM_DSP_CONV_CAUSAL, B, L, K, 0};
        bm_dsp_biquad_desc bd = {BM_DSP_F32, B, L, S, 0};
        bm_dsp_stft_desc sd = {B, L, 256, 64, 256, BM_DSP_WIN_HANN,
                               BM_DSP_PAD_REFLECT};
        const uint32_t nf = bm_dsp_stft_num_frames(&sd);

        id<MTLBuffer> xb = make_shared_buf(dev, (size_t)B * L * 4u);
        id<MTLBuffer> hb = make_shared_buf(dev, K * 4u);
        id<MTLBuffer> cb_c = make_shared_buf(dev, S * 5u * 4u);
        id<MTLBuffer> y_fir = make_shared_buf(dev, (size_t)B * L * 4u);
        id<MTLBuffer> y_bq = make_shared_buf(dev, (size_t)B * L * 4u);
        id<MTLBuffer> sp =
            make_shared_buf(dev, (size_t)B * nf * 129u * sizeof(bm_cfloat));
        id<MTLBuffer> y_out = make_shared_buf(dev, (size_t)B * L * 4u);

        fill_rand(xb.contents, (size_t)B * L, BM_DSP_F32, &rng, 1.0f);
        fill_rand(hb.contents, K, BM_DSP_F32, &rng, 0.2f);
        fill_resonant_biquads((float *)cb_c.contents, B, S, 0, 0, 0.99, &rng);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_dsp_fir_encode(eng, (__bridge void *)cb, &fd,
                                    (__bridge void *)xb, 0, (__bridge void *)hb,
                                    0, (__bridge void *)y_fir, 0) == BM_OK,
              "chain1 fir");
        CHECK(bm_gpu_dsp_biquad_encode(eng, (__bridge void *)cb, &bd,
                                       (__bridge void *)y_fir, 0,
                                       (__bridge void *)cb_c, 0, NULL, 0,
                                       (__bridge void *)y_bq, 0, NULL, 0) ==
                  BM_OK,
              "chain1 biquad");
        CHECK(bm_gpu_dsp_stft_encode(eng, (__bridge void *)cb, &sd,
                                     (__bridge void *)y_bq, 0,
                                     (__bridge void *)sp, 0) == BM_OK,
              "chain1 stft");
        CHECK(bm_gpu_dsp_istft_encode(eng, (__bridge void *)cb, &sd,
                                      (__bridge void *)sp, 0,
                                      (__bridge void *)y_out, 0) == BM_OK,
              "chain1 istft");
        [cb commit];
        [cb waitUntilCompleted];

        // Pure-double reference of FIR -> Biquad (ISTFT(STFT(.)) is identity!)
        double *r_fir = malloc((size_t)B * L * sizeof(double));
        float *r_fir_f32 = malloc((size_t)B * L * sizeof(float));
        double *r_bq = malloc((size_t)B * L * sizeof(double));
        ref_fir_f64(&fd, xb.contents, hb.contents, r_fir, NULL);
        for (size_t i = 0u; i < (size_t)B * L; i++) {
            r_fir_f32[i] = (float)r_fir[i];
        }
        ref_biquad_f64(&bd, r_fir_f32, (const float *)cb_c.contents, NULL, r_bq,
                       NULL);
        CHECK(max_rel_err_f64(y_out.contents, r_bq, (size_t)B * L, BM_DSP_F32,
                              NULL) < 2e-4,
              "single-CB FIR->Biquad->STFT->ISTFT parity");
        free(r_fir);
        free(r_fir_f32);
        free(r_bq);
    }

    bm_gpu_dsp_free(eng);
}

static void test_gpu_private_storage(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint64_t rng = 0x8008ull;
    bm_gpu_dsp *eng_gpu = NULL, *eng_auto = NULL, *eng_cpu = NULL,
               *eng_het = NULL;
    CHECK(bm_gpu_dsp_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DSP_GPU, &eng_gpu, NULL, 0u) == BM_OK,
          "priv gpu eng");
    CHECK(bm_gpu_dsp_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DSP_AUTO, &eng_auto, NULL, 0u) == BM_OK,
          "priv auto eng");
    CHECK(bm_gpu_dsp_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DSP_CPU, &eng_cpu, NULL, 0u) == BM_OK,
          "priv cpu eng");
    CHECK(bm_gpu_dsp_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DSP_HETERO, &eng_het, NULL, 0u) == BM_OK,
          "priv hetero eng");

    // 1. FIR: test all 3 slots (x, h, y) private
    {
        bm_dsp_fir_desc fd = {BM_DSP_F32, BM_DSP_CONV_CAUSAL, 2, 256, 65, 0};
        id<MTLBuffer> sx = make_shared_buf(dev, 512u * 4u);
        id<MTLBuffer> sh = make_shared_buf(dev, 65u * 4u);
        id<MTLBuffer> sy = make_shared_buf(dev, 512u * 4u);
        fill_rand(sx.contents, 512u, BM_DSP_F32, &rng, 1.0f);
        fill_rand(sh.contents, 65u, BM_DSP_F32, &rng, 0.2f);
        id<MTLBuffer> px = make_private_buf(dev, q, sx.contents, 512u * 4u);
        id<MTLBuffer> ph = make_private_buf(dev, q, sh.contents, 65u * 4u);
        id<MTLBuffer> py = make_private_buf(dev, q, NULL, 512u * 4u);

        CHECK(bm_gpu_dsp_fir(eng_gpu, &fd, (__bridge void *)px,
                             (__bridge void *)ph, (__bridge void *)py,
                             NULL) == BM_OK,
              "fir all-private GPU ok");
        CHECK(bm_gpu_dsp_fir(eng_auto, &fd, (__bridge void *)px,
                             (__bridge void *)ph, (__bridge void *)py,
                             NULL) == BM_OK,
              "fir all-private AUTO ok");
        float got[512];
        read_private_buf(dev, q, py, got, sizeof got);
        double ref[512];
        ref_fir_f64(&fd, sx.contents, sh.contents, ref, NULL);
        CHECK(max_rel_err_f64(got, ref, 512u, BM_DSP_F32, NULL) < 5e-5,
              "fir private blit parity");

        // Every single slot private must fail on CPU and HETERO
        for (int s = 0; s < 3; s++) {
            void *ax = (__bridge void *)(s == 0 ? px : sx);
            void *ah = (__bridge void *)(s == 1 ? ph : sh);
            void *ay = (__bridge void *)(s == 2 ? py : sy);
            CHECK(bm_gpu_dsp_fir(eng_cpu, &fd, ax, ah, ay, NULL) == BM_ERR_ARG,
                  "fir private slot rejected on CPU");
            CHECK(bm_gpu_dsp_fir(eng_het, &fd, ax, ah, ay, NULL) == BM_ERR_ARG,
                  "fir private slot rejected on HETERO");
        }
    }

    // 2. Biquad: test all 5 slots (x, coeffs, state_in, y, state_out) private
    {
        bm_dsp_biquad_desc bd = {BM_DSP_F32, 2, 256, 4, 0};
        id<MTLBuffer> sx = make_shared_buf(dev, 512u * 4u);
        id<MTLBuffer> sc = make_shared_buf(dev, 20u * 4u);
        id<MTLBuffer> ssi = make_shared_buf(dev, 16u * 4u);
        id<MTLBuffer> sy = make_shared_buf(dev, 512u * 4u);
        id<MTLBuffer> sso = make_shared_buf(dev, 16u * 4u);
        fill_rand(sx.contents, 512u, BM_DSP_F32, &rng, 1.0f);
        fill_resonant_biquads((float *)sc.contents, 2, 4, 0, 0, 0.99, &rng);
        fill_rand(ssi.contents, 16u, BM_DSP_F32, &rng, 0.1f);
        id<MTLBuffer> px = make_private_buf(dev, q, sx.contents, 512u * 4u);
        id<MTLBuffer> pc = make_private_buf(dev, q, sc.contents, 20u * 4u);
        id<MTLBuffer> psi = make_private_buf(dev, q, ssi.contents, 16u * 4u);
        id<MTLBuffer> py = make_private_buf(dev, q, NULL, 512u * 4u);
        id<MTLBuffer> pso = make_private_buf(dev, q, NULL, 16u * 4u);

        CHECK(bm_gpu_dsp_biquad(eng_gpu, &bd, (__bridge void *)px,
                                (__bridge void *)pc, (__bridge void *)psi,
                                (__bridge void *)py, (__bridge void *)pso,
                                NULL) == BM_OK,
              "biquad all-private GPU ok");
        CHECK(bm_gpu_dsp_biquad(eng_auto, &bd, (__bridge void *)px,
                                (__bridge void *)pc, (__bridge void *)psi,
                                (__bridge void *)py, (__bridge void *)pso,
                                NULL) == BM_OK,
              "biquad all-private AUTO ok");
        float got_y[512], got_s[16];
        read_private_buf(dev, q, py, got_y, sizeof got_y);
        read_private_buf(dev, q, pso, got_s, sizeof got_s);
        double ry[512], rs[16];
        ref_biquad_f64(&bd, sx.contents, (const float *)sc.contents,
                       (const float *)ssi.contents, ry, rs);
        CHECK(max_rel_err_f64(got_y, ry, 512u, BM_DSP_F32, NULL) < 2e-4 &&
                  max_rel_err_f64(got_s, rs, 16u, BM_DSP_F32, NULL) < 2e-4,
              "biquad private parity");

        for (int s = 0; s < 5; s++) {
            void *ax = (__bridge void *)(s == 0 ? px : sx);
            void *ac = (__bridge void *)(s == 1 ? pc : sc);
            void *asi = (__bridge void *)(s == 2 ? psi : ssi);
            void *ay = (__bridge void *)(s == 3 ? py : sy);
            void *aso = (__bridge void *)(s == 4 ? pso : sso);
            CHECK(bm_gpu_dsp_biquad(eng_cpu, &bd, ax, ac, asi, ay, aso, NULL) ==
                      BM_ERR_ARG,
                  "biquad private slot rejected on CPU");
            CHECK(bm_gpu_dsp_biquad(eng_het, &bd, ax, ac, asi, ay, aso, NULL) ==
                      BM_ERR_ARG,
                  "biquad private slot rejected on HETERO");
        }
    }

    // 3. STFT, ISTFT, Log-Mel, XCorr private slots
    {
        bm_dsp_stft_desc sd = {2, 512, 128, 32, 128, BM_DSP_WIN_HANN,
                               BM_DSP_PAD_REFLECT};
        bm_dsp_logmel_desc md = {sd, 24, 1e-10f, BM_DSP_LOGMEL_LN};
        bm_dsp_xcorr_desc xd = {BM_DSP_F32, 2, 512, 64, 0};
        const uint32_t nf = bm_dsp_stft_num_frames(&sd);
        const size_t xsz = 2u * 512u * 4u;
        const size_t spsz = (size_t)2u * nf * 65u * sizeof(bm_cfloat);
        const size_t msz = 24u * 65u * 4u;
        const size_t lsz = (size_t)2u * nf * 24u * 4u;
        const size_t rsz = 2u * 64u * 4u;

        id<MTLBuffer> sx = make_shared_buf(dev, xsz);
        id<MTLBuffer> sy = make_shared_buf(dev, xsz);
        id<MTLBuffer> ssp = make_shared_buf(dev, spsz);
        id<MTLBuffer> sm = make_shared_buf(dev, msz);
        id<MTLBuffer> sl = make_shared_buf(dev, lsz);
        id<MTLBuffer> sr = make_shared_buf(dev, rsz);
        fill_rand(sx.contents, 1024u, BM_DSP_F32, &rng, 1.0f);
        fill_rand(sy.contents, 1024u, BM_DSP_F32, &rng, 1.0f);
        fill_rand_pos_f32((float *)sm.contents, 24u * 65u, &rng, 0.25f);

        id<MTLBuffer> px = make_private_buf(dev, q, sx.contents, xsz);
        id<MTLBuffer> py = make_private_buf(dev, q, sy.contents, xsz);
        id<MTLBuffer> psp = make_private_buf(dev, q, NULL, spsz);
        id<MTLBuffer> prec = make_private_buf(dev, q, NULL, xsz);
        id<MTLBuffer> pm = make_private_buf(dev, q, sm.contents, msz);
        id<MTLBuffer> pl = make_private_buf(dev, q, NULL, lsz);
        id<MTLBuffer> pr = make_private_buf(dev, q, NULL, rsz);

        CHECK(bm_gpu_dsp_stft(eng_auto, &sd, (__bridge void *)px,
                              (__bridge void *)psp, NULL) == BM_OK,
              "stft private AUTO");
        CHECK(bm_gpu_dsp_istft(eng_auto, &sd, (__bridge void *)psp,
                               (__bridge void *)prec, NULL) == BM_OK,
              "istft private AUTO");
        CHECK(bm_gpu_dsp_logmel(eng_auto, &md, (__bridge void *)px,
                                (__bridge void *)pm, (__bridge void *)pl,
                                NULL) == BM_OK,
              "logmel private AUTO");
        CHECK(bm_gpu_dsp_xcorr(eng_auto, &xd, (__bridge void *)px,
                               (__bridge void *)py, (__bridge void *)pr,
                               NULL) == BM_OK,
              "xcorr private AUTO");

        // Reject every single active slot on CPU and HETERO
        CHECK(bm_gpu_dsp_stft(eng_cpu, &sd, (__bridge void *)px,
                              (__bridge void *)ssp, NULL) == BM_ERR_ARG &&
                  bm_gpu_dsp_stft(eng_het, &sd, (__bridge void *)sx,
                                  (__bridge void *)psp, NULL) == BM_ERR_ARG,
              "stft private rejected CPU/HETERO");
        CHECK(bm_gpu_dsp_istft(eng_cpu, &sd, (__bridge void *)psp,
                               (__bridge void *)sy, NULL) == BM_ERR_ARG &&
                  bm_gpu_dsp_istft(eng_het, &sd, (__bridge void *)ssp,
                                   (__bridge void *)prec, NULL) == BM_ERR_ARG,
              "istft private rejected CPU/HETERO");
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_dsp_logmel(
                      eng_cpu, &md, (__bridge void *)(s == 0 ? px : sx),
                      (__bridge void *)(s == 1 ? pm : sm),
                      (__bridge void *)(s == 2 ? pl : sl), NULL) == BM_ERR_ARG,
                  "logmel private slot rejected CPU");
            CHECK(bm_gpu_dsp_logmel(
                      eng_het, &md, (__bridge void *)(s == 0 ? px : sx),
                      (__bridge void *)(s == 1 ? pm : sm),
                      (__bridge void *)(s == 2 ? pl : sl), NULL) == BM_ERR_ARG,
                  "logmel private slot rejected HETERO");
            CHECK(bm_gpu_dsp_xcorr(
                      eng_cpu, &xd, (__bridge void *)(s == 0 ? px : sx),
                      (__bridge void *)(s == 1 ? py : sy),
                      (__bridge void *)(s == 2 ? pr : sr), NULL) == BM_ERR_ARG,
                  "xcorr private slot rejected CPU");
            CHECK(bm_gpu_dsp_xcorr(
                      eng_het, &xd, (__bridge void *)(s == 0 ? px : sx),
                      (__bridge void *)(s == 1 ? py : sy),
                      (__bridge void *)(s == 2 ? pr : sr), NULL) == BM_ERR_ARG,
                  "xcorr private slot rejected HETERO");
        }

        // Unaligned offset & undersized buffer rejection on _encode
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_dsp_stft_encode(eng_gpu, (__bridge void *)cb, &sd,
                                     (__bridge void *)sx, 2u,
                                     (__bridge void *)ssp, 0u) == BM_ERR_ARG,
              "unaligned 2B offset rejected");
        id<MTLBuffer> tiny = make_shared_buf(dev, 32u);
        CHECK(bm_gpu_dsp_stft_encode(eng_gpu, (__bridge void *)cb, &sd,
                                     (__bridge void *)tiny, 0u,
                                     (__bridge void *)ssp, 0u) == BM_ERR_ARG,
              "undersized buffer rejected");
        CHECK(bm_gpu_dsp_stft_encode(eng_gpu, (__bridge void *)cb, &sd,
                                     (__bridge void *)ssp, 0u,
                                     (__bridge void *)ssp, 4u) == BM_ERR_ARG,
              "partial overlap rejected");
    }

    bm_gpu_dsp_free(eng_gpu);
    bm_gpu_dsp_free(eng_auto);
    bm_gpu_dsp_free(eng_cpu);
    bm_gpu_dsp_free(eng_het);
}

static void test_gpu_hetero(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint64_t rng = 0x9009ull;
    bm_gpu_dsp *eng = NULL;
    CHECK(bm_gpu_dsp_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DSP_HETERO, &eng, NULL, 0u) == BM_OK,
          "create HETERO eng");
    if (eng == NULL) {
        return;
    }

    CHECK(bm_gpu_dsp_set_split(eng, NAN) == BM_ERR_ARG, "set_split NaN");
    CHECK(bm_gpu_dsp_set_split(eng, 1.5f) == BM_ERR_ARG, "set_split > 1");
    CHECK(bm_gpu_dsp_set_split(eng, 0.5f) == BM_OK, "set_split 0.5");
    CHECK(bm_gpu_dsp_set_split(eng, 0.0f) == BM_OK, "set_split adaptive reset");

    // 1. FIR HETERO: B == 1 128B-aligned time-split + B >= 2 batch-split
    for (int t = 0; t < 2; t++) {
        bm_dsp_fir_desc fd = {BM_DSP_F32, BM_DSP_CONV_SAME,
                              (t == 0) ? 1u : 4u, 8192u, 129u,
                              (t == 0) ? 0u : BM_DSP_FIR_PER_BATCH_FILTER};
        const size_t hcnt = (t == 0) ? 1u : 4u;
        id<MTLBuffer> xb = make_shared_buf(dev, (size_t)fd.batch * 8192u * 4u);
        id<MTLBuffer> hb = make_shared_buf(dev, hcnt * 129u * 4u);
        id<MTLBuffer> yb = make_shared_buf(dev, (size_t)fd.batch * 8192u * 4u);
        fill_rand(xb.contents, (size_t)fd.batch * 8192u, BM_DSP_F32, &rng, 1.0f);
        fill_rand(hb.contents, hcnt * 129u, BM_DSP_F32, &rng, 0.2f);
        double gns = 0.0;
        for (int rep = 0; rep < 3; rep++) {
            CHECK(bm_gpu_dsp_fir(eng, &fd, (__bridge void *)xb,
                                 (__bridge void *)hb, (__bridge void *)yb,
                                 &gns) == BM_OK,
                  "hetero fir ok");
        }
        CHECK(gns > 0.0, "hetero fir gpu_ns > 0");
        double *ref = malloc((size_t)fd.batch * 8192u * sizeof(double));
        ref_fir_f64(&fd, xb.contents, hb.contents, ref, NULL);
        CHECK(max_rel_err_f64(yb.contents, ref, (size_t)fd.batch * 8192u,
                              BM_DSP_F32, NULL) < 5e-5,
              "hetero fir parity");
        free(ref);
    }

    // 2. Biquad HETERO (B=4 batch-split with in-place state)
    {
        bm_dsp_biquad_desc bd = {BM_DSP_F32, 4, 4096, 6,
                                 BM_DSP_BIQUAD_PER_BATCH_COEFFS};
        id<MTLBuffer> xb = make_shared_buf(dev, 4u * 4096u * 4u);
        id<MTLBuffer> cb = make_shared_buf(dev, 4u * 6u * 5u * 4u);
        id<MTLBuffer> sb = make_shared_buf(dev, 4u * 6u * 2u * 4u);
        id<MTLBuffer> yb = make_shared_buf(dev, 4u * 4096u * 4u);
        fill_rand(xb.contents, 4u * 4096u, BM_DSP_F32, &rng, 1.0f);
        fill_resonant_biquads((float *)cb.contents, 4, 6, 1, 0, 0.995, &rng);
        fill_rand(sb.contents, 4u * 6u * 2u, BM_DSP_F32, &rng, 0.1f);
        float s_orig[48];
        memcpy(s_orig, sb.contents, sizeof s_orig);
        CHECK(bm_gpu_dsp_biquad(eng, &bd, (__bridge void *)xb,
                                (__bridge void *)cb, (__bridge void *)sb,
                                (__bridge void *)yb, (__bridge void *)sb,
                                NULL) == BM_OK,
              "hetero biquad ok");
        double *ry = malloc(4u * 4096u * sizeof(double));
        double rs[48];
        ref_biquad_f64(&bd, xb.contents, (const float *)cb.contents, s_orig, ry,
                       rs);
        CHECK(max_rel_err_f64(yb.contents, ry, 4u * 4096u, BM_DSP_F32, NULL) <
                      5e-4 &&
                  max_rel_err_f64(sb.contents, rs, 48u, BM_DSP_F32, NULL) <
                      5e-4,
              "hetero biquad parity");
        free(ry);
    }

    // 3. STFT, ISTFT, Log-Mel (B=1 frame-split & B=4), XCorr HETERO
    {
        bm_dsp_stft_desc sd = {1, 32768, 512, 160, 400, BM_DSP_WIN_HANN,
                               BM_DSP_PAD_REFLECT};
        bm_dsp_logmel_desc md = {sd, 80, 1e-10f, BM_DSP_LOGMEL_LN};
        const uint32_t nf = bm_dsp_stft_num_frames(&sd);
        id<MTLBuffer> xb = make_shared_buf(dev, 32768u * 4u);
        id<MTLBuffer> sp = make_shared_buf(dev, (size_t)nf * 257u * 8u);
        id<MTLBuffer> mb = make_shared_buf(dev, 80u * 257u * 4u);
        id<MTLBuffer> lob = make_shared_buf(dev, (size_t)nf * 80u * 4u);
        fill_rand(xb.contents, 32768u, BM_DSP_F32, &rng, 1.0f);
        fill_rand_pos_f32((float *)mb.contents, 80u * 257u, &rng, 0.2f);
        double gns = 0.0;
        CHECK(bm_gpu_dsp_stft(eng, &sd, (__bridge void *)xb,
                              (__bridge void *)sp, &gns) == BM_OK,
              "hetero stft B=1 ok");
        CHECK(gns > 0.0, "hetero stft gpu_ns > 0");
        for (int rep = 0; rep < 3; rep++) {
            CHECK(bm_gpu_dsp_logmel(eng, &md, (__bridge void *)xb,
                                    (__bridge void *)mb, (__bridge void *)lob,
                                    &gns) == BM_OK,
                  "hetero logmel B=1 ok");
        }
        double *lref = malloc((size_t)nf * 80u * sizeof(double));
        ref_logmel_f64(&md, (const float *)xb.contents,
                       (const float *)mb.contents, lref);
        CHECK(max_rel_err_f64(lob.contents, lref, (size_t)nf * 80u, BM_DSP_F32,
                              NULL) < 5e-5,
              "hetero logmel B=1 parity");
        free(lref);

        // ISTFT & XCorr batch-split HETERO (B=4)
        bm_dsp_stft_desc sd4 = {4, 4096, 256, 64, 256, BM_DSP_WIN_HANN,
                                BM_DSP_PAD_REFLECT};
        const uint32_t nf4 = bm_dsp_stft_num_frames(&sd4);
        id<MTLBuffer> x4 = make_shared_buf(dev, 4u * 4096u * 4u);
        id<MTLBuffer> sp4 = make_shared_buf(dev, (size_t)4u * nf4 * 129u * 8u);
        id<MTLBuffer> rec4 = make_shared_buf(dev, 4u * 4096u * 4u);
        fill_rand(x4.contents, 4u * 4096u, BM_DSP_F32, &rng, 1.0f);
        CHECK(bm_gpu_dsp_stft(eng, &sd4, (__bridge void *)x4,
                              (__bridge void *)sp4, NULL) == BM_OK,
              "hetero stft B=4");
        CHECK(bm_gpu_dsp_istft(eng, &sd4, (__bridge void *)sp4,
                               (__bridge void *)rec4, NULL) == BM_OK,
              "hetero istft B=4");
        const float *x4p = (const float *)x4.contents,
                    *r4p = (const float *)rec4.contents;
        double max_c = 0.0;
        for (size_t i = 0u; i < 4u * 4096u; i++) {
            double e = fabs((double)r4p[i] - (double)x4p[i]);
            if (e > max_c) max_c = e;
        }
        CHECK(max_c < 1e-5, "hetero stft->istft COLA");

        bm_dsp_xcorr_desc xd4 = {BM_DSP_F32, 4, 2048, 257, 0};
        id<MTLBuffer> rxc = make_shared_buf(dev, 4u * 257u * 4u);
        CHECK(bm_gpu_dsp_xcorr(eng, &xd4, (__bridge void *)x4, NULL,
                               (__bridge void *)rxc, NULL) == BM_OK,
              "hetero xcorr B=4 ok");
        double *xref = malloc(4u * 257u * sizeof(double));
        ref_xcorr_f64(&xd4, x4.contents, NULL, xref, NULL);
        CHECK(max_rel_err_f64(rxc.contents, xref, 4u * 257u, BM_DSP_F32, NULL) <
                  1e-4,
              "hetero xcorr parity");
        free(xref);
    }

    bm_gpu_dsp_free(eng);
}

static void test_gpu_mpsgraph_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    @autoreleasepool {
        uint64_t rng = 0xA00Aull;
        bm_gpu_dsp *eng = NULL;
        CHECK(bm_gpu_dsp_create((__bridge void *)dev, (__bridge void *)q,
                                BM_DSP_GPU, &eng, NULL, 0u) == BM_OK,
              "mpsgraph parity eng");
        if (eng == NULL) {
            return;
        }

        // 1. FIR VALID parity vs MPSGraph convolution2DWithSourceTensor (1xL)
        {
            const uint32_t B = 2u, L = 2048u, K = 129u;
            const uint32_t out_len = L - K + 1u;
            bm_dsp_fir_desc fd = {BM_DSP_F32, BM_DSP_CONV_VALID, B, L, K, 0};
            id<MTLBuffer> xb = make_shared_buf(dev, (size_t)B * L * 4u);
            id<MTLBuffer> hb = make_shared_buf(dev, K * 4u);
            id<MTLBuffer> hrev = make_shared_buf(dev, K * 4u);
            id<MTLBuffer> yb = make_shared_buf(dev, (size_t)B * out_len * 4u);
            fill_rand(xb.contents, (size_t)B * L, BM_DSP_F32, &rng, 1.0f);
            fill_rand(hb.contents, K, BM_DSP_F32, &rng, 0.25f);
            const float *hf = (const float *)hb.contents;
            float *hr = (float *)hrev.contents;
            for (uint32_t k = 0u; k < K; k++) {
                hr[k] = hf[K - 1u - k];
            }

            CHECK(bm_gpu_dsp_fir(eng, &fd, (__bridge void *)xb,
                                 (__bridge void *)hb, (__bridge void *)yb,
                                 NULL) == BM_OK,
                  "mpsg fir ours");

            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *tx = [g placeholderWithShape:@[ @(B), @1, @1, @(L) ]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"x"];
            MPSGraphTensor *tw = [g placeholderWithShape:@[ @1, @1, @1, @(K) ]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"w"];
            MPSGraphConvolution2DOpDescriptor *cd =
                [MPSGraphConvolution2DOpDescriptor
                    descriptorWithStrideInX:1
                                  strideInY:1
                            dilationRateInX:1
                            dilationRateInY:1
                                     groups:1
                                paddingLeft:0
                               paddingRight:0
                                 paddingTop:0
                              paddingBottom:0
                               paddingStyle:MPSGraphPaddingStyleExplicit
                                 dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                              weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
            MPSGraphTensor *ty = [g convolution2DWithSourceTensor:tx
                                                    weightsTensor:tw
                                                       descriptor:cd
                                                             name:@"y"];
            MPSGraphTensorData *dx = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:xb
                            shape:@[ @(B), @1, @1, @(L) ]
                         dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *dw = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:hrev
                            shape:@[ @1, @1, @1, @(K) ]
                         dataType:MPSDataTypeFloat32];
            NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res =
                [g runWithMTLCommandQueue:q
                                    feeds:@{tx : dx, tw : dw}
                            targetTensors:@[ ty ]
                         targetOperations:nil];
            float *my = malloc((size_t)B * out_len * sizeof(float));
            [[res[ty] mpsndarray] readBytes:my strideBytes:NULL];
            const float *oy = (const float *)yb.contents;
            double max_e = 0.0, max_v = 1.0;
            for (size_t i = 0u; i < (size_t)B * out_len; i++) {
                double e = fabs((double)oy[i] - (double)my[i]);
                if (e > max_e) max_e = e;
                double av = fabs((double)my[i]);
                if (av > max_v) max_v = av;
            }
            CHECK(max_e / max_v < 5e-5, "gpu FIR parity vs MPSGraph");
            free(my);
        }

        // 2. Log-Mel parity vs MPSGraph realToHermiteanFFT + matmul + log
        {
            const uint32_t B = 2u, L = 4096u, N = 512u, hop = 160u, M = 80u;
            bm_dsp_stft_desc sd = {B,   L,   N,
                                   hop, N,   BM_DSP_WIN_HANN,
                                   BM_DSP_PAD_NONE};
            bm_dsp_logmel_desc md = {sd, M, 1e-10f, BM_DSP_LOGMEL_LN};
            const uint32_t nf = bm_dsp_stft_num_frames(&sd);
            const uint32_t K = (N >> 1) + 1u;
            const uint32_t tot_f = B * nf;

            id<MTLBuffer> xb = make_shared_buf(dev, (size_t)B * L * 4u);
            id<MTLBuffer> mb = make_shared_buf(dev, (size_t)M * K * 4u);
            id<MTLBuffer> ob = make_shared_buf(dev, (size_t)tot_f * M * 4u);
            fill_rand(xb.contents, (size_t)B * L, BM_DSP_F32, &rng, 1.0f);
            fill_rand_pos_f32((float *)mb.contents, (size_t)M * K, &rng, 0.2f);
            CHECK(bm_gpu_dsp_logmel(eng, &md, (__bridge void *)xb,
                                    (__bridge void *)mb, (__bridge void *)ob,
                                    NULL) == BM_OK,
                  "mpsg logmel ours");

            // Frame + window on host to feed MPSGraph realToHermiteanFFT
            id<MTLBuffer> frb = make_shared_buf(dev, (size_t)tot_f * N * 4u);
            id<MTLBuffer> mtb = make_shared_buf(dev, (size_t)K * M * 4u);
            double win[512];
            ref_build_win_f64(&sd, win);
            const float *xp = (const float *)xb.contents;
            float *fp = (float *)frb.contents;
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t f = 0u; f < nf; f++) {
                    float *dst = fp + ((size_t)b * nf + f) * N;
                    const float *src = xp + (size_t)b * L + (size_t)f * hop;
                    for (uint32_t i = 0u; i < N; i++) {
                        dst[i] = src[i] * (float)win[i];
                    }
                }
            }
            const float *mp = (const float *)mb.contents;
            float *mtp = (float *)mtb.contents;
            for (uint32_t m = 0u; m < M; m++) {
                for (uint32_t k = 0u; k < K; k++) {
                    mtp[(size_t)k * M + m] = mp[(size_t)m * K + k];
                }
            }

            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *tf = [g placeholderWithShape:@[ @(tot_f), @(N) ]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"fr"];
            MPSGraphTensor *tm = [g placeholderWithShape:@[ @(K), @(M) ]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"mt"];
            MPSGraphFFTDescriptor *fd_g = [MPSGraphFFTDescriptor descriptor];
            fd_g.inverse = NO;
            fd_g.scalingMode = MPSGraphFFTScalingModeNone;
            MPSGraphTensor *spec = [g realToHermiteanFFTWithTensor:tf
                                                              axes:@[ @1 ]
                                                        descriptor:fd_g
                                                              name:@"fft"];
            MPSGraphTensor *re = [g realPartOfTensor:spec name:@"re"];
            MPSGraphTensor *im = [g imaginaryPartOfTensor:spec name:@"im"];
            MPSGraphTensor *pwr =
                [g additionWithPrimaryTensor:[g squareWithTensor:re name:@"r2"]
                             secondaryTensor:[g squareWithTensor:im name:@"i2"]
                                        name:@"pwr"];
            MPSGraphTensor *melp =
                [g matrixMultiplicationWithPrimaryTensor:pwr
                                         secondaryTensor:tm
                                                    name:@"mm"];
            MPSGraphTensor *clamped =
                [g maximumWithPrimaryTensor:melp
                            secondaryTensor:[g constantWithScalar:1e-10
                                                         dataType:MPSDataTypeFloat32]
                                       name:@"clamp"];
            MPSGraphTensor *lg = [g logarithmWithTensor:clamped name:@"log"];

            MPSGraphTensorData *df = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:frb
                            shape:@[ @(tot_f), @(N) ]
                         dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *dm = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:mtb
                            shape:@[ @(K), @(M) ]
                         dataType:MPSDataTypeFloat32];
            NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res =
                [g runWithMTLCommandQueue:q
                                    feeds:@{tf : df, tm : dm}
                            targetTensors:@[ lg ]
                         targetOperations:nil];
            float *mo = malloc((size_t)tot_f * M * sizeof(float));
            [[res[lg] mpsndarray] readBytes:mo strideBytes:NULL];
            const float *oo = (const float *)ob.contents;
            double max_e = 0.0, max_v = 1.0;
            for (size_t i = 0u; i < (size_t)tot_f * M; i++) {
                double e = fabs((double)oo[i] - (double)mo[i]);
                if (e > max_e) max_e = e;
                double av = fabs((double)mo[i]);
                if (av > max_v) max_v = av;
            }
            CHECK(max_e / max_v < 5e-5, "gpu Log-Mel parity vs MPSGraph");
            free(mo);
        }

        bm_gpu_dsp_free(eng);
    }
}

typedef struct gpu_stress_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_dsp *eng_gpu;
    bm_gpu_dsp *eng_het;
    uint64_t seed;
} gpu_stress_arg;

static void *gpu_stress_worker(void *raw)
{
    @autoreleasepool {
        gpu_stress_arg *a = (gpu_stress_arg *)raw;
        uint64_t rng = a->seed;

        // 1. Concurrent composable _encode on shared handle (including Tier-3 bm_gpu_fft!)
        {
            bm_dsp_fir_desc fd = {BM_DSP_F32, BM_DSP_CONV_CAUSAL, 1, 5000, 4097,
                                  0};
            bm_dsp_xcorr_desc xd = {BM_DSP_F32, 2, 1024, 257, 0};
            bm_dsp_biquad_desc bd = {BM_DSP_F32, 2, 1024, 4, 0};
            id<MTLBuffer> fx = make_shared_buf(a->dev, 5000u * 4u);
            id<MTLBuffer> fh = make_shared_buf(a->dev, 4097u * 4u);
            id<MTLBuffer> fy = make_shared_buf(a->dev, 5000u * 4u);
            id<MTLBuffer> xx = make_shared_buf(a->dev, 2048u * 4u);
            id<MTLBuffer> xr = make_shared_buf(a->dev, 514u * 4u);
            id<MTLBuffer> bc = make_shared_buf(a->dev, 20u * 4u);
            id<MTLBuffer> by = make_shared_buf(a->dev, 2048u * 4u);
            fill_rand(fx.contents, 5000u, BM_DSP_F32, &rng, 0.5f);
            fill_rand(fh.contents, 4097u, BM_DSP_F32, &rng, 0.05f);
            fill_rand(xx.contents, 2048u, BM_DSP_F32, &rng, 1.0f);
            fill_resonant_biquads((float *)bc.contents, 2, 4, 0, 0, 0.99, &rng);

            for (int iter = 0; iter < 3; iter++) {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                CHECK(bm_gpu_dsp_fir_encode(a->eng_gpu, (__bridge void *)cb,
                                            &fd, (__bridge void *)fx, 0,
                                            (__bridge void *)fh, 0,
                                            (__bridge void *)fy, 0) == BM_OK,
                      "tsan gpu fir_encode");
                CHECK(bm_gpu_dsp_xcorr_encode(a->eng_gpu, (__bridge void *)cb,
                                              &xd, (__bridge void *)xx, 0, NULL,
                                              0, (__bridge void *)xr, 0) ==
                          BM_OK,
                      "tsan gpu xcorr_encode");
                CHECK(bm_gpu_dsp_biquad_encode(
                          a->eng_gpu, (__bridge void *)cb, &bd,
                          (__bridge void *)xx, 0, (__bridge void *)bc, 0, NULL,
                          0, (__bridge void *)by, 0, NULL, 0) == BM_OK,
                      "tsan gpu biquad_encode");
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted,
                      "tsan gpu cb completed");
            }
            double *ref = malloc(514u * sizeof(double));
            ref_xcorr_f64(&xd, xx.contents, NULL, ref, NULL);
            CHECK(max_rel_err_f64(xr.contents, ref, 514u, BM_DSP_F32, NULL) <
                      1e-4,
                  "tsan gpu xcorr parity");
            free(ref);
        }

        // 2. Concurrent synchronous HETERO Log-Mel on shared handle
        {
            bm_dsp_stft_desc sd = {2, 4096, 256, 64, 256, BM_DSP_WIN_HANN,
                                   BM_DSP_PAD_REFLECT};
            bm_dsp_logmel_desc md = {sd, 40, 1e-10f, BM_DSP_LOGMEL_LN};
            const uint32_t nf = bm_dsp_stft_num_frames(&sd);
            id<MTLBuffer> xb = make_shared_buf(a->dev, 8192u * 4u);
            id<MTLBuffer> mb = make_shared_buf(a->dev, 40u * 129u * 4u);
            id<MTLBuffer> ob = make_shared_buf(a->dev, (size_t)2u * nf * 40u * 4u);
            fill_rand(xb.contents, 8192u, BM_DSP_F32, &rng, 1.0f);
            fill_rand_pos_f32((float *)mb.contents, 40u * 129u, &rng, 0.25f);
            for (int iter = 0; iter < 3; iter++) {
                CHECK(bm_gpu_dsp_logmel(a->eng_het, &md, (__bridge void *)xb,
                                        (__bridge void *)mb,
                                        (__bridge void *)ob, NULL) == BM_OK,
                      "tsan hetero logmel");
            }
            double *lref = malloc((size_t)2u * nf * 40u * sizeof(double));
            ref_logmel_f64(&md, (const float *)xb.contents,
                           (const float *)mb.contents, lref);
            CHECK(max_rel_err_f64(ob.contents, lref, (size_t)2u * nf * 40u,
                                  BM_DSP_F32, NULL) < 5e-5,
                  "tsan hetero logmel parity");
            free(lref);
        }
    }
    return NULL;
}

static void test_gpu_concurrent(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_dsp *eng_gpu = NULL, *eng_het = NULL;
    CHECK(bm_gpu_dsp_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DSP_GPU, &eng_gpu, NULL, 0u) == BM_OK,
          "tsan create gpu eng");
    CHECK(bm_gpu_dsp_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DSP_HETERO, &eng_het, NULL, 0u) == BM_OK,
          "tsan create het eng");
    if (eng_gpu == NULL || eng_het == NULL) {
        bm_gpu_dsp_free(eng_gpu);
        bm_gpu_dsp_free(eng_het);
        return;
    }

    pthread_t th[4];
    gpu_stress_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].eng_gpu = eng_gpu;
        args[i].eng_het = eng_het;
        args[i].seed = 0xB000ull + (uint64_t)i * 131ull;
        pthread_create(&th[i], NULL, gpu_stress_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
    }

    bm_gpu_dsp_free(eng_gpu);
    bm_gpu_dsp_free(eng_het);
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        test_validation();
        test_cpu_fir();
        test_cpu_biquad();
        test_cpu_stft_logmel();
        test_cpu_xcorr();
        test_cpu_concurrent();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "No Metal device; skipping dsp hw tests\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil, "create default Metal queue");
            if (q != nil) {
                test_gpu_parity(dev, q);
                test_gpu_offsets_and_chaining(dev, q);
                test_gpu_private_storage(dev, q);
                test_gpu_hetero(dev, q);
                test_gpu_mpsgraph_parity(dev, q);
                test_gpu_concurrent(dev, q);
            }
        }
    }
    const int f = atomic_load(&g_fails);
    if (f != 0) {
        fprintf(stderr, "test_dsp (%s): %d failure(s)\n", hw ? "hw" : "cpu", f);
        return 1;
    }
    printf("test_dsp (%s): PASS\n", hw ? "hw" : "cpu");
    return 0;
}
