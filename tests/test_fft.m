// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/fft.h>

#define FFT_TEST_PI 3.14159265358979323846264338327950288
#define FFT_REL_TOL 1e-5

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static float rng_f32(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= (z >> 31);
    return (float)((double)(z >> 40) / (double)(1ull << 24)) * 2.0f - 1.0f;
}

static void fill_f32(float *dst, size_t n, uint64_t seed) {
    uint64_t st = seed;
    for (size_t i = 0; i < n; i++) {
        dst[i] = rng_f32(&st);
    }
}

typedef struct err_stats {
    double max_abs;
    double rel_l2;
    size_t non_finite;
} err_stats;

static err_stats compare_f32_d64(const float *got, const double *ref, size_t n) {
    err_stats s = {0.0, 0.0, 0};
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        float g = got[i];
        if (!isfinite(g)) {
            s.non_finite++;
            continue;
        }
        double d = fabs((double)g - ref[i]);
        if (d > s.max_abs) {
            s.max_abs = d;
        }
        err2 += d * d;
        ref2 += ref[i] * ref[i];
    }
    s.rel_l2 = sqrt(err2 / (ref2 > 1e-30 ? ref2 : 1.0));
    return s;
}

static err_stats compare_f32_f32(const float *a, const float *b, size_t n) {
    err_stats s = {0.0, 0.0, 0};
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            s.non_finite++;
            continue;
        }
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > s.max_abs) {
            s.max_abs = d;
        }
        err2 += d * d;
        ref2 += (double)b[i] * (double)b[i];
    }
    s.rel_l2 = sqrt(err2 / (ref2 > 1e-30 ? ref2 : 1.0));
    return s;
}

// Pure-double naive 1D DFT reference (independent of any FFT library)
static void naive_dft_1d(const bm_cfloat *in, double *out_interleaved,
                         uint32_t n, bm_fft_dir dir, bm_fft_scale scale) {
    double sign = (dir == BM_FFT_INVERSE) ? 1.0 : -1.0;
    double sc = (scale == BM_FFT_SCALE_INV_N) ? (1.0 / (double)n) : 1.0;
    double step = sign * 2.0 * FFT_TEST_PI / (double)n;
    for (uint32_t k = 0; k < n; k++) {
        double sr = 0.0, si = 0.0;
        for (uint32_t j = 0; j < n; j++) {
            double a = step * (double)((uint64_t)k * (uint64_t)j % n);
            double c = cos(a), s = sin(a);
            double xr = in[j].re, xi = in[j].im;
            sr += xr * c - xi * s;
            si += xr * s + xi * c;
        }
        out_interleaved[2u * k + 0u] = sr * sc;
        out_interleaved[2u * k + 1u] = si * sc;
    }
}

// Pure-double naive 2D DFT via separable 1D naive DFTs
static void naive_dft_2d(const bm_cfloat *in, double *out_interleaved,
                         uint32_t h, uint32_t w, bm_fft_dir dir,
                         bm_fft_scale scale) {
    double sign = (dir == BM_FFT_INVERSE) ? 1.0 : -1.0;
    double sc = (scale == BM_FFT_SCALE_INV_N)
                    ? (1.0 / ((double)h * (double)w))
                    : 1.0;
    double *tmp = (double *)malloc((size_t)h * w * 2u * sizeof(double));
    double step_w = sign * 2.0 * FFT_TEST_PI / (double)w;
    for (uint32_t r = 0; r < h; r++) {
        for (uint32_t kw = 0; kw < w; kw++) {
            double sr = 0.0, si = 0.0;
            for (uint32_t c = 0; c < w; c++) {
                double a = step_w * (double)((kw * c) % w);
                double cs = cos(a), sn = sin(a);
                double xr = in[r * w + c].re, xi = in[r * w + c].im;
                sr += xr * cs - xi * sn;
                si += xr * sn + xi * cs;
            }
            tmp[2u * (r * w + kw) + 0u] = sr;
            tmp[2u * (r * w + kw) + 1u] = si;
        }
    }
    double step_h = sign * 2.0 * FFT_TEST_PI / (double)h;
    for (uint32_t kw = 0; kw < w; kw++) {
        for (uint32_t kh = 0; kh < h; kh++) {
            double sr = 0.0, si = 0.0;
            for (uint32_t r = 0; r < h; r++) {
                double a = step_h * (double)((kh * r) % h);
                double cs = cos(a), sn = sin(a);
                double xr = tmp[2u * (r * w + kw) + 0u];
                double xi = tmp[2u * (r * w + kw) + 1u];
                sr += xr * cs - xi * sn;
                si += xr * sn + xi * cs;
            }
            out_interleaved[2u * (kh * w + kw) + 0u] = sr * sc;
            out_interleaved[2u * (kh * w + kw) + 1u] = si * sc;
        }
    }
    free(tmp);
}

// Double-precision vDSP reference for large 1D C2C
static void vdsp_ref_1d_c2c(const bm_cfloat *in, double *out_interleaved,
                            uint32_t batch, uint32_t n, bm_fft_dir dir,
                            bm_fft_scale scale) {
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    FFTSetupD setup = vDSP_create_fftsetupD(lg, kFFTRadix2);
    double *ir = (double *)malloc(n * sizeof(double));
    double *ii = (double *)malloc(n * sizeof(double));
    double *or_ = (double *)malloc(n * sizeof(double));
    double *oi = (double *)malloc(n * sizeof(double));
    double sc = (scale == BM_FFT_SCALE_INV_N) ? (1.0 / (double)n) : 1.0;
    FFTDirection vd = (dir == BM_FFT_INVERSE) ? kFFTDirection_Inverse
                                              : kFFTDirection_Forward;
    for (uint32_t b = 0; b < batch; b++) {
        const bm_cfloat *xi = in + (size_t)b * n;
        double *xo = out_interleaved + (size_t)b * n * 2u;
        for (uint32_t i = 0; i < n; i++) {
            ir[i] = xi[i].re;
            ii[i] = xi[i].im;
        }
        DSPDoubleSplitComplex si = {ir, ii}, so = {or_, oi};
        vDSP_fft_zopD(setup, &si, 1, &so, 1, lg, vd);
        for (uint32_t i = 0; i < n; i++) {
            xo[2u * i + 0u] = or_[i] * sc;
            xo[2u * i + 1u] = oi[i] * sc;
        }
    }
    free(ir); free(ii); free(or_); free(oi);
    vDSP_destroy_fftsetupD(setup);
}

// Double-precision vDSP reference for 1D R2C (returns [batch, n/2 + 1] complex)
static void vdsp_ref_1d_r2c(const float *in, double *out_interleaved,
                            uint32_t batch, uint32_t n, bm_fft_scale scale) {
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    uint32_t m = n / 2u;
    FFTSetupD setup = vDSP_create_fftsetupD(lg, kFFTRadix2);
    double *ir = (double *)malloc(n * sizeof(double));
    double *ii = (double *)calloc(n, sizeof(double));
    double *or_ = (double *)malloc(n * sizeof(double));
    double *oi = (double *)malloc(n * sizeof(double));
    double sc = (scale == BM_FFT_SCALE_INV_N) ? (1.0 / (double)n) : 1.0;
    for (uint32_t b = 0; b < batch; b++) {
        const float *xi = in + (size_t)b * n;
        double *xo = out_interleaved + (size_t)b * (m + 1u) * 2u;
        for (uint32_t i = 0; i < n; i++) {
            ir[i] = xi[i];
        }
        DSPDoubleSplitComplex si = {ir, ii}, so = {or_, oi};
        vDSP_fft_zopD(setup, &si, 1, &so, 1, lg, kFFTDirection_Forward);
        for (uint32_t k = 0; k <= m; k++) {
            xo[2u * k + 0u] = or_[k] * sc;
            xo[2u * k + 1u] = oi[k] * sc;
        }
    }
    free(ir); free(ii); free(or_); free(oi);
    vDSP_destroy_fftsetupD(setup);
}

// Double-precision vDSP reference for 2D C2C
static void vdsp_ref_2d_c2c(const bm_cfloat *in, double *out_interleaved,
                            uint32_t batch, uint32_t h, uint32_t w,
                            bm_fft_dir dir, bm_fft_scale scale) {
    uint32_t lgh = (uint32_t)__builtin_ctz(h);
    uint32_t lgw = (uint32_t)__builtin_ctz(w);
    uint32_t mx = lgh > lgw ? lgh : lgw;
    FFTSetupD setup = vDSP_create_fftsetupD(mx, kFFTRadix2);
    size_t hw = (size_t)h * w;
    double *ir = (double *)malloc(hw * sizeof(double));
    double *ii = (double *)malloc(hw * sizeof(double));
    double *or_ = (double *)malloc(hw * sizeof(double));
    double *oi = (double *)malloc(hw * sizeof(double));
    double sc = (scale == BM_FFT_SCALE_INV_N) ? (1.0 / (double)hw) : 1.0;
    FFTDirection vd = (dir == BM_FFT_INVERSE) ? kFFTDirection_Inverse
                                              : kFFTDirection_Forward;
    for (uint32_t b = 0; b < batch; b++) {
        const bm_cfloat *xi = in + b * hw;
        double *xo = out_interleaved + b * hw * 2u;
        for (size_t i = 0; i < hw; i++) {
            ir[i] = xi[i].re;
            ii[i] = xi[i].im;
        }
        DSPDoubleSplitComplex si = {ir, ii}, so = {or_, oi};
        vDSP_fft2d_zopD(setup, &si, 1, 0, &so, 1, 0, lgw, lgh, vd);
        for (size_t i = 0; i < hw; i++) {
            xo[2u * i + 0u] = or_[i] * sc;
            xo[2u * i + 1u] = oi[i] * sc;
        }
    }
    free(ir); free(ii); free(or_); free(oi);
    vDSP_destroy_fftsetupD(setup);
}

// ---------------------------------------------------------------------------
// Non-HW Tests
// ---------------------------------------------------------------------------

static void test_validation(void) {
    CHECK(bm_fft_desc_check(NULL) == BM_ERR_ARG, "NULL desc");
    CHECK(bm_fft_input_bytes(NULL) == 0, "NULL input_bytes");
    CHECK(bm_fft_output_bytes(NULL) == 0, "NULL output_bytes");

    bm_fft_desc ok1 = {1, 64, 1, 4, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
    CHECK(bm_fft_desc_check(&ok1) == BM_OK, "valid 1D C2C");
    CHECK(bm_fft_input_bytes(&ok1) == 4u * 64u * 8u, "1D C2C in bytes");
    CHECK(bm_fft_output_bytes(&ok1) == 4u * 64u * 8u, "1D C2C out bytes");

    bm_fft_desc okr = {1, 64, 1, 4, BM_FFT_R2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
    CHECK(bm_fft_desc_check(&okr) == BM_OK, "valid 1D R2C");
    CHECK(bm_fft_input_bytes(&okr) == 4u * 64u * 4u, "1D R2C in bytes");
    CHECK(bm_fft_output_bytes(&okr) == 4u * 33u * 8u, "1D R2C out bytes");

    bm_fft_desc okc = {1, 64, 1, 4, BM_FFT_C2R, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
    CHECK(bm_fft_desc_check(&okc) == BM_OK, "valid 1D C2R");
    CHECK(bm_fft_input_bytes(&okc) == 4u * 33u * 8u, "1D C2R in bytes");
    CHECK(bm_fft_output_bytes(&okc) == 4u * 64u * 4u, "1D C2R out bytes");

    bm_fft_desc ok2 = {2, 32, 64, 2, BM_FFT_C2C, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
    CHECK(bm_fft_desc_check(&ok2) == BM_OK, "valid 2D C2C");
    CHECK(bm_fft_input_bytes(&ok2) == 2u * 32u * 64u * 8u, "2D in bytes");

    bm_fft_desc bads[] = {
        {0, 64, 1, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {3, 64, 1, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 8, 1, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 8388608u, 1, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 48, 1, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 64, 2, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 64, 0, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 64, 1, 0, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 64, 1, 1, (bm_fft_kind)9, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 64, 1, 1, BM_FFT_C2C, (bm_fft_dir)9, BM_FFT_SCALE_NONE},
        {1, 64, 1, 1, BM_FFT_C2C, BM_FFT_FORWARD, (bm_fft_scale)9},
        {1, 64, 1, 1, BM_FFT_R2C, BM_FFT_INVERSE, BM_FFT_SCALE_NONE},
        {1, 64, 1, 1, BM_FFT_C2R, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {2, 64, 64, 1, BM_FFT_R2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {2, 64, 64, 1, BM_FFT_C2R, BM_FFT_INVERSE, BM_FFT_SCALE_NONE},
        {2, 8, 64, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {2, 64, 8192, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {2, 48, 64, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 4194304u, 1, 0xFFFFFFFFu, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
    };
    for (size_t i = 0; i < sizeof(bads) / sizeof(bads[0]); i++) {
        CHECK(bm_fft_desc_check(&bads[i]) == BM_ERR_ARG, "bad desc #%zu", i);
        CHECK(bm_fft_input_bytes(&bads[i]) == 0, "bad desc #%zu in bytes", i);
        CHECK(bm_fft_output_bytes(&bads[i]) == 0, "bad desc #%zu out bytes", i);
    }

    bm_cpu_fft *cp = NULL;
    CHECK(bm_cpu_fft_create(NULL, 0, &cp) == BM_ERR_ARG, "cpu create NULL desc");
    CHECK(bm_cpu_fft_create(&ok1, 0, NULL) == BM_ERR_ARG, "cpu create NULL out");
    CHECK(bm_cpu_fft_create(&bads[0], 0, &cp) == BM_ERR_ARG, "cpu create bad desc");
    CHECK(bm_cpu_fft_create(&ok1, BM_FFT_MAX_THREADS + 1u, &cp) == BM_OK &&
              cp != NULL,
          "cpu create clamps threads above max");
    bm_cpu_fft_free(cp);
    cp = NULL;
    bm_cpu_fft_free(NULL);

    CHECK(bm_cpu_fft_create(&ok1, 2, &cp) == BM_OK && cp != NULL, "cpu create ok");
    bm_cfloat dummy[256] = {{0}};
    CHECK(bm_cpu_fft_run(NULL, dummy, dummy) == BM_ERR_ARG, "cpu run NULL plan");
    CHECK(bm_cpu_fft_run(cp, NULL, dummy) == BM_ERR_ARG, "cpu run NULL in");
    CHECK(bm_cpu_fft_run(cp, dummy, NULL) == BM_ERR_ARG, "cpu run NULL out");
    CHECK(bm_cpu_fft_run_range(cp, dummy, dummy, 4, 1) == BM_ERR_ARG, "range oob");
    CHECK(bm_cpu_fft_run_range(cp, dummy, dummy, 3, 2) == BM_ERR_ARG, "range wrap");
    CHECK(bm_cpu_fft_run_range(cp, dummy, dummy, 0xFFFFFFFFu, 2) == BM_ERR_ARG,
          "range overflow");
    CHECK(bm_cpu_fft_run_range(cp, dummy, dummy, 2, 0) == BM_OK, "range empty ok");
    bm_cpu_fft_free(cp);

    bm_cpu_fft *cr = NULL;
    CHECK(bm_cpu_fft_create(&okr, 1, &cr) == BM_OK, "cpu R2C create");
    CHECK(bm_cpu_fft_run(cr, dummy, dummy) == BM_ERR_ARG, "cpu R2C reject in-place");
    bm_cpu_fft_free(cr);

    bm_gpu_fft *gp = NULL;
    CHECK(bm_gpu_fft_create(NULL, NULL, NULL, &gp, NULL, 0) == BM_ERR_ARG,
          "gpu create NULL desc");
    CHECK(bm_gpu_fft_create(NULL, NULL, &ok1, NULL, NULL, 0) == BM_ERR_ARG,
          "gpu create NULL out");
    CHECK(bm_gpu_fft_create(NULL, NULL, &bads[0], &gp, NULL, 0) == BM_ERR_ARG,
          "gpu create bad desc");
    bm_gpu_fft_free(NULL);
    CHECK(bm_gpu_fft_prepare(NULL, BM_FFT_GPU, NULL, 0) == BM_ERR_ARG,
          "gpu prepare NULL");
    CHECK(bm_gpu_fft_encode(NULL, NULL, NULL, 0, NULL, 0) == BM_ERR_ARG,
          "gpu encode NULL");
    CHECK(bm_gpu_fft_run(NULL, NULL, NULL, BM_FFT_GPU, NULL) == BM_ERR_ARG,
          "gpu run NULL");
}

static void test_cpu_naive_exactness(void) {
    // 1D C2C naive DFT exactness across N = 16..1024
    uint32_t ns[] = {16, 32, 64, 128, 256, 512, 1024};
    for (size_t i = 0; i < sizeof(ns) / sizeof(ns[0]); i++) {
        uint32_t n = ns[i];
        for (int dir = 0; dir < 2; dir++) {
            bm_fft_scale sc = (dir == 1) ? BM_FFT_SCALE_INV_N : BM_FFT_SCALE_NONE;
            uint32_t batch = (n <= 256) ? 3u : 1u;
            bm_fft_desc d = {1, n, 1, batch, BM_FFT_C2C, (bm_fft_dir)dir, sc};
            bm_cpu_fft *p = NULL;
            CHECK(bm_cpu_fft_create(&d, 0, &p) == BM_OK, "create 1D %u", n);
            bm_cfloat *in = (bm_cfloat *)malloc((size_t)batch * n * sizeof(bm_cfloat));
            bm_cfloat *out = (bm_cfloat *)malloc((size_t)batch * n * sizeof(bm_cfloat));
            bm_cfloat *ip = (bm_cfloat *)malloc((size_t)batch * n * sizeof(bm_cfloat));
            double *ref = (double *)malloc((size_t)batch * n * 2u * sizeof(double));
            fill_f32((float *)in, (size_t)batch * n * 2u, 100u + n + (uint64_t)dir * 7u);
            memcpy(ip, in, (size_t)batch * n * sizeof(bm_cfloat));

            CHECK(bm_cpu_fft_run(p, in, out) == BM_OK, "run 1D %u", n);
            CHECK(bm_cpu_fft_run(p, ip, ip) == BM_OK, "run in-place 1D %u", n);
            for (uint32_t b = 0; b < batch; b++) {
                naive_dft_1d(in + (size_t)b * n, ref + (size_t)b * n * 2u, n,
                             (bm_fft_dir)dir, sc);
            }
            err_stats e1 = compare_f32_d64((const float *)out, ref, (size_t)batch * n * 2u);
            err_stats e2 = compare_f32_f32((const float *)ip, (const float *)out, (size_t)batch * n * 2u);
            CHECK(e1.non_finite == 0 && e1.rel_l2 <= FFT_REL_TOL,
                  "CPU 1D naive N=%u dir=%d rel=%.3e", n, dir, e1.rel_l2);
            CHECK(e2.non_finite == 0 && e2.max_abs <= 1e-6,
                  "CPU 1D in-place N=%u dir=%d max=%.3e", n, dir, e2.max_abs);
            free(in); free(out); free(ip); free(ref);
            bm_cpu_fft_free(p);
        }
    }

    // 1D R2C and C2R naive exactness across N = 16..1024
    for (size_t i = 0; i < sizeof(ns) / sizeof(ns[0]); i++) {
        uint32_t n = ns[i];
        uint32_t m = n / 2u;
        bm_fft_desc df = {1, n, 1, 2, BM_FFT_R2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_fft_desc di = {1, n, 1, 2, BM_FFT_C2R, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
        bm_fft_desc du = {1, n, 1, 2, BM_FFT_C2R, BM_FFT_INVERSE, BM_FFT_SCALE_NONE};
        bm_cpu_fft *pf = NULL, *pi = NULL, *pu = NULL;
        CHECK(bm_cpu_fft_create(&df, 0, &pf) == BM_OK, "create R2C %u", n);
        CHECK(bm_cpu_fft_create(&di, 0, &pi) == BM_OK, "create C2R %u", n);
        CHECK(bm_cpu_fft_create(&du, 0, &pu) == BM_OK, "create C2R unscaled %u", n);

        float *x = (float *)malloc(2u * n * sizeof(float));
        bm_cfloat *cx = (bm_cfloat *)calloc(n, sizeof(bm_cfloat));
        bm_cfloat *spec = (bm_cfloat *)malloc(2u * (m + 1u) * sizeof(bm_cfloat));
        float *y = (float *)malloc(2u * n * sizeof(float));
        float *yu = (float *)malloc(2u * n * sizeof(float));
        double *ref = (double *)malloc(n * 2u * sizeof(double));
        fill_f32(x, 2u * n, 500u + n);

        CHECK(bm_cpu_fft_run(pf, x, spec) == BM_OK, "run R2C %u", n);
        CHECK(bm_cpu_fft_run(pi, spec, y) == BM_OK, "run C2R %u", n);
        CHECK(bm_cpu_fft_run(pu, spec, yu) == BM_OK, "run C2R unscaled %u", n);

        for (uint32_t b = 0; b < 2u; b++) {
            for (uint32_t j = 0; j < n; j++) {
                cx[j].re = x[b * n + j];
                cx[j].im = 0.0f;
            }
            naive_dft_1d(cx, ref, n, BM_FFT_FORWARD, BM_FFT_SCALE_NONE);
            err_stats ef = compare_f32_d64((const float *)(spec + b * (m + 1u)),
                                           ref, (m + 1u) * 2u);
            CHECK(ef.non_finite == 0 && ef.rel_l2 <= FFT_REL_TOL,
                  "CPU R2C naive N=%u b=%u rel=%.3e", n, b, ef.rel_l2);
        }
        err_stats er = compare_f32_f32(y, x, 2u * n);
        CHECK(er.non_finite == 0 && er.rel_l2 <= FFT_REL_TOL,
              "CPU R2C->C2R N=%u rel=%.3e", n, er.rel_l2);
        double *x_scaled = (double *)malloc(2u * n * sizeof(double));
        for (size_t j = 0; j < 2u * n; j++) {
            x_scaled[j] = (double)x[j] * (double)n;
        }
        err_stats eu = compare_f32_d64(yu, x_scaled, 2u * n);
        CHECK(eu.non_finite == 0 && eu.rel_l2 <= FFT_REL_TOL,
              "CPU C2R unscaled N=%u rel=%.3e", n, eu.rel_l2);

        free(x); free(cx); free(spec); free(y); free(yu); free(ref); free(x_scaled);
        bm_cpu_fft_free(pf); bm_cpu_fft_free(pi); bm_cpu_fft_free(pu);
    }

    // 2D C2C naive exactness: 16x16, 32x64, 64x32, 64x64
    uint32_t d2[][2] = {{16, 16}, {32, 64}, {64, 32}, {64, 64}};
    for (size_t i = 0; i < sizeof(d2) / sizeof(d2[0]); i++) {
        uint32_t h = d2[i][0], w = d2[i][1];
        size_t hw = (size_t)h * w;
        bm_fft_desc df = {2, h, w, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_fft_desc di = {2, h, w, 1, BM_FFT_C2C, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
        bm_cpu_fft *pf = NULL, *pi = NULL;
        CHECK(bm_cpu_fft_create(&df, 0, &pf) == BM_OK, "create 2D %ux%u", h, w);
        CHECK(bm_cpu_fft_create(&di, 0, &pi) == BM_OK, "create 2D inv %ux%u", h, w);
        bm_cfloat *in = (bm_cfloat *)malloc(hw * sizeof(bm_cfloat));
        bm_cfloat *out = (bm_cfloat *)malloc(hw * sizeof(bm_cfloat));
        bm_cfloat *back = (bm_cfloat *)malloc(hw * sizeof(bm_cfloat));
        double *ref = (double *)malloc(hw * 2u * sizeof(double));
        fill_f32((float *)in, hw * 2u, 900u + h * 17u + w);

        CHECK(bm_cpu_fft_run(pf, in, out) == BM_OK, "run 2D %ux%u", h, w);
        naive_dft_2d(in, ref, h, w, BM_FFT_FORWARD, BM_FFT_SCALE_NONE);
        err_stats ef = compare_f32_d64((const float *)out, ref, hw * 2u);
        CHECK(ef.non_finite == 0 && ef.rel_l2 <= FFT_REL_TOL,
              "CPU 2D naive %ux%u rel=%.3e", h, w, ef.rel_l2);

        CHECK(bm_cpu_fft_run(pi, out, back) == BM_OK, "run 2D inv %ux%u", h, w);
        err_stats eb = compare_f32_f32((const float *)back, (const float *)in, hw * 2u);
        CHECK(eb.non_finite == 0 && eb.rel_l2 <= FFT_REL_TOL,
              "CPU 2D fwd->inv %ux%u rel=%.3e", h, w, eb.rel_l2);

        free(in); free(out); free(back); free(ref);
        bm_cpu_fft_free(pf); bm_cpu_fft_free(pi);
    }
}

static void test_cpu_large_and_invariants(void) {
    // 1D C2C large vDSP64 parity + Parseval + 1T vs MT + in-place
    struct { uint32_t b, n; } c1[] = {
        {1, 4096}, {1, 8192}, {1, 65536}, {1, 1048576}, {64, 4096}
    };
    for (size_t i = 0; i < sizeof(c1) / sizeof(c1[0]); i++) {
        uint32_t b = c1[i].b, n = c1[i].n;
        size_t tot = (size_t)b * n;
        bm_fft_desc df = {1, n, 1, b, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_fft_desc di = {1, n, 1, b, BM_FFT_C2C, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
        bm_cpu_fft *pmt = NULL, *p1t = NULL, *pinv = NULL;
        CHECK(bm_cpu_fft_create(&df, 0, &pmt) == BM_OK, "create MT %ux%u", b, n);
        CHECK(bm_cpu_fft_create(&df, 1, &p1t) == BM_OK, "create 1T %ux%u", b, n);
        CHECK(bm_cpu_fft_create(&di, 0, &pinv) == BM_OK, "create inv %ux%u", b, n);

        bm_cfloat *in = (bm_cfloat *)malloc(tot * sizeof(bm_cfloat));
        bm_cfloat *omt = (bm_cfloat *)malloc(tot * sizeof(bm_cfloat));
        bm_cfloat *o1t = (bm_cfloat *)malloc(tot * sizeof(bm_cfloat));
        bm_cfloat *back = (bm_cfloat *)malloc(tot * sizeof(bm_cfloat));
        double *ref = (double *)malloc(tot * 2u * sizeof(double));
        fill_f32((float *)in, tot * 2u, 2000u + n + b);

        CHECK(bm_cpu_fft_run(pmt, in, omt) == BM_OK, "run MT %ux%u", b, n);
        CHECK(bm_cpu_fft_run(p1t, in, o1t) == BM_OK, "run 1T %ux%u", b, n);
        vdsp_ref_1d_c2c(in, ref, b, n, BM_FFT_FORWARD, BM_FFT_SCALE_NONE);
        err_stats ev = compare_f32_d64((const float *)omt, ref, tot * 2u);
        err_stats e1m = compare_f32_f32((const float *)omt, (const float *)o1t, tot * 2u);
        CHECK(ev.non_finite == 0 && ev.rel_l2 <= FFT_REL_TOL,
              "CPU vDSP64 %ux%u rel=%.3e", b, n, ev.rel_l2);
        CHECK(e1m.non_finite == 0 && e1m.rel_l2 <= 1e-6,
              "CPU 1T vs MT %ux%u rel=%.3e", b, n, e1m.rel_l2);

        // Parseval energy conservation: sum |X|^2 == N * sum |x|^2
        double e_in = 0.0, e_out = 0.0;
        for (size_t j = 0; j < tot * 2u; j++) {
            e_in += (double)((const float *)in)[j] * ((const float *)in)[j];
            e_out += (double)((const float *)omt)[j] * ((const float *)omt)[j];
        }
        double parseval_rel = fabs(e_out - (double)n * e_in) / ((double)n * e_in);
        CHECK(parseval_rel <= FFT_REL_TOL, "Parseval %ux%u rel=%.3e", b, n, parseval_rel);

        // Forward + Inverse invertibility (in-place on back)
        memcpy(back, omt, tot * sizeof(bm_cfloat));
        CHECK(bm_cpu_fft_run(pinv, back, back) == BM_OK, "inv in-place %ux%u", b, n);
        err_stats eb = compare_f32_f32((const float *)back, (const float *)in, tot * 2u);
        CHECK(eb.non_finite == 0 && eb.rel_l2 <= FFT_REL_TOL,
              "CPU fwd->inv %ux%u rel=%.3e", b, n, eb.rel_l2);

        free(in); free(omt); free(o1t); free(back); free(ref);
        bm_cpu_fft_free(pmt); bm_cpu_fft_free(p1t); bm_cpu_fft_free(pinv);
    }

    // Large CPU R2C/C2R + 2D 512x512 + bm_cpu_fft_run_range canary check
    {
        uint32_t n = 131072u, m = n / 2u;
        bm_fft_desc df = {1, n, 1, 1, BM_FFT_R2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_fft_desc di = {1, n, 1, 1, BM_FFT_C2R, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
        bm_cpu_fft *pf = NULL, *pi = NULL;
        CHECK(bm_cpu_fft_create(&df, 0, &pf) == BM_OK, "create CPU R2C 131072");
        CHECK(bm_cpu_fft_create(&di, 0, &pi) == BM_OK, "create CPU C2R 131072");
        float *x = (float *)malloc(n * sizeof(float));
        bm_cfloat *sp = (bm_cfloat *)malloc((m + 1u) * sizeof(bm_cfloat));
        float *y = (float *)malloc(n * sizeof(float));
        double *ref = (double *)malloc((m + 1u) * 2u * sizeof(double));
        fill_f32(x, n, 3001u);
        CHECK(bm_cpu_fft_run(pf, x, sp) == BM_OK, "run CPU R2C 131072");
        vdsp_ref_1d_r2c(x, ref, 1, n, BM_FFT_SCALE_NONE);
        err_stats ef = compare_f32_d64((const float *)sp, ref, (m + 1u) * 2u);
        CHECK(ef.non_finite == 0 && ef.rel_l2 <= FFT_REL_TOL,
              "CPU R2C 131072 rel=%.3e", ef.rel_l2);
        CHECK(bm_cpu_fft_run(pi, sp, y) == BM_OK, "run CPU C2R 131072");
        err_stats eb = compare_f32_f32(y, x, n);
        CHECK(eb.non_finite == 0 && eb.rel_l2 <= FFT_REL_TOL,
              "CPU C2R 131072 rel=%.3e", eb.rel_l2);
        free(x); free(sp); free(y); free(ref);
        bm_cpu_fft_free(pf); bm_cpu_fft_free(pi);
    }

    // CPU 2D 512x512 vDSP64 parity
    {
        uint32_t h = 512, w = 512;
        size_t hw = (size_t)h * w;
        bm_fft_desc d = {2, h, w, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_cpu_fft *p = NULL;
        CHECK(bm_cpu_fft_create(&d, 0, &p) == BM_OK, "create CPU 2D 512");
        bm_cfloat *in = (bm_cfloat *)malloc(hw * sizeof(bm_cfloat));
        bm_cfloat *out = (bm_cfloat *)malloc(hw * sizeof(bm_cfloat));
        double *ref = (double *)malloc(hw * 2u * sizeof(double));
        fill_f32((float *)in, hw * 2u, 4001u);
        CHECK(bm_cpu_fft_run(p, in, out) == BM_OK, "run CPU 2D 512");
        vdsp_ref_2d_c2c(in, ref, 1, h, w, BM_FFT_FORWARD, BM_FFT_SCALE_NONE);
        err_stats e = compare_f32_d64((const float *)out, ref, hw * 2u);
        CHECK(e.non_finite == 0 && e.rel_l2 <= FFT_REL_TOL,
              "CPU 2D 512x512 rel=%.3e", e.rel_l2);
        free(in); free(out); free(ref);
        bm_cpu_fft_free(p);
    }

    // bm_cpu_fft_run_range sub-slice parity with guard canaries
    {
        bm_fft_desc d = {1, 256, 1, 12, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_cpu_fft *p = NULL;
        CHECK(bm_cpu_fft_create(&d, 0, &p) == BM_OK, "create range plan");
        bm_cfloat *in = (bm_cfloat *)malloc(12u * 256u * sizeof(bm_cfloat));
        bm_cfloat *full = (bm_cfloat *)malloc(12u * 256u * sizeof(bm_cfloat));
        bm_cfloat *part = (bm_cfloat *)malloc(12u * 256u * sizeof(bm_cfloat));
        fill_f32((float *)in, 12u * 256u * 2u, 5001u);
        for (size_t i = 0; i < 12u * 256u; i++) {
            part[i].re = 777.0f;
            part[i].im = -777.0f;
        }
        CHECK(bm_cpu_fft_run(p, in, full) == BM_OK, "run full");
        CHECK(bm_cpu_fft_run_range(p, in, part, 3u, 5u) == BM_OK, "run range 3..8");
        err_stats e = compare_f32_f32((const float *)(part + 3u * 256u),
                                      (const float *)(full + 3u * 256u),
                                      5u * 256u * 2u);
        CHECK(e.non_finite == 0 && e.max_abs == 0.0, "range slice exact");
        for (size_t i = 0; i < 3u * 256u; i++) {
            CHECK(part[i].re == 777.0f && part[i].im == -777.0f, "canary before");
        }
        for (size_t i = 8u * 256u; i < 12u * 256u; i++) {
            CHECK(part[i].re == 777.0f && part[i].im == -777.0f, "canary after");
        }
        free(in); free(full); free(part);
        bm_cpu_fft_free(p);
    }
}

typedef struct cpu_tsan_arg {
    bm_cpu_fft *plan;
    const bm_cfloat *in;
    const double *ref;
    size_t elems;
    int tid;
    int failed;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg) {
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    bm_cfloat *out = (bm_cfloat *)malloc(a->elems * sizeof(bm_cfloat));
    for (int it = 0; it < 6; it++) {
        bm_status st = bm_cpu_fft_run(a->plan, a->in, out);
        if (st != BM_OK) {
            a->failed = 1;
            break;
        }
        err_stats e = compare_f32_d64((const float *)out, a->ref, a->elems * 2u);
        if (e.non_finite != 0 || e.rel_l2 > FFT_REL_TOL) {
            a->failed = 1;
            break;
        }
    }
    free(out);
    return NULL;
}

static void test_cpu_concurrency_tsan(void) {
    // Test shared-handle concurrency on BOTH Stockham (16x4096) and Bailey (1x16384)
    bm_fft_desc descs[2] = {
        {1, 4096, 1, 16, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 16384, 1, 1, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
    };
    for (int k = 0; k < 2; k++) {
        bm_cpu_fft *p = NULL;
        CHECK(bm_cpu_fft_create(&descs[k], 0, &p) == BM_OK, "tsan cpu create %d", k);
        size_t elems = (size_t)descs[k].batch * descs[k].n0;
        bm_cfloat *in = (bm_cfloat *)malloc(elems * sizeof(bm_cfloat));
        double *ref = (double *)malloc(elems * 2u * sizeof(double));
        fill_f32((float *)in, elems * 2u, 6000u + (uint64_t)k);
        vdsp_ref_1d_c2c(in, ref, descs[k].batch, descs[k].n0,
                        BM_FFT_FORWARD, BM_FFT_SCALE_NONE);

        pthread_t th[4];
        cpu_tsan_arg args[4];
        for (int t = 0; t < 4; t++) {
            args[t] = (cpu_tsan_arg){p, in, ref, elems, t, 0};
            CHECK(pthread_create(&th[t], NULL, cpu_tsan_worker, &args[t]) == 0,
                  "pthread_create %d", t);
        }
        for (int t = 0; t < 4; t++) {
            pthread_join(th[t], NULL);
            CHECK(args[t].failed == 0, "cpu tsan worker %d case %d", t, k);
        }
        free(in); free(ref);
        bm_cpu_fft_free(p);
    }
}

// ---------------------------------------------------------------------------
// HW Tests (Metal GPU, MPSGraph parity, Hetero, Private buffers, TSan stress)
// ---------------------------------------------------------------------------

static void check_gpu_1d_c2c(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             uint32_t batch, uint32_t n, bm_fft_dir dir,
                             bm_fft_scale scale, int test_inplace,
                             int test_offset) {
    bm_fft_desc d = {1, n, 1, batch, BM_FFT_C2C, dir, scale};
    bm_gpu_fft *p = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &d, &p,
                            msg, sizeof(msg)) == BM_OK,
          "gpu create 1D %ux%u: %s", batch, n, msg);
    CHECK(bm_gpu_fft_prepare(p, BM_FFT_GPU, msg, sizeof(msg)) == BM_OK,
          "gpu prepare 1D %ux%u: %s", batch, n, msg);

    size_t bytes = bm_fft_input_bytes(&d);
    id<MTLBuffer> bi = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    fill_f32((float *)bi.contents, bytes / 4u, 7000u + n + batch * 13u + (uint64_t)dir);
    memset(bo.contents, 0, bytes);

    double gpu_ns = 0.0;
    CHECK(bm_gpu_fft_run(p, (__bridge void *)bi, (__bridge void *)bo,
                         BM_FFT_GPU, &gpu_ns) == BM_OK,
          "gpu run 1D %ux%u", batch, n);
    CHECK(gpu_ns > 0.0, "gpu_ns positive %ux%u", batch, n);

    double *ref = (double *)malloc((size_t)batch * n * 2u * sizeof(double));
    vdsp_ref_1d_c2c((const bm_cfloat *)bi.contents, ref, batch, n, dir, scale);
    err_stats e = compare_f32_d64((const float *)bo.contents, ref,
                                  (size_t)batch * n * 2u);
    CHECK(e.non_finite == 0 && e.rel_l2 <= FFT_REL_TOL,
          "GPU 1D %ux%u dir=%d sc=%d rel=%.3e", batch, n, dir, scale, e.rel_l2);

    if (test_inplace) {
        id<MTLBuffer> bip = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        memcpy(bip.contents, bi.contents, bytes);
        CHECK(bm_gpu_fft_run(p, (__bridge void *)bip, (__bridge void *)bip,
                             BM_FFT_GPU, NULL) == BM_OK,
              "gpu in-place 1D %ux%u", batch, n);
        err_stats eip = compare_f32_d64((const float *)bip.contents, ref,
                                        (size_t)batch * n * 2u);
        CHECK(eip.non_finite == 0 && eip.rel_l2 <= FFT_REL_TOL,
              "GPU 1D in-place %ux%u rel=%.3e", batch, n, eip.rel_l2);
    }

    if (test_offset) {
        const size_t pre = 260u; // non-zero 4-byte-aligned offset
        const size_t post = 128u;
        id<MTLBuffer> bi2 = [dev newBufferWithLength:pre + bytes + post
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo2 = [dev newBufferWithLength:pre + bytes + post
                                             options:MTLResourceStorageModeShared];
        memset(bi2.contents, 0x5A, pre + bytes + post);
        memset(bo2.contents, 0x7F, pre + bytes + post);
        memcpy((uint8_t *)bi2.contents + pre, bi.contents, bytes);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_fft_encode(p, (__bridge void *)cb, (__bridge void *)bi2, pre,
                                (__bridge void *)bo2, pre) == BM_OK,
              "gpu encode offset %ux%u", batch, n);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "encode cb ok");

        err_stats eo = compare_f32_d64((const float *)((uint8_t *)bo2.contents + pre),
                                       ref, (size_t)batch * n * 2u);
        CHECK(eo.non_finite == 0 && eo.rel_l2 <= FFT_REL_TOL,
              "GPU 1D offset %ux%u rel=%.3e", batch, n, eo.rel_l2);
        const uint8_t *raw = (const uint8_t *)bo2.contents;
        int canary_ok = 1;
        for (size_t i = 0; i < pre; i++) {
            if (raw[i] != 0x7F) canary_ok = 0;
        }
        for (size_t i = pre + bytes; i < pre + bytes + post; i++) {
            if (raw[i] != 0x7F) canary_ok = 0;
        }
        CHECK(canary_ok, "GPU offset canaries %ux%u", batch, n);
    }

    free(ref);
    bm_gpu_fft_free(p);
}

static void test_gpu_1d_tiers(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    uint32_t ns[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096,
                     8192, 16384, 65536, 262144, 1048576, 4194304};
    for (size_t i = 0; i < sizeof(ns) / sizeof(ns[0]); i++) {
        uint32_t n = ns[i];
        int do_off = (n == 16 || n == 1024 || n == 4096 || n == 16384 || n == 65536);
        check_gpu_1d_c2c(dev, q, 1, n, BM_FFT_FORWARD, BM_FFT_SCALE_NONE,
                         n <= 1048576, do_off);
    }
    check_gpu_1d_c2c(dev, q, 16, 128, BM_FFT_FORWARD, BM_FFT_SCALE_NONE, 1, 1);
    check_gpu_1d_c2c(dev, q, 64, 4096, BM_FFT_FORWARD, BM_FFT_SCALE_NONE, 1, 0);
    check_gpu_1d_c2c(dev, q, 32, 16384, BM_FFT_FORWARD, BM_FFT_SCALE_NONE, 1, 0);
    check_gpu_1d_c2c(dev, q, 4, 4096, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N, 1, 0);
    check_gpu_1d_c2c(dev, q, 2, 65536, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N, 1, 0);
    check_gpu_1d_c2c(dev, q, 2, 65536, BM_FFT_INVERSE, BM_FFT_SCALE_NONE, 0, 0);
}

static void test_gpu_r2c_c2r(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    struct { uint32_t b, n; } cases[] = {
        {4, 16}, {4, 32}, {4, 64}, {4, 128}, {4, 256}, {4, 512},
        {4, 1024}, {4, 2048}, {4, 4096}, {4, 8192},
        {2, 16384},  // Bailey path for N=16384
        {24, 16384}, // Split-exchange single-pass fft_r2c_16384 path
        {2, 131072}, {1, 2097152}
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        uint32_t b = cases[i].b, n = cases[i].n, m = n / 2u;
        bm_fft_desc df = {1, n, 1, b, BM_FFT_R2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_fft_desc di = {1, n, 1, b, BM_FFT_C2R, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
        bm_gpu_fft *pf = NULL, *pi = NULL;
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &df, &pf, NULL, 0) == BM_OK,
              "gpu R2C create %ux%u", b, n);
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &di, &pi, NULL, 0) == BM_OK,
              "gpu C2R create %ux%u", b, n);

        id<MTLBuffer> bx = [dev newBufferWithLength:bm_fft_input_bytes(&df)
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [dev newBufferWithLength:bm_fft_output_bytes(&df)
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:bm_fft_output_bytes(&di)
                                            options:MTLResourceStorageModeShared];
        fill_f32((float *)bx.contents, (size_t)b * n, 8000u + n + b);

        CHECK(bm_gpu_fft_run(pf, (__bridge void *)bx, (__bridge void *)bs,
                             BM_FFT_GPU, NULL) == BM_OK,
              "gpu R2C run %ux%u", b, n);
        CHECK(bm_gpu_fft_run(pi, (__bridge void *)bs, (__bridge void *)by,
                             BM_FFT_GPU, NULL) == BM_OK,
              "gpu C2R run %ux%u", b, n);

        double *ref = (double *)malloc((size_t)b * (m + 1u) * 2u * sizeof(double));
        vdsp_ref_1d_r2c((const float *)bx.contents, ref, b, n, BM_FFT_SCALE_NONE);
        err_stats ef = compare_f32_d64((const float *)bs.contents, ref,
                                       (size_t)b * (m + 1u) * 2u);
        err_stats eb = compare_f32_f32((const float *)by.contents,
                                       (const float *)bx.contents,
                                       (size_t)b * n);
        CHECK(ef.non_finite == 0 && ef.rel_l2 <= FFT_REL_TOL,
              "GPU R2C %ux%u rel=%.3e", b, n, ef.rel_l2);
        CHECK(eb.non_finite == 0 && eb.rel_l2 <= FFT_REL_TOL,
              "GPU R2C->C2R %ux%u rel=%.3e", b, n, eb.rel_l2);

        free(ref);
        bm_gpu_fft_free(pf);
        bm_gpu_fft_free(pi);
    }

    // Unscaled C2R check (N=4096 and N=16384)
    uint32_t uns[] = {4096, 16384};
    for (int k = 0; k < 2; k++) {
        uint32_t n = uns[k];
        bm_fft_desc df = {1, n, 1, 2, BM_FFT_R2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_fft_desc du = {1, n, 1, 2, BM_FFT_C2R, BM_FFT_INVERSE, BM_FFT_SCALE_NONE};
        bm_gpu_fft *pf = NULL, *pu = NULL;
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &df, &pf, NULL, 0) == BM_OK, "unscaled R2C");
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &du, &pu, NULL, 0) == BM_OK, "unscaled C2R");
        id<MTLBuffer> bx = [dev newBufferWithLength:bm_fft_input_bytes(&df) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [dev newBufferWithLength:bm_fft_output_bytes(&df) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:bm_fft_output_bytes(&du) options:MTLResourceStorageModeShared];
        fill_f32((float *)bx.contents, 2u * n, 8500u + n);
        CHECK(bm_gpu_fft_run(pf, (__bridge void *)bx, (__bridge void *)bs, BM_FFT_GPU, NULL) == BM_OK, "run R2C");
        CHECK(bm_gpu_fft_run(pu, (__bridge void *)bs, (__bridge void *)by, BM_FFT_GPU, NULL) == BM_OK, "run C2R unscaled");
        double *ref = (double *)malloc(2u * n * sizeof(double));
        const float *px = (const float *)bx.contents;
        for (size_t i = 0; i < 2u * n; i++) ref[i] = (double)px[i] * (double)n;
        err_stats eu = compare_f32_d64((const float *)by.contents, ref, 2u * n);
        CHECK(eu.non_finite == 0 && eu.rel_l2 <= FFT_REL_TOL, "GPU C2R unscaled N=%u rel=%.3e", n, eu.rel_l2);
        free(ref);
        bm_gpu_fft_free(pf); bm_gpu_fft_free(pu);
    }
}

static void test_gpu_2d(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    struct { uint32_t b, h, w; } cases[] = {
        {1, 16, 16}, {1, 64, 128}, {1, 256, 256}, {1, 512, 512},
        {1, 1024, 1024}, {1, 2048, 2048}, {1, 4096, 4096},
        {1, 4096, 64}, {1, 64, 4096}, {8, 256, 256}
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        uint32_t b = cases[i].b, h = cases[i].h, w = cases[i].w;
        size_t tot = (size_t)b * h * w;
        bm_fft_desc df = {2, h, w, b, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_fft_desc di = {2, h, w, b, BM_FFT_C2C, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
        bm_gpu_fft *pf = NULL, *pi = NULL;
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &df, &pf, NULL, 0) == BM_OK,
              "gpu 2D create %ux%ux%u", b, h, w);
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &di, &pi, NULL, 0) == BM_OK,
              "gpu 2D inv create %ux%ux%u", b, h, w);

        size_t bytes = bm_fft_input_bytes(&df);
        id<MTLBuffer> bx = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        fill_f32((float *)bx.contents, tot * 2u, 9000u + h * 31u + w + b);

        CHECK(bm_gpu_fft_run(pf, (__bridge void *)bx, (__bridge void *)bf,
                             BM_FFT_GPU, NULL) == BM_OK,
              "gpu 2D fwd %ux%ux%u", b, h, w);
        CHECK(bm_gpu_fft_run(pi, (__bridge void *)bf, (__bridge void *)by,
                             BM_FFT_GPU, NULL) == BM_OK,
              "gpu 2D inv %ux%ux%u", b, h, w);

        err_stats eb = compare_f32_f32((const float *)by.contents,
                                       (const float *)bx.contents, tot * 2u);
        CHECK(eb.non_finite == 0 && eb.rel_l2 <= FFT_REL_TOL,
              "GPU 2D fwd->inv %ux%ux%u rel=%.3e", b, h, w, eb.rel_l2);

        if (tot <= 4194304u) {
            double *ref = (double *)malloc(tot * 2u * sizeof(double));
            vdsp_ref_2d_c2c((const bm_cfloat *)bx.contents, ref, b, h, w,
                            BM_FFT_FORWARD, BM_FFT_SCALE_NONE);
            err_stats ef = compare_f32_d64((const float *)bf.contents, ref, tot * 2u);
            CHECK(ef.non_finite == 0 && ef.rel_l2 <= FFT_REL_TOL,
                  "GPU 2D vDSP64 %ux%ux%u rel=%.3e", b, h, w, ef.rel_l2);
            free(ref);
        }

        // In-place 2D check on 512x512 and 4096x64
        if ((h == 512 && w == 512) || (h == 4096 && w == 64)) {
            id<MTLBuffer> bip = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            memcpy(bip.contents, bx.contents, bytes);
            CHECK(bm_gpu_fft_run(pf, (__bridge void *)bip, (__bridge void *)bip,
                                 BM_FFT_GPU, NULL) == BM_OK,
                  "gpu 2D in-place %ux%u", h, w);
            err_stats eip = compare_f32_f32((const float *)bip.contents,
                                            (const float *)bf.contents, tot * 2u);
            CHECK(eip.non_finite == 0 && eip.rel_l2 <= 1e-6,
                  "GPU 2D in-place %ux%u rel=%.3e", h, w, eip.rel_l2);
        }

        bm_gpu_fft_free(pf);
        bm_gpu_fft_free(pi);
    }
}

static void run_mpsgraph_single(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                MPSGraph *graph, MPSGraphTensor *in_t,
                                MPSGraphTensor *out_t, id<MTLBuffer> in_b,
                                NSArray<NSNumber *> *in_shape,
                                MPSDataType in_dt, id<MTLBuffer> out_b,
                                NSArray<NSNumber *> *out_shape,
                                MPSDataType out_dt) {
    MPSGraphTensorData *in_td = [[MPSGraphTensorData alloc] initWithMTLBuffer:in_b
                                                                        shape:in_shape
                                                                     dataType:in_dt];
    MPSGraphTensorData *out_td = [[MPSGraphTensorData alloc] initWithMTLBuffer:out_b
                                                                         shape:out_shape
                                                                      dataType:out_dt];
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferWithCommandBuffer:[q commandBuffer]];
    [graph encodeToCommandBuffer:mcb
                           feeds:@{in_t : in_td}
                targetOperations:nil
               resultsDictionary:@{out_t : out_td}
             executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];
    CHECK(mcb.status == MTLCommandBufferStatusCompleted, "MPSGraph CB completed");
    (void)dev;
}

static void test_mpsgraph_parity(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    // 1. 1D C2C forward & inverse (4x1024)
    {
        uint32_t b = 4, n = 1024;
        bm_fft_desc df = {1, n, 1, b, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_fft_desc di = {1, n, 1, b, BM_FFT_C2C, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
        bm_gpu_fft *pf = NULL, *pi = NULL;
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &df, &pf, NULL, 0) == BM_OK, "mps 1D fwd");
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &di, &pi, NULL, 0) == BM_OK, "mps 1D inv");
        size_t bytes = bm_fft_input_bytes(&df);
        id<MTLBuffer> bx = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo_ours = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo_mps = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        fill_f32((float *)bx.contents, (size_t)b * n * 2u, 11001u);

        CHECK(bm_gpu_fft_run(pf, (__bridge void *)bx, (__bridge void *)bo_ours, BM_FFT_GPU, NULL) == BM_OK, "ours 1D");
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sh = @[@(b), @(n)];
        MPSGraphTensor *t_in = [g placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"x"];
        MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
        fd.inverse = NO;
        fd.scalingMode = MPSGraphFFTScalingModeNone;
        MPSGraphTensor *t_out = [g fastFourierTransformWithTensor:t_in axes:@[@1] descriptor:fd name:@"fft"];
        run_mpsgraph_single(dev, q, g, t_in, t_out, bx, sh, MPSDataTypeComplexFloat32,
                            bo_mps, sh, MPSDataTypeComplexFloat32);
        err_stats e = compare_f32_f32((const float *)bo_ours.contents,
                                      (const float *)bo_mps.contents, (size_t)b * n * 2u);
        CHECK(e.non_finite == 0 && e.rel_l2 <= FFT_REL_TOL,
              "MPSGraph 1D C2C fwd parity rel=%.3e", e.rel_l2);

        // Inverse scaled
        id<MTLBuffer> bi_ours = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bi_mps = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        CHECK(bm_gpu_fft_run(pi, (__bridge void *)bo_ours, (__bridge void *)bi_ours, BM_FFT_GPU, NULL) == BM_OK, "ours 1D inv");
        MPSGraph *gi = [[MPSGraph alloc] init];
        MPSGraphTensor *ti_in = [gi placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"x"];
        MPSGraphFFTDescriptor *fdi = [MPSGraphFFTDescriptor descriptor];
        fdi.inverse = YES;
        fdi.scalingMode = MPSGraphFFTScalingModeSize;
        MPSGraphTensor *ti_out = [gi fastFourierTransformWithTensor:ti_in axes:@[@1] descriptor:fdi name:@"ifft"];
        run_mpsgraph_single(dev, q, gi, ti_in, ti_out, bo_ours, sh, MPSDataTypeComplexFloat32,
                            bi_mps, sh, MPSDataTypeComplexFloat32);
        err_stats ei = compare_f32_f32((const float *)bi_ours.contents,
                                       (const float *)bi_mps.contents, (size_t)b * n * 2u);
        CHECK(ei.non_finite == 0 && ei.rel_l2 <= FFT_REL_TOL,
              "MPSGraph 1D C2C inv parity rel=%.3e", ei.rel_l2);

        bm_gpu_fft_free(pf); bm_gpu_fft_free(pi);
    }

    // 2. 1D R2C & C2R parity (4x1024)
    {
        uint32_t b = 4, n = 1024, m = n / 2u;
        bm_fft_desc df = {1, n, 1, b, BM_FFT_R2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_fft_desc di = {1, n, 1, b, BM_FFT_C2R, BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
        bm_gpu_fft *pf = NULL, *pi = NULL;
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &df, &pf, NULL, 0) == BM_OK, "mps R2C");
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &di, &pi, NULL, 0) == BM_OK, "mps C2R");
        id<MTLBuffer> bx = [dev newBufferWithLength:bm_fft_input_bytes(&df) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs_ours = [dev newBufferWithLength:bm_fft_output_bytes(&df) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs_mps = [dev newBufferWithLength:bm_fft_output_bytes(&df) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_ours = [dev newBufferWithLength:bm_fft_output_bytes(&di) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_mps = [dev newBufferWithLength:bm_fft_output_bytes(&di) options:MTLResourceStorageModeShared];
        fill_f32((float *)bx.contents, (size_t)b * n, 11002u);

        CHECK(bm_gpu_fft_run(pf, (__bridge void *)bx, (__bridge void *)bs_ours, BM_FFT_GPU, NULL) == BM_OK, "ours R2C");
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sh_r = @[@(b), @(n)];
        NSArray<NSNumber *> *sh_c = @[@(b), @(m + 1u)];
        MPSGraphTensor *t_in = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"x"];
        MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
        fd.inverse = NO;
        fd.scalingMode = MPSGraphFFTScalingModeNone;
        MPSGraphTensor *t_out = [g realToHermiteanFFTWithTensor:t_in axes:@[@1] descriptor:fd name:@"r2c"];
        run_mpsgraph_single(dev, q, g, t_in, t_out, bx, sh_r, MPSDataTypeFloat32,
                            bs_mps, sh_c, MPSDataTypeComplexFloat32);
        err_stats ef = compare_f32_f32((const float *)bs_ours.contents,
                                       (const float *)bs_mps.contents, (size_t)b * (m + 1u) * 2u);
        CHECK(ef.non_finite == 0 && ef.rel_l2 <= FFT_REL_TOL,
              "MPSGraph R2C parity rel=%.3e", ef.rel_l2);

        CHECK(bm_gpu_fft_run(pi, (__bridge void *)bs_ours, (__bridge void *)by_ours, BM_FFT_GPU, NULL) == BM_OK, "ours C2R");
        MPSGraph *gi = [[MPSGraph alloc] init];
        MPSGraphTensor *ti_in = [gi placeholderWithShape:sh_c dataType:MPSDataTypeComplexFloat32 name:@"s"];
        MPSGraphFFTDescriptor *fdi = [MPSGraphFFTDescriptor descriptor];
        fdi.inverse = YES;
        fdi.scalingMode = MPSGraphFFTScalingModeSize;
        MPSGraphTensor *ti_out = [gi HermiteanToRealFFTWithTensor:ti_in axes:@[@1] descriptor:fdi name:@"c2r"];
        run_mpsgraph_single(dev, q, gi, ti_in, ti_out, bs_ours, sh_c, MPSDataTypeComplexFloat32,
                            by_mps, sh_r, MPSDataTypeFloat32);
        err_stats ei = compare_f32_f32((const float *)by_ours.contents,
                                       (const float *)by_mps.contents, (size_t)b * n);
        CHECK(ei.non_finite == 0 && ei.rel_l2 <= FFT_REL_TOL,
              "MPSGraph C2R parity rel=%.3e", ei.rel_l2);

        bm_gpu_fft_free(pf); bm_gpu_fft_free(pi);
    }

    // 3. 2D C2C parity (2x128x128)
    {
        uint32_t b = 2, h = 128, w = 128;
        bm_fft_desc df = {2, h, w, b, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_gpu_fft *pf = NULL;
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &df, &pf, NULL, 0) == BM_OK, "mps 2D");
        size_t bytes = bm_fft_input_bytes(&df);
        id<MTLBuffer> bx = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo_ours = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo_mps = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        fill_f32((float *)bx.contents, (size_t)b * h * w * 2u, 11003u);

        CHECK(bm_gpu_fft_run(pf, (__bridge void *)bx, (__bridge void *)bo_ours, BM_FFT_GPU, NULL) == BM_OK, "ours 2D");
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sh = @[@(b), @(h), @(w)];
        MPSGraphTensor *t_in = [g placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"x"];
        MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
        fd.inverse = NO;
        fd.scalingMode = MPSGraphFFTScalingModeNone;
        MPSGraphTensor *t_out = [g fastFourierTransformWithTensor:t_in axes:@[@1, @2] descriptor:fd name:@"fft2d"];
        run_mpsgraph_single(dev, q, g, t_in, t_out, bx, sh, MPSDataTypeComplexFloat32,
                            bo_mps, sh, MPSDataTypeComplexFloat32);
        err_stats e = compare_f32_f32((const float *)bo_ours.contents,
                                      (const float *)bo_mps.contents, (size_t)b * h * w * 2u);
        CHECK(e.non_finite == 0 && e.rel_l2 <= FFT_REL_TOL,
              "MPSGraph 2D C2C parity rel=%.3e", e.rel_l2);
        bm_gpu_fft_free(pf);
    }
}

static void test_hetero_and_auto(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    bm_fft_desc descs[] = {
        {1, 4096, 1, 64, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 16384, 1, 32, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 4096, 1, 48, BM_FFT_R2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {2, 256, 256, 8, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
    };
    for (size_t i = 0; i < sizeof(descs) / sizeof(descs[0]); i++) {
        bm_fft_desc d = descs[i];
        bm_gpu_fft *p = NULL;
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &d, &p, NULL, 0) == BM_OK,
              "hetero create #%zu", i);
        CHECK(bm_gpu_fft_prepare(p, BM_FFT_HETERO, NULL, 0) == BM_OK,
              "hetero prepare #%zu", i);

        size_t ib = bm_fft_input_bytes(&d), ob = bm_fft_output_bytes(&d);
        id<MTLBuffer> bi = [dev newBufferWithLength:ib options:MTLResourceStorageModeShared];
        id<MTLBuffer> bg = [dev newBufferWithLength:ob options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [dev newBufferWithLength:ob options:MTLResourceStorageModeShared];
        id<MTLBuffer> bh = [dev newBufferWithLength:ob options:MTLResourceStorageModeShared];
        id<MTLBuffer> ba = [dev newBufferWithLength:ob options:MTLResourceStorageModeShared];
        fill_f32((float *)bi.contents, ib / 4u, 12000u + i);

        CHECK(bm_gpu_fft_run(p, (__bridge void *)bi, (__bridge void *)bg, BM_FFT_GPU, NULL) == BM_OK, "gpu #%zu", i);
        CHECK(bm_gpu_fft_run(p, (__bridge void *)bi, (__bridge void *)bc, BM_FFT_CPU, NULL) == BM_OK, "cpu #%zu", i);
        // Run 4 hetero iterations so adaptive calibrator transitions from calibration to steady-state
        for (int it = 0; it < 4; it++) {
            CHECK(bm_gpu_fft_run(p, (__bridge void *)bi, (__bridge void *)bh, BM_FFT_HETERO, NULL) == BM_OK,
                  "hetero #%zu it=%d", i, it);
        }
        CHECK(bm_gpu_fft_run(p, (__bridge void *)bi, (__bridge void *)ba, BM_FFT_AUTO, NULL) == BM_OK, "auto #%zu", i);

        err_stats eg = compare_f32_f32((const float *)bh.contents, (const float *)bg.contents, ob / 4u);
        err_stats ec = compare_f32_f32((const float *)bh.contents, (const float *)bc.contents, ob / 4u);
        err_stats ea = compare_f32_f32((const float *)ba.contents, (const float *)bg.contents, ob / 4u);
        CHECK(eg.non_finite == 0 && eg.rel_l2 <= FFT_REL_TOL, "hetero vs gpu #%zu rel=%.3e", i, eg.rel_l2);
        CHECK(ec.non_finite == 0 && ec.rel_l2 <= FFT_REL_TOL, "hetero vs cpu #%zu rel=%.3e", i, ec.rel_l2);
        CHECK(ea.non_finite == 0 && ea.rel_l2 <= FFT_REL_TOL, "auto vs gpu #%zu rel=%.3e", i, ea.rel_l2);

        bm_gpu_fft_free(p);
    }
}

static void test_gpu_strict_validation_and_private(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    // Test BOTH a tiny (< 16 KiB) buffer (2x64 = 1024 B) AND a larger buffer (8x1024 = 64 KiB)
    bm_fft_desc descs[2] = {
        {1, 64, 1, 2, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
        {1, 1024, 1, 8, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE},
    };
    for (int k = 0; k < 2; k++) {
        bm_fft_desc d = descs[k];
        bm_gpu_fft *p = NULL;
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &d, &p, NULL, 0) == BM_OK,
              "priv create %d", k);
        size_t bytes = bm_fft_input_bytes(&d);
        id<MTLBuffer> sh_in = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> sh_out = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> sh_ref = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> pr_in = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pr_out = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> small_b = [dev newBufferWithLength:bytes - 8u options:MTLResourceStorageModeShared];
        fill_f32((float *)sh_in.contents, bytes / 4u, 13000u + (uint64_t)k);

        // Blit sh_in -> pr_in
        id<MTLCommandBuffer> bcb = [q commandBuffer];
        id<MTLBlitCommandEncoder> be = [bcb blitCommandEncoder];
        [be copyFromBuffer:sh_in sourceOffset:0 toBuffer:pr_in destinationOffset:0 size:bytes];
        [be endEncoding];
        [bcb commit];
        [bcb waitUntilCompleted];

        // Strictly reject private buffers on CPU and HETERO (both in and out combinations!)
        CHECK(bm_gpu_fft_run(p, (__bridge void *)pr_in, (__bridge void *)sh_out, BM_FFT_CPU, NULL) == BM_ERR_ARG,
              "reject priv in on CPU k=%d", k);
        CHECK(bm_gpu_fft_run(p, (__bridge void *)sh_in, (__bridge void *)pr_out, BM_FFT_CPU, NULL) == BM_ERR_ARG,
              "reject priv out on CPU k=%d", k);
        CHECK(bm_gpu_fft_run(p, (__bridge void *)pr_in, (__bridge void *)pr_out, BM_FFT_HETERO, NULL) == BM_ERR_ARG,
              "reject priv on HETERO k=%d", k);
        CHECK(bm_gpu_fft_run(p, (__bridge void *)pr_in, (__bridge void *)sh_out, BM_FFT_HETERO, NULL) == BM_ERR_ARG,
              "reject priv in on HETERO k=%d", k);
        CHECK(bm_gpu_fft_run(p, (__bridge void *)sh_in, (__bridge void *)pr_out, BM_FFT_HETERO, NULL) == BM_ERR_ARG,
              "reject priv out on HETERO k=%d", k);

        // Accept private buffers on GPU and AUTO (fallback to GPU) and match shared reference!
        CHECK(bm_gpu_fft_run(p, (__bridge void *)sh_in, (__bridge void *)sh_ref, BM_FFT_GPU, NULL) == BM_OK,
              "shared ref k=%d", k);
        CHECK(bm_gpu_fft_run(p, (__bridge void *)pr_in, (__bridge void *)pr_out, BM_FFT_GPU, NULL) == BM_OK,
              "priv GPU ok k=%d", k);
        id<MTLCommandBuffer> rb = [q commandBuffer];
        id<MTLBlitCommandEncoder> rbe = [rb blitCommandEncoder];
        [rbe copyFromBuffer:pr_out sourceOffset:0 toBuffer:sh_out destinationOffset:0 size:bytes];
        [rbe endEncoding];
        [rb commit];
        [rb waitUntilCompleted];
        err_stats ep = compare_f32_f32((const float *)sh_out.contents,
                                       (const float *)sh_ref.contents, bytes / 4u);
        CHECK(ep.non_finite == 0 && ep.max_abs == 0.0, "priv GPU exact k=%d", k);

        memset(sh_out.contents, 0, bytes);
        CHECK(bm_gpu_fft_run(p, (__bridge void *)pr_in, (__bridge void *)pr_out, BM_FFT_AUTO, NULL) == BM_OK,
              "priv AUTO fallback ok k=%d", k);
        rb = [q commandBuffer];
        rbe = [rb blitCommandEncoder];
        [rbe copyFromBuffer:pr_out sourceOffset:0 toBuffer:sh_out destinationOffset:0 size:bytes];
        [rbe endEncoding];
        [rb commit];
        [rb waitUntilCompleted];
        err_stats ea = compare_f32_f32((const float *)sh_out.contents,
                                       (const float *)sh_ref.contents, bytes / 4u);
        CHECK(ea.non_finite == 0 && ea.max_abs == 0.0, "priv AUTO exact k=%d", k);

        // Undersized, invalid mode, misaligned offset, partial overlap
        CHECK(bm_gpu_fft_run(p, (__bridge void *)small_b, (__bridge void *)sh_out, BM_FFT_GPU, NULL) == BM_ERR_ARG,
              "undersized in");
        CHECK(bm_gpu_fft_run(p, (__bridge void *)sh_in, (__bridge void *)small_b, BM_FFT_GPU, NULL) == BM_ERR_ARG,
              "undersized out");
        CHECK(bm_gpu_fft_run(p, (__bridge void *)sh_in, (__bridge void *)sh_out, (bm_fft_mode)99, NULL) == BM_ERR_ARG,
              "invalid mode");
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_fft_encode(p, (__bridge void *)cb, (__bridge void *)sh_in, 2,
                                (__bridge void *)sh_out, 0) == BM_ERR_ARG,
              "misaligned in_off");
        CHECK(bm_gpu_fft_encode(p, (__bridge void *)cb, (__bridge void *)sh_in, 0,
                                (__bridge void *)sh_out, 6) == BM_ERR_ARG,
              "misaligned out_off");
        id<MTLBuffer> big = [dev newBufferWithLength:bytes + 64 options:MTLResourceStorageModeShared];
        CHECK(bm_gpu_fft_encode(p, (__bridge void *)cb, (__bridge void *)big, 0,
                                (__bridge void *)big, 32) == BM_ERR_ARG,
              "partial overlap rejected");

        bm_gpu_fft_free(p);
    }

    // R2C in-place rejected on GPU run and encode
    {
        bm_fft_desc dr = {1, 64, 1, 2, BM_FFT_R2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        bm_gpu_fft *pr = NULL;
        CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &dr, &pr, NULL, 0) == BM_OK, "r2c create");
        id<MTLBuffer> b = [dev newBufferWithLength:bm_fft_output_bytes(&dr) options:MTLResourceStorageModeShared];
        CHECK(bm_gpu_fft_run(pr, (__bridge void *)b, (__bridge void *)b, BM_FFT_GPU, NULL) == BM_ERR_ARG,
              "reject R2C in-place run");
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_fft_encode(pr, (__bridge void *)cb, (__bridge void *)b, 0,
                                (__bridge void *)b, 0) == BM_ERR_ARG,
              "reject R2C in-place encode");
        bm_gpu_fft_free(pr);
    }
}

typedef struct gpu_tsan_arg {
    bm_gpu_fft *plan;
    id<MTLBuffer> in_b;
    id<MTLBuffer> out_b;
    const double *ref;
    size_t floats;
    bm_fft_mode mode;
    int failed;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *arg) {
    gpu_tsan_arg *a = (gpu_tsan_arg *)arg;
    @autoreleasepool {
        for (int it = 0; it < 6; it++) {
            double gns = 0.0;
            bm_status st = bm_gpu_fft_run(a->plan, (__bridge void *)a->in_b,
                                          (__bridge void *)a->out_b, a->mode,
                                          (it & 1) ? &gns : NULL);
            if (st != BM_OK) {
                a->failed = 1;
                break;
            }
            err_stats e = compare_f32_d64((const float *)a->out_b.contents,
                                          a->ref, a->floats);
            if (e.non_finite != 0 || e.rel_l2 > FFT_REL_TOL) {
                a->failed = 1;
                break;
            }
        }
    }
    return NULL;
}

static void test_gpu_concurrency_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    bm_fft_desc d = {1, 4096, 1, 16, BM_FFT_C2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
    bm_gpu_fft *p = NULL;
    CHECK(bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q, &d, &p, NULL, 0) == BM_OK,
          "gpu tsan create");
    size_t bytes = bm_fft_input_bytes(&d);
    size_t floats = bytes / 4u;
    id<MTLBuffer> bi = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    fill_f32((float *)bi.contents, floats, 14001u);
    double *ref = (double *)malloc(floats * sizeof(double));
    vdsp_ref_1d_c2c((const bm_cfloat *)bi.contents, ref, d.batch, d.n0,
                    d.dir, d.scale);

    bm_fft_mode modes[4] = {BM_FFT_GPU, BM_FFT_CPU, BM_FFT_HETERO, BM_FFT_AUTO};
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int t = 0; t < 4; t++) {
        id<MTLBuffer> bo = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        args[t] = (gpu_tsan_arg){p, bi, bo, ref, floats, modes[t], 0};
        CHECK(pthread_create(&th[t], NULL, gpu_tsan_worker, &args[t]) == 0,
              "gpu tsan pthread_create %d", t);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].failed == 0, "gpu tsan worker %d mode=%d", t, (int)modes[t]);
    }
    free(ref);
    bm_gpu_fft_free(p);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            test_validation();
            test_cpu_naive_exactness();
            test_cpu_large_and_invariants();
            test_cpu_concurrency_tsan();
        } else {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "SKIP: no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil, "Metal command queue");
            test_gpu_1d_tiers(dev, q);
            test_gpu_r2c_c2r(dev, q);
            test_gpu_2d(dev, q);
            test_mpsgraph_parity(dev, q);
            test_hetero_and_auto(dev, q);
            test_gpu_strict_validation_and_private(dev, q);
            test_gpu_concurrency_tsan(dev, q);
        }
        if (g_failures > 0) {
            fprintf(stderr, "test_fft (%s): %d failure(s)\n",
                    run_hw ? "hw" : "non-hw", g_failures);
            return 1;
        }
        printf("test_fft (%s): PASS\n", run_hw ? "hw" : "non-hw");
        return 0;
    }
}
