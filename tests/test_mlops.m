// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/mlops.h>

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static uint32_t next_u32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline uint16_t f32_to_f16(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static inline uint16_t f32_to_bf16(float v)
{
    uint32_t u;
    memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float read_elem(const void *buf, size_t idx, bm_mlops_dtype dt)
{
    if (dt == BM_MLOPS_F32) {
        return ((const float *)buf)[idx];
    }
    if (dt == BM_MLOPS_F16) {
        return f16_to_f32(((const uint16_t *)buf)[idx]);
    }
    return bf16_to_f32(((const uint16_t *)buf)[idx]);
}

static void write_elem(void *buf, size_t idx, float v, bm_mlops_dtype dt)
{
    if (dt == BM_MLOPS_F32) {
        ((float *)buf)[idx] = v;
    } else if (dt == BM_MLOPS_F16) {
        ((uint16_t *)buf)[idx] = f32_to_f16(v);
    } else {
        ((uint16_t *)buf)[idx] = f32_to_bf16(v);
    }
}

static void fill_rand(void *buf, size_t count, bm_mlops_dtype dt, uint32_t seed,
                      float scale)
{
    uint32_t s = seed | 1u;
    for (size_t i = 0; i < count; i++) {
        int v = (int)(next_u32(&s) >> 21) - 1024;
        write_elem(buf, i, ((float)v / 1024.0f) * scale, dt);
    }
}

static double dtype_tol(bm_mlops_dtype dt, double ref_abs)
{
    if (dt == BM_MLOPS_F32) {
        return 1e-5 + 1e-5 * ref_abs;
    }
    if (dt == BM_MLOPS_F16) {
        return 2e-3 + 2e-3 * ref_abs;
    }
    return 1.5e-2 + 1.5e-2 * ref_abs;
}

// Guarded allocation: 16 bytes of NaN canaries before and after payload.
typedef struct guarded_buf {
    uint8_t *raw;
    uint8_t *data;
    size_t bytes;
} guarded_buf;

static guarded_buf guarded_alloc(size_t bytes)
{
    guarded_buf g = {0};
    g.bytes = bytes;
    g.raw = malloc(bytes + 64u);
    if (g.raw != NULL) {
        memset(g.raw, 0xFF, bytes + 64u);
        g.data = g.raw + 32u;
    }
    return g;
}

static int guarded_check(const guarded_buf *g)
{
    for (size_t i = 0; i < 32u; i++) {
        if (g->raw[i] != 0xFFu || g->raw[32u + g->bytes + i] != 0xFFu) {
            return 0;
        }
    }
    return 1;
}

static void guarded_free(guarded_buf *g)
{
    free(g->raw);
    g->raw = NULL;
    g->data = NULL;
}

// ---------------------------------------------------------------------------
// Double-precision scalar references
// ---------------------------------------------------------------------------

static void ref_rmsnorm(const void *x, const void *w, double *out,
                        uint32_t rows, uint32_t dim, float eps,
                        bm_mlops_dtype dt)
{
    for (uint32_t r = 0; r < rows; r++) {
        double ss = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            double v = read_elem(x, (size_t)r * dim + j, dt);
            ss += v * v;
        }
        double inv = 1.0 / sqrt(ss / (double)dim + (double)eps);
        for (uint32_t j = 0; j < dim; j++) {
            double v = read_elem(x, (size_t)r * dim + j, dt);
            double wv = read_elem(w, j, dt);
            out[(size_t)r * dim + j] = v * inv * wv;
        }
    }
}

static void ref_res_rmsnorm(const void *x, const void *res, const void *w,
                            double *res_out, double *norm_out, uint32_t rows,
                            uint32_t dim, float eps, bm_mlops_dtype dt)
{
    for (uint32_t r = 0; r < rows; r++) {
        double ss = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            size_t idx = (size_t)r * dim + j;
            double s = (double)read_elem(x, idx, dt) +
                       (double)read_elem(res, idx, dt);
            res_out[idx] = s;
            ss += s * s;
        }
        double inv = 1.0 / sqrt(ss / (double)dim + (double)eps);
        for (uint32_t j = 0; j < dim; j++) {
            size_t idx = (size_t)r * dim + j;
            norm_out[idx] = res_out[idx] * inv * (double)read_elem(w, j, dt);
        }
    }
}

static void ref_layernorm(const void *x, const void *w, const void *b,
                          double *out, uint32_t rows, uint32_t dim, float eps,
                          bm_mlops_dtype dt)
{
    for (uint32_t r = 0; r < rows; r++) {
        double sum = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            sum += (double)read_elem(x, (size_t)r * dim + j, dt);
        }
        double mean = sum / (double)dim;
        double vs = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            double d = (double)read_elem(x, (size_t)r * dim + j, dt) - mean;
            vs += d * d;
        }
        double inv = 1.0 / sqrt(vs / (double)dim + (double)eps);
        for (uint32_t j = 0; j < dim; j++) {
            double v = ((double)read_elem(x, (size_t)r * dim + j, dt) - mean) *
                       inv;
            if (w != NULL) {
                v *= (double)read_elem(w, j, dt);
            }
            if (b != NULL) {
                v += (double)read_elem(b, j, dt);
            }
            out[(size_t)r * dim + j] = v;
        }
    }
}

static void ref_softmax(const void *x, double *out, uint32_t rows, uint32_t dim,
                        bm_mlops_dtype dt)
{
    for (uint32_t r = 0; r < rows; r++) {
        double mx = -INFINITY;
        for (uint32_t j = 0; j < dim; j++) {
            double v = (double)read_elem(x, (size_t)r * dim + j, dt);
            if (v > mx) {
                mx = v;
            }
        }
        double sm = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            double e = exp((double)read_elem(x, (size_t)r * dim + j, dt) - mx);
            out[(size_t)r * dim + j] = e;
            sm += e;
        }
        for (uint32_t j = 0; j < dim; j++) {
            out[(size_t)r * dim + j] /= sm;
        }
    }
}

static void ref_rope(const void *x, double *out, const float *cos_tbl,
                     const float *sin_tbl, uint32_t B, uint32_t H, uint32_t S,
                     uint32_t D, uint32_t pos_off, float theta_base,
                     bm_rope_layout layout, bm_mlops_dtype dt)
{
    uint32_t hd = D / 2u;
    for (uint32_t b = 0; b < B; b++) {
        for (uint32_t h = 0; h < H; h++) {
            for (uint32_t s = 0; s < S; s++) {
                size_t row = (((size_t)b * H + h) * S + s) * D;
                uint64_t pos = (uint64_t)pos_off + s;
                for (uint32_t j = 0; j < hd; j++) {
                    double cv, sv;
                    if (cos_tbl != NULL) {
                        cv = cos_tbl[pos * hd + j];
                        sv = sin_tbl[pos * hd + j];
                    } else {
                        double ang =
                            (double)pos *
                            pow((double)theta_base, -2.0 * j / (double)D);
                        cv = cos(ang);
                        sv = sin(ang);
                    }
                    size_t i0 =
                        layout == BM_ROPE_INTERLEAVED ? row + 2u * j : row + j;
                    size_t i1 = layout == BM_ROPE_INTERLEAVED ? row + 2u * j + 1u
                                                              : row + hd + j;
                    double x0 = (double)read_elem(x, i0, dt);
                    double x1 = (double)read_elem(x, i1, dt);
                    out[i0] = x0 * cv - x1 * sv;
                    out[i1] = x1 * cv + x0 * sv;
                }
            }
        }
    }
}

static void ref_swiglu(const void *gate, const void *up, double *out,
                       uint64_t count, bm_mlops_dtype dt)
{
    for (uint64_t i = 0; i < count; i++) {
        double g = (double)read_elem(gate, (size_t)i, dt);
        double u = (double)read_elem(up, (size_t)i, dt);
        out[i] = (g / (1.0 + exp(-g))) * u;
    }
}

static int compare_array(const void *got, const double *ref, size_t n,
                         bm_mlops_dtype dt, double extra_scale, const char *tag)
{
    double max_err = 0.0;
    double tol_at_max = 0.0;
    size_t bad = 0u;
    for (size_t i = 0; i < n; i++) {
        float gv = read_elem(got, i, dt);
        double err = fabs((double)gv - ref[i]);
        double tol = dtype_tol(dt, fabs(ref[i])) * extra_scale;
        if (!isfinite(gv) || err > tol) {
            bad++;
            if (bad <= 3u) {
                fprintf(stderr,
                        "  [%s] idx=%zu got=%g ref=%g err=%.3g tol=%.3g\n",
                        tag, i, (double)gv, ref[i], err, tol);
            }
        }
        if (err > max_err) {
            max_err = err;
            tol_at_max = tol;
        }
    }
    if (bad > 0u) {
        fprintf(stderr, "  [%s] FAILED bad=%zu/%zu max_err=%.3g tol=%.3g\n",
                tag, bad, n, max_err, tol_at_max);
    }
    return bad == 0u;
}

// ---------------------------------------------------------------------------
// CPU tests (non-hw)
// ---------------------------------------------------------------------------

static void test_cpu_expf_accuracy(void)
{
    // Verify our NEON expf accuracy across [-87, +88] via SwiGLU on
    // gate = -x, up = 1: y = (-x) / (1 + exp(x)) => exp(x) = (-x / y) - 1,
    // plus direct softmax [0, x] pairs for negative x in [-87, 0].
    const uint32_t pairs = 17500u;
    float *inp = malloc((size_t)pairs * 2u * sizeof(float));
    float *out = malloc((size_t)pairs * 2u * sizeof(float));
    CHECK(inp != NULL && out != NULL);
    for (uint32_t i = 0; i < pairs; i++) {
        float x = -87.0f + (float)i * (87.0f / (float)(pairs - 1u));
        inp[2u * i] = 0.0f;
        inp[2u * i + 1u] = x;
    }
    // Check a single large row with softmax where row_max = 0 and values span
    // [-87, 0]: every value out[j] = exp(x[j]) / sum_exp!
    float *row_in = malloc(4096u * sizeof(float));
    float *row_out = malloc(4096u * sizeof(float));
    CHECK(row_in != NULL && row_out != NULL);
    row_in[0] = 0.0f;
    for (uint32_t j = 1u; j < 4096u; j++) {
        row_in[j] = -87.0f * (float)j / 4095.0f;
    }
    CHECK(bm_cpu_softmax(row_in, row_out, 1u, 4096u, BM_MLOPS_F32, 1u) ==
          BM_OK);
    double sum_ref = 0.0;
    for (uint32_t j = 0u; j < 4096u; j++) {
        sum_ref += exp((double)row_in[j]);
    }
    int max_ulp = 0;
    for (uint32_t j = 0u; j < 4096u; j++) {
        double ref_d = exp((double)row_in[j]) / sum_ref;
        if (ref_d < 1e-36) {
            CHECK(fabs((double)row_out[j] - ref_d) <= 1e-35);
            continue;
        }
        float ref_f = (float)ref_d;
        uint32_t ug, ur;
        memcpy(&ug, &row_out[j], 4);
        memcpy(&ur, &ref_f, 4);
        int ulp = ug > ur ? (int)(ug - ur) : (int)(ur - ug);
        if (ulp > max_ulp) {
            max_ulp = ulp;
        }
    }
    if (max_ulp > 6) {
        fprintf(stderr, "  softmax 4096 max_ulp=%d\n", max_ulp);
    }
    CHECK(max_ulp <= 6);

    // Direct 2-element softmax [0, x] across [-87, 0] keeps exp(x)/sum normal!
    CHECK(bm_cpu_softmax(inp, out, pairs, 2u, BM_MLOPS_F32, 1u) == BM_OK);
    int pair_max_ulp = 0;
    for (uint32_t i = 0; i < pairs; i++) {
        double x = (double)inp[2u * i + 1u];
        double ref_d = exp(x) / (1.0 + exp(x));
        if (ref_d < 1e-37) {
            CHECK(fabs((double)out[2u * i + 1u] - ref_d) <= 1e-36);
            continue;
        }
        float ref_f = (float)ref_d;
        uint32_t ug, ur;
        memcpy(&ug, &out[2u * i + 1u], 4);
        memcpy(&ur, &ref_f, 4);
        int ulp = ug > ur ? (int)(ug - ur) : (int)(ur - ug);
        if (ulp > pair_max_ulp) {
            pair_max_ulp = ulp;
        }
    }
    CHECK(pair_max_ulp <= 3);

    // Positive + negative range via SwiGLU on [-87, +87]
    const uint64_t n = 16384u;
    float *g = malloc((size_t)n * sizeof(float));
    float *u = malloc((size_t)n * sizeof(float));
    float *y = malloc((size_t)n * sizeof(float));
    CHECK(g != NULL && u != NULL && y != NULL);
    for (uint64_t i = 0; i < n; i++) {
        g[i] = -87.0f + (float)i * (174.0f / (float)(n - 1u));
        u[i] = 1.0f;
    }
    CHECK(bm_cpu_swiglu(g, u, y, n, BM_MLOPS_F32, 1u) == BM_OK);
    int swiglu_max_ulp = 0;
    for (uint64_t i = 0; i < n; i++) {
        double gd = (double)g[i];
        double ref_d = gd / (1.0 + exp(-gd));
        if (fabs(ref_d) < 1e-36) {
            CHECK(fabs((double)y[i] - ref_d) <= 1e-35);
            continue;
        }
        float ref_f = (float)ref_d;
        uint32_t ug, ur;
        memcpy(&ug, &y[i], 4);
        memcpy(&ur, &ref_f, 4);
        int ulp = ug > ur ? (int)(ug - ur) : (int)(ur - ug);
        if (ulp > swiglu_max_ulp) {
            swiglu_max_ulp = ulp;
        }
    }
    CHECK(swiglu_max_ulp <= 4);

    free(inp);
    free(out);
    free(row_in);
    free(row_out);
    free(g);
    free(u);
    free(y);
}

static void test_cpu_ragged_all_ops(void)
{
    const uint32_t dims[] = {1u,   2u,   3u,   7u,   8u,    15u,  16u,  17u,
                             31u,  32u,  33u,  63u,  64u,   65u,  127u, 128u,
                             129u, 255u, 513u, 1025u, 4097u};
    const uint32_t rows_list[] = {1u, 2u, 3u, 7u, 17u};
    const bm_mlops_dtype dtypes[3] = {BM_MLOPS_F32, BM_MLOPS_F16,
                                      BM_MLOPS_BF16};

    for (size_t di = 0; di < sizeof dims / sizeof dims[0]; di++) {
        uint32_t dim = dims[di];
        uint32_t rows = rows_list[di % (sizeof rows_list / sizeof rows_list[0])];
        if (dim >= 1025u) {
            rows = 3u;
        }
        size_t n = (size_t)rows * dim;
        double *ref = malloc(n * sizeof(double));
        double *ref2 = malloc(n * sizeof(double));
        CHECK(ref != NULL && ref2 != NULL);

        for (int ti = 0; ti < 3; ti++) {
            bm_mlops_dtype dt = dtypes[ti];
            size_t eb = bm_mlops_dtype_bytes(dt);
            void *x = malloc(n * eb);
            void *res = malloc(n * eb);
            void *w = malloc((size_t)dim * eb);
            void *b = malloc((size_t)dim * eb);
            guarded_buf out = guarded_alloc(n * eb);
            guarded_buf out2 = guarded_alloc(n * eb);
            CHECK(x && res && w && b && out.raw && out2.raw);
            fill_rand(x, n, dt, 100u + (uint32_t)di * 7u + (uint32_t)ti, 2.0f);
            fill_rand(res, n, dt, 200u + (uint32_t)di * 7u + (uint32_t)ti,
                      1.5f);
            fill_rand(w, dim, dt, 300u + (uint32_t)di, 1.25f);
            fill_rand(b, dim, dt, 400u + (uint32_t)di, 0.5f);

            // RMSNorm
            CHECK(bm_cpu_rmsnorm(x, w, out.data, rows, dim, 1e-5f, dt, 0u) ==
                  BM_OK);
            CHECK(guarded_check(&out));
            ref_rmsnorm(x, w, ref, rows, dim, 1e-5f, dt);
            CHECK(compare_array(out.data, ref, n, dt, 1.0, "cpu.rmsnorm"));

            // Residual + RMSNorm
            CHECK(bm_cpu_res_rmsnorm(x, res, w, out.data, out2.data, rows, dim,
                                     1e-5f, dt, 0u) == BM_OK);
            CHECK(guarded_check(&out) && guarded_check(&out2));
            ref_res_rmsnorm(x, res, w, ref, ref2, rows, dim, 1e-5f, dt);
            CHECK(compare_array(out.data, ref, n, dt, 1.0, "cpu.res_out"));
            CHECK(compare_array(out2.data, ref2, n, dt, 1.5, "cpu.res_norm"));

            // LayerNorm (w+b, w-only, b-only, neither)
            for (int mask = 0; mask < 4; mask++) {
                const void *wp = (mask & 1) ? w : NULL;
                const void *bp = (mask & 2) ? b : NULL;
                CHECK(bm_cpu_layernorm(x, wp, bp, out.data, rows, dim, 1e-5f,
                                       dt, 0u) == BM_OK);
                CHECK(guarded_check(&out));
                ref_layernorm(x, wp, bp, ref, rows, dim, 1e-5f, dt);
                CHECK(compare_array(out.data, ref, n, dt, 1.2,
                                    "cpu.layernorm"));
            }

            // Softmax
            CHECK(bm_cpu_softmax(x, out.data, rows, dim, dt, 0u) == BM_OK);
            CHECK(guarded_check(&out));
            ref_softmax(x, ref, rows, dim, dt);
            CHECK(compare_array(out.data, ref, n, dt, 1.0, "cpu.softmax"));

            // SwiGLU
            CHECK(bm_cpu_swiglu(x, res, out.data, n, dt, 0u) == BM_OK);
            CHECK(guarded_check(&out));
            ref_swiglu(x, res, ref, n, dt);
            CHECK(compare_array(out.data, ref, n, dt, 1.0, "cpu.swiglu"));

            free(x);
            free(res);
            free(w);
            free(b);
            guarded_free(&out);
            guarded_free(&out2);
        }
        free(ref);
        free(ref2);
    }

    // Large ragged single-row dim = 32001 (hits parallel 1-row softmax & rmsnorm)
    {
        const uint32_t dim = 32001u;
        float *x = malloc(dim * sizeof(float));
        float *w = malloc(dim * sizeof(float));
        guarded_buf out = guarded_alloc(dim * sizeof(float));
        double *ref = malloc(dim * sizeof(double));
        CHECK(x && w && out.raw && ref);
        fill_rand(x, dim, BM_MLOPS_F32, 32001u, 3.0f);
        fill_rand(w, dim, BM_MLOPS_F32, 32002u, 1.0f);
        CHECK(bm_cpu_softmax(x, out.data, 1u, dim, BM_MLOPS_F32, 0u) == BM_OK);
        CHECK(guarded_check(&out));
        ref_softmax(x, ref, 1u, dim, BM_MLOPS_F32);
        CHECK(compare_array(out.data, ref, dim, BM_MLOPS_F32, 1.0,
                            "cpu.softmax.32001"));
        // Also test dim = 65537 single-row RMSNorm parallel path
        free(x);
        free(w);
        guarded_free(&out);
        free(ref);

        const uint32_t d2 = 65537u;
        x = malloc(d2 * sizeof(float));
        w = malloc(d2 * sizeof(float));
        out = guarded_alloc(d2 * sizeof(float));
        ref = malloc(d2 * sizeof(double));
        CHECK(x && w && out.raw && ref);
        fill_rand(x, d2, BM_MLOPS_F32, 65537u, 2.0f);
        fill_rand(w, d2, BM_MLOPS_F32, 65538u, 1.1f);
        CHECK(bm_cpu_rmsnorm(x, w, out.data, 1u, d2, 1e-5f, BM_MLOPS_F32, 0u) ==
              BM_OK);
        CHECK(guarded_check(&out));
        ref_rmsnorm(x, w, ref, 1u, d2, 1e-5f, BM_MLOPS_F32);
        CHECK(compare_array(out.data, ref, d2, BM_MLOPS_F32, 1.0,
                            "cpu.rmsnorm.65537"));
        free(x);
        free(w);
        guarded_free(&out);
        free(ref);
    }

    // Large rows = 65, 130 across multi-threaded pool
    const uint32_t big_rows[] = {65u, 130u};
    for (int ri = 0; ri < 2; ri++) {
        uint32_t rows = big_rows[ri];
        uint32_t dim = 1025u;
        size_t n = (size_t)rows * dim;
        float *x = malloc(n * sizeof(float));
        float *w = malloc(dim * sizeof(float));
        guarded_buf out = guarded_alloc(n * sizeof(float));
        double *ref = malloc(n * sizeof(double));
        CHECK(x && w && out.raw && ref);
        fill_rand(x, n, BM_MLOPS_F32, 700u + (uint32_t)ri, 2.0f);
        fill_rand(w, dim, BM_MLOPS_F32, 710u + (uint32_t)ri, 1.0f);
        CHECK(bm_cpu_rmsnorm(x, w, out.data, rows, dim, 1e-5f, BM_MLOPS_F32,
                             0u) == BM_OK);
        CHECK(guarded_check(&out));
        ref_rmsnorm(x, w, ref, rows, dim, 1e-5f, BM_MLOPS_F32);
        CHECK(compare_array(out.data, ref, n, BM_MLOPS_F32, 1.0,
                            "cpu.rmsnorm.bigrows"));
        CHECK(bm_cpu_softmax(x, out.data, rows, dim, BM_MLOPS_F32, 0u) ==
              BM_OK);
        CHECK(guarded_check(&out));
        ref_softmax(x, ref, rows, dim, BM_MLOPS_F32);
        CHECK(compare_array(out.data, ref, n, BM_MLOPS_F32, 1.0,
                            "cpu.softmax.bigrows"));
        free(x);
        free(w);
        guarded_free(&out);
        free(ref);
    }
}

static void test_cpu_rope_all(void)
{
    const uint32_t hdims[] = {2u, 4u, 6u, 8u, 16u, 32u, 64u, 96u, 128u, 256u};
    const bm_mlops_dtype dtypes[3] = {BM_MLOPS_F32, BM_MLOPS_F16,
                                      BM_MLOPS_BF16};
    const bm_rope_layout layouts[2] = {BM_ROPE_HALF_SPLIT, BM_ROPE_INTERLEAVED};

    for (size_t hi = 0; hi < sizeof hdims / sizeof hdims[0]; hi++) {
        uint32_t D = hdims[hi];
        uint32_t hd = D / 2u;
        uint32_t B = 2u, Hq = 4u, Hkv = 2u, S = 7u, pos_off = 13u;
        uint32_t max_seq = pos_off + S;
        float theta = 500000.0f;
        float *cos_t = malloc((size_t)max_seq * hd * sizeof(float));
        float *sin_t = malloc((size_t)max_seq * hd * sizeof(float));
        CHECK(cos_t && sin_t);
        for (uint32_t p = 0; p < max_seq; p++) {
            for (uint32_t j = 0; j < hd; j++) {
                double ang =
                    (double)p * pow((double)theta, -2.0 * j / (double)D);
                cos_t[(size_t)p * hd + j] = (float)cos(ang);
                sin_t[(size_t)p * hd + j] = (float)sin(ang);
            }
        }
        size_t qn = (size_t)B * Hq * S * D;
        size_t kn = (size_t)B * Hkv * S * D;
        double *qref = malloc(qn * sizeof(double));
        double *kref = malloc(kn * sizeof(double));
        CHECK(qref && kref);

        for (int ti = 0; ti < 3; ti++) {
            bm_mlops_dtype dt = dtypes[ti];
            size_t eb = bm_mlops_dtype_bytes(dt);
            void *q = malloc(qn * eb);
            void *k = malloc(kn * eb);
            guarded_buf qo = guarded_alloc(qn * eb);
            guarded_buf ko = guarded_alloc(kn * eb);
            CHECK(q && k && qo.raw && ko.raw);
            fill_rand(q, qn, dt, 900u + (uint32_t)hi * 3u + (uint32_t)ti, 2.0f);
            fill_rand(k, kn, dt, 950u + (uint32_t)hi * 3u + (uint32_t)ti, 2.0f);

            for (int li = 0; li < 2; li++) {
                bm_rope_layout lay = layouts[li];
                // Precomputed tables
                CHECK(bm_cpu_rope(q, qo.data, cos_t, sin_t, B, Hq, S, D,
                                  pos_off, 0.0f, lay, dt, 0u) == BM_OK);
                CHECK(guarded_check(&qo));
                ref_rope(q, qref, cos_t, sin_t, B, Hq, S, D, pos_off, theta,
                         lay, dt);
                CHECK(compare_array(qo.data, qref, qn, dt, 1.0,
                                    "cpu.rope.tbl"));

                // On-the-fly theta_base + fused Q+K
                CHECK(bm_cpu_rope_qk(q, k, qo.data, ko.data, NULL, NULL, B, Hq,
                                     Hkv, S, D, pos_off, theta, lay, dt,
                                     0u) == BM_OK);
                CHECK(guarded_check(&qo) && guarded_check(&ko));
                ref_rope(q, qref, NULL, NULL, B, Hq, S, D, pos_off, theta, lay,
                         dt);
                ref_rope(k, kref, NULL, NULL, B, Hkv, S, D, pos_off, theta, lay,
                         dt);
                CHECK(compare_array(qo.data, qref, qn, dt, 2.0,
                                    "cpu.rope_qk.q"));
                CHECK(compare_array(ko.data, kref, kn, dt, 2.0,
                                    "cpu.rope_qk.k"));

                // In-place out == x
                memcpy(qo.data, q, qn * eb);
                CHECK(bm_cpu_rope(qo.data, qo.data, cos_t, sin_t, B, Hq, S, D,
                                  pos_off, 0.0f, lay, dt, 0u) == BM_OK);
                ref_rope(q, qref, cos_t, sin_t, B, Hq, S, D, pos_off, theta,
                         lay, dt);
                CHECK(compare_array(qo.data, qref, qn, dt, 1.0,
                                    "cpu.rope.inplace"));
            }
            free(q);
            free(k);
            guarded_free(&qo);
            guarded_free(&ko);
        }
        free(cos_t);
        free(sin_t);
        free(qref);
        free(kref);
    }
}

static void test_cpu_edge_cases_and_aliasing(void)
{
    // 1. Softmax extreme logits [-1000, +1000] FP32 & [-500, +500] FP16
    {
        const uint32_t dim = 129u;
        float x[129], y[129];
        for (uint32_t j = 0; j < dim; j++) {
            x[j] = -1000.0f + 2000.0f * (float)j / (float)(dim - 1u);
        }
        CHECK(bm_cpu_softmax(x, y, 1u, dim, BM_MLOPS_F32, 1u) == BM_OK);
        double sum = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            CHECK(isfinite(y[j]) && y[j] >= 0.0f);
            sum += y[j];
        }
        CHECK(fabs(sum - 1.0) < 1e-5);
        CHECK(fabs(y[dim - 1u] - 1.0f) < 1e-5f);

        // All -1000 (constant row)
        for (uint32_t j = 0; j < dim; j++) {
            x[j] = -1000.0f;
        }
        CHECK(bm_cpu_softmax(x, x, 1u, dim, BM_MLOPS_F32, 1u) == BM_OK);
        sum = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            CHECK(isfinite(x[j]) &&
                  fabs(x[j] - 1.0f / (float)dim) < 1e-5f);
            sum += x[j];
        }
        CHECK(fabs(sum - 1.0) < 1e-5);

        // FP16 extreme logits [-500, +500]
        uint16_t x16[129], y16[129];
        for (uint32_t j = 0; j < dim; j++) {
            x16[j] = f32_to_f16(-500.0f +
                                1000.0f * (float)j / (float)(dim - 1u));
        }
        CHECK(bm_cpu_softmax(x16, y16, 1u, dim, BM_MLOPS_F16, 1u) == BM_OK);
        sum = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            float v = f16_to_f32(y16[j]);
            CHECK(isfinite(v) && v >= 0.0f);
            sum += v;
        }
        CHECK(fabs(sum - 1.0) < 2e-3);
    }

    // 2. RMSNorm / LayerNorm all-zeros & large-offset catastrophic cancellation
    {
        const uint32_t dim = 67u;
        float x[67], w[67], b[67], y[67];
        memset(x, 0, sizeof x);
        for (uint32_t j = 0; j < dim; j++) {
            w[j] = 1.5f;
            b[j] = 0.25f;
        }
        CHECK(bm_cpu_rmsnorm(x, w, y, 1u, dim, 1e-5f, BM_MLOPS_F32, 1u) ==
              BM_OK);
        for (uint32_t j = 0; j < dim; j++) {
            CHECK(y[j] == 0.0f);
        }
        CHECK(bm_cpu_layernorm(x, w, b, y, 1u, dim, 1e-5f, BM_MLOPS_F32, 1u) ==
              BM_OK);
        for (uint32_t j = 0; j < dim; j++) {
            CHECK(fabs(y[j] - 0.25f) < 1e-6f);
        }
        // Large offset + tiny variance: float32 mean has 0.5 ULP(10000) ~ 5e-4
        // rounding error (so normalized error ~ 1.1e-3), whereas naive
        // E[x^2] - E[x]^2 cancels completely and gives > 1.0 error.
        for (uint32_t j = 0; j < dim; j++) {
            x[j] = 10000.0f + ((j & 1u) ? 0.5f : -0.5f);
        }
        double ref[67];
        ref_layernorm(x, w, b, ref, 1u, dim, 1e-5f, BM_MLOPS_F32);
        CHECK(bm_cpu_layernorm(x, w, b, y, 1u, dim, 1e-5f, BM_MLOPS_F32, 1u) ==
              BM_OK);
        double cancel_max = 0.0;
        for (uint32_t j = 0; j < dim; j++) {
            CHECK(isfinite(y[j]));
            double e = fabs((double)y[j] - ref[j]);
            if (e > cancel_max) {
                cancel_max = e;
            }
        }
        CHECK(cancel_max < 2e-3);
    }

    // 3. SwiGLU extreme [-50, +50] and [-100, +100]
    {
        float g[64], u[64], y[64];
        double ref[64];
        for (int i = 0; i < 64; i++) {
            g[i] = -100.0f + (float)i * (200.0f / 63.0f);
            u[i] = (i & 1) ? -2.0f : 3.0f;
        }
        ref_swiglu(g, u, ref, 64u, BM_MLOPS_F32);
        CHECK(bm_cpu_swiglu(g, u, y, 64u, BM_MLOPS_F32, 1u) == BM_OK);
        CHECK(compare_array(y, ref, 64u, BM_MLOPS_F32, 1.0,
                            "cpu.swiglu.extreme"));
    }

    // 4. In-place aliasing for res_rmsnorm (res_out == residual, res_out == x)
    // and swiglu (out == gate, out == up) and rmsnorm/layernorm (out == x)
    {
        const uint32_t rows = 5u, dim = 73u;
        size_t n = (size_t)rows * dim;
        float *x = malloc(n * 4u);
        float *r = malloc(n * 4u);
        float *w = malloc(dim * 4u);
        float *copy_x = malloc(n * 4u);
        float *copy_r = malloc(n * 4u);
        float *norm = malloc(n * 4u);
        double *ref_r = malloc(n * sizeof(double));
        double *ref_n = malloc(n * sizeof(double));
        CHECK(x && r && w && copy_x && copy_r && norm && ref_r && ref_n);
        fill_rand(x, n, BM_MLOPS_F32, 123u, 2.0f);
        fill_rand(r, n, BM_MLOPS_F32, 456u, 1.5f);
        fill_rand(w, dim, BM_MLOPS_F32, 789u, 1.0f);
        ref_res_rmsnorm(x, r, w, ref_r, ref_n, rows, dim, 1e-5f, BM_MLOPS_F32);

        memcpy(copy_r, r, n * 4u);
        CHECK(bm_cpu_res_rmsnorm(x, copy_r, w, copy_r, norm, rows, dim, 1e-5f,
                                 BM_MLOPS_F32, 0u) == BM_OK);
        CHECK(compare_array(copy_r, ref_r, n, BM_MLOPS_F32, 1.0,
                            "cpu.res.alias_r"));
        CHECK(compare_array(norm, ref_n, n, BM_MLOPS_F32, 1.0,
                            "cpu.res.alias_r_norm"));

        memcpy(copy_x, x, n * 4u);
        CHECK(bm_cpu_res_rmsnorm(copy_x, r, w, copy_x, norm, rows, dim, 1e-5f,
                                 BM_MLOPS_F32, 0u) == BM_OK);
        CHECK(compare_array(copy_x, ref_r, n, BM_MLOPS_F32, 1.0,
                            "cpu.res.alias_x"));

        // SwiGLU out == gate and out == up
        double *ref_s = malloc(n * sizeof(double));
        ref_swiglu(x, r, ref_s, n, BM_MLOPS_F32);
        memcpy(copy_x, x, n * 4u);
        CHECK(bm_cpu_swiglu(copy_x, r, copy_x, n, BM_MLOPS_F32, 0u) == BM_OK);
        CHECK(compare_array(copy_x, ref_s, n, BM_MLOPS_F32, 1.0,
                            "cpu.swiglu.alias_g"));
        memcpy(copy_r, r, n * 4u);
        CHECK(bm_cpu_swiglu(x, copy_r, copy_r, n, BM_MLOPS_F32, 0u) == BM_OK);
        CHECK(compare_array(copy_r, ref_s, n, BM_MLOPS_F32, 1.0,
                            "cpu.swiglu.alias_u"));

        free(x);
        free(r);
        free(w);
        free(copy_x);
        free(copy_r);
        free(norm);
        free(ref_r);
        free(ref_n);
        free(ref_s);
    }
}

static void test_cpu_invalid_args(void)
{
    float buf[16] = {0};
    float tbl[16] = {0};
    CHECK(bm_mlops_dtype_bytes(BM_MLOPS_F32) == 4u);
    CHECK(bm_mlops_dtype_bytes(BM_MLOPS_F16) == 2u);
    CHECK(bm_mlops_dtype_bytes(BM_MLOPS_BF16) == 2u);
    CHECK(bm_mlops_dtype_bytes((bm_mlops_dtype)99) == 0u);

    // RMSNorm
    CHECK(bm_cpu_rmsnorm(NULL, buf, buf, 1, 4, 1e-5f, BM_MLOPS_F32, 0) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_rmsnorm(buf, NULL, buf, 1, 4, 1e-5f, BM_MLOPS_F32, 0) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_rmsnorm(buf, buf, NULL, 1, 4, 1e-5f, BM_MLOPS_F32, 0) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_rmsnorm(buf, buf, buf, 0, 4, 1e-5f, BM_MLOPS_F32, 0) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_rmsnorm(buf, buf, buf, 1, 0, 1e-5f, BM_MLOPS_F32, 0) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_rmsnorm(buf, buf, buf, 1, 4, -1e-5f, BM_MLOPS_F32, 0) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_rmsnorm(buf, buf, buf, 1, 4, NAN, BM_MLOPS_F32, 0) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_rmsnorm(buf, buf, buf, 1, 4, INFINITY, BM_MLOPS_F32, 0) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_rmsnorm(buf, buf, buf, 1, 4, 1e-5f, (bm_mlops_dtype)9, 0) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_rmsnorm(buf, buf, buf, 1, 4, 1e-5f, BM_MLOPS_F32, 99u) ==
          BM_ERR_ARG);

    // Res + RMSNorm
    CHECK(bm_cpu_res_rmsnorm(buf, buf, buf, buf, buf, 1, 4, 1e-5f,
                             BM_MLOPS_F32, 0) == BM_ERR_ARG); // res_out == norm_out
    CHECK(bm_cpu_res_rmsnorm(NULL, buf, buf, buf, tbl, 1, 4, 1e-5f,
                             BM_MLOPS_F32, 0) == BM_ERR_ARG);

    // LayerNorm
    CHECK(bm_cpu_layernorm(NULL, buf, buf, buf, 1, 4, 1e-5f, BM_MLOPS_F32, 0) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_layernorm(buf, NULL, NULL, NULL, 1, 4, 1e-5f, BM_MLOPS_F32,
                           0) == BM_ERR_ARG);
    CHECK(bm_cpu_layernorm(buf, NULL, NULL, buf, 1, 4, -1.0f, BM_MLOPS_F32,
                           0) == BM_ERR_ARG);

    // Softmax
    CHECK(bm_cpu_softmax(NULL, buf, 1, 4, BM_MLOPS_F32, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_softmax(buf, NULL, 1, 4, BM_MLOPS_F32, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_softmax(buf, buf, 0, 4, BM_MLOPS_F32, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_softmax(buf, buf, 1, 0, BM_MLOPS_F32, 0) == BM_ERR_ARG);

    // RoPE
    CHECK(bm_cpu_rope(buf, buf, NULL, NULL, 1, 1, 1, 3, 0, 10000.0f,
                      BM_ROPE_HALF_SPLIT, BM_MLOPS_F32, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_rope(buf, buf, tbl, NULL, 1, 1, 1, 4, 0, 10000.0f,
                      BM_ROPE_HALF_SPLIT, BM_MLOPS_F32, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_rope(buf, buf, NULL, tbl, 1, 1, 1, 4, 0, 10000.0f,
                      BM_ROPE_HALF_SPLIT, BM_MLOPS_F32, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_rope(buf, buf, NULL, NULL, 1, 1, 1, 4, 0, 0.0f,
                      BM_ROPE_HALF_SPLIT, BM_MLOPS_F32, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_rope(buf, buf, NULL, NULL, 1, 1, 1, 4, 0, NAN,
                      BM_ROPE_HALF_SPLIT, BM_MLOPS_F32, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_rope(buf, buf, NULL, NULL, 1, 1, 1, 4, 0, 10000.0f,
                      (bm_rope_layout)5, BM_MLOPS_F32, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_rope_qk(buf, buf, buf, buf, NULL, NULL, 1, 2, 0, 1, 4, 0,
                         10000.0f, BM_ROPE_HALF_SPLIT, BM_MLOPS_F32,
                         0) == BM_ERR_ARG);

    // SwiGLU
    CHECK(bm_cpu_swiglu(NULL, buf, buf, 4, BM_MLOPS_F32, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_swiglu(buf, buf, buf, 0, BM_MLOPS_F32, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_swiglu(buf, buf, buf, UINT64_MAX, BM_MLOPS_F32, 0) ==
          BM_ERR_ARG);
}

// 6-caller concurrency stress (TSan target)
typedef struct stress_arg {
    uint32_t id;
    int ok;
} stress_arg;

static void *stress_worker(void *raw)
{
    stress_arg *a = raw;
    a->ok = 1;
    const uint32_t rows = 64u, dim = 512u;
    const size_t n = (size_t)rows * dim;
    float *x = malloc(n * sizeof(float));
    float *r = malloc(n * sizeof(float));
    float *w = malloc(dim * sizeof(float));
    float *y1 = malloc(n * sizeof(float));
    float *y2 = malloc(n * sizeof(float));
    double *ref = malloc(n * sizeof(double));
    if (!x || !r || !w || !y1 || !y2 || !ref) {
        a->ok = 0;
        goto done;
    }
    fill_rand(x, n, BM_MLOPS_F32, 1000u + a->id, 2.0f);
    fill_rand(r, n, BM_MLOPS_F32, 2000u + a->id, 1.5f);
    fill_rand(w, dim, BM_MLOPS_F32, 3000u + a->id, 1.0f);

    uint32_t th = (a->id % 3u) == 0u ? 0u : ((a->id % 3u) == 1u ? 1u : 4u);
    for (int iter = 0; iter < 8; iter++) {
        if (bm_cpu_rmsnorm(x, w, y1, rows, dim, 1e-5f, BM_MLOPS_F32, th) !=
            BM_OK) {
            a->ok = 0;
        }
        if (bm_cpu_res_rmsnorm(x, r, w, y1, y2, rows, dim, 1e-5f, BM_MLOPS_F32,
                               th) != BM_OK) {
            a->ok = 0;
        }
        if (bm_cpu_layernorm(x, w, NULL, y1, rows, dim, 1e-5f, BM_MLOPS_F32,
                             th) != BM_OK) {
            a->ok = 0;
        }
        if (bm_cpu_softmax(x, y1, rows, dim, BM_MLOPS_F32, th) != BM_OK) {
            a->ok = 0;
        }
        if (bm_cpu_rope(x, y1, NULL, NULL, 1u, 4u, 16u, 512u, 3u, 10000.0f,
                        BM_ROPE_HALF_SPLIT, BM_MLOPS_F32, th) != BM_OK) {
            a->ok = 0;
        }
        if (bm_cpu_swiglu(x, r, y1, n, BM_MLOPS_F32, th) != BM_OK) {
            a->ok = 0;
        }
    }
    ref_swiglu(x, r, ref, n, BM_MLOPS_F32);
    if (!compare_array(y1, ref, n, BM_MLOPS_F32, 1.0, "tsan.swiglu")) {
        a->ok = 0;
    }
done:
    free(x);
    free(r);
    free(w);
    free(y1);
    free(y2);
    free(ref);
    return NULL;
}

static void test_cpu_concurrency_stress(void)
{
    pthread_t th[6];
    stress_arg args[6];
    for (uint32_t i = 0; i < 6u; i++) {
        args[i].id = i;
        args[i].ok = 0;
        CHECK(pthread_create(&th[i], NULL, stress_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0; i < 6u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1);
    }
}

// ---------------------------------------------------------------------------
// Hardware tests (Metal GPU + MPSGraph + Accelerate parity)
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_mtl(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0 ? bytes : 16u
                            options:MTLResourceStorageModeShared];
}

static void test_gpu_all_ops_all_dtypes(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil);
        if (dev == nil) {
            return;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bm_gpu_mlops *eng = NULL;
        CHECK(bm_gpu_mlops_create((__bridge void *)dev, (__bridge void *)q,
                                  &eng) == BM_OK);
        CHECK(eng != NULL);

        const bm_mlops_dtype dtypes[3] = {BM_MLOPS_F32, BM_MLOPS_F16,
                                          BM_MLOPS_BF16};
        for (int ti = 0; ti < 3; ti++) {
            CHECK(bm_gpu_mlops_prepare(eng, dtypes[ti]) == BM_OK);
        }

        // Test aligned + ragged dims across all 3 dtypes
        const uint32_t dims[] = {1u, 3u, 7u, 17u, 64u, 65u, 255u, 4096u, 4097u,
                                 8192u, 14336u};
        for (size_t di = 0; di < sizeof dims / sizeof dims[0]; di++) {
            uint32_t dim = dims[di];
            uint32_t rows = dim >= 4096u ? 4u : 9u;
            size_t n = (size_t)rows * dim;
            double *ref = malloc(n * sizeof(double));
            double *ref2 = malloc(n * sizeof(double));
            CHECK(ref && ref2);

            for (int ti = 0; ti < 3; ti++) {
                bm_mlops_dtype dt = dtypes[ti];
                size_t eb = bm_mlops_dtype_bytes(dt);
                // Non-zero byte offset on alternating shapes (tests offset support!)
                size_t off = (di & 1u) ? (16u * eb) : 0u;
                id<MTLBuffer> xb = alloc_mtl(dev, off + n * eb);
                id<MTLBuffer> rb = alloc_mtl(dev, off + n * eb);
                id<MTLBuffer> wb = alloc_mtl(dev, off + (size_t)dim * eb);
                id<MTLBuffer> bb = alloc_mtl(dev, off + (size_t)dim * eb);
                id<MTLBuffer> ob = alloc_mtl(dev, off + n * eb);
                id<MTLBuffer> ob2 = alloc_mtl(dev, off + n * eb);
                uint8_t *xp = (uint8_t *)xb.contents + off;
                uint8_t *rp = (uint8_t *)rb.contents + off;
                uint8_t *wp = (uint8_t *)wb.contents + off;
                uint8_t *bp = (uint8_t *)bb.contents + off;
                uint8_t *op = (uint8_t *)ob.contents + off;
                uint8_t *op2 = (uint8_t *)ob2.contents + off;
                fill_rand(xp, n, dt, 10u + (uint32_t)di * 5u + (uint32_t)ti,
                          2.0f);
                fill_rand(rp, n, dt, 20u + (uint32_t)di * 5u + (uint32_t)ti,
                          1.5f);
                fill_rand(wp, dim, dt, 30u + (uint32_t)di, 1.2f);
                fill_rand(bp, dim, dt, 40u + (uint32_t)di, 0.4f);

                double gns = 0.0;
                // RMSNorm
                CHECK(bm_gpu_rmsnorm_run(eng, (__bridge void *)xb, off,
                                         (__bridge void *)wb, off,
                                         (__bridge void *)ob, off, rows, dim,
                                         1e-5f, dt, &gns) == BM_OK);
                ref_rmsnorm(xp, wp, ref, rows, dim, 1e-5f, dt);
                CHECK(compare_array(op, ref, n, dt, 1.0, "gpu.rmsnorm"));

                // Res + RMSNorm
                CHECK(bm_gpu_res_rmsnorm_run(
                          eng, (__bridge void *)xb, off, (__bridge void *)rb,
                          off, (__bridge void *)wb, off, (__bridge void *)ob,
                          off, (__bridge void *)ob2, off, rows, dim, 1e-5f, dt,
                          &gns) == BM_OK);
                ref_res_rmsnorm(xp, rp, wp, ref, ref2, rows, dim, 1e-5f, dt);
                CHECK(compare_array(op, ref, n, dt, 1.0, "gpu.res_out"));
                CHECK(compare_array(op2, ref2, n, dt, 1.5, "gpu.res_norm"));

                // LayerNorm (both with w+b and NULL w/b)
                CHECK(bm_gpu_layernorm_run(
                          eng, (__bridge void *)xb, off, (__bridge void *)wb,
                          off, (__bridge void *)bb, off, (__bridge void *)ob,
                          off, rows, dim, 1e-5f, dt, &gns) == BM_OK);
                ref_layernorm(xp, wp, bp, ref, rows, dim, 1e-5f, dt);
                CHECK(compare_array(op, ref, n, dt, 1.2, "gpu.layernorm.wb"));

                CHECK(bm_gpu_layernorm_run(eng, (__bridge void *)xb, off, NULL,
                                           0u, NULL, 0u, (__bridge void *)ob,
                                           off, rows, dim, 1e-5f, dt,
                                           &gns) == BM_OK);
                ref_layernorm(xp, NULL, NULL, ref, rows, dim, 1e-5f, dt);
                CHECK(compare_array(op, ref, n, dt, 1.2, "gpu.layernorm.null"));

                // Softmax
                CHECK(bm_gpu_softmax_run(eng, (__bridge void *)xb, off,
                                         (__bridge void *)ob, off, rows, dim,
                                         dt, &gns) == BM_OK);
                ref_softmax(xp, ref, rows, dim, dt);
                CHECK(compare_array(op, ref, n, dt, 1.0, "gpu.softmax"));

                // SwiGLU
                CHECK(bm_gpu_swiglu_run(eng, (__bridge void *)xb, off,
                                        (__bridge void *)rb, off,
                                        (__bridge void *)ob, off, n, dt,
                                        &gns) == BM_OK);
                ref_swiglu(xp, rp, ref, n, dt);
                CHECK(compare_array(op, ref, n, dt, 1.0, "gpu.swiglu"));
            }
            free(ref);
            free(ref2);
        }

        // Huge vocabulary softmax (D = 32001 ragged & D = 128256 Llama-3!)
        const uint32_t vocabs[] = {32001u, 128256u};
        for (int vi = 0; vi < 2; vi++) {
            uint32_t V = vocabs[vi];
            double *ref = malloc((size_t)V * sizeof(double));
            CHECK(ref != NULL);
            for (int ti = 0; ti < 3; ti++) {
                bm_mlops_dtype dt = dtypes[ti];
                size_t eb = bm_mlops_dtype_bytes(dt);
                id<MTLBuffer> xb = alloc_mtl(dev, (size_t)V * eb);
                id<MTLBuffer> ob = alloc_mtl(dev, (size_t)V * eb);
                fill_rand(xb.contents, V, dt, 5000u + vi * 10u + ti, 4.0f);
                CHECK(bm_gpu_softmax_run(eng, (__bridge void *)xb, 0u,
                                         (__bridge void *)ob, 0u, 1u, V, dt,
                                         NULL) == BM_OK);
                ref_softmax(xb.contents, ref, 1u, V, dt);
                CHECK(compare_array(ob.contents, ref, V, dt, 1.0,
                                    "gpu.softmax.vocab"));
            }
            free(ref);
        }

        // GPU RoPE + fused Q+K RoPE across all 3 dtypes, both layouts, tables & on-the-fly
        const uint32_t rope_dims[] = {6u, 64u, 128u};
        for (int ri = 0; ri < 3; ri++) {
            uint32_t D = rope_dims[ri], hd = D / 2u;
            uint32_t B = 2u, Hq = 8u, Hkv = 2u, S = 11u, pos_off = 5u;
            uint32_t max_seq = pos_off + S;
            float theta = 500000.0f;
            id<MTLBuffer> cb_buf =
                alloc_mtl(dev, (size_t)max_seq * hd * sizeof(float));
            id<MTLBuffer> sb_buf =
                alloc_mtl(dev, (size_t)max_seq * hd * sizeof(float));
            float *ct = cb_buf.contents, *st = sb_buf.contents;
            for (uint32_t p = 0; p < max_seq; p++) {
                for (uint32_t j = 0; j < hd; j++) {
                    double ang =
                        (double)p * pow((double)theta, -2.0 * j / (double)D);
                    ct[(size_t)p * hd + j] = (float)cos(ang);
                    st[(size_t)p * hd + j] = (float)sin(ang);
                }
            }
            size_t qn = (size_t)B * Hq * S * D;
            size_t kn = (size_t)B * Hkv * S * D;
            double *qref = malloc(qn * sizeof(double));
            double *kref = malloc(kn * sizeof(double));
            for (int ti = 0; ti < 3; ti++) {
                bm_mlops_dtype dt = dtypes[ti];
                size_t eb = bm_mlops_dtype_bytes(dt);
                id<MTLBuffer> qb = alloc_mtl(dev, qn * eb);
                id<MTLBuffer> kb = alloc_mtl(dev, kn * eb);
                id<MTLBuffer> qob = alloc_mtl(dev, qn * eb);
                id<MTLBuffer> kob = alloc_mtl(dev, kn * eb);
                fill_rand(qb.contents, qn, dt, 600u + ri * 7u + ti, 2.0f);
                fill_rand(kb.contents, kn, dt, 650u + ri * 7u + ti, 2.0f);
                for (int li = 0; li < 2; li++) {
                    bm_rope_layout lay =
                        li == 0 ? BM_ROPE_HALF_SPLIT : BM_ROPE_INTERLEAVED;
                    CHECK(bm_gpu_rope_run(
                              eng, (__bridge void *)qb, 0u,
                              (__bridge void *)qob, 0u, (__bridge void *)cb_buf,
                              0u, (__bridge void *)sb_buf, 0u, B, Hq, S, D,
                              pos_off, 0.0f, lay, dt, NULL) == BM_OK);
                    ref_rope(qb.contents, qref, ct, st, B, Hq, S, D, pos_off,
                             theta, lay, dt);
                    CHECK(compare_array(qob.contents, qref, qn, dt, 1.0,
                                        "gpu.rope.tbl"));

                    CHECK(bm_gpu_rope_qk_run(
                              eng, (__bridge void *)qb, 0u, (__bridge void *)kb,
                              0u, (__bridge void *)qob, 0u,
                              (__bridge void *)kob, 0u, NULL, 0u, NULL, 0u, B,
                              Hq, Hkv, S, D, pos_off, theta, lay, dt,
                              NULL) == BM_OK);
                    ref_rope(qb.contents, qref, NULL, NULL, B, Hq, S, D,
                             pos_off, theta, lay, dt);
                    ref_rope(kb.contents, kref, NULL, NULL, B, Hkv, S, D,
                             pos_off, theta, lay, dt);
                    CHECK(compare_array(qob.contents, qref, qn, dt, 2.0,
                                        "gpu.rope_qk.q"));
                    CHECK(compare_array(kob.contents, kref, kn, dt, 2.0,
                                        "gpu.rope_qk.k"));
                }
            }
            free(qref);
            free(kref);
        }

        // Single-MTLCommandBuffer multi-op encode chaining test:
        //   rmsnorm -> rope_qk -> softmax -> res_rmsnorm -> swiglu -> layernorm
        {
            const uint32_t B = 1u, Hq = 4u, Hkv = 2u, S = 8u, D = 64u;
            const uint32_t rows = S, dim = Hq * D; // 8 x 256
            const size_t n = (size_t)rows * dim;
            const size_t kn = (size_t)B * Hkv * S * D;
            id<MTLBuffer> x = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> res = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> w = alloc_mtl(dev, dim * 4u);
            id<MTLBuffer> k_in = alloc_mtl(dev, kn * 4u);
            id<MTLBuffer> t1 = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> t2 = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> k_out = alloc_mtl(dev, kn * 4u);
            id<MTLBuffer> t3 = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> res_out = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> t4 = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> t5 = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> t6 = alloc_mtl(dev, n * 4u);
            fill_rand(x.contents, n, BM_MLOPS_F32, 9901u, 1.5f);
            fill_rand(res.contents, n, BM_MLOPS_F32, 9902u, 1.0f);
            fill_rand(w.contents, dim, BM_MLOPS_F32, 9903u, 1.2f);
            fill_rand(k_in.contents, kn, BM_MLOPS_F32, 9904u, 1.5f);

            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_rmsnorm_encode(
                      eng, (__bridge void *)cb, (__bridge void *)x, 0u,
                      (__bridge void *)w, 0u, (__bridge void *)t1, 0u, rows,
                      dim, 1e-5f, BM_MLOPS_F32) == BM_OK);
            CHECK(bm_gpu_rope_qk_encode(
                      eng, (__bridge void *)cb, (__bridge void *)t1, 0u,
                      (__bridge void *)k_in, 0u, (__bridge void *)t2, 0u,
                      (__bridge void *)k_out, 0u, NULL, 0u, NULL, 0u, B, Hq,
                      Hkv, S, D, 2u, 10000.0f, BM_ROPE_HALF_SPLIT,
                      BM_MLOPS_F32) == BM_OK);
            CHECK(bm_gpu_softmax_encode(eng, (__bridge void *)cb,
                                        (__bridge void *)t2, 0u,
                                        (__bridge void *)t3, 0u, rows, dim,
                                        BM_MLOPS_F32) == BM_OK);
            CHECK(bm_gpu_res_rmsnorm_encode(
                      eng, (__bridge void *)cb, (__bridge void *)t3, 0u,
                      (__bridge void *)res, 0u, (__bridge void *)w, 0u,
                      (__bridge void *)res_out, 0u, (__bridge void *)t4, 0u,
                      rows, dim, 1e-5f, BM_MLOPS_F32) == BM_OK);
            CHECK(bm_gpu_swiglu_encode(
                      eng, (__bridge void *)cb, (__bridge void *)t4, 0u,
                      (__bridge void *)res_out, 0u, (__bridge void *)t5, 0u, n,
                      BM_MLOPS_F32) == BM_OK);
            CHECK(bm_gpu_layernorm_encode(
                      eng, (__bridge void *)cb, (__bridge void *)t5, 0u,
                      (__bridge void *)w, 0u, NULL, 0u, (__bridge void *)t6, 0u,
                      rows, dim, 1e-5f, BM_MLOPS_F32) == BM_OK);
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);

            // Reproduce exact chain on CPU and check bit-tight parity
            float *c1 = malloc(n * 4u), *c2 = malloc(n * 4u),
                  *ck = malloc(kn * 4u), *c3 = malloc(n * 4u),
                  *cr = malloc(n * 4u), *c4 = malloc(n * 4u),
                  *c5 = malloc(n * 4u), *c6 = malloc(n * 4u);
            CHECK(bm_cpu_rmsnorm(x.contents, w.contents, c1, rows, dim, 1e-5f,
                                 BM_MLOPS_F32, 1u) == BM_OK);
            CHECK(bm_cpu_rope_qk(c1, k_in.contents, c2, ck, NULL, NULL, B, Hq,
                                 Hkv, S, D, 2u, 10000.0f, BM_ROPE_HALF_SPLIT,
                                 BM_MLOPS_F32, 1u) == BM_OK);
            CHECK(bm_cpu_softmax(c2, c3, rows, dim, BM_MLOPS_F32, 1u) == BM_OK);
            CHECK(bm_cpu_res_rmsnorm(c3, res.contents, w.contents, cr, c4, rows,
                                     dim, 1e-5f, BM_MLOPS_F32, 1u) == BM_OK);
            CHECK(bm_cpu_swiglu(c4, cr, c5, n, BM_MLOPS_F32, 1u) == BM_OK);
            CHECK(bm_cpu_layernorm(c5, w.contents, NULL, c6, rows, dim, 1e-5f,
                                   BM_MLOPS_F32, 1u) == BM_OK);

            double *dref = malloc(n * sizeof(double));
            for (size_t i = 0; i < n; i++) {
                dref[i] = c6[i];
            }
            CHECK(compare_array(t6.contents, dref, n, BM_MLOPS_F32, 2.0,
                                "gpu.chain.final"));
            free(c1);
            free(c2);
            free(ck);
            free(c3);
            free(cr);
            free(c4);
            free(c5);
            free(c6);
            free(dref);
        }

        // GPU in-place aliasing & extreme softmax logits checks
        {
            const uint32_t rows = 5u, dim = 73u;
            const size_t n = (size_t)rows * dim;
            id<MTLBuffer> xb = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> rb = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> wb = alloc_mtl(dev, dim * 4u);
            id<MTLBuffer> nb = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> save_x = alloc_mtl(dev, n * 4u);
            id<MTLBuffer> save_r = alloc_mtl(dev, n * 4u);
            fill_rand(save_x.contents, n, BM_MLOPS_F32, 7701u, 2.0f);
            fill_rand(save_r.contents, n, BM_MLOPS_F32, 7702u, 1.5f);
            fill_rand(wb.contents, dim, BM_MLOPS_F32, 7703u, 1.1f);
            double *ref1 = malloc(n * sizeof(double));
            double *ref2 = malloc(n * sizeof(double));

            // RMSNorm in-place out == x
            memcpy(xb.contents, save_x.contents, n * 4u);
            CHECK(bm_gpu_rmsnorm_run(eng, (__bridge void *)xb, 0u,
                                     (__bridge void *)wb, 0u,
                                     (__bridge void *)xb, 0u, rows, dim, 1e-5f,
                                     BM_MLOPS_F32, NULL) == BM_OK);
            ref_rmsnorm(save_x.contents, wb.contents, ref1, rows, dim, 1e-5f,
                        BM_MLOPS_F32);
            CHECK(compare_array(xb.contents, ref1, n, BM_MLOPS_F32, 1.0,
                                "gpu.rmsnorm.inplace"));

            // Res+RMSNorm in-place res_out == residual
            memcpy(xb.contents, save_x.contents, n * 4u);
            memcpy(rb.contents, save_r.contents, n * 4u);
            CHECK(bm_gpu_res_rmsnorm_run(
                      eng, (__bridge void *)xb, 0u, (__bridge void *)rb, 0u,
                      (__bridge void *)wb, 0u, (__bridge void *)rb, 0u,
                      (__bridge void *)nb, 0u, rows, dim, 1e-5f, BM_MLOPS_F32,
                      NULL) == BM_OK);
            ref_res_rmsnorm(save_x.contents, save_r.contents, wb.contents, ref1,
                            ref2, rows, dim, 1e-5f, BM_MLOPS_F32);
            CHECK(compare_array(rb.contents, ref1, n, BM_MLOPS_F32, 1.0,
                                "gpu.res_rmsnorm.inplace_r"));
            CHECK(compare_array(nb.contents, ref2, n, BM_MLOPS_F32, 1.0,
                                "gpu.res_rmsnorm.inplace_n"));

            // Softmax in-place out == x + extreme logits [-1000, +1000]
            float *xp = xb.contents;
            for (uint32_t r = 0; r < rows; r++) {
                for (uint32_t j = 0; j < dim; j++) {
                    xp[(size_t)r * dim + j] =
                        -1000.0f + 2000.0f * (float)j / (float)(dim - 1u);
                }
            }
            CHECK(bm_gpu_softmax_run(eng, (__bridge void *)xb, 0u,
                                     (__bridge void *)xb, 0u, rows, dim,
                                     BM_MLOPS_F32, NULL) == BM_OK);
            for (uint32_t r = 0; r < rows; r++) {
                double s = 0.0;
                for (uint32_t j = 0; j < dim; j++) {
                    float v = xp[(size_t)r * dim + j];
                    CHECK(isfinite(v) && v >= 0.0f);
                    s += v;
                }
                CHECK(fabs(s - 1.0) < 1e-5);
            }

            // SwiGLU in-place out == gate
            memcpy(xb.contents, save_x.contents, n * 4u);
            memcpy(rb.contents, save_r.contents, n * 4u);
            CHECK(bm_gpu_swiglu_run(eng, (__bridge void *)xb, 0u,
                                    (__bridge void *)rb, 0u,
                                    (__bridge void *)xb, 0u, n, BM_MLOPS_F32,
                                    NULL) == BM_OK);
            ref_swiglu(save_x.contents, save_r.contents, ref1, n, BM_MLOPS_F32);
            CHECK(compare_array(xb.contents, ref1, n, BM_MLOPS_F32, 1.0,
                                "gpu.swiglu.inplace"));
            free(ref1);
            free(ref2);
        }

        // Undersized MTLBuffer, misaligned offset, and overlapping res/norm checks
        {
            id<MTLBuffer> tiny = alloc_mtl(dev, 8u);
            id<MTLBuffer> okb = alloc_mtl(dev, 1024u);
            CHECK(bm_gpu_rmsnorm_run(eng, (__bridge void *)tiny, 0u,
                                     (__bridge void *)okb, 0u,
                                     (__bridge void *)okb, 0u, 4u, 16u, 1e-5f,
                                     BM_MLOPS_F32, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_rmsnorm_run(eng, (__bridge void *)okb, 2u,
                                     (__bridge void *)okb, 0u,
                                     (__bridge void *)okb, 0u, 1u, 16u, 1e-5f,
                                     BM_MLOPS_F32, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_res_rmsnorm_run(
                      eng, (__bridge void *)okb, 0u, (__bridge void *)okb, 0u,
                      (__bridge void *)okb, 0u, (__bridge void *)okb, 0u,
                      (__bridge void *)okb, 32u, 1u, 16u, 1e-5f, BM_MLOPS_F32,
                      NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_softmax_run(eng, (__bridge void *)tiny, 0u,
                                     (__bridge void *)okb, 0u, 2u, 16u,
                                     BM_MLOPS_F32, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_swiglu_run(eng, (__bridge void *)tiny, 0u,
                                    (__bridge void *)okb, 0u,
                                    (__bridge void *)okb, 0u, 32u, BM_MLOPS_F32,
                                    NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_rope_run(eng, (__bridge void *)tiny, 0u,
                                  (__bridge void *)okb, 0u, NULL, 0u, NULL, 0u,
                                  1u, 2u, 4u, 8u, 0u, 10000.0f,
                                  BM_ROPE_HALF_SPLIT, BM_MLOPS_F32,
                                  NULL) == BM_ERR_ARG);
        }

        // Direct parity vs Apple MPSGraph (RMSNorm, Softmax, SwiGLU) + Accelerate (vDSP/BNNS)
        {
            const uint32_t M = 32u, D = 512u;
            const size_t n = (size_t)M * D;
            id<MTLBuffer> xb = alloc_mtl(dev, n * 2u);
            id<MTLBuffer> wb = alloc_mtl(dev, D * 2u);
            id<MTLBuffer> gb = alloc_mtl(dev, n * 2u);
            id<MTLBuffer> ub = alloc_mtl(dev, n * 2u);
            id<MTLBuffer> our_b = alloc_mtl(dev, n * 2u);
            id<MTLBuffer> mps_b = alloc_mtl(dev, n * 2u);
            fill_rand(xb.contents, n, BM_MLOPS_F16, 8001u, 2.0f);
            fill_rand(wb.contents, D, BM_MLOPS_F16, 8002u, 1.2f);
            fill_rand(gb.contents, n, BM_MLOPS_F16, 8003u, 2.5f);
            fill_rand(ub.contents, n, BM_MLOPS_F16, 8004u, 1.5f);

            // MPSGraph Softmax parity
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *xt = [g placeholderWithShape:@[ @(M), @(D) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *yt = [g softMaxWithTensor:xt axis:-1 name:nil];
            MPSCommandBuffer *mcb = [MPSCommandBuffer
                commandBufferWithCommandBuffer:[q commandBuffer]];
            [g encodeToCommandBuffer:mcb
                               feeds:@{
                                   xt : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:xb
                                                   shape:@[ @(M), @(D) ]
                                                dataType:MPSDataTypeFloat16]
                               }
                    targetOperations:nil
                   resultsDictionary:@{
                       yt : [[MPSGraphTensorData alloc]
                           initWithMTLBuffer:mps_b
                                       shape:@[ @(M), @(D) ]
                                    dataType:MPSDataTypeFloat16]
                   }
                 executionDescriptor:nil];
            [mcb commit];
            [mcb waitUntilCompleted];
            CHECK(bm_gpu_softmax_run(eng, (__bridge void *)xb, 0u,
                                     (__bridge void *)our_b, 0u, M, D,
                                     BM_MLOPS_F16, NULL) == BM_OK);
            double *mps_ref = malloc(n * sizeof(double));
            for (size_t i = 0; i < n; i++) {
                mps_ref[i] = (double)f16_to_f32(((uint16_t *)mps_b.contents)[i]);
            }
            CHECK(compare_array(our_b.contents, mps_ref, n, BM_MLOPS_F16, 1.0,
                                "parity.mpsgraph.softmax"));

            // MPSGraph SwiGLU parity (FP32 cast inside graph)
            MPSGraph *g2 = [MPSGraph new];
            MPSGraphTensor *gt = [g2 placeholderWithShape:@[ @(M), @(D) ]
                                                 dataType:MPSDataTypeFloat16
                                                     name:nil];
            MPSGraphTensor *ut = [g2 placeholderWithShape:@[ @(M), @(D) ]
                                                 dataType:MPSDataTypeFloat16
                                                     name:nil];
            MPSGraphTensor *gf = [g2 castTensor:gt
                                         toType:MPSDataTypeFloat32
                                           name:nil];
            MPSGraphTensor *uf = [g2 castTensor:ut
                                         toType:MPSDataTypeFloat32
                                           name:nil];
            MPSGraphTensor *sf = [g2
                multiplicationWithPrimaryTensor:
                    [g2 multiplicationWithPrimaryTensor:gf
                                        secondaryTensor:[g2 sigmoidWithTensor:gf
                                                                         name:nil]
                                                   name:nil]
                                secondaryTensor:uf
                                           name:nil];
            MPSGraphTensor *sh = [g2 castTensor:sf
                                         toType:MPSDataTypeFloat16
                                           name:nil];
            MPSCommandBuffer *mcb2 = [MPSCommandBuffer
                commandBufferWithCommandBuffer:[q commandBuffer]];
            [g2 encodeToCommandBuffer:mcb2
                                feeds:@{
                                    gt : [[MPSGraphTensorData alloc]
                                        initWithMTLBuffer:gb
                                                    shape:@[ @(M), @(D) ]
                                                 dataType:MPSDataTypeFloat16],
                                    ut : [[MPSGraphTensorData alloc]
                                        initWithMTLBuffer:ub
                                                    shape:@[ @(M), @(D) ]
                                                 dataType:MPSDataTypeFloat16],
                                }
                     targetOperations:nil
                    resultsDictionary:@{
                        sh : [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:mps_b
                                        shape:@[ @(M), @(D) ]
                                     dataType:MPSDataTypeFloat16]
                    }
                  executionDescriptor:nil];
            [mcb2 commit];
            [mcb2 waitUntilCompleted];
            CHECK(bm_gpu_swiglu_run(eng, (__bridge void *)gb, 0u,
                                    (__bridge void *)ub, 0u,
                                    (__bridge void *)our_b, 0u, n, BM_MLOPS_F16,
                                    NULL) == BM_OK);
            for (size_t i = 0; i < n; i++) {
                mps_ref[i] = (double)f16_to_f32(((uint16_t *)mps_b.contents)[i]);
            }
            CHECK(compare_array(our_b.contents, mps_ref, n, BM_MLOPS_F16, 1.5,
                                "parity.mpsgraph.swiglu"));

            // Accelerate vDSP RMSNorm + BNNS Softmax parity on CPU FP32
            float *fx = malloc(n * 4u), *fw = malloc(D * 4u),
                  *f_ours = malloc(n * 4u), *f_app = malloc(n * 4u);
            fill_rand(fx, n, BM_MLOPS_F32, 8010u, 2.0f);
            fill_rand(fw, D, BM_MLOPS_F32, 8011u, 1.3f);
            CHECK(bm_cpu_rmsnorm(fx, fw, f_ours, M, D, 1e-5f, BM_MLOPS_F32,
                                 0u) == BM_OK);
            for (uint32_t r = 0; r < M; r++) {
                float ss = 0.0f;
                vDSP_svesq(fx + (size_t)r * D, 1, &ss, D);
                float inv = 1.0f / sqrtf(ss / (float)D + 1e-5f);
                vDSP_vsmul(fx + (size_t)r * D, 1, &inv, f_app + (size_t)r * D,
                           1, D);
                vDSP_vmul(f_app + (size_t)r * D, 1, fw, 1,
                          f_app + (size_t)r * D, 1, D);
            }
            for (size_t i = 0; i < n; i++) {
                mps_ref[i] = f_app[i];
            }
            CHECK(compare_array(f_ours, mps_ref, n, BM_MLOPS_F32, 1.0,
                                "parity.vdsp.rmsnorm"));

            CHECK(bm_cpu_softmax(fx, f_ours, M, D, BM_MLOPS_F32, 0u) == BM_OK);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            BNNSLayerParametersActivation act = {
                .i_desc = {.layout = BNNSDataLayoutVector,
                           .size = {D},
                           .stride = {1},
                           .data_type = BNNSDataTypeFloat32},
                .o_desc = {.layout = BNNSDataLayoutVector,
                           .size = {D},
                           .stride = {1},
                           .data_type = BNNSDataTypeFloat32},
                .activation = {.function = BNNSActivationFunctionSoftmax},
            };
            BNNSFilter f = BNNSFilterCreateLayerActivation(&act, NULL);
            CHECK(f != NULL);
            if (f != NULL) {
                CHECK(BNNSFilterApplyBatch(f, M, fx, D, f_app, D) == 0);
                BNNSFilterDestroy(f);
            }
#pragma clang diagnostic pop
            for (size_t i = 0; i < n; i++) {
                mps_ref[i] = f_app[i];
            }
            CHECK(compare_array(f_ours, mps_ref, n, BM_MLOPS_F32, 1.0,
                                "parity.bnns.softmax"));

            free(mps_ref);
            free(fx);
            free(fw);
            free(f_ours);
            free(f_app);
        }

        bm_gpu_mlops_free(eng);
        bm_gpu_mlops_free(NULL);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        test_gpu_all_ops_all_dtypes();
    } else {
        test_cpu_expf_accuracy();
        test_cpu_ragged_all_ops();
        test_cpu_rope_all();
        test_cpu_edge_cases_and_aliasing();
        test_cpu_invalid_args();
        test_cpu_concurrency_stress();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
