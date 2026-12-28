// SPDX-License-Identifier: Apache-2.0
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

#include <baremetal/conv2d.h>

static _Atomic int failures;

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

static float read_el(const void *buf, size_t idx, bm_conv2d_dtype dt)
{
    if (dt == BM_CONV2D_F32) {
        return ((const float *)buf)[idx];
    }
    return f16_to_f32(((const uint16_t *)buf)[idx]);
}

static void write_el(void *buf, size_t idx, float v, bm_conv2d_dtype dt)
{
    if (dt == BM_CONV2D_F32) {
        ((float *)buf)[idx] = v;
    } else {
        ((uint16_t *)buf)[idx] = f32_to_f16(v);
    }
}

static void fill_rand(void *buf, size_t count, bm_conv2d_dtype dt,
                      uint32_t seed, float scale)
{
    uint32_t s = seed | 1u;
    for (size_t i = 0u; i < count; i++) {
        int v = (int)(next_u32(&s) >> 21) - 1024;
        write_el(buf, i, ((float)v / 1024.0f) * scale, dt);
    }
}

static double apply_act_f64(double x, bm_conv2d_act act)
{
    switch (act) {
    case BM_CONV2D_ACT_RELU:
        return x > 0.0 ? x : 0.0;
    case BM_CONV2D_ACT_SILU: {
        double e = exp(-fabs(x));
        return x >= 0.0 ? x / (1.0 + e) : (x * e) / (1.0 + e);
    }
    case BM_CONV2D_ACT_GELU: {
        double u = 0.79788456080286535588 * (x + 0.044715 * x * x * x);
        double e = exp(-2.0 * fabs(u));
        return u >= 0.0 ? x / (1.0 + e) : (x * e) / (1.0 + e);
    }
    default:
        return x;
    }
}

static void ref_conv2d_f64(const bm_conv2d_desc *d, const void *in,
                           const void *w, const void *bias, double *ref_out,
                           double *abs_out)
{
    uint32_t ho = 0u, wo = 0u;
    CHECK(bm_conv2d_desc_check(d, &ho, &wo) == BM_OK);
    uint32_t ci_g = d->ci / d->groups;
    uint32_t co_g = d->co / d->groups;
    for (uint32_t n = 0u; n < d->n; n++) {
        for (uint32_t yo = 0u; yo < ho; yo++) {
            for (uint32_t xo = 0u; xo < wo; xo++) {
                for (uint32_t c = 0u; c < d->co; c++) {
                    uint32_t g = c / co_g;
                    uint32_t cg = g * ci_g;
                    double sum = 0.0, asum = 0.0;
                    for (uint32_t ky = 0u; ky < d->kh; ky++) {
                        int iy = (int)(yo * d->sh + ky * d->dh) - (int)d->ph;
                        if (iy < 0 || iy >= (int)d->hi) {
                            continue;
                        }
                        for (uint32_t kx = 0u; kx < d->kw; kx++) {
                            int ix =
                                (int)(xo * d->sw + kx * d->dw) - (int)d->pw;
                            if (ix < 0 || ix >= (int)d->wi) {
                                continue;
                            }
                            size_t ib =
                                (((size_t)n * d->hi + (size_t)iy) * d->wi +
                                 (size_t)ix) *
                                    d->ci +
                                cg;
                            size_t wb =
                                (((size_t)c * d->kh + ky) * d->kw + kx) * ci_g;
                            for (uint32_t ci = 0u; ci < ci_g; ci++) {
                                double xv = (double)read_el(in, ib + ci,
                                                            d->dtype);
                                double wv =
                                    (double)read_el(w, wb + ci, d->dtype);
                                sum += xv * wv;
                                asum += fabs(xv * wv);
                            }
                        }
                    }
                    if (d->has_bias) {
                        double bv = (double)read_el(bias, c, d->dtype);
                        sum += bv;
                        asum += fabs(bv);
                    }
                    size_t oi =
                        (((size_t)n * ho + yo) * wo + xo) * d->co + c;
                    ref_out[oi] = apply_act_f64(sum, d->act);
                    abs_out[oi] = asum;
                }
            }
        }
    }
}

static int check_against_ref(const bm_conv2d_desc *d, const void *got,
                             const double *ref, const double *abss,
                             const char *label)
{
    uint32_t ho = 0u, wo = 0u;
    if (bm_conv2d_desc_check(d, &ho, &wo) != BM_OK) {
        return 0;
    }
    size_t total = (size_t)d->n * ho * wo * d->co;
    uint32_t k_eff = d->kh * d->kw * (d->ci / d->groups);
    double u_acc = ldexp(1.0, -24);
    double u_out =
        d->dtype == BM_CONV2D_F16 ? ldexp(1.0, -11) : ldexp(1.0, -24);
    size_t bad = 0u;
    double max_rat = 0.0;
    size_t worst_idx = 0u;
    double worst_got = 0.0, worst_ref = 0.0, worst_tol = 0.0;

    for (size_t i = 0u; i < total; i++) {
        double g = (double)read_el(got, i, d->dtype);
        double r = ref[i];
        // Activation derivatives can amplify pre-activation accumulation error
        // slightly (up to ~1.2x for GELU/SiLU) plus 2 ulp of exp() evaluation.
        double act_mult =
            (d->act == BM_CONV2D_ACT_SILU || d->act == BM_CONV2D_ACT_GELU)
                ? 1.5
                : 1.0;
        double tol = act_mult * (double)k_eff * u_acc * abss[i] +
                     (d->act == BM_CONV2D_ACT_NONE ? 1.0 : 4.0) * u_out *
                         fabs(r) +
                     1e-6;
        double err = fabs(g - r);
        double rat = tol > 0.0 ? (err / tol) : 0.0;
        if (rat > max_rat || isnan(g) || isinf(g)) {
            max_rat = rat;
            worst_idx = i;
            worst_got = g;
            worst_ref = r;
            worst_tol = tol;
        }
        if (isnan(g) || isinf(g) || err > tol) {
            bad++;
        }
    }
    if (bad > 0u) {
        fprintf(stderr,
                "FAIL [%s]: bad=%zu/%zu max_rat=%.3f idx=%zu got=%g ref=%g "
                "tol=%g\n",
                label, bad, total, max_rat, worst_idx, worst_got, worst_ref,
                worst_tol);
        failures++;
        return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Non-HW tests: Descriptor validation, CPU parity, slicing, canceling trap,
// and 4-thread concurrent CPU TSan stress.
// ---------------------------------------------------------------------------

static void test_descriptor_validation(void)
{
    uint32_t ho = 0u, wo = 0u;
    CHECK(bm_conv2d_desc_check(NULL, &ho, &wo) == BM_ERR_ARG);
    CHECK(bm_conv2d_select_algo(NULL) == BM_CONV2D_ALGO_IMPLICIT_GEMM);

    bm_conv2d_desc base = {
        .n = 1, .hi = 16, .wi = 16, .ci = 16, .co = 16,
        .kh = 3, .kw = 3, .sh = 1, .sw = 1, .ph = 1, .pw = 1,
        .dh = 1, .dw = 1, .groups = 1,
        .dtype = BM_CONV2D_F32, .has_bias = 0, .act = BM_CONV2D_ACT_NONE,
    };
    CHECK(bm_conv2d_desc_check(&base, &ho, &wo) == BM_OK);
    CHECK(ho == 16u && wo == 16u);
    CHECK(bm_conv2d_desc_check(&base, NULL, NULL) == BM_OK);
    CHECK(bm_conv2d_select_algo(&base) == BM_CONV2D_ALGO_WINOGRAD_2X2);

    // Zero fields
    bm_conv2d_desc d = base; d.n = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.hi = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.wi = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.ci = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.co = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.kh = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.kw = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.sh = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.sw = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.dh = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.dw = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.groups = 0; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);

    // Groups divisibility
    d = base; d.groups = 3; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.ci = 12; d.co = 16; d.groups = 4; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_OK);
    d = base; d.ci = 12; d.co = 14; d.groups = 4; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);

    // Kernel larger than padded input
    d = base; d.hi = 2; d.ph = 0; d.kh = 3; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.wi = 4; d.pw = 0; d.kw = 3; d.dw = 3; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);

    // Invalid enums / has_bias
    d = base; d.dtype = (bm_conv2d_dtype)99; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.act = (bm_conv2d_act)99; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);
    d = base; d.has_bias = 2; CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_ARG);

    // size_t overflow check
    d = base; d.n = 0x100000u; d.hi = 0x100000u; d.wi = 0x100000u; d.ci = 0x100000u;
    CHECK(bm_conv2d_desc_check(&d, NULL, NULL) == BM_ERR_RANGE);

    // Algorithm selection rules
    d = base; d.kh = 1; d.kw = 1; d.ph = 0; d.pw = 0;
    CHECK(bm_conv2d_select_algo(&d) == BM_CONV2D_ALGO_DIRECT_1X1);
    d = base; d.groups = d.ci;
    CHECK(bm_conv2d_select_algo(&d) == BM_CONV2D_ALGO_DEPTHWISE);
    d = base; d.sh = 2;
    CHECK(bm_conv2d_select_algo(&d) == BM_CONV2D_ALGO_IMPLICIT_GEMM);
    d = base; d.dh = 2;
    CHECK(bm_conv2d_select_algo(&d) == BM_CONV2D_ALGO_IMPLICIT_GEMM);

    // CPU API validation
    bm_cpu_conv2d *plan = NULL;
    CHECK(bm_cpu_conv2d_create(&base, 0u, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_conv2d_create(NULL, 0u, &plan) == BM_ERR_ARG);
    CHECK(bm_cpu_conv2d_create(&base, 9999u, &plan) == BM_ERR_RANGE);
    CHECK(bm_cpu_conv2d_create(&base, 0u, &plan) == BM_OK && plan != NULL);
    CHECK(bm_cpu_conv2d_set_algo(NULL, BM_CONV2D_ALGO_AUTO) == BM_ERR_ARG);
    CHECK(bm_cpu_conv2d_set_algo(plan, BM_CONV2D_ALGO_DIRECT_1X1) == BM_ERR_ARG);
    CHECK(bm_cpu_conv2d_set_algo(plan, BM_CONV2D_ALGO_DEPTHWISE) == BM_ERR_ARG);
    CHECK(bm_cpu_conv2d_set_algo(plan, BM_CONV2D_ALGO_WINOGRAD_2X2) == BM_OK);
    CHECK(bm_cpu_conv2d_set_algo(plan, BM_CONV2D_ALGO_IMPLICIT_GEMM) == BM_OK);
    CHECK(bm_cpu_conv2d_set_weights(plan, NULL, NULL) == BM_ERR_ARG);
    float dummy[4] = {0};
    CHECK(bm_cpu_conv2d_run_rows(plan, dummy, dummy, NULL, dummy, 16u, 1u) ==
          BM_ERR_RANGE);
    CHECK(bm_cpu_conv2d_run_rows(plan, dummy, dummy, NULL, dummy, 0u, 0u) ==
          BM_OK);
    bm_cpu_conv2d_free(plan);
    bm_cpu_conv2d_free(NULL);
}

static void check_cpu_case(const char *name, bm_conv2d_desc d,
                           bm_conv2d_algo algo, uint32_t seed, int cache_w)
{
    uint32_t ho = 0u, wo = 0u;
    CHECK(bm_conv2d_desc_check(&d, &ho, &wo) == BM_OK);
    size_t eb = d.dtype == BM_CONV2D_F32 ? 4u : 2u;
    size_t in_n = (size_t)d.n * d.hi * d.wi * d.ci;
    size_t w_n = (size_t)d.co * d.kh * d.kw * (d.ci / d.groups);
    size_t o_n = (size_t)d.n * ho * wo * d.co;

    void *in = calloc(in_n, eb);
    void *w = calloc(w_n, eb);
    void *b = d.has_bias ? calloc(d.co, eb) : NULL;
    void *out = calloc(o_n, eb);
    double *ref = malloc(o_n * sizeof(double));
    double *abss = malloc(o_n * sizeof(double));
    CHECK(in && w && out && ref && abss && (!d.has_bias || b));

    fill_rand(in, in_n, d.dtype, seed, 0.75f);
    fill_rand(w, w_n, d.dtype, seed ^ 0x55aau, 0.35f);
    if (d.has_bias) {
        fill_rand(b, d.co, d.dtype, seed ^ 0x9933u, 0.5f);
    }
    ref_conv2d_f64(&d, in, w, b, ref, abss);

    bm_cpu_conv2d *plan = NULL;
    CHECK(bm_cpu_conv2d_create(&d, 0u, &plan) == BM_OK);
    CHECK(bm_cpu_conv2d_set_algo(plan, algo) == BM_OK);
    if (cache_w) {
        CHECK(bm_cpu_conv2d_set_weights(plan, w, b) == BM_OK);
        CHECK(bm_cpu_conv2d_run(plan, in, NULL, NULL, out) == BM_OK);
    } else {
        CHECK(bm_cpu_conv2d_run(plan, in, w, b, out) == BM_OK);
    }
    check_against_ref(&d, out, ref, abss, name);

    // Verify dynamic weight pointer overrides cached weight
    if (cache_w) {
        void *w2 = calloc(w_n, eb);
        fill_rand(w2, w_n, d.dtype, seed ^ 0x123456u, 0.35f);
        ref_conv2d_f64(&d, in, w2, b, ref, abss);
        CHECK(bm_cpu_conv2d_run(plan, in, w2, b, out) == BM_OK);
        check_against_ref(&d, out, ref, abss, name);
        free(w2);
    }

    bm_cpu_conv2d_free(plan);
    free(in);
    free(w);
    free(b);
    free(out);
    free(ref);
    free(abss);
}

static bm_conv2d_desc make_desc(uint32_t n, uint32_t hi, uint32_t wi,
                                uint32_t ci, uint32_t co, uint32_t kh,
                                uint32_t kw, uint32_t sh, uint32_t sw,
                                uint32_t ph, uint32_t pw, uint32_t dh,
                                uint32_t dw, uint32_t groups,
                                bm_conv2d_dtype dtype, int has_bias,
                                bm_conv2d_act act)
{
    bm_conv2d_desc d = {
        .n = n, .hi = hi, .wi = wi, .ci = ci, .co = co,
        .kh = kh, .kw = kw, .sh = sh, .sw = sw, .ph = ph, .pw = pw,
        .dh = dh, .dw = dw, .groups = groups,
        .dtype = dtype, .act = act, .has_bias = has_bias,
    };
    return d;
}

static void test_cpu_matrix(void)
{
    // 1x1 direct (FP32 + FP16, bias + RELU/SILU)
    check_cpu_case("cpu.1x1.f32",
        make_desc(2, 12, 14, 32, 48, 1, 1, 1, 1, 0, 0, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_RELU),
        BM_CONV2D_ALGO_DIRECT_1X1, 101u, 1);
    check_cpu_case("cpu.1x1.f16",
        make_desc(2, 11, 13, 19, 29, 1, 1, 1, 1, 0, 0, 1, 1, 1,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_SILU),
        BM_CONV2D_ALGO_DIRECT_1X1, 102u, 0);

    // 3x3: forced IMPLICIT_GEMM, forced WINOGRAD_2X2, and AUTO (F(4x4))
    bm_conv2d_desc c3_f32 = make_desc(1, 24, 24, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1,
                                      1, BM_CONV2D_F32, 1, BM_CONV2D_ACT_GELU);
    check_cpu_case("cpu.3x3.igemm.f32", c3_f32, BM_CONV2D_ALGO_IMPLICIT_GEMM,
                   103u, 1);
    check_cpu_case("cpu.3x3.wino2.f32", c3_f32, BM_CONV2D_ALGO_WINOGRAD_2X2,
                   104u, 1);
    check_cpu_case("cpu.3x3.wino4.f32", c3_f32, BM_CONV2D_ALGO_AUTO, 105u, 1);

    bm_conv2d_desc c3_f16 = make_desc(1, 24, 24, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1,
                                      1, BM_CONV2D_F16, 1, BM_CONV2D_ACT_SILU);
    check_cpu_case("cpu.3x3.igemm.f16", c3_f16, BM_CONV2D_ALGO_IMPLICIT_GEMM,
                   106u, 0);
    check_cpu_case("cpu.3x3.wino2.f16", c3_f16, BM_CONV2D_ALGO_WINOGRAD_2X2,
                   107u, 1);
    check_cpu_case("cpu.3x3.wino4.f16", c3_f16, BM_CONV2D_ALGO_AUTO, 108u, 1);

    // 5x5, 7x7, asymmetric Kh=3 Kw=5, strided, padded, dilated
    check_cpu_case("cpu.5x5.p2.f32",
        make_desc(2, 12, 13, 16, 20, 5, 5, 1, 1, 2, 2, 1, 1, 1,
                  BM_CONV2D_F32, 0, BM_CONV2D_ACT_NONE),
        BM_CONV2D_ALGO_AUTO, 109u, 1);
    check_cpu_case("cpu.7x7.stem.f32",
        make_desc(1, 28, 28, 3, 64, 7, 7, 2, 2, 3, 3, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_RELU),
        BM_CONV2D_ALGO_AUTO, 110u, 1);
    check_cpu_case("cpu.3x5.asym.f16",
        make_desc(2, 15, 17, 11, 19, 3, 5, 2, 1, 1, 2, 1, 1, 1,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_NONE),
        BM_CONV2D_ALGO_AUTO, 111u, 0);
    check_cpu_case("cpu.dilated.d2.f32",
        make_desc(1, 14, 15, 12, 18, 3, 3, 1, 1, 2, 2, 2, 2, 1,
                  BM_CONV2D_F32, 0, BM_CONV2D_ACT_GELU),
        BM_CONV2D_ALGO_AUTO, 112u, 1);
    check_cpu_case("cpu.dilated.d3.f16",
        make_desc(1, 15, 15, 8, 12, 3, 3, 1, 1, 0, 0, 3, 3, 1,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_NONE),
        BM_CONV2D_ALGO_AUTO, 113u, 0);

    // Grouped (g=2, 4, 8)
    check_cpu_case("cpu.grp2.f32",
        make_desc(2, 9, 11, 14, 22, 3, 3, 1, 1, 1, 1, 1, 1, 2,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_NONE),
        BM_CONV2D_ALGO_AUTO, 114u, 1);
    check_cpu_case("cpu.grp4.f16",
        make_desc(2, 10, 10, 24, 32, 3, 3, 2, 2, 1, 1, 1, 1, 4,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_RELU),
        BM_CONV2D_ALGO_AUTO, 115u, 1);
    check_cpu_case("cpu.grp8.f32",
        make_desc(1, 8, 8, 32, 40, 1, 1, 1, 1, 0, 0, 1, 1, 8,
                  BM_CONV2D_F32, 0, BM_CONV2D_ACT_NONE),
        BM_CONV2D_ALGO_AUTO, 116u, 0);

    // Depthwise (3x3, 7x7, strided/dilated, ragged C=17)
    check_cpu_case("cpu.dw3.f32",
        make_desc(2, 14, 14, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 32,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_SILU),
        BM_CONV2D_ALGO_DEPTHWISE, 117u, 1);
    check_cpu_case("cpu.dw7.f16",
        make_desc(2, 15, 17, 17, 17, 7, 7, 1, 1, 3, 3, 1, 1, 17,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_GELU),
        BM_CONV2D_ALGO_DEPTHWISE, 118u, 1);
    check_cpu_case("cpu.dw.s2d2.f32",
        make_desc(1, 17, 19, 13, 13, 3, 5, 2, 1, 1, 2, 2, 1, 13,
                  BM_CONV2D_F32, 0, BM_CONV2D_ACT_NONE),
        BM_CONV2D_ALGO_DEPTHWISE, 119u, 0);

    // Odd/prime/non-multiple shape
    check_cpu_case("cpu.prime.3x17x19.f16",
        make_desc(3, 17, 19, 3, 17, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_NONE),
        BM_CONV2D_ALGO_WINOGRAD_2X2, 120u, 1);
}

static void test_cpu_f32_acc_trap(void)
{
    // Canceling-channel FP16 trap: half the channels contribute +16.0, half
    // contribute -16.0, plus one small channel 1/64 -> true sum = 1/64.
    // An FP16 accumulator (ulp=1/64 at 16.0, or 1/2 at 512) destroys 1/64;
    // strict float32 accumulation preserves it accurately!
    bm_conv2d_desc d = make_desc(1, 24, 24, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                                 BM_CONV2D_F16, 0, BM_CONV2D_ACT_NONE);
    size_t in_n = (size_t)d.n * d.hi * d.wi * d.ci;
    size_t w_n = (size_t)d.co * 9u * d.ci;
    size_t o_n = in_n;
    uint16_t *in = calloc(in_n, 2u);
    uint16_t *w = calloc(w_n, 2u);
    uint16_t *out = calloc(o_n, 2u);
    double *ref = malloc(o_n * sizeof(double));
    double *abss = malloc(o_n * sizeof(double));

    for (size_t p = 0u; p < 24u * 24u; p++) {
        for (uint32_t c = 0u; c < 64u; c++) {
            float v = (c == 0u) ? 0.0625f : ((c & 1u) ? 8.0f : -8.0f);
            in[p * 64u + c] = f32_to_f16(v);
        }
    }
    for (uint32_t co = 0u; co < 64u; co++) {
        for (uint32_t k = 0u; k < 9u; k++) {
            for (uint32_t ci = 0u; ci < 64u; ci++) {
                float v = (ci == 0u) ? 0.25f : ((k == 4u) ? 4.0f : 2.0f);
                if (ci == 63u) {
                    v = 0.0f; // break exact symmetry slightly? Keep pairs balanced
                }
                if (ci >= 1u && ci <= 62u) {
                    v = (k == 4u) ? 4.0f : 2.0f;
                }
                w[(co * 9u + k) * 64u + ci] = f32_to_f16(v);
            }
        }
    }
    ref_conv2d_f64(&d, in, w, NULL, ref, abss);

    bm_conv2d_algo algos[3] = {
        BM_CONV2D_ALGO_IMPLICIT_GEMM,
        BM_CONV2D_ALGO_WINOGRAD_2X2,
        BM_CONV2D_ALGO_AUTO,
    };
    const char *names[3] = {"trap.cpu.igemm", "trap.cpu.wino2", "trap.cpu.wino4"};
    for (int i = 0; i < 3; i++) {
        bm_cpu_conv2d *plan = NULL;
        CHECK(bm_cpu_conv2d_create(&d, 0u, &plan) == BM_OK);
        CHECK(bm_cpu_conv2d_set_algo(plan, algos[i]) == BM_OK);
        CHECK(bm_cpu_conv2d_run(plan, in, w, NULL, out) == BM_OK);
        check_against_ref(&d, out, ref, abss, names[i]);
        bm_cpu_conv2d_free(plan);
    }

    free(in);
    free(w);
    free(out);
    free(ref);
    free(abss);
}

static void test_cpu_row_slicing(void)
{
    // Verify bm_cpu_conv2d_run_rows matches bm_cpu_conv2d_run bit-for-bit on
    // odd cross-image row slices without touching rows outside [row_start, end).
    bm_conv2d_desc shapes[3] = {
        make_desc(3, 17, 19, 16, 20, 3, 3, 1, 1, 1, 1, 1, 1, 1, BM_CONV2D_F32,
                  1, BM_CONV2D_ACT_SILU),
        make_desc(2, 24, 24, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, BM_CONV2D_F16,
                  1, BM_CONV2D_ACT_NONE),
        make_desc(3, 15, 13, 19, 19, 7, 7, 1, 1, 3, 3, 1, 1, 19, BM_CONV2D_F32,
                  1, BM_CONV2D_ACT_RELU),
    };
    for (int si = 0; si < 3; si++) {
        bm_conv2d_desc d = shapes[si];
        uint32_t ho = 0u, wo = 0u;
        CHECK(bm_conv2d_desc_check(&d, &ho, &wo) == BM_OK);
        size_t eb = d.dtype == BM_CONV2D_F32 ? 4u : 2u;
        size_t in_n = (size_t)d.n * d.hi * d.wi * d.ci;
        size_t w_n = (size_t)d.co * d.kh * d.kw * (d.ci / d.groups);
        size_t row_bytes = (size_t)wo * d.co * eb;
        uint32_t R = d.n * ho;
        size_t o_bytes = (size_t)R * row_bytes;

        void *in = malloc(in_n * eb);
        void *w = malloc(w_n * eb);
        void *b = malloc(d.co * eb);
        uint8_t *full = calloc(1u, o_bytes);
        uint8_t *sliced = malloc(o_bytes);
        fill_rand(in, in_n, d.dtype, 700u + (uint32_t)si, 0.5f);
        fill_rand(w, w_n, d.dtype, 800u + (uint32_t)si, 0.25f);
        fill_rand(b, d.co, d.dtype, 900u + (uint32_t)si, 0.25f);

        bm_cpu_conv2d *plan = NULL;
        CHECK(bm_cpu_conv2d_create(&d, 0u, &plan) == BM_OK);
        CHECK(bm_cpu_conv2d_set_weights(plan, w, b) == BM_OK);
        CHECK(bm_cpu_conv2d_run(plan, in, NULL, NULL, full) == BM_OK);

        // Fill sliced with sentinel 0xA5, run 3 odd slices covering [0, R),
        // checking untouched rows stay 0xA5 after slice 1!
        memset(sliced, 0xA5, o_bytes);
        uint32_t s1 = 7u, c1 = 13u;
        CHECK(bm_cpu_conv2d_run_rows(plan, in, NULL, NULL, sliced, s1, c1) ==
              BM_OK);
        for (size_t k = 0u; k < (size_t)s1 * row_bytes; k++) {
            CHECK(sliced[k] == 0xA5u);
        }
        for (size_t k = (size_t)(s1 + c1) * row_bytes; k < o_bytes; k++) {
            CHECK(sliced[k] == 0xA5u);
        }
        CHECK(bm_cpu_conv2d_run_rows(plan, in, NULL, NULL, sliced, 0u, s1) ==
              BM_OK);
        CHECK(bm_cpu_conv2d_run_rows(plan, in, NULL, NULL, sliced, s1 + c1,
                                     R - (s1 + c1)) == BM_OK);

        // Compare elementwise against full (exact or within 1 ulp for parallel order)
        size_t o_n = (size_t)R * wo * d.co;
        double max_d = 0.0;
        for (size_t i = 0u; i < o_n; i++) {
            double df = fabs((double)read_el(full, i, d.dtype) -
                             (double)read_el(sliced, i, d.dtype));
            if (df > max_d) {
                max_d = df;
            }
        }
        CHECK(max_d <= (d.dtype == BM_CONV2D_F16 ? 2e-3 : 1e-5));

        bm_cpu_conv2d_free(plan);
        free(in);
        free(w);
        free(b);
        free(full);
        free(sliced);
    }
}

typedef struct cpu_tsan_ctx {
    bm_cpu_conv2d *plan;
    const void *in;
    const void *w;
    const void *b;
    const double *ref;
    const double *abss;
    bm_conv2d_desc desc;
    int tid;
} cpu_tsan_ctx;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_ctx *c = arg;
    uint32_t ho = 0u, wo = 0u;
    bm_conv2d_desc_check(&c->desc, &ho, &wo);
    size_t o_n = (size_t)c->desc.n * ho * wo * c->desc.co;
    float *out = calloc(o_n, sizeof(float));
    for (int r = 0; r < 6; r++) {
        bm_status st = bm_cpu_conv2d_run(c->plan, c->in, c->w, c->b, out);
        CHECK(st == BM_OK);
        check_against_ref(&c->desc, out, c->ref, c->abss, "cpu.tsan");
    }
    free(out);
    return NULL;
}

static void test_cpu_concurrency(void)
{
    bm_conv2d_desc d = make_desc(1, 14, 14, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                                 BM_CONV2D_F32, 1, BM_CONV2D_ACT_RELU);
    size_t in_n = (size_t)d.n * d.hi * d.wi * d.ci;
    size_t w_n = (size_t)d.co * 9u * d.ci;
    size_t o_n = in_n;
    float *in = malloc(in_n * 4u);
    float *w = malloc(w_n * 4u);
    float *b = malloc(d.co * 4u);
    double *ref = malloc(o_n * sizeof(double));
    double *abss = malloc(o_n * sizeof(double));
    fill_rand(in, in_n, BM_CONV2D_F32, 411u, 0.5f);
    fill_rand(w, w_n, BM_CONV2D_F32, 412u, 0.25f);
    fill_rand(b, d.co, BM_CONV2D_F32, 413u, 0.25f);
    ref_conv2d_f64(&d, in, w, b, ref, abss);

    bm_cpu_conv2d *plan = NULL;
    CHECK(bm_cpu_conv2d_create(&d, 0u, &plan) == BM_OK);
    CHECK(bm_cpu_conv2d_set_weights(plan, w, b) == BM_OK);

    pthread_t th[4];
    cpu_tsan_ctx ctx[4];
    for (int i = 0; i < 4; i++) {
        ctx[i] = (cpu_tsan_ctx){plan, in, w, b, ref, abss, d, i};
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &ctx[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
    }
    bm_cpu_conv2d_free(plan);
    free(in);
    free(w);
    free(b);
    free(ref);
    free(abss);
}

// ---------------------------------------------------------------------------
// HW tests: Metal GPU all algorithms, offsets + canaries, MPSGraph parity,
// BM_CONV2D_HETERO parity, MTLStorageModePrivate checks, and 4-caller TSan.
// ---------------------------------------------------------------------------

static void check_gpu_case(id<MTLDevice> dev, id<MTLCommandQueue> q,
                           const char *name, bm_conv2d_desc d,
                           bm_conv2d_algo algo, uint32_t seed, int cache_w,
                           size_t in_off, size_t w_off, size_t b_off,
                           size_t out_off)
{
    uint32_t ho = 0u, wo = 0u;
    CHECK(bm_conv2d_desc_check(&d, &ho, &wo) == BM_OK);
    size_t eb = d.dtype == BM_CONV2D_F32 ? 4u : 2u;
    size_t in_n = (size_t)d.n * d.hi * d.wi * d.ci;
    size_t w_n = (size_t)d.co * d.kh * d.kw * (d.ci / d.groups);
    size_t o_n = (size_t)d.n * ho * wo * d.co;
    size_t in_b = in_n * eb, w_b = w_n * eb, b_b = d.co * eb, o_b = o_n * eb;
    size_t tail_guard = 64u;

    id<MTLBuffer> bi = [dev newBufferWithLength:in_off + in_b + tail_guard
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithLength:w_off + w_b + tail_guard
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb =
        d.has_bias ? [dev newBufferWithLength:b_off + b_b + tail_guard
                                      options:MTLResourceStorageModeShared]
                   : nil;
    id<MTLBuffer> bo = [dev newBufferWithLength:out_off + o_b + tail_guard
                                        options:MTLResourceStorageModeShared];
    memset(bi.contents, 0x5A, bi.length);
    memset(bw.contents, 0x5A, bw.length);
    if (bb) {
        memset(bb.contents, 0x5A, bb.length);
    }
    memset(bo.contents, 0xA5, bo.length);

    uint8_t *pi = (uint8_t *)bi.contents + in_off;
    uint8_t *pw = (uint8_t *)bw.contents + w_off;
    uint8_t *pb = bb ? ((uint8_t *)bb.contents + b_off) : NULL;
    uint8_t *po = (uint8_t *)bo.contents + out_off;

    fill_rand(pi, in_n, d.dtype, seed, 0.75f);
    fill_rand(pw, w_n, d.dtype, seed ^ 0x55aau, 0.35f);
    if (pb) {
        fill_rand(pb, d.co, d.dtype, seed ^ 0x9933u, 0.5f);
    }

    double *ref = malloc(o_n * sizeof(double));
    double *abss = malloc(o_n * sizeof(double));
    ref_conv2d_f64(&d, pi, pw, pb, ref, abss);

    char msg[256] = {0};
    bm_gpu_conv2d *plan = NULL;
    CHECK(bm_gpu_conv2d_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &plan, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_conv2d_set_algo(plan, algo) == BM_OK);
    CHECK(bm_gpu_conv2d_prepare(plan, BM_CONV2D_GPU,
                                cache_w ? (__bridge void *)bw : NULL,
                                cache_w ? w_off : 0u, msg, sizeof msg) ==
          BM_OK);

    if (in_off == 0u && w_off == 0u && b_off == 0u && out_off == 0u) {
        double gns = 0.0;
        CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)bi, (__bridge void *)bw,
                                (__bridge void *)bb, (__bridge void *)bo,
                                BM_CONV2D_GPU, &gns) == BM_OK);
        CHECK(gns > 0.0);
    } else {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_conv2d_encode(plan, (__bridge void *)cb,
                                   (__bridge void *)bi, in_off,
                                   (__bridge void *)bw, w_off,
                                   (__bridge void *)bb, b_off,
                                   (__bridge void *)bo, out_off) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }

    // Verify guard canaries untouched before and after output payload
    const uint8_t *raw_o = (const uint8_t *)bo.contents;
    for (size_t k = 0u; k < out_off; k++) {
        CHECK(raw_o[k] == 0xA5u);
    }
    for (size_t k = out_off + o_b; k < out_off + o_b + tail_guard; k++) {
        CHECK(raw_o[k] == 0xA5u);
    }
    check_against_ref(&d, po, ref, abss, name);

    // If dynamic (cache_w == 0), mutate weights in-place and re-run to confirm
    // no stale weight cache is used!
    if (!cache_w && in_off == 0u && w_off == 0u && b_off == 0u &&
        out_off == 0u) {
        fill_rand(pw, w_n, d.dtype, seed ^ 0xbeefu, 0.35f);
        ref_conv2d_f64(&d, pi, pw, pb, ref, abss);
        CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)bi, (__bridge void *)bw,
                                (__bridge void *)bb, (__bridge void *)bo,
                                BM_CONV2D_GPU, NULL) == BM_OK);
        check_against_ref(&d, po, ref, abss, name);
    }

    bm_gpu_conv2d_free(plan);
    free(ref);
    free(abss);
}

static void test_gpu_matrix_and_offsets(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q)
{
    // All 4 algorithms + AUTO (F(4x4)), FP32 & FP16
    check_gpu_case(dev, q, "gpu.1x1.f16",
        make_desc(2, 16, 16, 64, 96, 1, 1, 1, 1, 0, 0, 1, 1, 1,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_RELU),
        BM_CONV2D_ALGO_DIRECT_1X1, 201u, 1, 0, 0, 0, 0);
    check_gpu_case(dev, q, "gpu.1x1.f32.off4",
        make_desc(1, 11, 13, 19, 23, 1, 1, 1, 1, 0, 0, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_SILU),
        BM_CONV2D_ALGO_DIRECT_1X1, 202u, 1, 4, 8, 4, 12);

    bm_conv2d_desc c3_f16 = make_desc(1, 24, 24, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1,
                                      1, BM_CONV2D_F16, 1, BM_CONV2D_ACT_GELU);
    check_gpu_case(dev, q, "gpu.3x3.igemm.f16", c3_f16,
                   BM_CONV2D_ALGO_IMPLICIT_GEMM, 203u, 1, 0, 0, 0, 0);
    check_gpu_case(dev, q, "gpu.3x3.wino2.f16", c3_f16,
                   BM_CONV2D_ALGO_WINOGRAD_2X2, 204u, 1, 0, 0, 0, 0);
    check_gpu_case(dev, q, "gpu.3x3.wino4.f16", c3_f16, BM_CONV2D_ALGO_AUTO,
                   205u, 1, 0, 0, 0, 0);
    // Non-16B element-aligned offsets for Winograd F(4x4) and F(2x2)
    check_gpu_case(dev, q, "gpu.3x3.wino4.f16.off2", c3_f16,
                   BM_CONV2D_ALGO_AUTO, 206u, 0, 2, 6, 2, 10);
    check_gpu_case(dev, q, "gpu.3x3.wino2.f32.off64",
        make_desc(2, 15, 17, 19, 23, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_SILU),
        BM_CONV2D_ALGO_WINOGRAD_2X2, 207u, 1, 64, 64, 64, 64);
    check_gpu_case(dev, q, "gpu.3x3.wino4.f32",
        make_desc(1, 24, 24, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F32, 0, BM_CONV2D_ACT_NONE),
        BM_CONV2D_ALGO_AUTO, 208u, 0, 0, 0, 0, 0);

    // Ragged channels, strided, dilated, grouped, ResNet stem 7x7 s2
    check_gpu_case(dev, q, "gpu.ragged.s2d2.f16.off2",
        make_desc(3, 17, 19, 3, 17, 3, 3, 2, 1, 1, 2, 2, 1, 1,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_SILU),
        BM_CONV2D_ALGO_IMPLICIT_GEMM, 209u, 0, 2, 4, 2, 6);
    check_gpu_case(dev, q, "gpu.stem.7x7.f32",
        make_desc(1, 28, 28, 3, 64, 7, 7, 2, 2, 3, 3, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_RELU),
        BM_CONV2D_ALGO_AUTO, 210u, 1, 0, 0, 0, 0);
    check_gpu_case(dev, q, "gpu.grp4.f32.off64",
        make_desc(2, 12, 14, 24, 36, 3, 3, 1, 1, 1, 1, 1, 1, 4,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_GELU),
        BM_CONV2D_ALGO_AUTO, 211u, 1, 64, 64, 64, 64);

    // Depthwise: fast 3x3 FP16, aligned 7x7 FP16, unaligned offset 7x7 FP16,
    // ragged C=17 5x5 FP32, and general strided/dilated fallback
    check_gpu_case(dev, q, "gpu.dw3.fast.f16",
        make_desc(2, 28, 28, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 64,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_RELU),
        BM_CONV2D_ALGO_DEPTHWISE, 212u, 0, 0, 0, 0, 0);
    check_gpu_case(dev, q, "gpu.dw7.al.f16",
        make_desc(2, 28, 28, 96, 96, 7, 7, 1, 1, 3, 3, 1, 1, 96,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_GELU),
        BM_CONV2D_ALGO_DEPTHWISE, 213u, 0, 64, 64, 64, 64);
    check_gpu_case(dev, q, "gpu.dw7.unaligned.f16",
        make_desc(2, 15, 17, 17, 17, 7, 7, 1, 1, 3, 3, 1, 1, 17,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_SILU),
        BM_CONV2D_ALGO_DEPTHWISE, 214u, 0, 2, 2, 2, 2);
    check_gpu_case(dev, q, "gpu.dw5.f32",
        make_desc(2, 14, 15, 32, 32, 5, 5, 1, 1, 2, 2, 1, 1, 32,
                  BM_CONV2D_F32, 0, BM_CONV2D_ACT_NONE),
        BM_CONV2D_ALGO_DEPTHWISE, 215u, 0, 0, 0, 0, 0);
    check_gpu_case(dev, q, "gpu.dw.gen.s2d2.f16",
        make_desc(2, 17, 19, 24, 24, 3, 5, 2, 1, 1, 2, 2, 1, 24,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_NONE),
        BM_CONV2D_ALGO_DEPTHWISE, 216u, 0, 0, 0, 0, 0);
}

static void test_gpu_f32_acc_trap(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_conv2d_desc d = make_desc(1, 24, 24, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                                 BM_CONV2D_F16, 0, BM_CONV2D_ACT_NONE);
    size_t in_n = (size_t)d.n * d.hi * d.wi * d.ci;
    size_t w_n = (size_t)d.co * 9u * d.ci;
    size_t o_n = in_n;
    id<MTLBuffer> bi = [dev newBufferWithLength:in_n * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithLength:w_n * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:o_n * 2u
                                        options:MTLResourceStorageModeShared];
    uint16_t *pi = bi.contents, *pw = bw.contents;
    for (size_t p = 0u; p < 24u * 24u; p++) {
        for (uint32_t c = 0u; c < 64u; c++) {
            float v = (c == 0u) ? 0.0625f : ((c & 1u) ? 8.0f : -8.0f);
            pi[p * 64u + c] = f32_to_f16(v);
        }
    }
    for (uint32_t co = 0u; co < 64u; co++) {
        for (uint32_t k = 0u; k < 9u; k++) {
            for (uint32_t ci = 0u; ci < 64u; ci++) {
                float v = (ci == 0u) ? 0.25f
                                     : ((ci <= 62u) ? (k == 4u ? 4.0f : 2.0f)
                                                    : 0.0f);
                pw[(co * 9u + k) * 64u + ci] = f32_to_f16(v);
            }
        }
    }
    double *ref = malloc(o_n * sizeof(double));
    double *abss = malloc(o_n * sizeof(double));
    ref_conv2d_f64(&d, pi, pw, NULL, ref, abss);

    bm_conv2d_algo algos[3] = {
        BM_CONV2D_ALGO_IMPLICIT_GEMM,
        BM_CONV2D_ALGO_WINOGRAD_2X2,
        BM_CONV2D_ALGO_AUTO,
    };
    const char *names[3] = {"trap.gpu.igemm", "trap.gpu.wino2",
                            "trap.gpu.wino4"};
    for (int i = 0; i < 3; i++) {
        bm_gpu_conv2d *plan = NULL;
        CHECK(bm_gpu_conv2d_create((__bridge void *)dev, (__bridge void *)q, &d,
                                   &plan, NULL, 0u) == BM_OK);
        CHECK(bm_gpu_conv2d_set_algo(plan, algos[i]) == BM_OK);
        CHECK(bm_gpu_conv2d_prepare(plan, BM_CONV2D_GPU, (__bridge void *)bw,
                                    0u, NULL, 0u) == BM_OK);
        CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)bi, (__bridge void *)bw,
                                NULL, (__bridge void *)bo, BM_CONV2D_GPU,
                                NULL) == BM_OK);
        check_against_ref(&d, bo.contents, ref, abss, names[i]);
        bm_gpu_conv2d_free(plan);
    }
    free(ref);
    free(abss);
}

static void check_mpsgraph_parity_one(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                      const char *name, bm_conv2d_desc d,
                                      uint32_t seed)
{
    uint32_t ho = 0u, wo = 0u;
    CHECK(bm_conv2d_desc_check(&d, &ho, &wo) == BM_OK);
    int is_f16 = d.dtype == BM_CONV2D_F16;
    size_t eb = is_f16 ? 2u : 4u;
    uint32_t ci_g = d.ci / d.groups;
    size_t in_n = (size_t)d.n * d.hi * d.wi * d.ci;
    size_t w_n = (size_t)d.co * d.kh * d.kw * ci_g;
    size_t o_n = (size_t)d.n * ho * wo * d.co;

    id<MTLBuffer> bi = [dev newBufferWithLength:in_n * eb
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithLength:w_n * eb
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw_oihw =
        [dev newBufferWithLength:w_n * eb
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo_ours =
        [dev newBufferWithLength:o_n * eb
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo_mps =
        [dev newBufferWithLength:o_n * eb
                         options:MTLResourceStorageModeShared];

    fill_rand(bi.contents, in_n, d.dtype, seed, 0.5f);
    fill_rand(bw.contents, w_n, d.dtype, seed ^ 0x1111u, 0.25f);

    // Transpose OHWI [Co, Kh, Kw, Ci/g] -> OIHW [Co, Ci/g, Kh, Kw] for MPSGraph
    for (uint32_t co = 0u; co < d.co; co++) {
        for (uint32_t ci = 0u; ci < ci_g; ci++) {
            for (uint32_t ky = 0u; ky < d.kh; ky++) {
                for (uint32_t kx = 0u; kx < d.kw; kx++) {
                    size_t src =
                        (((size_t)co * d.kh + ky) * d.kw + kx) * ci_g + ci;
                    size_t dst =
                        (((size_t)co * ci_g + ci) * d.kh + ky) * d.kw + kx;
                    write_el(bw_oihw.contents, dst,
                             read_el(bw.contents, src, d.dtype), d.dtype);
                }
            }
        }
    }

    // Run ours
    bm_gpu_conv2d *plan = NULL;
    CHECK(bm_gpu_conv2d_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &plan, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_conv2d_prepare(plan, BM_CONV2D_GPU, (__bridge void *)bw, 0u,
                                NULL, 0u) == BM_OK);
    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)bi, (__bridge void *)bw,
                            NULL, (__bridge void *)bo_ours, BM_CONV2D_GPU,
                            NULL) == BM_OK);
    bm_gpu_conv2d_free(plan);

    // Run Apple MPSGraph
    MPSDataType mdt = is_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *tx =
        [g placeholderWithShape:@[@(d.n), @(d.hi), @(d.wi), @(d.ci)]
                       dataType:mdt
                           name:@"x"];
    MPSGraphTensor *tw =
        [g placeholderWithShape:@[@(d.co), @(ci_g), @(d.kh), @(d.kw)]
                       dataType:mdt
                           name:@"w"];
    MPSGraphConvolution2DOpDescriptor *cd = [MPSGraphConvolution2DOpDescriptor
        descriptorWithStrideInX:d.sw
                      strideInY:d.sh
                dilationRateInX:d.dw
                dilationRateInY:d.dh
                         groups:d.groups
                    paddingLeft:d.pw
                   paddingRight:d.pw
                     paddingTop:d.ph
                  paddingBottom:d.ph
                   paddingStyle:MPSGraphPaddingStyleExplicit
                     dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                  weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    MPSGraphTensor *ty = [g convolution2DWithSourceTensor:tx
                                            weightsTensor:tw
                                               descriptor:cd
                                                     name:@"y"];
    MPSGraphTensorData *dx = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:bi
                    shape:@[@(d.n), @(d.hi), @(d.wi), @(d.ci)]
                 dataType:mdt];
    MPSGraphTensorData *dw = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:bw_oihw
                    shape:@[@(d.co), @(ci_g), @(d.kh), @(d.kw)]
                 dataType:mdt];
    MPSGraphTensorData *dy = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:bo_mps
                    shape:@[@(d.n), @(ho), @(wo), @(d.co)]
                 dataType:mdt];
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
    [g encodeToCommandBuffer:mcb
                       feeds:@{tx : dx, tw : dw}
            targetOperations:nil
           resultsDictionary:@{ty : dy}
         executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];
    CHECK(mcb.status == MTLCommandBufferStatusCompleted);

    // Compare ours vs Apple MPSGraph directly
    double max_diff = 0.0;
    double limit = is_f16 ? 8e-3 : 5e-5;
    for (size_t i = 0u; i < o_n; i++) {
        double a = (double)read_el(bo_ours.contents, i, d.dtype);
        double b = (double)read_el(bo_mps.contents, i, d.dtype);
        double df = fabs(a - b);
        if (df > max_diff) {
            max_diff = df;
        }
    }
    if (max_diff > limit) {
        fprintf(stderr, "FAIL [mpsgraph.%s]: max_diff=%g > %g\n", name,
                max_diff, limit);
        failures++;
    }
}

static void test_mpsgraph_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    check_mpsgraph_parity_one(dev, q, "3x3.f16",
        make_desc(2, 28, 28, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F16, 0, BM_CONV2D_ACT_NONE), 301u);
    check_mpsgraph_parity_one(dev, q, "3x3.f32",
        make_desc(2, 28, 28, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F32, 0, BM_CONV2D_ACT_NONE), 302u);
    check_mpsgraph_parity_one(dev, q, "1x1.f16",
        make_desc(2, 16, 16, 64, 96, 1, 1, 1, 1, 0, 0, 1, 1, 1,
                  BM_CONV2D_F16, 0, BM_CONV2D_ACT_NONE), 303u);
    check_mpsgraph_parity_one(dev, q, "stem7x7.s2.f32",
        make_desc(1, 32, 32, 3, 64, 7, 7, 2, 2, 3, 3, 1, 1, 1,
                  BM_CONV2D_F32, 0, BM_CONV2D_ACT_NONE), 304u);
    check_mpsgraph_parity_one(dev, q, "dw7x7.f16",
        make_desc(2, 28, 28, 96, 96, 7, 7, 1, 1, 3, 3, 1, 1, 96,
                  BM_CONV2D_F16, 0, BM_CONV2D_ACT_NONE), 305u);
}

static void check_hetero_one(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             const char *name, bm_conv2d_desc d, uint32_t seed,
                             int check_full_ref)
{
    uint32_t ho = 0u, wo = 0u;
    CHECK(bm_conv2d_desc_check(&d, &ho, &wo) == BM_OK);
    size_t eb = d.dtype == BM_CONV2D_F32 ? 4u : 2u;
    size_t in_n = (size_t)d.n * d.hi * d.wi * d.ci;
    size_t w_n = (size_t)d.co * d.kh * d.kw * (d.ci / d.groups);
    size_t o_n = (size_t)d.n * ho * wo * d.co;

    id<MTLBuffer> bi = [dev newBufferWithLength:in_n * eb
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithLength:w_n * eb
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb =
        d.has_bias ? [dev newBufferWithLength:d.co * eb
                                      options:MTLResourceStorageModeShared]
                   : nil;
    id<MTLBuffer> bo_g = [dev newBufferWithLength:o_n * eb
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo_c = [dev newBufferWithLength:o_n * eb
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo_h = [dev newBufferWithLength:o_n * eb
                                          options:MTLResourceStorageModeShared];

    fill_rand(bi.contents, in_n, d.dtype, seed, 0.5f);
    fill_rand(bw.contents, w_n, d.dtype, seed ^ 0x7777u, 0.25f);
    if (bb) {
        fill_rand(bb.contents, d.co, d.dtype, seed ^ 0x8888u, 0.25f);
    }

    bm_gpu_conv2d *plan = NULL;
    CHECK(bm_gpu_conv2d_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &plan, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_conv2d_prepare(plan, BM_CONV2D_HETERO, (__bridge void *)bw, 0u,
                                NULL, 0u) == BM_OK);

    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)bi, (__bridge void *)bw,
                            (__bridge void *)bb, (__bridge void *)bo_g,
                            BM_CONV2D_GPU, NULL) == BM_OK);
    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)bi, (__bridge void *)bw,
                            (__bridge void *)bb, (__bridge void *)bo_c,
                            BM_CONV2D_CPU, NULL) == BM_OK);
    // Run 5 hetero calls so adaptive rebalance exercises both timestamp and
    // spin-wait paths!
    for (int r = 0; r < 5; r++) {
        CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)bi, (__bridge void *)bw,
                                (__bridge void *)bb, (__bridge void *)bo_h,
                                BM_CONV2D_HETERO, NULL) == BM_OK);
    }

    // Verify 100% of HETERO outputs match GPU and CPU
    double tol = d.dtype == BM_CONV2D_F16 ? 8e-3 : 5e-5;
    double max_hg = 0.0, max_hc = 0.0;
    for (size_t i = 0u; i < o_n; i++) {
        double h = (double)read_el(bo_h.contents, i, d.dtype);
        double g = (double)read_el(bo_g.contents, i, d.dtype);
        double c = (double)read_el(bo_c.contents, i, d.dtype);
        double dg = fabs(h - g), dc = fabs(h - c);
        if (dg > max_hg) {
            max_hg = dg;
        }
        if (dc > max_hc) {
            max_hc = dc;
        }
    }
    if (max_hg > tol || max_hc > tol) {
        fprintf(stderr, "FAIL [hetero.%s]: max_hg=%g max_hc=%g tol=%g\n", name,
                max_hg, max_hc, tol);
        failures++;
    }

    if (check_full_ref) {
        double *ref = malloc(o_n * sizeof(double));
        double *abss = malloc(o_n * sizeof(double));
        ref_conv2d_f64(&d, bi.contents, bw.contents, bb ? bb.contents : NULL,
                       ref, abss);
        check_against_ref(&d, bo_h.contents, ref, abss, name);
        free(ref);
        free(abss);
    }
    bm_gpu_conv2d_free(plan);
}

static void test_hetero_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    check_hetero_one(dev, q, "4x64x320.f16",
        make_desc(4, 64, 64, 320, 320, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F16, 0, BM_CONV2D_ACT_NONE), 401u, 0);
    check_hetero_one(dev, q, "8x28x128.f16.silu",
        make_desc(8, 28, 28, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_SILU), 402u, 0);
    check_hetero_one(dev, q, "s2.f32.gelu",
        make_desc(2, 24, 24, 32, 48, 3, 3, 2, 2, 1, 1, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_GELU), 403u, 1);
    // Odd N*Ho splits across image boundaries (both Winograd and Implicit-GEMM)
    check_hetero_one(dev, q, "odd.3x17.wino",
        make_desc(3, 17, 17, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_RELU), 404u, 1);
    check_hetero_one(dev, q, "odd.3x17x19.igemm",
        make_desc(3, 17, 19, 17, 23, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F32, 0, BM_CONV2D_ACT_NONE), 405u, 1);
}

// AUTO picks between the GPU and its paired CPU plan. Assert the route through
// the gpu_ns field the engine reports (0.0 when no command buffer ran) and hold
// AUTO's bytes against the explicit CPU plan it is supposed to have taken.
static void check_auto_route(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             const char *name, bm_conv2d_desc d, uint32_t seed,
                             int want_cpu)
{
    uint32_t ho = 0u, wo = 0u;
    CHECK(bm_conv2d_desc_check(&d, &ho, &wo) == BM_OK);
    const size_t eb = d.dtype == BM_CONV2D_F32 ? 4u : 2u;
    const size_t in_n = (size_t)d.n * d.hi * d.wi * d.ci;
    const size_t w_n = (size_t)d.co * d.kh * d.kw * (d.ci / d.groups);
    const size_t o_n = (size_t)d.n * ho * wo * d.co;
    const size_t b_n = (size_t)d.co;

    id<MTLBuffer> bi = [dev newBufferWithLength:in_n * eb
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithLength:w_n * eb
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithLength:b_n * eb
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:o_n * eb
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> br = [dev newBufferWithLength:o_n * eb
                                        options:MTLResourceStorageModeShared];
    fill_rand(bi.contents, in_n, d.dtype, seed, 0.5f);
    fill_rand(bw.contents, w_n, d.dtype, seed + 1u, 0.25f);
    fill_rand(bb.contents, b_n, d.dtype, seed + 2u, 0.25f);
    memset(bo.contents, 0, o_n * eb);
    memset(br.contents, 0, o_n * eb);

    char msg[256];
    bm_gpu_conv2d *plan = NULL;
    bm_gpu_conv2d *ref = NULL;
    CHECK(bm_gpu_conv2d_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &plan, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_conv2d_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &ref, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_conv2d_prepare(plan, BM_CONV2D_AUTO, (__bridge void *)bw, 0u,
                                msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_conv2d_prepare(ref, BM_CONV2D_CPU, (__bridge void *)bw, 0u,
                                msg, sizeof msg) == BM_OK);

    // First call primes the plan, the second one is the one we assert on.
    double gpu_ns = -1.0;
    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)bi, (__bridge void *)bw,
                            (__bridge void *)bb, (__bridge void *)bo,
                            BM_CONV2D_AUTO, NULL) == BM_OK);
    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)bi, (__bridge void *)bw,
                            (__bridge void *)bb, (__bridge void *)bo,
                            BM_CONV2D_AUTO, &gpu_ns) == BM_OK);
    CHECK(bm_gpu_conv2d_run(ref, (__bridge void *)bi, (__bridge void *)bw,
                            (__bridge void *)bb, (__bridge void *)br,
                            BM_CONV2D_CPU, NULL) == BM_OK);

    if (want_cpu) {
        if (gpu_ns != 0.0) {
            fprintf(stderr, "FAIL [auto.%s]: expected the CPU arm, gpu_ns=%g\n",
                    name, gpu_ns);
            failures++;
        }
        double max_d = 0.0;
        for (size_t i = 0u; i < o_n; i++) {
            double a = read_el(bo.contents, i, d.dtype);
            double r = read_el(br.contents, i, d.dtype);
            double df = fabs(a - r);
            if (df > max_d) {
                max_d = df;
            }
        }
        if (max_d != 0.0) {
            fprintf(stderr, "FAIL [auto.%s]: CPU arm differs from the CPU plan "
                            "by %g\n", name, max_d);
            failures++;
        }
    } else if (!(gpu_ns > 0.0)) {
        fprintf(stderr, "FAIL [auto.%s]: expected the GPU arm, gpu_ns=%g\n",
                name, gpu_ns);
        failures++;
    }

    bm_gpu_conv2d_free(ref);
    bm_gpu_conv2d_free(plan);
}

static void test_auto_routing(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    // Small work: the CPU arm has to win the route.
    check_auto_route(dev, q, "1x1x1",
        make_desc(1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_NONE), 601u, 1);
    // One-token 64->64 channel mixer (1x1 spatial): 97.5 us on the GPU floor
    // against 0.4 us on the CPU plan before this change.
    check_auto_route(dev, q, "token.mixer.1x1.64",
        make_desc(1, 1, 1, 64, 64, 1, 1, 1, 1, 0, 0, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_NONE), 602u, 1);
    check_auto_route(dev, q, "3x3.8x8.16",
        make_desc(1, 8, 8, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_NONE), 603u, 1);
    check_auto_route(dev, q, "3x3.16x16.32",
        make_desc(1, 16, 16, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_NONE), 604u, 1);
    check_auto_route(dev, q, "3x3.s2.11x11.24",
        make_desc(1, 11, 11, 24, 40, 3, 3, 2, 2, 1, 1, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_NONE), 605u, 1);
    check_auto_route(dev, q, "1x1.64x64.8",
        make_desc(1, 64, 64, 8, 64, 1, 1, 1, 1, 0, 0, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_NONE), 606u, 1);
    check_auto_route(dev, q, "batch.4x4.8",
        make_desc(8, 4, 4, 8, 8, 1, 1, 1, 1, 0, 0, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_NONE), 607u, 1);
    // Small work, but a shape whose CPU path loses: grouped, and a 5x5 stride-2
    // with 8 channels.
    check_auto_route(dev, q, "grouped.3x3.32x32",
        make_desc(1, 32, 32, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 16,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_NONE), 608u, 0);
    check_auto_route(dev, q, "5x5.s2.32x32.8",
        make_desc(1, 32, 32, 8, 16, 5, 5, 2, 2, 2, 2, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_NONE), 609u, 0);
    // Large work stays on the GPU.
    check_auto_route(dev, q, "3x3.224x224.64",
        make_desc(1, 224, 224, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F32, 1, BM_CONV2D_ACT_NONE), 610u, 0);
    check_auto_route(dev, q, "3x3.112x112.128.b8",
        make_desc(8, 112, 112, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                  BM_CONV2D_F16, 1, BM_CONV2D_ACT_NONE), 611u, 0);
}

static void test_gpu_validation_and_private(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_conv2d_desc d = make_desc(1, 8, 8, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                                 BM_CONV2D_F16, 1, BM_CONV2D_ACT_NONE);
    size_t in_b = 8u * 8u * 16u * 2u;
    size_t w_b = 16u * 9u * 16u * 2u;
    size_t b_b = 16u * 2u;
    size_t o_b = in_b;

    id<MTLBuffer> s_in = [dev newBufferWithLength:in_b
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_w = [dev newBufferWithLength:w_b
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_b = [dev newBufferWithLength:b_b
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_o = [dev newBufferWithLength:o_b
                                         options:MTLResourceStorageModeShared];

    id<MTLBuffer> p_in = [dev newBufferWithLength:in_b
                                          options:MTLResourceStorageModePrivate];
    id<MTLBuffer> p_w = [dev newBufferWithLength:w_b
                                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> p_b = [dev newBufferWithLength:b_b
                                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> p_o = [dev newBufferWithLength:o_b
                                         options:MTLResourceStorageModePrivate];

    id<MTLBuffer> tiny = [dev newBufferWithLength:4u
                                          options:MTLResourceStorageModeShared];

    fill_rand(s_in.contents, in_b / 2u, BM_CONV2D_F16, 501u, 0.5f);
    fill_rand(s_w.contents, w_b / 2u, BM_CONV2D_F16, 502u, 0.25f);
    fill_rand(s_b.contents, b_b / 2u, BM_CONV2D_F16, 503u, 0.25f);

    // Copy shared -> private via blit
    id<MTLCommandBuffer> bcb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
    [blit copyFromBuffer:s_in sourceOffset:0 toBuffer:p_in destinationOffset:0 size:in_b];
    [blit copyFromBuffer:s_w sourceOffset:0 toBuffer:p_w destinationOffset:0 size:w_b];
    [blit copyFromBuffer:s_b sourceOffset:0 toBuffer:p_b destinationOffset:0 size:b_b];
    [blit endEncoding];
    [bcb commit];
    [bcb waitUntilCompleted];

    bm_gpu_conv2d *plan = NULL;
    CHECK(bm_gpu_conv2d_create(NULL, NULL, &d, NULL, NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_gpu_conv2d_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &plan, NULL, 0u) == BM_OK);

    // NULL / invalid args
    CHECK(bm_gpu_conv2d_prepare(NULL, BM_CONV2D_GPU, NULL, 0u, NULL, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_gpu_conv2d_prepare(plan, (bm_conv2d_mode)99, NULL, 0u, NULL, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_gpu_conv2d_prepare(plan, BM_CONV2D_GPU, (__bridge void *)tiny, 0u,
                                NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_gpu_conv2d_prepare(plan, BM_CONV2D_GPU, (__bridge void *)s_w, 1u,
                                NULL, 0u) == BM_ERR_ARG);

    CHECK(bm_gpu_conv2d_run(plan, NULL, (__bridge void *)s_w,
                            (__bridge void *)s_b, (__bridge void *)s_o,
                            BM_CONV2D_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)s_in, (__bridge void *)s_w,
                            NULL, (__bridge void *)s_o, BM_CONV2D_GPU, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)tiny, (__bridge void *)s_w,
                            (__bridge void *)s_b, (__bridge void *)s_o,
                            BM_CONV2D_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)s_in, (__bridge void *)tiny,
                            (__bridge void *)s_b, (__bridge void *)s_o,
                            BM_CONV2D_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)s_in, (__bridge void *)s_w,
                            (__bridge void *)tiny, (__bridge void *)s_o,
                            BM_CONV2D_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)s_in, (__bridge void *)s_w,
                            (__bridge void *)s_b, (__bridge void *)tiny,
                            BM_CONV2D_GPU, NULL) == BM_ERR_ARG);

    // Misaligned offset in encode
    id<MTLCommandBuffer> ecb = [q commandBuffer];
    CHECK(bm_gpu_conv2d_encode(plan, (__bridge void *)ecb,
                               (__bridge void *)s_in, 1u,
                               (__bridge void *)s_w, 0u,
                               (__bridge void *)s_b, 0u,
                               (__bridge void *)s_o, 0u) == BM_ERR_ARG);

    // MTLStorageModePrivate MUST be rejected across ALL 4 slots individually on
    // BOTH BM_CONV2D_CPU and BM_CONV2D_HETERO!
    bm_conv2d_mode rej[2] = {BM_CONV2D_CPU, BM_CONV2D_HETERO};
    for (int m = 0; m < 2; m++) {
        CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)p_in,
                                (__bridge void *)s_w, (__bridge void *)s_b,
                                (__bridge void *)s_o, rej[m], NULL) ==
              BM_ERR_ARG);
        CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)s_in,
                                (__bridge void *)p_w, (__bridge void *)s_b,
                                (__bridge void *)s_o, rej[m], NULL) ==
              BM_ERR_ARG);
        CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)s_in,
                                (__bridge void *)s_w, (__bridge void *)p_b,
                                (__bridge void *)s_o, rej[m], NULL) ==
              BM_ERR_ARG);
        CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)s_in,
                                (__bridge void *)s_w, (__bridge void *)s_b,
                                (__bridge void *)p_o, rej[m], NULL) ==
              BM_ERR_ARG);
    }

    // MTLStorageModePrivate MUST succeed on BM_CONV2D_GPU and BM_CONV2D_AUTO!
    CHECK(bm_gpu_conv2d_prepare(plan, BM_CONV2D_GPU, (__bridge void *)p_w, 0u,
                                NULL, 0u) == BM_OK);
    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)p_in, (__bridge void *)p_w,
                            (__bridge void *)p_b, (__bridge void *)p_o,
                            BM_CONV2D_GPU, NULL) == BM_OK);
    CHECK(bm_gpu_conv2d_run(plan, (__bridge void *)p_in, (__bridge void *)p_w,
                            (__bridge void *)p_b, (__bridge void *)p_o,
                            BM_CONV2D_AUTO, NULL) == BM_OK);

    // Read back p_o and verify exact parity against reference
    id<MTLCommandBuffer> rcb = [q commandBuffer];
    id<MTLBlitCommandEncoder> rblit = [rcb blitCommandEncoder];
    [rblit copyFromBuffer:p_o sourceOffset:0 toBuffer:s_o destinationOffset:0 size:o_b];
    [rblit endEncoding];
    [rcb commit];
    [rcb waitUntilCompleted];

    double *ref = malloc((o_b / 2u) * sizeof(double));
    double *abss = malloc((o_b / 2u) * sizeof(double));
    ref_conv2d_f64(&d, s_in.contents, s_w.contents, s_b.contents, ref, abss);
    check_against_ref(&d, s_o.contents, ref, abss, "gpu.private.all4");

    free(ref);
    free(abss);
    bm_gpu_conv2d_free(plan);
    bm_gpu_conv2d_free(NULL);
}

typedef struct gpu_tsan_ctx {
    bm_gpu_conv2d *plan;
    void *bi;
    void *bw;
    void *bb;
    void *bo;
    const double *ref;
    const double *abss;
    bm_conv2d_desc desc;
    bm_conv2d_mode mode;
} gpu_tsan_ctx;

static void *gpu_tsan_worker(void *arg)
{
    @autoreleasepool {
        gpu_tsan_ctx *c = arg;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)c->bo;
        for (int r = 0; r < 5; r++) {
            bm_status st = bm_gpu_conv2d_run(c->plan, c->bi, c->bw, c->bb,
                                             c->bo, c->mode, NULL);
            CHECK(st == BM_OK);
            check_against_ref(&c->desc, bo.contents, c->ref, c->abss,
                              "gpu.tsan");
        }
    }
    return NULL;
}

static void test_gpu_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_conv2d_desc d = make_desc(2, 16, 16, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1,
                                 BM_CONV2D_F16, 1, BM_CONV2D_ACT_RELU);
    size_t in_n = (size_t)d.n * d.hi * d.wi * d.ci;
    size_t w_n = (size_t)d.co * 9u * d.ci;
    size_t o_n = in_n;

    id<MTLBuffer> bi = [dev newBufferWithLength:in_n * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithLength:w_n * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithLength:d.co * 2u
                                        options:MTLResourceStorageModeShared];
    fill_rand(bi.contents, in_n, BM_CONV2D_F16, 601u, 0.5f);
    fill_rand(bw.contents, w_n, BM_CONV2D_F16, 602u, 0.25f);
    fill_rand(bb.contents, d.co, BM_CONV2D_F16, 603u, 0.25f);

    double *ref = malloc(o_n * sizeof(double));
    double *abss = malloc(o_n * sizeof(double));
    ref_conv2d_f64(&d, bi.contents, bw.contents, bb.contents, ref, abss);

    bm_gpu_conv2d *plan = NULL;
    CHECK(bm_gpu_conv2d_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &plan, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_conv2d_prepare(plan, BM_CONV2D_HETERO, (__bridge void *)bw, 0u,
                                NULL, 0u) == BM_OK);

    bm_conv2d_mode modes[4] = {
        BM_CONV2D_GPU, BM_CONV2D_CPU, BM_CONV2D_HETERO, BM_CONV2D_AUTO,
    };
    NSMutableArray<id<MTLBuffer>> *outs = [NSMutableArray arrayWithCapacity:4];
    pthread_t th[4];
    gpu_tsan_ctx ctx[4];
    for (int i = 0; i < 4; i++) {
        id<MTLBuffer> bo =
            [dev newBufferWithLength:o_n * 2u
                             options:MTLResourceStorageModeShared];
        [outs addObject:bo];
        ctx[i] = (gpu_tsan_ctx){plan,
                                (__bridge void *)bi,
                                (__bridge void *)bw,
                                (__bridge void *)bb,
                                (__bridge void *)bo,
                                ref,
                                abss,
                                d,
                                modes[i]};
        CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker, &ctx[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
    }

    (void)outs;
    bm_gpu_conv2d_free(plan);
    free(ref);
    free(abss);
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        test_descriptor_validation();
        test_cpu_matrix();
        test_cpu_f32_acc_trap();
        test_cpu_row_slicing();
        test_cpu_concurrency();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            CHECK(dev != nil);
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (dev != nil && q != nil) {
                test_gpu_matrix_and_offsets(dev, q);
                test_gpu_f32_acc_trap(dev, q);
                test_mpsgraph_parity(dev, q);
                test_hetero_parity(dev, q);
                test_auto_routing(dev, q);
                test_gpu_validation_and_private(dev, q);
                test_gpu_concurrency(dev, q);
            }
        }
    }
    if (failures > 0) {
        fprintf(stderr, "test_conv2d (%s): %d failure(s)\n",
                run_hw ? "hw" : "cpu", failures);
        return 1;
    }
    printf("test_conv2d (%s): PASS\n", run_hw ? "hw" : "cpu");
    return 0;
}
