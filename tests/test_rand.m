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

#include <baremetal/rand.h>

#define TEST_PI 3.14159265358979323846264338327950288
#define TEST_SQRT1_2 0.70710678118654752440084436210484904

static _Atomic int g_fails = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            atomic_fetch_add(&g_fails, 1);                                     \
        }                                                                      \
    } while (0)

static inline uint16_t f32_to_f16(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t b;
    memcpy(&b, &h, sizeof b);
    return b;
}

static double norm_cdf(double x)
{
    return 0.5 * erfc(-x * TEST_SQRT1_2);
}

static double norm_pdf(double x)
{
    return exp(-0.5 * x * x) / sqrt(2.0 * TEST_PI);
}

static double black_scholes(const bm_rand_gbm_option *opt)
{
    const double spot = (double)opt->s0;
    const double k = (double)opt->strike;
    const double r = (double)opt->rate;
    const double sig = (double)opt->sigma;
    const double t = (double)opt->maturity;
    const double disc = exp(-r * t);
    if (sig == 0.0) {
        double fwd = spot * exp(r * t);
        return opt->is_put ? disc * (k > fwd ? k - fwd : 0.0)
                           : disc * (fwd > k ? fwd - k : 0.0);
    }
    const double vs = sig * sqrt(t);
    const double d1 = (log(spot / k) + (r + 0.5 * sig * sig) * t) / vs;
    const double d2 = d1 - vs;
    if (opt->is_put) {
        return k * disc * norm_cdf(-d2) - spot * norm_cdf(-d1);
    }
    return spot * norm_cdf(d1) - k * disc * norm_cdf(d2);
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static int check_canaries(const uint8_t *buf, size_t off, size_t payload,
                          size_t total)
{
    for (size_t i = 0u; i < off; i++) {
        if (buf[i] != 0xA5u) {
            return 0;
        }
    }
    for (size_t i = off + payload; i < total; i++) {
        if (buf[i] != 0xA5u) {
            return 0;
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// CPU Non-HW Tests
// ---------------------------------------------------------------------------

static void test_philox_kat(void)
{
    // Official Salmon et al. (SC11) Random123 Philox-4x32-10 KAT vectors
    const struct {
        uint32_t ctr[4];
        uint32_t key[2];
        uint32_t exp[4];
    } kats[3] = {
        {{0u, 0u, 0u, 0u},
         {0u, 0u},
         {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}},
        {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu},
         {0xffffffffu, 0xffffffffu},
         {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}},
        {{0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u},
         {0xa4093822u, 0x299f31d0u},
         {0xd16cfe09u, 0x94fdcceb, 0x5001e420u, 0x24126ea1u}},
    };

    for (int t = 0; t < 3; t++) {
        uint32_t out[4] = {0u, 0u, 0u, 0u};
        bm_rand_philox4x32_10(kats[t].ctr, kats[t].key, out);
        CHECK(memcmp(out, kats[t].exp, sizeof out) == 0,
              "Philox-4x32-10 KAT mismatch");
    }

    // Verify bm_cpu_rand_uniform(U32, seed=0, offset=0) matches zero KAT
    uint32_t u4[4] = {0};
    bm_rand_uniform_desc ud = {.dtype = BM_RAND_U32,
                               .count = 4ull,
                               .seed = 0ull,
                               .offset = 0ull};
    CHECK(bm_cpu_rand_uniform(&ud, u4, 1u) == BM_OK, "uniform U32 zero KAT rc");
    CHECK(memcmp(u4, kats[0].exp, sizeof u4) == 0,
          "uniform U32 zero KAT bit-exact");
}

static void test_validation(void)
{
    CHECK(bm_rand_uniform_desc_check(NULL) == BM_ERR_ARG, "null uniform desc");
    CHECK(bm_rand_normal_desc_check(NULL) == BM_ERR_ARG, "null normal desc");
    CHECK(bm_rand_sobol_desc_check(NULL) == BM_ERR_ARG, "null sobol desc");
    CHECK(bm_rand_categorical_desc_check(NULL) == BM_ERR_ARG, "null cat desc");
    CHECK(bm_rand_mc_gbm_desc_check(NULL) == BM_ERR_ARG, "null mc desc");
    CHECK(bm_rand_gbm_option_check(NULL) == BM_ERR_ARG, "null opt");

    bm_rand_uniform_desc ud = {.dtype = BM_RAND_F32,
                               .count = 16ull,
                               .low = 0.0,
                               .high = 1.0};
    CHECK(bm_rand_uniform_desc_check(&ud) == BM_OK, "valid uniform");
    ud.low = 1.0;
    CHECK(bm_rand_uniform_desc_check(&ud) == BM_ERR_ARG, "low == high");
    ud.low = NAN;
    CHECK(bm_rand_uniform_desc_check(&ud) == BM_ERR_ARG, "low NaN");
    ud.low = 0.0;
    ud.dtype = BM_RAND_U32;
    ud.flags = BM_RAND_UNIFORM_OPEN;
    CHECK(bm_rand_uniform_desc_check(&ud) == BM_ERR_ARG, "U32 open flag");
    ud.flags = 0u;
    ud.offset = UINT64_MAX - 4ull;
    CHECK(bm_rand_uniform_desc_check(&ud) == BM_ERR_ARG, "offset overflow");

    bm_rand_normal_desc nd = {
        .dtype = BM_RAND_F32, .count = 16ull, .mean = 0.0, .stddev = 1.0};
    CHECK(bm_rand_normal_desc_check(&nd) == BM_OK, "valid normal");
    nd.dtype = BM_RAND_U32;
    CHECK(bm_rand_normal_desc_check(&nd) == BM_ERR_ARG, "normal U32");
    nd.dtype = BM_RAND_F32;
    nd.stddev = 0.0;
    CHECK(bm_rand_normal_desc_check(&nd) == BM_ERR_ARG, "normal stddev 0");
    nd.stddev = 1.0;
    nd.flags = BM_RAND_NORMAL_TRUNCATED;
    nd.trunc_lo = 2.0;
    nd.trunc_hi = 1.0;
    CHECK(bm_rand_normal_desc_check(&nd) == BM_ERR_ARG, "trunc lo > hi");

    bm_rand_sobol_desc sd = {.dtype = BM_RAND_F32, .n_points = 16ull, .dim = 4u};
    CHECK(bm_rand_sobol_desc_check(&sd) == BM_OK, "valid sobol");
    sd.dim = 65u;
    CHECK(bm_rand_sobol_desc_check(&sd) == BM_ERR_ARG, "sobol dim > 64");
    sd.dim = 4u;
    sd.dtype = BM_RAND_U32;
    sd.flags = BM_RAND_SOBOL_NORMAL;
    CHECK(bm_rand_sobol_desc_check(&sd) == BM_ERR_ARG, "sobol normal U32");
    sd.dtype = BM_RAND_F32;
    sd.flags = 0u;
    sd.offset = (1ull << 32) - 8ull;
    CHECK(bm_rand_sobol_desc_check(&sd) == BM_ERR_ARG, "sobol 2^32 overflow");

    bm_rand_categorical_desc cd = {.logit_dtype = BM_RAND_F32,
                                   .batch = 2u,
                                   .vocab = 8u,
                                   .num_samples = 1u,
                                   .temperature = 1.0f};
    CHECK(bm_rand_categorical_desc_check(&cd) == BM_OK, "valid cat");
    cd.temperature = 0.0f;
    CHECK(bm_rand_categorical_desc_check(&cd) == BM_ERR_ARG, "cat temp 0");
    cd.temperature = 1.0f;
    float dummy_l[16] = {0};
    CHECK(bm_cpu_rand_categorical(&cd, dummy_l, (uint32_t *)dummy_l, 1u) ==
              BM_ERR_ARG,
          "cat overlap rejected");

    bm_rand_mc_gbm_desc md = {
        .n_options = 1u, .n_paths = 100u, .n_steps = 16u, .flags = 0u};
    CHECK(bm_rand_mc_gbm_desc_check(&md) == BM_OK, "valid mc");
    md.flags = BM_RAND_MC_ANTITHETIC;
    md.n_paths = 101u;
    CHECK(bm_rand_mc_gbm_desc_check(&md) == BM_ERR_ARG, "mc anti odd paths");
    md.n_paths = 100u;
    md.flags = BM_RAND_MC_SOBOL;
    md.n_steps = 65u;
    CHECK(bm_rand_mc_gbm_desc_check(&md) == BM_ERR_ARG, "mc sobol steps > 64");

    bm_rand_gbm_option opt = {.s0 = 100.0f,
                              .strike = 100.0f,
                              .rate = 0.05f,
                              .sigma = 0.2f,
                              .maturity = 1.0f};
    CHECK(bm_rand_gbm_option_check(&opt) == BM_OK, "valid opt");
    opt.pad0 = 1u;
    CHECK(bm_rand_gbm_option_check(&opt) == BM_ERR_ARG, "opt pad0 != 0");
    opt.pad0 = 0u;
    opt.s0 = 0.0f;
    CHECK(bm_rand_gbm_option_check(&opt) == BM_ERR_ARG, "opt s0 == 0");
}

static void test_cpu_determinism_and_skipahead(void)
{
    const uint64_t counts[] = {1ull, 3ull, 7ull, 17ull, 65ull, 1021ull, 65537ull};
    const uint64_t offsets[] = {0ull, 1ull, 2ull, 3ull, 13ull, 4294967293ull};
    const bm_rand_dtype dts[] = {BM_RAND_U32, BM_RAND_F32, BM_RAND_F16,
                                 BM_RAND_F64};

    // Uniform 1T vs 10T + skip-ahead concatenation across all dtypes & odd splits
    for (size_t di = 0u; di < 4u; di++) {
        const bm_rand_dtype dt = dts[di];
        const size_t eb =
            (dt == BM_RAND_F64) ? 8u : ((dt == BM_RAND_F16) ? 2u : 4u);
        for (size_t ci = 0u; ci < sizeof counts / sizeof counts[0]; ci++) {
            const uint64_t n = counts[ci];
            const uint64_t off = offsets[ci % (sizeof offsets / sizeof offsets[0])];
            const uint32_t flg =
                (dt == BM_RAND_U32) ? 0u : ((ci & 1u) ? BM_RAND_UNIFORM_OPEN : 0u);
            bm_rand_uniform_desc d = {.dtype = dt,
                                      .count = n,
                                      .seed = 0x123456789ABCDEF0ull ^ (uint64_t)di,
                                      .offset = off,
                                      .low = -2.5,
                                      .high = 5.25,
                                      .flags = flg};
            uint8_t *a = (uint8_t *)malloc((size_t)n * eb);
            uint8_t *b = (uint8_t *)malloc((size_t)n * eb);
            uint8_t *c = (uint8_t *)malloc((size_t)n * eb);
            CHECK(bm_cpu_rand_uniform(&d, a, 1u) == BM_OK, "unif 1T");
            CHECK(bm_cpu_rand_uniform(&d, b, 0u) == BM_OK, "unif autoT");
            CHECK(memcmp(a, b, (size_t)n * eb) == 0, "unif 1T == autoT");

            if (n > 1ull) {
                uint64_t sp = (n / 3ull) | 1ull; // odd split!
                if (sp >= n) {
                    sp = n - 1ull;
                }
                bm_rand_uniform_desc d1 = d, d2 = d;
                d1.count = sp;
                d2.offset = d.offset + sp;
                d2.count = n - sp;
                CHECK(bm_cpu_rand_uniform(&d1, c, 0u) == BM_OK, "unif split1");
                CHECK(bm_cpu_rand_uniform(&d2, c + (size_t)sp * eb, 0u) == BM_OK,
                      "unif split2");
                CHECK(memcmp(a, c, (size_t)n * eb) == 0,
                      "unif odd skip-ahead bit-exact");
            }
            free(a);
            free(b);
            free(c);
        }
    }

    // Normal & Truncated Normal 1T vs 10T + skip-ahead
    for (int mode = 0; mode < 2; mode++) {
        for (size_t di = 1u; di < 4u; di++) {
            const bm_rand_dtype dt = dts[di];
            const size_t eb =
                (dt == BM_RAND_F64) ? 8u : ((dt == BM_RAND_F16) ? 2u : 4u);
            const uint64_t n = 32771ull;
            bm_rand_normal_desc d = {.dtype = dt,
                                     .count = n,
                                     .seed = 0xCAFEBABE00112233ull + (uint64_t)mode,
                                     .offset = 7ull,
                                     .mean = -1.25,
                                     .stddev = 2.5,
                                     .trunc_lo = -3.0,
                                     .trunc_hi = 2.0,
                                     .flags = mode ? BM_RAND_NORMAL_TRUNCATED : 0u};
            uint8_t *a = (uint8_t *)malloc((size_t)n * eb);
            uint8_t *b = (uint8_t *)malloc((size_t)n * eb);
            uint8_t *c = (uint8_t *)malloc((size_t)n * eb);
            CHECK(bm_cpu_rand_normal(&d, a, 1u) == BM_OK, "norm 1T");
            CHECK(bm_cpu_rand_normal(&d, b, 0u) == BM_OK, "norm autoT");
            CHECK(memcmp(a, b, (size_t)n * eb) == 0, "norm 1T == autoT");

            const uint64_t sp = 11113ull; // odd split
            bm_rand_normal_desc d1 = d, d2 = d;
            d1.count = sp;
            d2.offset = d.offset + sp;
            d2.count = n - sp;
            CHECK(bm_cpu_rand_normal(&d1, c, 0u) == BM_OK, "norm split1");
            CHECK(bm_cpu_rand_normal(&d2, c + (size_t)sp * eb, 0u) == BM_OK,
                  "norm split2");
            CHECK(memcmp(a, c, (size_t)n * eb) == 0,
                  "norm odd skip-ahead bit-exact");
            free(a);
            free(b);
            free(c);
        }
    }
}

static void test_cpu_sobol_known_and_qmc(void)
{
    // Exact Gray-code Sobol points i=0..4 for dims 0..3
    const double exp_pts[5][4] = {
        {0.0, 0.0, 0.0, 0.0},
        {0.5, 0.5, 0.5, 0.5},
        {0.75, 0.25, 0.25, 0.25},
        {0.25, 0.75, 0.75, 0.75},
        {0.375, 0.375, 0.625, 0.875},
    };
    double pts[5 * 4];
    bm_rand_sobol_desc sd = {
        .dtype = BM_RAND_F64, .n_points = 5ull, .dim = 4u, .offset = 0ull};
    CHECK(bm_cpu_rand_sobol(&sd, pts, 1u) == BM_OK, "sobol known pts");
    for (int i = 0; i < 5; i++) {
        for (int d = 0; d < 4; d++) {
            CHECK(pts[i * 4 + d] == exp_pts[i][d], "sobol exact Gray point");
        }
    }

    // Exact 1D stratification across all 64 dimensions on N=1024
    uint32_t *u = (uint32_t *)malloc(1024u * 64u * sizeof(uint32_t));
    bm_rand_sobol_desc sd64 = {
        .dtype = BM_RAND_U32, .n_points = 1024ull, .dim = 64u, .offset = 0ull};
    CHECK(bm_cpu_rand_sobol(&sd64, u, 0u) == BM_OK, "sobol 64D U32");
    for (uint32_t d = 0u; d < 64u; d++) {
        uint8_t seen[1024];
        memset(seen, 0, sizeof seen);
        uint32_t uniq = 0u;
        for (uint32_t i = 0u; i < 1024u; i++) {
            uint32_t bin = u[i * 64u + d] >> 22;
            if (!seen[bin]) {
                seen[bin] = 1u;
                uniq++;
            }
        }
        CHECK(uniq == 1024u, "sobol 1D exact stratification across all 64 dims");
    }

    // Skip-ahead and 1T == 10T parity (scrambled + normal)
    float *f1 = (float *)malloc(4099u * 17u * sizeof(float));
    float *f2 = (float *)malloc(4099u * 17u * sizeof(float));
    float *f3 = (float *)malloc(4099u * 17u * sizeof(float));
    bm_rand_sobol_desc sdn = {.dtype = BM_RAND_F32,
                              .n_points = 4099ull,
                              .dim = 17u,
                              .offset = 37ull,
                              .seed = 0x9988776655443322ull,
                              .flags = BM_RAND_SOBOL_SCRAMBLE |
                                       BM_RAND_SOBOL_NORMAL};
    CHECK(bm_cpu_rand_sobol(&sdn, f1, 1u) == BM_OK, "sobol norm 1T");
    CHECK(bm_cpu_rand_sobol(&sdn, f2, 0u) == BM_OK, "sobol norm 10T");
    CHECK(memcmp(f1, f2, 4099u * 17u * sizeof(float)) == 0,
          "sobol norm 1T == 10T");
    bm_rand_sobol_desc s1 = sdn, s2 = sdn;
    s1.n_points = 1337ull;
    s2.offset = sdn.offset + 1337ull;
    s2.n_points = 4099ull - 1337ull;
    CHECK(bm_cpu_rand_sobol(&s1, f3, 0u) == BM_OK, "sobol split1");
    CHECK(bm_cpu_rand_sobol(&s2, f3 + 1337u * 17u, 0u) == BM_OK, "sobol split2");
    CHECK(memcmp(f1, f3, 4099u * 17u * sizeof(float)) == 0,
          "sobol skip-ahead bit-exact");
    free(u);
    free(f1);
    free(f2);
    free(f3);
}

static void test_cpu_statistics(void)
{
    const size_t N = 1000000u;
    float *buf = (float *)malloc(N * sizeof(float));

    // 1. Uniform [-3.5, 7.25)
    bm_rand_uniform_desc ud = {.dtype = BM_RAND_F32,
                               .count = N,
                               .seed = 0x1002003004005006ull,
                               .offset = 0ull,
                               .low = -3.5,
                               .high = 7.25,
                               .flags = 0u};
    CHECK(bm_cpu_rand_uniform(&ud, buf, 0u) == BM_OK, "stat uniform");
    uint64_t bins[16] = {0};
    double s1 = 0.0, s2 = 0.0;
    int range_ok = 1;
    for (size_t i = 0u; i < N; i++) {
        float x = buf[i];
        if (!isfinite(x) || x < -3.5f || x >= 7.25f) {
            range_ok = 0;
        }
        double d = (double)x;
        s1 += d;
        s2 += d * d;
        int b = (int)((d - (-3.5)) / 10.75 * 16.0);
        if (b < 0) {
            b = 0;
        }
        if (b > 15) {
            b = 15;
        }
        bins[b]++;
    }
    CHECK(range_ok, "uniform 100% range & finite");
    double mean = s1 / (double)N;
    double var = s2 / (double)N - mean * mean;
    double exp_mean = 0.5 * (-3.5 + 7.25);
    double exp_var = (10.75 * 10.75) / 12.0;
    double chi2 = 0.0;
    double exp_b = (double)N / 16.0;
    for (int b = 0; b < 16; b++) {
        double df = (double)bins[b] - exp_b;
        chi2 += (df * df) / exp_b;
    }
    CHECK(fabs(mean - exp_mean) < 0.02, "uniform mean");
    CHECK(fabs(var - exp_var) / exp_var < 0.01, "uniform variance");
    CHECK(chi2 < 40.0, "uniform 16-bin chi2");

    // 2. Box-Muller Normal N(2.5, 1.75^2)
    bm_rand_normal_desc nd = {.dtype = BM_RAND_F32,
                              .count = N,
                              .seed = 0xAAAABBBBCCCCDDDDull,
                              .offset = 0ull,
                              .mean = 2.5,
                              .stddev = 1.75,
                              .flags = 0u};
    CHECK(bm_cpu_rand_normal(&nd, buf, 0u) == BM_OK, "stat normal");
    double m1 = 0.0, m2 = 0.0, m3 = 0.0, m4 = 0.0;
    int fin_ok = 1;
    for (size_t i = 0u; i < N; i++) {
        if (!isfinite(buf[i])) {
            fin_ok = 0;
        }
        m1 += (double)buf[i];
    }
    m1 /= (double)N;
    for (size_t i = 0u; i < N; i++) {
        double d = (double)buf[i] - m1;
        double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m2 /= (double)N;
    m3 /= (double)N;
    m4 /= (double)N;
    double skew = m3 / pow(m2, 1.5);
    double ex_kurt = m4 / (m2 * m2) - 3.0;
    CHECK(fin_ok, "normal 100% finite");
    CHECK(fabs(m1 - 2.5) < 0.01, "normal mean");
    CHECK(fabs(sqrt(m2) - 1.75) < 0.01, "normal stddev");
    CHECK(fabs(skew) < 0.02, "normal skewness");
    CHECK(fabs(ex_kurt) < 0.04, "normal excess kurtosis");

    // 3. Truncated Normal N(1.0, 2.0^2) on [3.0, 5.0] (right tail [1, 2] sigma!)
    bm_rand_normal_desc tnd = {.dtype = BM_RAND_F32,
                               .count = 200000ull,
                               .seed = 0x5555666677778888ull,
                               .offset = 0ull,
                               .mean = 1.0,
                               .stddev = 2.0,
                               .trunc_lo = 3.0,
                               .trunc_hi = 5.0,
                               .flags = BM_RAND_NORMAL_TRUNCATED};
    CHECK(bm_cpu_rand_normal(&tnd, buf, 0u) == BM_OK, "stat trunc normal");
    double ts = 0.0;
    int tr_ok = 1;
    for (size_t i = 0u; i < 200000u; i++) {
        if (!isfinite(buf[i]) || buf[i] < 3.0f || buf[i] > 5.0f) {
            tr_ok = 0;
        }
        ts += (double)buf[i];
    }
    double tmean = ts / 200000.0;
    double a = 1.0, b = 2.0;
    double exact_tmean =
        1.0 + 2.0 * (norm_pdf(a) - norm_pdf(b)) / (norm_cdf(b) - norm_cdf(a));
    CHECK(tr_ok, "trunc normal 100% in [lo, hi]");
    CHECK(fabs(tmean - exact_tmean) < 0.01, "trunc normal analytical mean");

    // 4. Categorical Gumbel-Max chi-squared against exact softmax(L / T)
    const float logits[8] = {-1.2f, 0.5f, 1.8f, -0.3f, 2.1f, 0.0f, -2.0f, 0.9f};
    const float temp = 0.7f;
    const uint32_t draws = 200000u;
    uint32_t *cats = (uint32_t *)malloc(draws * sizeof(uint32_t));
    bm_rand_categorical_desc cd = {.logit_dtype = BM_RAND_F32,
                                   .batch = 1u,
                                   .vocab = 8u,
                                   .num_samples = draws,
                                   .temperature = temp,
                                   .seed = 0xDEADBEEF42ull,
                                   .offset = 0ull};
    CHECK(bm_cpu_rand_categorical(&cd, logits, cats, 0u) == BM_OK, "stat cat");
    uint64_t cnts[8] = {0};
    int idx_ok = 1;
    for (uint32_t i = 0u; i < draws; i++) {
        if (cats[i] >= 8u) {
            idx_ok = 0;
        } else {
            cnts[cats[i]]++;
        }
    }
    CHECK(idx_ok, "cat indices in [0, V)");
    double p_sum = 0.0, probs[8];
    for (int v = 0; v < 8; v++) {
        probs[v] = exp((double)logits[v] / (double)temp);
        p_sum += probs[v];
    }
    double cat_chi2 = 0.0;
    for (int v = 0; v < 8; v++) {
        double e = (double)draws * (probs[v] / p_sum);
        double df = (double)cnts[v] - e;
        cat_chi2 += (df * df) / e;
    }
    CHECK(cat_chi2 < 30.0, "categorical softmax chi-squared");

    // Masked -INFINITY logits must never be selected
    const float mask_l[5] = {-INFINITY, -INFINITY, 0.0f, -INFINITY, -INFINITY};
    uint32_t mask_out[16];
    bm_rand_categorical_desc mcd = {.logit_dtype = BM_RAND_F32,
                                    .batch = 1u,
                                    .vocab = 5u,
                                    .num_samples = 16u,
                                    .temperature = 1.0f,
                                    .seed = 77ull};
    CHECK(bm_cpu_rand_categorical(&mcd, mask_l, mask_out, 1u) == BM_OK,
          "cat -inf mask");
    for (int k = 0; k < 16; k++) {
        CHECK(mask_out[k] == 2u, "cat -inf masked tokens never chosen");
    }

    free(cats);
    free(buf);
}

static void test_cpu_mc_gbm(void)
{
    const bm_rand_gbm_option opts[4] = {
        {100.0f, 100.0f, 0.05f, 0.20f, 1.0f, 0u, 0u, 0u}, // Euro Call ATM
        {100.0f, 100.0f, 0.05f, 0.20f, 1.0f, 1u, 0u, 0u}, // Euro Put ATM
        {100.0f, 110.0f, 0.03f, 0.35f, 0.5f, 0u, 0u, 0u}, // Euro Call OTM
        {100.0f, 100.0f, 0.05f, 0.20f, 1.0f, 0u, 1u, 0u}, // Asian Call ATM
    };

    double p_plain[4], se_plain[4], p_anti[4], se_anti[4], p_qmc[4], se_qmc[4];
    bm_rand_mc_gbm_desc md = {
        .n_options = 4u, .n_paths = 131072u, .n_steps = 32u, .seed = 12345ull};
    CHECK(bm_cpu_rand_mc_gbm(&md, opts, p_plain, se_plain, 0u) == BM_OK,
          "mc plain");

    md.flags = BM_RAND_MC_ANTITHETIC;
    CHECK(bm_cpu_rand_mc_gbm(&md, opts, p_anti, se_anti, 0u) == BM_OK,
          "mc antithetic");

    md.flags = BM_RAND_MC_SOBOL | BM_RAND_MC_ANTITHETIC;
    CHECK(bm_cpu_rand_mc_gbm(&md, opts, p_qmc, se_qmc, 0u) == BM_OK, "mc qmc");

    // Exact theoretical sqrt(1 + rho) for the three contracts: 0.706, 0.765,
    // 0.883 (since max(S_T - K, 0) truncates one antithetic leg to zero).
    const double anti_lim[3] = {0.74, 0.80, 0.92};
    for (int o = 0; o < 3; o++) {
        double bs = black_scholes(&opts[o]);
        CHECK(fabs(p_plain[o] - bs) < 4.0 * se_plain[o], "mc plain vs BS");
        CHECK(fabs(p_anti[o] - bs) < 4.0 * se_anti[o], "mc anti vs BS");
        CHECK(se_anti[o] < anti_lim[o] * se_plain[o],
              "antithetic strictly reduces stderr");
        CHECK(fabs(p_qmc[o] - bs) < 0.5 * se_plain[o],
              "sobol QMC tighter than plain MC");
    }
    // Put-Call parity on antithetic European pair (opts[0], opts[1])
    double parity = 100.0 - 100.0 * exp(-0.05);
    CHECK(fabs((p_anti[0] - p_anti[1]) - parity) < 0.05, "put-call parity");
    // Asian call price is strictly less than European call price (lower vol)
    CHECK(p_anti[3] > 3.0 && p_anti[3] < p_anti[0],
          "asian call strictly below european call");

    // n_steps == 1: Asian must equal European identically!
    bm_rand_gbm_option pair1[2] = {opts[0], opts[3]};
    bm_rand_mc_gbm_desc md1 = {.n_options = 2u,
                               .n_paths = 16384u,
                               .n_steps = 1u,
                               .seed = 999ull,
                               .flags = BM_RAND_MC_ANTITHETIC};
    double p1[2], s1[2];
    CHECK(bm_cpu_rand_mc_gbm(&md1, pair1, p1, s1, 0u) == BM_OK, "mc 1-step");
    CHECK(fabs(p1[0] - p1[1]) < 0.15, "1-step Asian matches European");
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *ptr)
{
    const uint32_t tid = ((const cpu_tsan_arg *)ptr)->tid;
    float *buf = (float *)malloc(4096u * sizeof(float));
    float *logits = (float *)malloc(4u * 128u * sizeof(float));
    uint32_t cats[8];
    for (uint32_t i = 0u; i < 512u; i++) {
        logits[i] = 0.01f * (float)(i & 31u);
    }
    bm_rand_gbm_option opt = {100.0f, 100.0f, 0.05f, 0.2f, 1.0f, 0u, 1u, 0u};

    for (uint32_t r = 0u; r < 6u; r++) {
        bm_rand_uniform_desc ud = {.dtype = BM_RAND_F32,
                                   .count = 4096ull,
                                   .seed = 100ull + tid,
                                   .offset = r * 17ull,
                                   .low = 0.0,
                                   .high = 1.0};
        CHECK(bm_cpu_rand_uniform(&ud, buf, 0u) == BM_OK, "tsan cpu unif");
        bm_rand_normal_desc nd = {.dtype = BM_RAND_F32,
                                  .count = 4096ull,
                                  .seed = 200ull + tid,
                                  .offset = r * 13ull,
                                  .mean = 0.0,
                                  .stddev = 1.0};
        CHECK(bm_cpu_rand_normal(&nd, buf, 0u) == BM_OK, "tsan cpu norm");
        bm_rand_sobol_desc sd = {.dtype = BM_RAND_F32,
                                 .n_points = 128ull,
                                 .dim = 16u,
                                 .offset = r * 32ull,
                                 .seed = tid + 1u,
                                 .flags = BM_RAND_SOBOL_SCRAMBLE};
        CHECK(bm_cpu_rand_sobol(&sd, buf, 0u) == BM_OK, "tsan cpu sobol");
        bm_rand_categorical_desc cd = {.logit_dtype = BM_RAND_F32,
                                       .batch = 4u,
                                       .vocab = 128u,
                                       .num_samples = 2u,
                                       .temperature = 1.0f,
                                       .seed = 300ull + tid,
                                       .offset = r};
        CHECK(bm_cpu_rand_categorical(&cd, logits, cats, 0u) == BM_OK,
              "tsan cpu cat");
        bm_rand_mc_gbm_desc md = {.n_options = 1u,
                                  .n_paths = 512u,
                                  .n_steps = 16u,
                                  .seed = 400ull + tid,
                                  .flags = BM_RAND_MC_ANTITHETIC};
        double pr = 0.0, se = 0.0;
        CHECK(bm_cpu_rand_mc_gbm(&md, &opt, &pr, &se, 0u) == BM_OK,
              "tsan cpu mc");
        CHECK(isfinite(pr) && isfinite(se), "tsan cpu mc finite");
    }
    free(logits);
    free(buf);
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0,
              "cpu tsan pthread_create");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
    }
}

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine Hardware Tests (rand_hw)
// ---------------------------------------------------------------------------

typedef struct gpu_tsan_arg {
    bm_gpu_rand *eng_gpu;
    bm_gpu_rand *eng_het;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *ptr)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)ptr;
    @autoreleasepool {
        id<MTLBuffer> out_b =
            [a->dev newBufferWithLength:65536u * sizeof(float)
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> log_b =
            [a->dev newBufferWithLength:8u * 1024u * sizeof(float)
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> cat_b =
            [a->dev newBufferWithLength:16u * sizeof(uint32_t)
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> opt_b =
            [a->dev newBufferWithLength:2u * sizeof(bm_rand_gbm_option)
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> pr_b =
            [a->dev newBufferWithLength:2u * sizeof(float)
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> se_b =
            [a->dev newBufferWithLength:2u * sizeof(float)
                                options:MTLResourceStorageModeShared];

        float *lp = (float *)log_b.contents;
        for (uint32_t i = 0u; i < 8u * 1024u; i++) {
            lp[i] = 0.01f * (float)(i & 63u);
        }
        bm_rand_gbm_option *op = (bm_rand_gbm_option *)opt_b.contents;
        op[0] = (bm_rand_gbm_option){100.0f, 100.0f, 0.05f, 0.2f, 1.0f, 0u, 0u, 0u};
        op[1] = (bm_rand_gbm_option){100.0f, 100.0f, 0.05f, 0.2f, 1.0f, 1u, 1u, 0u};

        for (uint32_t r = 0u; r < 5u; r++) {
            bm_rand_normal_desc nd = {.dtype = BM_RAND_F32,
                                      .count = 65536ull,
                                      .seed = 1000ull + a->tid,
                                      .offset = r * 19ull,
                                      .mean = 0.0,
                                      .stddev = 1.0};
            CHECK(bm_gpu_rand_normal(a->eng_het, &nd, (__bridge void *)out_b,
                                     NULL) == BM_OK,
                  "tsan hetero normal");

            bm_rand_categorical_desc cd = {.logit_dtype = BM_RAND_F32,
                                           .batch = 8u,
                                           .vocab = 1024u,
                                           .num_samples = 2u,
                                           .temperature = 1.0f,
                                           .seed = 2000ull + a->tid,
                                           .offset = r};
            bm_rand_mc_gbm_desc md = {.n_options = 2u,
                                      .n_paths = 2048u,
                                      .n_steps = 16u,
                                      .seed = 3000ull + a->tid,
                                      .flags = BM_RAND_MC_ANTITHETIC};

            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            CHECK(bm_gpu_rand_categorical_encode(
                      a->eng_gpu, (__bridge void *)cb, &cd,
                      (__bridge void *)log_b, 0u, (__bridge void *)cat_b,
                      0u) == BM_OK,
                  "tsan encode cat");
            CHECK(bm_gpu_rand_mc_gbm_encode(
                      a->eng_gpu, (__bridge void *)cb, &md,
                      (__bridge void *)opt_b, 0u, (__bridge void *)pr_b, 0u,
                      (__bridge void *)se_b, 0u) == BM_OK,
                  "tsan encode mc");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted, "tsan cb ok");

            CHECK(bm_gpu_rand_mc_gbm(a->eng_het, &md, (__bridge void *)opt_b,
                                     (__bridge void *)pr_b,
                                     (__bridge void *)se_b, NULL) == BM_OK,
                  "tsan hetero mc");
        }
    }
    return NULL;
}

static void test_hw_suite(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "Metal device available");
        if (dev == nil) {
            return;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "Metal queue created");

        char msg[2048] = "";
        bm_gpu_rand *eng_gpu = NULL, *eng_cpu = NULL, *eng_het = NULL,
                    *eng_auto = NULL;
        bm_status cs = bm_gpu_rand_create((__bridge void *)dev,
                                          (__bridge void *)q, BM_RAND_GPU,
                                          &eng_gpu, msg, sizeof msg);
        if (cs != BM_OK) {
            fprintf(stderr, "bm_gpu_rand_create(GPU) err=%d msg=%s\n", (int)cs,
                    msg);
        }
        CHECK(cs == BM_OK, "create GPU eng");
        CHECK(bm_gpu_rand_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_RAND_CPU, &eng_cpu, msg, sizeof msg) ==
                  BM_OK,
              "create CPU eng");
        CHECK(bm_gpu_rand_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_RAND_HETERO, &eng_het, msg, sizeof msg) ==
                  BM_OK,
              "create HETERO eng");
        CHECK(bm_gpu_rand_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_RAND_AUTO, &eng_auto, msg, sizeof msg) ==
                  BM_OK,
              "create AUTO eng");
        if (!eng_gpu || !eng_cpu || !eng_het || !eng_auto) {
            bm_gpu_rand_free(eng_gpu);
            bm_gpu_rand_free(eng_cpu);
            bm_gpu_rand_free(eng_het);
            bm_gpu_rand_free(eng_auto);
            return;
        }

        // 1. Strict Bit-for-Bit CPU == GPU == HETERO across Uniform, Box-Muller
        //    Normal, Truncated Normal, Sobol QMC, and Categorical Gumbel-Max!
        const uint64_t odd_counts[] = {1ull,  3ull,    7ull,    17ull,
                                       97ull, 1021ull, 65537ull};
        const uint64_t odd_offs[] = {0ull, 1ull,  2ull,        3ull,
                                     5ull, 13ull, 4294967293ull};
        const float splits[] = {0.25f, 0.99f, 0.75f};

        for (int dt_i = 0; dt_i < 3; dt_i++) {
            const bm_rand_dtype dt = (bm_rand_dtype)dt_i; // U32, F32, F16
            const size_t eb = (dt == BM_RAND_F16) ? 2u : 4u;
            for (size_t ci = 0u; ci < sizeof odd_counts / sizeof odd_counts[0];
                 ci++) {
                const uint64_t n = odd_counts[ci];
                const size_t bytes = (size_t)n * eb;
                id<MTLBuffer> b_gpu =
                    [dev newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_het =
                    [dev newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared];
                uint8_t *ref = (uint8_t *)malloc(bytes);

                bm_rand_uniform_desc ud = {
                    .dtype = dt,
                    .count = n,
                    .seed = 0x1122334455667788ull ^ (uint64_t)ci,
                    .offset = odd_offs[ci],
                    .low = -3.0,
                    .high = 5.5,
                    .flags =
                        (dt == BM_RAND_U32)
                            ? 0u
                            : ((ci & 1u) ? BM_RAND_UNIFORM_OPEN : 0u)};
                CHECK(bm_cpu_rand_uniform(&ud, ref, 0u) == BM_OK,
                      "hw unif cpu");
                double gns = 0.0;
                CHECK(bm_gpu_rand_uniform(eng_gpu, &ud, (__bridge void *)b_gpu,
                                          &gns) == BM_OK,
                      "hw unif gpu");
                CHECK(memcmp(ref, b_gpu.contents, bytes) == 0,
                      "BIT-EXACT CPU == GPU uniform");

                CHECK(bm_gpu_rand_set_split(eng_het, splits[ci % 3u]) == BM_OK,
                      "set split");
                CHECK(bm_gpu_rand_uniform(eng_het, &ud, (__bridge void *)b_het,
                                          NULL) == BM_OK,
                      "hw unif hetero");
                CHECK(memcmp(ref, b_het.contents, bytes) == 0,
                      "BIT-EXACT CPU == HETERO uniform");
                free(ref);
            }
        }

        // Box-Muller Normal & Truncated Normal bit-for-bit CPU == GPU == HETERO
        for (int trunc = 0; trunc < 2; trunc++) {
            for (int dt_i = 1; dt_i <= 2; dt_i++) {
                const bm_rand_dtype dt = (bm_rand_dtype)dt_i; // F32, F16
                const size_t eb = (dt == BM_RAND_F16) ? 2u : 4u;
                for (size_t ci = 0u;
                     ci < sizeof odd_counts / sizeof odd_counts[0]; ci++) {
                    const uint64_t n = odd_counts[ci];
                    const size_t bytes = (size_t)n * eb;
                    id<MTLBuffer> b_gpu =
                        [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_het =
                        [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
                    uint8_t *ref = (uint8_t *)malloc(bytes);

                    bm_rand_normal_desc nd = {
                        .dtype = dt,
                        .count = n,
                        .seed = 0xFEEDFACE12345678ull ^ (uint64_t)(trunc * 17 + ci),
                        .offset = odd_offs[ci],
                        .mean = (ci & 1u) ? -1.5 : 0.0,
                        .stddev = (ci & 1u) ? 2.25 : 1.0,
                        .trunc_lo = (ci & 1u) ? 3.0 : -2.0,
                        .trunc_hi = (ci & 1u) ? 5.0 : 2.0,
                        .flags = trunc ? BM_RAND_NORMAL_TRUNCATED : 0u};
                    CHECK(bm_cpu_rand_normal(&nd, ref, 0u) == BM_OK,
                          "hw norm cpu");
                    CHECK(bm_gpu_rand_normal(eng_gpu, &nd,
                                             (__bridge void *)b_gpu, NULL) ==
                              BM_OK,
                          "hw norm gpu");
                    CHECK(memcmp(ref, b_gpu.contents, bytes) == 0,
                          "BIT-EXACT CPU == GPU normal/trunc");

                    CHECK(bm_gpu_rand_set_split(eng_het, 0.0f) == BM_OK,
                          "reset adaptive split");
                    for (int cal = 0; cal < 5; cal++) {
                        CHECK(bm_gpu_rand_normal(eng_het, &nd,
                                                 (__bridge void *)b_het,
                                                 NULL) == BM_OK,
                              "hw norm hetero cal");
                    }
                    CHECK(memcmp(ref, b_het.contents, bytes) == 0,
                          "BIT-EXACT CPU == HETERO normal/trunc");
                    free(ref);
                }
            }
        }

        // Sobol QMC bit-for-bit CPU == GPU == HETERO
        {
            const uint32_t dims[] = {1u, 7u, 17u, 64u};
            for (size_t di = 0u; di < 4u; di++) {
                const uint32_t D = dims[di];
                const uint64_t pts = 2051ull;
                const size_t bytes = (size_t)pts * (size_t)D * sizeof(float);
                id<MTLBuffer> b_gpu =
                    [dev newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_het =
                    [dev newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared];
                float *ref = (float *)malloc(bytes);
                bm_rand_sobol_desc sd = {
                    .dtype = BM_RAND_F32,
                    .n_points = pts,
                    .dim = D,
                    .offset = 19ull,
                    .seed = 0x987654321ull,
                    .flags = (di & 1u)
                                 ? (BM_RAND_SOBOL_SCRAMBLE | BM_RAND_SOBOL_NORMAL)
                                 : BM_RAND_SOBOL_SCRAMBLE};
                CHECK(bm_cpu_rand_sobol(&sd, ref, 0u) == BM_OK, "hw sobol cpu");
                CHECK(bm_gpu_rand_sobol(eng_gpu, &sd, (__bridge void *)b_gpu,
                                        NULL) == BM_OK,
                      "hw sobol gpu");
                CHECK(memcmp(ref, b_gpu.contents, bytes) == 0,
                      "BIT-EXACT CPU == GPU sobol");
                CHECK(bm_gpu_rand_sobol(eng_het, &sd, (__bridge void *)b_het,
                                        NULL) == BM_OK,
                      "hw sobol hetero");
                CHECK(memcmp(ref, b_het.contents, bytes) == 0,
                      "BIT-EXACT CPU == HETERO sobol");
                free(ref);
            }
        }

        // Categorical Gumbel-Max bit-for-bit CPU == GPU (1-pass & Split-V) == HETERO
        {
            const struct {
                uint32_t B, V, K;
                bm_rand_dtype dt;
            } shapes[] = {
                {1u, 32771u, 1u, BM_RAND_F32},  // triggers Split-V!
                {4u, 20003u, 3u, BM_RAND_F16},  // triggers Split-V F16!
                {64u, 1027u, 2u, BM_RAND_F32},  // triggers 1-pass + HETERO!
                {64u, 2048u, 1u, BM_RAND_F16},  // triggers 1-pass F16 + HETERO!
                {64u, 257u, 33u, BM_RAND_F32},  // K>=32 non-multiple of 32 HETERO!
            };
            uint64_t rng = 0x1010202030304040ull;
            for (size_t si = 0u; si < sizeof shapes / sizeof shapes[0]; si++) {
                const uint32_t B = shapes[si].B, V = shapes[si].V,
                               K = shapes[si].K;
                const bm_rand_dtype dt = shapes[si].dt;
                const size_t leb = (dt == BM_RAND_F16) ? 2u : 4u;
                id<MTLBuffer> lb =
                    [dev newBufferWithLength:(size_t)B * V * leb
                                     options:MTLResourceStorageModeShared];
                id<MTLBuffer> og =
                    [dev newBufferWithLength:(size_t)B * K * sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared];
                id<MTLBuffer> oh =
                    [dev newBufferWithLength:(size_t)B * K * sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared];
                uint32_t *ref =
                    (uint32_t *)malloc((size_t)B * K * sizeof(uint32_t));
                for (size_t i = 0u; i < (size_t)B * V; i++) {
                    float val =
                        ((float)(splitmix64(&rng) >> 40) / 16777216.0f - 0.5f) *
                        8.0f;
                    if (dt == BM_RAND_F32) {
                        ((float *)lb.contents)[i] = val;
                    } else {
                        ((uint16_t *)lb.contents)[i] = f32_to_f16(val);
                    }
                }
                bm_rand_categorical_desc cd = {.logit_dtype = dt,
                                               .batch = B,
                                               .vocab = V,
                                               .num_samples = K,
                                               .temperature = 0.85f,
                                               .seed = 0xABCD1234ull + si,
                                               .offset = 5ull};
                CHECK(bm_cpu_rand_categorical(&cd, lb.contents, ref, 0u) ==
                          BM_OK,
                      "hw cat cpu");
                CHECK(bm_gpu_rand_categorical(eng_gpu, &cd, (__bridge void *)lb,
                                              (__bridge void *)og, NULL) ==
                          BM_OK,
                      "hw cat gpu");
                CHECK(memcmp(ref, og.contents,
                             (size_t)B * K * sizeof(uint32_t)) == 0,
                      "BIT-EXACT CPU == GPU categorical");
                CHECK(bm_gpu_rand_categorical(eng_het, &cd, (__bridge void *)lb,
                                              (__bridge void *)oh, NULL) ==
                          BM_OK,
                      "hw cat hetero");
                CHECK(memcmp(ref, oh.contents,
                             (size_t)B * K * sizeof(uint32_t)) == 0,
                      "BIT-EXACT CPU == HETERO categorical");
                free(ref);
            }
        }

        // 2. GBM Monte Carlo GPU & HETERO vs Pure-Double CPU & Black-Scholes
        {
            const bm_rand_gbm_option opts[4] = {
                {100.0f, 100.0f, 0.05f, 0.20f, 1.0f, 0u, 0u, 0u},
                {100.0f, 105.0f, 0.04f, 0.25f, 0.75f, 1u, 0u, 0u},
                {100.0f, 100.0f, 0.05f, 0.20f, 1.0f, 0u, 1u, 0u},
                {100.0f, 95.0f, 0.02f, 0.30f, 1.0f, 1u, 1u, 0u},
            };
            id<MTLBuffer> opt_b =
                [dev newBufferWithBytes:opts
                                 length:sizeof opts
                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> pg =
                [dev newBufferWithLength:4u * sizeof(float)
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> sg =
                [dev newBufferWithLength:4u * sizeof(float)
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ph =
                [dev newBufferWithLength:4u * sizeof(float)
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> sh =
                [dev newBufferWithLength:4u * sizeof(float)
                                 options:MTLResourceStorageModeShared];

            const uint32_t mc_flags[2] = {
                BM_RAND_MC_ANTITHETIC,
                BM_RAND_MC_ANTITHETIC | BM_RAND_MC_SOBOL};
            for (int fi = 0; fi < 2; fi++) {
                bm_rand_mc_gbm_desc md = {.n_options = 4u,
                                          .n_paths = 65536u,
                                          .n_steps = 32u,
                                          .seed = 77777ull,
                                          .offset = 12ull,
                                          .flags = mc_flags[fi]};
                double cp[4], cs[4];
                CHECK(bm_cpu_rand_mc_gbm(&md, opts, cp, cs, 0u) == BM_OK,
                      "hw mc cpu ref");
                CHECK(bm_gpu_rand_mc_gbm(eng_gpu, &md, (__bridge void *)opt_b,
                                         (__bridge void *)pg,
                                         (__bridge void *)sg, NULL) == BM_OK,
                      "hw mc gpu");
                for (int cal = 0; cal < 5; cal++) {
                    CHECK(bm_gpu_rand_mc_gbm(
                              eng_het, &md, (__bridge void *)opt_b,
                              (__bridge void *)ph, (__bridge void *)sh, NULL) ==
                              BM_OK,
                          "hw mc hetero");
                }
                const float *fpg = (const float *)pg.contents;
                const float *fsg = (const float *)sg.contents;
                const float *fph = (const float *)ph.contents;
                const float *fsh = (const float *)sh.contents;
                for (int o = 0; o < 4; o++) {
                    double rel_g = fabs((double)fpg[o] - cp[o]) /
                                   (fabs(cp[o]) + 1e-6);
                    double rel_h = fabs((double)fph[o] - cp[o]) /
                                   (fabs(cp[o]) + 1e-6);
                    double rel_sg = fabs((double)fsg[o] - cs[o]) /
                                    (fabs(cs[o]) + 1e-6);
                    double rel_sh = fabs((double)fsh[o] - cs[o]) /
                                    (fabs(cs[o]) + 1e-6);
                    CHECK(rel_g < 2e-4 && rel_h < 2e-4,
                          "mc GPU/HETERO price matches double CPU");
                    CHECK(rel_sg < 2e-3 && rel_sh < 2e-3,
                          "mc GPU/HETERO stderr matches double CPU");
                    if (!opts[o].is_asian) {
                        double bs = black_scholes(&opts[o]);
                        CHECK(fabs((double)fpg[o] - bs) < 4.0 * cs[o],
                              "mc GPU matches Black-Scholes");
                    }
                }
            }
        }

        // 3. Non-Zero Byte Offsets + 0xA5 Guard Canaries + Single-CB Composable
        //    Chaining of ALL 5 _encode calls (including MTLStorageModePrivate!)
        {
            const size_t pad_lo = 68u; // 4-byte aligned, non-16-byte aligned!
            const size_t pad_hi = 64u;
            const size_t n_u = 257u, n_n = 259u, sob_pts = 65u, sob_d = 7u;
            const size_t u_bytes = n_u * sizeof(float);
            const size_t n_bytes = n_n * sizeof(float);
            const size_t s_bytes = sob_pts * sob_d * sizeof(float);
            const size_t cat_o_bytes = 4u * 2u * sizeof(uint32_t);
            const size_t mc_o_bytes = 2u * sizeof(float);

            id<MTLBuffer> bu =
                [dev newBufferWithLength:pad_lo + u_bytes + pad_hi
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bn =
                [dev newBufferWithLength:pad_lo + n_bytes + pad_hi
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bs =
                [dev newBufferWithLength:pad_lo + s_bytes + pad_hi
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bl =
                [dev newBufferWithLength:pad_lo + 4u * 257u * sizeof(float) +
                                         pad_hi
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bc =
                [dev newBufferWithLength:pad_lo + cat_o_bytes + pad_hi
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bopt =
                [dev newBufferWithLength:pad_lo +
                                         2u * sizeof(bm_rand_gbm_option) +
                                         pad_hi
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bpr =
                [dev newBufferWithLength:pad_lo + mc_o_bytes + pad_hi
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bse =
                [dev newBufferWithLength:pad_lo + mc_o_bytes + pad_hi
                                 options:MTLResourceStorageModeShared];
            memset(bu.contents, 0xA5, bu.length);
            memset(bn.contents, 0xA5, bn.length);
            memset(bs.contents, 0xA5, bs.length);
            memset(bl.contents, 0xA5, bl.length);
            memset(bc.contents, 0xA5, bc.length);
            memset(bopt.contents, 0xA5, bopt.length);
            memset(bpr.contents, 0xA5, bpr.length);
            memset(bse.contents, 0xA5, bse.length);

            float *lp = (float *)((uint8_t *)bl.contents + pad_lo);
            for (size_t i = 0u; i < 4u * 257u; i++) {
                lp[i] = -1.0f + 0.01f * (float)(i % 257u);
            }
            bm_rand_gbm_option *op =
                (bm_rand_gbm_option *)((uint8_t *)bopt.contents + pad_lo);
            op[0] = (bm_rand_gbm_option){100.0f, 100.0f, 0.05f, 0.2f, 1.0f, 0u,
                                         0u, 0u};
            op[1] = (bm_rand_gbm_option){100.0f, 100.0f, 0.05f, 0.2f, 1.0f, 1u,
                                         1u, 0u};

            bm_rand_uniform_desc ud = {.dtype = BM_RAND_F32,
                                       .count = n_u,
                                       .seed = 11ull,
                                       .offset = 3ull,
                                       .low = 0.0,
                                       .high = 1.0};
            bm_rand_normal_desc nd = {.dtype = BM_RAND_F32,
                                      .count = n_n,
                                      .seed = 22ull,
                                      .offset = 5ull,
                                      .mean = 1.0,
                                      .stddev = 2.0};
            bm_rand_sobol_desc sd = {.dtype = BM_RAND_F32,
                                     .n_points = sob_pts,
                                     .dim = (uint32_t)sob_d,
                                     .offset = 7ull,
                                     .seed = 33ull,
                                     .flags = BM_RAND_SOBOL_SCRAMBLE};
            bm_rand_categorical_desc cd = {.logit_dtype = BM_RAND_F32,
                                           .batch = 4u,
                                           .vocab = 257u,
                                           .num_samples = 2u,
                                           .temperature = 1.0f,
                                           .seed = 44ull,
                                           .offset = 9ull};
            bm_rand_mc_gbm_desc md = {.n_options = 2u,
                                      .n_paths = 4096u,
                                      .n_steps = 16u,
                                      .seed = 55ull,
                                      .flags = BM_RAND_MC_ANTITHETIC};

            // Also chain onto a private buffer inside the exact same CB!
            id<MTLBuffer> priv_u =
                [dev newBufferWithLength:u_bytes
                                 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> stag_u =
                [dev newBufferWithLength:u_bytes
                                 options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_rand_uniform_encode(eng_gpu, (__bridge void *)cb, &ud,
                                             (__bridge void *)bu, pad_lo) ==
                      BM_OK,
                  "chain encode uniform");
            CHECK(bm_gpu_rand_uniform_encode(eng_gpu, (__bridge void *)cb, &ud,
                                             (__bridge void *)priv_u, 0u) ==
                      BM_OK,
                  "chain encode uniform private");
            CHECK(bm_gpu_rand_normal_encode(eng_gpu, (__bridge void *)cb, &nd,
                                            (__bridge void *)bn, pad_lo) ==
                      BM_OK,
                  "chain encode normal");
            CHECK(bm_gpu_rand_sobol_encode(eng_gpu, (__bridge void *)cb, &sd,
                                           (__bridge void *)bs, pad_lo) ==
                      BM_OK,
                  "chain encode sobol");
            CHECK(bm_gpu_rand_categorical_encode(eng_gpu, (__bridge void *)cb,
                                                 &cd, (__bridge void *)bl,
                                                 pad_lo, (__bridge void *)bc,
                                                 pad_lo) == BM_OK,
                  "chain encode cat");
            CHECK(bm_gpu_rand_mc_gbm_encode(eng_gpu, (__bridge void *)cb, &md,
                                            (__bridge void *)bopt, pad_lo,
                                            (__bridge void *)bpr, pad_lo,
                                            (__bridge void *)bse, pad_lo) ==
                      BM_OK,
                  "chain encode mc");
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:priv_u
                    sourceOffset:0
                        toBuffer:stag_u
               destinationOffset:0
                            size:u_bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted, "chain cb ok");

            CHECK(check_canaries((const uint8_t *)bu.contents, pad_lo, u_bytes,
                                 bu.length),
                  "uniform 0xA5 canary");
            CHECK(check_canaries((const uint8_t *)bn.contents, pad_lo, n_bytes,
                                 bn.length),
                  "normal 0xA5 canary");
            CHECK(check_canaries((const uint8_t *)bs.contents, pad_lo, s_bytes,
                                 bs.length),
                  "sobol 0xA5 canary");
            CHECK(check_canaries((const uint8_t *)bc.contents, pad_lo,
                                 cat_o_bytes, bc.length),
                  "cat 0xA5 canary");
            CHECK(check_canaries((const uint8_t *)bpr.contents, pad_lo,
                                 mc_o_bytes, bpr.length),
                  "mc price 0xA5 canary");
            CHECK(check_canaries((const uint8_t *)bse.contents, pad_lo,
                                 mc_o_bytes, bse.length),
                  "mc stderr 0xA5 canary");

            float ru[257], rn[259], rs[65 * 7];
            uint32_t rc[8];
            CHECK(bm_cpu_rand_uniform(&ud, ru, 0u) == BM_OK, "ref u");
            CHECK(bm_cpu_rand_normal(&nd, rn, 0u) == BM_OK, "ref n");
            CHECK(bm_cpu_rand_sobol(&sd, rs, 0u) == BM_OK, "ref s");
            CHECK(bm_cpu_rand_categorical(&cd, lp, rc, 0u) == BM_OK, "ref c");
            CHECK(memcmp((const uint8_t *)bu.contents + pad_lo, ru, u_bytes) ==
                      0,
                  "chain uniform offset bit-exact");
            CHECK(memcmp(stag_u.contents, ru, u_bytes) == 0,
                  "chain private uniform bit-exact");
            CHECK(memcmp((const uint8_t *)bn.contents + pad_lo, rn, n_bytes) ==
                      0,
                  "chain normal offset bit-exact");
            CHECK(memcmp((const uint8_t *)bs.contents + pad_lo, rs, s_bytes) ==
                      0,
                  "chain sobol offset bit-exact");
            CHECK(memcmp((const uint8_t *)bc.contents + pad_lo, rc,
                         cat_o_bytes) == 0,
                  "chain cat offset bit-exact");
        }

        // 4. Every-Slot MTLStorageModePrivate Acceptance & Rejection Matrix + F64
        {
            id<MTLBuffer> p1 =
                [dev newBufferWithLength:4096u
                                 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> p2 =
                [dev newBufferWithLength:4096u
                                 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> p3 =
                [dev newBufferWithLength:4096u
                                 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> s1 =
                [dev newBufferWithLength:4096u
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> s2 =
                [dev newBufferWithLength:4096u
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> s3 =
                [dev newBufferWithLength:4096u
                                 options:MTLResourceStorageModeShared];
            bm_rand_gbm_option *op = (bm_rand_gbm_option *)s1.contents;
            op[0] = (bm_rand_gbm_option){100.0f, 100.0f, 0.05f, 0.2f, 1.0f, 0u,
                                         0u, 0u};

            // Upload valid option to private p1 for GPU/AUTO acceptance test
            id<MTLCommandBuffer> bcb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
            [bl copyFromBuffer:s1
                    sourceOffset:0
                        toBuffer:p1
               destinationOffset:0
                            size:sizeof(bm_rand_gbm_option)];
            [bl endEncoding];
            [bcb commit];
            [bcb waitUntilCompleted];

            bm_rand_uniform_desc ud = {
                .dtype = BM_RAND_F32, .count = 256ull, .low = 0.0, .high = 1.0};
            bm_rand_normal_desc nd = {
                .dtype = BM_RAND_F32, .count = 256ull, .mean = 0.0, .stddev = 1.0};
            bm_rand_sobol_desc sd = {
                .dtype = BM_RAND_F32, .n_points = 64ull, .dim = 4u};
            bm_rand_categorical_desc cd = {.logit_dtype = BM_RAND_F32,
                                           .batch = 4u,
                                           .vocab = 64u,
                                           .num_samples = 2u,
                                           .temperature = 1.0f};
            bm_rand_mc_gbm_desc md = {
                .n_options = 1u, .n_paths = 256u, .n_steps = 8u};

            bm_gpu_rand *reject_engs[2] = {eng_cpu, eng_het};
            for (int ei = 0; ei < 2; ei++) {
                bm_gpu_rand *e = reject_engs[ei];
                CHECK(bm_gpu_rand_uniform(e, &ud, (__bridge void *)p1, NULL) ==
                          BM_ERR_ARG,
                      "reject private uniform");
                CHECK(bm_gpu_rand_normal(e, &nd, (__bridge void *)p1, NULL) ==
                          BM_ERR_ARG,
                      "reject private normal");
                CHECK(bm_gpu_rand_sobol(e, &sd, (__bridge void *)p1, NULL) ==
                          BM_ERR_ARG,
                      "reject private sobol");
                CHECK(bm_gpu_rand_categorical(e, &cd, (__bridge void *)p1,
                                              (__bridge void *)s2, NULL) ==
                          BM_ERR_ARG,
                      "reject private cat logits");
                CHECK(bm_gpu_rand_categorical(e, &cd, (__bridge void *)s1,
                                              (__bridge void *)p2, NULL) ==
                          BM_ERR_ARG,
                      "reject private cat out");
                CHECK(bm_gpu_rand_mc_gbm(e, &md, (__bridge void *)p1,
                                         (__bridge void *)s2,
                                         (__bridge void *)s3, NULL) ==
                          BM_ERR_ARG,
                      "reject private mc options");
                CHECK(bm_gpu_rand_mc_gbm(e, &md, (__bridge void *)s1,
                                         (__bridge void *)p2,
                                         (__bridge void *)s3, NULL) ==
                          BM_ERR_ARG,
                      "reject private mc price");
                CHECK(bm_gpu_rand_mc_gbm(e, &md, (__bridge void *)s1,
                                         (__bridge void *)s2,
                                         (__bridge void *)p3, NULL) ==
                          BM_ERR_ARG,
                      "reject private mc stderr");
            }

            // GPU & AUTO must accept private buffers cleanly
            bm_gpu_rand *accept_engs[2] = {eng_gpu, eng_auto};
            for (int ei = 0; ei < 2; ei++) {
                bm_gpu_rand *e = accept_engs[ei];
                CHECK(bm_gpu_rand_uniform(e, &ud, (__bridge void *)p1, NULL) ==
                          BM_OK,
                      "accept private uniform");
                CHECK(bm_gpu_rand_normal(e, &nd, (__bridge void *)p1, NULL) ==
                          BM_OK,
                      "accept private normal");
                CHECK(bm_gpu_rand_sobol(e, &sd, (__bridge void *)p1, NULL) ==
                          BM_OK,
                      "accept private sobol");
                CHECK(bm_gpu_rand_categorical(e, &cd, (__bridge void *)p1,
                                              (__bridge void *)p2, NULL) ==
                          BM_OK,
                      "accept private cat");
                // Re-upload option to p1 since uniform/normal/sobol overwrote p1
                id<MTLCommandBuffer> b2 = [q commandBuffer];
                id<MTLBlitCommandEncoder> bl2 = [b2 blitCommandEncoder];
                [bl2 copyFromBuffer:s1
                        sourceOffset:0
                            toBuffer:p1
                   destinationOffset:0
                                size:sizeof(bm_rand_gbm_option)];
                [bl2 endEncoding];
                [b2 commit];
                [b2 waitUntilCompleted];
                CHECK(bm_gpu_rand_mc_gbm(e, &md, (__bridge void *)p1,
                                         (__bridge void *)p2,
                                         (__bridge void *)p3, NULL) == BM_OK,
                      "accept private mc");
            }

            // F64 support matrix
            bm_rand_uniform_desc ud64 = {
                .dtype = BM_RAND_F64, .count = 128ull, .low = 0.0, .high = 1.0};
            CHECK(bm_gpu_rand_uniform(eng_gpu, &ud64, (__bridge void *)s1,
                                      NULL) == BM_ERR_UNSUPPORTED,
                  "GPU rejects F64");
            CHECK(bm_gpu_rand_uniform(eng_het, &ud64, (__bridge void *)s1,
                                      NULL) == BM_ERR_UNSUPPORTED,
                  "HETERO rejects F64");
            CHECK(bm_gpu_rand_uniform(eng_auto, &ud64, (__bridge void *)p1,
                                      NULL) == BM_ERR_UNSUPPORTED,
                  "AUTO private rejects F64");
            CHECK(bm_gpu_rand_uniform(eng_cpu, &ud64, (__bridge void *)s1,
                                      NULL) == BM_OK,
                  "CPU accepts shared F64");
            CHECK(bm_gpu_rand_uniform(eng_auto, &ud64, (__bridge void *)s1,
                                      NULL) == BM_OK,
                  "AUTO accepts shared F64");
        }

        // 5. Apple MPSMatrixRandomPhilox & MPSGraph Statistical Parity
        {
            const NSUInteger N = 262144u;
            id<MTLBuffer> b_ours =
                [dev newBufferWithLength:N * sizeof(float)
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mps =
                [dev newBufferWithLength:N * sizeof(float)
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mpsg =
                [dev newBufferWithLength:N * sizeof(float)
                                 options:MTLResourceStorageModeShared];

            bm_rand_normal_desc nd = {.dtype = BM_RAND_F32,
                                      .count = N,
                                      .seed = 42ull,
                                      .offset = 0ull,
                                      .mean = 0.0,
                                      .stddev = 1.0};
            CHECK(bm_gpu_rand_normal(eng_gpu, &nd, (__bridge void *)b_ours,
                                     NULL) == BM_OK,
                  "apple parity ours normal");

            MPSMatrixRandomDistributionDescriptor *dd =
                [MPSMatrixRandomDistributionDescriptor
                    normalDistributionDescriptorWithMean:0.0f
                                       standardDeviation:1.0f];
            MPSMatrixRandomPhilox *mps_rng = [[MPSMatrixRandomPhilox alloc]
                          initWithDevice:dev
                     destinationDataType:MPSDataTypeFloat32
                                    seed:42u
                  distributionDescriptor:dd];
            MPSVectorDescriptor *vd = [MPSVectorDescriptor
                vectorDescriptorWithLength:N
                                  dataType:MPSDataTypeFloat32];
            MPSVector *mv =
                [[MPSVector alloc] initWithBuffer:b_mps descriptor:vd];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            [mps_rng encodeToCommandBuffer:cb destinationVector:mv];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted,
                  "MPSMatrixRandomPhilox ok");

            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphRandomOpDescriptor *gd = [MPSGraphRandomOpDescriptor
                descriptorWithDistribution:MPSGraphRandomDistributionNormal
                                  dataType:MPSDataTypeFloat32];
            gd.mean = 0.0f;
            gd.standardDeviation = 1.0f;
            gd.samplingMethod = MPSGraphRandomNormalSamplingBoxMuller;
            MPSGraphTensor *rt = [g randomTensorWithShape:@[ @(N) ]
                                               descriptor:gd
                                                     seed:42u
                                                     name:@"rn"];
            MPSGraphTensorData *rtd = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:b_mpsg
                            shape:@[ @(N) ]
                         dataType:MPSDataTypeFloat32];
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:mcb
                               feeds:@{}
                    targetOperations:nil
                   resultsDictionary:@{rt : rtd}
                 executionDescriptor:nil];
            [mcb commit];
            [mcb waitUntilCompleted];
            CHECK(mcb.status == MTLCommandBufferStatusCompleted,
                  "MPSGraph random ok");

            const float *arrs[3] = {(const float *)b_ours.contents,
                                    (const float *)b_mps.contents,
                                    (const float *)b_mpsg.contents};
            double means[3] = {0}, stds[3] = {0};
            for (int k = 0; k < 3; k++) {
                double s1 = 0.0, s2 = 0.0;
                for (NSUInteger i = 0u; i < N; i++) {
                    double v = (double)arrs[k][i];
                    s1 += v;
                    s2 += v * v;
                }
                means[k] = s1 / (double)N;
                stds[k] = sqrt(s2 / (double)N - means[k] * means[k]);
            }
            CHECK(fabs(means[0] - means[1]) < 0.02 &&
                      fabs(means[0] - means[2]) < 0.02,
                  "ours/MPS/MPSGraph normal mean parity");
            CHECK(fabs(stds[0] - stds[1]) < 0.02 &&
                      fabs(stds[0] - stds[2]) < 0.02,
                  "ours/MPS/MPSGraph normal stddev parity");
        }

        // 6. 4-Caller Shared-Handle GPU + HETERO + _encode TSan Stress
        {
            pthread_t th[4];
            gpu_tsan_arg args[4];
            for (uint32_t i = 0u; i < 4u; i++) {
                args[i] = (gpu_tsan_arg){eng_gpu, eng_het, dev, q, i};
                CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]) ==
                          0,
                      "gpu tsan pthread_create");
            }
            for (uint32_t i = 0u; i < 4u; i++) {
                pthread_join(th[i], NULL);
            }
        }

        bm_gpu_rand_free(eng_gpu);
        bm_gpu_rand_free(eng_cpu);
        bm_gpu_rand_free(eng_het);
        bm_gpu_rand_free(eng_auto);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        test_hw_suite();
    } else {
        test_philox_kat();
        test_validation();
        test_cpu_determinism_and_skipahead();
        test_cpu_sobol_known_and_qmc();
        test_cpu_statistics();
        test_cpu_mc_gbm();
        test_cpu_tsan();
    }
    const int f = atomic_load(&g_fails);
    if (f != 0) {
        fprintf(stderr, "test_rand: %d failure(s)\n", f);
        return 1;
    }
    printf("test_rand (%s): PASS\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? "hw" : "cpu");
    return 0;
}
