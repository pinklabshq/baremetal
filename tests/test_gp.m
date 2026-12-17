// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/gp.h>

static int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fail++;                                                          \
            return;                                                            \
        }                                                                      \
    } while (0)

#define CHECK_RET(cond, ...)                                                   \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fail++;                                                          \
            return 0;                                                          \
        }                                                                      \
    } while (0)

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_f01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static inline float rng_sym_f(uint64_t *s, double mag)
{
    return (float)((2.0 * rng_f01(s) - 1.0) * mag);
}

static double rel_l2_f32_f64(const float *got, const double *ref, size_t n,
                             double *max_abs_out)
{
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            if (max_abs_out) *max_abs_out = INFINITY;
            return INFINITY;
        }
        double d = (double)got[i] - ref[i];
        double ad = fabs(d);
        if (ad > ma) ma = ad;
        num += d * d;
        den += ref[i] * ref[i];
    }
    if (max_abs_out) *max_abs_out = ma;
    return sqrt(num) / (sqrt(den) + 1e-12);
}

static double rel_l2_f32_f32(const float *a, const float *b, size_t n,
                             double *max_abs_out)
{
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            if (max_abs_out) *max_abs_out = INFINITY;
            return INFINITY;
        }
        double d = (double)a[i] - (double)b[i];
        double ad = fabs(d);
        if (ad > ma) ma = ad;
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (max_abs_out) *max_abs_out = ma;
    return sqrt(num) / (sqrt(den) + 1e-12);
}

// ---------------------------------------------------------------------------
// Pure-Double Independent Mathematical Reference Implementations
// ---------------------------------------------------------------------------

static double ref_eval_k_d(bm_gp_kernel_type type, double r2, double sf2,
                           double rq_alpha)
{
    if (r2 <= 0.0) return sf2;
    switch (type) {
    case BM_GP_KERNEL_RBF:
        return sf2 * exp(-0.5 * r2);
    case BM_GP_KERNEL_MATERN12:
        return sf2 * exp(-sqrt(r2));
    case BM_GP_KERNEL_MATERN32: {
        double u = sqrt(3.0 * r2);
        return sf2 * (1.0 + u) * exp(-u);
    }
    case BM_GP_KERNEL_MATERN52: {
        double u = sqrt(5.0 * r2);
        return sf2 * (1.0 + u + (5.0 / 3.0) * r2) * exp(-u);
    }
    case BM_GP_KERNEL_RQ:
        return sf2 * pow(1.0 + r2 / (2.0 * rq_alpha), -rq_alpha);
    }
    return 0.0;
}

static void ref_kernel_d(const bm_gp_kernel_desc *desc, const float *x,
                         const float *y, const float *ls, double *k_out)
{
    const uint32_t n = desc->n, m = desc->m, d = desc->d;
    const int sym = (desc->flags & BM_GP_KERNEL_SYMMETRIC) != 0u;
    const float *yu = sym ? x : y;
    const double sf2 =
        (double)desc->kernel.signal_std * (double)desc->kernel.signal_std;
    const double sn2 =
        sym ? ((double)desc->kernel.noise_std * (double)desc->kernel.noise_std)
            : 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < m; j++) {
            if (sym && i == j) {
                k_out[(size_t)i * m + j] = sf2 + sn2;
                continue;
            }
            double r2 = 0.0;
            for (uint32_t k = 0u; k < d; k++) {
                double ell = ls ? (double)ls[k] : (double)desc->kernel.lengthscale;
                double diff = ((double)x[(size_t)i * d + k] -
                               (double)yu[(size_t)j * d + k]) /
                              ell;
                r2 += diff * diff;
            }
            k_out[(size_t)i * m + j] =
                ref_eval_k_d(desc->kernel.type, r2, sf2, desc->kernel.rq_alpha);
        }
    }
}

static int ref_chol_d(double *a, uint32_t n)
{
    for (uint32_t j = 0u; j < n; j++) {
        double s = a[(size_t)j * n + j];
        for (uint32_t k = 0u; k < j; k++) {
            double v = a[(size_t)j * n + k];
            s -= v * v;
        }
        if (!(s > 0.0)) return (int)(j + 1u);
        double d = sqrt(s);
        a[(size_t)j * n + j] = d;
        for (uint32_t i = j + 1u; i < n; i++) {
            double t = a[(size_t)i * n + j];
            for (uint32_t k = 0u; k < j; k++) {
                t -= a[(size_t)i * n + k] * a[(size_t)j * n + k];
            }
            a[(size_t)i * n + j] = t / d;
        }
        for (uint32_t i = 0u; i < j; i++) a[(size_t)i * n + j] = 0.0;
    }
    return 0;
}

static void ref_trsv_d(const double *l, uint32_t n, int trans, double *x)
{
    if (!trans) {
        for (uint32_t i = 0u; i < n; i++) {
            double s = x[i];
            for (uint32_t k = 0u; k < i; k++) s -= l[(size_t)i * n + k] * x[k];
            x[i] = s / l[(size_t)i * n + i];
        }
    } else {
        for (int i = (int)n - 1; i >= 0; i--) {
            double s = x[i];
            for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
                s -= l[(size_t)k * n + (uint32_t)i] * x[k];
            }
            x[i] = s / l[(size_t)i * n + (uint32_t)i];
        }
    }
}

static double ref_exact_lml_d(bm_gp_kernel_type type, double sf, double sn,
                              const double *ls, double rq_alpha, const float *x,
                              const float *y, uint32_t n, uint32_t d,
                              double *l_out, double *alpha_out)
{
    double *k = (double *)malloc((size_t)n * n * sizeof(double));
    double *a = (double *)malloc((size_t)n * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        a[i] = (double)y[i];
        for (uint32_t j = 0u; j < n; j++) {
            if (i == j) {
                k[(size_t)i * n + j] = sf * sf + sn * sn;
            } else {
                double r2 = 0.0;
                for (uint32_t c = 0u; c < d; c++) {
                    double df = ((double)x[(size_t)i * d + c] -
                                 (double)x[(size_t)j * d + c]) /
                                ls[c];
                    r2 += df * df;
                }
                k[(size_t)i * n + j] = ref_eval_k_d(type, r2, sf * sf, rq_alpha);
            }
        }
    }
    int cinfo = ref_chol_d(k, n);
    if (cinfo != 0) {
        free(k);
        free(a);
        return NAN;
    }
    ref_trsv_d(k, n, 0, a);
    ref_trsv_d(k, n, 1, a);
    double quad = 0.0, ldet = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        quad += (double)y[i] * a[i];
        ldet += log(k[(size_t)i * n + i]);
    }
    double lml = -0.5 * quad - ldet - 0.5 * (double)n * log(2.0 * M_PI);
    if (l_out != NULL) memcpy(l_out, k, (size_t)n * n * sizeof(double));
    if (alpha_out != NULL) memcpy(alpha_out, a, (size_t)n * sizeof(double));
    free(k);
    free(a);
    return lml;
}

static double ref_norm_cdf_d(double z)
{
    return 0.5 * erfc(-z * M_SQRT1_2);
}

static double ref_log_h_d(double z)
{
    if (z > -6.0) {
        double phi = exp(-0.5 * z * z) / sqrt(2.0 * M_PI);
        double h = z * ref_norm_cdf_d(z) + phi;
        return log(h);
    }
    double t = -z;
    double cf = t + 40.0 / t;
    for (int k = 39; k >= 2; k--) cf = t + (double)k / cf;
    return -0.5 * t * t - 0.5 * log(2.0 * M_PI) - log(t * cf + 1.0);
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static void test_validators_and_overlaps(void)
{
    bm_gp_params bad_p = {BM_GP_MAX_THREADS + 1u, 0u};
    CHECK(bm_gp_params_check(&bad_p, 0u) == BM_ERR_RANGE, "threads > max");
    bm_gp_params bad_pf = {0u, 1u};
    CHECK(bm_gp_params_check(&bad_pf, 0u) == BM_ERR_ARG, "unknown param flag");

    bm_gp_kernel_params kp = {BM_GP_KERNEL_MATERN52, 1.0f, 1.0f, 0.1f, 1.0f};
    CHECK(bm_gp_kernel_params_check(&kp, 1) == BM_OK, "valid kp");
    kp.signal_std = 0.0f;
    CHECK(bm_gp_kernel_params_check(&kp, 0) == BM_ERR_RANGE, "zero sf");
    kp.signal_std = 1e30f;
    CHECK(bm_gp_kernel_params_check(&kp, 0) == BM_ERR_RANGE, "huge sf2");
    kp.signal_std = NAN;
    CHECK(bm_gp_kernel_params_check(&kp, 0) == BM_ERR_NONFINITE, "nan sf");
    kp.signal_std = 1.0f;
    kp.lengthscale = 1e-30f;
    CHECK(bm_gp_kernel_params_check(&kp, 0) == BM_ERR_RANGE, "tiny ell");
    kp.lengthscale = 1.0f;
    kp.noise_std = 0.0f;
    CHECK(bm_gp_kernel_params_check(&kp, 0) == BM_OK, "zero noise ok when opt");
    CHECK(bm_gp_kernel_params_check(&kp, 1) == BM_ERR_RANGE, "zero noise req");
    kp.noise_std = 1e-25f;
    CHECK(bm_gp_kernel_params_check(&kp, 1) == BM_ERR_RANGE, "tiny inv sn2");
    kp.noise_std = 0.1f;
    kp.type = BM_GP_KERNEL_RQ;
    kp.rq_alpha = 0.0f;
    CHECK(bm_gp_kernel_params_check(&kp, 0) == BM_ERR_RANGE, "zero rq_alpha");

    bm_gp_kernel_desc kd = {8u, 6u, 4u, {BM_GP_KERNEL_RBF, 1.0f, 1.0f, 0.1f, 1.0f},
                            BM_GP_KERNEL_SYMMETRIC};
    CHECK(bm_gp_kernel_desc_check(&kd) == BM_ERR_ARG, "sym n!=m");
    kd.m = 8u;
    kd.flags = BM_GP_KERNEL_UPPER_ONLY;
    CHECK(bm_gp_kernel_desc_check(&kd) == BM_ERR_ARG, "upper without sym");
    kd.n = 0u;
    kd.flags = 0u;
    CHECK(bm_gp_kernel_desc_check(&kd) == BM_ERR_EMPTY, "empty n");

    bm_gp_cg_desc cgd = {16u, 4u, 2u, {BM_GP_KERNEL_RBF, 1.0f, 1.0f, 0.0f, 1.0f},
                         4u,  32u, 1e-4f, 0u};
    CHECK(bm_gp_cg_desc_check(&cgd) == BM_ERR_RANGE,
          "woodbury precond requires noise_std > 0");
    cgd.precond_rank = 0u;
    CHECK(bm_gp_cg_desc_check(&cgd) == BM_OK, "jacobi allows noise_std == 0");

    bm_gp_acq_desc ad = {16u, 2u, BM_GP_ACQ_EI, 0.0f, 0.0f, 2.0f, 0u, 1ull, 0u};
    CHECK(bm_gp_acq_desc_check(&ad) == BM_ERR_ARG, "EI requires q==1");
    ad.type = BM_GP_ACQ_QEI;
    CHECK(bm_gp_acq_desc_check(&ad) == BM_OK, "QEI q=2 ok");
    ad.xi = -0.1f;
    CHECK(bm_gp_acq_desc_check(&ad) == BM_ERR_RANGE, "negative xi");

    // Overlap check on CPU kernel
    float buf[64] = {0};
    bm_gp_kernel_desc kd2 = {4u, 4u, 2u, {BM_GP_KERNEL_RBF, 1.0f, 1.0f, 0.1f, 1.0f},
                             BM_GP_KERNEL_SYMMETRIC};
    CHECK(bm_cpu_gp_kernel_f32(&kd2, buf, NULL, NULL, buf, NULL, NULL) ==
              BM_ERR_ARG,
          "alias x and k_out rejected");
    // Extreme coordinate/lengthscale ratio overflow guard -> BM_ERR_RANGE
    float x_big[8] = {0.0f, 0.0f, 1e35f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ls_tiny[2] = {1e-10f, 1.0f};
    CHECK(bm_cpu_gp_kernel_f32(&kd2, x_big, NULL, ls_tiny, buf, NULL, NULL) ==
              BM_ERR_RANGE,
          "extreme x/ell overflow rejected");
}

static void test_cpu_kernels_and_mvm(void)
{
    uint64_t rng = 0x128001ull;
    const bm_gp_kernel_type types[5] = {
        BM_GP_KERNEL_RBF, BM_GP_KERNEL_MATERN12, BM_GP_KERNEL_MATERN32,
        BM_GP_KERNEL_MATERN52, BM_GP_KERNEL_RQ};

    // 1. All 5 kernels: ARD rectangular, symmetric full + Mercer SPD, symmetric UPPER_ONLY,
    //    plus large-offset (10000 + noise) shift-invariance proof!
    for (int ti = 0; ti < 5; ti++) {
        const uint32_t n = 48u, m = 48u, d = 24u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *ls = (float *)malloc((size_t)d * sizeof(float));
        float *k_got = (float *)malloc((size_t)n * m * sizeof(float));
        double *k_ref = (double *)malloc((size_t)n * m * sizeof(double));
        for (uint32_t i = 0u; i < n * d; i++) {
            x[i] = 1000.0f + rng_sym_f(&rng, 1.5);
        }
        for (uint32_t j = 0u; j < d; j++) {
            ls[j] = 0.6f + 1.5f * (float)rng_f01(&rng);
        }
        bm_gp_kernel_desc kd = {
            n, m, d, {types[ti], 1.3f, 1.0f, 0.05f, 1.7f}, BM_GP_KERNEL_SYMMETRIC};
        CHECK(bm_cpu_gp_kernel_f32(&kd, x, NULL, ls, k_got, NULL, NULL) == BM_OK,
              "cpu kernel sym type=%d", ti);
        ref_kernel_d(&kd, x, x, ls, k_ref);
        double ma = 0.0;
        double rl = rel_l2_f32_f64(k_got, k_ref, (size_t)n * m, &ma);
        CHECK(rl < 1e-5, "cpu kernel type=%d rl=%g ma=%g", ti, rl, ma);

        // Bit-exact symmetry K == K^T
        for (uint32_t r = 0u; r < n; r++) {
            for (uint32_t c = r + 1u; c < n; c++) {
                CHECK(k_got[(size_t)r * n + c] == k_got[(size_t)c * n + r],
                      "exact symmetry violated type=%d (%u,%u)", ti, r, c);
            }
        }
        // Mercer positive-definiteness v^T K v > 0 over 16 random vectors
        for (int t = 0; t < 16; t++) {
            double v[48];
            for (uint32_t i = 0u; i < n; i++) v[i] = rng_sym_f(&rng, 1.0);
            double q = 0.0;
            for (uint32_t r = 0u; r < n; r++) {
                for (uint32_t c = 0u; c < n; c++) {
                    q += v[r] * (double)k_got[(size_t)r * n + c] * v[c];
                }
            }
            CHECK(q > 0.0, "Mercer SPD violated type=%d q=%g", ti, q);
        }

        // UPPER_ONLY preserves strictly lower triangle untouched
        for (size_t i = 0u; i < (size_t)n * n; i++) k_got[i] = -777.0f;
        kd.flags = BM_GP_KERNEL_SYMMETRIC | BM_GP_KERNEL_UPPER_ONLY;
        CHECK(bm_cpu_gp_kernel_f32(&kd, x, NULL, ls, k_got, NULL, NULL) == BM_OK,
              "cpu kernel upper_only");
        for (uint32_t r = 0u; r < n; r++) {
            for (uint32_t c = 0u; c < r; c++) {
                CHECK(k_got[(size_t)r * n + c] == -777.0f,
                      "upper_only touched lower (%u,%u)", r, c);
            }
            for (uint32_t c = r; c < n; c++) {
                CHECK(fabs((double)k_got[(size_t)r * n + c] -
                           k_ref[(size_t)r * n + c]) < 2e-4,
                      "upper_only mismatch (%u,%u)", r, c);
            }
        }
        free(x);
        free(ls);
        free(k_got);
        free(k_ref);
    }

    // 2. Zero-materialization MVM (covering both direct NEON and Dual-SME2 tiled!)
    const uint32_t shapes[3][3] = {{17u, 5u, 3u}, {140u, 24u, 16u}, {160u, 32u, 32u}};
    for (int si = 0; si < 3; si++) {
        uint32_t n = shapes[si][0], d = shapes[si][1], r = shapes[si][2];
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *ls = (float *)malloc((size_t)d * sizeof(float));
        float *v = (float *)malloc((size_t)n * r * sizeof(float));
        float *y_got = (float *)malloc((size_t)n * r * sizeof(float));
        double *k_ref = (double *)malloc((size_t)n * n * sizeof(double));
        double *y_ref = (double *)calloc((size_t)n * r, sizeof(double));
        for (uint32_t i = 0u; i < n * d; i++) x[i] = rng_sym_f(&rng, 1.5);
        for (uint32_t j = 0u; j < d; j++) ls[j] = 0.8f + (float)rng_f01(&rng);
        for (uint32_t i = 0u; i < n * r; i++) v[i] = rng_sym_f(&rng, 1.0);
        bm_gp_mvm_desc md = {
            n, d, r, {types[si + 1], 1.2f, 1.0f, 0.25f, 2.0f}, 0u};
        CHECK(bm_cpu_gp_kernel_mvm_f32(&md, x, ls, v, y_got, NULL, NULL) ==
                  BM_OK,
              "cpu mvm shape=%d", si);
        bm_gp_kernel_desc kd = {n, n, d, md.kernel, BM_GP_KERNEL_SYMMETRIC};
        ref_kernel_d(&kd, x, x, ls, k_ref);
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                double kij = k_ref[(size_t)i * n + j];
                for (uint32_t c = 0u; c < r; c++) {
                    y_ref[(size_t)i * r + c] += kij * (double)v[(size_t)j * r + c];
                }
            }
        }
        double ma = 0.0;
        double rl = rel_l2_f32_f64(y_got, y_ref, (size_t)n * r, &ma);
        CHECK(rl < 1e-5, "cpu mvm shape=%d rl=%g ma=%g", si, rl, ma);
        free(x);
        free(ls);
        free(v);
        free(y_got);
        free(k_ref);
        free(y_ref);
    }
}

static void test_cpu_fit_exact_grad_and_predict(void)
{
    uint64_t rng = 0x128002ull;
    const bm_gp_kernel_type types[5] = {
        BM_GP_KERNEL_RBF, BM_GP_KERNEL_MATERN12, BM_GP_KERNEL_MATERN32,
        BM_GP_KERNEL_MATERN52, BM_GP_KERNEL_RQ};
    const uint32_t n = 36u, d = 6u;
    float x[36 * 6], y[36], ls[6];
    for (uint32_t i = 0u; i < n * d; i++) x[i] = rng_sym_f(&rng, 1.5);
    for (uint32_t i = 0u; i < n; i++) y[i] = rng_sym_f(&rng, 2.0);
    for (uint32_t j = 0u; j < d; j++) ls[j] = 0.7f + 1.2f * (float)rng_f01(&rng);

    // 1. Exact LML + Central Finite-Difference Gradient Check across ALL 5 kernels!
    for (int ti = 0; ti < 5; ti++) {
        bm_gp_fit_desc fd = {n, d, {types[ti], 1.25f, 1.0f, 0.35f, 2.5f}, 0u};
        float l_got[36 * 36], alpha_got[36], grad_got[8];
        bm_gp_fit_info finfo;
        CHECK(bm_cpu_gp_fit_exact_f32(&fd, x, y, ls, l_got, alpha_got, grad_got,
                                      NULL, &finfo) == BM_OK,
              "cpu fit type=%d", ti);

        double ls_d[6], l_ref[36 * 36], alpha_ref[36];
        for (uint32_t j = 0u; j < d; j++) ls_d[j] = (double)ls[j];
        double lml_ref = ref_exact_lml_d(types[ti], fd.kernel.signal_std,
                                         fd.kernel.noise_std, ls_d,
                                         fd.kernel.rq_alpha, x, y, n, d, l_ref,
                                         alpha_ref);
        CHECK(fabs(finfo.lml - lml_ref) / (fabs(lml_ref) + 1.0) < 1e-4,
              "lml type=%d got=%g ref=%g", ti, finfo.lml, lml_ref);
        double ma = 0.0;
        CHECK(rel_l2_f32_f64(alpha_got, alpha_ref, n, &ma) < 1e-4,
              "alpha type=%d", ti);
        CHECK(rel_l2_f32_f64(l_got, l_ref, (size_t)n * n, &ma) < 1e-4,
              "L type=%d", ti);

        // Central finite differences in pure double (eps = 1e-5) on every log-param!
        const double eps = 1e-5;
        double lp = ref_exact_lml_d(types[ti], fd.kernel.signal_std * exp(eps),
                                    fd.kernel.noise_std, ls_d,
                                    fd.kernel.rq_alpha, x, y, n, d, NULL, NULL);
        double lm = ref_exact_lml_d(types[ti], fd.kernel.signal_std * exp(-eps),
                                    fd.kernel.noise_std, ls_d,
                                    fd.kernel.rq_alpha, x, y, n, d, NULL, NULL);
        double g_sf_fd = (lp - lm) / (2.0 * eps);
        CHECK(fabs((double)grad_got[0] - g_sf_fd) / (fabs(g_sf_fd) + 1.0) < 1e-3,
              "FD grad_sf type=%d got=%g fd=%g", ti, grad_got[0], g_sf_fd);

        lp = ref_exact_lml_d(types[ti], fd.kernel.signal_std,
                             fd.kernel.noise_std * exp(eps), ls_d,
                             fd.kernel.rq_alpha, x, y, n, d, NULL, NULL);
        lm = ref_exact_lml_d(types[ti], fd.kernel.signal_std,
                             fd.kernel.noise_std * exp(-eps), ls_d,
                             fd.kernel.rq_alpha, x, y, n, d, NULL, NULL);
        double g_sn_fd = (lp - lm) / (2.0 * eps);
        CHECK(fabs((double)grad_got[1] - g_sn_fd) / (fabs(g_sn_fd) + 1.0) < 1e-3,
              "FD grad_sn type=%d got=%g fd=%g", ti, grad_got[1], g_sn_fd);

        for (uint32_t j = 0u; j < d; j++) {
            double orig = ls_d[j];
            ls_d[j] = orig * exp(eps);
            lp = ref_exact_lml_d(types[ti], fd.kernel.signal_std,
                                 fd.kernel.noise_std, ls_d, fd.kernel.rq_alpha,
                                 x, y, n, d, NULL, NULL);
            ls_d[j] = orig * exp(-eps);
            lm = ref_exact_lml_d(types[ti], fd.kernel.signal_std,
                                 fd.kernel.noise_std, ls_d, fd.kernel.rq_alpha,
                                 x, y, n, d, NULL, NULL);
            ls_d[j] = orig;
            double g_ell_fd = (lp - lm) / (2.0 * eps);
            CHECK(fabs((double)grad_got[2u + j] - g_ell_fd) /
                          (fabs(g_ell_fd) + 1.0) <
                      1e-3,
                  "FD grad_ell[%u] type=%d got=%g fd=%g", j, ti,
                  grad_got[2u + j], g_ell_fd);
        }
    }

    // 2. Exact noiseless interpolation & posterior variance bounds + full cov
    bm_gp_fit_desc fd0 = {n, d, {BM_GP_KERNEL_MATERN52, 1.4f, 1.0f, 0.0f, 1.0f}, 0u};
    float l0[36 * 36], a0[36];
    CHECK(bm_cpu_gp_fit_exact_f32(&fd0, x, y, ls, l0, a0, NULL, NULL, NULL) ==
              BM_OK,
          "noiseless fit");
    bm_gp_predict_desc pd0 = {n, n, d, fd0.kernel, 0u};
    float mu_tr[36], var_tr[36], cov_tr[36 * 36];
    CHECK(bm_cpu_gp_predict_f32(&pd0, x, l0, a0, x, ls, mu_tr, var_tr, cov_tr,
                                NULL, NULL) == BM_OK,
          "noiseless predict on train");
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(fabsf(mu_tr[i] - y[i]) < 2e-4f, "interpolation i=%u got=%g y=%g",
              i, mu_tr[i], y[i]);
        CHECK(var_tr[i] >= 0.0f && var_tr[i] < 1e-4f, "train var i=%u v=%g", i,
              var_tr[i]);
        CHECK(fabsf(cov_tr[(size_t)i * n + i] - var_tr[i]) < 1e-4f,
              "cov diag == var");
    }

    // Test points: 0 <= var*(x*) <= sigma_f^2
    float xte[20 * 6], mu_te[20], var_te[20], var_obs[20];
    for (uint32_t i = 0u; i < 20u * d; i++) xte[i] = rng_sym_f(&rng, 2.5);
    bm_gp_predict_desc pd1 = {
        n, 20u, d, {BM_GP_KERNEL_MATERN52, 1.4f, 1.0f, 0.3f, 1.0f}, 0u};
    CHECK(bm_cpu_gp_predict_f32(&pd1, x, l0, a0, xte, ls, mu_te, var_te, NULL,
                                NULL, NULL) == BM_OK,
          "predict latent");
    pd1.flags = BM_GP_PREDICT_OBS_VAR;
    CHECK(bm_cpu_gp_predict_f32(&pd1, x, l0, a0, xte, ls, mu_te, var_obs, NULL,
                                NULL, NULL) == BM_OK,
          "predict obs var");
    for (uint32_t i = 0u; i < 20u; i++) {
        CHECK(var_te[i] >= 0.0f && var_te[i] <= 1.4f * 1.4f + 1e-5f,
              "posterior variance bound i=%u v=%g", i, var_te[i]);
        CHECK(fabsf((var_obs[i] - var_te[i]) - 0.09f) < 1e-5f,
              "obs var adds sigma_n^2");
    }

    // 3. Non-SPD Cholesky failure (duplicate points + noise_std == 0)
    float x_dup[36 * 6];
    memcpy(x_dup, x, sizeof x);
    memcpy(x_dup + 5u * d, x_dup + 2u * d, d * sizeof(float));
    bm_gp_fit_info bad_info;
    memset(&bad_info, 0, sizeof bad_info);
    CHECK(bm_cpu_gp_fit_exact_f32(&fd0, x_dup, y, ls, l0, a0, NULL, NULL,
                                  &bad_info) == BM_ERR_RANGE,
          "duplicate noiseless non-SPD returns BM_ERR_RANGE");
    CHECK(bad_info.spd_fail_row > 0u, "spd_fail_row populated");
}

static void test_cpu_sgpr_and_exact_equivalence(void)
{
    uint64_t rng = 0x128003ull;
    const uint32_t n = 40u, d = 5u, nte = 16u;
    float x[40 * 5], y[40], xte[16 * 5], ls[5];
    for (uint32_t i = 0u; i < n * d; i++) x[i] = rng_sym_f(&rng, 1.5);
    for (uint32_t i = 0u; i < n; i++) y[i] = rng_sym_f(&rng, 1.5);
    for (uint32_t i = 0u; i < nte * d; i++) xte[i] = rng_sym_f(&rng, 1.5);
    for (uint32_t j = 0u; j < d; j++) ls[j] = 0.8f + (float)rng_f01(&rng);

    bm_gp_kernel_params kp = {BM_GP_KERNEL_MATERN52, 1.2f, 1.0f, 0.3f, 1.0f};
    bm_gp_fit_desc fd = {n, d, kp, 0u};
    float l_ex[40 * 40], a_ex[40], mu_ex[16], var_ex[16];
    bm_gp_fit_info ex_info;
    CHECK(bm_cpu_gp_fit_exact_f32(&fd, x, y, ls, l_ex, a_ex, NULL, NULL,
                                  &ex_info) == BM_OK,
          "exact fit for SGPR equiv");
    bm_gp_predict_desc pd = {n, nte, d, kp, 0u};
    CHECK(bm_cpu_gp_predict_f32(&pd, x, l_ex, a_ex, xte, ls, mu_ex, var_ex,
                                NULL, NULL, NULL) == BM_OK,
          "exact predict for SGPR equiv");

    // Exact equivalence when Z == X (M == N, jitter == 0) for BOTH VFE and FITC!
    for (int meth = 0; meth < 2; meth++) {
        bm_gp_sgpr_desc sd = {
            n, n, d, (bm_gp_sgpr_method)meth, kp, 0.0f, 0u};
        float lm[40 * 40], la[40 * 40], am[40], mu_s[16], var_s[16];
        bm_gp_sgpr_info sinfo;
        CHECK(bm_cpu_gp_sgpr_fit_f32(&sd, x, y, x, ls, lm, la, am, NULL,
                                     &sinfo) == BM_OK,
              "sgpr fit Z==X meth=%d", meth);
        CHECK(fabs(sinfo.elbo - ex_info.lml) / (fabs(ex_info.lml) + 1.0) < 1e-4,
              "Z==X ELBO==LML meth=%d elbo=%g lml=%g", meth, sinfo.elbo,
              ex_info.lml);
        CHECK(sinfo.trace_penalty < 1e-3, "Z==X trace_penalty ~ 0 got=%g",
              sinfo.trace_penalty);
        bm_gp_sgpr_predict_desc spd = {n, nte, d, kp, 0u};
        CHECK(bm_cpu_gp_sgpr_predict_f32(&spd, x, lm, la, am, xte, ls, mu_s,
                                         var_s, NULL, NULL) == BM_OK,
              "sgpr predict Z==X");
        double ma = 0.0;
        CHECK(rel_l2_f32_f32(mu_s, mu_ex, nte, &ma) < 1e-4,
              "Z==X mu match meth=%d ma=%g", meth, ma);
        CHECK(rel_l2_f32_f32(var_s, var_ex, nte, &ma) < 1e-4,
              "Z==X var match meth=%d ma=%g", meth, ma);
    }

    // Variational lower-bound proof: M < N => VFE ELBO <= Exact LML
    bm_gp_sgpr_desc sd_sub = {n, 16u, d, BM_GP_SGPR_VFE, kp, 1e-6f, 0u};
    float lm16[16 * 16], la16[16 * 16], am16[16];
    bm_gp_sgpr_info sub_info;
    CHECK(bm_cpu_gp_sgpr_fit_f32(&sd_sub, x, y, x, ls, lm16, la16, am16, NULL,
                                 &sub_info) == BM_OK,
          "sgpr VFE M<N");
    CHECK(sub_info.elbo <= ex_info.lml + 1e-3,
          "VFE lower bound ELBO=%g <= LML=%g", sub_info.elbo, ex_info.lml);
}

static void test_cpu_cg_and_acq(void)
{
    uint64_t rng = 0x128004ull;
    const uint32_t n = 80u, d = 8u, r = 4u;
    float *x = (float *)malloc((size_t)n * d * sizeof(float));
    float *b = (float *)malloc((size_t)n * r * sizeof(float));
    float *v = (float *)malloc((size_t)n * r * sizeof(float));
    float *kv = (float *)malloc((size_t)n * r * sizeof(float));
    for (uint32_t i = 0u; i < n * d; i++) x[i] = rng_sym_f(&rng, 1.5);
    for (uint32_t i = 0u; i < n * r; i++) b[i] = rng_sym_f(&rng, 1.0);

    bm_gp_cg_desc cgd = {
        n, d, r, {BM_GP_KERNEL_MATERN52, 1.2f, 1.1f, 0.25f, 1.0f}, 24u, 80u,
        1e-5f, 0u};
    bm_gp_cg_info cinfo;
    CHECK(bm_cpu_gp_cg_solve_f32(&cgd, x, NULL, b, v, NULL, &cinfo) == BM_OK,
          "cpu cg solve");
    CHECK(cinfo.converged == 1 && cinfo.rel_residual < 1e-5,
          "cpu cg converged=%d rel=%g iters=%u", cinfo.converged,
          cinfo.rel_residual, cinfo.iters_done);

    // Check true residual ||(K + sn^2 I) V - B|| / ||B||
    bm_gp_mvm_desc md = {n, d, r, cgd.kernel, 0u};
    CHECK(bm_cpu_gp_kernel_mvm_f32(&md, x, NULL, v, kv, NULL, NULL) == BM_OK,
          "mvm residual check");
    double ma = 0.0;
    CHECK(rel_l2_f32_f32(kv, b, (size_t)n * r, &ma) < 2e-5,
          "cpu cg true residual ma=%g", ma);

    // Deterministic Krylov breakdown: duplicate rows x[0]==x[1], noise==0, b=[1,-1,0,...]
    float x_bd[8 * 4], b_bd[8], v_bd[8];
    for (uint32_t i = 0u; i < 32u; i++) x_bd[i] = rng_sym_f(&rng, 1.0);
    memcpy(x_bd + 4, x_bd, 4u * sizeof(float));
    memset(b_bd, 0, sizeof b_bd);
    b_bd[0] = 1.0f;
    b_bd[1] = -1.0f;
    bm_gp_cg_desc bd_d = {8u, 4u, 1u, {BM_GP_KERNEL_RBF, 1.0f, 1.0f, 0.0f, 1.0f},
                          0u, 16u, 1e-5f, 0u};
    bm_gp_cg_info bd_info;
    CHECK(bm_cpu_gp_cg_solve_f32(&bd_d, x_bd, NULL, b_bd, v_bd, NULL,
                                 &bd_info) == BM_ERR_RANGE,
          "cpu cg breakdown returns BM_ERR_RANGE");
    CHECK(bd_info.converged == 0, "breakdown converged == 0");

    free(x);
    free(b);
    free(v);
    free(kv);

    // Acquisition: EI, LogEI (including deep negative tail z=-25!), UCB, PI, qEI!
    const uint32_t nc = 128u;
    float mean[128], var[128], acq[128];
    double ref[128];
    for (uint32_t i = 0u; i < nc; i++) {
        mean[i] = rng_sym_f(&rng, 3.0);
        var[i] = 0.05f + 2.0f * (float)rng_f01(&rng);
    }
    // Force exact tie at index 10 and index 77 to test lowest-index tie-breaking!
    mean[10] = 9.0f;
    var[10] = 1.0f;
    mean[77] = 9.0f;
    var[77] = 1.0f;
    // Deep negative tail at indices 0..6: z = -1, -3, -5, -10, -15, -20, -25
    const float z_tail[7] = {-1.0f, -3.0f, -5.0f, -10.0f, -15.0f, -20.0f, -25.0f};
    for (int k = 0; k < 7; k++) {
        mean[k] = 1.0f + z_tail[k] * 0.5f;
        var[k] = 0.25f; // sd = 0.5 -> (mu - 1.0)/0.5 = z_tail[k]
    }
    bm_gp_acq_desc ad = {nc, 1u, BM_GP_ACQ_LOG_EI, 1.0f, 0.0f, 2.0f, 0u, 1ull, 0u};
    uint32_t bidx = 999u;
    bm_gp_acq_info ainfo;
    CHECK(bm_cpu_gp_acq_f32(&ad, mean, var, acq, &bidx, NULL, &ainfo) == BM_OK,
          "cpu acq LogEI");
    CHECK(bidx == 10u && ainfo.best_idx == 10u,
          "lowest-index argmax tie break got=%u", bidx);
    for (uint32_t i = 0u; i < nc; i++) {
        double sd = sqrt((double)var[i]);
        double z = ((double)mean[i] - 1.0) / sd;
        ref[i] = log(sd) + ref_log_h_d(z);
    }
    CHECK(rel_l2_f32_f64(acq, ref, nc, &ma) < 1e-5,
          "LogEI deep-tail parity ma=%g z-25 got=%g ref=%g", ma, acq[6], ref[6]);
    CHECK(isfinite(acq[6]) && fabs((double)acq[6] - ref[6]) < 1e-3,
          "LogEI stable at z=-25: got=%g ref=%g", acq[6], ref[6]);

    // q=1 qEI -> EI Monte Carlo convergence (n_mc = 4096)
    float ei_exact[16], qei_mc[16];
    bm_gp_acq_desc ad_ei = {16u, 1u, BM_GP_ACQ_EI, 1.0f, 0.0f, 2.0f, 0u, 1ull, 0u};
    bm_gp_acq_desc ad_q1 = {
        16u, 1u, BM_GP_ACQ_QEI, 1.0f, 0.0f, 2.0f, 4096u, 128ull, 0u};
    CHECK(bm_cpu_gp_acq_f32(&ad_ei, mean + 8, var + 8, ei_exact, NULL, NULL,
                            NULL) == BM_OK,
          "exact EI for q=1 check");
    CHECK(bm_cpu_gp_acq_f32(&ad_q1, mean + 8, var + 8, qei_mc, NULL, NULL,
                            NULL) == BM_OK,
          "q=1 qEI MC check");
    CHECK(rel_l2_f32_f32(qei_mc, ei_exact, 16u, &ma) < 2e-2,
          "q=1 qEI -> EI convergence ma=%g", ma);

    // Negative variance guard -> BM_ERR_RANGE; NaN -> BM_ERR_NONFINITE
    var[3] = -0.01f;
    CHECK(bm_cpu_gp_acq_f32(&ad_ei, mean, var, acq, NULL, NULL, NULL) ==
              BM_ERR_RANGE,
          "neg var rejected");
    var[3] = 1.0f;
    mean[4] = NAN;
    CHECK(bm_cpu_gp_acq_f32(&ad_ei, mean, var, acq, NULL, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "nan mean rejected");
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int ok;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *p)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)p;
    uint64_t rng = 0x55AA0000ull + a->tid * 997ull;
    const uint32_t n = 24u, d = 6u;
    float x[24 * 6], y[24], l[24 * 24], al[24], g[8], mu[24], vr[24], acq[24];
    for (uint32_t i = 0u; i < n * d; i++) x[i] = rng_sym_f(&rng, 1.5);
    for (uint32_t i = 0u; i < n; i++) y[i] = rng_sym_f(&rng, 1.0);
    bm_gp_params prm = {2u, 0u};
    bm_gp_kernel_params kp = {BM_GP_KERNEL_MATERN52, 1.1f, 1.0f, 0.2f, 1.0f};
    bm_gp_fit_desc fd = {n, d, kp, 0u};
    bm_gp_predict_desc pd = {n, n, d, kp, 0u};
    bm_gp_acq_desc ad = {n, 1u, BM_GP_ACQ_LOG_EI, 0.5f, 0.0f, 2.0f, 0u, 7ull, 0u};
    for (int it = 0; it < 4; it++) {
        if (bm_cpu_gp_fit_exact_f32(&fd, x, y, NULL, l, al, g, &prm, NULL) !=
            BM_OK) {
            a->ok = 0;
            return NULL;
        }
        if (bm_cpu_gp_predict_f32(&pd, x, l, al, x, NULL, mu, vr, NULL, &prm,
                                  NULL) != BM_OK) {
            a->ok = 0;
            return NULL;
        }
        if (bm_cpu_gp_acq_f32(&ad, mu, vr, acq, NULL, &prm, NULL) != BM_OK) {
            a->ok = 0;
            return NULL;
        }
    }
    a->ok = 1;
    return NULL;
}

static void test_cpu_concurrency_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].ok = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0,
              "pthread_create cpu");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1, "cpu tsan worker %u failed", i);
    }
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, HETERO, Private-Buffer, & Single-CB Canary Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 16u ? bytes : 16u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_priv_from(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  const void *src, size_t bytes)
{
    size_t sz = bytes > 16u ? bytes : 16u;
    id<MTLBuffer> pb = [dev newBufferWithLength:sz
                                        options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> st =
            [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        memcpy(st.contents, src, bytes);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:st
              sourceOffset:0u
                  toBuffer:pb
         destinationOffset:0u
                      size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return pb;
}

static void read_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                      id<MTLBuffer> pb, void *dst, size_t bytes)
{
    id<MTLBuffer> st =
        [dev newBufferWithLength:(bytes > 16u ? bytes : 16u)
                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pb
          sourceOffset:0u
              toBuffer:st
     destinationOffset:0u
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, st.contents, bytes);
}

static int check_canary_buf(id<MTLBuffer> b, size_t off, size_t doc_bytes,
                            const char *label)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        CHECK_RET(p[i] == 0xA5u, "canary BEFORE %s corrupted at byte %zu: 0x%02x",
                  label, i, p[i]);
    }
    for (size_t i = off + doc_bytes; i < b.length; i++) {
        CHECK_RET(p[i] == 0xA5u, "canary AFTER %s corrupted at byte %zu: 0x%02x",
                  label, i, p[i]);
    }
    return 1;
}

static void test_hw_all_pillars_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_gp *g_gpu = NULL, *g_het = NULL, *g_cpu = NULL;
    CHECK(bm_gpu_gp_create((__bridge void *)dev, (__bridge void *)q, BM_GP_GPU,
                           &g_gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_gp_create((__bridge void *)dev, (__bridge void *)q,
                           BM_GP_HETERO, &g_het, msg, sizeof msg) == BM_OK,
          "create het: %s", msg);
    CHECK(bm_gpu_gp_create((__bridge void *)dev, (__bridge void *)q, BM_GP_CPU,
                           &g_cpu, msg, sizeof msg) == BM_OK,
          "create cpu: %s", msg);

    CHECK(bm_gpu_gp_set_split(g_het, -0.1f) == BM_ERR_ARG, "neg split");
    CHECK(bm_gpu_gp_set_split(g_het, 1.0f) == BM_ERR_ARG, "split 1.0");
    CHECK(bm_gpu_gp_set_split(g_het, NAN) == BM_ERR_ARG, "split NaN");

    uint64_t rng = 0x128100ull;

    // 1. Dense Kernel + MVM parity across GPU, HETERO (0.01/0.99/adaptive), & CPU!
    {
        const uint32_t n = 192u, m = 192u, d = 24u, r = 12u;
        id<MTLBuffer> xb = mk_sh(dev, (size_t)n * d * 4u);
        id<MTLBuffer> yb = mk_sh(dev, (size_t)m * d * 4u);
        id<MTLBuffer> lsb = mk_sh(dev, (size_t)d * 4u);
        id<MTLBuffer> vb = mk_sh(dev, (size_t)n * r * 4u);
        id<MTLBuffer> k_gpu = mk_sh(dev, (size_t)n * m * 4u);
        id<MTLBuffer> k_het = mk_sh(dev, (size_t)n * m * 4u);
        id<MTLBuffer> k_cpu = mk_sh(dev, (size_t)n * m * 4u);
        id<MTLBuffer> mv_gpu = mk_sh(dev, (size_t)n * r * 4u);
        id<MTLBuffer> mv_het = mk_sh(dev, (size_t)n * r * 4u);
        id<MTLBuffer> mv_cpu = mk_sh(dev, (size_t)n * r * 4u);
        float *xp = (float *)xb.contents, *yp = (float *)yb.contents;
        float *lsp = (float *)lsb.contents, *vp = (float *)vb.contents;
        for (uint32_t i = 0u; i < n * d; i++) {
            xp[i] = rng_sym_f(&rng, 1.5);
            yp[i] = rng_sym_f(&rng, 1.5);
        }
        for (uint32_t j = 0u; j < d; j++) lsp[j] = 0.7f + (float)rng_f01(&rng);
        for (uint32_t i = 0u; i < n * r; i++) vp[i] = rng_sym_f(&rng, 1.0);

        const bm_gp_kernel_type types[5] = {
            BM_GP_KERNEL_RBF, BM_GP_KERNEL_MATERN12, BM_GP_KERNEL_MATERN32,
            BM_GP_KERNEL_MATERN52, BM_GP_KERNEL_RQ};
        for (int ti = 0; ti < 5; ti++) {
            bm_gp_kernel_desc kd = {
                n, m, d, {types[ti], 1.3f, 1.0f, 0.2f, 1.8f}, 0u};
            CHECK(bm_gpu_gp_kernel_f32(g_cpu, &kd, (__bridge void *)xb,
                                       (__bridge void *)yb,
                                       (__bridge void *)lsb,
                                       (__bridge void *)k_cpu, NULL, NULL) ==
                      BM_OK,
                  "hw kernel cpu t=%d", ti);
            CHECK(bm_gpu_gp_kernel_f32(g_gpu, &kd, (__bridge void *)xb,
                                       (__bridge void *)yb,
                                       (__bridge void *)lsb,
                                       (__bridge void *)k_gpu, NULL, NULL) ==
                      BM_OK,
                  "hw kernel gpu t=%d", ti);
            double ma = 0.0;
            CHECK(rel_l2_f32_f32((const float *)k_gpu.contents,
                                 (const float *)k_cpu.contents, (size_t)n * m,
                                 &ma) < 1e-5,
                  "hw kernel gpu vs cpu t=%d ma=%g", ti, ma);

            // Extreme 0.01f and 0.99f HETERO splits!
            const float splits[3] = {0.01f, 0.99f, 0.0f};
            for (int si = 0; si < 3; si++) {
                CHECK(bm_gpu_gp_set_split(g_het, splits[si]) == BM_OK,
                      "set_split");
                CHECK(bm_gpu_gp_kernel_f32(g_het, &kd, (__bridge void *)xb,
                                           (__bridge void *)yb,
                                           (__bridge void *)lsb,
                                           (__bridge void *)k_het, NULL,
                                           NULL) == BM_OK,
                      "hw kernel het t=%d s=%d", ti, si);
                CHECK(rel_l2_f32_f32((const float *)k_het.contents,
                                     (const float *)k_cpu.contents,
                                     (size_t)n * m, &ma) < 1e-5,
                      "hw kernel het vs cpu t=%d s=%d ma=%g", ti, si, ma);
            }

            // Symmetric HETERO bit-exact K == K^T
            kd.flags = BM_GP_KERNEL_SYMMETRIC;
            CHECK(bm_gpu_gp_set_split(g_het, 0.5f) == BM_OK, "split 0.5");
            CHECK(bm_gpu_gp_kernel_f32(g_het, &kd, (__bridge void *)xb, NULL,
                                       (__bridge void *)lsb,
                                       (__bridge void *)k_het, NULL, NULL) ==
                      BM_OK,
                  "hw kernel sym het t=%d", ti);
            const float *kh = (const float *)k_het.contents;
            for (uint32_t rr = 0u; rr < n; rr++) {
                for (uint32_t cc = rr + 1u; cc < n; cc++) {
                    CHECK(kh[(size_t)rr * n + cc] == kh[(size_t)cc * n + rr],
                          "sym het exact K==K^T t=%d", ti);
                }
            }

            // Zero-materialization MVM GPU + HETERO (0.01/0.99)
            bm_gp_mvm_desc md = {n, d, r, kd.kernel, 0u};
            CHECK(bm_gpu_gp_kernel_mvm_f32(g_cpu, &md, (__bridge void *)xb,
                                           (__bridge void *)lsb,
                                           (__bridge void *)vb,
                                           (__bridge void *)mv_cpu, NULL,
                                           NULL) == BM_OK,
                  "hw mvm cpu t=%d", ti);
            CHECK(bm_gpu_gp_kernel_mvm_f32(g_gpu, &md, (__bridge void *)xb,
                                           (__bridge void *)lsb,
                                           (__bridge void *)vb,
                                           (__bridge void *)mv_gpu, NULL,
                                           NULL) == BM_OK,
                  "hw mvm gpu t=%d", ti);
            CHECK(rel_l2_f32_f32((const float *)mv_gpu.contents,
                                 (const float *)mv_cpu.contents, (size_t)n * r,
                                 &ma) < 1e-5,
                  "hw mvm gpu vs cpu t=%d ma=%g", ti, ma);
            for (int si = 0; si < 2; si++) {
                CHECK(bm_gpu_gp_set_split(g_het, splits[si]) == BM_OK, "split");
                CHECK(bm_gpu_gp_kernel_mvm_f32(g_het, &md, (__bridge void *)xb,
                                               (__bridge void *)lsb,
                                               (__bridge void *)vb,
                                               (__bridge void *)mv_het, NULL,
                                               NULL) == BM_OK,
                      "hw mvm het t=%d s=%d", ti, si);
                CHECK(rel_l2_f32_f32((const float *)mv_het.contents,
                                     (const float *)mv_cpu.contents,
                                     (size_t)n * r, &ma) < 1e-5,
                      "hw mvm het vs cpu t=%d s=%d ma=%g", ti, si, ma);
            }
        }
        CHECK(bm_gpu_gp_set_split(g_het, 0.0f) == BM_OK, "reset split");
    }

    // 2. Exact GP Fit (both N=130 direct-grad AND N=560 fast-grad!) + Predict + Full Cov
    {
        const uint32_t ns[2] = {130u, 560u};
        for (int ni = 0; ni < 2; ni++) {
            const uint32_t n = ns[ni], d = 20u, nte = 96u;
            id<MTLBuffer> xb = mk_sh(dev, (size_t)n * d * 4u);
            id<MTLBuffer> yb = mk_sh(dev, (size_t)n * 4u);
            id<MTLBuffer> lsb = mk_sh(dev, (size_t)d * 4u);
            id<MTLBuffer> l_c = mk_sh(dev, (size_t)n * n * 4u);
            id<MTLBuffer> l_g = mk_sh(dev, (size_t)n * n * 4u);
            id<MTLBuffer> a_c = mk_sh(dev, (size_t)n * 4u);
            id<MTLBuffer> a_g = mk_sh(dev, (size_t)n * 4u);
            id<MTLBuffer> g_c = mk_sh(dev, (size_t)(2u + d) * 4u);
            id<MTLBuffer> g_g = mk_sh(dev, (size_t)(2u + d) * 4u);
            float *xp = (float *)xb.contents, *yp = (float *)yb.contents;
            float *lsp = (float *)lsb.contents;
            for (uint32_t i = 0u; i < n * d; i++) xp[i] = rng_sym_f(&rng, 1.5);
            for (uint32_t i = 0u; i < n; i++) yp[i] = rng_sym_f(&rng, 1.5);
            for (uint32_t j = 0u; j < d; j++)
                lsp[j] = 0.8f + (float)rng_f01(&rng);

            bm_gp_fit_desc fd = {
                n, d, {BM_GP_KERNEL_MATERN52, 1.3f, 1.0f, 0.3f, 1.0f}, 0u};
            bm_gp_fit_info ic, ig;
            CHECK(bm_gpu_gp_fit_exact_f32(
                      g_cpu, &fd, (__bridge void *)xb, (__bridge void *)yb,
                      (__bridge void *)lsb, (__bridge void *)l_c,
                      (__bridge void *)a_c, (__bridge void *)g_c, NULL, &ic) ==
                      BM_OK,
                  "hw fit cpu n=%u", n);
            CHECK(bm_gpu_gp_fit_exact_f32(
                      g_gpu, &fd, (__bridge void *)xb, (__bridge void *)yb,
                      (__bridge void *)lsb, (__bridge void *)l_g,
                      (__bridge void *)a_g, (__bridge void *)g_g, NULL, &ig) ==
                      BM_OK,
                  "hw fit gpu n=%u", n);
            CHECK(fabs(ig.lml - ic.lml) / (fabs(ic.lml) + 1.0) < 1e-4,
                  "hw fit LML n=%u g=%g c=%g", n, ig.lml, ic.lml);
            double ma = 0.0;
            CHECK(rel_l2_f32_f32((const float *)l_g.contents,
                                 (const float *)l_c.contents, (size_t)n * n,
                                 &ma) < 1e-4,
                  "hw fit L n=%u ma=%g", n, ma);
            CHECK(rel_l2_f32_f32((const float *)a_g.contents,
                                 (const float *)a_c.contents, n, &ma) < 1e-4,
                  "hw fit alpha n=%u ma=%g", n, ma);
            CHECK(rel_l2_f32_f32((const float *)g_g.contents,
                                 (const float *)g_c.contents, 2u + d, &ma) <
                      2e-4,
                  "hw fit grad n=%u ma=%g", n, ma);

            if (ni == 0) {
                id<MTLBuffer> xte = mk_sh(dev, (size_t)nte * d * 4u);
                for (uint32_t i = 0u; i < nte * d; i++)
                    ((float *)xte.contents)[i] = rng_sym_f(&rng, 1.5);
                id<MTLBuffer> m_c = mk_sh(dev, nte * 4u),
                              v_c = mk_sh(dev, nte * 4u),
                              cv_c = mk_sh(dev, (size_t)nte * nte * 4u);
                id<MTLBuffer> m_g = mk_sh(dev, nte * 4u),
                              v_g = mk_sh(dev, nte * 4u),
                              cv_g = mk_sh(dev, (size_t)nte * nte * 4u);
                id<MTLBuffer> m_h = mk_sh(dev, nte * 4u),
                              v_h = mk_sh(dev, nte * 4u);
                bm_gp_predict_desc pd = {n, nte, d, fd.kernel, 0u};
                CHECK(bm_gpu_gp_predict_f32(
                          g_cpu, &pd, (__bridge void *)xb, (__bridge void *)l_c,
                          (__bridge void *)a_c, (__bridge void *)xte,
                          (__bridge void *)lsb, (__bridge void *)m_c,
                          (__bridge void *)v_c, (__bridge void *)cv_c, NULL,
                          NULL) == BM_OK,
                      "hw pred cpu");
                CHECK(bm_gpu_gp_predict_f32(
                          g_gpu, &pd, (__bridge void *)xb, (__bridge void *)l_g,
                          (__bridge void *)a_g, (__bridge void *)xte,
                          (__bridge void *)lsb, (__bridge void *)m_g,
                          (__bridge void *)v_g, (__bridge void *)cv_g, NULL,
                          NULL) == BM_OK,
                      "hw pred gpu");
                CHECK(bm_gpu_gp_predict_f32(
                          g_het, &pd, (__bridge void *)xb, (__bridge void *)l_g,
                          (__bridge void *)a_g, (__bridge void *)xte,
                          (__bridge void *)lsb, (__bridge void *)m_h,
                          (__bridge void *)v_h, NULL, NULL, NULL) == BM_OK,
                      "hw pred het");
                CHECK(rel_l2_f32_f32((const float *)m_g.contents,
                                     (const float *)m_c.contents, nte, &ma) <
                          1e-4,
                      "hw pred mean gpu");
                CHECK(rel_l2_f32_f32((const float *)v_g.contents,
                                     (const float *)v_c.contents, nte, &ma) <
                          1e-4,
                      "hw pred var gpu");
                CHECK(rel_l2_f32_f32((const float *)cv_g.contents,
                                     (const float *)cv_c.contents,
                                     (size_t)nte * nte, &ma) < 1e-4,
                      "hw pred cov gpu");
                CHECK(rel_l2_f32_f32((const float *)m_h.contents,
                                     (const float *)m_c.contents, nte, &ma) <
                          1e-4,
                      "hw pred mean het");
                CHECK(rel_l2_f32_f32((const float *)v_h.contents,
                                     (const float *)v_c.contents, nte, &ma) <
                          1e-4,
                      "hw pred var het");
            }
        }
    }

    // 3. SGPR Fit (multi-tile N=5000, VFE & FITC) + Predict across GPU & HETERO!
    {
        const uint32_t n = 5000u, m = 96u, d = 16u, nte = 128u;
        id<MTLBuffer> xb = mk_sh(dev, (size_t)n * d * 4u);
        id<MTLBuffer> yb = mk_sh(dev, (size_t)n * 4u);
        id<MTLBuffer> zb = mk_sh(dev, (size_t)m * d * 4u);
        id<MTLBuffer> xte = mk_sh(dev, (size_t)nte * d * 4u);
        for (uint32_t i = 0u; i < n * d; i++)
            ((float *)xb.contents)[i] = rng_sym_f(&rng, 1.5);
        for (uint32_t i = 0u; i < n; i++)
            ((float *)yb.contents)[i] = rng_sym_f(&rng, 1.0);
        memcpy(zb.contents, xb.contents, (size_t)m * d * 4u);
        for (uint32_t i = 0u; i < nte * d; i++)
            ((float *)xte.contents)[i] = rng_sym_f(&rng, 1.5);

        for (int meth = 0; meth < 2; meth++) {
            bm_gp_sgpr_desc sd = {
                n,
                m,
                d,
                (bm_gp_sgpr_method)meth,
                {BM_GP_KERNEL_MATERN52, 1.2f, 1.2f, 0.35f, 1.0f},
                1e-5f,
                0u};
            id<MTLBuffer> lm_c = mk_sh(dev, (size_t)m * m * 4u),
                          la_c = mk_sh(dev, (size_t)m * m * 4u),
                          am_c = mk_sh(dev, m * 4u);
            id<MTLBuffer> lm_g = mk_sh(dev, (size_t)m * m * 4u),
                          la_g = mk_sh(dev, (size_t)m * m * 4u),
                          am_g = mk_sh(dev, m * 4u);
            id<MTLBuffer> lm_h = mk_sh(dev, (size_t)m * m * 4u),
                          la_h = mk_sh(dev, (size_t)m * m * 4u),
                          am_h = mk_sh(dev, m * 4u);
            bm_gp_sgpr_info ic, ig, ih;
            CHECK(bm_gpu_gp_sgpr_fit_f32(g_cpu, &sd, (__bridge void *)xb,
                                         (__bridge void *)yb,
                                         (__bridge void *)zb, NULL,
                                         (__bridge void *)lm_c,
                                         (__bridge void *)la_c,
                                         (__bridge void *)am_c, NULL, &ic) ==
                      BM_OK,
                  "hw sgpr cpu meth=%d", meth);
            CHECK(bm_gpu_gp_sgpr_fit_f32(g_gpu, &sd, (__bridge void *)xb,
                                         (__bridge void *)yb,
                                         (__bridge void *)zb, NULL,
                                         (__bridge void *)lm_g,
                                         (__bridge void *)la_g,
                                         (__bridge void *)am_g, NULL, &ig) ==
                      BM_OK,
                  "hw sgpr gpu meth=%d", meth);
            CHECK(bm_gpu_gp_sgpr_fit_f32(g_het, &sd, (__bridge void *)xb,
                                         (__bridge void *)yb,
                                         (__bridge void *)zb, NULL,
                                         (__bridge void *)lm_h,
                                         (__bridge void *)la_h,
                                         (__bridge void *)am_h, NULL, &ih) ==
                      BM_OK,
                  "hw sgpr het meth=%d", meth);
            CHECK(fabs(ig.elbo - ic.elbo) / (fabs(ic.elbo) + 1.0) < 1e-4,
                  "sgpr gpu elbo meth=%d g=%g c=%g", meth, ig.elbo, ic.elbo);
            CHECK(fabs(ih.elbo - ic.elbo) / (fabs(ic.elbo) + 1.0) < 1e-4,
                  "sgpr het elbo meth=%d h=%g c=%g", meth, ih.elbo, ic.elbo);
            double ma = 0.0;
            CHECK(rel_l2_f32_f32((const float *)am_g.contents,
                                 (const float *)am_c.contents, m, &ma) < 1e-4,
                  "sgpr gpu am meth=%d ma=%g", meth, ma);
            CHECK(rel_l2_f32_f32((const float *)am_h.contents,
                                 (const float *)am_c.contents, m, &ma) < 1e-4,
                  "sgpr het am meth=%d ma=%g", meth, ma);

            // SGPR predict GPU & HETERO
            bm_gp_sgpr_predict_desc spd = {m, nte, d, sd.kernel, 0u};
            id<MTLBuffer> mc = mk_sh(dev, nte * 4u), vc = mk_sh(dev, nte * 4u);
            id<MTLBuffer> mg = mk_sh(dev, nte * 4u), vg = mk_sh(dev, nte * 4u);
            id<MTLBuffer> mh = mk_sh(dev, nte * 4u), vh = mk_sh(dev, nte * 4u);
            CHECK(bm_gpu_gp_sgpr_predict_f32(g_cpu, &spd, (__bridge void *)zb,
                                             (__bridge void *)lm_c,
                                             (__bridge void *)la_c,
                                             (__bridge void *)am_c,
                                             (__bridge void *)xte, NULL,
                                             (__bridge void *)mc,
                                             (__bridge void *)vc, NULL,
                                             NULL) == BM_OK,
                  "sgpr pred cpu");
            CHECK(bm_gpu_gp_sgpr_predict_f32(g_gpu, &spd, (__bridge void *)zb,
                                             (__bridge void *)lm_g,
                                             (__bridge void *)la_g,
                                             (__bridge void *)am_g,
                                             (__bridge void *)xte, NULL,
                                             (__bridge void *)mg,
                                             (__bridge void *)vg, NULL,
                                             NULL) == BM_OK,
                  "sgpr pred gpu");
            CHECK(bm_gpu_gp_sgpr_predict_f32(g_het, &spd, (__bridge void *)zb,
                                             (__bridge void *)lm_h,
                                             (__bridge void *)la_h,
                                             (__bridge void *)am_h,
                                             (__bridge void *)xte, NULL,
                                             (__bridge void *)mh,
                                             (__bridge void *)vh, NULL,
                                             NULL) == BM_OK,
                  "sgpr pred het");
            CHECK(rel_l2_f32_f32((const float *)mg.contents,
                                 (const float *)mc.contents, nte, &ma) < 1e-4,
                  "sgpr pred mean gpu");
            CHECK(rel_l2_f32_f32((const float *)vg.contents,
                                 (const float *)vc.contents, nte, &ma) < 1e-4,
                  "sgpr pred var gpu");
            CHECK(rel_l2_f32_f32((const float *)mh.contents,
                                 (const float *)mc.contents, nte, &ma) < 1e-4,
                  "sgpr pred mean het");
            CHECK(rel_l2_f32_f32((const float *)vh.contents,
                                 (const float *)vc.contents, nte, &ma) < 1e-4,
                  "sgpr pred var het");
        }
    }

    // 4. Single-CB Indirect-Dispatch PCG: early convergence + strict breakdown (2u vs 1u)!
    {
        const uint32_t n = 256u, d = 24u, r = 8u;
        id<MTLBuffer> xb = mk_sh(dev, (size_t)n * d * 4u);
        id<MTLBuffer> bb = mk_sh(dev, (size_t)n * r * 4u);
        id<MTLBuffer> vc = mk_sh(dev, (size_t)n * r * 4u);
        id<MTLBuffer> vg = mk_sh(dev, (size_t)n * r * 4u);
        for (uint32_t i = 0u; i < n * d; i++)
            ((float *)xb.contents)[i] = rng_sym_f(&rng, 1.5);
        for (uint32_t i = 0u; i < n * r; i++)
            ((float *)bb.contents)[i] = rng_sym_f(&rng, 1.0);
        bm_gp_cg_desc cgd = {
            n, d, r, {BM_GP_KERNEL_MATERN52, 1.2f, 1.2f, 0.3f, 1.0f}, 32u, 64u,
            1e-5f, 0u};
        bm_gp_cg_info ic, ig;
        CHECK(bm_gpu_gp_cg_solve_f32(g_cpu, &cgd, (__bridge void *)xb, NULL,
                                     (__bridge void *)bb, (__bridge void *)vc,
                                     NULL, &ic) == BM_OK,
              "hw cg cpu");
        CHECK(bm_gpu_gp_cg_solve_f32(g_gpu, &cgd, (__bridge void *)xb, NULL,
                                     (__bridge void *)bb, (__bridge void *)vg,
                                     NULL, &ig) == BM_OK,
              "hw cg gpu");
        CHECK(ig.converged == 1 && ig.iters_done < 64u && ig.rel_residual < 1e-5,
              "hw cg early exit conv=%d it=%u rel=%g", ig.converged,
              ig.iters_done, ig.rel_residual);
        double ma = 0.0;
        CHECK(rel_l2_f32_f32((const float *)vg.contents,
                             (const float *)vc.contents, (size_t)n * r, &ma) <
                  1e-4,
              "hw cg gpu vs cpu ma=%g", ma);

        // Strict GPU breakdown: duplicate points + noise_std == 0 + nullspace RHS
        id<MTLBuffer> xbd = mk_sh(dev, 8u * 4u * 4u);
        id<MTLBuffer> bbd = mk_sh(dev, 8u * 4u);
        id<MTLBuffer> vbd = mk_sh(dev, 8u * 4u);
        id<MTLBuffer> sbd = mk_sh(dev, 16u);
        for (uint32_t i = 0u; i < 32u; i++)
            ((float *)xbd.contents)[i] = rng_sym_f(&rng, 1.0);
        memcpy((float *)xbd.contents + 4, xbd.contents, 16u);
        memset(bbd.contents, 0, 32u);
        ((float *)bbd.contents)[0] = 1.0f;
        ((float *)bbd.contents)[1] = -1.0f;
        bm_gp_cg_desc bdd = {
            8u, 4u, 1u, {BM_GP_KERNEL_RBF, 1.0f, 1.0f, 0.0f, 1.0f}, 0u, 16u,
            1e-5f, 0u};
        bm_gp_cg_info bdi;
        CHECK(bm_gpu_gp_cg_solve_f32(g_gpu, &bdd, (__bridge void *)xbd, NULL,
                                     (__bridge void *)bbd, (__bridge void *)vbd,
                                     NULL, &bdi) == BM_ERR_RANGE,
              "hw cg breakdown returns BM_ERR_RANGE");
        CHECK(bdi.converged == 0, "hw cg breakdown converged == 0");

        // Also check distinct summary_out[3] codes via _encode (2.0f vs 1.0f)!
        id<MTLCommandBuffer> cb1 = [q commandBuffer];
        CHECK(bm_gpu_gp_cg_solve_f32_encode(
                  g_gpu, (__bridge void *)cb1, &bdd, (__bridge void *)xbd, 0u,
                  NULL, 0u, (__bridge void *)bbd, 0u, (__bridge void *)vbd, 0u,
                  (__bridge void *)sbd, 0u, NULL) == BM_OK,
              "encode cg breakdown");
        [cb1 commit];
        [cb1 waitUntilCompleted];
        const float *sf = (const float *)sbd.contents;
        CHECK(sf[2] == 0.0f && sf[3] == 2.0f,
              "cg breakdown summary[2]=%g [3]=%g", sf[2], sf[3]);

        // NaN RHS -> summary_out[3] == 1.0f
        ((float *)bbd.contents)[2] = NAN;
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        CHECK(bm_gpu_gp_cg_solve_f32_encode(
                  g_gpu, (__bridge void *)cb2, &bdd, (__bridge void *)xbd, 0u,
                  NULL, 0u, (__bridge void *)bbd, 0u, (__bridge void *)vbd, 0u,
                  (__bridge void *)sbd, 0u, NULL) == BM_OK,
              "encode cg nan");
        [cb2 commit];
        [cb2 waitUntilCompleted];
        CHECK(sf[3] == 1.0f, "cg nan summary[3]=%g", sf[3]);
    }

    // 5. Batched Acquisition (LogEI + qEI q=8) GPU & HETERO parity!
    {
        const uint32_t nc = 4096u, q_b = 8u;
        id<MTLBuffer> mb = mk_sh(dev, (size_t)nc * q_b * 4u);
        id<MTLBuffer> cb_cov = mk_sh(dev, (size_t)nc * q_b * q_b * 4u);
        id<MTLBuffer> ac = mk_sh(dev, (size_t)nc * 4u);
        id<MTLBuffer> ag = mk_sh(dev, (size_t)nc * 4u);
        id<MTLBuffer> ah = mk_sh(dev, (size_t)nc * 4u);
        id<MTLBuffer> bic = mk_sh(dev, 4u), big = mk_sh(dev, 4u),
                      bih = mk_sh(dev, 4u);
        float *mp = (float *)mb.contents, *cp = (float *)cb_cov.contents;
        for (uint32_t i = 0u; i < nc; i++) {
            float a_tmp[8 * 8];
            for (uint32_t r = 0u; r < q_b; r++) {
                mp[(size_t)i * q_b + r] = rng_sym_f(&rng, 2.0);
                for (uint32_t c = 0u; c < q_b; c++) {
                    a_tmp[r * q_b + c] = rng_sym_f(&rng, 0.3);
                }
            }
            for (uint32_t r = 0u; r < q_b; r++) {
                for (uint32_t c = 0u; c < q_b; c++) {
                    float s = (r == c) ? 0.25f : 0.0f;
                    for (uint32_t k = 0u; k < q_b; k++) {
                        s += a_tmp[r * q_b + k] * a_tmp[c * q_b + k];
                    }
                    cp[(size_t)i * q_b * q_b + r * q_b + c] = s;
                }
            }
        }
        bm_gp_acq_desc qd = {
            nc, q_b, BM_GP_ACQ_QEI, 1.0f, 0.05f, 2.0f, 64u, 128ull, 0u};
        bm_gp_acq_info ic, ig, ih;
        CHECK(bm_gpu_gp_acq_f32(g_cpu, &qd, (__bridge void *)mb,
                                (__bridge void *)cb_cov, (__bridge void *)ac,
                                (__bridge void *)bic, NULL, &ic) == BM_OK,
              "hw qei cpu");
        CHECK(bm_gpu_gp_acq_f32(g_gpu, &qd, (__bridge void *)mb,
                                (__bridge void *)cb_cov, (__bridge void *)ag,
                                (__bridge void *)big, NULL, &ig) == BM_OK,
              "hw qei gpu");
        CHECK(bm_gpu_gp_acq_f32(g_het, &qd, (__bridge void *)mb,
                                (__bridge void *)cb_cov, (__bridge void *)ah,
                                (__bridge void *)bih, NULL, &ih) == BM_OK,
              "hw qei het");
        double ma = 0.0;
        CHECK(rel_l2_f32_f32((const float *)ag.contents,
                             (const float *)ac.contents, nc, &ma) < 1e-5,
              "hw qei gpu vs cpu ma=%g", ma);
        CHECK(rel_l2_f32_f32((const float *)ah.contents,
                             (const float *)ac.contents, nc, &ma) < 1e-5,
              "hw qei het vs cpu ma=%g", ma);
        CHECK(*(uint32_t *)big.contents == *(uint32_t *)bic.contents &&
                  *(uint32_t *)bih.contents == *(uint32_t *)bic.contents,
              "hw qei exact argmax match c=%u g=%u h=%u",
              *(uint32_t *)bic.contents, *(uint32_t *)big.contents,
              *(uint32_t *)bih.contents);
    }

    bm_gpu_gp_free(g_gpu);
    bm_gpu_gp_free(g_het);
    bm_gpu_gp_free(g_cpu);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_gp *g_auto = NULL, *g_gpu = NULL, *g_cpu = NULL, *g_het = NULL;
    CHECK(bm_gpu_gp_create((__bridge void *)dev, (__bridge void *)q, BM_GP_AUTO,
                           &g_auto, msg, sizeof msg) == BM_OK,
          "create auto");
    CHECK(bm_gpu_gp_create((__bridge void *)dev, (__bridge void *)q, BM_GP_GPU,
                           &g_gpu, msg, sizeof msg) == BM_OK,
          "create gpu");
    CHECK(bm_gpu_gp_create((__bridge void *)dev, (__bridge void *)q, BM_GP_CPU,
                           &g_cpu, msg, sizeof msg) == BM_OK,
          "create cpu");
    CHECK(bm_gpu_gp_create((__bridge void *)dev, (__bridge void *)q,
                           BM_GP_HETERO, &g_het, msg, sizeof msg) == BM_OK,
          "create het");

    // Test minimal 1-item edge shape (n=1, m=1, d=1, r=1, n_cand=1) AND normal shape!
    const uint32_t sizes[2] = {1u, 33u};
    for (int si = 0; si < 2; si++) {
        const uint32_t n = sizes[si], d = (si == 0 ? 1u : 8u);
        float x_h[33 * 8], y_h[33], ls_h[8], v_h[33];
        for (uint32_t i = 0u; i < n * d; i++) x_h[i] = 0.2f * (float)(i + 1u);
        for (uint32_t i = 0u; i < n; i++) {
            y_h[i] = 0.5f + 0.1f * (float)i;
            v_h[i] = 1.0f;
        }
        for (uint32_t j = 0u; j < d; j++) ls_h[j] = 1.1f;

        id<MTLBuffer> x_sh = mk_sh(dev, (size_t)n * d * 4u);
        id<MTLBuffer> y_sh = mk_sh(dev, (size_t)n * 4u);
        id<MTLBuffer> ls_sh = mk_sh(dev, (size_t)d * 4u);
        id<MTLBuffer> v_sh = mk_sh(dev, (size_t)n * 4u);
        id<MTLBuffer> k_sh = mk_sh(dev, (size_t)n * n * 4u);
        id<MTLBuffer> o_sh = mk_sh(dev, (size_t)n * 4u);
        id<MTLBuffer> g_sh = mk_sh(dev, (size_t)(2u + d) * 4u);
        memcpy(x_sh.contents, x_h, (size_t)n * d * 4u);
        memcpy(y_sh.contents, y_h, (size_t)n * 4u);
        memcpy(ls_sh.contents, ls_h, (size_t)d * 4u);
        memcpy(v_sh.contents, v_h, (size_t)n * 4u);

        id<MTLBuffer> x_pr = mk_priv_from(dev, q, x_h, (size_t)n * d * 4u);
        id<MTLBuffer> y_pr = mk_priv_from(dev, q, y_h, (size_t)n * 4u);
        id<MTLBuffer> ls_pr = mk_priv_from(dev, q, ls_h, (size_t)d * 4u);
        id<MTLBuffer> v_pr = mk_priv_from(dev, q, v_h, (size_t)n * 4u);
        id<MTLBuffer> k_pr = mk_priv_from(dev, q, NULL, (size_t)n * n * 4u);
        id<MTLBuffer> k2_pr = mk_priv_from(dev, q, NULL, (size_t)n * n * 4u);
        id<MTLBuffer> o_pr = mk_priv_from(dev, q, NULL, (size_t)n * 4u);
        id<MTLBuffer> o2_pr = mk_priv_from(dev, q, NULL, (size_t)n * 4u);
        id<MTLBuffer> g_pr = mk_priv_from(dev, q, NULL, (size_t)(2u + d) * 4u);

        bm_gp_kernel_params kp = {BM_GP_KERNEL_MATERN52, 1.2f, 1.0f, 0.3f, 1.0f};

        // (A) Every active slot private ONE AT A TIME rejected under CPU & HETERO across all 8 APIs!
        bm_gp_kernel_desc kd = {n, n, d, kp, 0u};
        bm_gp_mvm_desc md_r = {n, d, 1u, kp, 0u};
        bm_gp_fit_desc fd_r = {n, d, kp, 0u};
        bm_gp_predict_desc pd_r = {n, n, d, kp, 0u};
        bm_gp_sgpr_desc sd_r = {n, n, d, BM_GP_SGPR_VFE, kp, 1e-5f, 0u};
        bm_gp_sgpr_predict_desc spd_r = {n, n, d, kp, 0u};
        bm_gp_cg_desc cgd_r = {n, d, 1u, kp, 0u, 10u, 1e-4f, 0u};
        bm_gp_acq_desc ad_r = {
            n, 1u, BM_GP_ACQ_LOG_EI, 0.5f, 0.0f, 2.0f, 0u, 1ull, 0u};
        bm_gpu_gp *rej[2] = {g_cpu, g_het};
        for (int ri = 0; ri < 2; ri++) {
            // 1. kernel_f32: x, y, ls, k_out
            CHECK(bm_gpu_gp_kernel_f32(rej[ri], &kd, (__bridge void *)x_pr,
                                       (__bridge void *)x_sh,
                                       (__bridge void *)ls_sh,
                                       (__bridge void *)k_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv kernel x rejected");
            CHECK(bm_gpu_gp_kernel_f32(rej[ri], &kd, (__bridge void *)x_sh,
                                       (__bridge void *)x_pr,
                                       (__bridge void *)ls_sh,
                                       (__bridge void *)k_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv kernel y rejected");
            CHECK(bm_gpu_gp_kernel_f32(rej[ri], &kd, (__bridge void *)x_sh,
                                       (__bridge void *)x_sh,
                                       (__bridge void *)ls_pr,
                                       (__bridge void *)k_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv kernel ls rejected");
            CHECK(bm_gpu_gp_kernel_f32(rej[ri], &kd, (__bridge void *)x_sh,
                                       (__bridge void *)x_sh,
                                       (__bridge void *)ls_sh,
                                       (__bridge void *)k_pr, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv kernel k_out rejected");
            // 2. kernel_mvm_f32: x, ls, v, out
            CHECK(bm_gpu_gp_kernel_mvm_f32(rej[ri], &md_r,
                                           (__bridge void *)x_pr,
                                           (__bridge void *)ls_sh,
                                           (__bridge void *)v_sh,
                                           (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv mvm x rejected");
            CHECK(bm_gpu_gp_kernel_mvm_f32(rej[ri], &md_r,
                                           (__bridge void *)x_sh,
                                           (__bridge void *)ls_pr,
                                           (__bridge void *)v_sh,
                                           (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv mvm ls rejected");
            CHECK(bm_gpu_gp_kernel_mvm_f32(rej[ri], &md_r,
                                           (__bridge void *)x_sh,
                                           (__bridge void *)ls_sh,
                                           (__bridge void *)v_pr,
                                           (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv mvm v rejected");
            CHECK(bm_gpu_gp_kernel_mvm_f32(rej[ri], &md_r,
                                           (__bridge void *)x_sh,
                                           (__bridge void *)ls_sh,
                                           (__bridge void *)v_sh,
                                           (__bridge void *)o_pr, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv mvm out rejected");
            // 3. fit_exact_f32: x, y, ls, L, alpha, grad
            CHECK(bm_gpu_gp_fit_exact_f32(rej[ri], &fd_r,
                                          (__bridge void *)x_pr,
                                          (__bridge void *)y_sh,
                                          (__bridge void *)ls_sh,
                                          (__bridge void *)k_sh,
                                          (__bridge void *)o_sh,
                                          (__bridge void *)g_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv fit x rejected");
            CHECK(bm_gpu_gp_fit_exact_f32(rej[ri], &fd_r,
                                          (__bridge void *)x_sh,
                                          (__bridge void *)y_pr,
                                          (__bridge void *)ls_sh,
                                          (__bridge void *)k_sh,
                                          (__bridge void *)o_sh,
                                          (__bridge void *)g_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv fit y rejected");
            CHECK(bm_gpu_gp_fit_exact_f32(rej[ri], &fd_r,
                                          (__bridge void *)x_sh,
                                          (__bridge void *)y_sh,
                                          (__bridge void *)ls_pr,
                                          (__bridge void *)k_sh,
                                          (__bridge void *)o_sh,
                                          (__bridge void *)g_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv fit ls rejected");
            CHECK(bm_gpu_gp_fit_exact_f32(rej[ri], &fd_r,
                                          (__bridge void *)x_sh,
                                          (__bridge void *)y_sh,
                                          (__bridge void *)ls_sh,
                                          (__bridge void *)k_pr,
                                          (__bridge void *)o_sh,
                                          (__bridge void *)g_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv fit L rejected");
            CHECK(bm_gpu_gp_fit_exact_f32(rej[ri], &fd_r,
                                          (__bridge void *)x_sh,
                                          (__bridge void *)y_sh,
                                          (__bridge void *)ls_sh,
                                          (__bridge void *)k_sh,
                                          (__bridge void *)o_pr,
                                          (__bridge void *)g_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv fit alpha rejected");
            CHECK(bm_gpu_gp_fit_exact_f32(rej[ri], &fd_r,
                                          (__bridge void *)x_sh,
                                          (__bridge void *)y_sh,
                                          (__bridge void *)ls_sh,
                                          (__bridge void *)k_sh,
                                          (__bridge void *)o_sh,
                                          (__bridge void *)g_pr, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv fit grad rejected");
            // 4. predict_f32: x_tr, L, alpha, x_te, ls, mu, var, cov
            CHECK(bm_gpu_gp_predict_f32(rej[ri], &pd_r, (__bridge void *)x_pr,
                                        (__bridge void *)k_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)x_sh,
                                        (__bridge void *)ls_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)v_sh,
                                        (__bridge void *)k_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv predict x_tr rejected");
            CHECK(bm_gpu_gp_predict_f32(rej[ri], &pd_r, (__bridge void *)x_sh,
                                        (__bridge void *)k_pr,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)x_sh,
                                        (__bridge void *)ls_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)v_sh, NULL, NULL,
                                        NULL) == BM_ERR_ARG,
                  "priv predict L rejected");
            CHECK(bm_gpu_gp_predict_f32(rej[ri], &pd_r, (__bridge void *)x_sh,
                                        (__bridge void *)k_sh,
                                        (__bridge void *)o_pr,
                                        (__bridge void *)x_sh,
                                        (__bridge void *)ls_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)v_sh, NULL, NULL,
                                        NULL) == BM_ERR_ARG,
                  "priv predict alpha rejected");
            CHECK(bm_gpu_gp_predict_f32(rej[ri], &pd_r, (__bridge void *)x_sh,
                                        (__bridge void *)k_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)x_pr,
                                        (__bridge void *)ls_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)v_sh, NULL, NULL,
                                        NULL) == BM_ERR_ARG,
                  "priv predict x_te rejected");
            CHECK(bm_gpu_gp_predict_f32(rej[ri], &pd_r, (__bridge void *)x_sh,
                                        (__bridge void *)k_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)x_sh,
                                        (__bridge void *)ls_pr,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)v_sh, NULL, NULL,
                                        NULL) == BM_ERR_ARG,
                  "priv predict ls rejected");
            CHECK(bm_gpu_gp_predict_f32(rej[ri], &pd_r, (__bridge void *)x_sh,
                                        (__bridge void *)k_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)x_sh,
                                        (__bridge void *)ls_sh,
                                        (__bridge void *)o_pr,
                                        (__bridge void *)v_sh, NULL, NULL,
                                        NULL) == BM_ERR_ARG,
                  "priv predict mu rejected");
            CHECK(bm_gpu_gp_predict_f32(rej[ri], &pd_r, (__bridge void *)x_sh,
                                        (__bridge void *)k_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)x_sh,
                                        (__bridge void *)ls_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)v_pr, NULL, NULL,
                                        NULL) == BM_ERR_ARG,
                  "priv predict var rejected");
            CHECK(bm_gpu_gp_predict_f32(rej[ri], &pd_r, (__bridge void *)x_sh,
                                        (__bridge void *)k_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)x_sh,
                                        (__bridge void *)ls_sh,
                                        (__bridge void *)o_sh,
                                        (__bridge void *)v_sh,
                                        (__bridge void *)k_pr, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv predict cov rejected");
            // 5. sgpr_fit_f32: x, y, z, ls, Lm, La, w
            CHECK(bm_gpu_gp_sgpr_fit_f32(rej[ri], &sd_r, (__bridge void *)x_pr,
                                         (__bridge void *)y_sh,
                                         (__bridge void *)x_sh,
                                         (__bridge void *)ls_sh,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv sgpr_fit x rejected");
            CHECK(bm_gpu_gp_sgpr_fit_f32(rej[ri], &sd_r, (__bridge void *)x_sh,
                                         (__bridge void *)y_pr,
                                         (__bridge void *)x_sh,
                                         (__bridge void *)ls_sh,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv sgpr_fit y rejected");
            CHECK(bm_gpu_gp_sgpr_fit_f32(rej[ri], &sd_r, (__bridge void *)x_sh,
                                         (__bridge void *)y_sh,
                                         (__bridge void *)x_pr,
                                         (__bridge void *)ls_sh,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv sgpr_fit z rejected");
            CHECK(bm_gpu_gp_sgpr_fit_f32(rej[ri], &sd_r, (__bridge void *)x_sh,
                                         (__bridge void *)y_sh,
                                         (__bridge void *)x_sh,
                                         (__bridge void *)ls_pr,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv sgpr_fit ls rejected");
            CHECK(bm_gpu_gp_sgpr_fit_f32(rej[ri], &sd_r, (__bridge void *)x_sh,
                                         (__bridge void *)y_sh,
                                         (__bridge void *)x_sh,
                                         (__bridge void *)ls_sh,
                                         (__bridge void *)k_pr,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv sgpr_fit Lm rejected");
            CHECK(bm_gpu_gp_sgpr_fit_f32(rej[ri], &sd_r, (__bridge void *)x_sh,
                                         (__bridge void *)y_sh,
                                         (__bridge void *)x_sh,
                                         (__bridge void *)ls_sh,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)k_pr,
                                         (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv sgpr_fit La rejected");
            CHECK(bm_gpu_gp_sgpr_fit_f32(rej[ri], &sd_r, (__bridge void *)x_sh,
                                         (__bridge void *)y_sh,
                                         (__bridge void *)x_sh,
                                         (__bridge void *)ls_sh,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)k_sh,
                                         (__bridge void *)o_pr, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv sgpr_fit w rejected");
            // 6. sgpr_predict_f32: z, Lm, La, w, x_te, ls, mu, var
            CHECK(bm_gpu_gp_sgpr_predict_f32(
                      rej[ri], &spd_r, (__bridge void *)x_pr,
                      (__bridge void *)k_sh, (__bridge void *)k_sh,
                      (__bridge void *)o_sh, (__bridge void *)x_sh,
                      (__bridge void *)ls_sh, (__bridge void *)o_sh,
                      (__bridge void *)v_sh, NULL, NULL) == BM_ERR_ARG,
                  "priv sgpr_pred z rejected");
            CHECK(bm_gpu_gp_sgpr_predict_f32(
                      rej[ri], &spd_r, (__bridge void *)x_sh,
                      (__bridge void *)k_pr, (__bridge void *)k_sh,
                      (__bridge void *)o_sh, (__bridge void *)x_sh,
                      (__bridge void *)ls_sh, (__bridge void *)o_sh,
                      (__bridge void *)v_sh, NULL, NULL) == BM_ERR_ARG,
                  "priv sgpr_pred Lm rejected");
            CHECK(bm_gpu_gp_sgpr_predict_f32(
                      rej[ri], &spd_r, (__bridge void *)x_sh,
                      (__bridge void *)k_sh, (__bridge void *)k_pr,
                      (__bridge void *)o_sh, (__bridge void *)x_sh,
                      (__bridge void *)ls_sh, (__bridge void *)o_sh,
                      (__bridge void *)v_sh, NULL, NULL) == BM_ERR_ARG,
                  "priv sgpr_pred La rejected");
            CHECK(bm_gpu_gp_sgpr_predict_f32(
                      rej[ri], &spd_r, (__bridge void *)x_sh,
                      (__bridge void *)k_sh, (__bridge void *)k_sh,
                      (__bridge void *)o_pr, (__bridge void *)x_sh,
                      (__bridge void *)ls_sh, (__bridge void *)o_sh,
                      (__bridge void *)v_sh, NULL, NULL) == BM_ERR_ARG,
                  "priv sgpr_pred w rejected");
            CHECK(bm_gpu_gp_sgpr_predict_f32(
                      rej[ri], &spd_r, (__bridge void *)x_sh,
                      (__bridge void *)k_sh, (__bridge void *)k_sh,
                      (__bridge void *)o_sh, (__bridge void *)x_pr,
                      (__bridge void *)ls_sh, (__bridge void *)o_sh,
                      (__bridge void *)v_sh, NULL, NULL) == BM_ERR_ARG,
                  "priv sgpr_pred x_te rejected");
            CHECK(bm_gpu_gp_sgpr_predict_f32(
                      rej[ri], &spd_r, (__bridge void *)x_sh,
                      (__bridge void *)k_sh, (__bridge void *)k_sh,
                      (__bridge void *)o_sh, (__bridge void *)x_sh,
                      (__bridge void *)ls_pr, (__bridge void *)o_sh,
                      (__bridge void *)v_sh, NULL, NULL) == BM_ERR_ARG,
                  "priv sgpr_pred ls rejected");
            CHECK(bm_gpu_gp_sgpr_predict_f32(
                      rej[ri], &spd_r, (__bridge void *)x_sh,
                      (__bridge void *)k_sh, (__bridge void *)k_sh,
                      (__bridge void *)o_sh, (__bridge void *)x_sh,
                      (__bridge void *)ls_sh, (__bridge void *)o_pr,
                      (__bridge void *)v_sh, NULL, NULL) == BM_ERR_ARG,
                  "priv sgpr_pred mu rejected");
            CHECK(bm_gpu_gp_sgpr_predict_f32(
                      rej[ri], &spd_r, (__bridge void *)x_sh,
                      (__bridge void *)k_sh, (__bridge void *)k_sh,
                      (__bridge void *)o_sh, (__bridge void *)x_sh,
                      (__bridge void *)ls_sh, (__bridge void *)o_sh,
                      (__bridge void *)v_pr, NULL, NULL) == BM_ERR_ARG,
                  "priv sgpr_pred var rejected");
            // 7. cg_solve_f32: x, ls, rhs, sol
            CHECK(bm_gpu_gp_cg_solve_f32(rej[ri], &cgd_r, (__bridge void *)x_pr,
                                         (__bridge void *)ls_sh,
                                         (__bridge void *)y_sh,
                                         (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv cg x rejected");
            CHECK(bm_gpu_gp_cg_solve_f32(rej[ri], &cgd_r, (__bridge void *)x_sh,
                                         (__bridge void *)ls_pr,
                                         (__bridge void *)y_sh,
                                         (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv cg ls rejected");
            CHECK(bm_gpu_gp_cg_solve_f32(rej[ri], &cgd_r, (__bridge void *)x_sh,
                                         (__bridge void *)ls_sh,
                                         (__bridge void *)y_pr,
                                         (__bridge void *)o_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv cg rhs rejected");
            CHECK(bm_gpu_gp_cg_solve_f32(rej[ri], &cgd_r, (__bridge void *)x_sh,
                                         (__bridge void *)ls_sh,
                                         (__bridge void *)y_sh,
                                         (__bridge void *)o_pr, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv cg sol rejected");
            // 8. acq_f32: mu, var_or_chol, score, argmax
            CHECK(bm_gpu_gp_acq_f32(rej[ri], &ad_r, (__bridge void *)o_pr,
                                    (__bridge void *)v_sh,
                                    (__bridge void *)o_sh,
                                    (__bridge void *)g_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv acq mu rejected");
            CHECK(bm_gpu_gp_acq_f32(rej[ri], &ad_r, (__bridge void *)o_sh,
                                    (__bridge void *)v_pr,
                                    (__bridge void *)o_sh,
                                    (__bridge void *)g_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv acq var rejected");
            CHECK(bm_gpu_gp_acq_f32(rej[ri], &ad_r, (__bridge void *)o_sh,
                                    (__bridge void *)v_sh,
                                    (__bridge void *)o_pr,
                                    (__bridge void *)g_sh, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv acq score rejected");
            CHECK(bm_gpu_gp_acq_f32(rej[ri], &ad_r, (__bridge void *)o_sh,
                                    (__bridge void *)v_sh,
                                    (__bridge void *)o_sh,
                                    (__bridge void *)g_pr, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv acq argmax rejected");
        }

        // (B) ALL slots private simultaneously succeed under BOTH BM_GP_GPU & BM_GP_AUTO!
        bm_gpu_gp *acc[2] = {g_gpu, g_auto};
        for (int ai = 0; ai < 2; ai++) {
            bm_gp_kernel_desc kds = {n, n, d, kp, BM_GP_KERNEL_SYMMETRIC};
            CHECK(bm_gpu_gp_kernel_f32(acc[ai], &kds, (__bridge void *)x_pr,
                                       NULL, (__bridge void *)ls_pr,
                                       (__bridge void *)k_pr, NULL, NULL) ==
                      BM_OK,
                  "all-priv kernel n=%u mode=%d", n, ai);

            bm_gp_mvm_desc md = {n, d, 1u, kp, 0u};
            CHECK(bm_gpu_gp_kernel_mvm_f32(acc[ai], &md, (__bridge void *)x_pr,
                                           (__bridge void *)ls_pr,
                                           (__bridge void *)v_pr,
                                           (__bridge void *)o_pr, NULL, NULL) ==
                      BM_OK,
                  "all-priv mvm n=%u mode=%d", n, ai);

            bm_gp_fit_desc fd = {n, d, kp, 0u};
            CHECK(bm_gpu_gp_fit_exact_f32(
                      acc[ai], &fd, (__bridge void *)x_pr,
                      (__bridge void *)y_pr, (__bridge void *)ls_pr,
                      (__bridge void *)k_pr, (__bridge void *)o_pr,
                      (__bridge void *)g_pr, NULL, NULL) == BM_OK,
                  "all-priv fit n=%u mode=%d", n, ai);

            bm_gp_predict_desc pd = {n, n, d, kp, 0u};
            CHECK(bm_gpu_gp_predict_f32(
                      acc[ai], &pd, (__bridge void *)x_pr,
                      (__bridge void *)k_pr, (__bridge void *)o_pr,
                      (__bridge void *)x_pr, (__bridge void *)ls_pr,
                      (__bridge void *)o2_pr, (__bridge void *)v_pr, NULL, NULL,
                      NULL) == BM_OK,
                  "all-priv predict n=%u mode=%d", n, ai);

            bm_gp_sgpr_desc sd = {n, n, d, BM_GP_SGPR_VFE, kp, 1e-5f, 0u};
            CHECK(bm_gpu_gp_sgpr_fit_f32(
                      acc[ai], &sd, (__bridge void *)x_pr,
                      (__bridge void *)y_pr, (__bridge void *)x_pr,
                      (__bridge void *)ls_pr, (__bridge void *)k_pr,
                      (__bridge void *)k2_pr, (__bridge void *)o_pr, NULL,
                      NULL) == BM_OK,
                  "all-priv sgpr_fit n=%u mode=%d", n, ai);

            bm_gp_sgpr_predict_desc spd = {n, n, d, kp, 0u};
            CHECK(bm_gpu_gp_sgpr_predict_f32(
                      acc[ai], &spd, (__bridge void *)x_pr,
                      (__bridge void *)k_pr, (__bridge void *)k2_pr,
                      (__bridge void *)o_pr, (__bridge void *)x_pr,
                      (__bridge void *)ls_pr, (__bridge void *)o2_pr,
                      (__bridge void *)v_pr, NULL, NULL) == BM_OK,
                  "all-priv sgpr_predict n=%u mode=%d", n, ai);

            bm_gp_cg_desc cgd = {n, d, 1u, kp, (n > 1u ? 4u : 0u), 20u, 1e-4f,
                                 0u};
            CHECK(bm_gpu_gp_cg_solve_f32(acc[ai], &cgd, (__bridge void *)x_pr,
                                         (__bridge void *)ls_pr,
                                         (__bridge void *)y_pr,
                                         (__bridge void *)o_pr, NULL, NULL) ==
                      BM_OK,
                  "all-priv cg n=%u mode=%d", n, ai);

            bm_gp_acq_desc ad = {
                n, 1u, BM_GP_ACQ_LOG_EI, 0.5f, 0.0f, 2.0f, 0u, 1ull, 0u};
            CHECK(bm_gpu_gp_acq_f32(acc[ai], &ad, (__bridge void *)o2_pr,
                                    (__bridge void *)v_pr,
                                    (__bridge void *)o_pr, NULL, NULL, NULL) ==
                      BM_OK,
                  "all-priv acq n=%u mode=%d", n, ai);

            // Sanity-check readback of minimal n=1 kernel value == sf^2 + sn^2
            if (n == 1u && ai == 0) {
                float got = 0.0f;
                CHECK(bm_gpu_gp_kernel_f32(g_gpu, &kds, (__bridge void *)x_pr,
                                           NULL, (__bridge void *)ls_pr,
                                           (__bridge void *)k_pr, NULL,
                                           NULL) == BM_OK,
                      "n=1 priv kernel");
                read_priv(dev, q, k_pr, &got, 4u);
                CHECK(fabsf(got - (1.44f + 0.09f)) < 1e-5f,
                      "n=1 priv kernel val=%g", got);
            }
        }
    }

    bm_gpu_gp_free(g_auto);
    bm_gpu_gp_free(g_gpu);
    bm_gpu_gp_free(g_cpu);
    bm_gpu_gp_free(g_het);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_gp *eng = NULL;
    CHECK(bm_gpu_gp_create((__bridge void *)dev, (__bridge void *)q, BM_GP_GPU,
                           &eng, msg, sizeof msg) == BM_OK,
          "create gpu for encode");

    uint64_t rng = 0x128200ull;
    const size_t off4 = 4u;
    const uint32_t n = 24u, m = 12u, d = 6u, nte = 16u, r = 4u;

    id<MTLBuffer> xb = mk_sh(dev, off4 + (size_t)n * d * 4u + 16u);
    id<MTLBuffer> yb = mk_sh(dev, off4 + (size_t)n * 4u + 16u);
    id<MTLBuffer> zb = mk_sh(dev, off4 + (size_t)m * d * 4u + 16u);
    id<MTLBuffer> xte = mk_sh(dev, off4 + (size_t)nte * d * 4u + 16u);
    id<MTLBuffer> lsb = mk_sh(dev, off4 + (size_t)d * 4u + 16u);
    id<MTLBuffer> vb = mk_sh(dev, off4 + (size_t)n * r * 4u + 16u);

    float *xp = (float *)((uint8_t *)xb.contents + off4);
    float *yp = (float *)((uint8_t *)yb.contents + off4);
    float *zp = (float *)((uint8_t *)zb.contents + off4);
    float *xtep = (float *)((uint8_t *)xte.contents + off4);
    float *lsp = (float *)((uint8_t *)lsb.contents + off4);
    float *vp = (float *)((uint8_t *)vb.contents + off4);
    for (uint32_t i = 0u; i < n * d; i++) xp[i] = rng_sym_f(&rng, 1.5);
    for (uint32_t i = 0u; i < n; i++) yp[i] = rng_sym_f(&rng, 1.5);
    memcpy(zp, xp, (size_t)m * d * 4u);
    for (uint32_t i = 0u; i < nte * d; i++) xtep[i] = rng_sym_f(&rng, 1.5);
    for (uint32_t j = 0u; j < d; j++) lsp[j] = 0.9f + (float)rng_f01(&rng);
    for (uint32_t i = 0u; i < n * r; i++) vp[i] = rng_sym_f(&rng, 1.0);

    // Every single output buffer filled with 0xA5 guard bytes at off4 = 4u!
    id<MTLBuffer> k_out = mk_sh(dev, off4 + (size_t)n * n * 4u + 16u);
    id<MTLBuffer> k_sum = mk_sh(dev, off4 + 16u + 16u);
    id<MTLBuffer> mvm_out = mk_sh(dev, off4 + (size_t)n * r * 4u + 16u);
    id<MTLBuffer> mvm_sum = mk_sh(dev, off4 + 16u + 16u);
    id<MTLBuffer> cg_out = mk_sh(dev, off4 + (size_t)n * r * 4u + 16u);
    id<MTLBuffer> cg_sum = mk_sh(dev, off4 + 16u + 16u);
    id<MTLBuffer> l_out = mk_sh(dev, off4 + (size_t)n * n * 4u + 16u);
    id<MTLBuffer> al_out = mk_sh(dev, off4 + (size_t)n * 4u + 16u);
    id<MTLBuffer> gr_out = mk_sh(dev, off4 + (size_t)(2u + d) * 4u + 16u);
    id<MTLBuffer> fit_sum = mk_sh(dev, off4 + 16u + 16u);
    id<MTLBuffer> mu_out = mk_sh(dev, off4 + (size_t)nte * 4u + 16u);
    id<MTLBuffer> vr_out = mk_sh(dev, off4 + (size_t)nte * 4u + 16u);
    id<MTLBuffer> cv_out = mk_sh(dev, off4 + (size_t)nte * nte * 4u + 16u);
    id<MTLBuffer> pr_sum = mk_sh(dev, off4 + 16u + 16u);
    id<MTLBuffer> acq_out = mk_sh(dev, off4 + (size_t)nte * 4u + 16u);
    id<MTLBuffer> bi_out = mk_sh(dev, off4 + 4u + 16u);
    id<MTLBuffer> acq_sum = mk_sh(dev, off4 + 16u + 16u);
    id<MTLBuffer> lm_out = mk_sh(dev, off4 + (size_t)m * m * 4u + 16u);
    id<MTLBuffer> la_out = mk_sh(dev, off4 + (size_t)m * m * 4u + 16u);
    id<MTLBuffer> am_out = mk_sh(dev, off4 + (size_t)m * 4u + 16u);
    id<MTLBuffer> sg_sum = mk_sh(dev, off4 + 16u + 16u);
    id<MTLBuffer> smu_out = mk_sh(dev, off4 + (size_t)nte * 4u + 16u);
    id<MTLBuffer> svr_out = mk_sh(dev, off4 + (size_t)nte * 4u + 16u);
    id<MTLBuffer> spr_sum = mk_sh(dev, off4 + 16u + 16u);

    id<MTLBuffer> all_outs[] = {
        k_out,   k_sum,   mvm_out, mvm_sum, cg_out, cg_sum, l_out,   al_out,
        gr_out,  fit_sum, mu_out,  vr_out,  cv_out, pr_sum, acq_out, bi_out,
        acq_sum, lm_out,  la_out,  am_out,  sg_sum, smu_out, svr_out, spr_sum};
    for (size_t i = 0u; i < sizeof(all_outs) / sizeof(all_outs[0]); i++) {
        memset(all_outs[i].contents, 0xA5, all_outs[i].length);
    }

    bm_gp_kernel_params kp = {BM_GP_KERNEL_MATERN52, 1.2f, 1.0f, 0.3f, 1.0f};
    bm_gp_kernel_desc kd = {n, n, d, kp, BM_GP_KERNEL_SYMMETRIC};
    bm_gp_mvm_desc md = {n, d, r, kp, 0u};
    bm_gp_cg_desc cgd = {n, d, r, kp, 8u, 48u, 1e-5f, 0u};
    bm_gp_fit_desc fd = {n, d, kp, 0u};
    bm_gp_predict_desc pd = {n, nte, d, kp, 0u};
    bm_gp_acq_desc ad = {
        nte, 1u, BM_GP_ACQ_LOG_EI, 0.5f, 0.0f, 2.0f, 0u, 1ull, 0u};
    bm_gp_sgpr_desc sd = {n, m, d, BM_GP_SGPR_VFE, kp, 1e-5f, 0u};
    bm_gp_sgpr_predict_desc spd = {m, nte, d, kp, 0u};

    // Encode ALL 8 composable APIs into ONE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_gp_kernel_f32_encode(eng, (__bridge void *)cb, &kd,
                                      (__bridge void *)xb, off4, NULL, 0u,
                                      (__bridge void *)lsb, off4,
                                      (__bridge void *)k_out, off4,
                                      (__bridge void *)k_sum, off4, NULL) ==
              BM_OK,
          "encode 1 kernel");
    CHECK(bm_gpu_gp_kernel_mvm_f32_encode(eng, (__bridge void *)cb, &md,
                                          (__bridge void *)xb, off4,
                                          (__bridge void *)lsb, off4,
                                          (__bridge void *)vb, off4,
                                          (__bridge void *)mvm_out, off4,
                                          (__bridge void *)mvm_sum, off4,
                                          NULL) == BM_OK,
          "encode 2 mvm");
    // Chain: CG solves (K + sn^2 I) * cg_out = mvm_out -> must recover vb!
    CHECK(bm_gpu_gp_cg_solve_f32_encode(eng, (__bridge void *)cb, &cgd,
                                        (__bridge void *)xb, off4,
                                        (__bridge void *)lsb, off4,
                                        (__bridge void *)mvm_out, off4,
                                        (__bridge void *)cg_out, off4,
                                        (__bridge void *)cg_sum, off4, NULL) ==
              BM_OK,
          "encode 3 cg");
    // Chain: fit_exact -> predict -> acq!
    CHECK(bm_gpu_gp_fit_exact_f32_encode(
              eng, (__bridge void *)cb, &fd, (__bridge void *)xb, off4,
              (__bridge void *)yb, off4, (__bridge void *)lsb, off4,
              (__bridge void *)l_out, off4, (__bridge void *)al_out, off4,
              (__bridge void *)gr_out, off4, (__bridge void *)fit_sum, off4,
              NULL) == BM_OK,
          "encode 4 fit");
    CHECK(bm_gpu_gp_predict_f32_encode(
              eng, (__bridge void *)cb, &pd, (__bridge void *)xb, off4,
              (__bridge void *)l_out, off4, (__bridge void *)al_out, off4,
              (__bridge void *)xte, off4, (__bridge void *)lsb, off4,
              (__bridge void *)mu_out, off4, (__bridge void *)vr_out, off4,
              (__bridge void *)cv_out, off4, (__bridge void *)pr_sum, off4,
              NULL) == BM_OK,
          "encode 5 predict");
    CHECK(bm_gpu_gp_acq_f32_encode(eng, (__bridge void *)cb, &ad,
                                   (__bridge void *)mu_out, off4,
                                   (__bridge void *)vr_out, off4,
                                   (__bridge void *)acq_out, off4,
                                   (__bridge void *)bi_out, off4,
                                   (__bridge void *)acq_sum, off4, NULL) ==
              BM_OK,
          "encode 6 acq");
    // Chain: sgpr_fit -> sgpr_predict!
    CHECK(bm_gpu_gp_sgpr_fit_f32_encode(
              eng, (__bridge void *)cb, &sd, (__bridge void *)xb, off4,
              (__bridge void *)yb, off4, (__bridge void *)zb, off4,
              (__bridge void *)lsb, off4, (__bridge void *)lm_out, off4,
              (__bridge void *)la_out, off4, (__bridge void *)am_out, off4,
              (__bridge void *)sg_sum, off4, NULL) == BM_OK,
          "encode 7 sgpr_fit");
    CHECK(bm_gpu_gp_sgpr_predict_f32_encode(
              eng, (__bridge void *)cb, &spd, (__bridge void *)zb, off4,
              (__bridge void *)lm_out, off4, (__bridge void *)la_out, off4,
              (__bridge void *)am_out, off4, (__bridge void *)xte, off4,
              (__bridge void *)lsb, off4, (__bridge void *)smu_out, off4,
              (__bridge void *)svr_out, off4, (__bridge void *)spr_sum, off4,
              NULL) == BM_OK,
          "encode 8 sgpr_predict");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    // Verify 0xA5 guard canaries on ALL 24 output buffers!
    if (!check_canary_buf(k_out, off4, (size_t)n * n * 4u, "k_out") ||
        !check_canary_buf(k_sum, off4, 16u, "k_sum") ||
        !check_canary_buf(mvm_out, off4, (size_t)n * r * 4u, "mvm_out") ||
        !check_canary_buf(mvm_sum, off4, 16u, "mvm_sum") ||
        !check_canary_buf(cg_out, off4, (size_t)n * r * 4u, "cg_out") ||
        !check_canary_buf(cg_sum, off4, 16u, "cg_sum") ||
        !check_canary_buf(l_out, off4, (size_t)n * n * 4u, "l_out") ||
        !check_canary_buf(al_out, off4, (size_t)n * 4u, "al_out") ||
        !check_canary_buf(gr_out, off4, (size_t)(2u + d) * 4u, "gr_out") ||
        !check_canary_buf(fit_sum, off4, 16u, "fit_sum") ||
        !check_canary_buf(mu_out, off4, (size_t)nte * 4u, "mu_out") ||
        !check_canary_buf(vr_out, off4, (size_t)nte * 4u, "vr_out") ||
        !check_canary_buf(cv_out, off4, (size_t)nte * nte * 4u, "cv_out") ||
        !check_canary_buf(pr_sum, off4, 16u, "pr_sum") ||
        !check_canary_buf(acq_out, off4, (size_t)nte * 4u, "acq_out") ||
        !check_canary_buf(bi_out, off4, 4u, "bi_out") ||
        !check_canary_buf(acq_sum, off4, 16u, "acq_sum") ||
        !check_canary_buf(lm_out, off4, (size_t)m * m * 4u, "lm_out") ||
        !check_canary_buf(la_out, off4, (size_t)m * m * 4u, "la_out") ||
        !check_canary_buf(am_out, off4, (size_t)m * 4u, "am_out") ||
        !check_canary_buf(sg_sum, off4, 16u, "sg_sum") ||
        !check_canary_buf(smu_out, off4, (size_t)nte * 4u, "smu_out") ||
        !check_canary_buf(svr_out, off4, (size_t)nte * 4u, "svr_out") ||
        !check_canary_buf(spr_sum, off4, 16u, "spr_sum")) {
        bm_gpu_gp_free(eng);
        return;
    }

    // Verify all 8 summary[3] == 0.0f and CG(MVM(V)) recovered V!
    id<MTLBuffer> sums[8] = {k_sum,   mvm_sum, cg_sum,  fit_sum,
                             pr_sum,  acq_sum, sg_sum,  spr_sum};
    for (int i = 0; i < 8; i++) {
        const float *s = (const float *)((const uint8_t *)sums[i].contents + off4);
        CHECK(s[3] == 0.0f, "single-CB summary %d code=%g", i, s[3]);
    }
    const float *cg_v = (const float *)((const uint8_t *)cg_out.contents + off4);
    double ma = 0.0;
    CHECK(rel_l2_f32_f32(cg_v, vp, (size_t)n * r, &ma) < 1e-4,
          "single-CB MVM->CG recovery ma=%g", ma);

    bm_gpu_gp_free(eng);
}

typedef struct hw_tsan_arg {
    bm_gpu_gp *eng;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
    int ok;
} hw_tsan_arg;

static void *hw_tsan_worker(void *p)
{
    hw_tsan_arg *a = (hw_tsan_arg *)p;
    @autoreleasepool {
        uint64_t rng = 0x128300ull + a->tid * 131ull;
        const uint32_t n = 64u, d = 16u, nc = 256u;
        id<MTLBuffer> xb = mk_sh(a->dev, (size_t)n * d * 4u);
        id<MTLBuffer> kb = mk_sh(a->dev, (size_t)n * n * 4u);
        id<MTLBuffer> mb = mk_sh(a->dev, (size_t)nc * 4u);
        id<MTLBuffer> vb = mk_sh(a->dev, (size_t)nc * 4u);
        id<MTLBuffer> ab = mk_sh(a->dev, (size_t)nc * 4u);
        for (uint32_t i = 0u; i < n * d; i++)
            ((float *)xb.contents)[i] = rng_sym_f(&rng, 1.5);
        for (uint32_t i = 0u; i < nc; i++) {
            ((float *)mb.contents)[i] = rng_sym_f(&rng, 2.0);
            ((float *)vb.contents)[i] = 0.5f;
        }
        bm_gp_kernel_desc kd = {
            n, n, d, {BM_GP_KERNEL_MATERN52, 1.1f, 1.0f, 0.2f, 1.0f},
            BM_GP_KERNEL_SYMMETRIC};
        bm_gp_acq_desc ad = {
            nc, 1u, BM_GP_ACQ_LOG_EI, 0.5f, 0.0f, 2.0f, 0u, 1ull, 0u};
        for (int it = 0; it < 3; it++) {
            if (bm_gpu_gp_kernel_f32(a->eng, &kd, (__bridge void *)xb, NULL,
                                     NULL, (__bridge void *)kb, NULL, NULL) !=
                BM_OK) {
                a->ok = 0;
                return NULL;
            }
            if (bm_gpu_gp_acq_f32(a->eng, &ad, (__bridge void *)mb,
                                  (__bridge void *)vb, (__bridge void *)ab,
                                  NULL, NULL, NULL) != BM_OK) {
                a->ok = 0;
                return NULL;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_gp_acq_f32_encode(a->eng, (__bridge void *)cb, &ad,
                                         (__bridge void *)mb, 0u,
                                         (__bridge void *)vb, 0u,
                                         (__bridge void *)ab, 0u, NULL, 0u,
                                         NULL, 0u, NULL) != BM_OK) {
                a->ok = 0;
                return NULL;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                a->ok = 0;
                return NULL;
            }
        }
        a->ok = 1;
    }
    return NULL;
}

static void test_hw_concurrency_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_gp *het = NULL;
    CHECK(bm_gpu_gp_create((__bridge void *)dev, (__bridge void *)q,
                           BM_GP_HETERO, &het, msg, sizeof msg) == BM_OK,
          "create het tsan");
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].eng = het;
        args[i].dev = dev;
        args[i].q = q;
        args[i].tid = i;
        args[i].ok = 0;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0,
              "pthread_create hw");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1, "hw tsan worker %u failed", i);
    }
    bm_gpu_gp_free(het);
}

static void test_hw_errors_blocked_and_hetero(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_gp *g_gpu = NULL, *g_het = NULL;
    CHECK(bm_gpu_gp_create((__bridge void *)dev, (__bridge void *)q, BM_GP_GPU,
                           &g_gpu, msg, sizeof msg) == BM_OK,
          "create gpu err");
    CHECK(bm_gpu_gp_create((__bridge void *)dev, (__bridge void *)q,
                           BM_GP_HETERO, &g_het, msg, sizeof msg) == BM_OK,
          "create het err");

    // 1. Distinct summary_out[3] codes: 1.0f (non-finite) vs 2.0f (range/singular)
    const uint32_t n = 16u, d = 4u;
    uint64_t rng = 0x128400ull;
    id<MTLBuffer> xb = mk_sh(dev, (size_t)n * d * 4u);
    id<MTLBuffer> xdup = mk_sh(dev, (size_t)n * d * 4u);
    id<MTLBuffer> xnan = mk_sh(dev, (size_t)n * d * 4u);
    id<MTLBuffer> yb = mk_sh(dev, (size_t)n * 4u);
    id<MTLBuffer> ynan = mk_sh(dev, (size_t)n * 4u);
    id<MTLBuffer> ls_ok = mk_sh(dev, (size_t)d * 4u);
    id<MTLBuffer> ls_bad = mk_sh(dev, (size_t)d * 4u);
    id<MTLBuffer> kb = mk_sh(dev, (size_t)n * n * 4u);
    id<MTLBuffer> lb = mk_sh(dev, (size_t)n * n * 4u);
    id<MTLBuffer> l2b = mk_sh(dev, (size_t)n * n * 4u);
    id<MTLBuffer> ab = mk_sh(dev, (size_t)n * 4u);
    id<MTLBuffer> vb = mk_sh(dev, (size_t)n * 4u);
    id<MTLBuffer> vneg = mk_sh(dev, (size_t)n * 4u);
    id<MTLBuffer> ob = mk_sh(dev, (size_t)n * 4u);
    id<MTLBuffer> sum_buf = mk_sh(dev, 8u * 16u);
    for (uint32_t i = 0u; i < n * d; i++) ((float *)xb.contents)[i] = rng_sym_f(&rng, 1.5);
    memcpy(xdup.contents, xb.contents, (size_t)n * d * 4u);
    memcpy((float *)xdup.contents + 3u * d, (float *)xdup.contents + 1u * d, d * 4u);
    memcpy(xnan.contents, xb.contents, (size_t)n * d * 4u);
    ((float *)xnan.contents)[5] = NAN;
    for (uint32_t i = 0u; i < n; i++) {
        ((float *)yb.contents)[i] = rng_sym_f(&rng, 1.0);
        ((float *)vb.contents)[i] = 0.5f;
        ((float *)vneg.contents)[i] = 0.5f;
    }
    memcpy(ynan.contents, yb.contents, (size_t)n * 4u);
    ((float *)ynan.contents)[2] = INFINITY;
    ((float *)vneg.contents)[4] = -0.25f;
    for (uint32_t j = 0u; j < d; j++) {
        ((float *)ls_ok.contents)[j] = 1.0f;
        ((float *)ls_bad.contents)[j] = 1.0f;
    }
    ((float *)ls_bad.contents)[1] = -0.5f;

    bm_gp_kernel_params kp0 = {BM_GP_KERNEL_RBF, 1.0f, 1.0f, 0.0f, 1.0f};
    bm_gp_kernel_params kpn = {BM_GP_KERNEL_RBF, 1.0f, 1.0f, 0.2f, 1.0f};
    bm_gp_kernel_desc kd = {n, n, d, kpn, BM_GP_KERNEL_SYMMETRIC};
    bm_gp_fit_desc fd0 = {n, d, kp0, 0u};
    bm_gp_sgpr_desc sd0 = {n, n, d, BM_GP_SGPR_VFE, kpn, 0.0f, 0u};
    bm_gp_acq_desc ad = {n, 1u, BM_GP_ACQ_EI, 0.2f, 0.0f, 2.0f, 0u, 1ull, 0u};

    // Sync GPU distinct error codes:
    CHECK(bm_gpu_gp_kernel_f32(g_gpu, &kd, (__bridge void *)xnan, NULL,
                               (__bridge void *)ls_ok, (__bridge void *)kb,
                               NULL, NULL) == BM_ERR_NONFINITE,
          "gpu kernel NaN -> NONFINITE");
    CHECK(bm_gpu_gp_kernel_f32(g_gpu, &kd, (__bridge void *)xb, NULL,
                               (__bridge void *)ls_bad, (__bridge void *)kb,
                               NULL, NULL) == BM_ERR_RANGE,
          "gpu kernel neg ls -> RANGE");
    CHECK(bm_gpu_gp_fit_exact_f32(g_gpu, &fd0, (__bridge void *)xdup,
                                  (__bridge void *)yb, (__bridge void *)ls_ok,
                                  (__bridge void *)lb, (__bridge void *)ab,
                                  NULL, NULL, NULL) == BM_ERR_RANGE,
          "gpu fit duplicate non-SPD -> RANGE");
    CHECK(bm_gpu_gp_fit_exact_f32(g_gpu, &fd0, (__bridge void *)xb,
                                  (__bridge void *)ynan, (__bridge void *)ls_ok,
                                  (__bridge void *)lb, (__bridge void *)ab,
                                  NULL, NULL, NULL) == BM_ERR_NONFINITE,
          "gpu fit Inf y -> NONFINITE");
    CHECK(bm_gpu_gp_sgpr_fit_f32(g_gpu, &sd0, (__bridge void *)xb,
                                 (__bridge void *)yb, (__bridge void *)xdup,
                                 (__bridge void *)ls_ok, (__bridge void *)lb,
                                 (__bridge void *)l2b, (__bridge void *)ab,
                                 NULL, NULL) == BM_ERR_RANGE,
          "gpu sgpr duplicate Z -> RANGE");
    CHECK(bm_gpu_gp_sgpr_fit_f32(g_gpu, &sd0, (__bridge void *)xb,
                                 (__bridge void *)ynan, (__bridge void *)xb,
                                 (__bridge void *)ls_ok, (__bridge void *)lb,
                                 (__bridge void *)l2b, (__bridge void *)ab,
                                 NULL, NULL) == BM_ERR_NONFINITE,
          "gpu sgpr Inf y -> NONFINITE");
    CHECK(bm_gpu_gp_acq_f32(g_gpu, &ad, (__bridge void *)yb,
                            (__bridge void *)vneg, (__bridge void *)ob, NULL,
                            NULL, NULL) == BM_ERR_RANGE,
          "gpu acq neg var -> RANGE");
    CHECK(bm_gpu_gp_acq_f32(g_gpu, &ad, (__bridge void *)ynan,
                            (__bridge void *)vb, (__bridge void *)ob, NULL,
                            NULL, NULL) == BM_ERR_NONFINITE,
          "gpu acq Inf mu -> NONFINITE");

    // Encode summary_out[3] distinct 1.0f vs 2.0f in one CB:
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_gp_kernel_f32_encode(g_gpu, (__bridge void *)cb, &kd,
                                      (__bridge void *)xnan, 0u, NULL, 0u,
                                      (__bridge void *)ls_ok, 0u,
                                      (__bridge void *)kb, 0u,
                                      (__bridge void *)sum_buf, 0u, NULL) == BM_OK,
          "enc err 0");
    CHECK(bm_gpu_gp_kernel_f32_encode(g_gpu, (__bridge void *)cb, &kd,
                                      (__bridge void *)xb, 0u, NULL, 0u,
                                      (__bridge void *)ls_bad, 0u,
                                      (__bridge void *)kb, 0u,
                                      (__bridge void *)sum_buf, 16u, NULL) == BM_OK,
          "enc err 1");
    CHECK(bm_gpu_gp_fit_exact_f32_encode(g_gpu, (__bridge void *)cb, &fd0,
                                         (__bridge void *)xb, 0u,
                                         (__bridge void *)ynan, 0u,
                                         (__bridge void *)ls_ok, 0u,
                                         (__bridge void *)lb, 0u,
                                         (__bridge void *)ab, 0u, NULL, 0u,
                                         (__bridge void *)sum_buf, 32u, NULL) == BM_OK,
          "enc err 2");
    CHECK(bm_gpu_gp_fit_exact_f32_encode(g_gpu, (__bridge void *)cb, &fd0,
                                         (__bridge void *)xdup, 0u,
                                         (__bridge void *)yb, 0u,
                                         (__bridge void *)ls_ok, 0u,
                                         (__bridge void *)lb, 0u,
                                         (__bridge void *)ab, 0u, NULL, 0u,
                                         (__bridge void *)sum_buf, 48u, NULL) == BM_OK,
          "enc err 3");
    CHECK(bm_gpu_gp_acq_f32_encode(g_gpu, (__bridge void *)cb, &ad,
                                   (__bridge void *)ynan, 0u,
                                   (__bridge void *)vb, 0u,
                                   (__bridge void *)ob, 0u, NULL, 0u,
                                   (__bridge void *)sum_buf, 64u, NULL) == BM_OK,
          "enc err 4");
    CHECK(bm_gpu_gp_acq_f32_encode(g_gpu, (__bridge void *)cb, &ad,
                                   (__bridge void *)yb, 0u,
                                   (__bridge void *)vneg, 0u,
                                   (__bridge void *)ob, 0u, NULL, 0u,
                                   (__bridge void *)sum_buf, 80u, NULL) == BM_OK,
          "enc err 5");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "err CB completed");
    const float *sm = (const float *)sum_buf.contents;
    CHECK(sm[0 * 4 + 3] == 1.0f, "enc kernel NaN summary[3]=%g", sm[3]);
    CHECK(sm[1 * 4 + 3] == 2.0f, "enc kernel bad ls summary[3]=%g", sm[7]);
    CHECK(sm[2 * 4 + 3] == 1.0f, "enc fit Inf summary[3]=%g", sm[11]);
    CHECK(sm[3 * 4 + 3] == 2.0f, "enc fit non-SPD summary[3]=%g", sm[15]);
    CHECK(sm[4 * 4 + 3] == 1.0f, "enc acq Inf summary[3]=%g", sm[19]);
    CHECK(sm[5 * 4 + 3] == 2.0f, "enc acq neg var summary[3]=%g", sm[23]);

    // 2. Multi-block NB=64 blocked GPU Cholesky + LAUUM + fast grad (N=137, D=23)
    const uint32_t nb = 137u, db = 23u, mb = 67u, nteb = 71u;
    id<MTLBuffer> xb2 = mk_sh(dev, (size_t)nb * db * 4u);
    id<MTLBuffer> yb2 = mk_sh(dev, (size_t)nb * 4u);
    id<MTLBuffer> zb2 = mk_sh(dev, (size_t)mb * db * 4u);
    id<MTLBuffer> xte2 = mk_sh(dev, (size_t)nteb * db * 4u);
    id<MTLBuffer> ls2 = mk_sh(dev, (size_t)db * 4u);
    id<MTLBuffer> l_g = mk_sh(dev, (size_t)nb * nb * 4u);
    id<MTLBuffer> a_g = mk_sh(dev, (size_t)nb * 4u);
    id<MTLBuffer> g_g = mk_sh(dev, (size_t)(2u + db) * 4u);
    id<MTLBuffer> lm_g = mk_sh(dev, (size_t)mb * mb * 4u);
    id<MTLBuffer> la_g = mk_sh(dev, (size_t)mb * mb * 4u);
    id<MTLBuffer> am_g = mk_sh(dev, (size_t)mb * 4u);
    id<MTLBuffer> mu_g = mk_sh(dev, (size_t)nteb * 4u);
    id<MTLBuffer> vr_g = mk_sh(dev, (size_t)nteb * 4u);
    for (uint32_t i = 0u; i < nb * db; i++) ((float *)xb2.contents)[i] = rng_sym_f(&rng, 1.2);
    for (uint32_t i = 0u; i < nb; i++) ((float *)yb2.contents)[i] = rng_sym_f(&rng, 1.5);
    memcpy(zb2.contents, xb2.contents, (size_t)mb * db * 4u);
    for (uint32_t i = 0u; i < nteb * db; i++) ((float *)xte2.contents)[i] = rng_sym_f(&rng, 1.2);
    for (uint32_t j = 0u; j < db; j++) ((float *)ls2.contents)[j] = 1.0f + 0.5f * (float)rng_f01(&rng);

    bm_gp_kernel_params kpb = {BM_GP_KERNEL_MATERN52, 1.3f, 1.0f, 0.35f, 1.0f};
    bm_gp_fit_desc fdb = {nb, db, kpb, 0u};
    bm_gp_fit_info fi_c, fi_g;
    float *l_c = (float *)malloc((size_t)nb * nb * 4u);
    float *a_c = (float *)malloc((size_t)nb * 4u);
    float *g_c = (float *)malloc((size_t)(2u + db) * 4u);
    CHECK(bm_cpu_gp_fit_exact_f32(&fdb, (const float *)xb2.contents,
                                  (const float *)yb2.contents,
                                  (const float *)ls2.contents, l_c, a_c, g_c,
                                  NULL, &fi_c) == BM_OK,
          "cpu blocked fit N=137");
    CHECK(bm_gpu_gp_fit_exact_f32(
              g_gpu, &fdb, (__bridge void *)xb2, (__bridge void *)yb2,
              (__bridge void *)ls2, (__bridge void *)l_g, (__bridge void *)a_g,
              (__bridge void *)g_g, NULL, &fi_g) == BM_OK,
          "gpu blocked fit N=137");
    double ma = 0.0;
    CHECK(fabs(fi_g.lml - fi_c.lml) / (fabs(fi_c.lml) + 1.0) < 1e-4,
          "blocked N=137 LML gpu=%g cpu=%g", fi_g.lml, fi_c.lml);
    CHECK(rel_l2_f32_f32((const float *)g_g.contents, g_c, 2u + db, &ma) < 2e-3,
          "blocked N=137 grad relL2 ma=%g", ma);
    CHECK(rel_l2_f32_f32((const float *)a_g.contents, a_c, nb, &ma) < 1e-3,
          "blocked N=137 alpha relL2 ma=%g", ma);

    // SGPR FITC on non-multiple-of-64 M=67 under GPU & HETERO + recalibration
    bm_gp_sgpr_desc sdb = {nb, mb, db, BM_GP_SGPR_FITC, kpb, 1e-5f, 0u};
    bm_gp_sgpr_info si_c, si_g, si_h;
    float *lm_c = (float *)malloc((size_t)mb * mb * 4u);
    float *la_c = (float *)malloc((size_t)mb * mb * 4u);
    float *am_c = (float *)malloc((size_t)mb * 4u);
    CHECK(bm_cpu_gp_sgpr_fit_f32(&sdb, (const float *)xb2.contents,
                                 (const float *)yb2.contents,
                                 (const float *)zb2.contents,
                                 (const float *)ls2.contents, lm_c, la_c, am_c,
                                 NULL, &si_c) == BM_OK,
          "cpu sgpr FITC M=67");
    CHECK(bm_gpu_gp_sgpr_fit_f32(
              g_gpu, &sdb, (__bridge void *)xb2, (__bridge void *)yb2,
              (__bridge void *)zb2, (__bridge void *)ls2, (__bridge void *)lm_g,
              (__bridge void *)la_g, (__bridge void *)am_g, NULL, &si_g) == BM_OK,
          "gpu sgpr FITC M=67");
    CHECK(bm_gpu_gp_sgpr_fit_f32(
              g_het, &sdb, (__bridge void *)xb2, (__bridge void *)yb2,
              (__bridge void *)zb2, (__bridge void *)ls2, (__bridge void *)lm_g,
              (__bridge void *)la_g, (__bridge void *)am_g, NULL, &si_h) == BM_OK,
          "het sgpr FITC M=67");
    CHECK(fabs(si_g.elbo - si_c.elbo) / (fabs(si_c.elbo) + 1.0) < 2e-4,
          "FITC M=67 gpu elbo=%g cpu=%g", si_g.elbo, si_c.elbo);
    CHECK(fabs(si_h.elbo - si_c.elbo) / (fabs(si_c.elbo) + 1.0) < 2e-4,
          "FITC M=67 het elbo=%g cpu=%g", si_h.elbo, si_c.elbo);

    // HETERO predict & shape-key recalibration check (two different shapes!)
    bm_gp_predict_desc pdb = {nb, nteb, db, kpb, 0u};
    CHECK(bm_gpu_gp_predict_f32(
              g_het, &pdb, (__bridge void *)xb2, (__bridge void *)l_g,
              (__bridge void *)a_g, (__bridge void *)xte2, (__bridge void *)ls2,
              (__bridge void *)mu_g, (__bridge void *)vr_g, NULL, NULL, NULL) ==
              BM_OK,
          "het predict N=137 nte=71");
    bm_gp_kernel_desc kd_s1 = {192u, 192u, 16u, kpb, BM_GP_KERNEL_SYMMETRIC};
    bm_gp_kernel_desc kd_s2 = {160u, 160u, 20u, kpb, BM_GP_KERNEL_SYMMETRIC};
    id<MTLBuffer> xk1 = mk_sh(dev, 192u * 20u * 4u);
    id<MTLBuffer> kk1 = mk_sh(dev, 192u * 192u * 4u);
    for (uint32_t i = 0u; i < 192u * 20u; i++) ((float *)xk1.contents)[i] = rng_sym_f(&rng, 1.0);
    CHECK(bm_gpu_gp_kernel_f32(g_het, &kd_s1, (__bridge void *)xk1, NULL, NULL,
                               (__bridge void *)kk1, NULL, NULL) == BM_OK,
          "het shape1 call1");
    CHECK(bm_gpu_gp_kernel_f32(g_het, &kd_s1, (__bridge void *)xk1, NULL, NULL,
                               (__bridge void *)kk1, NULL, NULL) == BM_OK,
          "het shape1 call2");
    CHECK(bm_gpu_gp_kernel_f32(g_het, &kd_s2, (__bridge void *)xk1, NULL, NULL,
                               (__bridge void *)kk1, NULL, NULL) == BM_OK,
          "het shape2 recalib");
    // Exercise 66-call HETERO periodic recalibration window (>64 calls)
    for (int rc_i = 0; rc_i < 66; rc_i++) {
        CHECK(bm_gpu_gp_kernel_f32(g_het, &kd_s1, (__bridge void *)xk1, NULL,
                                   NULL, (__bridge void *)kk1, NULL, NULL) ==
                  BM_OK,
              "het periodic recalib call %d", rc_i);
    }

    // Exercise HETERO SGPR cached scratch reuse across changing M and VFE jitter switch
    {
        const uint32_t ns = 256u, ds = 16u, ms_hi = 80u, ms_lo = 48u;
        id<MTLBuffer> xs_b = mk_sh(dev, (size_t)ns * ds * 4u);
        id<MTLBuffer> ys_b = mk_sh(dev, (size_t)ns * 4u);
        id<MTLBuffer> zs_b = mk_sh(dev, (size_t)ms_hi * ds * 4u);
        id<MTLBuffer> lms_b = mk_sh(dev, (size_t)ms_hi * ms_hi * 4u);
        id<MTLBuffer> las_b = mk_sh(dev, (size_t)ms_hi * ms_hi * 4u);
        id<MTLBuffer> ams_b = mk_sh(dev, (size_t)ms_hi * 4u);
        for (uint32_t i = 0u; i < ns * ds; i++) {
            ((float *)xs_b.contents)[i] = rng_sym_f(&rng, 1.5);
        }
        for (uint32_t i = 0u; i < ns; i++) {
            ((float *)ys_b.contents)[i] = rng_sym_f(&rng, 1.0);
        }
        memcpy(zs_b.contents, xs_b.contents, (size_t)ms_hi * ds * 4u);
        bm_gp_sgpr_desc sd_raw = {ns, ms_hi, ds, BM_GP_SGPR_VFE, kpb, 1e-4f, 0u};
        bm_gp_sgpr_desc sd_gen = {ns, ms_hi, ds, BM_GP_SGPR_VFE, kpb, 1e-7f, 0u};
        bm_gp_sgpr_desc sd_lo = {ns, ms_lo, ds, BM_GP_SGPR_VFE, kpb, 1e-4f, 0u};
        bm_gp_sgpr_info ir0, ir1, ir2;
        CHECK(bm_gpu_gp_sgpr_fit_f32(
                  g_het, &sd_lo, (__bridge void *)xs_b, (__bridge void *)ys_b,
                  (__bridge void *)zs_b, NULL, (__bridge void *)lms_b,
                  (__bridge void *)las_b, (__bridge void *)ams_b, NULL,
                  &ir0) == BM_OK,
              "het sgpr cached scratch M=48");
        CHECK(bm_gpu_gp_sgpr_fit_f32(
                  g_het, &sd_raw, (__bridge void *)xs_b, (__bridge void *)ys_b,
                  (__bridge void *)zs_b, NULL, (__bridge void *)lms_b,
                  (__bridge void *)las_b, (__bridge void *)ams_b, NULL,
                  &ir1) == BM_OK,
              "het sgpr cached scratch grow M=80 VFE raw");
        CHECK(bm_gpu_gp_sgpr_fit_f32(
                  g_het, &sd_gen, (__bridge void *)xs_b, (__bridge void *)ys_b,
                  (__bridge void *)zs_b, NULL, (__bridge void *)lms_b,
                  (__bridge void *)las_b, (__bridge void *)ams_b, NULL,
                  &ir2) == BM_OK,
              "het sgpr jitter-switch VFE general");
        CHECK(fabs(ir1.elbo - ir2.elbo) / (fabs(ir1.elbo) + 1.0) < 5e-3,
              "het sgpr raw vs gen elbo %g vs %g", ir1.elbo, ir2.elbo);
    }

    // 3. Exercise N > 512 fast GEMM gradient path (N=520, D=16) on CPU & GPU!
    const uint32_t nf = 520u, df = 16u;
    id<MTLBuffer> xf = mk_sh(dev, (size_t)nf * df * 4u);
    id<MTLBuffer> yf = mk_sh(dev, (size_t)nf * 4u);
    id<MTLBuffer> lsf = mk_sh(dev, (size_t)df * 4u);
    id<MTLBuffer> lf_g = mk_sh(dev, (size_t)nf * nf * 4u);
    id<MTLBuffer> af_g = mk_sh(dev, (size_t)nf * 4u);
    id<MTLBuffer> gf_g = mk_sh(dev, (size_t)(2u + df) * 4u);
    for (uint32_t i = 0u; i < nf * df; i++) ((float *)xf.contents)[i] = rng_sym_f(&rng, 1.2);
    for (uint32_t i = 0u; i < nf; i++) ((float *)yf.contents)[i] = rng_sym_f(&rng, 1.5);
    for (uint32_t j = 0u; j < df; j++) ((float *)lsf.contents)[j] = 1.1f + 0.3f * (float)rng_f01(&rng);
    bm_gp_fit_desc fdf = {nf, df, kpb, 0u};
    bm_gp_fit_info fif_c, fif_g;
    float *lf_c = (float *)malloc((size_t)nf * nf * 4u);
    float *af_c = (float *)malloc((size_t)nf * 4u);
    float *gf_c = (float *)malloc((size_t)(2u + df) * 4u);
    CHECK(bm_cpu_gp_fit_exact_f32(&fdf, (const float *)xf.contents,
                                  (const float *)yf.contents,
                                  (const float *)lsf.contents, lf_c, af_c, gf_c,
                                  NULL, &fif_c) == BM_OK,
          "cpu fast-grad fit N=520");
    CHECK(bm_gpu_gp_fit_exact_f32(
              g_gpu, &fdf, (__bridge void *)xf, (__bridge void *)yf,
              (__bridge void *)lsf, (__bridge void *)lf_g,
              (__bridge void *)af_g, (__bridge void *)gf_g, NULL, &fif_g) ==
              BM_OK,
          "gpu fast-grad fit N=520");
    CHECK(fabs(fif_g.lml - fif_c.lml) / (fabs(fif_c.lml) + 1.0) < 1e-4,
          "fast-grad N=520 LML gpu=%g cpu=%g", fif_g.lml, fif_c.lml);
    CHECK(rel_l2_f32_f32((const float *)gf_g.contents, gf_c, 2u + df, &ma) < 2e-3,
          "fast-grad N=520 grad relL2 ma=%g", ma);
    free(lf_c);
    free(af_c);
    free(gf_c);

    free(l_c);
    free(a_c);
    free(g_c);
    free(lm_c);
    free(la_c);
    free(am_c);
    bm_gpu_gp_free(g_gpu);
    bm_gpu_gp_free(g_het);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) {
                fprintf(stderr, "no Metal queue\n");
                return 1;
            }
            test_hw_all_pillars_parity(dev, q);
            test_hw_private_buffer_matrix(dev, q);
            test_hw_single_cb_encode_canaries(dev, q);
            test_hw_errors_blocked_and_hetero(dev, q);
            test_hw_concurrency_tsan(dev, q);
            printf("gp_hw: %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL",
                   g_fail);
            return g_fail == 0 ? 0 : 1;
        }
        test_validators_and_overlaps();
        test_cpu_kernels_and_mvm();
        test_cpu_fit_exact_grad_and_predict();
        test_cpu_sgpr_and_exact_equivalence();
        test_cpu_cg_and_acq();
        test_cpu_concurrency_tsan();
        printf("test_gp: %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL",
               g_fail);
        return g_fail == 0 ? 0 : 1;
    }
}
