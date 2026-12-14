// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/lapack.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

#define CHECK_RET(cond, ret, fmt, ...)                                         \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
            return (ret);                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Deterministic PRNG & Matrix Generators
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t state;
} prng;

static uint64_t prng_u64(prng *rng)
{
    uint64_t x = rng->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng->state = x;
    return x * 2685821657736338717ULL;
}

static double prng_f64(prng *rng)
{
    const uint64_t r = prng_u64(rng) >> 11;
    return (double)r * (2.0 / 9007199254740992.0) - 1.0;
}

static void fill_nan_f64(double *buf, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        buf[i] = NAN;
    }
}

static void fill_nan_f32(float *buf, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        buf[i] = NAN;
    }
}

static int check_guard_nan_f64(const double *a, size_t rows, size_t cols,
                               size_t ld)
{
    for (size_t i = 0u; i < rows; i++) {
        for (size_t j = cols; j < ld; j++) {
            if (!isnan(a[i * ld + j])) {
                return 0;
            }
        }
    }
    return 1;
}

static int check_guard_nan_f32(const float *a, size_t rows, size_t cols,
                               size_t ld)
{
    for (size_t i = 0u; i < rows; i++) {
        for (size_t j = cols; j < ld; j++) {
            if (!isnan(a[i * ld + j])) {
                return 0;
            }
        }
    }
    return 1;
}

static void make_general_f64(double *a, size_t m, size_t n, size_t lda,
                             uint64_t seed)
{
    prng rng = {seed ? seed : 1ULL};
    fill_nan_f64(a, m * lda);
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            a[i * lda + j] = prng_f64(&rng);
        }
    }
}

static void make_general_f32(float *a, size_t m, size_t n, size_t lda,
                             uint64_t seed)
{
    prng rng = {seed ? seed : 1ULL};
    fill_nan_f32(a, m * lda);
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            a[i * lda + j] = (float)prng_f64(&rng);
        }
    }
}

static void make_tri_f64(double *a, size_t n, size_t lda, bm_lapack_uplo uplo,
                         bm_lapack_diag diag, uint64_t seed)
{
    prng rng = {seed ? seed : 1ULL};
    fill_nan_f64(a, n * lda);
    const double scale = 0.25 / sqrt((double)(n > 1u ? n : 1u));
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            const int in_tri =
                (uplo == BM_LAPACK_LOWER) ? (j <= i) : (j >= i);
            if (!in_tri) {
                a[i * lda + j] = NAN;
            } else if (i == j) {
                if (diag == BM_LAPACK_UNIT) {
                    a[i * lda + j] = NAN;
                } else {
                    const double sign = (prng_u64(&rng) & 1u) ? 1.0 : -1.0;
                    a[i * lda + j] = sign * (2.0 + 0.5 * fabs(prng_f64(&rng)));
                }
            } else {
                a[i * lda + j] = prng_f64(&rng) * scale;
            }
        }
    }
}

static void make_tri_f32(float *a, size_t n, size_t lda, bm_lapack_uplo uplo,
                         bm_lapack_diag diag, uint64_t seed)
{
    prng rng = {seed ? seed : 1ULL};
    fill_nan_f32(a, n * lda);
    const double scale = 0.25 / sqrt((double)(n > 1u ? n : 1u));
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            const int in_tri =
                (uplo == BM_LAPACK_LOWER) ? (j <= i) : (j >= i);
            if (!in_tri) {
                a[i * lda + j] = NAN;
            } else if (i == j) {
                if (diag == BM_LAPACK_UNIT) {
                    a[i * lda + j] = NAN;
                } else {
                    const double sign = (prng_u64(&rng) & 1u) ? 1.0 : -1.0;
                    a[i * lda + j] =
                        (float)(sign * (2.0 + 0.5 * fabs(prng_f64(&rng))));
                }
            } else {
                a[i * lda + j] = (float)(prng_f64(&rng) * scale);
            }
        }
    }
}

// Builds symmetric positive-definite A = (B * B^T) / n + diag_boost * I,
// with optional diagonal scaling to create controlled ill-conditioning.
static void make_spd_f64(double *a, size_t n, size_t lda, double diag_boost,
                         double cond_scale, uint64_t seed)
{
    prng rng = {seed ? seed : 1ULL};
    fill_nan_f64(a, n * lda);
    double *b = (double *)malloc(n * n * sizeof(double));
    double *g = (double *)malloc(n * n * sizeof(double));
    for (size_t i = 0u; i < n * n; i++) {
        b[i] = prng_f64(&rng);
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n, (int)n,
                1.0 / (double)(n > 0u ? n : 1u), b, (int)n, b, (int)n, 0.0, g,
                (int)n);
    for (size_t i = 0u; i < n; i++) {
        g[i * n + i] += diag_boost;
    }
    if (cond_scale > 1.0 && n > 1u) {
        double *d = (double *)malloc(n * sizeof(double));
        const double log_s = log(sqrt(cond_scale));
        for (size_t i = 0u; i < n; i++) {
            d[i] = exp(-log_s * ((double)i / (double)(n - 1u)));
        }
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = 0u; j < n; j++) {
                g[i * n + j] *= d[i] * d[j];
            }
        }
        free(d);
    }
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            a[i * lda + j] = 0.5 * (g[i * n + j] + g[j * n + i]);
        }
    }
    free(g);
    free(b);
}

static void make_spd_f32(float *a, size_t n, size_t lda, double diag_boost,
                         double cond_scale, uint64_t seed)
{
    double *ad = (double *)malloc(n * n * sizeof(double));
    make_spd_f64(ad, n, n, diag_boost, cond_scale, seed);
    fill_nan_f32(a, n * lda);
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            a[i * lda + j] = (float)ad[i * n + j];
        }
    }
    free(ad);
}

// Builds an SPD matrix whose leading (k-1)x(k-1) minor is strictly SPD and
// whose k-th leading minor (1-based) has a strictly negative Schur complement.
static void make_non_spd_f64(double *a, size_t n, size_t lda, size_t fail_k,
                             uint64_t seed)
{
    prng rng = {seed ? seed : 1ULL};
    fill_nan_f64(a, n * lda);
    double *l0 = (double *)calloc(n * n, sizeof(double));
    const double scale = 0.2 / sqrt((double)(n > 1u ? n : 1u));
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < i; j++) {
            l0[i * n + j] = prng_f64(&rng) * scale;
        }
        l0[i * n + i] = 1.5 + 0.5 * fabs(prng_f64(&rng));
    }
    double *g = (double *)malloc(n * n * sizeof(double));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n, (int)n,
                1.0, l0, (int)n, l0, (int)n, 0.0, g, (int)n);
    const size_t idx = fail_k - 1u;
    const double d = l0[idx * n + idx];
    g[idx * n + idx] -= 4.0 * d * d;
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            a[i * lda + j] = 0.5 * (g[i * n + j] + g[j * n + i]);
        }
    }
    free(g);
    free(l0);
}

static void make_non_spd_f32(float *a, size_t n, size_t lda, size_t fail_k,
                             uint64_t seed)
{
    double *ad = (double *)malloc(n * n * sizeof(double));
    make_non_spd_f64(ad, n, n, fail_k, seed);
    fill_nan_f32(a, n * lda);
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            a[i * lda + j] = (float)ad[i * n + j];
        }
    }
    free(ad);
}

// Builds a diagonally dominant matrix with permuted rows whose column (fail_k-1)
// is identically zero, guaranteeing exact zero pivot at 1-based fail_k while
// exercising non-trivial row pivoting and remaining-column completion.
static void make_singular_f64(double *a, size_t n, size_t lda, size_t fail_k,
                              uint64_t seed)
{
    prng rng = {seed ? seed : 1ULL};
    fill_nan_f64(a, n * lda);
    size_t *perm = (size_t *)malloc(n * sizeof(size_t));
    for (size_t i = 0u; i < n; i++) {
        perm[i] = i;
    }
    for (size_t i = n; i > 1u; i--) {
        size_t j = (size_t)(prng_u64(&rng) % i);
        size_t tmp = perm[i - 1u];
        perm[i - 1u] = perm[j];
        perm[j] = tmp;
    }
    const double scale = 0.05 / (double)(n > 1u ? n : 1u);
    for (size_t i = 0u; i < n; i++) {
        const size_t dst_r = perm[i];
        for (size_t j = 0u; j < n; j++) {
            if (j == fail_k - 1u) {
                a[dst_r * lda + j] = 0.0;
            } else if (i == j) {
                a[dst_r * lda + j] = 10.0 + fabs(prng_f64(&rng));
            } else {
                a[dst_r * lda + j] = prng_f64(&rng) * scale;
            }
        }
    }
    free(perm);
}

static void make_singular_f32(float *a, size_t n, size_t lda, size_t fail_k,
                              uint64_t seed)
{
    double *ad = (double *)malloc(n * n * sizeof(double));
    make_singular_f64(ad, n, n, fail_k, seed);
    fill_nan_f32(a, n * lda);
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            a[i * lda + j] = (float)ad[i * n + j];
        }
    }
    free(ad);
}

// ---------------------------------------------------------------------------
// Exact Infinity-Norm Backward Residual Evaluators (double accumulation)
// ---------------------------------------------------------------------------

static double mat_inf_norm_f64(const double *a, size_t m, size_t n, size_t lda)
{
    double mx = 0.0;
    for (size_t i = 0u; i < m; i++) {
        double sum = 0.0;
        for (size_t j = 0u; j < n; j++) {
            double v = fabs(a[i * lda + j]);
            if (!isfinite(v)) {
                return INFINITY;
            }
            sum += v;
        }
        if (sum > mx) {
            mx = sum;
        }
    }
    return mx;
}

static double trsm_residual_f64(bm_lapack_side side, bm_lapack_uplo uplo,
                                bm_lapack_trans trans, bm_lapack_diag diag,
                                size_t m, size_t n, double alpha,
                                const double *a, size_t lda,
                                const double *b_orig, size_t ldb_orig,
                                const double *x, size_t ldx, double eps)
{
    if (alpha == 0.0) {
        for (size_t i = 0u; i < m; i++) {
            for (size_t j = 0u; j < n; j++) {
                if (x[i * ldx + j] != 0.0) {
                    return INFINITY;
                }
            }
        }
        return 0.0;
    }
    const size_t adim = (side == BM_LAPACK_LEFT) ? m : n;
    double *at = (double *)calloc(adim * adim, sizeof(double));
    double *xd = (double *)malloc(m * n * sizeof(double));
    double *prod = (double *)malloc(m * n * sizeof(double));
    for (size_t i = 0u; i < adim; i++) {
        for (size_t j = 0u; j < adim; j++) {
            const int in_tri =
                (uplo == BM_LAPACK_LOWER) ? (j <= i) : (j >= i);
            if (!in_tri) {
                continue;
            }
            double v = (i == j && diag == BM_LAPACK_UNIT) ? 1.0
                                                          : a[i * lda + j];
            if (trans == BM_LAPACK_NO_TRANS) {
                at[i * adim + j] = v;
            } else {
                at[j * adim + i] = v;
            }
        }
    }
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            xd[i * n + j] = x[i * ldx + j];
        }
    }
    if (side == BM_LAPACK_LEFT) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                    (int)m, 1.0, at, (int)m, xd, (int)n, 0.0, prod, (int)n);
    } else {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                    (int)n, 1.0, xd, (int)n, at, (int)n, 0.0, prod, (int)n);
    }
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            prod[i * n + j] -= alpha * b_orig[i * ldb_orig + j];
        }
    }
    const double nr = mat_inf_norm_f64(prod, m, n, n);
    const double na = mat_inf_norm_f64(at, adim, adim, adim);
    const double nx = mat_inf_norm_f64(xd, m, n, n);
    free(prod);
    free(xd);
    free(at);
    const double denom = (double)adim * na * nx * eps;
    return denom > 0.0 ? (nr / denom) : (nr == 0.0 ? 0.0 : INFINITY);
}

static double trsm_residual_f32(bm_lapack_side side, bm_lapack_uplo uplo,
                                bm_lapack_trans trans, bm_lapack_diag diag,
                                size_t m, size_t n, float alpha, const float *a,
                                size_t lda, const float *b_orig,
                                size_t ldb_orig, const float *x, size_t ldx)
{
    const size_t adim = (side == BM_LAPACK_LEFT) ? m : n;
    double *ad = (double *)malloc(adim * adim * sizeof(double));
    double *bd = (double *)malloc(m * n * sizeof(double));
    double *xd = (double *)malloc(m * n * sizeof(double));
    for (size_t i = 0u; i < adim; i++) {
        for (size_t j = 0u; j < adim; j++) {
            ad[i * adim + j] = (double)a[i * lda + j];
        }
    }
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            bd[i * n + j] = (double)b_orig[i * ldb_orig + j];
            xd[i * n + j] = (double)x[i * ldx + j];
        }
    }
    const double res =
        trsm_residual_f64(side, uplo, trans, diag, m, n, (double)alpha, ad,
                          adim, bd, n, xd, n, ldexp(1.0, -23));
    free(xd);
    free(bd);
    free(ad);
    return res;
}

static double potrf_residual_f64(bm_lapack_uplo uplo, size_t n,
                                 const double *orig, size_t ld_orig,
                                 const double *fac, size_t ld_fac, double eps)
{
    double *t = (double *)calloc(n * n, sizeof(double));
    double *prod = (double *)malloc(n * n * sizeof(double));
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            const int in_tri =
                (uplo == BM_LAPACK_LOWER) ? (j <= i) : (j >= i);
            if (in_tri) {
                t[i * n + j] = fac[i * ld_fac + j];
            }
        }
    }
    if (uplo == BM_LAPACK_LOWER) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n,
                    (int)n, 1.0, t, (int)n, t, (int)n, 0.0, prod, (int)n);
    } else {
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n,
                    (int)n, 1.0, t, (int)n, t, (int)n, 0.0, prod, (int)n);
    }
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            prod[i * n + j] -= orig[i * ld_orig + j];
        }
    }
    const double nr = mat_inf_norm_f64(prod, n, n, n);
    const double na = mat_inf_norm_f64(orig, n, n, ld_orig);
    free(prod);
    free(t);
    const double denom = (double)n * na * eps;
    return denom > 0.0 ? (nr / denom) : (nr == 0.0 ? 0.0 : INFINITY);
}

static double potrf_residual_f32(bm_lapack_uplo uplo, size_t n,
                                 const float *orig, size_t ld_orig,
                                 const float *fac, size_t ld_fac)
{
    double *od = (double *)malloc(n * n * sizeof(double));
    double *fd = (double *)malloc(n * n * sizeof(double));
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            od[i * n + j] = (double)orig[i * ld_orig + j];
            fd[i * n + j] = (double)fac[i * ld_fac + j];
        }
    }
    const double res =
        potrf_residual_f64(uplo, n, od, n, fd, n, ldexp(1.0, -23));
    free(fd);
    free(od);
    return res;
}

static int opposite_tri_equal_f64(bm_lapack_uplo uplo, size_t n,
                                  const double *orig, size_t ld_orig,
                                  const double *fac, size_t ld_fac)
{
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            const int opp = (uplo == BM_LAPACK_LOWER) ? (j > i) : (j < i);
            if (opp && memcmp(&orig[i * ld_orig + j], &fac[i * ld_fac + j],
                              sizeof(double)) != 0) {
                return 0;
            }
        }
    }
    return 1;
}

static int opposite_tri_equal_f32(bm_lapack_uplo uplo, size_t n,
                                  const float *orig, size_t ld_orig,
                                  const float *fac, size_t ld_fac)
{
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            const int opp = (uplo == BM_LAPACK_LOWER) ? (j > i) : (j < i);
            if (opp && memcmp(&orig[i * ld_orig + j], &fac[i * ld_fac + j],
                              sizeof(float)) != 0) {
                return 0;
            }
        }
    }
    return 1;
}

static double getrf_residual_f64(size_t m, size_t n, const double *orig,
                                 size_t ld_orig, const double *fac,
                                 size_t ld_fac, const int32_t *ipiv, double eps)
{
    const size_t k = m < n ? m : n;
    for (size_t i = 0u; i < k; i++) {
        if (ipiv[i] < 0 || (size_t)ipiv[i] >= m) {
            return INFINITY;
        }
    }
    double *pa = (double *)malloc(m * n * sizeof(double));
    for (size_t i = 0u; i < m; i++) {
        memcpy(pa + i * n, orig + i * ld_orig, n * sizeof(double));
    }
    for (size_t i = 0u; i < k; i++) {
        const size_t p = (size_t)ipiv[i];
        if (p != i) {
            for (size_t j = 0u; j < n; j++) {
                double t = pa[i * n + j];
                pa[i * n + j] = pa[p * n + j];
                pa[p * n + j] = t;
            }
        }
    }
    double *lm = (double *)calloc(m * k, sizeof(double));
    double *um = (double *)calloc(k * n, sizeof(double));
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < k; j++) {
            if (i == j) {
                lm[i * k + j] = 1.0;
            } else if (i > j) {
                lm[i * k + j] = fac[i * ld_fac + j];
            }
        }
    }
    for (size_t i = 0u; i < k; i++) {
        for (size_t j = i; j < n; j++) {
            um[i * n + j] = fac[i * ld_fac + j];
        }
    }
    double *prod = (double *)malloc(m * n * sizeof(double));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                (int)k, 1.0, lm, (int)k, um, (int)n, 0.0, prod, (int)n);
    for (size_t i = 0u; i < m * n; i++) {
        prod[i] -= pa[i];
    }
    const double nr = mat_inf_norm_f64(prod, m, n, n);
    const double na = mat_inf_norm_f64(orig, m, n, ld_orig);
    free(prod);
    free(um);
    free(lm);
    free(pa);
    const size_t dim = m > n ? m : n;
    const double denom = (double)dim * na * eps;
    return denom > 0.0 ? (nr / denom) : (nr == 0.0 ? 0.0 : INFINITY);
}

static double getrf_residual_f32(size_t m, size_t n, const float *orig,
                                 size_t ld_orig, const float *fac,
                                 size_t ld_fac, const int32_t *ipiv)
{
    double *od = (double *)malloc(m * n * sizeof(double));
    double *fd = (double *)malloc(m * n * sizeof(double));
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            od[i * n + j] = (double)orig[i * ld_orig + j];
            fd[i * n + j] = (double)fac[i * ld_fac + j];
        }
    }
    const double res =
        getrf_residual_f64(m, n, od, n, fd, n, ipiv, ldexp(1.0, -23));
    free(fd);
    free(od);
    return res;
}

static double solve_residual_f64(bm_lapack_trans trans, size_t n, size_t nrhs,
                                 const double *a_orig, size_t lda,
                                 const double *b_orig, size_t ldb,
                                 const double *x, size_t ldx, double eps)
{
    double *ad = (double *)malloc(n * n * sizeof(double));
    double *xd = (double *)malloc(n * nrhs * sizeof(double));
    double *prod = (double *)malloc(n * nrhs * sizeof(double));
    for (size_t i = 0u; i < n; i++) {
        memcpy(ad + i * n, a_orig + i * lda, n * sizeof(double));
        memcpy(xd + i * nrhs, x + i * ldx, nrhs * sizeof(double));
    }
    cblas_dgemm(CblasRowMajor,
                trans == BM_LAPACK_TRANS ? CblasTrans : CblasNoTrans,
                CblasNoTrans, (int)n, (int)nrhs, (int)n, 1.0, ad, (int)n, xd,
                (int)nrhs, 0.0, prod, (int)nrhs);
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < nrhs; j++) {
            prod[i * nrhs + j] -= b_orig[i * ldb + j];
        }
    }
    const double nr = mat_inf_norm_f64(prod, n, nrhs, nrhs);
    const double na = mat_inf_norm_f64(ad, n, n, n);
    const double nx = mat_inf_norm_f64(xd, n, nrhs, nrhs);
    free(prod);
    free(xd);
    free(ad);
    const double denom = (double)n * na * nx * eps;
    return denom > 0.0 ? (nr / denom) : (nr == 0.0 ? 0.0 : INFINITY);
}

static double solve_residual_f32(bm_lapack_trans trans, size_t n, size_t nrhs,
                                 const float *a_orig, size_t lda,
                                 const float *b_orig, size_t ldb,
                                 const float *x, size_t ldx)
{
    double *ad = (double *)malloc(n * n * sizeof(double));
    double *bd = (double *)malloc(n * nrhs * sizeof(double));
    double *xd = (double *)malloc(n * nrhs * sizeof(double));
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            ad[i * n + j] = (double)a_orig[i * lda + j];
        }
        for (size_t j = 0u; j < nrhs; j++) {
            bd[i * nrhs + j] = (double)b_orig[i * ldb + j];
            xd[i * nrhs + j] = (double)x[i * ldx + j];
        }
    }
    const double res = solve_residual_f64(trans, n, nrhs, ad, n, bd, nrhs, xd,
                                          nrhs, ldexp(1.0, -23));
    free(xd);
    free(bd);
    free(ad);
    return res;
}

// ---------------------------------------------------------------------------
// Non-HW Tests (CPU SME2 + NEON FP64/FP32 + Validation + Accelerate Parity)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    double d1[4] = {1.0, 0.0, 0.0, 1.0};
    float f1[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    int32_t ipiv[2] = {0, 1};
    int32_t info = -99;

    CHECK(bm_gpu_lapack_supports(BM_LAPACK_F32, BM_LAPACK_GPU) == BM_OK,
          "F32 GPU must be supported");
    CHECK(bm_gpu_lapack_supports(BM_LAPACK_F32, BM_LAPACK_HETERO) == BM_OK,
          "F32 HETERO must be supported");
    CHECK(bm_gpu_lapack_supports(BM_LAPACK_F64, BM_LAPACK_CPU) == BM_OK,
          "F64 CPU must be supported");
    CHECK(bm_gpu_lapack_supports(BM_LAPACK_F64, BM_LAPACK_AUTO) == BM_OK,
          "F64 AUTO must be supported");
    CHECK(bm_gpu_lapack_supports(BM_LAPACK_F64, BM_LAPACK_GPU) ==
              BM_ERR_UNSUPPORTED,
          "F64 GPU must return BM_ERR_UNSUPPORTED");
    CHECK(bm_gpu_lapack_supports(BM_LAPACK_F64, BM_LAPACK_HETERO) ==
              BM_ERR_UNSUPPORTED,
          "F64 HETERO must return BM_ERR_UNSUPPORTED");
    CHECK(bm_gpu_lapack_supports((bm_lapack_dtype)99, BM_LAPACK_AUTO) ==
              BM_ERR_ARG,
          "invalid dtype must return BM_ERR_ARG");
    CHECK(bm_gpu_lapack_supports(BM_LAPACK_F32, (bm_lapack_exec)99) ==
              BM_ERR_ARG,
          "invalid exec must return BM_ERR_ARG");

    CHECK(bm_cpu_dtrsm((bm_lapack_side)9, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                       BM_LAPACK_NON_UNIT, 2, 2, 1.0, d1, 2, d1, 2,
                       0) == BM_ERR_ARG,
          "invalid side");
    CHECK(bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                       BM_LAPACK_NON_UNIT, 2, 2, 1.0, d1, 1, d1, 2,
                       0) == BM_ERR_ARG,
          "lda < m");
    CHECK(bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                       BM_LAPACK_NON_UNIT, 2, 2, 1.0, NULL, 2, d1, 2,
                       0) == BM_ERR_ARG,
          "NULL A");
    CHECK(bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                       BM_LAPACK_NON_UNIT, 0, 2, 1.0, NULL, 0, NULL, 2,
                       0) == BM_OK,
          "m == 0 no-op");
    CHECK(bm_cpu_strsm(BM_LAPACK_RIGHT, BM_LAPACK_UPPER, BM_LAPACK_TRANS,
                       BM_LAPACK_UNIT, 2, 2, 1.0f, f1, 2, f1, SIZE_MAX,
                       0) == BM_ERR_ARG,
          "ldb overflow");

    CHECK(bm_cpu_dpotrf((bm_lapack_uplo)7, 2, d1, 2, &info, 0) == BM_ERR_ARG,
          "invalid uplo");
    CHECK(bm_cpu_dpotrf(BM_LAPACK_LOWER, 2, d1, 1, &info, 0) == BM_ERR_ARG,
          "potrf lda < n");
    CHECK(bm_cpu_dpotrf(BM_LAPACK_LOWER, 0, NULL, 0, &info, 0) == BM_OK &&
              info == 0,
          "potrf n == 0");
    CHECK(bm_cpu_spotrf(BM_LAPACK_UPPER, 0, NULL, 0, &info, 0) == BM_OK &&
              info == 0,
          "spotrf n == 0");
    CHECK(bm_cpu_dpotrs(BM_LAPACK_LOWER, 2, 2, NULL, 2, d1, 2, 0) == BM_ERR_ARG,
          "potrs NULL A");

    CHECK(bm_cpu_dgetrf(2, 2, d1, 2, NULL, &info, 0) == BM_ERR_ARG,
          "getrf NULL ipiv");
    CHECK(bm_cpu_sgetrf(0, 2, NULL, 2, NULL, &info, 0) == BM_OK && info == 0,
          "sgetrf m == 0");
    int32_t bad_ipiv[2] = {0, 5};
    CHECK(bm_cpu_dgetrs(BM_LAPACK_NO_TRANS, 2, 2, d1, 2, bad_ipiv, d1, 2,
                        0) == BM_ERR_ARG,
          "getrs out-of-range ipiv");
    int32_t neg_ipiv[2] = {-1, 0};
    CHECK(bm_cpu_sgetrs(BM_LAPACK_TRANS, 2, 2, f1, 2, neg_ipiv, f1, 2,
                        0) == BM_ERR_ARG,
          "sgetrs negative ipiv");
    CHECK(bm_cpu_dgetrs(BM_LAPACK_NO_TRANS, 2, 2, d1, 2, ipiv, NULL, 2,
                        0) == BM_ERR_ARG,
          "getrs NULL B");
    CHECK(bm_gpu_lapack_set_split(NULL, 0.5f) == BM_ERR_ARG,
          "set_split NULL handle");
}

static void test_cpu_trsm_all_modes(void)
{
    const double eps64 = ldexp(1.0, -52);
    const double alphas[] = {0.0, 1.0, -1.0, 2.5};
    const size_t dims[] = {1,  2,  3,  7,   15,  16,  17,  31,  32,  33,
                           63, 64, 65, 127, 128, 129, 255, 257, 513};
    const size_t ndims = sizeof(dims) / sizeof(dims[0]);

    // Exhaustive 16-mode sweep on representative odd/blocked sizes (both FP64 & FP32).
    const size_t mode_shapes[][2] = {{17, 23}, {65, 73}, {129, 131}};
    for (size_t s = 0u; s < 3u; s++) {
        const size_t m = mode_shapes[s][0];
        const size_t n = mode_shapes[s][1];
        for (int side = 0; side < 2; side++) {
            const size_t adim = side == BM_LAPACK_LEFT ? m : n;
            const size_t lda = adim + 13u;
            const size_t ldb = n + 11u;
            double *ad = (double *)malloc(adim * lda * sizeof(double));
            double *bd_orig = (double *)malloc(m * ldb * sizeof(double));
            double *bd = (double *)malloc(m * ldb * sizeof(double));
            float *af = (float *)malloc(adim * lda * sizeof(float));
            float *bf_orig = (float *)malloc(m * ldb * sizeof(float));
            float *bf = (float *)malloc(m * ldb * sizeof(float));

            for (int uplo = 0; uplo < 2; uplo++) {
                for (int trans = 0; trans < 2; trans++) {
                    for (int diag = 0; diag < 2; diag++) {
                        uint64_t seed = 1000u + s * 100u + (uint64_t)(side * 8 +
                                        uplo * 4 + trans * 2 + diag);
                        make_tri_f64(ad, adim, lda, (bm_lapack_uplo)uplo,
                                     (bm_lapack_diag)diag, seed);
                        make_general_f64(bd_orig, m, n, ldb, seed + 5000u);
                        make_tri_f32(af, adim, lda, (bm_lapack_uplo)uplo,
                                     (bm_lapack_diag)diag, seed + 9000u);
                        make_general_f32(bf_orig, m, n, ldb, seed + 14000u);

                        for (size_t ai = 0u; ai < 4u; ai++) {
                            const double alpha = alphas[ai];
                            memcpy(bd, bd_orig, m * ldb * sizeof(double));
                            bm_status st = bm_cpu_dtrsm(
                                (bm_lapack_side)side, (bm_lapack_uplo)uplo,
                                (bm_lapack_trans)trans, (bm_lapack_diag)diag, m,
                                n, alpha, ad, lda, bd, ldb, 0u);
                            CHECK(st == BM_OK, "dtrsm status=%d", st);
                            CHECK(check_guard_nan_f64(bd, m, n, ldb),
                                  "dtrsm overwrote guard cols");
                            double r64 = trsm_residual_f64(
                                (bm_lapack_side)side, (bm_lapack_uplo)uplo,
                                (bm_lapack_trans)trans, (bm_lapack_diag)diag, m,
                                n, alpha, ad, lda, bd_orig, ldb, bd, ldb,
                                eps64);
                            CHECK(r64 <= 10.0,
                                  "dtrsm %zux%zu s=%d u=%d t=%d d=%d a=%.1f "
                                  "res=%.3g",
                                  m, n, side, uplo, trans, diag, alpha, r64);

                            memcpy(bf, bf_orig, m * ldb * sizeof(float));
                            st = bm_cpu_strsm(
                                (bm_lapack_side)side, (bm_lapack_uplo)uplo,
                                (bm_lapack_trans)trans, (bm_lapack_diag)diag, m,
                                n, (float)alpha, af, lda, bf, ldb, 0u);
                            CHECK(st == BM_OK, "strsm status=%d", st);
                            CHECK(check_guard_nan_f32(bf, m, n, ldb),
                                  "strsm overwrote guard cols");
                            double r32 = trsm_residual_f32(
                                (bm_lapack_side)side, (bm_lapack_uplo)uplo,
                                (bm_lapack_trans)trans, (bm_lapack_diag)diag, m,
                                n, (float)alpha, af, lda, bf_orig, ldb, bf,
                                ldb);
                            CHECK(r32 <= 10.0,
                                  "strsm %zux%zu s=%d u=%d t=%d d=%d a=%.1f "
                                  "res=%.3g",
                                  m, n, side, uplo, trans, diag, alpha, r32);
                        }
                    }
                }
            }
            free(bf);
            free(bf_orig);
            free(af);
            free(bd);
            free(bd_orig);
            free(ad);
        }
    }

    // Odd/prime dimension sweep up to 513 + 1-thread vs multi-thread check.
    for (size_t di = 0u; di < ndims; di++) {
        const size_t m = dims[di];
        const size_t n = dims[(di + 5u) % ndims];
        const bm_lapack_side side = (di & 1u) ? BM_LAPACK_RIGHT : BM_LAPACK_LEFT;
        const bm_lapack_uplo uplo = (di & 2u) ? BM_LAPACK_UPPER : BM_LAPACK_LOWER;
        const bm_lapack_trans trans =
            (di & 4u) ? BM_LAPACK_TRANS : BM_LAPACK_NO_TRANS;
        const bm_lapack_diag diag =
            (di & 8u) ? BM_LAPACK_UNIT : BM_LAPACK_NON_UNIT;
        const size_t adim = side == BM_LAPACK_LEFT ? m : n;
        const size_t lda = adim + 7u;
        const size_t ldb = n + 9u;

        double *ad = (double *)malloc(adim * lda * sizeof(double));
        double *bd0 = (double *)malloc(m * ldb * sizeof(double));
        double *bd = (double *)malloc(m * ldb * sizeof(double));
        make_tri_f64(ad, adim, lda, uplo, diag, 20000u + di);
        make_general_f64(bd0, m, n, ldb, 21000u + di);
        memcpy(bd, bd0, m * ldb * sizeof(double));
        CHECK(bm_cpu_dtrsm(side, uplo, trans, diag, m, n, 1.5, ad, lda, bd, ldb,
                           0u) == BM_OK,
              "dtrsm odd %zux%zu", m, n);
        CHECK(check_guard_nan_f64(bd, m, n, ldb), "dtrsm odd guard");
        double r64 = trsm_residual_f64(side, uplo, trans, diag, m, n, 1.5, ad,
                                       lda, bd0, ldb, bd, ldb, eps64);
        CHECK(r64 <= 10.0, "dtrsm odd %zux%zu res=%.3g", m, n, r64);
        free(bd);
        free(bd0);
        free(ad);

        float *af = (float *)malloc(adim * lda * sizeof(float));
        float *bf0 = (float *)malloc(m * ldb * sizeof(float));
        float *bf = (float *)malloc(m * ldb * sizeof(float));
        make_tri_f32(af, adim, lda, uplo, diag, 22000u + di);
        make_general_f32(bf0, m, n, ldb, 23000u + di);
        memcpy(bf, bf0, m * ldb * sizeof(float));
        CHECK(bm_cpu_strsm(side, uplo, trans, diag, m, n, -1.25f, af, lda, bf,
                           ldb, 0u) == BM_OK,
              "strsm odd %zux%zu", m, n);
        CHECK(check_guard_nan_f32(bf, m, n, ldb), "strsm odd guard");
        double r32 = trsm_residual_f32(side, uplo, trans, diag, m, n, -1.25f,
                                       af, lda, bf0, ldb, bf, ldb);
        CHECK(r32 <= 10.0, "strsm odd %zux%zu res=%.3g", m, n, r32);
        free(bf);
        free(bf0);
        free(af);
    }
}

static void test_cpu_potrf_potrs(void)
{
    const double eps64 = ldexp(1.0, -52);
    const size_t dims[] = {1,  2,  3,  7,   15,  16,  17,  31,  32,  33,
                           63, 64, 65, 127, 128, 129, 255, 257, 513};
    const size_t ndims = sizeof(dims) / sizeof(dims[0]);

    for (size_t di = 0u; di < ndims; di++) {
        const size_t n = dims[di];
        const size_t lda = n + 11u;
        const size_t nrhs = (di % 3u == 0u) ? 1u : ((di % 3u == 1u) ? 7u : 65u);
        const size_t ldb = nrhs + 9u;

        for (int uplo = 0; uplo < 2; uplo++) {
            // FP64 well-conditioned + ill-conditioned (cond ~ 1e6 at n == 129).
            const double cond64 = (n == 129u) ? 1.0e6 : 1.0;
            double *a0 = (double *)malloc(n * lda * sizeof(double));
            double *a = (double *)malloc(n * lda * sizeof(double));
            double *b0 = (double *)malloc(n * ldb * sizeof(double));
            double *b = (double *)malloc(n * ldb * sizeof(double));
            make_spd_f64(a0, n, lda, 2.0, cond64, 30000u + di * 2u + uplo);
            memcpy(a, a0, n * lda * sizeof(double));
            int32_t info = -1;
            CHECK(bm_cpu_dpotrf((bm_lapack_uplo)uplo, n, a, lda, &info, 0u) ==
                      BM_OK,
                  "dpotrf n=%zu u=%d", n, uplo);
            CHECK(info == 0, "dpotrf n=%zu u=%d info=%d", n, uplo, info);
            CHECK(check_guard_nan_f64(a, n, n, lda), "dpotrf guard n=%zu", n);
            CHECK(opposite_tri_equal_f64((bm_lapack_uplo)uplo, n, a0, lda, a,
                                         lda),
                  "dpotrf modified opposite triangle n=%zu u=%d", n, uplo);
            double r64 =
                potrf_residual_f64((bm_lapack_uplo)uplo, n, a0, lda, a, lda,
                                   eps64);
            CHECK(r64 <= 10.0, "dpotrf n=%zu u=%d res=%.3g", n, uplo, r64);

            make_general_f64(b0, n, nrhs, ldb, 31000u + di * 2u + uplo);
            memcpy(b, b0, n * ldb * sizeof(double));
            CHECK(bm_cpu_dpotrs((bm_lapack_uplo)uplo, n, nrhs, a, lda, b, ldb,
                                0u) == BM_OK,
                  "dpotrs n=%zu", n);
            CHECK(check_guard_nan_f64(b, n, nrhs, ldb), "dpotrs guard");
            double rs64 =
                solve_residual_f64(BM_LAPACK_NO_TRANS, n, nrhs, a0, lda, b0,
                                   ldb, b, ldb, eps64);
            CHECK(rs64 <= 20.0, "dpotrs n=%zu u=%d res=%.3g", n, uplo, rs64);
            free(b);
            free(b0);
            free(a);
            free(a0);

            // FP32 well-conditioned + ill-conditioned (cond ~ 1e3 at n == 129).
            const double cond32 = (n == 129u) ? 1.0e3 : 1.0;
            float *fa0 = (float *)malloc(n * lda * sizeof(float));
            float *fa = (float *)malloc(n * lda * sizeof(float));
            float *fb0 = (float *)malloc(n * ldb * sizeof(float));
            float *fb = (float *)malloc(n * ldb * sizeof(float));
            make_spd_f32(fa0, n, lda, 2.0, cond32, 32000u + di * 2u + uplo);
            memcpy(fa, fa0, n * lda * sizeof(float));
            info = -1;
            CHECK(bm_cpu_spotrf((bm_lapack_uplo)uplo, n, fa, lda, &info, 0u) ==
                      BM_OK,
                  "spotrf n=%zu u=%d", n, uplo);
            CHECK(info == 0, "spotrf n=%zu u=%d info=%d", n, uplo, info);
            CHECK(check_guard_nan_f32(fa, n, n, lda), "spotrf guard n=%zu", n);
            CHECK(opposite_tri_equal_f32((bm_lapack_uplo)uplo, n, fa0, lda, fa,
                                         lda),
                  "spotrf modified opposite triangle n=%zu u=%d", n, uplo);
            double r32 =
                potrf_residual_f32((bm_lapack_uplo)uplo, n, fa0, lda, fa, lda);
            CHECK(r32 <= 10.0, "spotrf n=%zu u=%d res=%.3g", n, uplo, r32);

            make_general_f32(fb0, n, nrhs, ldb, 33000u + di * 2u + uplo);
            memcpy(fb, fb0, n * ldb * sizeof(float));
            CHECK(bm_cpu_spotrs((bm_lapack_uplo)uplo, n, nrhs, fa, lda, fb, ldb,
                                0u) == BM_OK,
                  "spotrs n=%zu", n);
            CHECK(check_guard_nan_f32(fb, n, nrhs, ldb), "spotrs guard");
            double rs32 =
                solve_residual_f32(BM_LAPACK_NO_TRANS, n, nrhs, fa0, lda, fb0,
                                   ldb, fb, ldb);
            CHECK(rs32 <= 20.0, "spotrs n=%zu u=%d res=%.3g", n, uplo, rs32);
            free(fb);
            free(fb0);
            free(fa);
            free(fa0);
        }
    }

    // Non-SPD minor detection at k = 1, 17, 64, 129, n (both FP64 & FP32, L & U).
    const size_t n_bad = 193u;
    const size_t fail_ks[] = {1u, 17u, 64u, 129u, n_bad};
    const size_t lda_bad = n_bad + 7u;
    double *ad = (double *)malloc(n_bad * lda_bad * sizeof(double));
    float *af = (float *)malloc(n_bad * lda_bad * sizeof(float));
    for (size_t fi = 0u; fi < 5u; fi++) {
        const size_t fk = fail_ks[fi];
        for (int uplo = 0; uplo < 2; uplo++) {
            make_non_spd_f64(ad, n_bad, lda_bad, fk, 35000u + fi * 2u + uplo);
            int32_t info = 0;
            CHECK(bm_cpu_dpotrf((bm_lapack_uplo)uplo, n_bad, ad, lda_bad, &info,
                                0u) == BM_OK,
                  "dpotrf non-spd status");
            CHECK(info == (int32_t)fk,
                  "dpotrf non-spd u=%d expected info=%zu got %d", uplo, fk,
                  info);
            for (size_t r = 0u; r < n_bad; r++) {
                for (size_t c = 0u; c < n_bad; c++) {
                    CHECK(!isnan(ad[r * lda_bad + c]),
                          "dpotrf non-spd NaN at (%zu,%zu)", r, c);
                }
            }

            make_non_spd_f32(af, n_bad, lda_bad, fk, 36000u + fi * 2u + uplo);
            info = 0;
            CHECK(bm_cpu_spotrf((bm_lapack_uplo)uplo, n_bad, af, lda_bad, &info,
                                0u) == BM_OK,
                  "spotrf non-spd status");
            CHECK(info == (int32_t)fk,
                  "spotrf non-spd u=%d expected info=%zu got %d", uplo, fk,
                  info);
            for (size_t r = 0u; r < n_bad; r++) {
                for (size_t c = 0u; c < n_bad; c++) {
                    CHECK(!isnan(af[r * lda_bad + c]),
                          "spotrf non-spd NaN at (%zu,%zu)", r, c);
                }
            }
        }
    }
    free(af);
    free(ad);
}

static void test_cpu_getrf_getrs(void)
{
    const double eps64 = ldexp(1.0, -52);
    const size_t sq_dims[] = {1,  2,  3,  7,   15,  16,  17,  31,  32,  33,
                              63, 64, 65, 127, 128, 129, 255, 257, 513};
    const size_t nsq = sizeof(sq_dims) / sizeof(sq_dims[0]);

    for (size_t di = 0u; di < nsq; di++) {
        const size_t n = sq_dims[di];
        const size_t lda = n + 13u;
        const size_t nrhs = (di % 3u == 0u) ? 1u : ((di % 3u == 1u) ? 7u : 65u);
        const size_t ldb = nrhs + 7u;

        // FP64 GETRF + GETRS (NO_TRANS & TRANS)
        double *a0 = (double *)malloc(n * lda * sizeof(double));
        double *a = (double *)malloc(n * lda * sizeof(double));
        double *b0 = (double *)malloc(n * ldb * sizeof(double));
        double *b = (double *)malloc(n * ldb * sizeof(double));
        int32_t *ipiv = (int32_t *)malloc(n * sizeof(int32_t));
        make_general_f64(a0, n, n, lda, 40000u + di);
        for (size_t i = 0u; i < n; i++) {
            a0[i * lda + i] += 0.5;
        }
        memcpy(a, a0, n * lda * sizeof(double));
        int32_t info = -1;
        CHECK(bm_cpu_dgetrf(n, n, a, lda, ipiv, &info, 0u) == BM_OK,
              "dgetrf n=%zu", n);
        CHECK(info == 0, "dgetrf n=%zu info=%d", n, info);
        CHECK(check_guard_nan_f64(a, n, n, lda), "dgetrf guard n=%zu", n);
        double r64 = getrf_residual_f64(n, n, a0, lda, a, lda, ipiv, eps64);
        CHECK(r64 <= 20.0, "dgetrf n=%zu res=%.3g", n, r64);

        make_general_f64(b0, n, nrhs, ldb, 41000u + di);
        for (int tr = 0; tr < 2; tr++) {
            memcpy(b, b0, n * ldb * sizeof(double));
            CHECK(bm_cpu_dgetrs((bm_lapack_trans)tr, n, nrhs, a, lda, ipiv, b,
                                ldb, 0u) == BM_OK,
                  "dgetrs n=%zu tr=%d", n, tr);
            CHECK(check_guard_nan_f64(b, n, nrhs, ldb), "dgetrs guard");
            double rs64 = solve_residual_f64((bm_lapack_trans)tr, n, nrhs, a0,
                                             lda, b0, ldb, b, ldb, eps64);
            CHECK(rs64 <= 20.0, "dgetrs n=%zu tr=%d res=%.3g", n, tr, rs64);
        }
        free(ipiv);
        free(b);
        free(b0);
        free(a);
        free(a0);

        // FP32 GETRF + GETRS (NO_TRANS & TRANS)
        float *fa0 = (float *)malloc(n * lda * sizeof(float));
        float *fa = (float *)malloc(n * lda * sizeof(float));
        float *fb0 = (float *)malloc(n * ldb * sizeof(float));
        float *fb = (float *)malloc(n * ldb * sizeof(float));
        ipiv = (int32_t *)malloc(n * sizeof(int32_t));
        make_general_f32(fa0, n, n, lda, 42000u + di);
        for (size_t i = 0u; i < n; i++) {
            fa0[i * lda + i] += 0.5f;
        }
        memcpy(fa, fa0, n * lda * sizeof(float));
        info = -1;
        CHECK(bm_cpu_sgetrf(n, n, fa, lda, ipiv, &info, 0u) == BM_OK,
              "sgetrf n=%zu", n);
        CHECK(info == 0, "sgetrf n=%zu info=%d", n, info);
        CHECK(check_guard_nan_f32(fa, n, n, lda), "sgetrf guard n=%zu", n);
        double r32 = getrf_residual_f32(n, n, fa0, lda, fa, lda, ipiv);
        CHECK(r32 <= 20.0, "sgetrf n=%zu res=%.3g", n, r32);

        make_general_f32(fb0, n, nrhs, ldb, 43000u + di);
        for (int tr = 0; tr < 2; tr++) {
            memcpy(fb, fb0, n * ldb * sizeof(float));
            CHECK(bm_cpu_sgetrs((bm_lapack_trans)tr, n, nrhs, fa, lda, ipiv, fb,
                                ldb, 0u) == BM_OK,
                  "sgetrs n=%zu tr=%d", n, tr);
            CHECK(check_guard_nan_f32(fb, n, nrhs, ldb), "sgetrs guard");
            double rs32 = solve_residual_f32((bm_lapack_trans)tr, n, nrhs, fa0,
                                             lda, fb0, ldb, fb, ldb);
            CHECK(rs32 <= 20.0, "sgetrs n=%zu tr=%d res=%.3g", n, tr, rs32);
        }
        free(ipiv);
        free(fb);
        free(fb0);
        free(fa);
        free(fa0);
    }

    // Rectangular M != N (tall M > N and wide M < N).
    const size_t rect[][2] = {
        {73, 17}, {17, 73}, {129, 33}, {33, 129}, {257, 65}, {65, 257}};
    for (size_t ri = 0u; ri < 6u; ri++) {
        const size_t m = rect[ri][0];
        const size_t n = rect[ri][1];
        const size_t k = m < n ? m : n;
        const size_t lda = n + 11u;
        int32_t *ipiv = (int32_t *)malloc(k * sizeof(int32_t));
        int32_t info = -1;

        double *a0 = (double *)malloc(m * lda * sizeof(double));
        double *a = (double *)malloc(m * lda * sizeof(double));
        make_general_f64(a0, m, n, lda, 44000u + ri);
        memcpy(a, a0, m * lda * sizeof(double));
        CHECK(bm_cpu_dgetrf(m, n, a, lda, ipiv, &info, 0u) == BM_OK,
              "dgetrf rect %zux%zu", m, n);
        CHECK(check_guard_nan_f64(a, m, n, lda), "dgetrf rect guard");
        double r64 = getrf_residual_f64(m, n, a0, lda, a, lda, ipiv, eps64);
        CHECK(r64 <= 20.0, "dgetrf rect %zux%zu res=%.3g", m, n, r64);
        free(a);
        free(a0);

        float *fa0 = (float *)malloc(m * lda * sizeof(float));
        float *fa = (float *)malloc(m * lda * sizeof(float));
        make_general_f32(fa0, m, n, lda, 45000u + ri);
        memcpy(fa, fa0, m * lda * sizeof(float));
        info = -1;
        CHECK(bm_cpu_sgetrf(m, n, fa, lda, ipiv, &info, 0u) == BM_OK,
              "sgetrf rect %zux%zu", m, n);
        CHECK(check_guard_nan_f32(fa, m, n, lda), "sgetrf rect guard");
        double r32 = getrf_residual_f32(m, n, fa0, lda, fa, lda, ipiv);
        CHECK(r32 <= 20.0, "sgetrf rect %zux%zu res=%.3g", m, n, r32);
        free(fa);
        free(fa0);
        free(ipiv);
    }

    // Exact zero-pivot singular detection (k = 1, 17, 64, 129, n) + completion.
    const size_t n_sing = 193u;
    const size_t lda_sing = n_sing + 7u;
    const size_t sing_ks[] = {1u, 17u, 64u, 129u, n_sing};
    int32_t *ipiv = (int32_t *)malloc(n_sing * sizeof(int32_t));
    double *ad0 = (double *)malloc(n_sing * lda_sing * sizeof(double));
    double *ad = (double *)malloc(n_sing * lda_sing * sizeof(double));
    float *af0 = (float *)malloc(n_sing * lda_sing * sizeof(float));
    float *af = (float *)malloc(n_sing * lda_sing * sizeof(float));
    for (size_t si = 0u; si < 5u; si++) {
        const size_t sk = sing_ks[si];
        make_singular_f64(ad0, n_sing, lda_sing, sk, 46000u + si);
        memcpy(ad, ad0, n_sing * lda_sing * sizeof(double));
        int32_t info = 0;
        CHECK(bm_cpu_dgetrf(n_sing, n_sing, ad, lda_sing, ipiv, &info, 0u) ==
                  BM_OK,
              "dgetrf singular");
        CHECK(info == (int32_t)sk, "dgetrf singular expected %zu got %d", sk,
              info);
        double r64 = getrf_residual_f64(n_sing, n_sing, ad0, lda_sing, ad,
                                        lda_sing, ipiv, eps64);
        CHECK(r64 <= 20.0, "dgetrf singular k=%zu res=%.3g", sk, r64);

        make_singular_f32(af0, n_sing, lda_sing, sk, 47000u + si);
        memcpy(af, af0, n_sing * lda_sing * sizeof(float));
        info = 0;
        CHECK(bm_cpu_sgetrf(n_sing, n_sing, af, lda_sing, ipiv, &info, 0u) ==
                  BM_OK,
              "sgetrf singular");
        CHECK(info == (int32_t)sk, "sgetrf singular expected %zu got %d", sk,
              info);
        double r32 = getrf_residual_f32(n_sing, n_sing, af0, lda_sing, af,
                                        lda_sing, ipiv);
        CHECK(r32 <= 20.0, "sgetrf singular k=%zu res=%.3g", sk, r32);
    }
    free(af);
    free(af0);
    free(ad);
    free(ad0);
    free(ipiv);
}

static void test_apple_accelerate_parity(void)
{
    const size_t sizes[] = {65u, 193u, 384u};
    for (size_t si = 0u; si < 3u; si++) {
        const size_t n = sizes[si];
        __LAPACK_int ni = (__LAPACK_int)n;
        __LAPACK_int ainfo = 0;

        // 1. FP64 POTRF parity against Accelerate $NEWLAPACK dpotrf_("U",...)
        //    (row-major lower == col-major upper!).
        double *ad0 = (double *)malloc(n * n * sizeof(double));
        double *ad_ours = (double *)malloc(n * n * sizeof(double));
        double *ad_ref = (double *)malloc(n * n * sizeof(double));
        make_spd_f64(ad0, n, n, 2.0, 1.0, 50000u + si);
        memcpy(ad_ours, ad0, n * n * sizeof(double));
        memcpy(ad_ref, ad0, n * n * sizeof(double));
        int32_t info = -1;
        CHECK(bm_cpu_dpotrf(BM_LAPACK_LOWER, n, ad_ours, n, &info, 0u) ==
                      BM_OK &&
                  info == 0,
              "dpotrf parity");
        char u_char = 'U';
        dpotrf_(&u_char, &ni, ad_ref, &ni, &ainfo);
        CHECK(ainfo == 0, "Accelerate dpotrf_ failed");
        double max_diff64 = 0.0;
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = 0u; j <= i; j++) {
                double d = fabs(ad_ours[i * n + j] - ad_ref[i * n + j]);
                if (d > max_diff64) {
                    max_diff64 = d;
                }
            }
        }
        CHECK(max_diff64 <= 1e-11 * (double)n,
              "dpotrf vs Accelerate max_diff=%.3g", max_diff64);
        free(ad_ref);
        free(ad_ours);
        free(ad0);

        // 2. FP32 POTRF parity against Accelerate $NEWLAPACK spotrf_("U",...).
        float *af0 = (float *)malloc(n * n * sizeof(float));
        float *af_ours = (float *)malloc(n * n * sizeof(float));
        float *af_ref = (float *)malloc(n * n * sizeof(float));
        make_spd_f32(af0, n, n, 2.0, 1.0, 51000u + si);
        memcpy(af_ours, af0, n * n * sizeof(float));
        memcpy(af_ref, af0, n * n * sizeof(float));
        CHECK(bm_cpu_spotrf(BM_LAPACK_LOWER, n, af_ours, n, &info, 0u) ==
                      BM_OK &&
                  info == 0,
              "spotrf parity");
        spotrf_(&u_char, &ni, af_ref, &ni, &ainfo);
        CHECK(ainfo == 0, "Accelerate spotrf_ failed");
        double max_diff32 = 0.0;
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = 0u; j <= i; j++) {
                double d = fabs((double)af_ours[i * n + j] -
                                (double)af_ref[i * n + j]);
                if (d > max_diff32) {
                    max_diff32 = d;
                }
            }
        }
        CHECK(max_diff32 <= 1e-4 * (double)n,
              "spotrf vs Accelerate max_diff=%.3g", max_diff32);
        free(af_ref);
        free(af_ours);
        free(af0);

        // 3. FP64 TRSM parity against cblas_dtrsm.
        double *td = (double *)malloc(n * n * sizeof(double));
        double *bd_ours = (double *)malloc(n * n * sizeof(double));
        double *bd_ref = (double *)malloc(n * n * sizeof(double));
        make_tri_f64(td, n, n, BM_LAPACK_LOWER, BM_LAPACK_NON_UNIT,
                     52000u + si);
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                td[i * n + j] = 0.0;
            }
        }
        make_general_f64(bd_ours, n, n, n, 53000u + si);
        memcpy(bd_ref, bd_ours, n * n * sizeof(double));
        CHECK(bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                           BM_LAPACK_NON_UNIT, n, n, 1.25, td, n, bd_ours, n,
                           0u) == BM_OK,
              "dtrsm parity");
        cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans,
                    CblasNonUnit, (int)n, (int)n, 1.25, td, (int)n, bd_ref,
                    (int)n);
        double d_trsm = 0.0;
        for (size_t i = 0u; i < n * n; i++) {
            double d = fabs(bd_ours[i] - bd_ref[i]);
            if (d > d_trsm) {
                d_trsm = d;
            }
        }
        CHECK(d_trsm <= 1e-11 * (double)n, "dtrsm vs cblas_dtrsm diff=%.3g",
              d_trsm);
        free(bd_ref);
        free(bd_ours);
        free(td);

        // 4. FP64 GETRF + GETRS parity against Accelerate dgetrf_ + dgetrs_.
        double *gd0 = (double *)malloc(n * n * sizeof(double));
        double *gd_ours = (double *)malloc(n * n * sizeof(double));
        double *gd_col = (double *)malloc(n * n * sizeof(double));
        double *rhs_ours = (double *)malloc(n * sizeof(double));
        double *rhs_ref = (double *)malloc(n * sizeof(double));
        int32_t *ipiv_ours = (int32_t *)malloc(n * sizeof(int32_t));
        __LAPACK_int *ipiv_ref =
            (__LAPACK_int *)malloc(n * sizeof(__LAPACK_int));
        make_general_f64(gd0, n, n, n, 54000u + si);
        for (size_t i = 0u; i < n; i++) {
            gd0[i * n + i] += 2.0;
        }
        memcpy(gd_ours, gd0, n * n * sizeof(double));
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = 0u; j < n; j++) {
                gd_col[j * n + i] = gd0[i * n + j];
            }
        }
        make_general_f64(rhs_ours, n, 1u, 1u, 55000u + si);
        memcpy(rhs_ref, rhs_ours, n * sizeof(double));
        CHECK(bm_cpu_dgetrf(n, n, gd_ours, n, ipiv_ours, &info, 0u) == BM_OK &&
                  info == 0,
              "dgetrf parity");
        CHECK(bm_cpu_dgetrs(BM_LAPACK_NO_TRANS, n, 1u, gd_ours, n, ipiv_ours,
                            rhs_ours, 1u, 0u) == BM_OK,
              "dgetrs parity");
        dgetrf_(&ni, &ni, gd_col, &ni, ipiv_ref, &ainfo);
        CHECK(ainfo == 0, "Accelerate dgetrf_ failed");
        char n_char = 'N';
        __LAPACK_int one = 1;
        dgetrs_(&n_char, &ni, &one, gd_col, &ni, ipiv_ref, rhs_ref, &ni,
                &ainfo);
        CHECK(ainfo == 0, "Accelerate dgetrs_ failed");
        double d_lu = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double d = fabs(rhs_ours[i] - rhs_ref[i]);
            if (d > d_lu) {
                d_lu = d;
            }
        }
        CHECK(d_lu <= 1e-11 * (double)n, "dgetrs vs Accelerate diff=%.3g",
              d_lu);
        free(ipiv_ref);
        free(ipiv_ours);
        free(rhs_ref);
        free(rhs_ours);
        free(gd_col);
        free(gd_ours);
        free(gd0);
    }
}

typedef struct {
    int tid;
    int failed;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *arg = (cpu_tsan_arg *)varg;
    const size_t n = 321u;
    const double eps64 = ldexp(1.0, -52);
    double *ad0 = (double *)malloc(n * n * sizeof(double));
    double *ad = (double *)malloc(n * n * sizeof(double));
    double *bd0 = (double *)malloc(n * 65u * sizeof(double));
    double *bd = (double *)malloc(n * 65u * sizeof(double));
    float *af0 = (float *)malloc(n * n * sizeof(float));
    float *af = (float *)malloc(n * n * sizeof(float));
    int32_t *ipiv = (int32_t *)malloc(n * sizeof(int32_t));

    for (int iter = 0; iter < 2; iter++) {
        uint64_t seed = 60000u + (uint64_t)(arg->tid * 100 + iter * 10);
        int32_t info = 0;
        make_spd_f64(ad0, n, n, 2.0, 1.0, seed);
        memcpy(ad, ad0, n * n * sizeof(double));
        if (bm_cpu_dpotrf(BM_LAPACK_LOWER, n, ad, n, &info, 0u) != BM_OK ||
            info != 0 ||
            potrf_residual_f64(BM_LAPACK_LOWER, n, ad0, n, ad, n, eps64) >
                10.0) {
            arg->failed = 1;
        }
        make_general_f64(bd0, n, 65u, 65u, seed + 1u);
        memcpy(bd, bd0, n * 65u * sizeof(double));
        if (bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                         BM_LAPACK_NON_UNIT, n, 65u, 1.0, ad, n, bd, 65u,
                         0u) != BM_OK ||
            trsm_residual_f64(BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                              BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n, 65u,
                              1.0, ad, n, bd0, 65u, bd, 65u, eps64) > 10.0) {
            arg->failed = 1;
        }
        make_general_f64(ad0, n, n, n, seed + 2u);
        for (size_t i = 0u; i < n; i++) {
            ad0[i * n + i] += 1.0;
        }
        memcpy(ad, ad0, n * n * sizeof(double));
        if (bm_cpu_dgetrf(n, n, ad, n, ipiv, &info, 0u) != BM_OK || info != 0 ||
            getrf_residual_f64(n, n, ad0, n, ad, n, ipiv, eps64) > 20.0) {
            arg->failed = 1;
        }
        make_spd_f32(af0, n, n, 2.0, 1.0, seed + 3u);
        memcpy(af, af0, n * n * sizeof(float));
        if (bm_cpu_spotrf(BM_LAPACK_UPPER, n, af, n, &info, 0u) != BM_OK ||
            info != 0 ||
            potrf_residual_f32(BM_LAPACK_UPPER, n, af0, n, af, n) > 10.0) {
            arg->failed = 1;
        }
        make_general_f32(af0, n, n, n, seed + 4u);
        for (size_t i = 0u; i < n; i++) {
            af0[i * n + i] += 1.0f;
        }
        memcpy(af, af0, n * n * sizeof(float));
        if (bm_cpu_sgetrf(n, n, af, n, ipiv, &info, 0u) != BM_OK || info != 0 ||
            getrf_residual_f32(n, n, af0, n, af, n, ipiv) > 20.0) {
            arg->failed = 1;
        }
    }

    free(ipiv);
    free(af);
    free(af0);
    free(bd);
    free(bd0);
    free(ad);
    free(ad0);
    return NULL;
}

static void test_cpu_tsan_concurrency(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].failed = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0,
              "pthread_create failed");
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].failed == 0, "cpu tsan worker %d failed", i);
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU + Whole-Machine HETERO + MPS Parity + TSan)
// ---------------------------------------------------------------------------

static const uint32_t k_canary = 0xDEADBEEFu;

static id<MTLBuffer> alloc_guarded_buf(id<MTLDevice> dev, size_t off_bytes,
                                       size_t payload_bytes,
                                       size_t tail_bytes)
{
    const size_t total = off_bytes + payload_bytes + tail_bytes;
    id<MTLBuffer> buf =
        [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    uint32_t *w = (uint32_t *)buf.contents;
    for (size_t i = 0u; i < off_bytes / 4u; i++) {
        w[i] = k_canary;
    }
    for (size_t i = (off_bytes + payload_bytes) / 4u; i < total / 4u; i++) {
        w[i] = k_canary;
    }
    return buf;
}

static int check_guarded_buf(id<MTLBuffer> buf, size_t off_bytes,
                             size_t payload_bytes, size_t tail_bytes)
{
    const size_t total = off_bytes + payload_bytes + tail_bytes;
    const uint32_t *w = (const uint32_t *)buf.contents;
    for (size_t i = 0u; i < off_bytes / 4u; i++) {
        if (w[i] != k_canary) {
            return 0;
        }
    }
    for (size_t i = (off_bytes + payload_bytes) / 4u; i < total / 4u; i++) {
        if (w[i] != k_canary) {
            return 0;
        }
    }
    return 1;
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src,
                      id<MTLBuffer> dst, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static void test_hw_validation_and_private(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_lapack *eng_gpu = NULL, *eng_cpu = NULL, *eng_het = NULL,
                  *eng_auto = NULL;
    CHECK(bm_gpu_lapack_create((__bridge void *)dev, (__bridge void *)q,
                               BM_LAPACK_GPU, &eng_gpu, msg, sizeof msg) ==
              BM_OK,
          "create GPU: %s", msg);
    CHECK(bm_gpu_lapack_create((__bridge void *)dev, (__bridge void *)q,
                               BM_LAPACK_CPU, &eng_cpu, msg, sizeof msg) ==
              BM_OK,
          "create CPU: %s", msg);
    CHECK(bm_gpu_lapack_create((__bridge void *)dev, (__bridge void *)q,
                               BM_LAPACK_HETERO, &eng_het, msg, sizeof msg) ==
              BM_OK,
          "create HETERO: %s", msg);
    CHECK(bm_gpu_lapack_create((__bridge void *)dev, (__bridge void *)q,
                               BM_LAPACK_AUTO, &eng_auto, msg, sizeof msg) ==
              BM_OK,
          "create AUTO: %s", msg);

    CHECK(bm_gpu_lapack_set_split(eng_het, NAN) == BM_ERR_ARG, "split NaN");
    CHECK(bm_gpu_lapack_set_split(eng_het, 1.5f) == BM_ERR_ARG, "split > 1");
    CHECK(bm_gpu_lapack_set_split(eng_het, 0.5f) == BM_OK, "split 0.5");
    CHECK(bm_gpu_lapack_set_split(eng_het, 0.0f) == BM_OK, "split auto");

    const size_t n = 97u;
    const size_t bytes = n * n * sizeof(float);
    id<MTLBuffer> sh_a =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> sh_b =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> pr_a =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pr_b =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> small =
        [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];

    // Undersized / unaligned checks.
    CHECK(bm_gpu_lapack_spotrf(eng_gpu, BM_LAPACK_LOWER, n,
                               (__bridge void *)small, 0, n, NULL) ==
              BM_ERR_ARG,
          "undersized buffer");
    CHECK(bm_gpu_lapack_spotrf(eng_gpu, BM_LAPACK_LOWER, 2,
                               (__bridge void *)sh_a, 2, 2, NULL) == BM_ERR_ARG,
          "unaligned offset");

    // Private buffer rejected on CPU and HETERO.
    int32_t ipiv[97];
    int32_t info = 0;
    CHECK(bm_gpu_lapack_spotrf(eng_cpu, BM_LAPACK_LOWER, n,
                               (__bridge void *)pr_a, 0, n, &info) ==
              BM_ERR_ARG,
          "CPU must reject private POTRF");
    CHECK(bm_gpu_lapack_spotrf(eng_het, BM_LAPACK_LOWER, n,
                               (__bridge void *)pr_a, 0, n, &info) ==
              BM_ERR_ARG,
          "HETERO must reject private POTRF");
    CHECK(bm_gpu_lapack_sgetrf(eng_het, n, n, (__bridge void *)pr_a, 0, n, ipiv,
                               &info) == BM_ERR_ARG,
          "HETERO must reject private GETRF");
    CHECK(bm_gpu_lapack_strsm(eng_cpu, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                              BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n, n,
                              1.0f, (__bridge void *)pr_a, 0, n,
                              (__bridge void *)pr_b, 0, n) == BM_ERR_ARG,
          "CPU must reject private TRSM");

    // Private buffer succeeds on BM_LAPACK_GPU and BM_LAPACK_AUTO.
    float *a_orig = (float *)malloc(bytes);
    float *b_orig = (float *)malloc(bytes);
    make_spd_f32(a_orig, n, n, 2.0, 1.0, 70001u);
    make_general_f32(b_orig, n, n, n, 70002u);
    memcpy(sh_a.contents, a_orig, bytes);
    memcpy(sh_b.contents, b_orig, bytes);
    blit_copy(q, sh_a, pr_a, bytes);
    blit_copy(q, sh_b, pr_b, bytes);

    CHECK(bm_gpu_lapack_spotrf(eng_gpu, BM_LAPACK_LOWER, n,
                               (__bridge void *)pr_a, 0, n, &info) == BM_OK &&
              info == 0,
          "GPU private spotrf");
    CHECK(bm_gpu_lapack_spotrs(eng_gpu, BM_LAPACK_LOWER, n, n,
                               (__bridge void *)pr_a, 0, n,
                               (__bridge void *)pr_b, 0, n) == BM_OK,
          "GPU private spotrs");
    blit_copy(q, pr_a, sh_a, bytes);
    blit_copy(q, pr_b, sh_b, bytes);
    CHECK(potrf_residual_f32(BM_LAPACK_LOWER, n, a_orig, n,
                             (const float *)sh_a.contents, n) <= 10.0,
          "GPU private spotrf residual");
    CHECK(solve_residual_f32(BM_LAPACK_NO_TRANS, n, n, a_orig, n, b_orig, n,
                             (const float *)sh_b.contents, n) <= 20.0,
          "GPU private spotrs residual");

    // Private GETRF + GETRS on BM_LAPACK_AUTO.
    make_general_f32(a_orig, n, n, n, 70003u);
    for (size_t i = 0u; i < n; i++) {
        a_orig[i * n + i] += 1.0f;
    }
    memcpy(sh_a.contents, a_orig, bytes);
    memcpy(sh_b.contents, b_orig, bytes);
    blit_copy(q, sh_a, pr_a, bytes);
    blit_copy(q, sh_b, pr_b, bytes);
    CHECK(bm_gpu_lapack_sgetrf(eng_auto, n, n, (__bridge void *)pr_a, 0, n,
                               ipiv, &info) == BM_OK &&
              info == 0,
          "AUTO private sgetrf");
    CHECK(bm_gpu_lapack_sgetrs(eng_auto, BM_LAPACK_TRANS, n, n,
                               (__bridge void *)pr_a, 0, n, ipiv,
                               (__bridge void *)pr_b, 0, n) == BM_OK,
          "AUTO private sgetrs");
    blit_copy(q, pr_a, sh_a, bytes);
    blit_copy(q, pr_b, sh_b, bytes);
    CHECK(getrf_residual_f32(n, n, a_orig, n, (const float *)sh_a.contents, n,
                             ipiv) <= 20.0,
          "AUTO private sgetrf residual");
    CHECK(solve_residual_f32(BM_LAPACK_TRANS, n, n, a_orig, n, b_orig, n,
                             (const float *)sh_b.contents, n) <= 20.0,
          "AUTO private sgetrs residual");

    free(b_orig);
    free(a_orig);
    bm_gpu_lapack_free(eng_auto);
    bm_gpu_lapack_free(eng_het);
    bm_gpu_lapack_free(eng_cpu);
    bm_gpu_lapack_free(eng_gpu);
}

static void test_hw_strsm_all_modes_and_encode(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_lapack *eng_gpu = NULL, *eng_het = NULL;
    CHECK(bm_gpu_lapack_create((__bridge void *)dev, (__bridge void *)q,
                               BM_LAPACK_GPU, &eng_gpu, msg, sizeof msg) ==
              BM_OK,
          "create GPU: %s", msg);
    CHECK(bm_gpu_lapack_create((__bridge void *)dev, (__bridge void *)q,
                               BM_LAPACK_HETERO, &eng_het, msg, sizeof msg) ==
              BM_OK,
          "create HETERO: %s", msg);

    const float alphas[] = {0.0f, 1.0f, -1.0f, 2.5f};
    const size_t m = 129u, n = 131u;
    const size_t a_off = 256u, b_off = 512u, tail = 256u;

    for (int side = 0; side < 2; side++) {
        const size_t adim = side == BM_LAPACK_LEFT ? m : n;
        const size_t lda = adim + 11u;
        const size_t ldb = n + 13u;
        const size_t a_bytes = adim * lda * sizeof(float);
        const size_t b_bytes = m * ldb * sizeof(float);
        id<MTLBuffer> ab = alloc_guarded_buf(dev, a_off, a_bytes, tail);
        id<MTLBuffer> bb = alloc_guarded_buf(dev, b_off, b_bytes, tail);
        float *ap = (float *)((uint8_t *)ab.contents + a_off);
        float *bp = (float *)((uint8_t *)bb.contents + b_off);
        float *b0 = (float *)malloc(b_bytes);

        for (int uplo = 0; uplo < 2; uplo++) {
            for (int trans = 0; trans < 2; trans++) {
                for (int diag = 0; diag < 2; diag++) {
                    uint64_t seed = 71000u + (uint64_t)(side * 8 + uplo * 4 +
                                    trans * 2 + diag);
                    make_tri_f32(ap, adim, lda, (bm_lapack_uplo)uplo,
                                 (bm_lapack_diag)diag, seed);
                    make_general_f32(b0, m, n, ldb, seed + 100u);
                    for (size_t ai = 0u; ai < 4u; ai++) {
                        memcpy(bp, b0, b_bytes);
                        CHECK(bm_gpu_lapack_strsm(
                                  eng_gpu, (bm_lapack_side)side,
                                  (bm_lapack_uplo)uplo, (bm_lapack_trans)trans,
                                  (bm_lapack_diag)diag, m, n, alphas[ai],
                                  (__bridge void *)ab, a_off, lda,
                                  (__bridge void *)bb, b_off, ldb) == BM_OK,
                              "gpu strsm");
                        CHECK(check_guarded_buf(ab, a_off, a_bytes, tail) &&
                                  check_guarded_buf(bb, b_off, b_bytes, tail),
                              "gpu strsm canary clobbered");
                        CHECK(check_guard_nan_f32(bp, m, n, ldb),
                              "gpu strsm NaN guard col clobbered");
                        double res = trsm_residual_f32(
                            (bm_lapack_side)side, (bm_lapack_uplo)uplo,
                            (bm_lapack_trans)trans, (bm_lapack_diag)diag, m, n,
                            alphas[ai], ap, lda, b0, ldb, bp, ldb);
                        CHECK(res <= 10.0,
                              "gpu strsm s=%d u=%d t=%d d=%d a=%.1f res=%.3g",
                              side, uplo, trans, diag, alphas[ai], res);
                    }
                }
            }
        }
        free(b0);
    }

    // Large odd + hetero TRSM check (1025x513).
    {
        const size_t lm = 1025u, ln = 513u, lda = lm + 7u, ldb = ln + 7u;
        id<MTLBuffer> ab =
            [dev newBufferWithLength:lm * lda * sizeof(float)
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb =
            [dev newBufferWithLength:lm * ldb * sizeof(float)
                             options:MTLResourceStorageModeShared];
        float *b0 = (float *)malloc(lm * ldb * sizeof(float));
        make_tri_f32((float *)ab.contents, lm, lda, BM_LAPACK_LOWER,
                     BM_LAPACK_NON_UNIT, 72001u);
        make_general_f32(b0, lm, ln, ldb, 72002u);
        memcpy(bb.contents, b0, lm * ldb * sizeof(float));
        CHECK(bm_gpu_lapack_strsm(eng_het, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                  BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, lm,
                                  ln, 1.0f, (__bridge void *)ab, 0, lda,
                                  (__bridge void *)bb, 0, ldb) == BM_OK,
              "hetero strsm 1025x513");
        double res = trsm_residual_f32(
            BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
            BM_LAPACK_NON_UNIT, lm, ln, 1.0f, (const float *)ab.contents, lda,
            b0, ldb, (const float *)bb.contents, ldb);
        CHECK(res <= 10.0, "hetero strsm 1025x513 res=%.3g", res);
        free(b0);
    }

    // Single-CB composable bm_gpu_lapack_strsm_encode: chain L*Y=B & L^T*X=Y.
    {
        const size_t cn = 257u, nrhs = 65u;
        id<MTLBuffer> ab =
            [dev newBufferWithLength:cn * cn * sizeof(float)
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb =
            [dev newBufferWithLength:cn * nrhs * sizeof(float)
                             options:MTLResourceStorageModeShared];
        float *a0 = (float *)malloc(cn * cn * sizeof(float));
        float *b0 = (float *)malloc(cn * nrhs * sizeof(float));
        make_spd_f32(a0, cn, cn, 2.0, 1.0, 72501u);
        make_general_f32(b0, cn, nrhs, nrhs, 72502u);
        memcpy(ab.contents, a0, cn * cn * sizeof(float));
        memcpy(bb.contents, b0, cn * nrhs * sizeof(float));
        int32_t info = 0;
        CHECK(bm_gpu_lapack_spotrf(eng_gpu, BM_LAPACK_LOWER, cn,
                                   (__bridge void *)ab, 0, cn, &info) ==
                      BM_OK &&
                  info == 0,
              "encode prep spotrf");
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_lapack_strsm_encode(
                  eng_gpu, (__bridge void *)cb, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                  BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, cn, nrhs, 1.0f,
                  (__bridge void *)ab, 0, cn, (__bridge void *)bb, 0, nrhs) ==
                  BM_OK,
              "encode 1");
        CHECK(bm_gpu_lapack_strsm_encode(
                  eng_gpu, (__bridge void *)cb, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                  BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, cn, nrhs, 1.0f,
                  (__bridge void *)ab, 0, cn, (__bridge void *)bb, 0, nrhs) ==
                  BM_OK,
              "encode 2");
        [cb commit];
        [cb waitUntilCompleted];
        double res =
            solve_residual_f32(BM_LAPACK_NO_TRANS, cn, nrhs, a0, cn, b0, nrhs,
                               (const float *)bb.contents, nrhs);
        CHECK(res <= 20.0, "single-CB strsm_encode chain res=%.3g", res);
        free(b0);
        free(a0);
    }

    bm_gpu_lapack_free(eng_het);
    bm_gpu_lapack_free(eng_gpu);
}

static void test_hw_spotrf_spotrs(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_lapack *engs[4] = {NULL, NULL, NULL, NULL};
    const bm_lapack_exec modes[4] = {BM_LAPACK_GPU, BM_LAPACK_HETERO,
                                     BM_LAPACK_AUTO, BM_LAPACK_CPU};
    for (int m = 0; m < 4; m++) {
        CHECK(bm_gpu_lapack_create((__bridge void *)dev, (__bridge void *)q,
                                   modes[m], &engs[m], msg, sizeof msg) ==
                  BM_OK,
              "create mode %d: %s", m, msg);
    }

    // Odd & large dimensions exercising pure GPU, CPU tail, and HETERO lookahead.
    const size_t dims[] = {1, 17, 64, 65, 129, 257, 1025, 2048};
    const size_t ndims = sizeof(dims) / sizeof(dims[0]);
    for (size_t di = 0u; di < ndims; di++) {
        const size_t n = dims[di];
        const size_t lda = n + 7u;
        const size_t nrhs = 33u;
        const size_t ldb = nrhs + 5u;
        const size_t a_off = 256u, b_off = 256u, tail = 256u;
        const size_t a_bytes = n * lda * sizeof(float);
        const size_t b_bytes = n * ldb * sizeof(float);
        float *a0 = (float *)malloc(a_bytes);
        float *b0 = (float *)malloc(b_bytes);
        id<MTLBuffer> ab = alloc_guarded_buf(dev, a_off, a_bytes, tail);
        id<MTLBuffer> bb = alloc_guarded_buf(dev, b_off, b_bytes, tail);
        float *ap = (float *)((uint8_t *)ab.contents + a_off);
        float *bp = (float *)((uint8_t *)bb.contents + b_off);

        for (int uplo = 0; uplo < 2; uplo++) {
            make_spd_f32(a0, n, lda, 2.0, 1.0, 73000u + di * 2u + uplo);
            make_general_f32(b0, n, nrhs, ldb, 74000u + di * 2u + uplo);
            for (int m = 0; m < 4; m++) {
                // Skip slow pure-GPU 2048 POTRF in non-benchmark tests; 1025 tests
                // full GPU blocked loop, and 2048 tests HETERO & AUTO.
                if (m == 0 && n == 2048u) {
                    continue;
                }
                if (m == 3 && n > 257u) {
                    continue;
                }
                memcpy(ap, a0, a_bytes);
                memcpy(bp, b0, b_bytes);
                int32_t info = -1;
                CHECK(bm_gpu_lapack_spotrf(engs[m], (bm_lapack_uplo)uplo, n,
                                           (__bridge void *)ab, a_off, lda,
                                           &info) == BM_OK,
                      "spotrf m=%d n=%zu u=%d", m, n, uplo);
                CHECK(info == 0, "spotrf m=%d n=%zu u=%d info=%d", m, n, uplo,
                      info);
                CHECK(check_guarded_buf(ab, a_off, a_bytes, tail),
                      "spotrf canary m=%d n=%zu", m, n);
                CHECK(check_guard_nan_f32(ap, n, n, lda),
                      "spotrf NaN guard m=%d n=%zu", m, n);
                CHECK(opposite_tri_equal_f32((bm_lapack_uplo)uplo, n, a0, lda,
                                             ap, lda),
                      "spotrf opposite tri m=%d n=%zu u=%d", m, n, uplo);
                double res = potrf_residual_f32((bm_lapack_uplo)uplo, n, a0,
                                                lda, ap, lda);
                CHECK(res <= 10.0, "spotrf m=%d n=%zu u=%d res=%.3g", m, n,
                      uplo, res);

                CHECK(bm_gpu_lapack_spotrs(engs[m], (bm_lapack_uplo)uplo, n,
                                           nrhs, (__bridge void *)ab, a_off,
                                           lda, (__bridge void *)bb, b_off,
                                           ldb) == BM_OK,
                      "spotrs m=%d n=%zu", m, n);
                CHECK(check_guarded_buf(bb, b_off, b_bytes, tail),
                      "spotrs canary");
                CHECK(check_guard_nan_f32(bp, n, nrhs, ldb),
                      "spotrs NaN guard");
                double rs =
                    solve_residual_f32(BM_LAPACK_NO_TRANS, n, nrhs, a0, lda, b0,
                                       ldb, bp, ldb);
                CHECK(rs <= 20.0, "spotrs m=%d n=%zu u=%d res=%.3g", m, n, uplo,
                      rs);
            }
        }
        free(b0);
        free(a0);
    }

    // Multi-split invariance on HETERO (n = 1025, both LOWER & UPPER).
    {
        const size_t n = 1025u;
        const float splits[] = {0.3f, 0.7f, 1.0f, 0.0f};
        float *a0 = (float *)malloc(n * n * sizeof(float));
        id<MTLBuffer> ab =
            [dev newBufferWithLength:n * n * sizeof(float)
                             options:MTLResourceStorageModeShared];
        for (int uplo = 0; uplo < 2; uplo++) {
            make_spd_f32(a0, n, n, 2.0, 1.0, 75000u + uplo);
            for (size_t si = 0u; si < 4u; si++) {
                CHECK(bm_gpu_lapack_set_split(engs[1], splits[si]) == BM_OK,
                      "set_split");
                memcpy(ab.contents, a0, n * n * sizeof(float));
                int32_t info = -1;
                CHECK(bm_gpu_lapack_spotrf(engs[1], (bm_lapack_uplo)uplo, n,
                                           (__bridge void *)ab, 0, n,
                                           &info) == BM_OK &&
                          info == 0,
                      "hetero split=%.1f u=%d", splits[si], uplo);
                double res =
                    potrf_residual_f32((bm_lapack_uplo)uplo, n, a0, n,
                                       (const float *)ab.contents, n);
                CHECK(res <= 10.0, "hetero split=%.1f u=%d res=%.3g",
                      splits[si], uplo, res);
            }
        }
        free(a0);
    }

    // Non-SPD minor detection on BOTH BM_LAPACK_GPU (n=193) and HETERO (n=1025).
    {
        const size_t n_gpu = 193u;
        const size_t fk_gpu[] = {1u, 17u, 64u, 129u, n_gpu};
        id<MTLBuffer> ab =
            [dev newBufferWithLength:n_gpu * n_gpu * sizeof(float)
                             options:MTLResourceStorageModeShared];
        for (size_t fi = 0u; fi < 5u; fi++) {
            for (int uplo = 0; uplo < 2; uplo++) {
                make_non_spd_f32((float *)ab.contents, n_gpu, n_gpu, fk_gpu[fi],
                                 76000u + fi * 2u + uplo);
                int32_t info = 0;
                CHECK(bm_gpu_lapack_spotrf(engs[0], (bm_lapack_uplo)uplo, n_gpu,
                                           (__bridge void *)ab, 0, n_gpu,
                                           &info) == BM_OK,
                      "gpu non-spd");
                CHECK(info == (int32_t)fk_gpu[fi],
                      "gpu non-spd u=%d expected %zu got %d", uplo, fk_gpu[fi],
                      info);
            }
        }

        const size_t n_het = 1025u;
        const size_t fk_het[] = {1u, 17u, 64u, 257u, n_het};
        id<MTLBuffer> ah =
            [dev newBufferWithLength:n_het * n_het * sizeof(float)
                             options:MTLResourceStorageModeShared];
        for (size_t fi = 0u; fi < 5u; fi++) {
            for (int uplo = 0; uplo < 2; uplo++) {
                make_non_spd_f32((float *)ah.contents, n_het, n_het, fk_het[fi],
                                 77000u + fi * 2u + uplo);
                int32_t info = 0;
                CHECK(bm_gpu_lapack_spotrf(engs[1], (bm_lapack_uplo)uplo, n_het,
                                           (__bridge void *)ah, 0, n_het,
                                           &info) == BM_OK,
                      "hetero non-spd");
                CHECK(info == (int32_t)fk_het[fi],
                      "hetero non-spd u=%d expected %zu got %d", uplo,
                      fk_het[fi], info);
            }
        }
    }

    for (int m = 0; m < 4; m++) {
        bm_gpu_lapack_free(engs[m]);
    }
}

static void test_hw_sgetrf_sgetrs(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_lapack *engs[4] = {NULL, NULL, NULL, NULL};
    const bm_lapack_exec modes[4] = {BM_LAPACK_GPU, BM_LAPACK_HETERO,
                                     BM_LAPACK_AUTO, BM_LAPACK_CPU};
    for (int m = 0; m < 4; m++) {
        CHECK(bm_gpu_lapack_create((__bridge void *)dev, (__bridge void *)q,
                                   modes[m], &engs[m], msg, sizeof msg) ==
                  BM_OK,
              "create mode %d: %s", m, msg);
    }

    // Square + rectangular shapes covering GPU, CPU tail, and HETERO lookahead.
    const size_t shapes[][2] = {{1, 1},     {17, 17},    {65, 65},
                                {257, 257}, {257, 65},   {65, 257},
                                {1025, 1025}, {1025, 897}, {897, 1025},
                                {2048, 2048}};
    const size_t nshapes = sizeof(shapes) / sizeof(shapes[0]);
    for (size_t si = 0u; si < nshapes; si++) {
        const size_t m = shapes[si][0];
        const size_t n = shapes[si][1];
        const size_t k = m < n ? m : n;
        const size_t lda = n + 7u;
        const size_t a_off = 256u, tail = 256u;
        const size_t a_bytes = m * lda * sizeof(float);
        float *a0 = (float *)malloc(a_bytes);
        int32_t *ipiv = (int32_t *)malloc(k * sizeof(int32_t));
        id<MTLBuffer> ab = alloc_guarded_buf(dev, a_off, a_bytes, tail);
        float *ap = (float *)((uint8_t *)ab.contents + a_off);
        make_general_f32(a0, m, n, lda, 80000u + si);
        for (size_t i = 0u; i < k; i++) {
            a0[i * lda + i] += 0.75f;
        }

        for (int mode = 0; mode < 4; mode++) {
            // Pure GPU LU does O(N) panel dispatches; exercise GPU up to 257
            // and HETERO/AUTO up to 2048.
            if (mode == 0 && (m > 257u || n > 257u)) {
                continue;
            }
            if (mode == 3 && (m > 257u || n > 257u)) {
                continue;
            }
            memcpy(ap, a0, a_bytes);
            int32_t info = -1;
            CHECK(bm_gpu_lapack_sgetrf(engs[mode], m, n, (__bridge void *)ab,
                                       a_off, lda, ipiv, &info) == BM_OK,
                  "sgetrf mode=%d %zux%zu", mode, m, n);
            CHECK(info == 0, "sgetrf mode=%d %zux%zu info=%d", mode, m, n,
                  info);
            CHECK(check_guarded_buf(ab, a_off, a_bytes, tail), "sgetrf canary");
            CHECK(check_guard_nan_f32(ap, m, n, lda), "sgetrf NaN guard");
            double res = getrf_residual_f32(m, n, a0, lda, ap, lda, ipiv);
            CHECK(res <= 20.0, "sgetrf mode=%d %zux%zu res=%.3g", mode, m, n,
                  res);

            if (m == n && (n == 65u || n == 257u || n == 1025u)) {
                const size_t nrhs = 33u;
                const size_t ldb = nrhs + 5u;
                const size_t b_off = 256u;
                const size_t b_bytes = n * ldb * sizeof(float);
                float *b0 = (float *)malloc(b_bytes);
                id<MTLBuffer> bb = alloc_guarded_buf(dev, b_off, b_bytes, tail);
                float *bp = (float *)((uint8_t *)bb.contents + b_off);
                make_general_f32(b0, n, nrhs, ldb, 81000u + si);
                for (int tr = 0; tr < 2; tr++) {
                    memcpy(bp, b0, b_bytes);
                    CHECK(bm_gpu_lapack_sgetrs(engs[mode], (bm_lapack_trans)tr,
                                               n, nrhs, (__bridge void *)ab,
                                               a_off, lda, ipiv,
                                               (__bridge void *)bb, b_off,
                                               ldb) == BM_OK,
                          "sgetrs mode=%d n=%zu tr=%d", mode, n, tr);
                    CHECK(check_guarded_buf(bb, b_off, b_bytes, tail),
                          "sgetrs canary");
                    CHECK(check_guard_nan_f32(bp, n, nrhs, ldb),
                          "sgetrs NaN guard");
                    double rs =
                        solve_residual_f32((bm_lapack_trans)tr, n, nrhs, a0,
                                           lda, b0, ldb, bp, ldb);
                    CHECK(rs <= 20.0, "sgetrs mode=%d n=%zu tr=%d res=%.3g",
                          mode, n, tr, rs);
                }
                free(b0);
            }
        }
        free(ipiv);
        free(a0);
    }

    // Multi-split invariance on HETERO (n = 1025).
    {
        const size_t n = 1025u;
        const float splits[] = {0.3f, 0.7f, 1.0f, 0.0f};
        float *a0 = (float *)malloc(n * n * sizeof(float));
        int32_t *ipiv = (int32_t *)malloc(n * sizeof(int32_t));
        id<MTLBuffer> ab =
            [dev newBufferWithLength:n * n * sizeof(float)
                             options:MTLResourceStorageModeShared];
        make_general_f32(a0, n, n, n, 82001u);
        for (size_t i = 0u; i < n; i++) {
            a0[i * n + i] += 1.0f;
        }
        for (size_t si = 0u; si < 4u; si++) {
            CHECK(bm_gpu_lapack_set_split(engs[1], splits[si]) == BM_OK,
                  "set_split");
            memcpy(ab.contents, a0, n * n * sizeof(float));
            int32_t info = -1;
            CHECK(bm_gpu_lapack_sgetrf(engs[1], n, n, (__bridge void *)ab, 0, n,
                                       ipiv, &info) == BM_OK &&
                      info == 0,
                  "hetero getrf split=%.1f", splits[si]);
            double res = getrf_residual_f32(
                n, n, a0, n, (const float *)ab.contents, n, ipiv);
            CHECK(res <= 20.0, "hetero getrf split=%.1f res=%.3g", splits[si],
                  res);
        }
        free(ipiv);
        free(a0);
    }

    // Singular zero-pivot detection on BOTH BM_LAPACK_GPU (n=193) and HETERO (n=1025).
    {
        const size_t n_gpu = 193u;
        const size_t sk_gpu[] = {1u, 17u, 64u, 129u, n_gpu};
        int32_t *ipiv = (int32_t *)malloc(n_gpu * sizeof(int32_t));
        float *a0 = (float *)malloc(n_gpu * n_gpu * sizeof(float));
        id<MTLBuffer> ab =
            [dev newBufferWithLength:n_gpu * n_gpu * sizeof(float)
                             options:MTLResourceStorageModeShared];
        for (size_t si = 0u; si < 5u; si++) {
            make_singular_f32(a0, n_gpu, n_gpu, sk_gpu[si], 83000u + si);
            memcpy(ab.contents, a0, n_gpu * n_gpu * sizeof(float));
            int32_t info = 0;
            CHECK(bm_gpu_lapack_sgetrf(engs[0], n_gpu, n_gpu,
                                       (__bridge void *)ab, 0, n_gpu, ipiv,
                                       &info) == BM_OK,
                  "gpu singular sgetrf");
            CHECK(info == (int32_t)sk_gpu[si],
                  "gpu singular expected %zu got %d", sk_gpu[si], info);
            CHECK(getrf_residual_f32(n_gpu, n_gpu, a0, n_gpu,
                                     (const float *)ab.contents, n_gpu,
                                     ipiv) <= 20.0,
                  "gpu singular residual");
        }
        free(a0);
        free(ipiv);

        const size_t n_het = 1025u;
        const size_t sk_het[] = {1u, 17u, 64u, 257u, n_het};
        ipiv = (int32_t *)malloc(n_het * sizeof(int32_t));
        a0 = (float *)malloc(n_het * n_het * sizeof(float));
        id<MTLBuffer> ah =
            [dev newBufferWithLength:n_het * n_het * sizeof(float)
                             options:MTLResourceStorageModeShared];
        for (size_t si = 0u; si < 5u; si++) {
            make_singular_f32(a0, n_het, n_het, sk_het[si], 84000u + si);
            memcpy(ah.contents, a0, n_het * n_het * sizeof(float));
            int32_t info = 0;
            CHECK(bm_gpu_lapack_sgetrf(engs[1], n_het, n_het,
                                       (__bridge void *)ah, 0, n_het, ipiv,
                                       &info) == BM_OK,
                  "hetero singular sgetrf");
            CHECK(info == (int32_t)sk_het[si],
                  "hetero singular expected %zu got %d", sk_het[si], info);
            CHECK(getrf_residual_f32(n_het, n_het, a0, n_het,
                                     (const float *)ah.contents, n_het,
                                     ipiv) <= 20.0,
                  "hetero singular residual");
        }
        free(a0);
        free(ipiv);
    }

    for (int m = 0; m < 4; m++) {
        bm_gpu_lapack_free(engs[m]);
    }
}

static void test_hw_mps_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_lapack *eng_gpu = NULL, *eng_het = NULL;
    CHECK(bm_gpu_lapack_create((__bridge void *)dev, (__bridge void *)q,
                               BM_LAPACK_GPU, &eng_gpu, msg, sizeof msg) ==
              BM_OK,
          "create GPU");
    CHECK(bm_gpu_lapack_create((__bridge void *)dev, (__bridge void *)q,
                               BM_LAPACK_HETERO, &eng_het, msg, sizeof msg) ==
              BM_OK,
          "create HETERO");

    const size_t n = 257u;
    const size_t bytes = n * n * sizeof(float);
    MPSMatrixDescriptor *desc =
        [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                              columns:n
                                             rowBytes:n * sizeof(float)
                                             dataType:MPSDataTypeFloat32];

    // 1. TRSM vs MPSMatrixSolveTriangular
    {
        id<MTLBuffer> ab =
            [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_ours =
            [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb_mps =
            [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> xb_mps =
            [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        make_tri_f32((float *)ab.contents, n, n, BM_LAPACK_LOWER,
                     BM_LAPACK_NON_UNIT, 85001u);
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = i + 1u; j < n; j++) {
                ((float *)ab.contents)[i * n + j] = 0.0f;
            }
        }
        make_general_f32((float *)bb_ours.contents, n, n, n, 85002u);
        memcpy(bb_mps.contents, bb_ours.contents, bytes);

        CHECK(bm_gpu_lapack_strsm(eng_gpu, BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                  BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n, n,
                                  1.0f, (__bridge void *)ab, 0, n,
                                  (__bridge void *)bb_ours, 0, n) == BM_OK,
              "gpu strsm mps parity");
        MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:ab descriptor:desc];
        MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:bb_mps
                                               descriptor:desc];
        MPSMatrix *mX = [[MPSMatrix alloc] initWithBuffer:xb_mps
                                               descriptor:desc];
        MPSMatrixSolveTriangular *solver = [[MPSMatrixSolveTriangular alloc]
            initWithDevice:dev
                     right:NO
                     upper:NO
                 transpose:NO
                      unit:NO
                     order:n
       numberOfRightHandSides:n
                     alpha:1.0];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        [solver encodeToCommandBuffer:cb
                         sourceMatrix:mA
              rightHandSideMatrix:mB
                       solutionMatrix:mX];
        [cb commit];
        [cb waitUntilCompleted];
        double diff = 0.0;
        const float *po = (const float *)bb_ours.contents;
        const float *pm = (const float *)xb_mps.contents;
        for (size_t i = 0u; i < n * n; i++) {
            double d = fabs((double)po[i] - (double)pm[i]);
            if (d > diff) {
                diff = d;
            }
        }
        CHECK(diff <= 1e-4 * (double)n, "strsm vs MPS max_diff=%.3g", diff);
    }

    // 2. POTRF vs MPSMatrixDecompositionCholesky
    {
        id<MTLBuffer> ab_ours =
            [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ab_src =
            [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ab_mps =
            [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> st_buf =
            [dev newBufferWithLength:sizeof(int32_t)
                             options:MTLResourceStorageModeShared];
        make_spd_f32((float *)ab_src.contents, n, n, 2.0, 1.0, 85003u);
        memcpy(ab_ours.contents, ab_src.contents, bytes);
        int32_t info = -1;
        CHECK(bm_gpu_lapack_spotrf(eng_het, BM_LAPACK_LOWER, n,
                                   (__bridge void *)ab_ours, 0, n, &info) ==
                      BM_OK &&
                  info == 0,
              "spotrf mps parity");
        MPSMatrix *mS = [[MPSMatrix alloc] initWithBuffer:ab_src
                                               descriptor:desc];
        MPSMatrix *mR = [[MPSMatrix alloc] initWithBuffer:ab_mps
                                               descriptor:desc];
        MPSMatrixDecompositionCholesky *chol =
            [[MPSMatrixDecompositionCholesky alloc] initWithDevice:dev
                                                             lower:YES
                                                             order:n];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        [chol encodeToCommandBuffer:cb
                       sourceMatrix:mS
                       resultMatrix:mR
                             status:st_buf];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(*(const int32_t *)st_buf.contents == 0, "MPS chol status");
        double diff = 0.0;
        const float *po = (const float *)ab_ours.contents;
        const float *pm = (const float *)ab_mps.contents;
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = 0u; j <= i; j++) {
                double d = fabs((double)po[i * n + j] - (double)pm[i * n + j]);
                if (d > diff) {
                    diff = d;
                }
            }
        }
        CHECK(diff <= 1e-4 * (double)n, "spotrf vs MPS max_diff=%.3g", diff);
    }

    // 3. GETRF vs MPSMatrixDecompositionLU (both satisfy P*A = L*U)
    {
        id<MTLBuffer> ab_ours =
            [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ab_src =
            [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ab_mps =
            [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> piv_mps =
            [dev newBufferWithLength:n * sizeof(uint32_t)
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> st_buf =
            [dev newBufferWithLength:sizeof(int32_t)
                             options:MTLResourceStorageModeShared];
        make_general_f32((float *)ab_src.contents, n, n, n, 85004u);
        for (size_t i = 0u; i < n; i++) {
            ((float *)ab_src.contents)[i * n + i] += 2.0f;
        }
        memcpy(ab_ours.contents, ab_src.contents, bytes);
        int32_t *ipiv = (int32_t *)malloc(n * sizeof(int32_t));
        int32_t info = -1;
        CHECK(bm_gpu_lapack_sgetrf(eng_het, n, n, (__bridge void *)ab_ours, 0,
                                   n, ipiv, &info) == BM_OK &&
                  info == 0,
              "sgetrf mps parity");
        MPSMatrix *mS = [[MPSMatrix alloc] initWithBuffer:ab_src
                                               descriptor:desc];
        MPSMatrix *mR = [[MPSMatrix alloc] initWithBuffer:ab_mps
                                               descriptor:desc];
        MPSMatrixDescriptor *pdesc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:1
                                                  columns:n
                                                 rowBytes:n * sizeof(uint32_t)
                                                 dataType:MPSDataTypeUInt32];
        MPSMatrix *mP = [[MPSMatrix alloc] initWithBuffer:piv_mps
                                               descriptor:pdesc];
        MPSMatrixDecompositionLU *lu =
            [[MPSMatrixDecompositionLU alloc] initWithDevice:dev
                                                        rows:n
                                                     columns:n];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        [lu encodeToCommandBuffer:cb
                     sourceMatrix:mS
                     resultMatrix:mR
                     pivotIndices:mP
                           status:st_buf];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(*(const int32_t *)st_buf.contents == 0, "MPS lu status");
        double r_ours = getrf_residual_f32(
            n, n, (const float *)ab_src.contents, n,
            (const float *)ab_ours.contents, n, ipiv);
        double r_mps = getrf_residual_f32(
            n, n, (const float *)ab_src.contents, n,
            (const float *)ab_mps.contents, n,
            (const int32_t *)piv_mps.contents);
        CHECK(r_ours <= 20.0 && r_mps <= 20.0,
              "sgetrf vs MPS residuals ours=%.3g mps=%.3g", r_ours, r_mps);
        free(ipiv);
    }

    bm_gpu_lapack_free(eng_het);
    bm_gpu_lapack_free(eng_gpu);
}

typedef struct {
    id<MTLDevice> dev;
    bm_gpu_lapack *eng;
    int tid;
    size_t n;
    int failed;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    hw_tsan_arg *arg = (hw_tsan_arg *)varg;
    @autoreleasepool {
        const size_t n = arg->n;
        const size_t bytes = n * n * sizeof(float);
        id<MTLBuffer> ab =
            [arg->dev newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb =
            [arg->dev newBufferWithLength:n * 32u * sizeof(float)
                                  options:MTLResourceStorageModeShared];
        float *a0 = (float *)malloc(bytes);
        float *b0 = (float *)malloc(n * 32u * sizeof(float));
        int32_t *ipiv = (int32_t *)malloc(n * sizeof(int32_t));

        for (int iter = 0; iter < 2; iter++) {
            uint64_t seed = 90000u + (uint64_t)(arg->tid * 100 + iter * 10);
            int32_t info = 0;
            make_spd_f32(a0, n, n, 2.0, 1.0, seed);
            make_general_f32(b0, n, 32u, 32u, seed + 1u);
            memcpy(ab.contents, a0, bytes);
            memcpy(bb.contents, b0, n * 32u * sizeof(float));
            if (bm_gpu_lapack_spotrf(arg->eng, BM_LAPACK_LOWER, n,
                                     (__bridge void *)ab, 0, n, &info) !=
                    BM_OK ||
                info != 0 ||
                potrf_residual_f32(BM_LAPACK_LOWER, n, a0, n,
                                   (const float *)ab.contents, n) > 10.0) {
                arg->failed = 1;
            }
            if (bm_gpu_lapack_spotrs(arg->eng, BM_LAPACK_LOWER, n, 32u,
                                     (__bridge void *)ab, 0, n,
                                     (__bridge void *)bb, 0, 32u) != BM_OK ||
                solve_residual_f32(BM_LAPACK_NO_TRANS, n, 32u, a0, n, b0, 32u,
                                   (const float *)bb.contents, 32u) > 20.0) {
                arg->failed = 1;
            }

            make_general_f32(a0, n, n, n, seed + 2u);
            for (size_t i = 0u; i < n; i++) {
                a0[i * n + i] += 1.0f;
            }
            memcpy(ab.contents, a0, bytes);
            memcpy(bb.contents, b0, n * 32u * sizeof(float));
            if (bm_gpu_lapack_sgetrf(arg->eng, n, n, (__bridge void *)ab, 0, n,
                                     ipiv, &info) != BM_OK ||
                info != 0 ||
                getrf_residual_f32(n, n, a0, n, (const float *)ab.contents, n,
                                   ipiv) > 20.0) {
                arg->failed = 1;
            }
            if (bm_gpu_lapack_sgetrs(arg->eng, BM_LAPACK_NO_TRANS, n, 32u,
                                     (__bridge void *)ab, 0, n, ipiv,
                                     (__bridge void *)bb, 0, 32u) != BM_OK ||
                solve_residual_f32(BM_LAPACK_NO_TRANS, n, 32u, a0, n, b0, 32u,
                                   (const float *)bb.contents, 32u) > 20.0) {
                arg->failed = 1;
            }
        }
        free(ipiv);
        free(b0);
        free(a0);
    }
    return NULL;
}

static void test_hw_tsan_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    const bm_lapack_exec modes[2] = {BM_LAPACK_GPU, BM_LAPACK_HETERO};
    const size_t ns[2] = {129u, 833u};
    for (int m = 0; m < 2; m++) {
        bm_gpu_lapack *eng = NULL;
        CHECK(bm_gpu_lapack_create((__bridge void *)dev, (__bridge void *)q,
                                   modes[m], &eng, msg, sizeof msg) == BM_OK,
              "create shared handle %d: %s", m, msg);
        pthread_t th[4];
        hw_tsan_arg args[4];
        for (int i = 0; i < 4; i++) {
            args[i].dev = dev;
            args[i].eng = eng;
            args[i].tid = i;
            args[i].n = ns[m];
            args[i].failed = 0;
            CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0,
                  "pthread_create hw");
        }
        for (int i = 0; i < 4; i++) {
            pthread_join(th[i], NULL);
            CHECK(args[i].failed == 0, "hw tsan worker %d mode %d failed", i, m);
        }
        bm_gpu_lapack_free(eng);
    }
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    @autoreleasepool {
        if (!hw) {
            test_validation();
            test_cpu_trsm_all_modes();
            test_cpu_potrf_potrs();
            test_cpu_getrf_getrs();
            test_apple_accelerate_parity();
            test_cpu_tsan_concurrency();
        } else {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "SKIP: no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_hw_validation_and_private(dev, q);
            test_hw_strsm_all_modes_and_encode(dev, q);
            test_hw_spotrf_spotrs(dev, q);
            test_hw_sgetrf_sgetrs(dev, q);
            test_hw_mps_parity(dev, q);
            test_hw_tsan_concurrency(dev, q);
        }
    }
    if (g_failures > 0) {
        fprintf(stderr, "test_lapack (%s): %d failure(s)\n",
                hw ? "hw" : "non-hw", g_failures);
        return 1;
    }
    printf("test_lapack (%s): PASS\n", hw ? "hw" : "non-hw");
    return 0;
}
