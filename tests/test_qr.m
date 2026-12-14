// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/qr.h>
#include <baremetal/sme.h>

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
// Deterministic PRNG, Canary Fillers, and Matrix Generators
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
    return (double)(prng_u64(rng) >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

static void fill_canary(void *buf, size_t bytes)
{
    memset(buf, 0xA5, bytes);
}

static int check_canary_f64(const double *a, size_t rows, size_t cols,
                            size_t ld)
{
    for (size_t i = 0u; i < rows; i++) {
        const uint8_t *p = (const uint8_t *)(a + i * ld + cols);
        const size_t pad_bytes = (ld - cols) * sizeof(double);
        for (size_t b = 0u; b < pad_bytes; b++) {
            if (p[b] != 0xA5) {
                return 0;
            }
        }
    }
    return 1;
}

static int check_canary_f32(const float *a, size_t rows, size_t cols, size_t ld)
{
    for (size_t i = 0u; i < rows; i++) {
        const uint8_t *p = (const uint8_t *)(a + i * ld + cols);
        const size_t pad_bytes = (ld - cols) * sizeof(float);
        for (size_t b = 0u; b < pad_bytes; b++) {
            if (p[b] != 0xA5) {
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
    fill_canary(a, m * lda * sizeof(double));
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
    fill_canary(a, m * lda * sizeof(float));
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            a[i * lda + j] = (float)prng_f64(&rng);
        }
    }
}

// Constructs an m x n (m >= n) matrix with exact prescribed condition number
// kappa via orthogonal Householder transforms of a geometric singular spectrum.
static void make_ill_cond_f64(double *a, size_t m, size_t n, size_t lda,
                              double kappa, uint64_t seed)
{
    prng rng = {seed ? seed : 1ULL};
    fill_canary(a, m * lda * sizeof(double));
    for (size_t i = 0u; i < m; i++) {
        memset(a + i * lda, 0, n * sizeof(double));
    }
    for (size_t i = 0u; i < n; i++) {
        double frac = (n > 1u) ? ((double)i / (double)(n - 1u)) : 0.0;
        a[i * lda + i] = pow(kappa, -frac);
    }
    // Apply 4 left random Householder reflectors (m) and 4 right reflectors (n).
    double *u = (double *)malloc((m > n ? m : n) * sizeof(double));
    for (int step = 0; step < 4; step++) {
        double ss = 0.0;
        for (size_t i = 0u; i < m; i++) {
            u[i] = prng_f64(&rng);
            ss += u[i] * u[i];
        }
        double inv = 2.0 / ss;
        for (size_t j = 0u; j < n; j++) {
            double d = 0.0;
            for (size_t i = 0u; i < m; i++) {
                d += u[i] * a[i * lda + j];
            }
            d *= inv;
            for (size_t i = 0u; i < m; i++) {
                a[i * lda + j] -= d * u[i];
            }
        }
        ss = 0.0;
        for (size_t j = 0u; j < n; j++) {
            u[j] = prng_f64(&rng);
            ss += u[j] * u[j];
        }
        inv = 2.0 / ss;
        for (size_t i = 0u; i < m; i++) {
            double d = 0.0;
            for (size_t j = 0u; j < n; j++) {
                d += a[i * lda + j] * u[j];
            }
            d *= inv;
            for (size_t j = 0u; j < n; j++) {
                a[i * lda + j] -= d * u[j];
            }
        }
    }
    free(u);
}

static void make_hilbert_f64(double *a, size_t m, size_t n, size_t lda)
{
    fill_canary(a, m * lda * sizeof(double));
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            a[i * lda + j] = 1.0 / (double)(i + j + 1u);
        }
    }
}

static void make_wilkinson_f64(double *a, size_t n, size_t lda)
{
    fill_canary(a, n * lda * sizeof(double));
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            if (j == n - 1u || i == j) {
                a[i * lda + j] = 1.0;
            } else if (i > j) {
                a[i * lda + j] = -1.0;
            } else {
                a[i * lda + j] = 0.0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact Double-Precision Frobenius Verification Helpers (100% of Elements)
// ---------------------------------------------------------------------------

static double frob_f64(const double *a, size_t m, size_t n, size_t ld)
{
    double s = 0.0;
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            double v = a[i * ld + j];
            if (!isfinite(v)) {
                return INFINITY;
            }
            s += v * v;
        }
    }
    return sqrt(s);
}

// Checks reconstruction ||A - Q*R||_F / (||A||_F * eps * max(m,n)) and
// orthogonality ||Q^T*Q - I||_F / (eps * max(m,n)) using explicit Q = ORMQR(I).
static void verify_qr_f64(const char *tag, uint32_t m, uint32_t n,
                          const double *orig, uint32_t ldo, const double *fac,
                          uint32_t lda, const double *tau, uint32_t threads)
{
    const uint32_t k = m < n ? m : n;
    const double eps = ldexp(1.0, -52);
    const double scale = eps * (double)(m > n ? m : n);

    // Form explicit Q (m x m) via ORMQR(NO_TRANS, I_m)
    double *q = (double *)calloc((size_t)m * m, sizeof(double));
    double *r = (double *)calloc((size_t)m * n, sizeof(double));
    double *prod = (double *)malloc((size_t)m * n * sizeof(double));
    double *qtq = (double *)malloc((size_t)m * m * sizeof(double));
    CHECK(q && r && prod && qtq, "%s: OOM", tag);

    for (uint32_t i = 0u; i < m; i++) {
        q[(size_t)i * m + i] = 1.0;
    }
    bm_status st =
        bm_cpu_qr_dormqr(BM_QR_NO_TRANS, m, m, k, fac, lda, tau, q, m, threads);
    CHECK(st == BM_OK, "%s: dormqr failed (%d)", tag, (int)st);

    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = i; j < n; j++) {
            r[(size_t)i * n + j] = fac[(size_t)i * lda + j];
        }
    }

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                (int)m, 1.0, q, (int)m, r, (int)n, 0.0, prod, (int)n);
    double diff_ss = 0.0, orig_ss = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            double o = orig[(size_t)i * ldo + j];
            double d = prod[(size_t)i * n + j] - o;
            diff_ss += d * d;
            orig_ss += o * o;
        }
    }
    double rec = (orig_ss == 0.0) ? sqrt(diff_ss)
                                  : (sqrt(diff_ss) / (sqrt(orig_ss) * scale));

    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)m, (int)m, (int)m,
                1.0, q, (int)m, q, (int)m, 0.0, qtq, (int)m);
    double orth_ss = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < m; j++) {
            double d = qtq[(size_t)i * m + j] - (i == j ? 1.0 : 0.0);
            orth_ss += d * d;
        }
    }
    double orth = sqrt(orth_ss) / scale;

    free(qtq);
    free(prod);
    free(r);
    free(q);
    CHECK(isfinite(rec) && rec <= 10.0, "%s (%ux%u): recon=%.3g > 10", tag, m,
          n, rec);
    CHECK(isfinite(orth) && orth <= 10.0, "%s (%ux%u): orth=%.3g > 10", tag, m,
          n, orth);
}

static void verify_qr_f32_host(const char *tag, uint32_t m, uint32_t n,
                               const float *orig, uint32_t ldo,
                               const float *fac, uint32_t lda, const float *tau)
{
    const uint32_t k = m < n ? m : n;
    const double eps = ldexp(1.0, -23);
    const double scale = eps * (double)(m > n ? m : n);

    // Promote fac/tau to double? No: form Q in FP32 via bm_cpu_qr_sormqr, then
    // evaluate ||A - Q*R||_F and ||Q^T*Q - I||_F strictly in FP64!
    float *qf = (float *)calloc((size_t)m * m, sizeof(float));
    double *qd = (double *)malloc((size_t)m * m * sizeof(double));
    double *rd = (double *)calloc((size_t)m * n, sizeof(double));
    double *prod = (double *)malloc((size_t)m * n * sizeof(double));
    double *qtq = (double *)malloc((size_t)m * m * sizeof(double));
    CHECK(qf && qd && rd && prod && qtq, "%s: OOM", tag);

    for (uint32_t i = 0u; i < m; i++) {
        qf[(size_t)i * m + i] = 1.0f;
    }
    bm_status st =
        bm_cpu_qr_sormqr(BM_QR_NO_TRANS, m, m, k, fac, lda, tau, qf, m, 0u);
    CHECK(st == BM_OK, "%s: sormqr failed (%d)", tag, (int)st);

    for (size_t i = 0u; i < (size_t)m * m; i++) {
        qd[i] = (double)qf[i];
    }
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = i; j < n; j++) {
            rd[(size_t)i * n + j] = (double)fac[(size_t)i * lda + j];
        }
    }

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                (int)m, 1.0, qd, (int)m, rd, (int)n, 0.0, prod, (int)n);
    double diff_ss = 0.0, orig_ss = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            double o = (double)orig[(size_t)i * ldo + j];
            double d = prod[(size_t)i * n + j] - o;
            diff_ss += d * d;
            orig_ss += o * o;
        }
    }
    double rec = (orig_ss == 0.0) ? sqrt(diff_ss)
                                  : (sqrt(diff_ss) / (sqrt(orig_ss) * scale));

    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)m, (int)m, (int)m,
                1.0, qd, (int)m, qd, (int)m, 0.0, qtq, (int)m);
    double orth_ss = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < m; j++) {
            double d = qtq[(size_t)i * m + j] - (i == j ? 1.0 : 0.0);
            orth_ss += d * d;
        }
    }
    double orth = sqrt(orth_ss) / scale;

    free(qtq);
    free(prod);
    free(rd);
    free(qd);
    free(qf);
    CHECK(isfinite(rec) && rec <= 10.0, "%s (%ux%u): recon=%.3g > 10", tag, m,
          n, rec);
    CHECK(isfinite(orth) && orth <= 10.0, "%s (%ux%u): orth=%.3g > 10", tag, m,
          n, orth);
}

static void verify_tsqr_f64(const char *tag, uint32_t m, uint32_t n,
                            const double *a, uint32_t lda, const double *r,
                            uint32_t ldr)
{
    const double eps = ldexp(1.0, -52);
    const double scale = eps * (double)(m > n ? m : n);
    // 1. Strict upper-triangular & non-negative diagonal
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(r[(size_t)i * ldr + i] >= 0.0 && isfinite(r[(size_t)i * ldr + i]),
              "%s: non-canonical diag R[%u,%u]=%.3g", tag, i, i,
              r[(size_t)i * ldr + i]);
        for (uint32_t j = 0u; j < i; j++) {
            CHECK(r[(size_t)i * ldr + j] == 0.0,
                  "%s: non-zero subdiag R[%u,%u]=%.3g", tag, i, j,
                  r[(size_t)i * ldr + j]);
        }
    }
    // 2. ||R^T R - A^T A||_F / (||A||_F^2 * eps * max(m, n)) <= 20
    double *ata = (double *)malloc((size_t)n * n * sizeof(double));
    double *rtr = (double *)malloc((size_t)n * n * sizeof(double));
    CHECK(ata && rtr, "%s: OOM", tag);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n, (int)m,
                1.0, a, (int)lda, a, (int)lda, 0.0, ata, (int)n);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n, (int)n,
                1.0, r, (int)ldr, r, (int)ldr, 0.0, rtr, (int)n);
    double diff_ss = 0.0;
    for (size_t i = 0u; i < (size_t)n * n; i++) {
        double d = rtr[i] - ata[i];
        diff_ss += d * d;
    }
    double na = frob_f64(a, m, n, lda);
    double res =
        (na == 0.0) ? sqrt(diff_ss) : (sqrt(diff_ss) / (na * na * scale));
    free(rtr);
    free(ata);
    CHECK(isfinite(res) && res <= 20.0, "%s (%ux%u): ||R^TR-A^TA||=%.3g > 20",
          tag, m, n, res);
}

static void verify_tsqr_f32(const char *tag, uint32_t m, uint32_t n,
                            const float *a, uint32_t lda, const float *r,
                            uint32_t ldr)
{
    const double eps = ldexp(1.0, -23);
    const double scale = eps * (double)(m > n ? m : n);
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(r[(size_t)i * ldr + i] >= 0.0f &&
                  isfinite(r[(size_t)i * ldr + i]),
              "%s: non-canonical diag R[%u,%u]=%.3g", tag, i, i,
              r[(size_t)i * ldr + i]);
        for (uint32_t j = 0u; j < i; j++) {
            CHECK(r[(size_t)i * ldr + j] == 0.0f,
                  "%s: non-zero subdiag R[%u,%u]=%.3g", tag, i, j,
                  r[(size_t)i * ldr + j]);
        }
    }
    double *ad = (double *)malloc((size_t)m * n * sizeof(double));
    double *rd = (double *)malloc((size_t)n * n * sizeof(double));
    double *ata = (double *)malloc((size_t)n * n * sizeof(double));
    double *rtr = (double *)malloc((size_t)n * n * sizeof(double));
    CHECK(ad && rd && ata && rtr, "%s: OOM", tag);
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            ad[(size_t)i * n + j] = (double)a[(size_t)i * lda + j];
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            rd[(size_t)i * n + j] = (double)r[(size_t)i * ldr + j];
        }
    }
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n, (int)m,
                1.0, ad, (int)n, ad, (int)n, 0.0, ata, (int)n);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n, (int)n,
                1.0, rd, (int)n, rd, (int)n, 0.0, rtr, (int)n);
    double diff_ss = 0.0;
    for (size_t i = 0u; i < (size_t)n * n; i++) {
        double d = rtr[i] - ata[i];
        diff_ss += d * d;
    }
    double na = frob_f64(ad, m, n, n);
    double res =
        (na == 0.0) ? sqrt(diff_ss) : (sqrt(diff_ss) / (na * na * scale));
    free(rtr);
    free(ata);
    free(rd);
    free(ad);
    CHECK(isfinite(res) && res <= 20.0, "%s (%ux%u): ||R^TR-A^TA||=%.3g > 20",
          tag, m, n, res);
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests (Validation, Edge Cases, Shapes, Ill-Cond, Parity, TSan)
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    double ad[16] = {1}, bd[16] = {1}, td[4] = {0}, rd[16] = {0};
    float af[16] = {1}, bf[16] = {1}, tf[4] = {0}, rf[16] = {0};

    // Null pointers & zero dimensions
    CHECK(bm_cpu_qr_dgeqrf(0, 4, ad, 4, td, 0) == BM_ERR_ARG, "m==0");
    CHECK(bm_cpu_qr_dgeqrf(4, 0, ad, 4, td, 0) == BM_ERR_ARG, "n==0");
    CHECK(bm_cpu_qr_dgeqrf(4, 4, NULL, 4, td, 0) == BM_ERR_ARG, "a==NULL");
    CHECK(bm_cpu_qr_dgeqrf(4, 4, ad, 4, NULL, 0) == BM_ERR_ARG, "tau==NULL");
    CHECK(bm_cpu_qr_dgeqrf(4, 4, ad, 3, td, 0) == BM_ERR_ARG, "lda<n");
    CHECK(bm_cpu_qr_dgeqrf(4, 4, ad, 4, td, BM_SME_MAX_THREADS + 1u) ==
              BM_ERR_RANGE,
          "threads range");
    CHECK(bm_cpu_qr_sgeqrf(0, 4, af, 4, tf, 0) == BM_ERR_ARG, "f32 m==0");
    CHECK(bm_cpu_qr_sgeqrf(4, 4, af, 3, tf, 0) == BM_ERR_ARG, "f32 lda<n");
    CHECK(bm_cpu_qr_sgeqrf(4, 4, af, 4, tf, BM_SME_MAX_THREADS + 1u) ==
              BM_ERR_RANGE,
          "f32 threads");

    // ORMQR validation + k == 0 identity no-op
    CHECK(bm_cpu_qr_dormqr((bm_qr_trans)9, 4, 4, 4, ad, 4, td, bd, 4, 0) ==
              BM_ERR_ARG,
          "bad trans");
    CHECK(bm_cpu_qr_dormqr(BM_QR_NO_TRANS, 4, 4, 5, ad, 5, td, bd, 4, 0) ==
              BM_ERR_ARG,
          "k>m");
    CHECK(bm_cpu_qr_dormqr(BM_QR_NO_TRANS, 4, 4, 2, ad, 1, td, bd, 4, 0) ==
              BM_ERR_ARG,
          "ormqr lda<k");
    CHECK(bm_cpu_qr_dormqr(BM_QR_NO_TRANS, 4, 4, 2, ad, 2, td, bd, 3, 0) ==
              BM_ERR_ARG,
          "ormqr ldc<nrhs");
    CHECK(bm_cpu_qr_dormqr(BM_QR_NO_TRANS, 4, 4, 0, NULL, 0, NULL, bd, 4, 0) ==
              BM_OK,
          "ormqr k==0");
    CHECK(bm_cpu_qr_sormqr(BM_QR_TRANS, 4, 4, 0, NULL, 0, NULL, bf, 4, 0) ==
              BM_OK,
          "sormqr k==0");

    // GELS / TSQR reject m < n
    CHECK(bm_cpu_qr_dgels(3, 4, 2, ad, 4, bd, 2, 0) == BM_ERR_ARG,
          "dgels m<n");
    CHECK(bm_cpu_qr_sgels(3, 4, 2, af, 4, bf, 2, 0) == BM_ERR_ARG,
          "sgels m<n");
    CHECK(bm_cpu_qr_tsqr_f64(3, 4, ad, 4, rd, 4, 0) == BM_ERR_ARG,
          "tsqr64 m<n");
    CHECK(bm_cpu_qr_tsqr_f32(3, 4, af, 4, rf, 4, 0) == BM_ERR_ARG,
          "tsqr32 m<n");
    CHECK(bm_cpu_qr_tsqr_gels_f64(3, 4, 2, ad, 4, bd, 2, rd, 2, 0) ==
              BM_ERR_ARG,
          "tsqr_gels64 m<n");
    CHECK(bm_cpu_qr_tsqr_gels_f32(3, 4, 2, af, 4, bf, 2, rf, 2, 0) ==
              BM_ERR_ARG,
          "tsqr_gels32 m<n");

    // Singular / zero-column GELS & TSQR_GELS return BM_ERR_RANGE
    memset(ad, 0, sizeof ad);
    memset(af, 0, sizeof af);
    CHECK(bm_cpu_qr_dgels(4, 4, 2, ad, 4, bd, 2, 0) == BM_ERR_RANGE,
          "dgels zero");
    CHECK(bm_cpu_qr_sgels(4, 4, 2, af, 4, bf, 2, 0) == BM_ERR_RANGE,
          "sgels zero");
    CHECK(bm_cpu_qr_tsqr_gels_f64(4, 4, 2, ad, 4, bd, 2, rd, 2, 0) ==
              BM_ERR_RANGE,
          "tsqr_gels64 zero");
    CHECK(bm_cpu_qr_tsqr_gels_f32(4, 4, 2, af, 4, bf, 2, rf, 2, 0) ==
              BM_ERR_RANGE,
          "tsqr_gels32 zero");

    // Exact rank-deficient (identical columns with exact binary representation)
    double rd_mat[16] = {2, 2, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1};
    double rd_rhs[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    CHECK(bm_cpu_qr_dgels(4, 4, 2, rd_mat, 4, rd_rhs, 2, 0) == BM_ERR_RANGE,
          "dgels rank-def");

    // bm_gpu_qr_supports
    CHECK(bm_gpu_qr_supports(BM_QR_F64, BM_QR_GPU) == BM_ERR_UNSUPPORTED,
          "f64 gpu unsupported");
    CHECK(bm_gpu_qr_supports(BM_QR_F64, BM_QR_HETERO) == BM_ERR_UNSUPPORTED,
          "f64 hetero unsupported");
    CHECK(bm_gpu_qr_supports(BM_QR_F64, BM_QR_CPU) == BM_OK, "f64 cpu ok");
    CHECK(bm_gpu_qr_supports(BM_QR_F32, BM_QR_GPU) == BM_OK, "f32 gpu ok");
    CHECK(bm_gpu_qr_supports(BM_QR_F32, BM_QR_HETERO) == BM_OK,
          "f32 hetero ok");
    CHECK(bm_gpu_qr_supports((bm_qr_dtype)9, BM_QR_AUTO) == BM_ERR_ARG,
          "bad dtype");
}

static void test_cpu_shapes_and_adversarial(void)
{
    const uint32_t shapes[][3] = {
        {1, 1, 1},     {1, 17, 19},   {17, 1, 5},    {31, 19, 23},
        {64, 192, 197},{65, 65, 71},  {129, 97, 103},{257, 193, 200},
        {513, 257, 263},
    };
    const size_t nshapes = sizeof(shapes) / sizeof(shapes[0]);
    for (size_t s = 0u; s < nshapes; s++) {
        uint32_t m = shapes[s][0], n = shapes[s][1], lda = shapes[s][2];
        uint32_t k = m < n ? m : n;
        // FP64 GEQRF + ORMQR invertibility + canary preservation
        double *orig = (double *)malloc((size_t)m * lda * sizeof(double));
        double *fac = (double *)malloc((size_t)m * lda * sizeof(double));
        double *tau = (double *)malloc((size_t)k * sizeof(double));
        make_general_f64(orig, m, n, lda, 100ULL + s);
        memcpy(fac, orig, (size_t)m * lda * sizeof(double));
        CHECK(bm_cpu_qr_dgeqrf(m, n, fac, lda, tau, 0u) == BM_OK,
              "dgeqrf %ux%u", m, n);
        CHECK(check_canary_f64(fac, m, n, lda), "dgeqrf canary %ux%u", m, n);
        verify_qr_f64("dgeqrf", m, n, orig, lda, fac, lda, tau, 0u);

        // Invertibility ORMQR: ||Q (Q^T C) - C||_F / (||C||_F * eps * max(m,n)) <= 10
        uint32_t nrhs = 13u, ldc = 17u;
        double *c_orig = (double *)malloc((size_t)m * ldc * sizeof(double));
        double *c_work = (double *)malloc((size_t)m * ldc * sizeof(double));
        make_general_f64(c_orig, m, nrhs, ldc, 500ULL + s);
        memcpy(c_work, c_orig, (size_t)m * ldc * sizeof(double));
        CHECK(bm_cpu_qr_dormqr(BM_QR_TRANS, m, nrhs, k, fac, lda, tau, c_work,
                               ldc, 0u) == BM_OK,
              "dormqr T");
        CHECK(bm_cpu_qr_dormqr(BM_QR_NO_TRANS, m, nrhs, k, fac, lda, tau,
                               c_work, ldc, 0u) == BM_OK,
              "dormqr N");
        CHECK(check_canary_f64(c_work, m, nrhs, ldc), "dormqr canary");
        double ds = 0.0, cs = 0.0;
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t j = 0u; j < nrhs; j++) {
                double d = c_work[(size_t)i * ldc + j] -
                           c_orig[(size_t)i * ldc + j];
                double cv = c_orig[(size_t)i * ldc + j];
                ds += d * d;
                cs += cv * cv;
            }
        }
        double rt = sqrt(ds) / (sqrt(cs) * ldexp(1.0, -52) *
                                (double)(m > n ? m : n));
        CHECK(isfinite(rt) && rt <= 10.0, "dormqr roundtrip %ux%u: %.3g", m, n,
              rt);
        free(c_work);
        free(c_orig);
        free(tau);
        free(fac);
        free(orig);

        // FP32 GEQRF + canary
        float *of = (float *)malloc((size_t)m * lda * sizeof(float));
        float *ff = (float *)malloc((size_t)m * lda * sizeof(float));
        float *tf = (float *)malloc((size_t)k * sizeof(float));
        make_general_f32(of, m, n, lda, 200ULL + s);
        memcpy(ff, of, (size_t)m * lda * sizeof(float));
        CHECK(bm_cpu_qr_sgeqrf(m, n, ff, lda, tf, 0u) == BM_OK,
              "sgeqrf %ux%u", m, n);
        CHECK(check_canary_f32(ff, m, n, lda), "sgeqrf canary %ux%u", m, n);
        verify_qr_f32_host("sgeqrf", m, n, of, lda, ff, lda, tf);
        free(tf);
        free(ff);
        free(of);
    }

    // Adversarial: all-zero, repeated columns, Wilkinson, Hilbert, extreme scales
    {
        const uint32_t n = 48u;
        double *orig = (double *)calloc((size_t)n * n, sizeof(double));
        double *fac = (double *)calloc((size_t)n * n, sizeof(double));
        double *tau = (double *)malloc(n * sizeof(double));

        // All-zero
        CHECK(bm_cpu_qr_dgeqrf(n, n, fac, n, tau, 0u) == BM_OK, "all-zero");
        verify_qr_f64("all-zero", n, n, orig, n, fac, n, tau, 0u);

        // Repeated columns (rank-deficient)
        make_general_f64(orig, n, n, n, 777ULL);
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 16u; j < 32u; j++) {
                orig[(size_t)i * n + j] = orig[(size_t)i * n + (j - 16u)];
            }
        }
        memcpy(fac, orig, (size_t)n * n * sizeof(double));
        CHECK(bm_cpu_qr_dgeqrf(n, n, fac, n, tau, 0u) == BM_OK, "rank-def");
        verify_qr_f64("rank-def", n, n, orig, n, fac, n, tau, 0u);

        // Wilkinson
        make_wilkinson_f64(orig, n, n);
        memcpy(fac, orig, (size_t)n * n * sizeof(double));
        CHECK(bm_cpu_qr_dgeqrf(n, n, fac, n, tau, 0u) == BM_OK, "wilkinson");
        verify_qr_f64("wilkinson", n, n, orig, n, fac, n, tau, 0u);

        // Hilbert
        make_hilbert_f64(orig, n, n, n);
        memcpy(fac, orig, (size_t)n * n * sizeof(double));
        CHECK(bm_cpu_qr_dgeqrf(n, n, fac, n, tau, 0u) == BM_OK, "hilbert");
        verify_qr_f64("hilbert", n, n, orig, n, fac, n, tau, 0u);

        // Extreme scaling (1e140 and 1e-140)
        make_general_f64(orig, n, n, n, 888ULL);
        for (size_t i = 0u; i < (size_t)n * n; i++) {
            orig[i] *= 1e140;
        }
        memcpy(fac, orig, (size_t)n * n * sizeof(double));
        CHECK(bm_cpu_qr_dgeqrf(n, n, fac, n, tau, 0u) == BM_OK, "scale-hi");
        verify_qr_f64("scale-hi", n, n, orig, n, fac, n, tau, 0u);

        for (size_t i = 0u; i < (size_t)n * n; i++) {
            orig[i] *= 1e-280;
        }
        memcpy(fac, orig, (size_t)n * n * sizeof(double));
        CHECK(bm_cpu_qr_dgeqrf(n, n, fac, n, tau, 0u) == BM_OK, "scale-lo");
        verify_qr_f64("scale-lo", n, n, orig, n, fac, n, tau, 0u);

        free(tau);
        free(fac);
        free(orig);
    }
}

static void test_cpu_gels_and_tsqr(void)
{
    // 1. Ill-conditioned exact-fit GELS & TSQR_GELS: kappa = 1e6 (FP64), 1e3 (FP32)
    {
        const uint32_t m = 257u, n = 97u, nrhs = 11u;
        const uint32_t lda = 103u, ldb = 15u, ldx = 17u;
        double *a = (double *)malloc((size_t)m * lda * sizeof(double));
        double *aw = (double *)malloc((size_t)m * lda * sizeof(double));
        double *xt = (double *)malloc((size_t)n * nrhs * sizeof(double));
        double *b = (double *)malloc((size_t)m * ldb * sizeof(double));
        double *bw = (double *)malloc((size_t)m * ldb * sizeof(double));
        double *xout = (double *)malloc((size_t)n * ldx * sizeof(double));
        make_ill_cond_f64(a, m, n, lda, 1e6, 901ULL);
        make_general_f64(xt, n, nrhs, nrhs, 902ULL);
        fill_canary(b, (size_t)m * ldb * sizeof(double));
        fill_canary(xout, (size_t)n * ldx * sizeof(double));
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m,
                    (int)nrhs, (int)n, 1.0, a, (int)lda, xt, (int)nrhs, 0.0, b,
                    (int)ldb);

        memcpy(aw, a, (size_t)m * lda * sizeof(double));
        memcpy(bw, b, (size_t)m * ldb * sizeof(double));
        CHECK(bm_cpu_qr_dgels(m, n, nrhs, aw, lda, bw, ldb, 0u) == BM_OK,
              "dgels ill-cond");
        CHECK(check_canary_f64(bw, m, nrhs, ldb), "dgels b canary");
        double es = 0.0, xs = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < nrhs; j++) {
                double d = bw[(size_t)i * ldb + j] - xt[(size_t)i * nrhs + j];
                double v = xt[(size_t)i * nrhs + j];
                es += d * d;
                xs += v * v;
            }
        }
        double rel = sqrt(es / xs);
        CHECK(isfinite(rel) && rel < 1e-8,
              "dgels kappa=1e6 rel_err=%.3g >= 1e-8", rel);

        CHECK(bm_cpu_qr_tsqr_gels_f64(m, n, nrhs, a, lda, b, ldb, xout, ldx,
                                      0u) == BM_OK,
              "tsqr_gels64 ill-cond");
        CHECK(check_canary_f64(xout, n, nrhs, ldx), "tsqr_gels64 x canary");
        es = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < nrhs; j++) {
                double d = xout[(size_t)i * ldx + j] - xt[(size_t)i * nrhs + j];
                es += d * d;
            }
        }
        double rel_ts = sqrt(es / xs);
        CHECK(isfinite(rel_ts) && rel_ts < 1e-8,
              "tsqr_gels64 kappa=1e6 rel_err=%.3g >= 1e-8", rel_ts);

        // FP32 kappa = 1e3
        float *af = (float *)malloc((size_t)m * lda * sizeof(float));
        float *afw = (float *)malloc((size_t)m * lda * sizeof(float));
        float *bf = (float *)malloc((size_t)m * ldb * sizeof(float));
        float *bfw = (float *)malloc((size_t)m * ldb * sizeof(float));
        float *xf = (float *)malloc((size_t)n * ldx * sizeof(float));
        double *a3 = (double *)malloc((size_t)m * n * sizeof(double));
        make_ill_cond_f64(a3, m, n, n, 1e3, 903ULL);
        fill_canary(af, (size_t)m * lda * sizeof(float));
        fill_canary(bf, (size_t)m * ldb * sizeof(float));
        fill_canary(xf, (size_t)n * ldx * sizeof(float));
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                af[(size_t)i * lda + j] = (float)a3[(size_t)i * n + j];
            }
        }
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t j = 0u; j < nrhs; j++) {
                double s = 0.0;
                for (uint32_t p = 0u; p < n; p++) {
                    s += (double)af[(size_t)i * lda + p] *
                         (double)(float)xt[(size_t)p * nrhs + j];
                }
                bf[(size_t)i * ldb + j] = (float)s;
            }
        }
        memcpy(afw, af, (size_t)m * lda * sizeof(float));
        memcpy(bfw, bf, (size_t)m * ldb * sizeof(float));
        CHECK(bm_cpu_qr_sgels(m, n, nrhs, afw, lda, bfw, ldb, 0u) == BM_OK,
              "sgels ill-cond");
        CHECK(bm_cpu_qr_tsqr_gels_f32(m, n, nrhs, af, lda, bf, ldb, xf, ldx,
                                      0u) == BM_OK,
              "tsqr_gels32 ill-cond");
        double es32 = 0.0, es32t = 0.0, xs32 = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < nrhs; j++) {
                double tr = (double)(float)xt[(size_t)i * nrhs + j];
                double d1 = (double)bfw[(size_t)i * ldb + j] - tr;
                double d2 = (double)xf[(size_t)i * ldx + j] - tr;
                es32 += d1 * d1;
                es32t += d2 * d2;
                xs32 += tr * tr;
            }
        }
        CHECK(sqrt(es32 / xs32) < 1e-2 && sqrt(es32t / xs32) < 1e-2,
              "f32 kappa=1e3 err=%.3g %.3g", sqrt(es32 / xs32),
              sqrt(es32t / xs32));
        free(a3);
        free(xf);
        free(bfw);
        free(bf);
        free(afw);
        free(af);
        free(xout);
        free(bw);
        free(b);
        free(xt);
        free(aw);
        free(a);
    }

    // 2. Non-zero residual overdetermined system: normal-eq orthogonality +
    //    exact parity against Apple $NEWLAPACK dgels_!
    {
        const uint32_t m = 513u, n = 129u, nrhs = 17u;
        double *a = (double *)malloc((size_t)m * n * sizeof(double));
        double *aw = (double *)malloc((size_t)m * n * sizeof(double));
        double *b = (double *)malloc((size_t)m * nrhs * sizeof(double));
        double *bw = (double *)malloc((size_t)m * nrhs * sizeof(double));
        double *r_vec = (double *)malloc((size_t)m * nrhs * sizeof(double));
        double *atr = (double *)malloc((size_t)n * nrhs * sizeof(double));
        make_general_f64(a, m, n, n, 1101ULL);
        make_general_f64(b, m, nrhs, nrhs, 1102ULL);
        memcpy(aw, a, (size_t)m * n * sizeof(double));
        memcpy(bw, b, (size_t)m * nrhs * sizeof(double));
        CHECK(bm_cpu_qr_dgels(m, n, nrhs, aw, n, bw, nrhs, 0u) == BM_OK,
              "dgels nonzero");

        // r = b - A * x
        memcpy(r_vec, b, (size_t)m * nrhs * sizeof(double));
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m,
                    (int)nrhs, (int)n, -1.0, a, (int)n, bw, (int)nrhs, 1.0,
                    r_vec, (int)nrhs);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)nrhs,
                    (int)m, 1.0, a, (int)n, r_vec, (int)nrhs, 0.0, atr,
                    (int)nrhs);
        double natr = frob_f64(atr, n, nrhs, nrhs);
        double na = frob_f64(a, m, n, n);
        double nr = frob_f64(r_vec, m, nrhs, nrhs);
        double orth = natr / (na * nr * ldexp(1.0, -52) * (double)m);
        CHECK(isfinite(orth) && orth <= 20.0,
              "dgels normal-eq orth=%.3g > 20", orth);

        // Compare against Apple $NEWLAPACK dgels_ (column-major)
        double *acol = (double *)malloc((size_t)m * n * sizeof(double));
        double *bcol = (double *)malloc((size_t)m * nrhs * sizeof(double));
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                acol[(size_t)j * m + i] = a[(size_t)i * n + j];
            }
            for (uint32_t j = 0u; j < nrhs; j++) {
                bcol[(size_t)j * m + i] = b[(size_t)i * nrhs + j];
            }
        }
        char tr = 'N';
        __LAPACK_int mi = (__LAPACK_int)m, ni = (__LAPACK_int)n,
                     ki = (__LAPACK_int)nrhs, info = 0, lw = -1;
        double wq = 0.0;
        dgels_(&tr, &mi, &ni, &ki, acol, &mi, bcol, &mi, &wq, &lw, &info);
        lw = (__LAPACK_int)wq;
        double *wk = (double *)malloc((size_t)lw * sizeof(double));
        dgels_(&tr, &mi, &ni, &ki, acol, &mi, bcol, &mi, wk, &lw, &info);
        CHECK(info == 0, "Apple dgels_ failed");
        double ds = 0.0, xs = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < nrhs; j++) {
                double ref = bcol[(size_t)j * m + i];
                double d = bw[(size_t)i * nrhs + j] - ref;
                ds += d * d;
                xs += ref * ref;
            }
        }
        double par = sqrt(ds / xs);
        CHECK(isfinite(par) && par < 1e-12, "dgels vs Apple parity=%.3g", par);
        free(wk);
        free(bcol);
        free(acol);
        free(atr);
        free(r_vec);
        free(bw);
        free(b);
        free(aw);
        free(a);
    }

    // 3. Tall-skinny TSQR FP64 & FP32 + Apple dgeqrf_/sgeqrf_ |R_ii| parity
    const uint32_t ts_shapes[][2] = {
        {4096, 17}, {16384, 64}, {65536, 128},
    };
    for (size_t s = 0u; s < 3u; s++) {
        uint32_t m = ts_shapes[s][0], n = ts_shapes[s][1];
        uint32_t lda = n + 5u, ldr = n + 3u;
        double *a = (double *)malloc((size_t)m * lda * sizeof(double));
        double *r = (double *)malloc((size_t)n * ldr * sizeof(double));
        make_general_f64(a, m, n, lda, 1300ULL + s);
        fill_canary(r, (size_t)n * ldr * sizeof(double));
        CHECK(bm_cpu_qr_tsqr_f64(m, n, a, lda, r, ldr, 0u) == BM_OK,
              "tsqr64 %ux%u", m, n);
        CHECK(check_canary_f64(r, n, n, ldr), "tsqr64 canary %ux%u", m, n);
        verify_tsqr_f64("cpu_tsqr64", m, n, a, lda, r, ldr);

        // Compare |R_ii| against Apple $NEWLAPACK dgeqrf_
        if (m <= 16384u) {
            double *acol = (double *)malloc((size_t)m * n * sizeof(double));
            double *tau = (double *)malloc((size_t)n * sizeof(double));
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    acol[(size_t)j * m + i] = a[(size_t)i * lda + j];
                }
            }
            __LAPACK_int mi = (__LAPACK_int)m, ni = (__LAPACK_int)n, info = 0,
                         lw = -1;
            double wq = 0.0;
            dgeqrf_(&mi, &ni, acol, &mi, tau, &wq, &lw, &info);
            lw = (__LAPACK_int)wq;
            double *wk = (double *)malloc((size_t)lw * sizeof(double));
            dgeqrf_(&mi, &ni, acol, &mi, tau, wk, &lw, &info);
            CHECK(info == 0, "Apple dgeqrf_ failed");
            double max_rel = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double ref = fabs(acol[(size_t)i * m + i]);
                double got = r[(size_t)i * ldr + i];
                double rel = fabs(got - ref) / (ref > 1.0 ? ref : 1.0);
                if (rel > max_rel) {
                    max_rel = rel;
                }
            }
            CHECK(max_rel < 1e-11, "tsqr64 |R_ii| vs Apple=%.3g", max_rel);
            free(wk);
            free(tau);
            free(acol);
        }

        // Tall-skinny dgels (routed internally through TSQR_GELS)
        if (m == 4096u) {
            uint32_t nrhs = 9u;
            double *b = (double *)malloc((size_t)m * nrhs * sizeof(double));
            double *bw = (double *)malloc((size_t)m * nrhs * sizeof(double));
            double *aw = (double *)malloc((size_t)m * lda * sizeof(double));
            double *rv = (double *)malloc((size_t)m * nrhs * sizeof(double));
            double *atr = (double *)malloc((size_t)n * nrhs * sizeof(double));
            make_general_f64(b, m, nrhs, nrhs, 1400ULL);
            memcpy(aw, a, (size_t)m * lda * sizeof(double));
            memcpy(bw, b, (size_t)m * nrhs * sizeof(double));
            CHECK(bm_cpu_qr_dgels(m, n, nrhs, aw, lda, bw, nrhs, 0u) == BM_OK,
                  "dgels tall-skinny");
            memcpy(rv, b, (size_t)m * nrhs * sizeof(double));
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m,
                        (int)nrhs, (int)n, -1.0, a, (int)lda, bw, (int)nrhs,
                        1.0, rv, (int)nrhs);
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n,
                        (int)nrhs, (int)m, 1.0, a, (int)lda, rv, (int)nrhs, 0.0,
                        atr, (int)nrhs);
            double orth = frob_f64(atr, n, nrhs, nrhs) /
                          (frob_f64(a, m, n, lda) *
                           frob_f64(rv, m, nrhs, nrhs) * ldexp(1.0, -52) *
                           (double)m);
            CHECK(isfinite(orth) && orth <= 20.0,
                  "dgels tall-skinny orth=%.3g", orth);
            free(atr);
            free(rv);
            free(aw);
            free(bw);
            free(b);
        }

        // FP32 TSQR
        float *af = (float *)malloc((size_t)m * lda * sizeof(float));
        float *rf = (float *)malloc((size_t)n * ldr * sizeof(float));
        make_general_f32(af, m, n, lda, 1500ULL + s);
        fill_canary(rf, (size_t)n * ldr * sizeof(float));
        CHECK(bm_cpu_qr_tsqr_f32(m, n, af, lda, rf, ldr, 0u) == BM_OK,
              "tsqr32 %ux%u", m, n);
        CHECK(check_canary_f32(rf, n, n, ldr), "tsqr32 canary %ux%u", m, n);
        verify_tsqr_f32("cpu_tsqr32", m, n, af, lda, rf, ldr);
        free(rf);
        free(af);
        free(r);
        free(a);
    }
}

typedef struct {
    int tid;
    int err;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *arg = (cpu_tsan_arg *)varg;
    const uint32_t m = 193u, n = 97u, nrhs = 7u;
    double *a = (double *)malloc((size_t)m * n * sizeof(double));
    double *aw = (double *)malloc((size_t)m * n * sizeof(double));
    double *tau = (double *)malloc((size_t)n * sizeof(double));
    double *b = (double *)malloc((size_t)m * nrhs * sizeof(double));
    double *r = (double *)malloc((size_t)n * n * sizeof(double));
    if (!a || !aw || !tau || !b || !r) {
        arg->err = 1;
        free(r);
        free(b);
        free(tau);
        free(aw);
        free(a);
        return NULL;
    }
    make_general_f64(a, m, n, n, 2000ULL + (uint64_t)arg->tid);
    make_general_f64(b, m, nrhs, nrhs, 2100ULL + (uint64_t)arg->tid);
    for (int it = 0; it < 3; it++) {
        memcpy(aw, a, (size_t)m * n * sizeof(double));
        if (bm_cpu_qr_dgeqrf(m, n, aw, n, tau, 0u) != BM_OK) {
            arg->err = 2;
        }
        if (bm_cpu_qr_tsqr_f64(m, n, a, n, r, n, 0u) != BM_OK) {
            arg->err = 3;
        }
        memcpy(aw, a, (size_t)m * n * sizeof(double));
        if (bm_cpu_qr_dgels(m, n, nrhs, aw, n, b, nrhs, 0u) != BM_OK) {
            arg->err = 4;
        }
    }
    free(r);
    free(b);
    free(tau);
    free(aw);
    free(a);
    return NULL;
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].err = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0,
              "pthread_create");
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].err == 0, "cpu tsan worker %d err=%d", i, args[i].err);
    }
}


// ---------------------------------------------------------------------------
// Metal GPU, Whole-Machine Lookahead (HETERO), AUTO, and TSan HW Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_buf(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes
                            options:MTLResourceStorageModePrivate];
}

static int blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src,
                     id<MTLBuffer> dst, size_t bytes)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        if (cmd == nil) {
            return 0;
        }
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (blit == nil) {
            return 0;
        }
        [blit copyFromBuffer:src
                sourceOffset:0u
                    toBuffer:dst
           destinationOffset:0u
                        size:bytes];
        [blit endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted;
    }
}

static void verify_qr_f32_gpu(const char *tag, bm_gpu_qr *eng,
                              id<MTLDevice> dev, uint32_t m, uint32_t n,
                              const float *orig, uint32_t ldo,
                              id<MTLBuffer> a_buf, uint32_t lda,
                              id<MTLBuffer> tau_buf)
{
    const uint32_t k = m < n ? m : n;
    const double eps = ldexp(1.0, -23);
    const double scale = eps * (double)(m > n ? m : n);

    id<MTLBuffer> q_buf = make_shared_buf(dev, (size_t)m * m * sizeof(float));
    CHECK(q_buf != nil, "%s: q_buf alloc failed", tag);
    float *qf = (float *)q_buf.contents;
    memset(qf, 0, (size_t)m * m * sizeof(float));
    for (uint32_t i = 0u; i < m; i++) {
        qf[(size_t)i * m + i] = 1.0f;
    }

    double ns = -1.0;
    bm_status st = bm_gpu_qr_sormqr(
        eng, BM_QR_NO_TRANS, m, m, k, (__bridge void *)a_buf, lda,
        (__bridge void *)tau_buf, (__bridge void *)q_buf, m, &ns);
    CHECK(st == BM_OK, "%s: gpu sormqr failed (%d)", tag, (int)st);
    CHECK(isfinite(ns) && ns >= 0.0, "%s: invalid gpu_ns=%.3g", tag, ns);

    const float *fac = (const float *)a_buf.contents;
    double *qd = (double *)malloc((size_t)m * m * sizeof(double));
    double *rd = (double *)calloc((size_t)m * n, sizeof(double));
    double *prod = (double *)malloc((size_t)m * n * sizeof(double));
    double *qtq = (double *)malloc((size_t)m * m * sizeof(double));
    CHECK(qd && rd && prod && qtq, "%s: OOM", tag);

    for (size_t i = 0u; i < (size_t)m * m; i++) {
        qd[i] = (double)qf[i];
    }
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = i; j < n; j++) {
            rd[(size_t)i * n + j] = (double)fac[(size_t)i * lda + j];
        }
    }

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                (int)m, 1.0, qd, (int)m, rd, (int)n, 0.0, prod, (int)n);
    double diff_ss = 0.0, orig_ss = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            double o = (double)orig[(size_t)i * ldo + j];
            double d = prod[(size_t)i * n + j] - o;
            diff_ss += d * d;
            orig_ss += o * o;
        }
    }
    double rec = (orig_ss == 0.0) ? sqrt(diff_ss)
                                  : (sqrt(diff_ss) / (sqrt(orig_ss) * scale));

    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)m, (int)m, (int)m,
                1.0, qd, (int)m, qd, (int)m, 0.0, qtq, (int)m);
    double orth_ss = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < m; j++) {
            double d = qtq[(size_t)i * m + j] - (i == j ? 1.0 : 0.0);
            orth_ss += d * d;
        }
    }
    double orth = sqrt(orth_ss) / scale;

    free(qtq);
    free(prod);
    free(rd);
    free(qd);
    CHECK(isfinite(rec) && rec <= 10.0, "%s (%ux%u): recon=%.3g > 10", tag, m,
          n, rec);
    CHECK(isfinite(orth) && orth <= 10.0, "%s (%ux%u): orth=%.3g > 10", tag, m,
          n, orth);
}

static void test_gpu_validation_and_private(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_qr *eng_gpu = NULL, *eng_het = NULL, *eng_cpu = NULL,
              *eng_auto = NULL;
    CHECK(bm_gpu_qr_create((__bridge void *)dev, (__bridge void *)q,
                           (bm_qr_mode)99, &eng_gpu, msg, sizeof msg) ==
              BM_ERR_ARG,
          "bad mode");
    CHECK(bm_gpu_qr_create((__bridge void *)dev, (__bridge void *)q, BM_QR_GPU,
                           NULL, msg, sizeof msg) == BM_ERR_ARG,
          "null out");
    bm_gpu_qr_free(NULL);

    CHECK(bm_gpu_qr_create((__bridge void *)dev, (__bridge void *)q, BM_QR_GPU,
                           &eng_gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_qr_create((__bridge void *)dev, (__bridge void *)q,
                           BM_QR_HETERO, &eng_het, msg, sizeof msg) == BM_OK,
          "create hetero: %s", msg);
    CHECK(bm_gpu_qr_create((__bridge void *)dev, (__bridge void *)q, BM_QR_CPU,
                           &eng_cpu, msg, sizeof msg) == BM_OK,
          "create cpu: %s", msg);
    CHECK(bm_gpu_qr_create((__bridge void *)dev, (__bridge void *)q, BM_QR_AUTO,
                           &eng_auto, msg, sizeof msg) == BM_OK,
          "create auto: %s", msg);

    // Split configuration validation
    CHECK(bm_gpu_qr_set_split(NULL, 0.5f) == BM_ERR_ARG, "split null");
    CHECK(bm_gpu_qr_set_split(eng_het, 1.5f) == BM_ERR_ARG, "split > 1");
    CHECK(bm_gpu_qr_set_split(eng_het, NAN) == BM_ERR_ARG, "split nan");
    CHECK(bm_gpu_qr_set_split(eng_het, 0.5f) == BM_OK, "split 0.5");
    CHECK(bm_gpu_qr_set_split(eng_het, 0.0f) == BM_OK, "split auto");

    const uint32_t m = 128u, n = 64u, nrhs = 16u;
    id<MTLBuffer> sh_a = make_shared_buf(dev, (size_t)m * n * sizeof(float));
    id<MTLBuffer> sh_t = make_shared_buf(dev, (size_t)n * sizeof(float));
    id<MTLBuffer> sh_c = make_shared_buf(dev, (size_t)m * nrhs * sizeof(float));
    id<MTLBuffer> sh_r = make_shared_buf(dev, (size_t)n * n * sizeof(float));
    id<MTLBuffer> tiny = make_shared_buf(dev, 16u);
    id<MTLBuffer> pr_a = make_private_buf(dev, (size_t)m * n * sizeof(float));
    id<MTLBuffer> pr_t = make_private_buf(dev, (size_t)n * sizeof(float));
    id<MTLBuffer> pr_c =
        make_private_buf(dev, (size_t)m * nrhs * sizeof(float));
    id<MTLBuffer> pr_r = make_private_buf(dev, (size_t)n * n * sizeof(float));
    CHECK(sh_a && sh_t && sh_c && sh_r && tiny && pr_a && pr_t && pr_c && pr_r,
          "alloc buffers");

    // Basic argument & undersized buffer checks
    CHECK(bm_gpu_qr_sgeqrf(eng_gpu, 0, n, (__bridge void *)sh_a, n,
                           (__bridge void *)sh_t, NULL) == BM_ERR_ARG,
          "gpu m==0");
    CHECK(bm_gpu_qr_sgeqrf(eng_gpu, m, n, (__bridge void *)sh_a, n - 1u,
                           (__bridge void *)sh_t, NULL) == BM_ERR_ARG,
          "gpu lda<n");
    CHECK(bm_gpu_qr_sgeqrf(eng_gpu, m, n, (__bridge void *)tiny, n,
                           (__bridge void *)sh_t, NULL) == BM_ERR_ARG,
          "gpu undersized a");
    CHECK(bm_gpu_qr_sgeqrf(eng_gpu, m, n, (__bridge void *)sh_a, n,
                           (__bridge void *)tiny, NULL) == BM_ERR_ARG,
          "gpu undersized tau");
    CHECK(bm_gpu_qr_sormqr(eng_gpu, (bm_qr_trans)9, m, nrhs, n,
                           (__bridge void *)sh_a, n, (__bridge void *)sh_t,
                           (__bridge void *)sh_c, nrhs, NULL) == BM_ERR_ARG,
          "gpu bad trans");
    CHECK(bm_gpu_qr_sormqr(eng_gpu, BM_QR_NO_TRANS, m, nrhs, m + 1u,
                           (__bridge void *)sh_a, m + 1u, (__bridge void *)sh_t,
                           (__bridge void *)sh_c, nrhs, NULL) == BM_ERR_ARG,
          "gpu k>m");
    CHECK(bm_gpu_qr_sormqr(eng_gpu, BM_QR_NO_TRANS, m, nrhs, 0u, NULL, 0u, NULL,
                           (__bridge void *)sh_c, nrhs, NULL) == BM_OK,
          "gpu k==0 noop");
    CHECK(bm_gpu_qr_sgels(eng_gpu, 32u, 64u, nrhs, (__bridge void *)sh_a, 64u,
                          (__bridge void *)sh_c, nrhs, NULL) == BM_ERR_ARG,
          "gpu sgels m<n");
    CHECK(bm_gpu_qr_tsqr_f32(eng_gpu, 32u, 64u, (__bridge void *)sh_a, 64u,
                             (__bridge void *)sh_r, 64u, NULL) == BM_ERR_ARG,
          "gpu tsqr m<n");
    CHECK(bm_gpu_qr_tsqr_f32(eng_gpu, m, n, (__bridge void *)sh_a, n,
                             (__bridge void *)tiny, n, NULL) == BM_ERR_ARG,
          "gpu tsqr undersized r");

    // Singular matrix in GPU and HETERO SGELS returns BM_ERR_RANGE
    memset(sh_a.contents, 0, (size_t)m * n * sizeof(float));
    make_general_f32((float *)sh_c.contents, m, nrhs, nrhs, 3001ULL);
    CHECK(bm_gpu_qr_sgels(eng_gpu, m, n, nrhs, (__bridge void *)sh_a, n,
                          (__bridge void *)sh_c, nrhs, NULL) == BM_ERR_RANGE,
          "gpu sgels singular");
    memset(sh_a.contents, 0, (size_t)m * n * sizeof(float));
    CHECK(bm_gpu_qr_sgels(eng_het, m, n, nrhs, (__bridge void *)sh_a, n,
                          (__bridge void *)sh_c, nrhs, NULL) == BM_ERR_RANGE,
          "hetero sgels singular");

    // Strict MTLStorageModePrivate rejection across EVERY active buffer slot
    // on BM_QR_CPU and BM_QR_HETERO
    bm_gpu_qr *host_engines[2] = {eng_cpu, eng_het};
    for (int e = 0; e < 2; e++) {
        bm_gpu_qr *he = host_engines[e];
        CHECK(bm_gpu_qr_sgeqrf(he, m, n, (__bridge void *)pr_a, n,
                               (__bridge void *)sh_t, NULL) == BM_ERR_ARG,
              "priv a rejected on host mode %d", e);
        CHECK(bm_gpu_qr_sgeqrf(he, m, n, (__bridge void *)sh_a, n,
                               (__bridge void *)pr_t, NULL) == BM_ERR_ARG,
              "priv tau rejected on host mode %d", e);
        CHECK(bm_gpu_qr_sormqr(he, BM_QR_NO_TRANS, m, nrhs, n,
                               (__bridge void *)pr_a, n, (__bridge void *)sh_t,
                               (__bridge void *)sh_c, nrhs, NULL) == BM_ERR_ARG,
              "priv ormqr a rejected %d", e);
        CHECK(bm_gpu_qr_sormqr(he, BM_QR_NO_TRANS, m, nrhs, n,
                               (__bridge void *)sh_a, n, (__bridge void *)pr_t,
                               (__bridge void *)sh_c, nrhs, NULL) == BM_ERR_ARG,
              "priv ormqr tau rejected %d", e);
        CHECK(bm_gpu_qr_sormqr(he, BM_QR_NO_TRANS, m, nrhs, n,
                               (__bridge void *)sh_a, n, (__bridge void *)sh_t,
                               (__bridge void *)pr_c, nrhs, NULL) == BM_ERR_ARG,
              "priv ormqr c rejected %d", e);
        CHECK(bm_gpu_qr_sormqr(he, BM_QR_NO_TRANS, m, nrhs, 0u, NULL, 0u, NULL,
                               (__bridge void *)pr_c, nrhs, NULL) == BM_ERR_ARG,
              "priv ormqr k==0 c rejected %d", e);
        CHECK(bm_gpu_qr_sgels(he, m, n, nrhs, (__bridge void *)pr_a, n,
                              (__bridge void *)sh_c, nrhs, NULL) == BM_ERR_ARG,
              "priv sgels a rejected %d", e);
        CHECK(bm_gpu_qr_sgels(he, m, n, nrhs, (__bridge void *)sh_a, n,
                              (__bridge void *)pr_c, nrhs, NULL) == BM_ERR_ARG,
              "priv sgels b rejected %d", e);
        CHECK(bm_gpu_qr_tsqr_f32(he, m, n, (__bridge void *)pr_a, n,
                                 (__bridge void *)sh_r, n, NULL) == BM_ERR_ARG,
              "priv tsqr a rejected %d", e);
        CHECK(bm_gpu_qr_tsqr_f32(he, m, n, (__bridge void *)sh_a, n,
                                 (__bridge void *)pr_r, n, NULL) == BM_ERR_ARG,
              "priv tsqr r rejected %d", e);
    }

    // Strict MTLStorageModePrivate acceptance + numerical accuracy on GPU & AUTO
    bm_gpu_qr *gpu_engines[2] = {eng_gpu, eng_auto};
    float *orig = (float *)malloc((size_t)m * n * sizeof(float));
    float *c_orig = (float *)malloc((size_t)m * nrhs * sizeof(float));
    float *xt = (float *)malloc((size_t)n * nrhs * sizeof(float));
    CHECK(orig && c_orig && xt, "OOM");
    make_general_f32(orig, m, n, n, 3100ULL);
    make_general_f32(c_orig, m, nrhs, nrhs, 3101ULL);
    make_general_f32(xt, n, nrhs, nrhs, 3102ULL);

    for (int e = 0; e < 2; e++) {
        bm_gpu_qr *ge = gpu_engines[e];
        // GEQRF + ORMQR on private buffers
        memcpy(sh_a.contents, orig, (size_t)m * n * sizeof(float));
        memcpy(sh_c.contents, c_orig, (size_t)m * nrhs * sizeof(float));
        CHECK(blit_copy(q, sh_a, pr_a, (size_t)m * n * sizeof(float)), "blit a");
        CHECK(blit_copy(q, sh_c, pr_c, (size_t)m * nrhs * sizeof(float)),
              "blit c");
        CHECK(bm_gpu_qr_sgeqrf(ge, m, n, (__bridge void *)pr_a, n,
                               (__bridge void *)pr_t, NULL) == BM_OK,
              "priv sgeqrf %d", e);
        CHECK(bm_gpu_qr_sormqr(ge, BM_QR_TRANS, m, nrhs, n,
                               (__bridge void *)pr_a, n, (__bridge void *)pr_t,
                               (__bridge void *)pr_c, nrhs, NULL) == BM_OK,
              "priv sormqr T %d", e);
        CHECK(bm_gpu_qr_sormqr(ge, BM_QR_NO_TRANS, m, nrhs, n,
                               (__bridge void *)pr_a, n, (__bridge void *)pr_t,
                               (__bridge void *)pr_c, nrhs, NULL) == BM_OK,
              "priv sormqr N %d", e);
        CHECK(blit_copy(q, pr_a, sh_a, (size_t)m * n * sizeof(float)),
              "blit a out");
        CHECK(blit_copy(q, pr_t, sh_t, (size_t)n * sizeof(float)),
              "blit t out");
        CHECK(blit_copy(q, pr_c, sh_c, (size_t)m * nrhs * sizeof(float)),
              "blit c out");
        verify_qr_f32_host("priv_sgeqrf", m, n, orig, n,
                           (const float *)sh_a.contents, n,
                           (const float *)sh_t.contents);
        double ds = 0.0, cs = 0.0;
        const float *cout = (const float *)sh_c.contents;
        for (size_t i = 0u; i < (size_t)m * nrhs; i++) {
            double d = (double)cout[i] - (double)c_orig[i];
            ds += d * d;
            cs += (double)c_orig[i] * (double)c_orig[i];
        }
        double inv_err = sqrt(ds) / (sqrt(cs) * ldexp(1.0, -23) * (double)m);
        CHECK(isfinite(inv_err) && inv_err <= 10.0,
              "priv sormqr invertibility=%.3g", inv_err);

        // SGELS on private buffers (exact-fit)
        memcpy(sh_a.contents, orig, (size_t)m * n * sizeof(float));
        float *bf = (float *)sh_c.contents;
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t j = 0u; j < nrhs; j++) {
                double s = 0.0;
                for (uint32_t p = 0u; p < n; p++) {
                    s += (double)orig[(size_t)i * n + p] *
                         (double)xt[(size_t)p * nrhs + j];
                }
                bf[(size_t)i * nrhs + j] = (float)s;
            }
        }
        CHECK(blit_copy(q, sh_a, pr_a, (size_t)m * n * sizeof(float)),
              "blit sgels a");
        CHECK(blit_copy(q, sh_c, pr_c, (size_t)m * nrhs * sizeof(float)),
              "blit sgels b");
        CHECK(bm_gpu_qr_sgels(ge, m, n, nrhs, (__bridge void *)pr_a, n,
                              (__bridge void *)pr_c, nrhs, NULL) == BM_OK,
              "priv sgels %d", e);
        CHECK(blit_copy(q, pr_c, sh_c, (size_t)n * nrhs * sizeof(float)),
              "blit sgels x");
        double es = 0.0, xs = 0.0;
        for (size_t i = 0u; i < (size_t)n * nrhs; i++) {
            double d = (double)bf[i] - (double)xt[i];
            es += d * d;
            xs += (double)xt[i] * (double)xt[i];
        }
        CHECK(sqrt(es / xs) < 1e-4, "priv sgels err=%.3g", sqrt(es / xs));

        // TSQR on private buffers
        memcpy(sh_a.contents, orig, (size_t)m * n * sizeof(float));
        CHECK(blit_copy(q, sh_a, pr_a, (size_t)m * n * sizeof(float)),
              "blit tsqr a");
        CHECK(bm_gpu_qr_tsqr_f32(ge, m, n, (__bridge void *)pr_a, n,
                                 (__bridge void *)pr_r, n, NULL) == BM_OK,
              "priv tsqr %d", e);
        CHECK(blit_copy(q, pr_r, sh_r, (size_t)n * n * sizeof(float)),
              "blit tsqr r");
        verify_tsqr_f32("priv_tsqr", m, n, orig, n,
                        (const float *)sh_r.contents, n);
    }

    free(xt);
    free(c_orig);
    free(orig);
    bm_gpu_qr_free(eng_auto);
    bm_gpu_qr_free(eng_cpu);
    bm_gpu_qr_free(eng_het);
    bm_gpu_qr_free(eng_gpu);
}

static void test_gpu_and_hetero_shapes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    const bm_qr_mode modes[4] = {BM_QR_GPU, BM_QR_HETERO, BM_QR_AUTO,
                                 BM_QR_CPU};
    const char *mnames[4] = {"GPU", "HETERO", "AUTO", "CPU"};
    bm_gpu_qr *engs[4] = {NULL, NULL, NULL, NULL};
    for (int mi = 0; mi < 4; mi++) {
        CHECK(bm_gpu_qr_create((__bridge void *)dev, (__bridge void *)q,
                               modes[mi], &engs[mi], msg, sizeof msg) == BM_OK,
              "create %s: %s", mnames[mi], msg);
    }

    // 1. GEQRF + ORMQR across edge, odd, padded, wide, aligned, and odd-lda
    //    large shapes (including 1024x1024 lda=1024 and lda=1025).
    const uint32_t shapes[][3] = {
        {1, 1, 1},       {17, 1, 5},        {1, 17, 19},
        {65, 65, 71},    {129, 97, 103},    {192, 320, 323},
        {384, 384, 389}, {640, 640, 640},   {1024, 1024, 1024},
        {1024, 1024, 1025},
    };
    const size_t nshapes = sizeof(shapes) / sizeof(shapes[0]);
    for (size_t s = 0u; s < nshapes; s++) {
        const uint32_t m = shapes[s][0], n = shapes[s][1], lda = shapes[s][2];
        const uint32_t k = m < n ? m : n;
        float *orig = (float *)malloc((size_t)m * lda * sizeof(float));
        CHECK(orig != NULL, "OOM");
        make_general_f32(orig, m, n, lda, 4000ULL + s);

        for (int mi = 0; mi < 4; mi++) {
            // Skip redundant slow CPU test on 1024x1024 lda=1025 (already covered
            // by 1024x1024 lda=1024 and all smaller padded shapes).
            if (modes[mi] == BM_QR_CPU && m == 1024u && lda == 1025u) {
                continue;
            }
            id<MTLBuffer> ab =
                make_shared_buf(dev, (size_t)m * lda * sizeof(float));
            id<MTLBuffer> tb = make_shared_buf(dev, (size_t)k * sizeof(float));
            CHECK(ab && tb, "alloc ab/tb");
            memcpy(ab.contents, orig, (size_t)m * lda * sizeof(float));
            double ns = -1.0;
            bm_status st = bm_gpu_qr_sgeqrf(engs[mi], m, n, (__bridge void *)ab,
                                            lda, (__bridge void *)tb, &ns);
            CHECK(st == BM_OK, "%s sgeqrf %ux%u lda=%u failed (%d)", mnames[mi],
                  m, n, lda, (int)st);
            CHECK(check_canary_f32((const float *)ab.contents, m, n, lda),
                  "%s sgeqrf canary %ux%u", mnames[mi], m, n);
            CHECK(isfinite(ns) && ns >= 0.0, "%s ns=%.3g", mnames[mi], ns);
            if (modes[mi] == BM_QR_CPU) {
                CHECK(ns == 0.0, "CPU mode should report gpu_ns==0");
            }
            if (modes[mi] == BM_QR_GPU && m >= 384u) {
                CHECK(ns > 0.0, "GPU mode should report gpu_ns>0");
            }
            char tag[64];
            snprintf(tag, sizeof tag, "%s_sgeqrf_%ux%u_ld%u", mnames[mi], m, n,
                     lda);
            verify_qr_f32_gpu(tag, engs[mi], dev, m, n, orig, lda, ab, lda, tb);

            // ORMQR back-and-forth invertibility with padded ldc
            const uint32_t nrhs = 19u, ldc = 23u;
            id<MTLBuffer> cb =
                make_shared_buf(dev, (size_t)m * ldc * sizeof(float));
            float *co = (float *)malloc((size_t)m * ldc * sizeof(float));
            CHECK(cb && co, "alloc cb");
            make_general_f32(co, m, nrhs, ldc, 4500ULL + s);
            memcpy(cb.contents, co, (size_t)m * ldc * sizeof(float));
            CHECK(bm_gpu_qr_sormqr(engs[mi], BM_QR_TRANS, m, nrhs, k,
                                   (__bridge void *)ab, lda,
                                   (__bridge void *)tb, (__bridge void *)cb,
                                   ldc, NULL) == BM_OK,
                  "%s sormqr T %ux%u", mnames[mi], m, n);
            CHECK(bm_gpu_qr_sormqr(engs[mi], BM_QR_NO_TRANS, m, nrhs, k,
                                   (__bridge void *)ab, lda,
                                   (__bridge void *)tb, (__bridge void *)cb,
                                   ldc, NULL) == BM_OK,
                  "%s sormqr N %ux%u", mnames[mi], m, n);
            CHECK(check_canary_f32((const float *)cb.contents, m, nrhs, ldc),
                  "%s sormqr canary %ux%u", mnames[mi], m, n);
            double ds = 0.0, cs = 0.0;
            const float *cw = (const float *)cb.contents;
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t j = 0u; j < nrhs; j++) {
                    double d = (double)cw[(size_t)i * ldc + j] -
                               (double)co[(size_t)i * ldc + j];
                    double cv = (double)co[(size_t)i * ldc + j];
                    ds += d * d;
                    cs += cv * cv;
                }
            }
            double inv_e = sqrt(ds) / (sqrt(cs) * ldexp(1.0, -23) *
                                       (double)(m > n ? m : n));
            CHECK(isfinite(inv_e) && inv_e <= 10.0,
                  "%s sormqr invertibility %ux%u: %.3g", mnames[mi], m, n,
                  inv_e);
            free(co);
        }
        free(orig);
    }

    // 2. GPU / HETERO / AUTO SGELS: ill-conditioned exact-fit + non-zero
    //    residual normal-equation orthogonality + Apple $NEWLAPACK sgels_ parity
    {
        const uint32_t m = 513u, n = 129u, nrhs = 17u;
        const uint32_t lda = 135u, ldb = 21u;
        float *a = (float *)malloc((size_t)m * lda * sizeof(float));
        float *b = (float *)malloc((size_t)m * ldb * sizeof(float));
        double *ad = (double *)malloc((size_t)m * n * sizeof(double));
        double *bd = (double *)malloc((size_t)m * nrhs * sizeof(double));
        double *xd = (double *)malloc((size_t)n * nrhs * sizeof(double));
        double *rv = (double *)malloc((size_t)m * nrhs * sizeof(double));
        double *atr = (double *)malloc((size_t)n * nrhs * sizeof(double));
        CHECK(a && b && ad && bd && xd && rv && atr, "OOM");
        make_general_f32(a, m, n, lda, 5001ULL);
        make_general_f32(b, m, nrhs, ldb, 5002ULL);
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                ad[(size_t)i * n + j] = (double)a[(size_t)i * lda + j];
            }
            for (uint32_t j = 0u; j < nrhs; j++) {
                bd[(size_t)i * nrhs + j] = (double)b[(size_t)i * ldb + j];
            }
        }

        // Apple $NEWLAPACK sgels_ reference
        float *acol = (float *)malloc((size_t)m * n * sizeof(float));
        float *bcol = (float *)malloc((size_t)m * nrhs * sizeof(float));
        CHECK(acol && bcol, "OOM");
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                acol[(size_t)j * m + i] = a[(size_t)i * lda + j];
            }
            for (uint32_t j = 0u; j < nrhs; j++) {
                bcol[(size_t)j * m + i] = b[(size_t)i * ldb + j];
            }
        }
        char tr = 'N';
        __LAPACK_int mi_l = (__LAPACK_int)m, ni_l = (__LAPACK_int)n,
                     ki_l = (__LAPACK_int)nrhs, info = 0, lw = -1;
        float wq = 0.0f;
        sgels_(&tr, &mi_l, &ni_l, &ki_l, acol, &mi_l, bcol, &mi_l, &wq, &lw,
               &info);
        lw = (__LAPACK_int)wq;
        float *wk = (float *)malloc((size_t)lw * sizeof(float));
        sgels_(&tr, &mi_l, &ni_l, &ki_l, acol, &mi_l, bcol, &mi_l, wk, &lw,
               &info);
        CHECK(info == 0, "Apple sgels_ failed");

        for (int mi = 0; mi < 3; mi++) {
            id<MTLBuffer> ab =
                make_shared_buf(dev, (size_t)m * lda * sizeof(float));
            id<MTLBuffer> bb =
                make_shared_buf(dev, (size_t)m * ldb * sizeof(float));
            memcpy(ab.contents, a, (size_t)m * lda * sizeof(float));
            memcpy(bb.contents, b, (size_t)m * ldb * sizeof(float));
            CHECK(bm_gpu_qr_sgels(engs[mi], m, n, nrhs, (__bridge void *)ab,
                                  lda, (__bridge void *)bb, ldb, NULL) == BM_OK,
                  "%s sgels failed", mnames[mi]);
            CHECK(check_canary_f32((const float *)bb.contents, m, nrhs, ldb),
                  "%s sgels canary", mnames[mi]);
            const float *xo = (const float *)bb.contents;
            double ds = 0.0, xs = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = 0u; j < nrhs; j++) {
                    double v = (double)xo[(size_t)i * ldb + j];
                    double ref = (double)bcol[(size_t)j * m + i];
                    xd[(size_t)i * nrhs + j] = v;
                    ds += (v - ref) * (v - ref);
                    xs += ref * ref;
                }
            }
            CHECK(sqrt(ds / xs) < 1e-4, "%s sgels vs Apple=%.3g", mnames[mi],
                  sqrt(ds / xs));
            memcpy(rv, bd, (size_t)m * nrhs * sizeof(double));
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m,
                        (int)nrhs, (int)n, -1.0, ad, (int)n, xd, (int)nrhs, 1.0,
                        rv, (int)nrhs);
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n,
                        (int)nrhs, (int)m, 1.0, ad, (int)n, rv, (int)nrhs, 0.0,
                        atr, (int)nrhs);
            double orth = frob_f64(atr, n, nrhs, nrhs) /
                          (frob_f64(ad, m, n, n) *
                           frob_f64(rv, m, nrhs, nrhs) * ldexp(1.0, -23) *
                           (double)m);
            CHECK(isfinite(orth) && orth <= 20.0,
                  "%s sgels normal-eq orth=%.3g", mnames[mi], orth);
        }
        free(wk);
        free(bcol);
        free(acol);
        free(atr);
        free(rv);
        free(xd);
        free(bd);
        free(ad);
        free(b);
        free(a);
    }

    // 3. GPU / HETERO / AUTO / CPU TSQR across all 3 tiers (n<=64, 64<n<=256,
    //    n>256) + padding canaries + Apple $NEWLAPACK sgeqrf_ |R_ii| parity.
    const uint32_t ts_shapes[][4] = {
        {4096, 17, 23, 21},      {16384, 64, 64, 64},
        {65536, 32, 37, 35},     {4096, 97, 101, 103},
        {16384, 128, 128, 128},  {16384, 200, 204, 200},
        {512, 300, 304, 304},
    };
    const size_t nts = sizeof(ts_shapes) / sizeof(ts_shapes[0]);
    for (size_t s = 0u; s < nts; s++) {
        const uint32_t m = ts_shapes[s][0], n = ts_shapes[s][1];
        const uint32_t lda = ts_shapes[s][2], ldr = ts_shapes[s][3];
        id<MTLBuffer> ab = make_shared_buf(dev, (size_t)m * lda * sizeof(float));
        CHECK(ab != nil, "tsqr ab alloc");
        make_general_f32((float *)ab.contents, m, n, lda, 6000ULL + s);

        // Compute Apple $NEWLAPACK sgeqrf_ |R_ii| reference once for this shape
        float *ref_diag = NULL;
        if (m <= 16384u && n <= 128u) {
            float *acol = (float *)malloc((size_t)m * n * sizeof(float));
            float *tau = (float *)malloc((size_t)n * sizeof(float));
            ref_diag = (float *)malloc((size_t)n * sizeof(float));
            CHECK(acol && tau && ref_diag, "OOM");
            const float *ap = (const float *)ab.contents;
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    acol[(size_t)j * m + i] = ap[(size_t)i * lda + j];
                }
            }
            __LAPACK_int mi_l = (__LAPACK_int)m, ni_l = (__LAPACK_int)n,
                         info = 0, lw = -1;
            float wq = 0.0f;
            sgeqrf_(&mi_l, &ni_l, acol, &mi_l, tau, &wq, &lw, &info);
            lw = (__LAPACK_int)wq;
            float *wk = (float *)malloc((size_t)lw * sizeof(float));
            sgeqrf_(&mi_l, &ni_l, acol, &mi_l, tau, wk, &lw, &info);
            CHECK(info == 0, "Apple sgeqrf_ failed");
            for (uint32_t i = 0u; i < n; i++) {
                ref_diag[i] = fabsf(acol[(size_t)i * m + i]);
            }
            free(wk);
            free(tau);
            free(acol);
        }

        for (int mi = 0; mi < 4; mi++) {
            id<MTLBuffer> rb =
                make_shared_buf(dev, (size_t)n * ldr * sizeof(float));
            CHECK(rb != nil, "tsqr rb alloc");
            fill_canary(rb.contents, (size_t)n * ldr * sizeof(float));
            double ns = -1.0;
            CHECK(bm_gpu_qr_tsqr_f32(engs[mi], m, n, (__bridge void *)ab, lda,
                                     (__bridge void *)rb, ldr, &ns) == BM_OK,
                  "%s tsqr %ux%u failed", mnames[mi], m, n);
            CHECK(check_canary_f32((const float *)rb.contents, n, n, ldr),
                  "%s tsqr canary %ux%u", mnames[mi], m, n);
            CHECK(isfinite(ns) && ns >= 0.0, "%s tsqr ns=%.3g", mnames[mi], ns);
            char tag[64];
            snprintf(tag, sizeof tag, "%s_tsqr_%ux%u", mnames[mi], m, n);
            verify_tsqr_f32(tag, m, n, (const float *)ab.contents, lda,
                            (const float *)rb.contents, ldr);
            if (ref_diag != NULL) {
                const float *rp = (const float *)rb.contents;
                double max_rel = 0.0;
                for (uint32_t i = 0u; i < n; i++) {
                    double ref = (double)ref_diag[i];
                    double got = (double)rp[(size_t)i * ldr + i];
                    double rel = fabs(got - ref) / (ref > 1.0 ? ref : 1.0);
                    if (rel > max_rel) {
                        max_rel = rel;
                    }
                }
                CHECK(max_rel < 1e-4, "%s tsqr |R_ii| vs Apple=%.3g", tag,
                      max_rel);
            }
        }
        free(ref_diag);
    }

    for (int mi = 0; mi < 4; mi++) {
        bm_gpu_qr_free(engs[mi]);
    }
}

typedef struct {
    bm_gpu_qr *eng;
    id<MTLDevice> dev;
    int tid;
    int err;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    gpu_tsan_arg *arg = (gpu_tsan_arg *)varg;
    @autoreleasepool {
        const uint32_t m = 256u, n = 128u, nrhs = 16u;
        const uint32_t tm = 4096u, tn = 64u;
        id<MTLBuffer> ab =
            make_shared_buf(arg->dev, (size_t)m * n * sizeof(float));
        id<MTLBuffer> tb = make_shared_buf(arg->dev, (size_t)n * sizeof(float));
        id<MTLBuffer> bb =
            make_shared_buf(arg->dev, (size_t)m * nrhs * sizeof(float));
        id<MTLBuffer> tab =
            make_shared_buf(arg->dev, (size_t)tm * tn * sizeof(float));
        id<MTLBuffer> trb =
            make_shared_buf(arg->dev, (size_t)tn * tn * sizeof(float));
        if (!ab || !tb || !bb || !tab || !trb) {
            arg->err = 1;
            return NULL;
        }
        make_general_f32((float *)tab.contents, tm, tn, tn,
                         7000ULL + (uint64_t)arg->tid);
        for (int it = 0; it < 2; it++) {
            make_general_f32((float *)ab.contents, m, n, n,
                             7100ULL + (uint64_t)(arg->tid * 10 + it));
            make_general_f32((float *)bb.contents, m, nrhs, nrhs,
                             7200ULL + (uint64_t)(arg->tid * 10 + it));
            if (bm_gpu_qr_sgeqrf(arg->eng, m, n, (__bridge void *)ab, n,
                                 (__bridge void *)tb, NULL) != BM_OK) {
                arg->err = 2;
                return NULL;
            }
            if (bm_gpu_qr_sormqr(arg->eng, BM_QR_TRANS, m, nrhs, n,
                                 (__bridge void *)ab, n, (__bridge void *)tb,
                                 (__bridge void *)bb, nrhs, NULL) != BM_OK) {
                arg->err = 3;
                return NULL;
            }
            make_general_f32((float *)ab.contents, m, n, n,
                             7300ULL + (uint64_t)(arg->tid * 10 + it));
            if (bm_gpu_qr_sgels(arg->eng, m, n, nrhs, (__bridge void *)ab, n,
                                (__bridge void *)bb, nrhs, NULL) != BM_OK) {
                arg->err = 4;
                return NULL;
            }
            if (bm_gpu_qr_tsqr_f32(arg->eng, tm, tn, (__bridge void *)tab, tn,
                                   (__bridge void *)trb, tn, NULL) != BM_OK) {
                arg->err = 5;
                return NULL;
            }
        }
    }
    return NULL;
}

static void test_gpu_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    const bm_qr_mode modes[2] = {BM_QR_GPU, BM_QR_HETERO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_qr *eng = NULL;
        CHECK(bm_gpu_qr_create((__bridge void *)dev, (__bridge void *)q,
                               modes[mi], &eng, msg, sizeof msg) == BM_OK,
              "create shared handle: %s", msg);
        pthread_t th[4];
        gpu_tsan_arg args[4];
        for (int i = 0; i < 4; i++) {
            args[i].eng = eng;
            args[i].dev = dev;
            args[i].tid = i;
            args[i].err = 0;
            CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]) == 0,
                  "pthread_create gpu");
        }
        for (int i = 0; i < 4; i++) {
            pthread_join(th[i], NULL);
            CHECK(args[i].err == 0, "gpu tsan mode=%d worker=%d err=%d", mi, i,
                  args[i].err);
        }
        bm_gpu_qr_free(eng);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) {
                fprintf(stderr, "failed to create Metal command queue\n");
                return 1;
            }
            test_gpu_validation_and_private(dev, q);
            test_gpu_and_hetero_shapes(dev, q);
            test_gpu_concurrency(dev, q);
        }
    } else {
        test_cpu_validation();
        test_cpu_shapes_and_adversarial();
        test_cpu_gels_and_tsqr();
        test_cpu_concurrency();
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_qr: %d failure(s)\n", g_failures);
        return 1;
    }
    return 0;
}
