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

#include <baremetal/eigen.h>
#include <baremetal/sme.h>

static int g_failures = 0;
static pthread_mutex_t g_fail_mu = PTHREAD_MUTEX_INITIALIZER;

static void record_failure(const char *file, int line, const char *msg)
{
    pthread_mutex_lock(&g_fail_mu);
    fprintf(stderr, "FAIL [%s:%d]: %s\n", file, line, msg);
    g_failures++;
    pthread_mutex_unlock(&g_fail_mu);
}

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            char _buf[512];                                                    \
            snprintf(_buf, sizeof _buf, fmt, ##__VA_ARGS__);                   \
            record_failure(__FILE__, __LINE__, _buf);                          \
            return;                                                            \
        }                                                                      \
    } while (0)

#define CHECK_RET(cond, ret, fmt, ...)                                         \
    do {                                                                       \
        if (!(cond)) {                                                         \
            char _buf[512];                                                    \
            snprintf(_buf, sizeof _buf, fmt, ##__VA_ARGS__);                   \
            record_failure(__FILE__, __LINE__, _buf);                          \
            return (ret);                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Deterministic PRNG, Canary Fillers, and Pure-Double 100%-Element Verifiers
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
        const size_t pad = (ld - cols) * sizeof(double);
        for (size_t b = 0u; b < pad; b++) {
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
        const size_t pad = (ld - cols) * sizeof(float);
        for (size_t b = 0u; b < pad; b++) {
            if (p[b] != 0xA5) {
                return 0;
            }
        }
    }
    return 1;
}

// Builds an n x n symmetric matrix in double with NaN poisoning the unread
// opposite triangle! Also fills full_out (dense n x n) if non-NULL.
static void fill_sym_poison_f64(double *a, uint32_t n, uint32_t lda,
                                bm_eigen_uplo uplo, double *full_out, prng *rng)
{
    fill_canary(a, (size_t)n * lda * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double v = prng_f64(rng);
            if (i == j) {
                v += 0.25;
            }
            if (full_out != NULL) {
                full_out[(size_t)i * n + j] = v;
                full_out[(size_t)j * n + i] = v;
            }
            if (uplo == BM_EIGEN_LOWER) {
                a[(size_t)i * lda + j] = v;
                if (i != j) {
                    a[(size_t)j * lda + i] = (double)NAN;
                }
            } else {
                a[(size_t)j * lda + i] = v;
                if (i != j) {
                    a[(size_t)i * lda + j] = (double)NAN;
                }
            }
        }
    }
}

static void fill_sym_poison_f32(float *a, uint32_t n, uint32_t lda,
                                bm_eigen_uplo uplo, double *full_out, prng *rng)
{
    fill_canary(a, (size_t)n * lda * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            float v = (float)prng_f64(rng);
            if (i == j) {
                v += 0.25f;
            }
            if (full_out != NULL) {
                full_out[(size_t)i * n + j] = (double)v;
                full_out[(size_t)j * n + i] = (double)v;
            }
            if (uplo == BM_EIGEN_LOWER) {
                a[(size_t)i * lda + j] = v;
                if (i != j) {
                    a[(size_t)j * lda + i] = NAN;
                }
            } else {
                a[(size_t)j * lda + i] = v;
                if (i != j) {
                    a[(size_t)i * lda + j] = NAN;
                }
            }
        }
    }
}

// Writes full symmetric matrix S into active triangle of a and poisons the
// opposite triangle with NaN.
static void pack_sym_poison_f64(const double *full, double *a, uint32_t n,
                                uint32_t lda, bm_eigen_uplo uplo)
{
    fill_canary(a, (size_t)n * lda * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            const double v = full[(size_t)i * n + j];
            if (uplo == BM_EIGEN_LOWER) {
                a[(size_t)i * lda + j] = v;
                if (i != j) {
                    a[(size_t)j * lda + i] = (double)NAN;
                }
            } else {
                a[(size_t)j * lda + i] = v;
                if (i != j) {
                    a[(size_t)i * lda + j] = (double)NAN;
                }
            }
        }
    }
}

static void pack_sym_poison_f32(const double *full, float *a, uint32_t n,
                                uint32_t lda, bm_eigen_uplo uplo,
                                double *full_rounded)
{
    fill_canary(a, (size_t)n * lda * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            const float v = (float)full[(size_t)i * n + j];
            if (full_rounded != NULL) {
                full_rounded[(size_t)i * n + j] = (double)v;
                full_rounded[(size_t)j * n + i] = (double)v;
            }
            if (uplo == BM_EIGEN_LOWER) {
                a[(size_t)i * lda + j] = v;
                if (i != j) {
                    a[(size_t)j * lda + i] = NAN;
                }
            } else {
                a[(size_t)j * lda + i] = v;
                if (i != j) {
                    a[(size_t)i * lda + j] = NAN;
                }
            }
        }
    }
}

// Pure-double 100%-element SYEVD verifier:
//   rec  = ||A*Q - Q*diag(w)||_F / (||A||_F * eps * N)
//   orth = ||Q^T*Q - I||_F / (eps * N)
static int verify_syevd_d(const char *tag, uint32_t n, const double *a_full,
                          const double *q_dense, const double *w, double eps,
                          double tol, double *rec_out, double *orth_out)
{
    for (uint32_t i = 0u; i < n; i++) {
        CHECK_RET(isfinite(w[i]), 0, "%s: non-finite w[%u]", tag, i);
        if (i > 0u) {
            CHECK_RET(w[i] >= w[i - 1u], 0, "%s: non-ascending w[%u]=%g < %g",
                      tag, i, w[i], w[i - 1u]);
        }
    }
    double *aq = (double *)malloc((size_t)n * n * sizeof(double));
    double *qtq = (double *)malloc((size_t)n * n * sizeof(double));
    CHECK_RET(aq != NULL && qtq != NULL, 0, "%s: oom", tag);

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n,
                (int)n, 1.0, a_full, (int)n, q_dense, (int)n, 0.0, aq, (int)n);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n, (int)n,
                1.0, q_dense, (int)n, q_dense, (int)n, 0.0, qtq, (int)n);

    // Scale by max|A| so extreme 1e±120 matrices never overflow/underflow sum of squares!
    double amax = 0.0;
    for (size_t i = 0u; i < (size_t)n * n; i++) {
        const double av = fabs(a_full[i]);
        if (av > amax) {
            amax = av;
        }
    }
    const double inv = amax > 0.0 ? 1.0 / amax : 1.0;

    double an2 = 0.0, r2 = 0.0, o2 = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            const size_t idx = (size_t)i * n + j;
            const double av = a_full[idx] * inv;
            an2 += av * av;
            const double dv = (aq[idx] - q_dense[idx] * w[j]) * inv;
            r2 += dv * dv;
            const double ov = qtq[idx] - (i == j ? 1.0 : 0.0);
            o2 += ov * ov;
        }
    }
    free(aq);
    free(qtq);

    const double anrm = sqrt(an2);
    const double rec =
        anrm > 0.0 ? sqrt(r2) / (anrm * eps * (double)n) : sqrt(r2);
    const double orth = sqrt(o2) / (eps * (double)n);
    if (rec_out != NULL) {
        *rec_out = rec;
    }
    if (orth_out != NULL) {
        *orth_out = orth;
    }
    CHECK_RET(isfinite(rec) && rec <= tol, 0,
              "%s: n=%u rec=%.3f > %.1f (orth=%.3f)", tag, n, rec, tol, orth);
    CHECK_RET(isfinite(orth) && orth <= tol, 0,
              "%s: n=%u orth=%.3f > %.1f (rec=%.3f)", tag, n, orth, tol, rec);
    return 1;
}

// Pure-double 100%-element GESVD / RSVD verifier.
static int verify_svd_d(const char *tag, uint32_t m, uint32_t n, uint32_t k,
                        const double *a_full, const double *s,
                        const double *u_dense, const double *vt_dense,
                        double eps, double tol, int check_recon)
{
    for (uint32_t i = 0u; i < k; i++) {
        CHECK_RET(isfinite(s[i]) && s[i] >= 0.0, 0, "%s: bad s[%u]=%g", tag, i,
                  s[i]);
        if (i > 0u) {
            CHECK_RET(s[i - 1u] >= s[i], 0, "%s: non-descending s[%u]=%g > %g",
                      tag, i, s[i], s[i - 1u]);
        }
    }
    const double mx = (double)(m > n ? m : n);
    double *utu = (double *)malloc((size_t)k * k * sizeof(double));
    double *vtv = (double *)malloc((size_t)k * k * sizeof(double));
    CHECK_RET(utu != NULL && vtv != NULL, 0, "%s: oom", tag);

    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)k, (int)k, (int)m,
                1.0, u_dense, (int)k, u_dense, (int)k, 0.0, utu, (int)k);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)k, (int)k, (int)n,
                1.0, vt_dense, (int)n, vt_dense, (int)n, 0.0, vtv, (int)k);
    double ou2 = 0.0, ov2 = 0.0;
    for (uint32_t i = 0u; i < k; i++) {
        for (uint32_t j = 0u; j < k; j++) {
            const double du = utu[(size_t)i * k + j] - (i == j ? 1.0 : 0.0);
            const double dv = vtv[(size_t)i * k + j] - (i == j ? 1.0 : 0.0);
            ou2 += du * du;
            ov2 += dv * dv;
        }
    }
    free(utu);
    free(vtv);
    const double ou = sqrt(ou2) / (eps * mx);
    const double ov = sqrt(ov2) / (eps * mx);
    CHECK_RET(isfinite(ou) && ou <= tol, 0, "%s: %ux%u k=%u ou=%.3f > %.1f",
              tag, m, n, k, ou, tol);
    CHECK_RET(isfinite(ov) && ov <= tol, 0, "%s: %ux%u k=%u ov=%.3f > %.1f",
              tag, m, n, k, ov, tol);

    if (!check_recon) {
        return 1;
    }

    double *us = (double *)malloc((size_t)m * k * sizeof(double));
    double *rec_m = (double *)malloc((size_t)m * n * sizeof(double));
    CHECK_RET(us != NULL && rec_m != NULL, 0, "%s: oom", tag);

    double amax = 0.0;
    for (size_t i = 0u; i < (size_t)m * n; i++) {
        const double av = fabs(a_full[i]);
        if (av > amax) {
            amax = av;
        }
    }
    const double inv = amax > 0.0 ? 1.0 / amax : 1.0;

    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < k; j++) {
            us[(size_t)i * k + j] = u_dense[(size_t)i * k + j] * (s[j] * inv);
        }
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                (int)k, 1.0, us, (int)k, vt_dense, (int)n, 0.0, rec_m, (int)n);
    double an2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < (size_t)m * n; i++) {
        const double av = a_full[i] * inv;
        const double dv = av - rec_m[i];
        an2 += av * av;
        r2 += dv * dv;
    }
    free(us);
    free(rec_m);
    const double anrm = sqrt(an2);
    const double rec = anrm > 0.0 ? sqrt(r2) / (anrm * eps * mx) : sqrt(r2);
    CHECK_RET(isfinite(rec) && rec <= tol, 0,
              "%s: %ux%u k=%u rec=%.3f > %.1f (ou=%.3f ov=%.3f)", tag, m, n, k,
              rec, tol, ou, ov);
    return 1;
}

// Reference $NEWLAPACK dsyevd_ / ssyevd_ eigenvalues for parity checks.
static int apple_dsyevd_w(uint32_t n, const double *a_full, double *w_out)
{
    double *ac = (double *)malloc((size_t)n * n * sizeof(double));
    if (ac == NULL) {
        return 0;
    }
    // Symmetric matrix -> row-major == col-major.
    memcpy(ac, a_full, (size_t)n * n * sizeof(double));
    char jobz = 'N', uplo = 'L';
    __LAPACK_int N = (__LAPACK_int)n, lda = N, lwork = -1, liwork = -1, info = 0;
    double wq = 0.0;
    __LAPACK_int iwq = 0;
    dsyevd_(&jobz, &uplo, &N, ac, &lda, w_out, &wq, &lwork, &iwq, &liwork,
            &info);
    lwork = (__LAPACK_int)wq + 1;
    liwork = iwq + 1;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    __LAPACK_int *iwork =
        (__LAPACK_int *)malloc((size_t)liwork * sizeof(__LAPACK_int));
    if (work == NULL || iwork == NULL) {
        free(ac);
        free(work);
        free(iwork);
        return 0;
    }
    dsyevd_(&jobz, &uplo, &N, ac, &lda, w_out, work, &lwork, iwork, &liwork,
            &info);
    free(ac);
    free(work);
    free(iwork);
    return info == 0;
}

static int apple_ssyevd_w(uint32_t n, const double *a_full, float *w_out)
{
    float *ac = (float *)malloc((size_t)n * n * sizeof(float));
    if (ac == NULL) {
        return 0;
    }
    for (size_t i = 0u; i < (size_t)n * n; i++) {
        ac[i] = (float)a_full[i];
    }
    char jobz = 'N', uplo = 'L';
    __LAPACK_int N = (__LAPACK_int)n, lda = N, lwork = -1, liwork = -1, info = 0;
    float wq = 0.0f;
    __LAPACK_int iwq = 0;
    ssyevd_(&jobz, &uplo, &N, ac, &lda, w_out, &wq, &lwork, &iwq, &liwork,
            &info);
    lwork = (__LAPACK_int)wq + 1;
    liwork = iwq + 1;
    float *work = (float *)malloc((size_t)lwork * sizeof(float));
    __LAPACK_int *iwork =
        (__LAPACK_int *)malloc((size_t)liwork * sizeof(__LAPACK_int));
    if (work == NULL || iwork == NULL) {
        free(ac);
        free(work);
        free(iwork);
        return 0;
    }
    ssyevd_(&jobz, &uplo, &N, ac, &lda, w_out, work, &lwork, iwork, &liwork,
            &info);
    free(ac);
    free(work);
    free(iwork);
    return info == 0;
}

static int apple_dgesdd_s(uint32_t m, uint32_t n, const double *a_rm,
                          double *s_out)
{
    double *ac = (double *)malloc((size_t)m * n * sizeof(double));
    if (ac == NULL) {
        return 0;
    }
    for (uint32_t r = 0u; r < m; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            ac[(size_t)c * m + r] = a_rm[(size_t)r * n + c];
        }
    }
    char jobz = 'N';
    __LAPACK_int M = (__LAPACK_int)m, N = (__LAPACK_int)n, lda = M, ldu = 1,
                 ldvt = 1, lwork = -1, info = 0;
    __LAPACK_int k = M < N ? M : N;
    __LAPACK_int *iwork =
        (__LAPACK_int *)malloc((size_t)(8 * k) * sizeof(__LAPACK_int));
    double wq = 0.0, dummy = 0.0;
    dgesdd_(&jobz, &M, &N, ac, &lda, s_out, &dummy, &ldu, &dummy, &ldvt, &wq,
            &lwork, iwork, &info);
    lwork = (__LAPACK_int)wq + 1;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    if (work == NULL || iwork == NULL) {
        free(ac);
        free(work);
        free(iwork);
        return 0;
    }
    dgesdd_(&jobz, &M, &N, ac, &lda, s_out, &dummy, &ldu, &dummy, &ldvt, work,
            &lwork, iwork, &info);
    free(ac);
    free(work);
    free(iwork);
    return info == 0;
}

static int apple_sgesdd_s(uint32_t m, uint32_t n, const float *a_rm,
                          float *s_out)
{
    float *ac = (float *)malloc((size_t)m * n * sizeof(float));
    if (ac == NULL) {
        return 0;
    }
    for (uint32_t r = 0u; r < m; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            ac[(size_t)c * m + r] = a_rm[(size_t)r * n + c];
        }
    }
    char jobz = 'N';
    __LAPACK_int M = (__LAPACK_int)m, N = (__LAPACK_int)n, lda = M, ldu = 1,
                 ldvt = 1, lwork = -1, info = 0;
    __LAPACK_int k = M < N ? M : N;
    __LAPACK_int *iwork =
        (__LAPACK_int *)malloc((size_t)(8 * k) * sizeof(__LAPACK_int));
    float wq = 0.0f, dummy = 0.0f;
    sgesdd_(&jobz, &M, &N, ac, &lda, s_out, &dummy, &ldu, &dummy, &ldvt, &wq,
            &lwork, iwork, &info);
    lwork = (__LAPACK_int)wq + 1;
    float *work = (float *)malloc((size_t)lwork * sizeof(float));
    if (work == NULL || iwork == NULL) {
        free(ac);
        free(work);
        free(iwork);
        return 0;
    }
    sgesdd_(&jobz, &M, &N, ac, &lda, s_out, &dummy, &ldu, &dummy, &ldvt, work,
            &lwork, iwork, &info);
    free(ac);
    free(work);
    free(iwork);
    return info == 0;
}

// Builds a random orthogonal matrix Q (n x n) in double via Householder QR.
static void build_rand_orth_f64(uint32_t n, double *q_out, prng *rng)
{
    double *a = (double *)malloc((size_t)n * n * sizeof(double));
    double *tau = (double *)malloc((size_t)n * sizeof(double));
    for (size_t i = 0u; i < (size_t)n * n; i++) {
        a[i] = prng_f64(rng);
    }
    __LAPACK_int N = (__LAPACK_int)n, lda = N, lwork = -1, info = 0;
    double wq = 0.0;
    dgeqrf_(&N, &N, a, &lda, tau, &wq, &lwork, &info);
    lwork = (__LAPACK_int)wq + 1;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    dgeqrf_(&N, &N, a, &lda, tau, work, &lwork, &info);
    free(work);
    lwork = -1;
    dorgqr_(&N, &N, &N, a, &lda, tau, &wq, &lwork, &info);
    lwork = (__LAPACK_int)wq + 1;
    work = (double *)malloc((size_t)lwork * sizeof(double));
    dorgqr_(&N, &N, &N, a, &lda, tau, work, &lwork, &info);
    // Transpose col-major Q into row-major q_out
    for (uint32_t r = 0u; r < n; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            q_out[(size_t)r * n + c] = a[(size_t)c * n + r];
        }
    }
    free(work);
    free(tau);
    free(a);
}

// Builds A = Q * diag(eigvals) * Q^T (exact symmetric with prescribed spectrum).
static void build_sym_with_spectrum(uint32_t n, const double *eigvals,
                                    double *a_full, prng *rng)
{
    double *q = (double *)malloc((size_t)n * n * sizeof(double));
    double *qd = (double *)malloc((size_t)n * n * sizeof(double));
    build_rand_orth_f64(n, q, rng);
    for (uint32_t r = 0u; r < n; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            qd[(size_t)r * n + c] = q[(size_t)r * n + c] * eigvals[c];
        }
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n, (int)n,
                1.0, qd, (int)n, q, (int)n, 0.0, a_full, (int)n);
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < i; j++) {
            const double sym =
                0.5 * (a_full[(size_t)i * n + j] + a_full[(size_t)j * n + i]);
            a_full[(size_t)i * n + j] = sym;
            a_full[(size_t)j * n + i] = sym;
        }
    }
    free(q);
    free(qd);
}

// Builds A (m x n) = U * diag(sigma) * V^T with prescribed singular values!
static void build_rect_with_sigma(uint32_t m, uint32_t n, const double *sigma,
                                  double *a_full, prng *rng)
{
    const uint32_t k = m < n ? m : n;
    double *u = (double *)malloc((size_t)m * m * sizeof(double));
    double *v = (double *)malloc((size_t)n * n * sizeof(double));
    double *us = (double *)malloc((size_t)m * k * sizeof(double));
    build_rand_orth_f64(m, u, rng);
    build_rand_orth_f64(n, v, rng);
    for (uint32_t r = 0u; r < m; r++) {
        for (uint32_t c = 0u; c < k; c++) {
            us[(size_t)r * k + c] = u[(size_t)r * m + c] * sigma[c];
        }
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)n, (int)k,
                1.0, us, (int)k, v, (int)n, 0.0, a_full, (int)n);
    free(u);
    free(v);
    free(us);
}

// ---------------------------------------------------------------------------
// 1. Validation & Error-Handling Tests (CPU + Supports)
// ---------------------------------------------------------------------------

static void test_validation_cpu(void)
{
    // Supports matrix
    CHECK(bm_gpu_eigen_supports(BM_EIGEN_F32, BM_EIGEN_AUTO) == BM_OK,
          "F32 AUTO");
    CHECK(bm_gpu_eigen_supports(BM_EIGEN_F32, BM_EIGEN_GPU) == BM_OK,
          "F32 GPU");
    CHECK(bm_gpu_eigen_supports(BM_EIGEN_F32, BM_EIGEN_CPU) == BM_OK,
          "F32 CPU");
    CHECK(bm_gpu_eigen_supports(BM_EIGEN_F32, BM_EIGEN_HETERO) == BM_OK,
          "F32 HETERO");
    CHECK(bm_gpu_eigen_supports(BM_EIGEN_F64, BM_EIGEN_AUTO) == BM_OK,
          "F64 AUTO");
    CHECK(bm_gpu_eigen_supports(BM_EIGEN_F64, BM_EIGEN_CPU) == BM_OK,
          "F64 CPU");
    CHECK(bm_gpu_eigen_supports(BM_EIGEN_F64, BM_EIGEN_GPU) ==
              BM_ERR_UNSUPPORTED,
          "F64 GPU unsupported");
    CHECK(bm_gpu_eigen_supports(BM_EIGEN_F64, BM_EIGEN_HETERO) ==
              BM_ERR_UNSUPPORTED,
          "F64 HETERO unsupported");
    CHECK(bm_gpu_eigen_supports((bm_eigen_dtype)99, BM_EIGEN_AUTO) ==
              BM_ERR_ARG,
          "bad dtype");
    CHECK(bm_gpu_eigen_supports(BM_EIGEN_F32, (bm_eigen_mode)99) == BM_ERR_ARG,
          "bad mode");

    double ad[16] = {1}, wd[4], ud[16], vtd[16];
    float af[16] = {1}, wf[4], uf[16], vtf[16];

    // SYEVD validation
    CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, 0u, ad, 4u, wd,
                              0u) == BM_ERR_ARG,
          "dsyevd n=0");
    CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, 4u, NULL, 4u,
                              wd, 0u) == BM_ERR_ARG,
          "dsyevd a=NULL");
    CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, 4u, ad, 4u,
                              NULL, 0u) == BM_ERR_ARG,
          "dsyevd w=NULL");
    CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, 4u, ad, 3u, wd,
                              0u) == BM_ERR_ARG,
          "dsyevd lda<n");
    CHECK(bm_cpu_eigen_dsyevd((bm_eigen_job)7, BM_EIGEN_LOWER, 4u, ad, 4u, wd,
                              0u) == BM_ERR_ARG,
          "dsyevd bad job");
    CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, (bm_eigen_uplo)7, 4u, ad, 4u,
                              wd, 0u) == BM_ERR_ARG,
          "dsyevd bad uplo");
    CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, 4u, ad, 4u, wd,
                              BM_SME_MAX_THREADS + 1u) == BM_ERR_RANGE,
          "dsyevd threads>max");
    CHECK(bm_cpu_eigen_ssyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, 4u, af, 3u, wf,
                              0u) == BM_ERR_ARG,
          "ssyevd lda<n");
    CHECK(bm_cpu_eigen_ssyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, 4u, af, 4u, wf,
                              BM_SME_MAX_THREADS + 1u) == BM_ERR_RANGE,
          "ssyevd threads>max");

    // Non-finite input detection (active triangle vs unread opposite triangle)
    double bad_d[4] = {1.0, (double)NAN, 0.0, 2.0};
    CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VALUES_ONLY, BM_EIGEN_LOWER, 2u, bad_d,
                              2u, wd, 0u) == BM_OK,
          "dsyevd LOWER ignores upper NaN");
    double bad_d2[4] = {1.0, 0.0, (double)NAN, 2.0};
    CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VALUES_ONLY, BM_EIGEN_LOWER, 2u, bad_d2,
                              2u, wd, 0u) == BM_ERR_NONFINITE,
          "dsyevd LOWER rejects lower NaN");
    float bad_f[4] = {1.0f, INFINITY, 0.0f, 2.0f};
    CHECK(bm_cpu_eigen_ssyevd(BM_EIGEN_VALUES_ONLY, BM_EIGEN_UPPER, 2u, bad_f,
                              2u, wf, 0u) == BM_ERR_NONFINITE,
          "ssyevd UPPER rejects upper Inf");

    // GESVD validation
    CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, 0u, 4u, ad, 4u, wd, ud, 4u, vtd,
                              4u, 0u) == BM_ERR_ARG,
          "dgesvd m=0");
    CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, 4u, 0u, ad, 4u, wd, ud, 4u, vtd,
                              4u, 0u) == BM_ERR_ARG,
          "dgesvd n=0");
    CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, 4u, 4u, ad, 4u, wd, NULL, 4u,
                              vtd, 4u, 0u) == BM_ERR_ARG,
          "dgesvd vectors u=NULL");
    CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, 4u, 4u, ad, 4u, wd, ud, 4u,
                              NULL, 4u, 0u) == BM_ERR_ARG,
          "dgesvd vectors vt=NULL");
    CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, 4u, 4u, ad, 4u, wd, ud, 3u, vtd,
                              4u, 0u) == BM_ERR_ARG,
          "dgesvd ldu<k");
    CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, 4u, 4u, ad, 4u, wd, ud, 4u, vtd,
                              3u, 0u) == BM_ERR_ARG,
          "dgesvd ldvt<n");
    CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VALUES_ONLY, 2u, 2u, ad, 2u, wd, NULL,
                              0u, NULL, 0u, 0u) == BM_OK,
          "dgesvd values_only allows NULL u/vt");
    CHECK(bm_cpu_eigen_sgesvd(BM_EIGEN_VALUES_ONLY, 2u, 2u, af, 2u, wf, NULL,
                              0u, NULL, 0u, 0u) == BM_OK,
          "sgesvd values_only allows NULL u/vt");
    CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, 4u, 4u, ad, 4u, wd, ud, 4u, vtd,
                              4u, BM_SME_MAX_THREADS + 1u) == BM_ERR_RANGE,
          "dgesvd threads>max");
    CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VALUES_ONLY, 2u, 2u, bad_d2, 2u, wd,
                              NULL, 0u, NULL, 0u, 0u) == BM_ERR_NONFINITE,
          "dgesvd non-finite");

    // RSVD validation
    CHECK(bm_cpu_eigen_drsvd(4u, 4u, 0u, 2u, 1u, 1ull, ad, 4u, ud, 4u, wd, vtd,
                             4u, 0u) == BM_ERR_ARG,
          "drsvd rank=0");
    CHECK(bm_cpu_eigen_drsvd(4u, 3u, 4u, 2u, 1u, 1ull, ad, 3u, ud, 4u, wd, vtd,
                             3u, 0u) == BM_ERR_ARG,
          "drsvd rank>min(m,n)");
    CHECK(bm_cpu_eigen_drsvd(4u, 4u, 2u, 2u, 1u, 1ull, ad, 4u, ud, 1u, wd, vtd,
                             4u, 0u) == BM_ERR_ARG,
          "drsvd ldu<rank");
    CHECK(bm_cpu_eigen_drsvd(4u, 4u, 2u, 2u, 1u, 1ull, ad, 4u, ud, 2u, wd, vtd,
                             3u, 0u) == BM_ERR_ARG,
          "drsvd ldvt<n");
    CHECK(bm_cpu_eigen_srsvd(4u, 4u, 0u, 2u, 1u, 1ull, af, 4u, uf, 4u, wf, vtf,
                             4u, 0u) == BM_ERR_ARG,
          "srsvd rank=0");
    CHECK(bm_cpu_eigen_srsvd(4u, 3u, 4u, 2u, 1u, 1ull, af, 3u, uf, 4u, wf, vtf,
                             3u, 0u) == BM_ERR_ARG,
          "srsvd rank>min(m,n)");
    CHECK(bm_cpu_eigen_srsvd(4u, 4u, 2u, 2u, 1u, 1ull, af, 4u, uf, 2u, wf, vtf,
                             4u, BM_SME_MAX_THREADS + 1u) == BM_ERR_RANGE,
          "srsvd threads>max");
    CHECK(bm_cpu_eigen_srsvd(2u, 2u, 1u, 1u, 1u, 1ull, bad_f, 2u, uf, 1u, wf,
                             vtf, 2u, 0u) == BM_ERR_NONFINITE,
          "srsvd non-finite");

    // Overflow guards (n * lda * sizeof(T) > SIZE_MAX)
    CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VALUES_ONLY, BM_EIGEN_LOWER, 0x80000000u,
                              ad, 0x80000000u, wd, 0u) == BM_ERR_RANGE,
          "dsyevd overflow guard");
    CHECK(bm_cpu_eigen_ssyevd(BM_EIGEN_VALUES_ONLY, BM_EIGEN_LOWER, 0x80000000u,
                              af, 0x80000000u, wf, 0u) == BM_ERR_RANGE,
          "ssyevd overflow guard");
    CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VALUES_ONLY, 0x80000000u, 0x80000000u,
                              ad, 0x80000000u, wd, NULL, 0u, NULL, 0u,
                              0u) == BM_ERR_RANGE,
          "dgesvd overflow guard");
    CHECK(bm_cpu_eigen_srsvd(0x80000000u, 0x80000000u, 1u, 0u, 0u, 1ull, af,
                             0x80000000u, uf, 1u, wf, vtf, 0x80000000u,
                             0u) == BM_ERR_RANGE,
          "srsvd overflow guard");
}

// ---------------------------------------------------------------------------
// 2. CPU SYEVD Backward Stability, NaN-Poisoned Triangle, Adversarial, Parity
// ---------------------------------------------------------------------------

static void test_cpu_syevd_sizes(void)
{
    prng rng = {0x123456789ABCDEF0ULL};
    const uint32_t ns[] = {1u,  2u,  3u,  7u,   15u,  31u,  32u,  33u,
                           64u, 65u, 97u, 128u, 129u, 257u, 513u};
    const size_t n_cnt = sizeof(ns) / sizeof(ns[0]);
    const double eps64 = DBL_EPSILON;
    const double eps32 = (double)FLT_EPSILON;

    for (size_t ni = 0u; ni < n_cnt; ni++) {
        const uint32_t n = ns[ni];
        const uint32_t pad = (ni & 1u) ? 5u : 0u;
        const uint32_t lda = n + pad;
        for (int ui = 0; ui < 2; ui++) {
            const bm_eigen_uplo uplo =
                ui == 0 ? BM_EIGEN_LOWER : BM_EIGEN_UPPER;

            // FP64 VECTORS + VALUES_ONLY + $NEWLAPACK parity
            double *a_full = (double *)malloc((size_t)n * n * sizeof(double));
            double *a_vec = (double *)malloc((size_t)n * lda * sizeof(double));
            double *a_val = (double *)malloc((size_t)n * lda * sizeof(double));
            double *q_d = (double *)malloc((size_t)n * n * sizeof(double));
            double *w_vec = (double *)malloc((size_t)n * sizeof(double));
            double *w_val = (double *)malloc((size_t)n * sizeof(double));
            double *w_ref = (double *)malloc((size_t)n * sizeof(double));
            CHECK(a_full && a_vec && a_val && q_d && w_vec && w_val && w_ref,
                  "oom");

            fill_sym_poison_f64(a_vec, n, lda, uplo, a_full, &rng);
            memcpy(a_val, a_vec, (size_t)n * lda * sizeof(double));

            CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, uplo, n, a_vec, lda,
                                      w_vec, 0u) == BM_OK,
                  "dsyevd vec n=%u uplo=%d", n, ui);
            CHECK(check_canary_f64(a_vec, n, n, lda),
                  "dsyevd canary n=%u uplo=%d", n, ui);
            CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VALUES_ONLY, uplo, n, a_val, lda,
                                      w_val, 0u) == BM_OK,
                  "dsyevd val n=%u uplo=%d", n, ui);
            CHECK(check_canary_f64(a_val, n, n, lda),
                  "dsyevd val canary n=%u", n);

            for (uint32_t r = 0u; r < n; r++) {
                memcpy(q_d + (size_t)r * n, a_vec + (size_t)r * lda,
                       (size_t)n * sizeof(double));
            }
            CHECK(verify_syevd_d("cpu_dsyevd", n, a_full, q_d, w_vec, eps64,
                                 10.0, NULL, NULL),
                  "dsyevd verify failed n=%u", n);

            // Parity between VALUES_ONLY, VECTORS, and $NEWLAPACK dsyevd_
            CHECK(apple_dsyevd_w(n, a_full, w_ref), "apple dsyevd_ failed");
            double wmax = 1.0;
            for (uint32_t i = 0u; i < n; i++) {
                if (fabs(w_ref[i]) > wmax) {
                    wmax = fabs(w_ref[i]);
                }
            }
            for (uint32_t i = 0u; i < n; i++) {
                const double dv = fabs(w_vec[i] - w_val[i]) / (wmax * eps64 * n);
                const double dr = fabs(w_vec[i] - w_ref[i]) / (wmax * eps64 * n);
                CHECK(dv <= 10.0, "dsyevd vec-vs-val diff %.3f at n=%u i=%u", dv,
                      n, i);
                CHECK(dr <= 10.0, "dsyevd apple parity %.3f at n=%u i=%u", dr,
                      n, i);
            }
            free(a_full);
            free(a_vec);
            free(a_val);
            free(q_d);
            free(w_vec);
            free(w_val);
            free(w_ref);

            // FP32 VECTORS + VALUES_ONLY + $NEWLAPACK parity
            double *af32_d = (double *)malloc((size_t)n * n * sizeof(double));
            float *af_vec = (float *)malloc((size_t)n * lda * sizeof(float));
            float *af_val = (float *)malloc((size_t)n * lda * sizeof(float));
            double *qf_d = (double *)malloc((size_t)n * n * sizeof(double));
            float *wf_vec = (float *)malloc((size_t)n * sizeof(float));
            float *wf_val = (float *)malloc((size_t)n * sizeof(float));
            float *wf_ref = (float *)malloc((size_t)n * sizeof(float));
            double *wf_d = (double *)malloc((size_t)n * sizeof(double));
            CHECK(af32_d && af_vec && af_val && qf_d && wf_vec && wf_val &&
                      wf_ref && wf_d,
                  "oom");

            fill_sym_poison_f32(af_vec, n, lda, uplo, af32_d, &rng);
            memcpy(af_val, af_vec, (size_t)n * lda * sizeof(float));
            CHECK(bm_cpu_eigen_ssyevd(BM_EIGEN_VECTORS, uplo, n, af_vec, lda,
                                      wf_vec, 0u) == BM_OK,
                  "ssyevd vec n=%u uplo=%d", n, ui);
            CHECK(check_canary_f32(af_vec, n, n, lda),
                  "ssyevd canary n=%u", n);
            CHECK(bm_cpu_eigen_ssyevd(BM_EIGEN_VALUES_ONLY, uplo, n, af_val,
                                      lda, wf_val, 0u) == BM_OK,
                  "ssyevd val n=%u uplo=%d", n, ui);
            CHECK(check_canary_f32(af_val, n, n, lda),
                  "ssyevd val canary n=%u", n);

            for (uint32_t r = 0u; r < n; r++) {
                wf_d[r] = (double)wf_vec[r];
                for (uint32_t c = 0u; c < n; c++) {
                    qf_d[(size_t)r * n + c] = (double)af_vec[(size_t)r * lda + c];
                }
            }
            CHECK(verify_syevd_d("cpu_ssyevd", n, af32_d, qf_d, wf_d, eps32,
                                 10.0, NULL, NULL),
                  "ssyevd verify failed n=%u", n);

            CHECK(apple_ssyevd_w(n, af32_d, wf_ref), "apple ssyevd_ failed");
            double wfmax = 1.0;
            for (uint32_t i = 0u; i < n; i++) {
                if (fabs((double)wf_ref[i]) > wfmax) {
                    wfmax = fabs((double)wf_ref[i]);
                }
            }
            for (uint32_t i = 0u; i < n; i++) {
                const double dv =
                    fabs((double)wf_vec[i] - (double)wf_val[i]) /
                    (wfmax * eps32 * n);
                const double dr =
                    fabs((double)wf_vec[i] - (double)wf_ref[i]) /
                    (wfmax * eps32 * n);
                CHECK(dv <= 10.0, "ssyevd vec-vs-val %.3f n=%u i=%u", dv, n, i);
                CHECK(dr <= 10.0, "ssyevd apple parity %.3f n=%u i=%u", dr, n,
                      i);
            }
            free(af32_d);
            free(af_vec);
            free(af_val);
            free(qf_d);
            free(wf_vec);
            free(wf_val);
            free(wf_ref);
            free(wf_d);
        }
    }
}

static void check_adversarial_syevd_one(const char *tag, uint32_t n,
                                        const double *a_full, int test_f32)
{
    const uint32_t lda = n + 3u;
    double *a64 = (double *)malloc((size_t)n * lda * sizeof(double));
    double *q64 = (double *)malloc((size_t)n * n * sizeof(double));
    double *w64 = (double *)malloc((size_t)n * sizeof(double));
    double *wref = (double *)malloc((size_t)n * sizeof(double));
    CHECK(a64 && q64 && w64 && wref, "oom");

    pack_sym_poison_f64(a_full, a64, n, lda, BM_EIGEN_LOWER);
    CHECK(bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n, a64, lda,
                              w64, 0u) == BM_OK,
          "%s f64 call failed", tag);
    CHECK(check_canary_f64(a64, n, n, lda), "%s f64 canary", tag);
    for (uint32_t r = 0u; r < n; r++) {
        memcpy(q64 + (size_t)r * n, a64 + (size_t)r * lda,
               (size_t)n * sizeof(double));
    }
    CHECK(verify_syevd_d(tag, n, a_full, q64, w64, DBL_EPSILON, 10.0, NULL,
                         NULL),
          "%s f64 verify failed", tag);

    CHECK(apple_dsyevd_w(n, a_full, wref), "%s apple ref failed", tag);
    double wmax = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        if (fabs(wref[i]) > wmax) {
            wmax = fabs(wref[i]);
        }
    }
    if (wmax > 0.0) {
        for (uint32_t i = 0u; i < n; i++) {
            const double dr =
                fabs(w64[i] - wref[i]) / (wmax * DBL_EPSILON * (double)n);
            CHECK(dr <= 10.0, "%s f64 apple parity %.3f at i=%u", tag, dr, i);
        }
    }
    free(a64);
    free(q64);
    free(w64);
    free(wref);

    if (!test_f32) {
        return;
    }
    float *a32 = (float *)malloc((size_t)n * lda * sizeof(float));
    double *ar32 = (double *)malloc((size_t)n * n * sizeof(double));
    double *q32 = (double *)malloc((size_t)n * n * sizeof(double));
    float *w32 = (float *)malloc((size_t)n * sizeof(float));
    double *w32d = (double *)malloc((size_t)n * sizeof(double));
    CHECK(a32 && ar32 && q32 && w32 && w32d, "oom");
    pack_sym_poison_f32(a_full, a32, n, lda, BM_EIGEN_UPPER, ar32);
    CHECK(bm_cpu_eigen_ssyevd(BM_EIGEN_VECTORS, BM_EIGEN_UPPER, n, a32, lda,
                              w32, 0u) == BM_OK,
          "%s f32 call failed", tag);
    CHECK(check_canary_f32(a32, n, n, lda), "%s f32 canary", tag);
    for (uint32_t r = 0u; r < n; r++) {
        w32d[r] = (double)w32[r];
        for (uint32_t c = 0u; c < n; c++) {
            q32[(size_t)r * n + c] = (double)a32[(size_t)r * lda + c];
        }
    }
    CHECK(verify_syevd_d(tag, n, ar32, q32, w32d, (double)FLT_EPSILON, 10.0,
                         NULL, NULL),
          "%s f32 verify failed", tag);
    free(a32);
    free(ar32);
    free(q32);
    free(w32);
    free(w32d);
}

static void test_cpu_syevd_adversarial(void)
{
    prng rng = {0x9494949494949494ULL};
    const uint32_t n = 65u;
    double *a = (double *)calloc((size_t)n * n, sizeof(double));
    double *ev = (double *)malloc((size_t)n * sizeof(double));
    CHECK(a && ev, "oom");

    // 1. Zero matrix
    check_adversarial_syevd_one("syevd_zero", n, a, 1);

    // 2. Identity matrix
    for (uint32_t i = 0u; i < n; i++) {
        a[(size_t)i * n + i] = 1.0;
    }
    check_adversarial_syevd_one("syevd_identity", n, a, 1);

    // 3. Unsorted diagonal with negative & zero entries
    memset(a, 0, (size_t)n * n * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        a[(size_t)i * n + i] = (i % 5u == 0u) ? 0.0 : ((double)(32 - (int)i));
    }
    check_adversarial_syevd_one("syevd_diagonal", n, a, 1);

    // 4. Rank-1 matrix v * v^T
    double *v = (double *)malloc((size_t)n * sizeof(double));
    CHECK(v != NULL, "oom");
    for (uint32_t i = 0u; i < n; i++) {
        v[i] = prng_f64(&rng);
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            a[(size_t)i * n + j] = v[i] * v[j];
        }
    }
    free(v);
    check_adversarial_syevd_one("syevd_rank1", n, a, 1);

    // 5. Wilkinson tridiagonal W_65 (notoriously close eigenvalue pairs!)
    memset(a, 0, (size_t)n * n * sizeof(double));
    const int half = (int)(n / 2u);
    for (uint32_t i = 0u; i < n; i++) {
        a[(size_t)i * n + i] = (double)abs((int)i - half);
        if (i + 1u < n) {
            a[(size_t)i * n + (i + 1u)] = 1.0;
            a[(size_t)(i + 1u) * n + i] = 1.0;
        }
    }
    check_adversarial_syevd_one("syevd_wilkinson65", n, a, 1);

    // 6. Tightly clustered eigenvalues differing by 1e-12 (FP64) & 1e-5 (FP32)
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t grp = i / 8u;
        const uint32_t off = i % 8u;
        ev[i] = (double)((int)grp - 4) + (double)off * 1e-12;
    }
    build_sym_with_spectrum(n, ev, a, &rng);
    check_adversarial_syevd_one("syevd_cluster_1e-12", n, a, 0);

    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t grp = i / 8u;
        const uint32_t off = i % 8u;
        ev[i] = (double)((int)grp - 4) + (double)off * 1e-5;
    }
    build_sym_with_spectrum(n, ev, a, &rng);
    check_adversarial_syevd_one("syevd_cluster_1e-5", n, a, 1);

    // 7. High-multiplicity repeated eigenvalues (4x multiplicity across n=64)
    const uint32_t n64 = 64u;
    for (uint32_t i = 0u; i < n64; i++) {
        ev[i] = (double)((int)(i / 4u) - 8);
    }
    build_sym_with_spectrum(n64, ev, a, &rng);
    check_adversarial_syevd_one("syevd_repeated_4x", n64, a, 1);

    // 8. Extreme scaling: 1e120 & 1e-120 (FP64), 1e15 & 1e-15 (FP32)
    for (uint32_t i = 0u; i < n; i++) {
        ev[i] = ((double)i - 32.0) * 1e120;
    }
    build_sym_with_spectrum(n, ev, a, &rng);
    check_adversarial_syevd_one("syevd_scale_1e120", n, a, 0);

    for (uint32_t i = 0u; i < n; i++) {
        ev[i] = ((double)i - 32.0) * 1e-120;
    }
    build_sym_with_spectrum(n, ev, a, &rng);
    check_adversarial_syevd_one("syevd_scale_1e-120", n, a, 0);

    for (uint32_t i = 0u; i < n; i++) {
        ev[i] = ((double)i - 32.0) * 1e15;
    }
    build_sym_with_spectrum(n, ev, a, &rng);
    check_adversarial_syevd_one("syevd_scale_1e15", n, a, 1);

    for (uint32_t i = 0u; i < n; i++) {
        ev[i] = ((double)i - 32.0) * 1e-15;
    }
    build_sym_with_spectrum(n, ev, a, &rng);
    check_adversarial_syevd_one("syevd_scale_1e-15", n, a, 1);

    free(a);
    free(ev);
}

// ---------------------------------------------------------------------------
// 3. CPU GESVD Backward Stability & Ill-Conditioned Geometric Spectra
// ---------------------------------------------------------------------------

static void test_cpu_gesvd(void)
{
    prng rng = {0xCAFEBABE13572468ULL};
    const struct {
        uint32_t m, n;
    } shapes[] = {
        {1u, 1u},    {2u, 2u},    {3u, 3u},    {7u, 7u},    {15u, 15u},
        {31u, 31u},  {32u, 32u},  {33u, 33u},  {64u, 64u},  {65u, 65u},
        {97u, 97u},  {128u, 128u},{129u, 129u},{257u, 257u},
        {129u, 31u}, {257u, 65u}, {31u, 129u}, {65u, 257u},
    };
    const size_t nsh = sizeof(shapes) / sizeof(shapes[0]);

    for (size_t si = 0u; si < nsh; si++) {
        const uint32_t m = shapes[si].m, n = shapes[si].n;
        const uint32_t k = m < n ? m : n;
        const uint32_t lda = n + ((si & 1u) ? 5u : 0u);
        const uint32_t ldu = k + ((si & 1u) ? 3u : 0u);
        const uint32_t ldvt = n + ((si & 1u) ? 7u : 0u);

        // FP64
        double *a_full = (double *)malloc((size_t)m * n * sizeof(double));
        double *a_w = (double *)malloc((size_t)m * lda * sizeof(double));
        double *a_val = (double *)malloc((size_t)m * lda * sizeof(double));
        double *s_vec = (double *)malloc((size_t)k * sizeof(double));
        double *s_val = (double *)malloc((size_t)k * sizeof(double));
        double *s_ref = (double *)malloc((size_t)k * sizeof(double));
        double *u_w = (double *)malloc((size_t)m * ldu * sizeof(double));
        double *vt_w = (double *)malloc((size_t)k * ldvt * sizeof(double));
        double *u_d = (double *)malloc((size_t)m * k * sizeof(double));
        double *vt_d = (double *)malloc((size_t)k * n * sizeof(double));
        CHECK(a_full && a_w && a_val && s_vec && s_val && s_ref && u_w &&
                  vt_w && u_d && vt_d,
              "oom");

        fill_canary(a_w, (size_t)m * lda * sizeof(double));
        fill_canary(u_w, (size_t)m * ldu * sizeof(double));
        fill_canary(vt_w, (size_t)k * ldvt * sizeof(double));
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < n; c++) {
                const double v = prng_f64(&rng);
                a_full[(size_t)r * n + c] = v;
                a_w[(size_t)r * lda + c] = v;
            }
        }
        memcpy(a_val, a_w, (size_t)m * lda * sizeof(double));

        CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, m, n, a_w, lda, s_vec, u_w,
                                  ldu, vt_w, ldvt, 0u) == BM_OK,
              "dgesvd vec %ux%u", m, n);
        CHECK(check_canary_f64(u_w, m, k, ldu) &&
                  check_canary_f64(vt_w, k, n, ldvt),
              "dgesvd canary %ux%u", m, n);
        CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VALUES_ONLY, m, n, a_val, lda, s_val,
                                  NULL, 0u, NULL, 0u, 0u) == BM_OK,
              "dgesvd val %ux%u", m, n);

        for (uint32_t r = 0u; r < m; r++) {
            memcpy(u_d + (size_t)r * k, u_w + (size_t)r * ldu,
                   (size_t)k * sizeof(double));
        }
        for (uint32_t r = 0u; r < k; r++) {
            memcpy(vt_d + (size_t)r * n, vt_w + (size_t)r * ldvt,
                   (size_t)n * sizeof(double));
        }
        CHECK(verify_svd_d("cpu_dgesvd", m, n, k, a_full, s_vec, u_d, vt_d,
                           DBL_EPSILON, 10.0, 1),
              "dgesvd verify %ux%u", m, n);
        CHECK(apple_dgesdd_s(m, n, a_full, s_ref), "apple dgesdd_");
        const double smax = s_ref[0] > 0.0 ? s_ref[0] : 1.0;
        const double mx = (double)(m > n ? m : n);
        for (uint32_t i = 0u; i < k; i++) {
            CHECK(fabs(s_vec[i] - s_val[i]) / (smax * DBL_EPSILON * mx) <= 10.0,
                  "dgesvd vec-vs-val %ux%u i=%u", m, n, i);
            CHECK(fabs(s_vec[i] - s_ref[i]) / (smax * DBL_EPSILON * mx) <= 10.0,
                  "dgesvd apple parity %ux%u i=%u", m, n, i);
        }

        // FP32
        float *af_w = (float *)malloc((size_t)m * lda * sizeof(float));
        float *af_val = (float *)malloc((size_t)m * lda * sizeof(float));
        float *sf_vec = (float *)malloc((size_t)k * sizeof(float));
        float *sf_val = (float *)malloc((size_t)k * sizeof(float));
        float *sf_ref = (float *)malloc((size_t)k * sizeof(float));
        float *uf_w = (float *)malloc((size_t)m * ldu * sizeof(float));
        float *vtf_w = (float *)malloc((size_t)k * ldvt * sizeof(float));
        float *af_rm = (float *)malloc((size_t)m * n * sizeof(float));
        CHECK(af_w && af_val && sf_vec && sf_val && sf_ref && uf_w && vtf_w &&
                  af_rm,
              "oom");
        fill_canary(af_w, (size_t)m * lda * sizeof(float));
        fill_canary(uf_w, (size_t)m * ldu * sizeof(float));
        fill_canary(vtf_w, (size_t)k * ldvt * sizeof(float));
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < n; c++) {
                const float v = (float)a_full[(size_t)r * n + c];
                af_rm[(size_t)r * n + c] = v;
                a_full[(size_t)r * n + c] = (double)v;
                af_w[(size_t)r * lda + c] = v;
            }
        }
        memcpy(af_val, af_w, (size_t)m * lda * sizeof(float));
        CHECK(bm_cpu_eigen_sgesvd(BM_EIGEN_VECTORS, m, n, af_w, lda, sf_vec,
                                  uf_w, ldu, vtf_w, ldvt, 0u) == BM_OK,
              "sgesvd vec %ux%u", m, n);
        CHECK(check_canary_f32(uf_w, m, k, ldu) &&
                  check_canary_f32(vtf_w, k, n, ldvt),
              "sgesvd canary %ux%u", m, n);
        CHECK(bm_cpu_eigen_sgesvd(BM_EIGEN_VALUES_ONLY, m, n, af_val, lda,
                                  sf_val, NULL, 0u, NULL, 0u, 0u) == BM_OK,
              "sgesvd val %ux%u", m, n);
        for (uint32_t i = 0u; i < k; i++) {
            s_vec[i] = (double)sf_vec[i];
        }
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < k; c++) {
                u_d[(size_t)r * k + c] = (double)uf_w[(size_t)r * ldu + c];
            }
        }
        for (uint32_t r = 0u; r < k; r++) {
            for (uint32_t c = 0u; c < n; c++) {
                vt_d[(size_t)r * n + c] = (double)vtf_w[(size_t)r * ldvt + c];
            }
        }
        CHECK(verify_svd_d("cpu_sgesvd", m, n, k, a_full, s_vec, u_d, vt_d,
                           (double)FLT_EPSILON, 10.0, 1),
              "sgesvd verify %ux%u", m, n);
        CHECK(apple_sgesdd_s(m, n, af_rm, sf_ref), "apple sgesdd_");
        const double sfmax = sf_ref[0] > 0.0f ? (double)sf_ref[0] : 1.0;
        for (uint32_t i = 0u; i < k; i++) {
            CHECK(fabs((double)sf_vec[i] - (double)sf_ref[i]) /
                          (sfmax * (double)FLT_EPSILON * mx) <=
                      10.0,
                  "sgesvd apple parity %ux%u i=%u", m, n, i);
        }

        free(a_full);
        free(a_w);
        free(a_val);
        free(s_vec);
        free(s_val);
        free(s_ref);
        free(u_w);
        free(vt_w);
        free(u_d);
        free(vt_d);
        free(af_w);
        free(af_val);
        free(sf_vec);
        free(sf_val);
        free(sf_ref);
        free(uf_w);
        free(vtf_w);
        free(af_rm);
    }

    // Zero matrix, rank-deficient matrix, and ILL-CONDITIONED geometric spectra
    // cond = 1e10 (FP64) and cond = 1e5 (FP32) — proves we NEVER square cond via A^T A!
    {
        const uint32_t m = 97u, n = 65u, k = 65u;
        double *a_full = (double *)calloc((size_t)m * n, sizeof(double));
        double *a_w = (double *)malloc((size_t)m * n * sizeof(double));
        double *s = (double *)malloc((size_t)k * sizeof(double));
        double *s_ref = (double *)malloc((size_t)k * sizeof(double));
        double *u = (double *)malloc((size_t)m * k * sizeof(double));
        double *vt = (double *)malloc((size_t)k * n * sizeof(double));
        double *sig = (double *)calloc((size_t)k, sizeof(double));
        CHECK(a_full && a_w && s && s_ref && u && vt && sig, "oom");

        // Zero matrix
        memcpy(a_w, a_full, (size_t)m * n * sizeof(double));
        CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, m, n, a_w, n, s, u, k, vt,
                                  n, 0u) == BM_OK,
              "dgesvd zero");
        CHECK(verify_svd_d("dgesvd_zero", m, n, k, a_full, s, u, vt,
                           DBL_EPSILON, 10.0, 1),
              "dgesvd zero verify");

        // Rank-deficient (rank 5)
        for (uint32_t i = 0u; i < 5u; i++) {
            sig[i] = 10.0 / (double)(i + 1u);
        }
        build_rect_with_sigma(m, n, sig, a_full, &rng);
        memcpy(a_w, a_full, (size_t)m * n * sizeof(double));
        CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, m, n, a_w, n, s, u, k, vt,
                                  n, 0u) == BM_OK,
              "dgesvd rank5");
        CHECK(verify_svd_d("dgesvd_rank5", m, n, k, a_full, s, u, vt,
                           DBL_EPSILON, 10.0, 1),
              "dgesvd rank5 verify");

        // Ill-conditioned FP64 cond = 1e10 (small singular values ~ 1e-10 must
        // stay accurate — A^T A would completely destroy them at ~1e-8!)
        for (uint32_t i = 0u; i < k; i++) {
            sig[i] = pow(10.0, -10.0 * (double)i / (double)(k - 1u));
        }
        build_rect_with_sigma(m, n, sig, a_full, &rng);
        memcpy(a_w, a_full, (size_t)m * n * sizeof(double));
        CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, m, n, a_w, n, s, u, k, vt,
                                  n, 0u) == BM_OK,
              "dgesvd cond1e10");
        CHECK(verify_svd_d("dgesvd_cond1e10", m, n, k, a_full, s, u, vt,
                           DBL_EPSILON, 10.0, 1),
              "dgesvd cond1e10 verify");
        CHECK(apple_dgesdd_s(m, n, a_full, s_ref), "apple dgesdd_ cond1e10");
        for (uint32_t i = 0u; i < k; i++) {
            const double rel = fabs(s[i] - s_ref[i]) / s_ref[i];
            CHECK(rel < 1e-3, "dgesvd cond1e10 small s[%u]: ours=%g ref=%g rel=%g",
                  i, s[i], s_ref[i], rel);
        }

        // Square ill-conditioned FP64 cond = 1e10 (exercises 2-stage bidiag directly!)
        const uint32_t ns = 97u;
        double *sq = (double *)malloc((size_t)ns * ns * sizeof(double));
        double *sqw = (double *)malloc((size_t)ns * ns * sizeof(double));
        double *squ = (double *)malloc((size_t)ns * ns * sizeof(double));
        double *sqvt = (double *)malloc((size_t)ns * ns * sizeof(double));
        double *sqs = (double *)malloc((size_t)ns * sizeof(double));
        double *sqref = (double *)malloc((size_t)ns * sizeof(double));
        double *sqsig = (double *)malloc((size_t)ns * sizeof(double));
        CHECK(sq && sqw && squ && sqvt && sqs && sqref && sqsig, "oom");
        for (uint32_t i = 0u; i < ns; i++) {
            sqsig[i] = pow(10.0, -10.0 * (double)i / (double)(ns - 1u));
        }
        build_rect_with_sigma(ns, ns, sqsig, sq, &rng);
        memcpy(sqw, sq, (size_t)ns * ns * sizeof(double));
        CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, ns, ns, sqw, ns, sqs, squ,
                                  ns, sqvt, ns, 0u) == BM_OK,
              "dgesvd sq cond1e10");
        CHECK(verify_svd_d("dgesvd_sq_cond1e10", ns, ns, ns, sq, sqs, squ, sqvt,
                           DBL_EPSILON, 10.0, 1),
              "dgesvd sq cond1e10 verify");
        CHECK(apple_dgesdd_s(ns, ns, sq, sqref), "apple dgesdd_ sq cond1e10");
        for (uint32_t i = 0u; i < ns; i++) {
            const double rel = fabs(sqs[i] - sqref[i]) / sqref[i];
            CHECK(rel < 1e-3,
                  "dgesvd sq cond1e10 small s[%u]: ours=%g ref=%g rel=%g", i,
                  sqs[i], sqref[i], rel);
        }

        // Square ill-conditioned FP32 cond = 1e5 (A^T A would wipe out s < 1e-4!)
        float *fsq = (float *)malloc((size_t)ns * ns * sizeof(float));
        float *fsqw = (float *)malloc((size_t)ns * ns * sizeof(float));
        float *fsqu = (float *)malloc((size_t)ns * ns * sizeof(float));
        float *fsqvt = (float *)malloc((size_t)ns * ns * sizeof(float));
        float *fsqs = (float *)malloc((size_t)ns * sizeof(float));
        float *fsqref = (float *)malloc((size_t)ns * sizeof(float));
        CHECK(fsq && fsqw && fsqu && fsqvt && fsqs && fsqref, "oom");
        for (uint32_t i = 0u; i < ns; i++) {
            sqsig[i] = pow(10.0, -5.0 * (double)i / (double)(ns - 1u));
        }
        build_rect_with_sigma(ns, ns, sqsig, sq, &rng);
        for (size_t i = 0u; i < (size_t)ns * ns; i++) {
            fsq[i] = (float)sq[i];
            sq[i] = (double)fsq[i];
        }
        memcpy(fsqw, fsq, (size_t)ns * ns * sizeof(float));
        CHECK(bm_cpu_eigen_sgesvd(BM_EIGEN_VECTORS, ns, ns, fsqw, ns, fsqs,
                                  fsqu, ns, fsqvt, ns, 0u) == BM_OK,
              "sgesvd sq cond1e5");
        for (uint32_t i = 0u; i < ns; i++) {
            sqs[i] = (double)fsqs[i];
            for (uint32_t j = 0u; j < ns; j++) {
                squ[(size_t)i * ns + j] = (double)fsqu[(size_t)i * ns + j];
                sqvt[(size_t)i * ns + j] = (double)fsqvt[(size_t)i * ns + j];
            }
        }
        CHECK(verify_svd_d("sgesvd_sq_cond1e5", ns, ns, ns, sq, sqs, squ, sqvt,
                           (double)FLT_EPSILON, 10.0, 1),
              "sgesvd sq cond1e5 verify");
        CHECK(apple_sgesdd_s(ns, ns, fsq, fsqref), "apple sgesdd_ cond1e5");
        for (uint32_t i = 0u; i < ns; i++) {
            const double rel =
                fabs((double)fsqs[i] - (double)fsqref[i]) / (double)fsqref[i];
            CHECK(rel < 5e-2,
                  "sgesvd sq cond1e5 small s[%u]: ours=%g ref=%g rel=%g", i,
                  fsqs[i], fsqref[i], rel);
        }

        free(a_full);
        free(a_w);
        free(s);
        free(s_ref);
        free(u);
        free(vt);
        free(sig);
        free(sq);
        free(sqw);
        free(squ);
        free(sqvt);
        free(sqs);
        free(sqref);
        free(sqsig);
        free(fsq);
        free(fsqw);
        free(fsqu);
        free(fsqvt);
        free(fsqs);
        free(fsqref);
    }
}

// ---------------------------------------------------------------------------
// 4. CPU RSVD Exact Rank-r, Spectral-Decay Bound, Determinism, Const A
// ---------------------------------------------------------------------------

static void test_cpu_rsvd(void)
{
    prng rng = {0xDEAD10CC9494ULL};

    // A. Exact rank-r matrix (FP64 & FP32) with padded strides & canaries
    {
        const uint32_t m = 129u, n = 97u, rank = 16u, p = 8u, q = 2u;
        const uint32_t lda = n + 5u, ldu = rank + 3u, ldvt = n + 7u;
        double *sig = (double *)calloc(n, sizeof(double));
        double *a_full = (double *)malloc((size_t)m * n * sizeof(double));
        double *a_in = (double *)malloc((size_t)m * lda * sizeof(double));
        double *a_bak = (double *)malloc((size_t)m * lda * sizeof(double));
        double *u1 = (double *)malloc((size_t)m * ldu * sizeof(double));
        double *u2 = (double *)malloc((size_t)m * ldu * sizeof(double));
        double *sv_a = (double *)malloc((size_t)rank * sizeof(double));
        double *sv_b = (double *)malloc((size_t)rank * sizeof(double));
        double *vt1 = (double *)malloc((size_t)rank * ldvt * sizeof(double));
        double *vt2 = (double *)malloc((size_t)rank * ldvt * sizeof(double));
        double *u_d = (double *)malloc((size_t)m * rank * sizeof(double));
        double *vt_d = (double *)malloc((size_t)rank * n * sizeof(double));
        CHECK(sig && a_full && a_in && a_bak && u1 && u2 && sv_a && sv_b &&
                  vt1 && vt2 && u_d && vt_d,
              "oom");

        for (uint32_t i = 0u; i < rank; i++) {
            sig[i] = 10.0 * pow(0.85, (double)i);
        }
        build_rect_with_sigma(m, n, sig, a_full, &rng);
        fill_canary(a_in, (size_t)m * lda * sizeof(double));
        for (uint32_t r = 0u; r < m; r++) {
            memcpy(a_in + (size_t)r * lda, a_full + (size_t)r * n,
                   (size_t)n * sizeof(double));
        }
        memcpy(a_bak, a_in, (size_t)m * lda * sizeof(double));
        fill_canary(u1, (size_t)m * ldu * sizeof(double));
        fill_canary(vt1, (size_t)rank * ldvt * sizeof(double));

        CHECK(bm_cpu_eigen_drsvd(m, n, rank, p, q, 94ull, a_in, lda, u1, ldu,
                                 sv_a, vt1, ldvt, 0u) == BM_OK,
              "drsvd rank-r");
        CHECK(memcmp(a_in, a_bak, (size_t)m * lda * sizeof(double)) == 0,
              "drsvd modified const A!");
        CHECK(check_canary_f64(u1, m, rank, ldu) &&
                  check_canary_f64(vt1, rank, n, ldvt),
              "drsvd canary");

        for (uint32_t r = 0u; r < m; r++) {
            memcpy(u_d + (size_t)r * rank, u1 + (size_t)r * ldu,
                   (size_t)rank * sizeof(double));
        }
        for (uint32_t r = 0u; r < rank; r++) {
            memcpy(vt_d + (size_t)r * n, vt1 + (size_t)r * ldvt,
                   (size_t)n * sizeof(double));
        }
        CHECK(verify_svd_d("drsvd_exact_rank_r", m, n, rank, a_full, sv_a, u_d,
                           vt_d, DBL_EPSILON, 20.0, 1),
              "drsvd exact rank-r verify");

        // Determinism with same seed (1 thread vs 0 auto threads)
        CHECK(bm_cpu_eigen_drsvd(m, n, rank, p, q, 94ull, a_in, lda, u2, ldu,
                                 sv_b, vt2, ldvt, 1u) == BM_OK,
              "drsvd determinism");
        for (uint32_t i = 0u; i < rank; i++) {
            CHECK(fabs(sv_a[i] - sv_b[i]) <= 1e-11 * sv_a[0],
                  "drsvd deterministic s[%u]", i);
        }

        // FP32 exact rank-r
        float *af_in = (float *)malloc((size_t)m * lda * sizeof(float));
        float *af_bak = (float *)malloc((size_t)m * lda * sizeof(float));
        float *uf1 = (float *)malloc((size_t)m * ldu * sizeof(float));
        float *sf1 = (float *)malloc((size_t)rank * sizeof(float));
        float *vtf1 = (float *)malloc((size_t)rank * ldvt * sizeof(float));
        CHECK(af_in && af_bak && uf1 && sf1 && vtf1, "oom");
        fill_canary(af_in, (size_t)m * lda * sizeof(float));
        fill_canary(uf1, (size_t)m * ldu * sizeof(float));
        fill_canary(vtf1, (size_t)rank * ldvt * sizeof(float));
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < n; c++) {
                const float v = (float)a_full[(size_t)r * n + c];
                af_in[(size_t)r * lda + c] = v;
                a_full[(size_t)r * n + c] = (double)v;
            }
        }
        memcpy(af_bak, af_in, (size_t)m * lda * sizeof(float));
        CHECK(bm_cpu_eigen_srsvd(m, n, rank, p, q, 94ull, af_in, lda, uf1, ldu,
                                 sf1, vtf1, ldvt, 0u) == BM_OK,
              "srsvd rank-r");
        CHECK(memcmp(af_in, af_bak, (size_t)m * lda * sizeof(float)) == 0,
              "srsvd modified const A!");
        CHECK(check_canary_f32(uf1, m, rank, ldu) &&
                  check_canary_f32(vtf1, rank, n, ldvt),
              "srsvd canary");
        for (uint32_t i = 0u; i < rank; i++) {
            sv_a[i] = (double)sf1[i];
        }
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < rank; c++) {
                u_d[(size_t)r * rank + c] = (double)uf1[(size_t)r * ldu + c];
            }
        }
        for (uint32_t r = 0u; r < rank; r++) {
            for (uint32_t c = 0u; c < n; c++) {
                vt_d[(size_t)r * n + c] = (double)vtf1[(size_t)r * ldvt + c];
            }
        }
        CHECK(verify_svd_d("srsvd_exact_rank_r", m, n, rank, a_full, sv_a, u_d,
                           vt_d, (double)FLT_EPSILON, 20.0, 1),
              "srsvd exact rank-r verify");

        free(sig);
        free(a_full);
        free(a_in);
        free(a_bak);
        free(u1);
        free(u2);
        free(sv_a);
        free(sv_b);
        free(vt1);
        free(vt2);
        free(u_d);
        free(vt_d);
        free(af_in);
        free(af_bak);
        free(uf1);
        free(sf1);
        free(vtf1);
    }

    // B. Spectral-decay matrix: ||A - U diag(S) V^T||_2 <= 1.05 * sigma_{r+1} at q=2
    {
        const uint32_t m = 160u, n = 128u, rank = 12u, p = 10u, q = 2u;
        double *sig = (double *)malloc((size_t)n * sizeof(double));
        double *a_full = (double *)malloc((size_t)m * n * sizeof(double));
        double *u = (double *)malloc((size_t)m * rank * sizeof(double));
        double *s = (double *)malloc((size_t)rank * sizeof(double));
        double *vt = (double *)malloc((size_t)rank * n * sizeof(double));
        double *us = (double *)malloc((size_t)m * rank * sizeof(double));
        double *res = (double *)malloc((size_t)m * n * sizeof(double));
        double *s_res = (double *)malloc((size_t)n * sizeof(double));
        CHECK(sig && a_full && u && s && vt && us && res && s_res, "oom");

        for (uint32_t i = 0u; i < n; i++) {
            sig[i] = pow(0.80, (double)i);
        }
        build_rect_with_sigma(m, n, sig, a_full, &rng);
        CHECK(bm_cpu_eigen_drsvd(m, n, rank, p, q, 1337ull, a_full, n, u, rank,
                                 s, vt, n, 0u) == BM_OK,
              "drsvd spectral decay");
        CHECK(verify_svd_d("drsvd_decay_orth", m, n, rank, a_full, s, u, vt,
                           DBL_EPSILON, 20.0, 0),
              "drsvd decay orth");
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < rank; c++) {
                us[(size_t)r * rank + c] = u[(size_t)r * rank + c] * s[c];
            }
        }
        memcpy(res, a_full, (size_t)m * n * sizeof(double));
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                    (int)rank, -1.0, us, (int)rank, vt, (int)n, 1.0, res,
                    (int)n);
        CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VALUES_ONLY, m, n, res, n, s_res,
                                  NULL, 0u, NULL, 0u, 0u) == BM_OK,
              "residual spectral norm");
        const double err2 = s_res[0];
        const double bound = 1.05 * sig[rank];
        CHECK(err2 <= bound,
              "drsvd spectral norm %.6g > 1.05 * sigma_{r+1} (%.6g)", err2,
              bound);

        // FP32 spectral decay
        float *af = (float *)malloc((size_t)m * n * sizeof(float));
        float *uf = (float *)malloc((size_t)m * rank * sizeof(float));
        float *sf = (float *)malloc((size_t)rank * sizeof(float));
        float *vtf = (float *)malloc((size_t)rank * n * sizeof(float));
        CHECK(af && uf && sf && vtf, "oom");
        for (size_t i = 0u; i < (size_t)m * n; i++) {
            af[i] = (float)a_full[i];
            res[i] = (double)af[i];
        }
        CHECK(bm_cpu_eigen_srsvd(m, n, rank, p, q, 1337ull, af, n, uf, rank, sf,
                                 vtf, n, 0u) == BM_OK,
              "srsvd spectral decay");
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < rank; c++) {
                u[(size_t)r * rank + c] = (double)uf[(size_t)r * rank + c];
                us[(size_t)r * rank + c] = u[(size_t)r * rank + c] * (double)sf[c];
            }
        }
        for (uint32_t r = 0u; r < rank; r++) {
            s[r] = (double)sf[r];
            for (uint32_t c = 0u; c < n; c++) {
                vt[(size_t)r * n + c] = (double)vtf[(size_t)r * n + c];
            }
        }
        CHECK(verify_svd_d("srsvd_decay_orth", m, n, rank, a_full, s, u, vt,
                           (double)FLT_EPSILON, 20.0, 0),
              "srsvd decay orth");
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                    (int)rank, -1.0, us, (int)rank, vt, (int)n, 1.0, res,
                    (int)n);
        CHECK(bm_cpu_eigen_dgesvd(BM_EIGEN_VALUES_ONLY, m, n, res, n, s_res,
                                  NULL, 0u, NULL, 0u, 0u) == BM_OK,
              "f32 residual spectral norm");
        CHECK(s_res[0] <= bound,
              "srsvd spectral norm %.6g > 1.05 * sigma_{r+1} (%.6g)", s_res[0],
              bound);

        free(sig);
        free(a_full);
        free(u);
        free(s);
        free(vt);
        free(us);
        free(res);
        free(s_res);
        free(af);
        free(uf);
        free(sf);
        free(vtf);
    }
}

// ---------------------------------------------------------------------------
// 5. 4-Thread CPU TSan Stress
// ---------------------------------------------------------------------------

typedef struct {
    uint32_t tid;
} cpu_stress_arg;

static void *cpu_stress_worker(void *varg)
{
    cpu_stress_arg *arg = (cpu_stress_arg *)varg;
    prng rng = {0x9400000000000001ULL + (uint64_t)arg->tid * 997ULL};
    const uint32_t n = 97u;
    const uint32_t th = (arg->tid & 1u) ? 0u : 2u;

    for (int iter = 0; iter < 3; iter++) {
        // dsyevd
        double *af = (double *)malloc((size_t)n * n * sizeof(double));
        double *aw = (double *)malloc((size_t)n * n * sizeof(double));
        double *w = (double *)malloc((size_t)n * sizeof(double));
        if (!af || !aw || !w) {
            record_failure(__FILE__, __LINE__, "cpu_stress oom");
            free(af);
            free(aw);
            free(w);
            return NULL;
        }
        fill_sym_poison_f64(aw, n, n, BM_EIGEN_LOWER, af, &rng);
        if (bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n, aw, n, w,
                                th) != BM_OK ||
            !verify_syevd_d("tsan_dsyevd", n, af, aw, w, DBL_EPSILON, 10.0,
                            NULL, NULL)) {
            record_failure(__FILE__, __LINE__, "tsan dsyevd failed");
        }
        free(af);
        free(aw);
        free(w);

        // sgesvd
        const uint32_t m = 81u, nc = 49u;
        float *sf_a = (float *)malloc((size_t)m * nc * sizeof(float));
        float *sf_u = (float *)malloc((size_t)m * nc * sizeof(float));
        float *sf_vt = (float *)malloc((size_t)nc * nc * sizeof(float));
        float *sf_s = (float *)malloc((size_t)nc * sizeof(float));
        double *ad = (double *)malloc((size_t)m * nc * sizeof(double));
        double *ud = (double *)malloc((size_t)m * nc * sizeof(double));
        double *vtd = (double *)malloc((size_t)nc * nc * sizeof(double));
        double *sd = (double *)malloc((size_t)nc * sizeof(double));
        if (sf_a && sf_u && sf_vt && sf_s && ad && ud && vtd && sd) {
            for (size_t i = 0u; i < (size_t)m * nc; i++) {
                sf_a[i] = (float)prng_f64(&rng);
                ad[i] = (double)sf_a[i];
            }
            if (bm_cpu_eigen_sgesvd(BM_EIGEN_VECTORS, m, nc, sf_a, nc, sf_s,
                                    sf_u, nc, sf_vt, nc, th) != BM_OK) {
                record_failure(__FILE__, __LINE__, "tsan sgesvd failed");
            } else {
                for (uint32_t i = 0u; i < nc; i++) {
                    sd[i] = (double)sf_s[i];
                }
                for (size_t i = 0u; i < (size_t)m * nc; i++) {
                    ud[i] = (double)sf_u[i];
                }
                for (size_t i = 0u; i < (size_t)nc * nc; i++) {
                    vtd[i] = (double)sf_vt[i];
                }
                verify_svd_d("tsan_sgesvd", m, nc, nc, ad, sd, ud, vtd,
                             (double)FLT_EPSILON, 10.0, 1);
            }
        }
        free(sf_a);
        free(sf_u);
        free(sf_vt);
        free(sf_s);
        free(ad);
        free(ud);
        free(vtd);
        free(sd);

        // drsvd
        const uint32_t rm = 65u, rn = 49u, rr = 8u;
        double *ra = (double *)malloc((size_t)rm * rn * sizeof(double));
        double *ru = (double *)malloc((size_t)rm * rr * sizeof(double));
        double *rvt = (double *)malloc((size_t)rr * rn * sizeof(double));
        double *rs = (double *)malloc((size_t)rr * sizeof(double));
        if (ra && ru && rvt && rs) {
            for (size_t i = 0u; i < (size_t)rm * rn; i++) {
                ra[i] = prng_f64(&rng);
            }
            if (bm_cpu_eigen_drsvd(rm, rn, rr, 6u, 1u, 100ull + arg->tid, ra,
                                   rn, ru, rr, rs, rvt, rn, th) != BM_OK) {
                record_failure(__FILE__, __LINE__, "tsan drsvd failed");
            } else {
                verify_svd_d("tsan_drsvd", rm, rn, rr, ra, rs, ru, rvt,
                             DBL_EPSILON, 20.0, 0);
            }
        }
        free(ra);
        free(ru);
        free(rvt);
        free(rs);
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_stress_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        CHECK(pthread_create(&th[i], NULL, cpu_stress_worker, &args[i]) == 0,
              "pthread_create %u", i);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
    }
}

// ---------------------------------------------------------------------------
// 6. Hardware Tests (eigen_hw): GPU / CPU / HETERO / AUTO Validation,
//    MTLStorageModePrivate, Parity up to 1024x1024, and Shared-Handle TSan
// ---------------------------------------------------------------------------

@interface FakeDeviceQueueProxy : NSObject
@property(nonatomic, strong) id<MTLDevice> fakeDev;
@end

@implementation FakeDeviceQueueProxy
- (id<MTLDevice>)device
{
    return self.fakeDev;
}
@end

static void blit_buf(id<MTLCommandQueue> q, id<MTLBuffer> src,
                     id<MTLBuffer> dst, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src
          sourceOffset:0
              toBuffer:dst
     destinationOffset:0
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static void test_gpu_validation_and_private(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_eigen *eng = NULL;

    // Create validation
    CHECK(bm_gpu_eigen_create((__bridge void *)dev, (__bridge void *)q,
                              BM_EIGEN_GPU, NULL, msg, sizeof msg) ==
              BM_ERR_ARG,
          "create out=NULL");
    CHECK(bm_gpu_eigen_create((__bridge void *)dev, (__bridge void *)q,
                              (bm_eigen_mode)99, &eng, msg, sizeof msg) ==
              BM_ERR_ARG &&
              eng == NULL,
          "create bad mode");

    // Queue belonging to a different device must fail with BM_ERR_ARG!
    FakeDeviceQueueProxy *bad_q = [[FakeDeviceQueueProxy alloc] init];
    bad_q.fakeDev = nil;
    CHECK(bm_gpu_eigen_create((__bridge void *)dev, (__bridge void *)bad_q,
                              BM_EIGEN_GPU, &eng, msg, sizeof msg) ==
              BM_ERR_ARG &&
              eng == NULL,
          "create q.device != dev");

    // device == NULL && queue != NULL must derive q.device and succeed!
    CHECK(bm_gpu_eigen_create(NULL, (__bridge void *)q, BM_EIGEN_AUTO, &eng,
                              msg, sizeof msg) == BM_OK &&
              eng != NULL,
          "create dev=NULL, q!=NULL");
    CHECK(bm_gpu_eigen_set_split(NULL, 0.5f) == BM_ERR_ARG, "split NULL");
    CHECK(bm_gpu_eigen_set_split(eng, NAN) == BM_ERR_ARG, "split NaN");
    CHECK(bm_gpu_eigen_set_split(eng, INFINITY) == BM_ERR_ARG, "split Inf");
    CHECK(bm_gpu_eigen_set_split(eng, 1.05f) == BM_ERR_ARG, "split >1");
    CHECK(bm_gpu_eigen_set_split(eng, 0.5f) == BM_OK, "split 0.5");
    CHECK(bm_gpu_eigen_set_split(eng, 0.0f) == BM_OK, "split auto");
    bm_gpu_eigen_free(eng);
    bm_gpu_eigen_free(NULL);

    bm_gpu_eigen *eng_gpu = NULL, *eng_cpu = NULL, *eng_het = NULL,
                 *eng_auto = NULL;
    CHECK(bm_gpu_eigen_create((__bridge void *)dev, (__bridge void *)q,
                              BM_EIGEN_GPU, &eng_gpu, msg, sizeof msg) == BM_OK,
          "create GPU");
    CHECK(bm_gpu_eigen_create((__bridge void *)dev, (__bridge void *)q,
                              BM_EIGEN_CPU, &eng_cpu, msg, sizeof msg) == BM_OK,
          "create CPU");
    CHECK(bm_gpu_eigen_create((__bridge void *)dev, (__bridge void *)q,
                              BM_EIGEN_HETERO, &eng_het, msg, sizeof msg) ==
              BM_OK,
          "create HETERO");
    CHECK(bm_gpu_eigen_create((__bridge void *)dev, (__bridge void *)q,
                              BM_EIGEN_AUTO, &eng_auto, msg, sizeof msg) ==
              BM_OK,
          "create AUTO");

    const uint32_t m = 260u, n = 260u, rank = 16u;
    const size_t mat_bytes = (size_t)m * n * sizeof(float);
    const size_t vec_bytes = (size_t)n * sizeof(float);
    const size_t u_bytes = (size_t)m * rank * sizeof(float);
    const size_t vt_bytes = (size_t)rank * n * sizeof(float);

    id<MTLBuffer> sh_a = [dev newBufferWithLength:mat_bytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> sh_w = [dev newBufferWithLength:vec_bytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> sh_u = [dev newBufferWithLength:mat_bytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> sh_vt = [dev newBufferWithLength:mat_bytes
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> pr_a =
        [dev newBufferWithLength:mat_bytes
                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pr_w =
        [dev newBufferWithLength:vec_bytes
                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pr_u =
        [dev newBufferWithLength:mat_bytes
                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pr_vt =
        [dev newBufferWithLength:mat_bytes
                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> tiny = [dev newBufferWithLength:16u
                                          options:MTLResourceStorageModeShared];

    // Undersized buffer rejection across all ops
    CHECK(bm_gpu_eigen_ssyevd(eng_gpu, BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n,
                              (__bridge void *)tiny, n, (__bridge void *)sh_w,
                              NULL) == BM_ERR_ARG,
          "ssyevd tiny a");
    CHECK(bm_gpu_eigen_ssyevd(eng_gpu, BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n,
                              (__bridge void *)sh_a, n, (__bridge void *)tiny,
                              NULL) == BM_ERR_ARG,
          "ssyevd tiny w");
    CHECK(bm_gpu_eigen_sgesvd(eng_gpu, BM_EIGEN_VECTORS, m, n,
                              (__bridge void *)tiny, n, (__bridge void *)sh_w,
                              (__bridge void *)sh_u, n, (__bridge void *)sh_vt,
                              n, NULL) == BM_ERR_ARG,
          "sgesvd tiny a");
    CHECK(bm_gpu_eigen_sgesvd(eng_gpu, BM_EIGEN_VECTORS, m, n,
                              (__bridge void *)sh_a, n, (__bridge void *)tiny,
                              (__bridge void *)sh_u, n, (__bridge void *)sh_vt,
                              n, NULL) == BM_ERR_ARG,
          "sgesvd tiny s");
    CHECK(bm_gpu_eigen_sgesvd(eng_gpu, BM_EIGEN_VECTORS, m, n,
                              (__bridge void *)sh_a, n, (__bridge void *)sh_w,
                              (__bridge void *)tiny, n, (__bridge void *)sh_vt,
                              n, NULL) == BM_ERR_ARG,
          "sgesvd tiny u");
    CHECK(bm_gpu_eigen_sgesvd(eng_gpu, BM_EIGEN_VECTORS, m, n,
                              (__bridge void *)sh_a, n, (__bridge void *)sh_w,
                              (__bridge void *)sh_u, n, (__bridge void *)tiny,
                              n, NULL) == BM_ERR_ARG,
          "sgesvd tiny vt");
    CHECK(bm_gpu_eigen_srsvd(eng_gpu, m, n, rank, 8u, 1u, 1ull,
                             (__bridge void *)tiny, n, (__bridge void *)sh_u,
                             rank, (__bridge void *)sh_w,
                             (__bridge void *)sh_vt, n, NULL) == BM_ERR_ARG,
          "srsvd tiny a");
    CHECK(bm_gpu_eigen_srsvd(eng_gpu, m, n, rank, 8u, 1u, 1ull,
                             (__bridge void *)sh_a, n, (__bridge void *)tiny,
                             rank, (__bridge void *)sh_w,
                             (__bridge void *)sh_vt, n, NULL) == BM_ERR_ARG,
          "srsvd tiny u");
    CHECK(bm_gpu_eigen_srsvd(eng_gpu, m, n, rank, 8u, 1u, 1ull,
                             (__bridge void *)sh_a, n, (__bridge void *)sh_u,
                             rank, (__bridge void *)tiny,
                             (__bridge void *)sh_vt, n, NULL) == BM_ERR_ARG,
          "srsvd tiny s");
    CHECK(bm_gpu_eigen_srsvd(eng_gpu, m, n, rank, 8u, 1u, 1ull,
                             (__bridge void *)sh_a, n, (__bridge void *)sh_u,
                             rank, (__bridge void *)sh_w,
                             (__bridge void *)tiny, n, NULL) == BM_ERR_ARG,
          "srsvd tiny vt");

    // Strict MTLStorageModePrivate rejection across EVERY active slot on CPU & HETERO
    bm_gpu_eigen *reject_engs[2] = {eng_cpu, eng_het};
    for (int ei = 0; ei < 2; ei++) {
        bm_gpu_eigen *re = reject_engs[ei];
        CHECK(bm_gpu_eigen_ssyevd(re, BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n,
                                  (__bridge void *)pr_a, n,
                                  (__bridge void *)sh_w, NULL) == BM_ERR_ARG,
              "private reject ssyevd a ei=%d", ei);
        CHECK(bm_gpu_eigen_ssyevd(re, BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n,
                                  (__bridge void *)sh_a, n,
                                  (__bridge void *)pr_w, NULL) == BM_ERR_ARG,
              "private reject ssyevd w ei=%d", ei);

        CHECK(bm_gpu_eigen_sgesvd(re, BM_EIGEN_VECTORS, m, n,
                                  (__bridge void *)pr_a, n,
                                  (__bridge void *)sh_w, (__bridge void *)sh_u,
                                  n, (__bridge void *)sh_vt, n, NULL) ==
                  BM_ERR_ARG,
              "private reject sgesvd a ei=%d", ei);
        CHECK(bm_gpu_eigen_sgesvd(re, BM_EIGEN_VECTORS, m, n,
                                  (__bridge void *)sh_a, n,
                                  (__bridge void *)pr_w, (__bridge void *)sh_u,
                                  n, (__bridge void *)sh_vt, n, NULL) ==
                  BM_ERR_ARG,
              "private reject sgesvd s ei=%d", ei);
        CHECK(bm_gpu_eigen_sgesvd(re, BM_EIGEN_VECTORS, m, n,
                                  (__bridge void *)sh_a, n,
                                  (__bridge void *)sh_w, (__bridge void *)pr_u,
                                  n, (__bridge void *)sh_vt, n, NULL) ==
                  BM_ERR_ARG,
              "private reject sgesvd u ei=%d", ei);
        CHECK(bm_gpu_eigen_sgesvd(re, BM_EIGEN_VECTORS, m, n,
                                  (__bridge void *)sh_a, n,
                                  (__bridge void *)sh_w, (__bridge void *)sh_u,
                                  n, (__bridge void *)pr_vt, n, NULL) ==
                  BM_ERR_ARG,
              "private reject sgesvd vt ei=%d", ei);

        CHECK(bm_gpu_eigen_srsvd(re, m, n, rank, 8u, 1u, 1ull,
                                 (__bridge void *)pr_a, n,
                                 (__bridge void *)sh_u, rank,
                                 (__bridge void *)sh_w, (__bridge void *)sh_vt,
                                 n, NULL) == BM_ERR_ARG,
              "private reject srsvd a ei=%d", ei);
        CHECK(bm_gpu_eigen_srsvd(re, m, n, rank, 8u, 1u, 1ull,
                                 (__bridge void *)sh_a, n,
                                 (__bridge void *)pr_u, rank,
                                 (__bridge void *)sh_w, (__bridge void *)sh_vt,
                                 n, NULL) == BM_ERR_ARG,
              "private reject srsvd u ei=%d", ei);
        CHECK(bm_gpu_eigen_srsvd(re, m, n, rank, 8u, 1u, 1ull,
                                 (__bridge void *)sh_a, n,
                                 (__bridge void *)sh_u, rank,
                                 (__bridge void *)pr_w, (__bridge void *)sh_vt,
                                 n, NULL) == BM_ERR_ARG,
              "private reject srsvd s ei=%d", ei);
        CHECK(bm_gpu_eigen_srsvd(re, m, n, rank, 8u, 1u, 1ull,
                                 (__bridge void *)sh_a, n,
                                 (__bridge void *)sh_u, rank,
                                 (__bridge void *)sh_w, (__bridge void *)pr_vt,
                                 n, NULL) == BM_ERR_ARG,
              "private reject srsvd vt ei=%d", ei);
    }

    // MTLStorageModePrivate ACCEPTED & VERIFIED end-to-end on GPU and AUTO!
    prng rng = {0x94BEEF0011223344ULL};
    double *a_full = (double *)malloc((size_t)n * n * sizeof(double));
    double *q_d = (double *)malloc((size_t)n * n * sizeof(double));
    double *vt_d = (double *)malloc((size_t)n * n * sizeof(double));
    double *w_d = (double *)malloc((size_t)n * sizeof(double));
    CHECK(a_full && q_d && vt_d && w_d, "oom");

    bm_gpu_eigen *priv_engs[2] = {eng_gpu, eng_auto};
    for (int ei = 0; ei < 2; ei++) {
        bm_gpu_eigen *pe = priv_engs[ei];
        double gns = 0.0;

        // Private SYEVD (UPPER, opposite triangle poisoned with NaN!)
        fill_sym_poison_f32((float *)sh_a.contents, n, n, BM_EIGEN_UPPER,
                            a_full, &rng);
        blit_buf(q, sh_a, pr_a, mat_bytes);
        CHECK(bm_gpu_eigen_ssyevd(pe, BM_EIGEN_VECTORS, BM_EIGEN_UPPER, n,
                                  (__bridge void *)pr_a, n,
                                  (__bridge void *)pr_w, &gns) == BM_OK,
              "private ssyevd ei=%d", ei);
        CHECK(gns > 0.0, "private ssyevd gpu_ns > 0");
        blit_buf(q, pr_a, sh_a, mat_bytes);
        blit_buf(q, pr_w, sh_w, vec_bytes);
        for (uint32_t i = 0u; i < n; i++) {
            w_d[i] = (double)((const float *)sh_w.contents)[i];
        }
        for (size_t i = 0u; i < (size_t)n * n; i++) {
            q_d[i] = (double)((const float *)sh_a.contents)[i];
        }
        CHECK(verify_syevd_d("priv_ssyevd", n, a_full, q_d, w_d,
                             (double)FLT_EPSILON, 10.0, NULL, NULL),
              "private ssyevd verify ei=%d", ei);

        // Private GESVD (full vectors + VALUES_ONLY with NULL u/vt)
        for (size_t i = 0u; i < (size_t)m * n; i++) {
            const float v = (float)prng_f64(&rng);
            ((float *)sh_a.contents)[i] = v;
            a_full[i] = (double)v;
        }
        blit_buf(q, sh_a, pr_a, mat_bytes);
        CHECK(bm_gpu_eigen_sgesvd(pe, BM_EIGEN_VALUES_ONLY, m, n,
                                  (__bridge void *)pr_a, n,
                                  (__bridge void *)pr_w, NULL, 0u, NULL, 0u,
                                  &gns) == BM_OK,
              "private sgesvd val ei=%d", ei);
        blit_buf(q, sh_a, pr_a, mat_bytes);
        CHECK(bm_gpu_eigen_sgesvd(pe, BM_EIGEN_VECTORS, m, n,
                                  (__bridge void *)pr_a, n,
                                  (__bridge void *)pr_w, (__bridge void *)pr_u,
                                  n, (__bridge void *)pr_vt, n, &gns) == BM_OK,
              "private sgesvd vec ei=%d", ei);
        blit_buf(q, pr_w, sh_w, vec_bytes);
        blit_buf(q, pr_u, sh_u, mat_bytes);
        blit_buf(q, pr_vt, sh_vt, mat_bytes);
        for (uint32_t i = 0u; i < n; i++) {
            w_d[i] = (double)((const float *)sh_w.contents)[i];
        }
        for (size_t i = 0u; i < (size_t)m * n; i++) {
            q_d[i] = (double)((const float *)sh_u.contents)[i];
            vt_d[i] = (double)((const float *)sh_vt.contents)[i];
        }
        CHECK(verify_svd_d("priv_sgesvd", m, n, n, a_full, w_d, q_d, vt_d,
                           (double)FLT_EPSILON, 10.0, 1),
              "private sgesvd verify ei=%d", ei);

        // Private RSVD on exact rank-r matrix (verifying pr_a is NOT modified!)
        double *sig = (double *)calloc(n, sizeof(double));
        for (uint32_t i = 0u; i < rank; i++) {
            sig[i] = 10.0 * pow(0.85, (double)i);
        }
        build_rect_with_sigma(m, n, sig, a_full, &rng);
        free(sig);
        for (size_t i = 0u; i < (size_t)m * n; i++) {
            const float v = (float)a_full[i];
            ((float *)sh_a.contents)[i] = v;
            a_full[i] = (double)v;
        }
        blit_buf(q, sh_a, pr_a, mat_bytes);
        CHECK(bm_gpu_eigen_srsvd(pe, m, n, rank, 8u, 2u, 777ull,
                                 (__bridge void *)pr_a, n,
                                 (__bridge void *)pr_u, rank,
                                 (__bridge void *)pr_w, (__bridge void *)pr_vt,
                                 n, &gns) == BM_OK,
              "private srsvd ei=%d", ei);
        // Verify pr_a untouched!
        id<MTLBuffer> chk_a =
            [dev newBufferWithLength:mat_bytes
                             options:MTLResourceStorageModeShared];
        blit_buf(q, pr_a, chk_a, mat_bytes);
        CHECK(memcmp(chk_a.contents, sh_a.contents, mat_bytes) == 0,
              "private srsvd modified A!");
        blit_buf(q, pr_w, sh_w, (size_t)rank * sizeof(float));
        blit_buf(q, pr_u, sh_u, u_bytes);
        blit_buf(q, pr_vt, sh_vt, vt_bytes);
        for (uint32_t i = 0u; i < rank; i++) {
            w_d[i] = (double)((const float *)sh_w.contents)[i];
        }
        for (size_t i = 0u; i < (size_t)m * rank; i++) {
            q_d[i] = (double)((const float *)sh_u.contents)[i];
        }
        for (size_t i = 0u; i < (size_t)rank * n; i++) {
            vt_d[i] = (double)((const float *)sh_vt.contents)[i];
        }
        CHECK(verify_svd_d("priv_srsvd", m, n, rank, a_full, w_d, q_d, vt_d,
                           (double)FLT_EPSILON, 20.0, 1),
              "private srsvd verify ei=%d", ei);

        // Non-finite rejection on private buffer
        ((float *)sh_a.contents)[17] = NAN;
        blit_buf(q, sh_a, pr_a, mat_bytes);
        CHECK(bm_gpu_eigen_srsvd(pe, m, n, rank, 8u, 1u, 1ull,
                                 (__bridge void *)pr_a, n,
                                 (__bridge void *)pr_u, rank,
                                 (__bridge void *)pr_w, (__bridge void *)pr_vt,
                                 n, NULL) == BM_ERR_NONFINITE,
              "private non-finite rejection ei=%d", ei);
    }

    free(a_full);
    free(q_d);
    free(vt_d);
    free(w_d);
    bm_gpu_eigen_free(eng_gpu);
    bm_gpu_eigen_free(eng_cpu);
    bm_gpu_eigen_free(eng_het);
    bm_gpu_eigen_free(eng_auto);
}

static void test_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const bm_eigen_mode modes[4] = {BM_EIGEN_GPU, BM_EIGEN_CPU, BM_EIGEN_HETERO,
                                    BM_EIGEN_AUTO};
    const char *mnames[4] = {"GPU", "CPU", "HETERO", "AUTO"};
    bm_gpu_eigen *engs[4] = {NULL, NULL, NULL, NULL};
    char msg[256] = {0};
    for (int i = 0; i < 4; i++) {
        CHECK(bm_gpu_eigen_create((__bridge void *)dev, (__bridge void *)q,
                                  modes[i], &engs[i], msg, sizeof msg) == BM_OK,
              "create %s", mnames[i]);
    }
    // Exercise explicit split on HETERO!
    CHECK(bm_gpu_eigen_set_split(engs[2], 0.5f) == BM_OK, "set_split 0.5");

    prng rng = {0x777788889999AAAAULL};

    // 1. SYEVD parity up to 1024x1024 with odd/unaligned lda + NaN-poisoned opposite triangle
    const uint32_t sym_ns[] = {1u, 31u, 65u, 257u, 513u, 1024u};
    for (size_t ni = 0u; ni < sizeof(sym_ns) / sizeof(sym_ns[0]); ni++) {
        const uint32_t n = sym_ns[ni];
        const uint32_t lda = (n >= 257u) ? (n + 7u) : n;
        const bm_eigen_uplo uplo = (ni & 1u) ? BM_EIGEN_UPPER : BM_EIGEN_LOWER;
        double *a_full = (double *)malloc((size_t)n * n * sizeof(double));
        float *a_orig = (float *)malloc((size_t)n * lda * sizeof(float));
        float *w_ref = (float *)malloc((size_t)n * sizeof(float));
        double *q_d = (double *)malloc((size_t)n * n * sizeof(double));
        double *w_d = (double *)malloc((size_t)n * sizeof(double));
        CHECK(a_full && a_orig && w_ref && q_d && w_d, "oom");

        fill_sym_poison_f32(a_orig, n, lda, uplo, a_full, &rng);
        CHECK(apple_ssyevd_w(n, a_full, w_ref), "apple ssyevd_ parity");
        double wmax = 1.0;
        for (uint32_t i = 0u; i < n; i++) {
            if (fabs((double)w_ref[i]) > wmax) {
                wmax = fabs((double)w_ref[i]);
            }
        }

        id<MTLBuffer> a_buf =
            [dev newBufferWithLength:(size_t)n * lda * sizeof(float)
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> w_buf =
            [dev newBufferWithLength:(size_t)n * sizeof(float)
                             options:MTLResourceStorageModeShared];

        for (int mi = 0; mi < 4; mi++) {
            memcpy(a_buf.contents, a_orig, (size_t)n * lda * sizeof(float));
            double gns = -1.0;
            CHECK(bm_gpu_eigen_ssyevd(engs[mi], BM_EIGEN_VECTORS, uplo, n,
                                      (__bridge void *)a_buf, lda,
                                      (__bridge void *)w_buf, &gns) == BM_OK,
                  "ssyevd %s n=%u", mnames[mi], n);
            if (modes[mi] == BM_EIGEN_CPU) {
                CHECK(gns == 0.0, "CPU mode gpu_ns must be 0");
            }
            CHECK(check_canary_f32((const float *)a_buf.contents, n, n, lda),
                  "ssyevd %s canary n=%u", mnames[mi], n);
            const float *ap = (const float *)a_buf.contents;
            const float *wp = (const float *)w_buf.contents;
            for (uint32_t r = 0u; r < n; r++) {
                w_d[r] = (double)wp[r];
                const double dr = fabs((double)wp[r] - (double)w_ref[r]) /
                                  (wmax * (double)FLT_EPSILON * (double)n);
                CHECK(dr <= 10.0, "ssyevd %s n=%u apple parity %.3f",
                      mnames[mi], n, dr);
                for (uint32_t c = 0u; c < n; c++) {
                    q_d[(size_t)r * n + c] = (double)ap[(size_t)r * lda + c];
                }
            }
            CHECK(verify_syevd_d(mnames[mi], n, a_full, q_d, w_d,
                                 (double)FLT_EPSILON, 10.0, NULL, NULL),
                  "ssyevd %s n=%u verify", mnames[mi], n);
        }
        free(a_full);
        free(a_orig);
        free(w_ref);
        free(q_d);
        free(w_d);
    }

    // Reset HETERO to auto split for GESVD & RSVD
    CHECK(bm_gpu_eigen_set_split(engs[2], 0.0f) == BM_OK, "reset split");

    // 2. GESVD parity across square, tall, wide, odd/padded lda, up to 1024x1024
    const struct {
        uint32_t m, n;
    } svd_sh[] = {{257u, 257u}, {600u, 257u}, {257u, 600u}, {1024u, 1024u}};
    for (size_t si = 0u; si < sizeof(svd_sh) / sizeof(svd_sh[0]); si++) {
        const uint32_t m = svd_sh[si].m, n = svd_sh[si].n;
        const uint32_t k = m < n ? m : n;
        const uint32_t lda = n + 5u, ldu = k + 3u, ldvt = n + 7u;
        double *a_full = (double *)malloc((size_t)m * n * sizeof(double));
        float *a_orig = (float *)malloc((size_t)m * lda * sizeof(float));
        double *u_d = (double *)malloc((size_t)m * k * sizeof(double));
        double *vt_d = (double *)malloc((size_t)k * n * sizeof(double));
        double *s_d = (double *)malloc((size_t)k * sizeof(double));
        CHECK(a_full && a_orig && u_d && vt_d && s_d, "oom");

        fill_canary(a_orig, (size_t)m * lda * sizeof(float));
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < n; c++) {
                const float v = (float)prng_f64(&rng);
                a_orig[(size_t)r * lda + c] = v;
                a_full[(size_t)r * n + c] = (double)v;
            }
        }
        id<MTLBuffer> a_buf =
            [dev newBufferWithLength:(size_t)m * lda * sizeof(float)
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> s_buf =
            [dev newBufferWithLength:(size_t)k * sizeof(float)
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> u_buf =
            [dev newBufferWithLength:(size_t)m * ldu * sizeof(float)
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> vt_buf =
            [dev newBufferWithLength:(size_t)k * ldvt * sizeof(float)
                             options:MTLResourceStorageModeShared];

        for (int mi = 0; mi < 4; mi++) {
            memcpy(a_buf.contents, a_orig, (size_t)m * lda * sizeof(float));
            fill_canary(u_buf.contents, (size_t)m * ldu * sizeof(float));
            fill_canary(vt_buf.contents, (size_t)k * ldvt * sizeof(float));
            CHECK(bm_gpu_eigen_sgesvd(engs[mi], BM_EIGEN_VECTORS, m, n,
                                      (__bridge void *)a_buf, lda,
                                      (__bridge void *)s_buf,
                                      (__bridge void *)u_buf, ldu,
                                      (__bridge void *)vt_buf, ldvt,
                                      NULL) == BM_OK,
                  "sgesvd %s %ux%u", mnames[mi], m, n);
            CHECK(check_canary_f32((const float *)u_buf.contents, m, k, ldu) &&
                      check_canary_f32((const float *)vt_buf.contents, k, n,
                                       ldvt),
                  "sgesvd %s canary %ux%u", mnames[mi], m, n);
            const float *sp = (const float *)s_buf.contents;
            const float *up = (const float *)u_buf.contents;
            const float *vtp = (const float *)vt_buf.contents;
            for (uint32_t i = 0u; i < k; i++) {
                s_d[i] = (double)sp[i];
            }
            for (uint32_t r = 0u; r < m; r++) {
                for (uint32_t c = 0u; c < k; c++) {
                    u_d[(size_t)r * k + c] = (double)up[(size_t)r * ldu + c];
                }
            }
            for (uint32_t r = 0u; r < k; r++) {
                for (uint32_t c = 0u; c < n; c++) {
                    vt_d[(size_t)r * n + c] = (double)vtp[(size_t)r * ldvt + c];
                }
            }
            CHECK(verify_svd_d(mnames[mi], m, n, k, a_full, s_d, u_d, vt_d,
                               (double)FLT_EPSILON, 10.0, 1),
                  "sgesvd %s %ux%u verify", mnames[mi], m, n);
        }
        free(a_full);
        free(a_orig);
        free(u_d);
        free(vt_d);
        free(s_d);
    }

    // 3. RSVD parity across all 4 modes (exact rank-r + odd lda/ldu/ldvt + A untouched)
    {
        const uint32_t m = 513u, n = 389u, rank = 24u, p = 12u, q_it = 2u;
        const uint32_t lda = n + 5u, ldu = rank + 3u, ldvt = n + 7u;
        double *sig = (double *)calloc(n, sizeof(double));
        double *a_full = (double *)malloc((size_t)m * n * sizeof(double));
        double *u_d = (double *)malloc((size_t)m * rank * sizeof(double));
        double *vt_d = (double *)malloc((size_t)rank * n * sizeof(double));
        double *s_d = (double *)malloc((size_t)rank * sizeof(double));
        CHECK(sig && a_full && u_d && vt_d && s_d, "oom");

        for (uint32_t i = 0u; i < rank; i++) {
            sig[i] = 10.0 * pow(0.9, (double)i);
        }
        build_rect_with_sigma(m, n, sig, a_full, &rng);
        free(sig);

        id<MTLBuffer> a_buf =
            [dev newBufferWithLength:(size_t)m * lda * sizeof(float)
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> u_buf =
            [dev newBufferWithLength:(size_t)m * ldu * sizeof(float)
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> s_buf =
            [dev newBufferWithLength:(size_t)rank * sizeof(float)
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> vt_buf =
            [dev newBufferWithLength:(size_t)rank * ldvt * sizeof(float)
                             options:MTLResourceStorageModeShared];
        fill_canary(a_buf.contents, (size_t)m * lda * sizeof(float));
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < n; c++) {
                const float v = (float)a_full[(size_t)r * n + c];
                ((float *)a_buf.contents)[(size_t)r * lda + c] = v;
                a_full[(size_t)r * n + c] = (double)v;
            }
        }
        float *a_bak = (float *)malloc((size_t)m * lda * sizeof(float));
        CHECK(a_bak != NULL, "oom");
        memcpy(a_bak, a_buf.contents, (size_t)m * lda * sizeof(float));

        for (int mi = 0; mi < 4; mi++) {
            fill_canary(u_buf.contents, (size_t)m * ldu * sizeof(float));
            fill_canary(vt_buf.contents, (size_t)rank * ldvt * sizeof(float));
            CHECK(bm_gpu_eigen_srsvd(engs[mi], m, n, rank, p, q_it, 2026ull,
                                     (__bridge void *)a_buf, lda,
                                     (__bridge void *)u_buf, ldu,
                                     (__bridge void *)s_buf,
                                     (__bridge void *)vt_buf, ldvt,
                                     NULL) == BM_OK,
                  "srsvd %s", mnames[mi]);
            CHECK(memcmp(a_buf.contents, a_bak,
                         (size_t)m * lda * sizeof(float)) == 0,
                  "srsvd %s modified A", mnames[mi]);
            CHECK(check_canary_f32((const float *)u_buf.contents, m, rank,
                                   ldu) &&
                      check_canary_f32((const float *)vt_buf.contents, rank, n,
                                       ldvt),
                  "srsvd %s canary", mnames[mi]);
            const float *sp = (const float *)s_buf.contents;
            const float *up = (const float *)u_buf.contents;
            const float *vtp = (const float *)vt_buf.contents;
            for (uint32_t i = 0u; i < rank; i++) {
                s_d[i] = (double)sp[i];
            }
            for (uint32_t r = 0u; r < m; r++) {
                for (uint32_t c = 0u; c < rank; c++) {
                    u_d[(size_t)r * rank + c] = (double)up[(size_t)r * ldu + c];
                }
            }
            for (uint32_t r = 0u; r < rank; r++) {
                for (uint32_t c = 0u; c < n; c++) {
                    vt_d[(size_t)r * n + c] = (double)vtp[(size_t)r * ldvt + c];
                }
            }
            CHECK(verify_svd_d(mnames[mi], m, n, rank, a_full, s_d, u_d, vt_d,
                               (double)FLT_EPSILON, 20.0, 1),
                  "srsvd %s verify", mnames[mi]);
        }
        free(a_bak);
        free(a_full);
        free(u_d);
        free(vt_d);
        free(s_d);
    }

    for (int i = 0; i < 4; i++) {
        bm_gpu_eigen_free(engs[i]);
    }
}

// ---------------------------------------------------------------------------
// 7. 4-Caller Shared-Handle TSan Concurrency Stress Across All Modes
// ---------------------------------------------------------------------------

typedef struct {
    id<MTLDevice> dev;
    bm_gpu_eigen *eng;
    uint32_t tid;
} gpu_stress_arg;

static void *gpu_stress_worker(void *varg)
{
    @autoreleasepool {
        gpu_stress_arg *arg = (gpu_stress_arg *)varg;
        prng rng = {0x5555AAAA00000001ULL + (uint64_t)arg->tid * 1337ULL};
        const uint32_t n = 272u;
        const uint32_t rank = 16u;

        id<MTLBuffer> a =
            [arg->dev newBufferWithLength:(size_t)n * n * sizeof(float)
                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> w =
            [arg->dev newBufferWithLength:(size_t)n * sizeof(float)
                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> u =
            [arg->dev newBufferWithLength:(size_t)n * n * sizeof(float)
                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> vt =
            [arg->dev newBufferWithLength:(size_t)n * n * sizeof(float)
                                  options:MTLResourceStorageModeShared];
        double *a_full = (double *)malloc((size_t)n * n * sizeof(double));
        double *q_d = (double *)malloc((size_t)n * n * sizeof(double));
        double *vt_d = (double *)malloc((size_t)n * n * sizeof(double));
        double *w_d = (double *)malloc((size_t)n * sizeof(double));
        if (!a || !w || !u || !vt || !a_full || !q_d || !vt_d || !w_d) {
            record_failure(__FILE__, __LINE__, "gpu stress oom");
            free(a_full);
            free(q_d);
            free(vt_d);
            free(w_d);
            return NULL;
        }

        // 1. SYEVD on shared handle
        fill_sym_poison_f32((float *)a.contents, n, n, BM_EIGEN_LOWER, a_full,
                            &rng);
        if (bm_gpu_eigen_ssyevd(arg->eng, BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n,
                                (__bridge void *)a, n, (__bridge void *)w,
                                NULL) != BM_OK) {
            record_failure(__FILE__, __LINE__, "gpu stress ssyevd failed");
        } else {
            for (uint32_t i = 0u; i < n; i++) {
                w_d[i] = (double)((const float *)w.contents)[i];
            }
            for (size_t i = 0u; i < (size_t)n * n; i++) {
                q_d[i] = (double)((const float *)a.contents)[i];
            }
            verify_syevd_d("gpu_tsan_ssyevd", n, a_full, q_d, w_d,
                           (double)FLT_EPSILON, 10.0, NULL, NULL);
        }

        // 2. GESVD on shared handle
        for (size_t i = 0u; i < (size_t)n * n; i++) {
            const float v = (float)prng_f64(&rng);
            ((float *)a.contents)[i] = v;
            a_full[i] = (double)v;
        }
        if (bm_gpu_eigen_sgesvd(arg->eng, BM_EIGEN_VECTORS, n, n,
                                (__bridge void *)a, n, (__bridge void *)w,
                                (__bridge void *)u, n, (__bridge void *)vt, n,
                                NULL) != BM_OK) {
            record_failure(__FILE__, __LINE__, "gpu stress sgesvd failed");
        } else {
            for (uint32_t i = 0u; i < n; i++) {
                w_d[i] = (double)((const float *)w.contents)[i];
            }
            for (size_t i = 0u; i < (size_t)n * n; i++) {
                q_d[i] = (double)((const float *)u.contents)[i];
                vt_d[i] = (double)((const float *)vt.contents)[i];
            }
            verify_svd_d("gpu_tsan_sgesvd", n, n, n, a_full, w_d, q_d, vt_d,
                         (double)FLT_EPSILON, 10.0, 1);
        }

        // 3. RSVD on shared handle
        for (size_t i = 0u; i < (size_t)n * n; i++) {
            const float v = (float)prng_f64(&rng);
            ((float *)a.contents)[i] = v;
            a_full[i] = (double)v;
        }
        if (bm_gpu_eigen_srsvd(arg->eng, n, n, rank, 8u, 1u, 10ull + arg->tid,
                               (__bridge void *)a, n, (__bridge void *)u, rank,
                               (__bridge void *)w, (__bridge void *)vt, n,
                               NULL) != BM_OK) {
            record_failure(__FILE__, __LINE__, "gpu stress srsvd failed");
        } else {
            for (uint32_t i = 0u; i < rank; i++) {
                w_d[i] = (double)((const float *)w.contents)[i];
            }
            for (size_t i = 0u; i < (size_t)n * rank; i++) {
                q_d[i] = (double)((const float *)u.contents)[i];
            }
            for (size_t i = 0u; i < (size_t)rank * n; i++) {
                vt_d[i] = (double)((const float *)vt.contents)[i];
            }
            verify_svd_d("gpu_tsan_srsvd", n, n, rank, a_full, w_d, q_d, vt_d,
                         (double)FLT_EPSILON, 20.0, 0);
        }

        free(a_full);
        free(q_d);
        free(vt_d);
        free(w_d);
    }
    return NULL;
}

static void test_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const bm_eigen_mode modes[4] = {BM_EIGEN_GPU, BM_EIGEN_HETERO,
                                    BM_EIGEN_AUTO, BM_EIGEN_CPU};
    for (int mi = 0; mi < 4; mi++) {
        bm_gpu_eigen *eng = NULL;
        CHECK(bm_gpu_eigen_create((__bridge void *)dev, (__bridge void *)q,
                                  modes[mi], &eng, NULL, 0u) == BM_OK,
              "tsan create mode %d", mi);
        pthread_t th[4];
        gpu_stress_arg args[4];
        for (uint32_t t = 0u; t < 4u; t++) {
            args[t].dev = dev;
            args[t].eng = eng;
            args[t].tid = t;
            CHECK(pthread_create(&th[t], NULL, gpu_stress_worker, &args[t]) ==
                      0,
                  "gpu pthread_create");
        }
        for (uint32_t t = 0u; t < 4u; t++) {
            pthread_join(th[t], NULL);
        }
        bm_gpu_eigen_free(eng);
    }
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) {
                return 77;
            }
            test_gpu_validation_and_private(dev, q);
            test_gpu_parity(dev, q);
            test_gpu_tsan_stress(dev, q);
        } else {
            test_validation_cpu();
            test_cpu_syevd_sizes();
            test_cpu_syevd_adversarial();
            test_cpu_gesvd();
            test_cpu_rsvd();
            test_cpu_tsan_stress();
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_eigen: %d failure(s)\n", g_failures);
        return 1;
    }
    return 0;
}
