// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/qr.h>
#include <baremetal/timing.h>

#include "vs.h"

typedef enum {
    QR_CASE_CPU_GEQRF_F64 = 0,
    QR_CASE_CPU_TSQR_F64,
    QR_CASE_CPU_GELS_F64,
    QR_CASE_GPU_GEQRF_F32,
    QR_CASE_GPU_TSQR_F32,
    QR_CASE_HETERO_F32,
} qr_case_kind;

typedef enum {
    QR_BASE_GEQRF_NEW = 0,
    QR_BASE_GEQRT_NEW,
    QR_BASE_GEQR_NEW,
    QR_BASE_LATSQR_NEW,
    QR_BASE_GEQRF_LEG,
    QR_BASE_GELS_NEW,
    QR_BASE_GELS_LEG,
} qr_base_kind;

typedef int (*legacy_dgeqrf_fn)(int *, int *, double *, int *, double *,
                                double *, int *, int *);
typedef int (*legacy_sgeqrf_fn)(int *, int *, float *, int *, float *, float *,
                                int *, int *);
typedef int (*legacy_dgels_fn)(char *, int *, int *, int *, double *, int *,
                               double *, int *, double *, int *, int *);

typedef struct {
    qr_case_kind kind;
    qr_base_kind base_kind;
    size_t m, n, nrhs, k;
    int corrupt;

    // FP64 CPU buffers
    double *d_a_orig;     // row-major m x n (immutable)
    double *d_a_col_orig; // col-major m x n (immutable)
    double *d_a_ours;     // row-major m x n (in-place ours)
    double *d_a_base;     // col-major m x n (in-place base)
    double *d_tau_ours;   // k
    double *d_tau_base;   // k
    double *d_r_ours;     // row-major n x n (TSQR output)
    double *d_b_orig;     // row-major m x nrhs (immutable)
    double *d_b_col_orig; // col-major m x nrhs (immutable)
    double *d_b_ours;     // row-major m x nrhs (in-place ours)
    double *d_b_base;     // col-major m x nrhs (in-place base)

    // FP64 Accelerate workspaces
    double *d_work_rf;
    __LAPACK_int d_lwork_rf;
    int d_lwork_rf_leg;
    double *d_t_qrt;
    double *d_work_qrt;
    __LAPACK_int d_nb_qrt;
    double *d_t_qr;
    double *d_work_qr;
    __LAPACK_int d_tsize_qr;
    __LAPACK_int d_lwork_qr;
    int has_dgeqr;
    double *d_t_latsqr;
    double *d_work_latsqr;
    __LAPACK_int d_mb_latsqr;
    __LAPACK_int d_nb_latsqr;
    __LAPACK_int d_lwork_latsqr;
    int has_dlatsqr;
    double *d_work_gels;
    __LAPACK_int d_lwork_gels;
    int d_lwork_gels_leg;

    // Precomputed double Gram matrix A^T A (n x n) and ||A||_F^2 for TSQR checks
    double *d_ata;
    double a_frob_sq;

    // FP32 Metal GPU / HETERO + Accelerate buffers
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    bm_gpu_qr *eng;
    id<MTLBuffer> f_a_src;    // row-major m x n (immutable)
    id<MTLBuffer> f_a_ours;   // row-major m x n (in-place GEQRF ours)
    id<MTLBuffer> f_tau_ours; // k
    id<MTLBuffer> f_r_ours;   // row-major n x n (TSQR output)

    float *f_a_col_orig; // col-major m x n (immutable)
    float *f_a_base;     // col-major m x n (in-place base)
    float *f_tau_base;   // k
    float *f_work_rf;
    __LAPACK_int f_lwork_rf;
    int f_lwork_rf_leg;
    float *f_t_qrt;
    float *f_work_qrt;
    __LAPACK_int f_nb_qrt;
    float *f_t_qr;
    float *f_work_qr;
    __LAPACK_int f_tsize_qr;
    __LAPACK_int f_lwork_qr;
    int has_sgeqr;
    float *f_t_latsqr;
    float *f_work_latsqr;
    __LAPACK_int f_mb_latsqr;
    __LAPACK_int f_nb_latsqr;
    __LAPACK_int f_lwork_latsqr;
    int has_slatsqr;

    // Legacy Accelerate entry points (if exported)
    legacy_dgeqrf_fn leg_dgeqrf;
    legacy_sgeqrf_fn leg_sgeqrf;
    legacy_dgels_fn leg_dgels;
} vs_qr_state;

// ---------------------------------------------------------------------------
// Deterministic PRNG & Matrix Generators
// ---------------------------------------------------------------------------

static uint64_t qr_xorshift64(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static double qr_rand_f64(uint64_t *st)
{
    return (double)(qr_xorshift64(st) >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

static void fill_mat_f64(double *a, size_t m, size_t n, uint64_t seed)
{
    uint64_t st = seed;
    const double scale = 1.0 / sqrt((double)(m > 1u ? m : 1u));
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            double v = qr_rand_f64(&st) * scale;
            if (i == j) {
                v += 1.5;
            }
            a[i * n + j] = v;
        }
    }
}

static void fill_mat_f32(float *a, size_t m, size_t n, uint64_t seed)
{
    uint64_t st = seed;
    const double scale = 1.0 / sqrt((double)(m > 1u ? m : 1u));
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            double v = qr_rand_f64(&st) * scale;
            if (i == j) {
                v += 1.5;
            }
            a[i * n + j] = (float)v;
        }
    }
}

static void transpose_f64_row_to_col(const double *src, double *dst, size_t m,
                                     size_t n)
{
    for (size_t i = 0u; i < m; i++) {
        const double *row = src + i * n;
        for (size_t j = 0u; j < n; j++) {
            dst[j * m + i] = row[j];
        }
    }
}

static void transpose_f32_row_to_col(const float *src, float *dst, size_t m,
                                     size_t n)
{
    for (size_t i = 0u; i < m; i++) {
        const float *row = src + i * n;
        for (size_t j = 0u; j < n; j++) {
            dst[j * m + i] = row[j];
        }
    }
}

// ---------------------------------------------------------------------------
// Precomputation of Exact Double Gram Matrix A^T A for TSQR Checks
// ---------------------------------------------------------------------------

static int precompute_ata_f64(const double *a, size_t m, size_t n, double *ata,
                              double *frob_sq_out)
{
    memset(ata, 0, n * n * sizeof(double));
    cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, (int)n, (int)m, 1.0, a,
                (int)n, 0.0, ata, (int)n);
    double sum_sq = 0.0;
    for (size_t i = 0u; i < n; i++) {
        sum_sq += ata[i * n + i];
    }
    *frob_sq_out = sum_sq;
    return isfinite(sum_sq) && sum_sq > 0.0;
}

static int precompute_ata_f32(const float *a, size_t m, size_t n, double *ata,
                              double *frob_sq_out)
{
    const size_t strip_max = 8192u;
    const size_t strip_rows = m < strip_max ? m : strip_max;
    double *buf = (double *)malloc(strip_rows * n * sizeof(double));
    if (buf == NULL) {
        return 0;
    }
    memset(ata, 0, n * n * sizeof(double));
    for (size_t r0 = 0u; r0 < m; r0 += strip_rows) {
        const size_t rows = (m - r0) < strip_rows ? (m - r0) : strip_rows;
        const size_t cnt = rows * n;
        const float *src = a + r0 * n;
        for (size_t idx = 0u; idx < cnt; idx++) {
            buf[idx] = (double)src[idx];
        }
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, (int)n, (int)rows,
                    1.0, buf, (int)n, 1.0, ata, (int)n);
    }
    free(buf);
    double sum_sq = 0.0;
    for (size_t i = 0u; i < n; i++) {
        sum_sq += ata[i * n + i];
    }
    *frob_sq_out = sum_sq;
    return isfinite(sum_sq) && sum_sq > 0.0;
}

// ---------------------------------------------------------------------------
// 100%-Element Exact Backward-Stability Verifiers (Pure Double Accumulation)
// ---------------------------------------------------------------------------

// Verify thin Q (row-major m x k double) and upper-trapezoidal R (row-major
// k x n double) against original A (row-major m x n, either double or float).
static double check_qr_factors_d(size_t m, size_t n, size_t k,
                                 const double *q_d, const double *r_d,
                                 const double *a_orig_d, const float *a_orig_f,
                                 double eps, double *recon_out,
                                 double *orth_out)
{
    *recon_out = INFINITY;
    *orth_out = INFINITY;

    // 1. Check all entries of Q and R are finite.
    const size_t q_cnt = m * k;
    for (size_t i = 0u; i < q_cnt; i++) {
        if (!isfinite(q_d[i])) {
            return INFINITY;
        }
    }
    const size_t r_cnt = k * n;
    for (size_t i = 0u; i < r_cnt; i++) {
        if (!isfinite(r_d[i])) {
            return INFINITY;
        }
    }

    // 2. Orthogonality: ||Q^T Q - I_k||_F / (eps * max(m, n))
    double *qtq = (double *)calloc(k * k, sizeof(double));
    if (qtq == NULL) {
        return INFINITY;
    }
    cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, (int)k, (int)m, 1.0, q_d,
                (int)k, 0.0, qtq, (int)k);
    double orth_sq = 0.0;
    for (size_t i = 0u; i < k; i++) {
        double diag_diff = qtq[i * k + i] - 1.0;
        if (!isfinite(diag_diff)) {
            free(qtq);
            return INFINITY;
        }
        orth_sq += diag_diff * diag_diff;
        for (size_t j = i + 1u; j < k; j++) {
            double v = qtq[i * k + j];
            if (!isfinite(v)) {
                free(qtq);
                return INFINITY;
            }
            orth_sq += 2.0 * v * v;
        }
    }
    free(qtq);

    // 3. Reconstruction: ||A - Q R||_F / (||A||_F * eps * max(m, n))
    // Computed in row strips so temporary RAM stays bounded at 6144^2/8192x4096.
    const size_t strip_max = 1024u;
    const size_t strip_rows = m < strip_max ? m : strip_max;
    double *prod = (double *)malloc(strip_rows * n * sizeof(double));
    if (prod == NULL) {
        return INFINITY;
    }
    double diff_sq = 0.0;
    double a_sq = 0.0;
    for (size_t r0 = 0u; r0 < m; r0 += strip_rows) {
        const size_t rows = (m - r0) < strip_rows ? (m - r0) : strip_rows;
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rows,
                    (int)n, (int)k, 1.0, q_d + r0 * k, (int)k, r_d, (int)n, 0.0,
                    prod, (int)n);
        const size_t cnt = rows * n;
        if (a_orig_d != NULL) {
            const double *as = a_orig_d + r0 * n;
            for (size_t idx = 0u; idx < cnt; idx++) {
                double av = as[idx];
                double d = av - prod[idx];
                a_sq += av * av;
                diff_sq += d * d;
            }
        } else {
            const float *as = a_orig_f + r0 * n;
            for (size_t idx = 0u; idx < cnt; idx++) {
                double av = (double)as[idx];
                double d = av - prod[idx];
                a_sq += av * av;
                diff_sq += d * d;
            }
        }
    }
    free(prod);

    const double maxd = (double)(m > n ? m : n);
    const double a_norm = sqrt(a_sq);
    const double orth = sqrt(orth_sq) / (eps * maxd);
    const double recon =
        (a_norm > 0.0) ? (sqrt(diff_sq) / (a_norm * eps * maxd)) : INFINITY;
    *recon_out = recon;
    *orth_out = orth;
    if (!isfinite(recon) || !isfinite(orth)) {
        return INFINITY;
    }
    return recon > orth ? recon : orth;
}

static double verify_geqrf_ours_f64(vs_qr_state *st, int corrupt,
                                    double *recon_out, double *orth_out)
{
    const size_t m = st->m, n = st->n, k = st->k;
    if (corrupt) {
        st->d_a_ours[0] = NAN;
    }
    double *q_d = (double *)calloc(m * k, sizeof(double));
    double *r_d = (double *)calloc(k * n, sizeof(double));
    if (q_d == NULL || r_d == NULL) {
        free(r_d);
        free(q_d);
        return INFINITY;
    }
    for (size_t i = 0u; i < k; i++) {
        q_d[i * k + i] = 1.0;
        for (size_t j = i; j < n; j++) {
            r_d[i * n + j] = st->d_a_ours[i * n + j];
        }
    }
    bm_status ost = bm_cpu_qr_dormqr(BM_QR_NO_TRANS, (uint32_t)m, (uint32_t)k,
                                     (uint32_t)k, st->d_a_ours, (uint32_t)n,
                                     st->d_tau_ours, q_d, (uint32_t)k, 0u);
    double res = INFINITY;
    if (ost == BM_OK) {
        res = check_qr_factors_d(m, n, k, q_d, r_d, st->d_a_orig, NULL,
                                 ldexp(1.0, -52), recon_out, orth_out);
    }
    free(r_d);
    free(q_d);
    return res;
}

static double verify_geqrf_ours_f32(vs_qr_state *st, int corrupt,
                                    double *recon_out, double *orth_out)
{
    const size_t m = st->m, n = st->n, k = st->k;
    float *a_fac = (float *)st->f_a_ours.contents;
    const float *tau = (const float *)st->f_tau_ours.contents;
    const float *a_orig = (const float *)st->f_a_src.contents;
    if (corrupt) {
        a_fac[0] = NAN;
    }
    float *q_f = (float *)calloc(m * k, sizeof(float));
    if (q_f == NULL) {
        return INFINITY;
    }
    for (size_t i = 0u; i < k; i++) {
        q_f[i * k + i] = 1.0f;
    }
    bm_status ost = bm_cpu_qr_sormqr(BM_QR_NO_TRANS, (uint32_t)m, (uint32_t)k,
                                     (uint32_t)k, a_fac, (uint32_t)n, tau, q_f,
                                     (uint32_t)k, 0u);
    if (ost != BM_OK) {
        free(q_f);
        return INFINITY;
    }
    double *q_d = (double *)malloc(m * k * sizeof(double));
    double *r_d = (double *)calloc(k * n, sizeof(double));
    if (q_d == NULL || r_d == NULL) {
        free(r_d);
        free(q_d);
        free(q_f);
        return INFINITY;
    }
    const size_t q_cnt = m * k;
    for (size_t i = 0u; i < q_cnt; i++) {
        q_d[i] = (double)q_f[i];
    }
    free(q_f);
    for (size_t i = 0u; i < k; i++) {
        for (size_t j = i; j < n; j++) {
            r_d[i * n + j] = (double)a_fac[i * n + j];
        }
    }
    double res = check_qr_factors_d(m, n, k, q_d, r_d, NULL, a_orig,
                                    ldexp(1.0, -23), recon_out, orth_out);
    free(r_d);
    free(q_d);
    return res;
}

static double verify_geqrf_base_f64(vs_qr_state *st, qr_base_kind bkind,
                                    int corrupt, double *recon_out,
                                    double *orth_out)
{
    const size_t m = st->m, n = st->n, k = st->k;
    if (corrupt) {
        st->d_a_base[0] = NAN;
    }
    double *q_col = (double *)calloc(m * k, sizeof(double));
    if (q_col == NULL) {
        return INFINITY;
    }
    for (size_t i = 0u; i < k; i++) {
        q_col[i * m + i] = 1.0;
    }
    __LAPACK_int M = (__LAPACK_int)m;
    __LAPACK_int K = (__LAPACK_int)k;
    __LAPACK_int info = 0;
    if (bkind == QR_BASE_GEQRF_NEW || bkind == QR_BASE_GEQRF_LEG) {
        __LAPACK_int lw = -1;
        double wq = 0.0;
        dormqr_("L", "N", &M, &K, &K, st->d_a_base, &M, st->d_tau_base, q_col,
                &M, &wq, &lw, &info);
        if (info != 0) {
            free(q_col);
            return INFINITY;
        }
        lw = (__LAPACK_int)wq;
        if (lw < K) {
            lw = K;
        }
        double *wrk = (double *)malloc((size_t)lw * sizeof(double));
        if (wrk == NULL) {
            free(q_col);
            return INFINITY;
        }
        dormqr_("L", "N", &M, &K, &K, st->d_a_base, &M, st->d_tau_base, q_col,
                &M, wrk, &lw, &info);
        free(wrk);
    } else if (bkind == QR_BASE_GEQRT_NEW) {
        __LAPACK_int nb = st->d_nb_qrt;
        double *wrk = (double *)malloc((size_t)nb * k * sizeof(double));
        if (wrk == NULL) {
            free(q_col);
            return INFINITY;
        }
        dgemqrt_("L", "N", &M, &K, &K, &nb, st->d_a_base, &M, st->d_t_qrt, &nb,
                 q_col, &M, wrk, &info);
        free(wrk);
    } else if (bkind == QR_BASE_GEQR_NEW) {
        __LAPACK_int lw = -1;
        double wq = 0.0;
        dgemqr_("L", "N", &M, &K, &K, st->d_a_base, &M, st->d_t_qr,
                &st->d_tsize_qr, q_col, &M, &wq, &lw, &info);
        if (info != 0) {
            free(q_col);
            return INFINITY;
        }
        lw = (__LAPACK_int)wq;
        if (lw < 1) {
            lw = 1;
        }
        double *wrk = (double *)malloc((size_t)lw * sizeof(double));
        if (wrk == NULL) {
            free(q_col);
            return INFINITY;
        }
        dgemqr_("L", "N", &M, &K, &K, st->d_a_base, &M, st->d_t_qr,
                &st->d_tsize_qr, q_col, &M, wrk, &lw, &info);
        free(wrk);
    } else {
        free(q_col);
        return INFINITY;
    }
    if (info != 0) {
        free(q_col);
        return INFINITY;
    }

    double *q_d = (double *)malloc(m * k * sizeof(double));
    double *r_d = (double *)calloc(k * n, sizeof(double));
    if (q_d == NULL || r_d == NULL) {
        free(r_d);
        free(q_d);
        free(q_col);
        return INFINITY;
    }
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < k; j++) {
            q_d[i * k + j] = q_col[j * m + i];
        }
    }
    free(q_col);
    for (size_t i = 0u; i < k; i++) {
        for (size_t j = i; j < n; j++) {
            r_d[i * n + j] = st->d_a_base[j * m + i];
        }
    }
    double res = check_qr_factors_d(m, n, k, q_d, r_d, st->d_a_orig, NULL,
                                    ldexp(1.0, -52), recon_out, orth_out);
    free(r_d);
    free(q_d);
    return res;
}

static double verify_geqrf_base_f32(vs_qr_state *st, qr_base_kind bkind,
                                    int corrupt, double *recon_out,
                                    double *orth_out)
{
    const size_t m = st->m, n = st->n, k = st->k;
    if (corrupt) {
        st->f_a_base[0] = NAN;
    }
    float *q_col = (float *)calloc(m * k, sizeof(float));
    if (q_col == NULL) {
        return INFINITY;
    }
    for (size_t i = 0u; i < k; i++) {
        q_col[i * m + i] = 1.0f;
    }
    __LAPACK_int M = (__LAPACK_int)m;
    __LAPACK_int K = (__LAPACK_int)k;
    __LAPACK_int info = 0;
    if (bkind == QR_BASE_GEQRF_NEW || bkind == QR_BASE_GEQRF_LEG) {
        __LAPACK_int lw = -1;
        float wq = 0.0f;
        sormqr_("L", "N", &M, &K, &K, st->f_a_base, &M, st->f_tau_base, q_col,
                &M, &wq, &lw, &info);
        if (info != 0) {
            free(q_col);
            return INFINITY;
        }
        lw = (__LAPACK_int)wq;
        if (lw < K) {
            lw = K;
        }
        float *wrk = (float *)malloc((size_t)lw * sizeof(float));
        if (wrk == NULL) {
            free(q_col);
            return INFINITY;
        }
        sormqr_("L", "N", &M, &K, &K, st->f_a_base, &M, st->f_tau_base, q_col,
                &M, wrk, &lw, &info);
        free(wrk);
    } else if (bkind == QR_BASE_GEQRT_NEW) {
        __LAPACK_int nb = st->f_nb_qrt;
        float *wrk = (float *)malloc((size_t)nb * k * sizeof(float));
        if (wrk == NULL) {
            free(q_col);
            return INFINITY;
        }
        sgemqrt_("L", "N", &M, &K, &K, &nb, st->f_a_base, &M, st->f_t_qrt, &nb,
                 q_col, &M, wrk, &info);
        free(wrk);
    } else if (bkind == QR_BASE_GEQR_NEW) {
        __LAPACK_int lw = -1;
        float wq = 0.0f;
        sgemqr_("L", "N", &M, &K, &K, st->f_a_base, &M, st->f_t_qr,
                &st->f_tsize_qr, q_col, &M, &wq, &lw, &info);
        if (info != 0) {
            free(q_col);
            return INFINITY;
        }
        lw = (__LAPACK_int)wq;
        if (lw < 1) {
            lw = 1;
        }
        float *wrk = (float *)malloc((size_t)lw * sizeof(float));
        if (wrk == NULL) {
            free(q_col);
            return INFINITY;
        }
        sgemqr_("L", "N", &M, &K, &K, st->f_a_base, &M, st->f_t_qr,
                &st->f_tsize_qr, q_col, &M, wrk, &lw, &info);
        free(wrk);
    } else {
        free(q_col);
        return INFINITY;
    }
    if (info != 0) {
        free(q_col);
        return INFINITY;
    }

    double *q_d = (double *)malloc(m * k * sizeof(double));
    double *r_d = (double *)calloc(k * n, sizeof(double));
    if (q_d == NULL || r_d == NULL) {
        free(r_d);
        free(q_d);
        free(q_col);
        return INFINITY;
    }
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < k; j++) {
            q_d[i * k + j] = (double)q_col[j * m + i];
        }
    }
    free(q_col);
    for (size_t i = 0u; i < k; i++) {
        for (size_t j = i; j < n; j++) {
            r_d[i * n + j] = (double)st->f_a_base[j * m + i];
        }
    }
    double res = check_qr_factors_d(m, n, k, q_d, r_d, NULL,
                                    (const float *)st->f_a_src.contents,
                                    ldexp(1.0, -23), recon_out, orth_out);
    free(r_d);
    free(q_d);
    return res;
}

static double verify_tsqr_r_d(const vs_qr_state *st, const double *r_d,
                              double eps)
{
    const size_t n = st->n;
    const size_t maxd = st->m > n ? st->m : n;
    for (size_t i = 0u; i < n * n; i++) {
        if (!isfinite(r_d[i])) {
            return INFINITY;
        }
    }
    double *rtr = (double *)calloc(n * n, sizeof(double));
    if (rtr == NULL) {
        return INFINITY;
    }
    cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, (int)n, (int)n, 1.0, r_d,
                (int)n, 0.0, rtr, (int)n);
    double diff_sq = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double dd = rtr[i * n + i] - st->d_ata[i * n + i];
        if (!isfinite(dd)) {
            free(rtr);
            return INFINITY;
        }
        diff_sq += dd * dd;
        for (size_t j = i + 1u; j < n; j++) {
            double d = rtr[i * n + j] - st->d_ata[i * n + j];
            if (!isfinite(d)) {
                free(rtr);
                return INFINITY;
            }
            diff_sq += 2.0 * d * d;
        }
    }
    free(rtr);
    return sqrt(diff_sq) / (st->a_frob_sq * eps * (double)maxd);
}

static double verify_tsqr_ours_f64(vs_qr_state *st, int corrupt)
{
    const size_t n = st->n;
    if (corrupt) {
        st->d_r_ours[0] = NAN;
    }
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < i; j++) {
            if (st->d_r_ours[i * n + j] != 0.0) {
                return INFINITY;
            }
        }
    }
    return verify_tsqr_r_d(st, st->d_r_ours, ldexp(1.0, -52));
}

static double verify_tsqr_base_f64(vs_qr_state *st, int corrupt)
{
    const size_t m = st->m, n = st->n;
    if (corrupt) {
        st->d_a_base[0] = NAN;
    }
    double *r_d = (double *)calloc(n * n, sizeof(double));
    if (r_d == NULL) {
        return INFINITY;
    }
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = i; j < n; j++) {
            r_d[i * n + j] = st->d_a_base[j * m + i];
        }
    }
    double res = verify_tsqr_r_d(st, r_d, ldexp(1.0, -52));
    free(r_d);
    return res;
}

static double verify_tsqr_ours_f32(vs_qr_state *st, int corrupt)
{
    const size_t n = st->n;
    float *r_f = (float *)st->f_r_ours.contents;
    if (corrupt) {
        r_f[0] = NAN;
    }
    double *r_d = (double *)calloc(n * n, sizeof(double));
    if (r_d == NULL) {
        return INFINITY;
    }
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < i; j++) {
            if (r_f[i * n + j] != 0.0f) {
                free(r_d);
                return INFINITY;
            }
        }
        for (size_t j = i; j < n; j++) {
            r_d[i * n + j] = (double)r_f[i * n + j];
        }
    }
    double res = verify_tsqr_r_d(st, r_d, ldexp(1.0, -23));
    free(r_d);
    return res;
}

static double verify_tsqr_base_f32(vs_qr_state *st, int corrupt)
{
    const size_t m = st->m, n = st->n;
    if (corrupt) {
        st->f_a_base[0] = NAN;
    }
    double *r_d = (double *)calloc(n * n, sizeof(double));
    if (r_d == NULL) {
        return INFINITY;
    }
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = i; j < n; j++) {
            r_d[i * n + j] = (double)st->f_a_base[j * m + i];
        }
    }
    double res = verify_tsqr_r_d(st, r_d, ldexp(1.0, -23));
    free(r_d);
    return res;
}

static double verify_gels_f64(const vs_qr_state *st, const double *x_row,
                              int is_col_major, size_t ldx)
{
    const size_t m = st->m, n = st->n, nrhs = st->nrhs;
    double *x_d = (double *)malloc(n * nrhs * sizeof(double));
    double *res_m = (double *)malloc(m * nrhs * sizeof(double));
    double *grad = (double *)malloc(n * nrhs * sizeof(double));
    if (x_d == NULL || res_m == NULL || grad == NULL) {
        free(grad);
        free(res_m);
        free(x_d);
        return INFINITY;
    }
    double x_sq = 0.0;
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < nrhs; j++) {
            double v = is_col_major ? x_row[j * ldx + i] : x_row[i * ldx + j];
            if (!isfinite(v)) {
                free(grad);
                free(res_m);
                free(x_d);
                return INFINITY;
            }
            x_d[i * nrhs + j] = v;
            x_sq += v * v;
        }
    }
    memcpy(res_m, st->d_b_orig, m * nrhs * sizeof(double));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)nrhs,
                (int)n, -1.0, st->d_a_orig, (int)n, x_d, (int)nrhs, 1.0, res_m,
                (int)nrhs);

    double a_sq = 0.0, b_sq = 0.0, r_sq = 0.0;
    for (size_t i = 0u; i < m * n; i++) {
        a_sq += st->d_a_orig[i] * st->d_a_orig[i];
    }
    for (size_t i = 0u; i < m * nrhs; i++) {
        b_sq += st->d_b_orig[i] * st->d_b_orig[i];
        r_sq += res_m[i] * res_m[i];
    }
    const double a_norm = sqrt(a_sq);
    const double b_norm = sqrt(b_sq);
    const double r_norm = sqrt(r_sq);
    const double x_norm = sqrt(x_sq);
    const double eps = ldexp(1.0, -52);
    const double maxd = (double)(m > n ? m : n);

    double out = INFINITY;
    if (m > n && r_norm > 1e-6 * b_norm) {
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)nrhs,
                    (int)m, 1.0, st->d_a_orig, (int)n, res_m, (int)nrhs, 0.0,
                    grad, (int)nrhs);
        double g_sq = 0.0;
        for (size_t i = 0u; i < n * nrhs; i++) {
            g_sq += grad[i] * grad[i];
        }
        out = sqrt(g_sq) / (a_norm * r_norm * eps * maxd);
    } else {
        const double denom = (a_norm * x_norm + b_norm) * eps * maxd;
        out = (denom > 0.0) ? (r_norm / denom) : INFINITY;
    }
    free(grad);
    free(res_m);
    free(x_d);
    return out;
}

// ---------------------------------------------------------------------------
// Symmetric Input Restoration & Single-Call Dispatch
// ---------------------------------------------------------------------------

static void restore_input(vs_qr_state *st, int side)
{
    switch (st->kind) {
    case QR_CASE_CPU_GEQRF_F64:
        if (side == VS_OURS) {
            memcpy(st->d_a_ours, st->d_a_orig, st->m * st->n * sizeof(double));
        } else {
            memcpy(st->d_a_base, st->d_a_col_orig,
                   st->m * st->n * sizeof(double));
        }
        break;
    case QR_CASE_CPU_TSQR_F64:
        if (side == VS_BASE) {
            memcpy(st->d_a_base, st->d_a_col_orig,
                   st->m * st->n * sizeof(double));
        }
        break;
    case QR_CASE_CPU_GELS_F64:
        if (side == VS_OURS) {
            memcpy(st->d_a_ours, st->d_a_orig, st->m * st->n * sizeof(double));
            memcpy(st->d_b_ours, st->d_b_orig,
                   st->m * st->nrhs * sizeof(double));
        } else {
            memcpy(st->d_a_base, st->d_a_col_orig,
                   st->m * st->n * sizeof(double));
            memcpy(st->d_b_base, st->d_b_col_orig,
                   st->m * st->nrhs * sizeof(double));
        }
        break;
    case QR_CASE_GPU_GEQRF_F32:
    case QR_CASE_HETERO_F32:
        if (side == VS_OURS) {
            memcpy(st->f_a_ours.contents, st->f_a_src.contents,
                   st->m * st->n * sizeof(float));
        } else {
            memcpy(st->f_a_base, st->f_a_col_orig,
                   st->m * st->n * sizeof(float));
        }
        break;
    case QR_CASE_GPU_TSQR_F32:
        if (side == VS_BASE) {
            memcpy(st->f_a_base, st->f_a_col_orig,
                   st->m * st->n * sizeof(float));
        }
        break;
    }
}

static bm_status run_ours_once(vs_qr_state *st)
{
    switch (st->kind) {
    case QR_CASE_CPU_GEQRF_F64:
        return bm_cpu_qr_dgeqrf((uint32_t)st->m, (uint32_t)st->n, st->d_a_ours,
                                (uint32_t)st->n, st->d_tau_ours, 0u);
    case QR_CASE_CPU_TSQR_F64:
        return bm_cpu_qr_tsqr_f64((uint32_t)st->m, (uint32_t)st->n,
                                  st->d_a_orig, (uint32_t)st->n, st->d_r_ours,
                                  (uint32_t)st->n, 0u);
    case QR_CASE_CPU_GELS_F64:
        return bm_cpu_qr_dgels((uint32_t)st->m, (uint32_t)st->n,
                               (uint32_t)st->nrhs, st->d_a_ours,
                               (uint32_t)st->n, st->d_b_ours,
                               (uint32_t)st->nrhs, 0u);
    case QR_CASE_GPU_GEQRF_F32:
    case QR_CASE_HETERO_F32:
        return bm_gpu_qr_sgeqrf(st->eng, (uint32_t)st->m, (uint32_t)st->n,
                                (__bridge void *)st->f_a_ours, (uint32_t)st->n,
                                (__bridge void *)st->f_tau_ours, NULL);
    case QR_CASE_GPU_TSQR_F32:
        return bm_gpu_qr_tsqr_f32(st->eng, (uint32_t)st->m, (uint32_t)st->n,
                                  (__bridge void *)st->f_a_src, (uint32_t)st->n,
                                  (__bridge void *)st->f_r_ours,
                                  (uint32_t)st->n, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_once(vs_qr_state *st, qr_base_kind bkind)
{
    const int is_f64 = (st->kind == QR_CASE_CPU_GEQRF_F64 ||
                        st->kind == QR_CASE_CPU_TSQR_F64 ||
                        st->kind == QR_CASE_CPU_GELS_F64);
    __LAPACK_int M = (__LAPACK_int)st->m;
    __LAPACK_int N = (__LAPACK_int)st->n;
    __LAPACK_int NRHS = (__LAPACK_int)st->nrhs;
    __LAPACK_int info = 0;

    if (is_f64) {
        switch (bkind) {
        case QR_BASE_GEQRF_NEW:
            dgeqrf_(&M, &N, st->d_a_base, &M, st->d_tau_base, st->d_work_rf,
                    &st->d_lwork_rf, &info);
            return info == 0 ? BM_OK : BM_ERR_RANGE;
        case QR_BASE_GEQRT_NEW:
            dgeqrt_(&M, &N, &st->d_nb_qrt, st->d_a_base, &M, st->d_t_qrt,
                    &st->d_nb_qrt, st->d_work_qrt, &info);
            return info == 0 ? BM_OK : BM_ERR_RANGE;
        case QR_BASE_GEQR_NEW:
            if (!st->has_dgeqr) {
                return BM_ERR_UNSUPPORTED;
            }
            dgeqr_(&M, &N, st->d_a_base, &M, st->d_t_qr, &st->d_tsize_qr,
                   st->d_work_qr, &st->d_lwork_qr, &info);
            return info == 0 ? BM_OK : BM_ERR_RANGE;
        case QR_BASE_LATSQR_NEW:
            if (!st->has_dlatsqr) {
                return BM_ERR_UNSUPPORTED;
            }
            dlatsqr_(&M, &N, &st->d_mb_latsqr, &st->d_nb_latsqr, st->d_a_base,
                     &M, st->d_t_latsqr, &st->d_nb_latsqr, st->d_work_latsqr,
                     &st->d_lwork_latsqr, &info);
            return info == 0 ? BM_OK : BM_ERR_RANGE;
        case QR_BASE_GEQRF_LEG: {
            if (st->leg_dgeqrf == NULL) {
                return BM_ERR_UNSUPPORTED;
            }
            int mi = (int)st->m, ni = (int)st->n, ld = (int)st->m;
            int lw = st->d_lwork_rf_leg, inf = 0;
            st->leg_dgeqrf(&mi, &ni, st->d_a_base, &ld, st->d_tau_base,
                           st->d_work_rf, &lw, &inf);
            return inf == 0 ? BM_OK : BM_ERR_RANGE;
        }
        case QR_BASE_GELS_NEW:
            dgels_("N", &M, &N, &NRHS, st->d_a_base, &M, st->d_b_base, &M,
                   st->d_work_gels, &st->d_lwork_gels, &info);
            return info == 0 ? BM_OK : BM_ERR_RANGE;
        case QR_BASE_GELS_LEG: {
            if (st->leg_dgels == NULL) {
                return BM_ERR_UNSUPPORTED;
            }
            char tr = 'N';
            int mi = (int)st->m, ni = (int)st->n, rhi = (int)st->nrhs;
            int ld = (int)st->m, lw = st->d_lwork_gels_leg, inf = 0;
            st->leg_dgels(&tr, &mi, &ni, &rhi, st->d_a_base, &ld, st->d_b_base,
                          &ld, st->d_work_gels, &lw, &inf);
            return inf == 0 ? BM_OK : BM_ERR_RANGE;
        }
        }
    } else {
        switch (bkind) {
        case QR_BASE_GEQRF_NEW:
            sgeqrf_(&M, &N, st->f_a_base, &M, st->f_tau_base, st->f_work_rf,
                    &st->f_lwork_rf, &info);
            return info == 0 ? BM_OK : BM_ERR_RANGE;
        case QR_BASE_GEQRT_NEW:
            sgeqrt_(&M, &N, &st->f_nb_qrt, st->f_a_base, &M, st->f_t_qrt,
                    &st->f_nb_qrt, st->f_work_qrt, &info);
            return info == 0 ? BM_OK : BM_ERR_RANGE;
        case QR_BASE_GEQR_NEW:
            if (!st->has_sgeqr) {
                return BM_ERR_UNSUPPORTED;
            }
            sgeqr_(&M, &N, st->f_a_base, &M, st->f_t_qr, &st->f_tsize_qr,
                   st->f_work_qr, &st->f_lwork_qr, &info);
            return info == 0 ? BM_OK : BM_ERR_RANGE;
        case QR_BASE_LATSQR_NEW:
            if (!st->has_slatsqr) {
                return BM_ERR_UNSUPPORTED;
            }
            slatsqr_(&M, &N, &st->f_mb_latsqr, &st->f_nb_latsqr, st->f_a_base,
                     &M, st->f_t_latsqr, &st->f_nb_latsqr, st->f_work_latsqr,
                     &st->f_lwork_latsqr, &info);
            return info == 0 ? BM_OK : BM_ERR_RANGE;
        case QR_BASE_GEQRF_LEG: {
            if (st->leg_sgeqrf == NULL) {
                return BM_ERR_UNSUPPORTED;
            }
            int mi = (int)st->m, ni = (int)st->n, ld = (int)st->m;
            int lw = st->f_lwork_rf_leg, inf = 0;
            st->leg_sgeqrf(&mi, &ni, st->f_a_base, &ld, st->f_tau_base,
                           st->f_work_rf, &lw, &inf);
            return inf == 0 ? BM_OK : BM_ERR_RANGE;
        }
        case QR_BASE_GELS_NEW:
        case QR_BASE_GELS_LEG:
            return BM_ERR_UNSUPPORTED;
        }
    }
    return BM_ERR_ARG;
}

static double verify_side(vs_qr_state *st, int side, qr_base_kind bkind,
                          int corrupt, double *limit_out, char *msg,
                          size_t msg_sz)
{
    double recon = INFINITY, orth = INFINITY, val = INFINITY;
    switch (st->kind) {
    case QR_CASE_CPU_GEQRF_F64:
        *limit_out = 10.0;
        val = (side == VS_OURS)
                  ? verify_geqrf_ours_f64(st, corrupt, &recon, &orth)
                  : verify_geqrf_base_f64(st, bkind, corrupt, &recon, &orth);
        snprintf(msg, msg_sz, "recon=%.2g orth=%.2g (limit 10)", recon, orth);
        return val;
    case QR_CASE_CPU_TSQR_F64:
        *limit_out = 20.0;
        val = (side == VS_OURS) ? verify_tsqr_ours_f64(st, corrupt)
                                : verify_tsqr_base_f64(st, corrupt);
        snprintf(msg, msg_sz, "gram=%.3g (limit 20)", val);
        return val;
    case QR_CASE_CPU_GELS_F64:
        *limit_out = 20.0;
        if (side == VS_OURS) {
            if (corrupt) {
                st->d_b_ours[0] = NAN;
            }
            val = verify_gels_f64(st, st->d_b_ours, 0, st->nrhs);
        } else {
            if (corrupt) {
                st->d_b_base[0] = NAN;
            }
            val = verify_gels_f64(st, st->d_b_base, 1, st->m);
        }
        snprintf(msg, msg_sz, "normal=%.3g (limit 20)", val);
        return val;
    case QR_CASE_GPU_GEQRF_F32:
    case QR_CASE_HETERO_F32:
        *limit_out = 10.0;
        val = (side == VS_OURS)
                  ? verify_geqrf_ours_f32(st, corrupt, &recon, &orth)
                  : verify_geqrf_base_f32(st, bkind, corrupt, &recon, &orth);
        snprintf(msg, msg_sz, "recon=%.2g orth=%.2g (limit 10)", recon, orth);
        return val;
    case QR_CASE_GPU_TSQR_F32:
        *limit_out = 20.0;
        val = (side == VS_OURS) ? verify_tsqr_ours_f32(st, corrupt)
                                : verify_tsqr_base_f32(st, corrupt);
        snprintf(msg, msg_sz, "gram=%.3g (limit 20)", val);
        return val;
    }
    *limit_out = 10.0;
    return INFINITY;
}

static bm_status vs_qr_sample(void *vstate, int side, uint32_t calls,
                              uint64_t *ns)
{
    vs_qr_state *st = (vs_qr_state *)vstate;
    uint64_t total = 0ull;
    for (uint32_t c = 0u; c < calls; c++) {
        restore_input(st, side);
        const uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = (side == VS_OURS) ? run_ours_once(st)
                                         : run_base_once(st, st->base_kind);
        const uint64_t dt = bm_cpu_now_ns() - t0;
        if (rc != BM_OK) {
            return rc;
        }
        total += dt;
    }
    *ns = total;
    return BM_OK;
}

static void vs_qr_release(void *vstate)
{
    if (vstate == NULL) {
        return;
    }
    vs_qr_state *st = (vs_qr_state *)vstate;
    @autoreleasepool {
        bm_gpu_qr_free(st->eng);
        free(st->d_a_orig);
        free(st->d_a_col_orig);
        free(st->d_a_ours);
        free(st->d_a_base);
        free(st->d_tau_ours);
        free(st->d_tau_base);
        free(st->d_r_ours);
        free(st->d_b_orig);
        free(st->d_b_col_orig);
        free(st->d_b_ours);
        free(st->d_b_base);
        free(st->d_work_rf);
        free(st->d_t_qrt);
        free(st->d_work_qrt);
        free(st->d_t_qr);
        free(st->d_work_qr);
        free(st->d_t_latsqr);
        free(st->d_work_latsqr);
        free(st->d_work_gels);
        free(st->d_ata);
        free(st->f_a_col_orig);
        free(st->f_a_base);
        free(st->f_tau_base);
        free(st->f_work_rf);
        free(st->f_t_qrt);
        free(st->f_work_qrt);
        free(st->f_t_qr);
        free(st->f_work_qr);
        free(st->f_t_latsqr);
        free(st->f_work_latsqr);
        st->f_a_src = nil;
        st->f_a_ours = nil;
        st->f_tau_ours = nil;
        st->f_r_ours = nil;
        st->queue = nil;
        st->dev = nil;
        free(st);
    }
}

static int qr_cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint64_t trial_qr_base(vs_qr_state *st, qr_base_kind bkind, int *ok_out)
{
    *ok_out = 0;
    restore_input(st, VS_BASE);
    if (run_base_once(st, bkind) != BM_OK) {
        return UINT64_MAX;
    }
    double lim = 10.0;
    char tmp[160];
    double res = verify_side(st, VS_BASE, bkind, 0, &lim, tmp, sizeof tmp);
    if (!isfinite(res) || res > lim) {
        return UINT64_MAX;
    }
    *ok_out = 1;

    uint64_t times[5];
    const size_t maxd = st->m > st->n ? st->m : st->n;
    const int ntrials = (maxd >= 2048u && st->n >= 1024u) ? 3 : 5;
    for (int t = 0; t < ntrials; t++) {
        restore_input(st, VS_BASE);
        const uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_base_once(st, bkind);
        const uint64_t dt = bm_cpu_now_ns() - t0;
        if (rc != BM_OK) {
            *ok_out = 0;
            return UINT64_MAX;
        }
        times[t] = dt;
    }
    qsort(times, (size_t)ntrials, sizeof times[0], qr_cmp_u64);
    return times[ntrials / 2];
}

// ---------------------------------------------------------------------------
// Accelerate Workspace Allocation Helpers
// ---------------------------------------------------------------------------

static int alloc_f64_qr_workspaces(vs_qr_state *st)
{
    __LAPACK_int M = (__LAPACK_int)st->m;
    __LAPACK_int N = (__LAPACK_int)st->n;
    __LAPACK_int info = 0;

    // dgeqrf_ ($NEWLAPACK and legacy)
    __LAPACK_int lw = -1;
    double wq = 0.0;
    dgeqrf_(&M, &N, NULL, &M, NULL, &wq, &lw, &info);
    size_t lwork_rf = (info == 0 && wq > 1.0) ? (size_t)wq : st->n * 64u;
    st->d_lwork_rf = (__LAPACK_int)lwork_rf;

    size_t lwork_rf_leg = lwork_rf;
    if (st->leg_dgeqrf != NULL) {
        int mi = (int)st->m, ni = (int)st->n, ld = (int)st->m, lwi = -1,
            inf = 0;
        double wql = 0.0;
        st->leg_dgeqrf(&mi, &ni, NULL, &ld, NULL, &wql, &lwi, &inf);
        if (inf == 0 && wql > 1.0) {
            lwork_rf_leg = (size_t)wql;
        }
    }
    st->d_lwork_rf_leg = (int)lwork_rf_leg;
    size_t max_rf = lwork_rf > lwork_rf_leg ? lwork_rf : lwork_rf_leg;
    if (max_rf < st->n) {
        max_rf = st->n;
    }
    st->d_work_rf = (double *)malloc(max_rf * sizeof(double));
    if (st->d_work_rf == NULL) {
        return 0;
    }

    // dgeqrt_ ($NEWLAPACK)
    size_t nb = st->k < 128u ? st->k : 128u;
    if (nb < 1u) {
        nb = 1u;
    }
    st->d_nb_qrt = (__LAPACK_int)nb;
    st->d_t_qrt = (double *)malloc(nb * st->k * sizeof(double));
    size_t max_nk = st->n > st->k ? st->n : st->k;
    st->d_work_qrt = (double *)malloc(nb * max_nk * sizeof(double));
    if (st->d_t_qrt == NULL || st->d_work_qrt == NULL) {
        return 0;
    }

    // dgeqr_ ($NEWLAPACK generic QR)
    __LAPACK_int tsz = -1;
    lw = -1;
    double tq[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    wq = 0.0;
    info = 0;
    dgeqr_(&M, &N, NULL, &M, tq, &tsz, &wq, &lw, &info);
    if (info == 0 && tq[0] >= 5.0 && wq >= 1.0) {
        st->d_tsize_qr = (__LAPACK_int)tq[0];
        st->d_lwork_qr = (__LAPACK_int)wq;
        st->d_t_qr = (double *)malloc((size_t)st->d_tsize_qr * sizeof(double));
        st->d_work_qr =
            (double *)malloc((size_t)st->d_lwork_qr * sizeof(double));
        if (st->d_t_qr != NULL && st->d_work_qr != NULL) {
            st->has_dgeqr = 1;
        }
    }

    // dlatsqr_ ($NEWLAPACK tall-skinny)
    if (st->kind == QR_CASE_CPU_TSQR_F64 && st->m >= st->n) {
        size_t mb = st->n < 8192u ? 8192u : (st->n * 2u);
        if (mb <= st->n) {
            mb = st->n + 64u;
        }
        size_t nb_ts = st->n < 32u ? st->n : 32u;
        st->d_mb_latsqr = (__LAPACK_int)mb;
        st->d_nb_latsqr = (__LAPACK_int)nb_ts;
        size_t nblks = 1u;
        if (st->m > mb) {
            nblks = (st->m - st->n - 1u) / (mb - st->n) + 1u;
        }
        lw = -1;
        wq = 0.0;
        info = 0;
        dlatsqr_(&M, &N, &st->d_mb_latsqr, &st->d_nb_latsqr, NULL, &M, NULL,
                 &st->d_nb_latsqr, &wq, &lw, &info);
        if (info == 0 && wq >= 1.0) {
            size_t lwl = (size_t)wq;
            if (lwl < nb_ts * st->n) {
                lwl = nb_ts * st->n;
            }
            st->d_lwork_latsqr = (__LAPACK_int)lwl;
            st->d_t_latsqr =
                (double *)malloc(nb_ts * st->n * (nblks + 2u) * sizeof(double));
            st->d_work_latsqr = (double *)malloc(lwl * sizeof(double));
            if (st->d_t_latsqr != NULL && st->d_work_latsqr != NULL) {
                st->has_dlatsqr = 1;
            }
        }
    }
    return 1;
}

static int alloc_f32_qr_workspaces(vs_qr_state *st)
{
    __LAPACK_int M = (__LAPACK_int)st->m;
    __LAPACK_int N = (__LAPACK_int)st->n;
    __LAPACK_int info = 0;

    // sgeqrf_ ($NEWLAPACK and legacy)
    __LAPACK_int lw = -1;
    float wq = 0.0f;
    sgeqrf_(&M, &N, NULL, &M, NULL, &wq, &lw, &info);
    size_t lwork_rf = (info == 0 && wq > 1.0f) ? (size_t)wq : st->n * 64u;
    st->f_lwork_rf = (__LAPACK_int)lwork_rf;

    size_t lwork_rf_leg = lwork_rf;
    if (st->leg_sgeqrf != NULL) {
        int mi = (int)st->m, ni = (int)st->n, ld = (int)st->m, lwi = -1,
            inf = 0;
        float wql = 0.0f;
        st->leg_sgeqrf(&mi, &ni, NULL, &ld, NULL, &wql, &lwi, &inf);
        if (inf == 0 && wql > 1.0f) {
            lwork_rf_leg = (size_t)wql;
        }
    }
    st->f_lwork_rf_leg = (int)lwork_rf_leg;
    size_t max_rf = lwork_rf > lwork_rf_leg ? lwork_rf : lwork_rf_leg;
    if (max_rf < st->n) {
        max_rf = st->n;
    }
    st->f_work_rf = (float *)malloc(max_rf * sizeof(float));
    if (st->f_work_rf == NULL) {
        return 0;
    }

    // sgeqrt_ ($NEWLAPACK)
    size_t nb = st->k < 128u ? st->k : 128u;
    if (nb < 1u) {
        nb = 1u;
    }
    st->f_nb_qrt = (__LAPACK_int)nb;
    st->f_t_qrt = (float *)malloc(nb * st->k * sizeof(float));
    size_t max_nk = st->n > st->k ? st->n : st->k;
    st->f_work_qrt = (float *)malloc(nb * max_nk * sizeof(float));
    if (st->f_t_qrt == NULL || st->f_work_qrt == NULL) {
        return 0;
    }

    // sgeqr_ ($NEWLAPACK generic QR)
    __LAPACK_int tsz = -1;
    lw = -1;
    float tq[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    wq = 0.0f;
    info = 0;
    sgeqr_(&M, &N, NULL, &M, tq, &tsz, &wq, &lw, &info);
    if (info == 0 && tq[0] >= 5.0f && wq >= 1.0f) {
        st->f_tsize_qr = (__LAPACK_int)tq[0];
        st->f_lwork_qr = (__LAPACK_int)wq;
        st->f_t_qr = (float *)malloc((size_t)st->f_tsize_qr * sizeof(float));
        st->f_work_qr = (float *)malloc((size_t)st->f_lwork_qr * sizeof(float));
        if (st->f_t_qr != NULL && st->f_work_qr != NULL) {
            st->has_sgeqr = 1;
        }
    }

    // slatsqr_ ($NEWLAPACK tall-skinny)
    if (st->kind == QR_CASE_GPU_TSQR_F32 && st->m >= st->n) {
        size_t mb = st->n < 8192u ? 8192u : (st->n * 2u);
        if (mb <= st->n) {
            mb = st->n + 64u;
        }
        size_t nb_ts = st->n < 32u ? st->n : 32u;
        st->f_mb_latsqr = (__LAPACK_int)mb;
        st->f_nb_latsqr = (__LAPACK_int)nb_ts;
        size_t nblks = 1u;
        if (st->m > mb) {
            nblks = (st->m - st->n - 1u) / (mb - st->n) + 1u;
        }
        lw = -1;
        wq = 0.0f;
        info = 0;
        slatsqr_(&M, &N, &st->f_mb_latsqr, &st->f_nb_latsqr, NULL, &M, NULL,
                 &st->f_nb_latsqr, &wq, &lw, &info);
        if (info == 0 && wq >= 1.0f) {
            size_t lwl = (size_t)wq;
            if (lwl < nb_ts * st->n) {
                lwl = nb_ts * st->n;
            }
            st->f_lwork_latsqr = (__LAPACK_int)lwl;
            st->f_t_latsqr =
                (float *)malloc(nb_ts * st->n * (nblks + 2u) * sizeof(float));
            st->f_work_latsqr = (float *)malloc(lwl * sizeof(float));
            if (st->f_t_latsqr != NULL && st->f_work_latsqr != NULL) {
                st->has_slatsqr = 1;
            }
        }
    }
    return 1;
}

static int alloc_f64_gels_workspaces(vs_qr_state *st)
{
    __LAPACK_int M = (__LAPACK_int)st->m;
    __LAPACK_int N = (__LAPACK_int)st->n;
    __LAPACK_int NRHS = (__LAPACK_int)st->nrhs;
    __LAPACK_int lw = -1, info = 0;
    double wq = 0.0;
    dgels_("N", &M, &N, &NRHS, NULL, &M, NULL, &M, &wq, &lw, &info);
    size_t lwork_new = (info == 0 && wq > 1.0) ? (size_t)wq : st->n * 64u;
    st->d_lwork_gels = (__LAPACK_int)lwork_new;

    size_t lwork_leg = lwork_new;
    if (st->leg_dgels != NULL) {
        char tr = 'N';
        int mi = (int)st->m, ni = (int)st->n, rhi = (int)st->nrhs,
            ld = (int)st->m, lwi = -1, inf = 0;
        double wql = 0.0;
        st->leg_dgels(&tr, &mi, &ni, &rhi, NULL, &ld, NULL, &ld, &wql, &lwi,
                      &inf);
        if (inf == 0 && wql > 1.0) {
            lwork_leg = (size_t)wql;
        }
    }
    st->d_lwork_gels_leg = (int)lwork_leg;
    size_t max_w = lwork_new > lwork_leg ? lwork_new : lwork_leg;
    st->d_work_gels = (double *)malloc(max_w * sizeof(double));
    return st->d_work_gels != NULL;
}

// ---------------------------------------------------------------------------
// Public Case Prepare Entry Point
// ---------------------------------------------------------------------------

bm_status vs_qr_prepare(const vs_request *request, vs_pair *pair, char *message,
                        size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    qr_case_kind kind;
    int need_3d = 0;
    int require_tall = 0;
    if (strcmp(request->name, "cpu.geqrf.f64") == 0) {
        kind = QR_CASE_CPU_GEQRF_F64;
    } else if (strcmp(request->name, "cpu.tsqr.f64") == 0) {
        kind = QR_CASE_CPU_TSQR_F64;
        require_tall = 1;
    } else if (strcmp(request->name, "cpu.gels.f64") == 0) {
        kind = QR_CASE_CPU_GELS_F64;
        need_3d = 1;
        require_tall = 1;
    } else if (strcmp(request->name, "gpu.geqrf.f32") == 0) {
        kind = QR_CASE_GPU_GEQRF_F32;
    } else if (strcmp(request->name, "gpu.tsqr.f32") == 0) {
        kind = QR_CASE_GPU_TSQR_F32;
        require_tall = 1;
    } else if (strcmp(request->name, "qr.hetero.f32") == 0) {
        kind = QR_CASE_HETERO_F32;
    } else {
        snprintf(message, message_size, "unknown QR case %s", request->name);
        return BM_ERR_ARG;
    }

    size_t m = 0u, n = 0u, nrhs = 0u;
    if (need_3d) {
        if (request->dim_count != 3) {
            snprintf(message, message_size, "expected MxNxNRHS for %s",
                     request->name);
            return BM_ERR_ARG;
        }
        m = (size_t)request->dims[0];
        n = (size_t)request->dims[1];
        nrhs = (size_t)request->dims[2];
        if (m == 0u || n == 0u || nrhs == 0u || m < n) {
            snprintf(message, message_size,
                     "invalid GELS dimensions %zux%zux%zu (require m >= n > 0)",
                     m, n, nrhs);
            return BM_ERR_ARG;
        }
    } else {
        if (request->dim_count == 1) {
            m = (size_t)request->dims[0];
            n = m;
        } else if (request->dim_count == 2) {
            m = (size_t)request->dims[0];
            n = (size_t)request->dims[1];
        } else {
            snprintf(message, message_size, "expected MxN for %s",
                     request->name);
            return BM_ERR_ARG;
        }
        if (m == 0u || n == 0u || (require_tall && m < n)) {
            snprintf(message, message_size, "invalid dimensions %zux%zu for %s",
                     m, n, request->name);
            return BM_ERR_ARG;
        }
    }

    @autoreleasepool {
        vs_qr_state *st = (vs_qr_state *)calloc(1u, sizeof *st);
        if (st == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        st->m = m;
        st->n = n;
        st->nrhs = nrhs;
        st->k = m < n ? m : n;
        st->corrupt = request->corrupt;
        st->leg_dgeqrf = (legacy_dgeqrf_fn)dlsym(RTLD_DEFAULT, "dgeqrf_");
        st->leg_sgeqrf = (legacy_sgeqrf_fn)dlsym(RTLD_DEFAULT, "sgeqrf_");
        st->leg_dgels = (legacy_dgels_fn)dlsym(RTLD_DEFAULT, "dgels_");

        const double p = (double)(m > n ? m : n);
        const double q = (double)(m < n ? m : n);
        const double qr_flops = 2.0 * p * q * q - (2.0 / 3.0) * q * q * q;

        const int is_gpu_case = (kind == QR_CASE_GPU_GEQRF_F32 ||
                                 kind == QR_CASE_GPU_TSQR_F32 ||
                                 kind == QR_CASE_HETERO_F32);
        if (is_gpu_case) {
            st->dev = MTLCreateSystemDefaultDevice();
            if (st->dev == nil) {
                vs_qr_release(st);
                snprintf(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
            st->queue = [st->dev newCommandQueue];
            if (st->queue == nil) {
                vs_qr_release(st);
                snprintf(message, message_size,
                         "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
            const bm_qr_mode mode =
                (kind == QR_CASE_HETERO_F32) ? BM_QR_HETERO : BM_QR_GPU;
            bm_status cst = bm_gpu_qr_create((__bridge void *)st->dev,
                                             (__bridge void *)st->queue, mode,
                                             &st->eng, message, message_size);
            if (cst != BM_OK) {
                vs_qr_release(st);
                return cst;
            }
        }

        // Allocate immutable inputs, per-side workspaces, and FLOP/byte model.
        if (kind == QR_CASE_CPU_GEQRF_F64) {
            st->d_a_orig = (double *)malloc(m * n * sizeof(double));
            st->d_a_col_orig = (double *)malloc(m * n * sizeof(double));
            st->d_a_ours = (double *)malloc(m * n * sizeof(double));
            st->d_a_base = (double *)malloc(m * n * sizeof(double));
            st->d_tau_ours = (double *)malloc(st->k * sizeof(double));
            st->d_tau_base = (double *)malloc(st->k * sizeof(double));
            if (!st->d_a_orig || !st->d_a_col_orig || !st->d_a_ours ||
                !st->d_a_base || !st->d_tau_ours || !st->d_tau_base ||
                !alloc_f64_qr_workspaces(st)) {
                vs_qr_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_mat_f64(st->d_a_orig, m, n, 7001ULL + m * 31ULL + n);
            transpose_f64_row_to_col(st->d_a_orig, st->d_a_col_orig, m, n);
            pair->flops = qr_flops;
            pair->bytes = 2.0 * (double)m * (double)n * sizeof(double);
        } else if (kind == QR_CASE_CPU_TSQR_F64) {
            st->d_a_orig = (double *)malloc(m * n * sizeof(double));
            st->d_a_col_orig = (double *)malloc(m * n * sizeof(double));
            st->d_a_base = (double *)malloc(m * n * sizeof(double));
            st->d_tau_base = (double *)malloc(st->k * sizeof(double));
            st->d_r_ours = (double *)malloc(n * n * sizeof(double));
            st->d_ata = (double *)malloc(n * n * sizeof(double));
            if (!st->d_a_orig || !st->d_a_col_orig || !st->d_a_base ||
                !st->d_tau_base || !st->d_r_ours || !st->d_ata ||
                !alloc_f64_qr_workspaces(st)) {
                vs_qr_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_mat_f64(st->d_a_orig, m, n, 7101ULL + m * 17ULL + n);
            transpose_f64_row_to_col(st->d_a_orig, st->d_a_col_orig, m, n);
            if (!precompute_ata_f64(st->d_a_orig, m, n, st->d_ata,
                                    &st->a_frob_sq)) {
                vs_qr_release(st);
                snprintf(message, message_size,
                         "failed to precompute Gram matrix");
                return BM_ERR_RANGE;
            }
            pair->flops = qr_flops;
            pair->bytes = ((double)m * (double)n + (double)n * (double)n) *
                          sizeof(double);
        } else if (kind == QR_CASE_CPU_GELS_F64) {
            st->d_a_orig = (double *)malloc(m * n * sizeof(double));
            st->d_a_col_orig = (double *)malloc(m * n * sizeof(double));
            st->d_a_ours = (double *)malloc(m * n * sizeof(double));
            st->d_a_base = (double *)malloc(m * n * sizeof(double));
            st->d_b_orig = (double *)malloc(m * nrhs * sizeof(double));
            st->d_b_col_orig = (double *)malloc(m * nrhs * sizeof(double));
            st->d_b_ours = (double *)malloc(m * nrhs * sizeof(double));
            st->d_b_base = (double *)malloc(m * nrhs * sizeof(double));
            double *x_true = (double *)malloc(n * nrhs * sizeof(double));
            if (!st->d_a_orig || !st->d_a_col_orig || !st->d_a_ours ||
                !st->d_a_base || !st->d_b_orig || !st->d_b_col_orig ||
                !st->d_b_ours || !st->d_b_base || !x_true ||
                !alloc_f64_gels_workspaces(st)) {
                free(x_true);
                vs_qr_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_mat_f64(st->d_a_orig, m, n, 7201ULL + m * 13ULL + n);
            fill_mat_f64(x_true, n, nrhs, 7251ULL + n * 7ULL + nrhs);
            // Non-zero residual RHS: B = A * X_true + 0.25 * noise.
            uint64_t nst = 7299ULL + m + nrhs;
            for (size_t i = 0u; i < m * nrhs; i++) {
                st->d_b_orig[i] = 0.25 * qr_rand_f64(&nst);
            }
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m,
                        (int)nrhs, (int)n, 1.0, st->d_a_orig, (int)n, x_true,
                        (int)nrhs, 1.0, st->d_b_orig, (int)nrhs);
            free(x_true);
            transpose_f64_row_to_col(st->d_a_orig, st->d_a_col_orig, m, n);
            transpose_f64_row_to_col(st->d_b_orig, st->d_b_col_orig, m, nrhs);
            pair->flops = qr_flops +
                          (4.0 * (double)m * (double)n - (double)n * (double)n) *
                              (double)nrhs;
            pair->bytes = ((double)m * (double)n + 2.0 * (double)m * (double)nrhs +
                           (double)n * (double)nrhs) *
                          sizeof(double);
        } else if (kind == QR_CASE_GPU_GEQRF_F32 ||
                   kind == QR_CASE_HETERO_F32) {
            st->f_a_src = [st->dev newBufferWithLength:m * n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            st->f_a_ours = [st->dev newBufferWithLength:m * n * sizeof(float)
                                                options:MTLResourceStorageModeShared];
            st->f_tau_ours = [st->dev newBufferWithLength:st->k * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
            st->f_a_col_orig = (float *)malloc(m * n * sizeof(float));
            st->f_a_base = (float *)malloc(m * n * sizeof(float));
            st->f_tau_base = (float *)malloc(st->k * sizeof(float));
            if (!st->f_a_src || !st->f_a_ours || !st->f_tau_ours ||
                !st->f_a_col_orig || !st->f_a_base || !st->f_tau_base ||
                !alloc_f32_qr_workspaces(st)) {
                vs_qr_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            float *srcp = (float *)st->f_a_src.contents;
            fill_mat_f32(srcp, m, n,
                         (kind == QR_CASE_HETERO_F32 ? 7501ULL : 7301ULL) +
                             m * 29ULL + n);
            transpose_f32_row_to_col(srcp, st->f_a_col_orig, m, n);
            pair->flops = qr_flops;
            pair->bytes = 2.0 * (double)m * (double)n * sizeof(float);
        } else {
            // QR_CASE_GPU_TSQR_F32
            st->f_a_src = [st->dev newBufferWithLength:m * n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            st->f_r_ours = [st->dev newBufferWithLength:n * n * sizeof(float)
                                                options:MTLResourceStorageModeShared];
            st->f_a_col_orig = (float *)malloc(m * n * sizeof(float));
            st->f_a_base = (float *)malloc(m * n * sizeof(float));
            st->f_tau_base = (float *)malloc(st->k * sizeof(float));
            st->d_ata = (double *)malloc(n * n * sizeof(double));
            if (!st->f_a_src || !st->f_r_ours || !st->f_a_col_orig ||
                !st->f_a_base || !st->f_tau_base || !st->d_ata ||
                !alloc_f32_qr_workspaces(st)) {
                vs_qr_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            float *srcp = (float *)st->f_a_src.contents;
            fill_mat_f32(srcp, m, n, 7401ULL + m * 19ULL + n);
            transpose_f32_row_to_col(srcp, st->f_a_col_orig, m, n);
            if (!precompute_ata_f32(srcp, m, n, st->d_ata, &st->a_frob_sq)) {
                vs_qr_release(st);
                snprintf(message, message_size,
                         "failed to precompute Gram matrix");
                return BM_ERR_RANGE;
            }
            pair->flops = qr_flops;
            pair->bytes = ((double)m * (double)n + (double)n * (double)n) *
                          sizeof(float);
        }

        // Run and verify our implementation once (applying --corrupt ours).
        restore_input(st, VS_OURS);
        bm_status ost = run_ours_once(st);
        double olim = 10.0;
        double ores = INFINITY;
        if (ost == BM_OK) {
            ores = verify_side(st, VS_OURS, QR_BASE_GEQRF_NEW,
                               request->corrupt == VS_OURS, &olim,
                               pair->check[VS_OURS],
                               sizeof pair->check[VS_OURS]);
        } else {
            snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                     "status=%d", (int)ost);
        }
        pair->check_pass[VS_OURS] =
            (ost == BM_OK && isfinite(ores) && ores <= olim);

        // Trial every public passing Apple baseline and pick the fastest.
        typedef struct {
            qr_base_kind kind;
            const char *name;
        } qr_cand;
        qr_cand cands[5];
        int ncands = 0;

        if (kind == QR_CASE_CPU_GEQRF_F64) {
            cands[ncands++] = (qr_cand){QR_BASE_GEQRF_NEW, "dgeqrf$NEWLAPACK"};
            cands[ncands++] = (qr_cand){QR_BASE_GEQRT_NEW, "dgeqrt$NEWLAPACK"};
            if (st->leg_dgeqrf != NULL) {
                cands[ncands++] = (qr_cand){QR_BASE_GEQRF_LEG, "dgeqrf_"};
            }
        } else if (kind == QR_CASE_CPU_TSQR_F64) {
            cands[ncands++] = (qr_cand){QR_BASE_GEQRF_NEW, "dgeqrf$NEWLAPACK"};
            cands[ncands++] = (qr_cand){QR_BASE_GEQRT_NEW, "dgeqrt$NEWLAPACK"};
            if (st->has_dlatsqr) {
                cands[ncands++] =
                    (qr_cand){QR_BASE_LATSQR_NEW, "dlatsqr$NEWLAPACK"};
            }
            if (st->leg_dgeqrf != NULL) {
                cands[ncands++] = (qr_cand){QR_BASE_GEQRF_LEG, "dgeqrf_"};
            }
        } else if (kind == QR_CASE_CPU_GELS_F64) {
            cands[ncands++] = (qr_cand){QR_BASE_GELS_NEW, "dgels$NEWLAPACK"};
            if (st->leg_dgels != NULL) {
                cands[ncands++] = (qr_cand){QR_BASE_GELS_LEG, "dgels_"};
            }
        } else if (kind == QR_CASE_GPU_GEQRF_F32 ||
                   kind == QR_CASE_HETERO_F32) {
            cands[ncands++] = (qr_cand){QR_BASE_GEQRF_NEW, "sgeqrf$NEWLAPACK"};
            cands[ncands++] = (qr_cand){QR_BASE_GEQRT_NEW, "sgeqrt$NEWLAPACK"};
            if (st->leg_sgeqrf != NULL) {
                cands[ncands++] = (qr_cand){QR_BASE_GEQRF_LEG, "sgeqrf_"};
            }
        } else {
            // QR_CASE_GPU_TSQR_F32
            cands[ncands++] = (qr_cand){QR_BASE_GEQRF_NEW, "sgeqrf$NEWLAPACK"};
            cands[ncands++] = (qr_cand){QR_BASE_GEQRT_NEW, "sgeqrt$NEWLAPACK"};
            if (st->has_slatsqr) {
                cands[ncands++] =
                    (qr_cand){QR_BASE_LATSQR_NEW, "slatsqr$NEWLAPACK"};
            }
            if (st->leg_sgeqrf != NULL) {
                cands[ncands++] = (qr_cand){QR_BASE_GEQRF_LEG, "sgeqrf_"};
            }
        }

        uint64_t best_ns = UINT64_MAX;
        int best_idx = -1;
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncands; ci++) {
            int ok = 0;
            uint64_t ns = trial_qr_base(st, cands[ci].kind, &ok);
            size_t rem = sizeof pair->trials - tpos;
            if (rem > 1u) {
                int w = ok ? snprintf(pair->trials + tpos, rem, "%s%s=%.0f",
                                      tpos ? " " : "", cands[ci].name,
                                      (double)ns)
                           : snprintf(pair->trials + tpos, rem, "%s%s=FAIL",
                                      tpos ? " " : "", cands[ci].name);
                if (w > 0) {
                    tpos += (size_t)w < rem ? (size_t)w : (rem - 1u);
                }
            }
            if (ok && ns < best_ns) {
                best_ns = ns;
                best_idx = ci;
            }
        }
        if (best_idx < 0) {
            best_idx = 0;
        }
        st->base_kind = cands[best_idx].kind;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cands[best_idx].name);

        // Final verification pass on the winning base (applying --corrupt base).
        restore_input(st, VS_BASE);
        bm_status bst = run_base_once(st, st->base_kind);
        double blim = 10.0;
        double bres = INFINITY;
        if (bst == BM_OK) {
            bres = verify_side(st, VS_BASE, st->base_kind,
                               request->corrupt == VS_BASE, &blim,
                               pair->check[VS_BASE],
                               sizeof pair->check[VS_BASE]);
        } else {
            snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE],
                     "status=%d", (int)bst);
        }
        pair->check_pass[VS_BASE] =
            (bst == BM_OK && isfinite(bres) && bres <= blim);

        const size_t mn = m * n;
        pair->calls = (mn <= 32768u) ? 4u : ((mn <= 131072u) ? 2u : 1u);
        pair->state = st;
        pair->sample = vs_qr_sample;
        pair->release = vs_qr_release;
        return BM_OK;
    }
}
