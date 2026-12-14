// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/eigen.h>
#include <baremetal/timing.h>

#include "vs.h"

typedef enum {
    EIG_CASE_CPU_SYEVD_F64 = 0,
    EIG_CASE_CPU_GESVD_F64,
    EIG_CASE_GPU_SYEVD_F32,
    EIG_CASE_HETERO_SYEVD_F32,
    EIG_CASE_HETERO_GESVD_F32,
    EIG_CASE_HETERO_RSVD_F32,
} eig_case_kind;

typedef enum {
    EIG_BASE_SYEVD_NEW = 0,
    EIG_BASE_SYEVR_NEW,
    EIG_BASE_SYEV_NEW,
    EIG_BASE_SYEVD_2STAGE_NEW,
    EIG_BASE_SYEVD_LEG,
    EIG_BASE_GESDD_NEW,
    EIG_BASE_GESVD_NEW,
    EIG_BASE_GESVDQ_NEW,
    EIG_BASE_GESDD_LEG,
    EIG_BASE_RSVD_MPS_WAIT,
    EIG_BASE_RSVD_MPS_EV,
    EIG_BASE_RSVD_CBLAS,
} eig_base_kind;

typedef int (*legacy_dsyevd_fn)(char *, char *, int *, double *, int *,
                                double *, double *, int *, int *, int *, int *);
typedef int (*legacy_ssyevd_fn)(char *, char *, int *, float *, int *, float *,
                                float *, int *, int *, int *, int *);
typedef int (*legacy_dgesdd_fn)(char *, int *, int *, double *, int *, double *,
                                double *, int *, double *, int *, double *,
                                int *, int *, int *);
typedef int (*legacy_sgesdd_fn)(char *, int *, int *, float *, int *, float *,
                                float *, int *, float *, int *, float *, int *,
                                int *, int *);
typedef void (*new_dsyevd_2stage_fn)(char *, char *, __LAPACK_int *, double *,
                                     __LAPACK_int *, double *, double *,
                                     __LAPACK_int *, __LAPACK_int *,
                                     __LAPACK_int *, __LAPACK_int *);
typedef void (*new_ssyevd_2stage_fn)(char *, char *, __LAPACK_int *, float *,
                                     __LAPACK_int *, float *, float *,
                                     __LAPACK_int *, __LAPACK_int *,
                                     __LAPACK_int *, __LAPACK_int *);

typedef struct {
    eig_case_kind kind;
    eig_base_kind base_kind;
    uint32_t m, n, k, rank, oversample, power_iters, ell;
    uint64_t seed;
    int corrupt;

    // FP64 CPU buffers
    double *d_a_orig;     // row-major m x n (immutable)
    double *d_a_col_orig; // col-major m x n (immutable, zero layout tax)
    double *d_a_ours;     // row-major m x n (in-place ours)
    double *d_a_base;     // col-major m x n (in-place base)
    double *d_w_ours;     // k (eigenvalues / singular values)
    double *d_w_base;     // k
    double *d_u_ours;     // row-major m x k
    double *d_vt_ours;    // row-major k x n
    double *d_u_base;     // col-major m x k (or n x n eigenvectors for syevr)
    double *d_vt_base;    // col-major k x n

    // FP64 LAPACK workspaces
    double *d_work;
    __LAPACK_int d_lwork;
    __LAPACK_int *iwork;
    __LAPACK_int liwork;
    __LAPACK_int *isuppz;
    int *iwork_leg;
    int liwork_leg;
    int lwork_leg;

    // FP32 Metal GPU / HETERO + Apple buffers
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> apple_ev;
    uint64_t apple_sig;
    bm_gpu_eigen *eng;

    float *f_a_orig;     // row-major m x n (immutable)
    float *f_a_col_orig; // col-major m x n (immutable)
    id<MTLBuffer> f_a_ours;
    id<MTLBuffer> f_w_ours;
    id<MTLBuffer> f_u_ours;
    id<MTLBuffer> f_vt_ours;

    float *f_a_base;  // col-major m x n (in-place LAPACK)
    float *f_w_base;  // k / rank
    float *f_u_base;  // col-major m x k (or row-major for RSVD base)
    float *f_vt_base; // col-major k x n (or row-major for RSVD base)

    // FP32 LAPACK workspaces
    float *f_work;
    __LAPACK_int f_lwork;
    int f_lwork_leg;

    // Apple HMT RSVD workspaces (MPSMatrixMultiplication + $NEWLAPACK)
    id<MTLBuffer> r_a_mps;     // row-major m x n (immutable shared)
    id<MTLBuffer> r_omega_mps; // col-major n x ell == row-major ell x n
    id<MTLBuffer> r_y_mps;     // col-major m x ell == row-major ell x m
    id<MTLBuffer> r_z_mps;     // col-major n x ell == row-major ell x n
    id<MTLBuffer> r_usm_mps;   // col-major ell x rank == row-major rank x ell
    id<MTLBuffer> r_u_mps;     // col-major m x rank == row-major rank x m
    MPSMatrix *mps_a;
    MPSMatrix *mps_omega_t; // ell x n
    MPSMatrix *mps_y_t;     // ell x m (stores col-major m x ell!)
    MPSMatrix *mps_z_t;     // ell x n (stores col-major n x ell!)
    MPSMatrix *mps_usm_t;   // rank x ell
    MPSMatrix *mps_u_t;     // rank x m (stores col-major m x rank!)
    MPSMatrixMultiplication *mm_ao; // Y^T (ell x m) = Omega^T (ell x n) * A^T (n x m)
    MPSMatrixMultiplication *mm_atq;// Z^T (ell x n) = Q^T (ell x m) * A (m x n)
    MPSMatrixMultiplication *mm_qu; // U^T (rank x m) = U_sm^T (rank x ell) * Q^T (ell x m)
    float *r_tau;
    float *r_bt_u;
    float *r_bt_vt;
    float *r_bt_s;
    float *r_qr_work;
    __LAPACK_int r_qr_lwork;
    float *r_svd_work;
    __LAPACK_int r_svd_lwork;
    __LAPACK_int *r_svd_iwork;

    // Optional legacy / 2stage symbols
    legacy_dsyevd_fn leg_dsyevd;
    legacy_ssyevd_fn leg_ssyevd;
    legacy_dgesdd_fn leg_dgesdd;
    legacy_sgesdd_fn leg_sgesdd;
    new_dsyevd_2stage_fn sym_dsyevd_2stage;
    new_ssyevd_2stage_fn sym_ssyevd_2stage;
} vs_eigen_state;

// ---------------------------------------------------------------------------
// Deterministic Generators (matching src/cpu_eigen.c fill_omega bit-for-bit!)
// ---------------------------------------------------------------------------

static uint64_t eig_xorshift64(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static double eig_rand_f64(uint64_t *st)
{
    return (double)(eig_xorshift64(st) >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

static inline uint64_t vs_splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Identical Gaussian test matrix Omega as src/gpu_eigen.m (same 8-chunk
// dispatch_apply parallelism!), stored transposed into col-major n x ell
// (= row-major ell x n) for Apple's zero-transpose HMT!
static void fill_omega_col_f32(float *omega_col, uint32_t n, uint32_t ell,
                               uint64_t seed)
{
    const double two_pi = 6.283185307179586476925286766559;
    const size_t total = (size_t)n * ell;
    const size_t n_pairs = (total + 1u) / 2u;
    const size_t chunks = (n_pairs >= 16384u) ? 8u : 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(chunks, dq, ^(size_t cid) {
      const size_t p0 = (n_pairs * cid) / chunks;
      const size_t p1 = (n_pairs * (cid + 1u)) / chunks;
      for (size_t p = p0; p < p1; p++) {
          const size_t i = p * 2u;
          const uint64_t r0 = vs_splitmix64(seed + (uint64_t)i * 2u + 1u);
          const uint64_t r1 = vs_splitmix64(seed + (uint64_t)i * 2u + 2u);
          const double u1 =
              ((double)(r0 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
          const double u2 = ((double)(r1 >> 11)) * (1.0 / 9007199254740992.0);
          const double rad = sqrt(-2.0 * log(u1));
          const double ang = two_pi * u2;
          const size_t row0 = i / ell;
          const size_t col0 = i % ell;
          omega_col[col0 * n + row0] = (float)(rad * cos(ang));
          if (i + 1u < total) {
              const size_t row1 = (i + 1u) / ell;
              const size_t col1 = (i + 1u) % ell;
              omega_col[col1 * n + row1] = (float)(rad * sin(ang));
          }
      }
    });
}

static void fill_sym_f64(double *a, uint32_t n, uint64_t seed)
{
    uint64_t st = seed;
    const double sc = 1.0 / sqrt((double)(n > 1u ? n : 1u));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double v = eig_rand_f64(&st) * sc;
            if (i == j) {
                v += 1.0;
            }
            a[(size_t)i * n + j] = v;
            a[(size_t)j * n + i] = v;
        }
    }
}

static void fill_sym_f32(float *a, uint32_t n, uint64_t seed)
{
    uint64_t st = seed;
    const double sc = 1.0 / sqrt((double)(n > 1u ? n : 1u));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double v = eig_rand_f64(&st) * sc;
            if (i == j) {
                v += 1.0;
            }
            const float fv = (float)v;
            a[(size_t)i * n + j] = fv;
            a[(size_t)j * n + i] = fv;
        }
    }
}

static void fill_rect_f64(double *a_rm, double *a_cm, uint32_t m, uint32_t n,
                          uint64_t seed)
{
    uint64_t st = seed;
    const double sc = 1.0 / sqrt((double)(m > n ? m : n));
    for (uint32_t r = 0u; r < m; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            double v = eig_rand_f64(&st) * sc;
            if (r == c) {
                v += 1.0;
            }
            a_rm[(size_t)r * n + c] = v;
            a_cm[(size_t)c * m + r] = v;
        }
    }
}

static void fill_rect_f32(float *a_rm, float *a_cm, uint32_t m, uint32_t n,
                          uint64_t seed)
{
    uint64_t st = seed;
    const double sc = 1.0 / sqrt((double)(m > n ? m : n));
    for (uint32_t r = 0u; r < m; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            double v = eig_rand_f64(&st) * sc;
            if (r == c) {
                v += 1.0;
            }
            const float fv = (float)v;
            a_rm[(size_t)r * n + c] = fv;
            a_cm[(size_t)c * m + r] = fv;
        }
    }
}

// Exact rank-r matrix A = U0 * diag(sigma) * V0^T (distinct decaying singular
// values 10 * 0.97^i) so 100%-element ||A - U S V^T||_F verification is airtight!
static int fill_lowrank_f32(float *a_rm, uint32_t m, uint32_t n, uint32_t rank,
                            uint64_t seed)
{
    uint64_t st = seed;
    float *u0 = (float *)malloc((size_t)m * rank * sizeof(float));
    float *v0 = (float *)malloc((size_t)n * rank * sizeof(float));
    float *tau = (float *)malloc((size_t)rank * sizeof(float));
    if (u0 == NULL || v0 == NULL || tau == NULL) {
        free(u0);
        free(v0);
        free(tau);
        return 0;
    }
    for (size_t i = 0u; i < (size_t)m * rank; i++) {
        u0[i] = (float)eig_rand_f64(&st);
    }
    for (size_t i = 0u; i < (size_t)n * rank; i++) {
        v0[i] = (float)eig_rand_f64(&st);
    }
    // Orthonormalize col-major u0 (m x rank) and v0 (n x rank)
    __LAPACK_int M = (__LAPACK_int)m, N = (__LAPACK_int)n,
                 R = (__LAPACK_int)rank, lw = -1, info = 0;
    float wq = 0.0f;
    sgeqrf_(&M, &R, u0, &M, tau, &wq, &lw, &info);
    __LAPACK_int lw1 = (__LAPACK_int)wq + 1;
    sorgqr_(&M, &R, &R, u0, &M, tau, &wq, &lw, &info);
    if ((__LAPACK_int)wq + 1 > lw1) {
        lw1 = (__LAPACK_int)wq + 1;
    }
    sgeqrf_(&N, &R, v0, &N, tau, &wq, &lw, &info);
    if ((__LAPACK_int)wq + 1 > lw1) {
        lw1 = (__LAPACK_int)wq + 1;
    }
    sorgqr_(&N, &R, &R, v0, &N, tau, &wq, &lw, &info);
    if ((__LAPACK_int)wq + 1 > lw1) {
        lw1 = (__LAPACK_int)wq + 1;
    }
    float *work = (float *)malloc((size_t)lw1 * sizeof(float));
    if (work == NULL) {
        free(u0);
        free(v0);
        free(tau);
        return 0;
    }
    sgeqrf_(&M, &R, u0, &M, tau, work, &lw1, &info);
    sorgqr_(&M, &R, &R, u0, &M, tau, work, &lw1, &info);
    sgeqrf_(&N, &R, v0, &N, tau, work, &lw1, &info);
    sorgqr_(&N, &R, &R, v0, &N, tau, work, &lw1, &info);
    free(work);
    free(tau);

    // Scale columns of u0 (col-major m x rank) by sigma_i = 10 * 0.97^i
    for (uint32_t j = 0u; j < rank; j++) {
        const float sj = (float)(10.0 * pow(0.97, (double)j));
        float *col = u0 + (size_t)j * m;
        for (uint32_t r = 0u; r < m; r++) {
            col[r] *= sj;
        }
    }
    // u0 is col-major m x rank (= row-major rank x m of U0^T).
    // v0 is col-major n x rank (= row-major rank x n of V0^T).
    // Row-major A (m x n) = (U0^T)^T * V0^T -> cblas_sgemm(RowMajor, Trans, NoTrans)!
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)m, (int)n,
                (int)rank, 1.0f, u0, (int)m, v0, (int)n, 0.0f, a_rm, (int)n);
    free(u0);
    free(v0);
    return 1;
}

// ---------------------------------------------------------------------------
// Pure-Double 100%-Element Backward-Stability Verifiers (Bounded Strip RAM)
// ---------------------------------------------------------------------------

static double check_syevd_100pct(uint32_t n, const double *a_d,
                                 const float *a_f, const double *q_d,
                                 const float *q_f, int q_col_major,
                                 const double *w_d, const float *w_f,
                                 double eps, double *rec_out, double *orth_out)
{
    *rec_out = INFINITY;
    *orth_out = INFINITY;
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double *qf = (double *)malloc((size_t)n * n * sizeof(double));
    if (w == NULL || qf == NULL) {
        free(w);
        free(qf);
        return INFINITY;
    }
    for (uint32_t i = 0u; i < n; i++) {
        w[i] = w_d != NULL ? w_d[i] : (double)w_f[i];
        if (!isfinite(w[i]) || (i > 0u && w[i] < w[i - 1u])) {
            free(w);
            free(qf);
            return INFINITY;
        }
    }
    // Materialize row-major double Q (n x n) and check all elements finite
    for (uint32_t r = 0u; r < n; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            const size_t src = q_col_major ? ((size_t)c * n + r)
                                           : ((size_t)r * n + c);
            const double v = q_d != NULL ? q_d[src] : (double)q_f[src];
            if (!isfinite(v)) {
                free(w);
                free(qf);
                return INFINITY;
            }
            qf[(size_t)r * n + c] = v;
        }
    }

    // 1. Orthogonality ||Q^T Q - I||_F / (eps * n)
    double *qtq = (double *)calloc((size_t)n * n, sizeof(double));
    if (qtq == NULL) {
        free(w);
        free(qf);
        return INFINITY;
    }
    cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, (int)n, (int)n, 1.0, qf,
                (int)n, 0.0, qtq, (int)n);
    double o2 = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const double dd = qtq[(size_t)i * n + i] - 1.0;
        o2 += dd * dd;
        for (uint32_t j = i + 1u; j < n; j++) {
            const double v = qtq[(size_t)i * n + j];
            o2 += 2.0 * v * v;
        }
    }
    free(qtq);

    // 2. Reconstruction ||A*Q - Q*diag(w)||_F / (||A||_F * eps * n) in row strips
    const uint32_t strip = n < 1024u ? n : 1024u;
    double *ast =
        a_d != NULL ? NULL : (double *)malloc((size_t)strip * n * sizeof(double));
    double *aq = (double *)malloc((size_t)strip * n * sizeof(double));
    if ((a_d == NULL && ast == NULL) || aq == NULL) {
        free(ast);
        free(aq);
        free(w);
        free(qf);
        return INFINITY;
    }
    double an2 = 0.0, r2 = 0.0;
    for (uint32_t r0 = 0u; r0 < n; r0 += strip) {
        const uint32_t rows = (n - r0) < strip ? (n - r0) : strip;
        const double *ar = NULL;
        if (a_d != NULL) {
            ar = a_d + (size_t)r0 * n;
        } else {
            const float *af = a_f + (size_t)r0 * n;
            const size_t cnt = (size_t)rows * n;
            for (size_t idx = 0u; idx < cnt; idx++) {
                ast[idx] = (double)af[idx];
            }
            ar = ast;
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rows,
                    (int)n, (int)n, 1.0, ar, (int)n, qf, (int)n, 0.0, aq,
                    (int)n);
        for (uint32_t r = 0u; r < rows; r++) {
            const double *arow = ar + (size_t)r * n;
            const double *qrow = qf + (size_t)(r0 + r) * n;
            const double *aqrow = aq + (size_t)r * n;
            for (uint32_t c = 0u; c < n; c++) {
                an2 += arow[c] * arow[c];
                const double dv = aqrow[c] - qrow[c] * w[c];
                r2 += dv * dv;
            }
        }
    }
    free(ast);
    free(aq);
    free(w);
    free(qf);

    const double anrm = sqrt(an2);
    const double orth = sqrt(o2) / (eps * (double)n);
    const double rec =
        anrm > 0.0 ? sqrt(r2) / (anrm * eps * (double)n) : INFINITY;
    *rec_out = rec;
    *orth_out = orth;
    if (!isfinite(rec) || !isfinite(orth)) {
        return INFINITY;
    }
    return rec > orth ? rec : orth;
}

static double check_svd_100pct(uint32_t m, uint32_t n, uint32_t k,
                               const double *a_d, const float *a_f,
                               const double *s_d, const float *s_f,
                               const double *u_d, const float *u_f, int u_cm,
                               const double *vt_d, const float *vt_f,
                               int vt_cm, double eps, double *rec_out,
                               double *orth_out)
{
    *rec_out = INFINITY;
    *orth_out = INFINITY;
    double *sv = (double *)malloc((size_t)k * sizeof(double));
    double *uf = (double *)malloc((size_t)m * k * sizeof(double));
    double *vtf = (double *)malloc((size_t)k * n * sizeof(double));
    if (sv == NULL || uf == NULL || vtf == NULL) {
        free(sv);
        free(uf);
        free(vtf);
        return INFINITY;
    }
    for (uint32_t i = 0u; i < k; i++) {
        sv[i] = s_d != NULL ? s_d[i] : (double)s_f[i];
        if (!isfinite(sv[i]) || sv[i] < 0.0 || (i > 0u && sv[i] > sv[i - 1u])) {
            free(sv);
            free(uf);
            free(vtf);
            return INFINITY;
        }
    }
    for (uint32_t r = 0u; r < m; r++) {
        for (uint32_t c = 0u; c < k; c++) {
            const size_t src =
                u_cm ? ((size_t)c * m + r) : ((size_t)r * k + c);
            const double v = u_d != NULL ? u_d[src] : (double)u_f[src];
            if (!isfinite(v)) {
                free(sv);
                free(uf);
                free(vtf);
                return INFINITY;
            }
            uf[(size_t)r * k + c] = v;
        }
    }
    for (uint32_t r = 0u; r < k; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            const size_t src =
                vt_cm ? ((size_t)c * k + r) : ((size_t)r * n + c);
            const double v = vt_d != NULL ? vt_d[src] : (double)vt_f[src];
            if (!isfinite(v)) {
                free(sv);
                free(uf);
                free(vtf);
                return INFINITY;
            }
            vtf[(size_t)r * n + c] = v;
        }
    }

    // 1. Orthogonality of U and VT
    double *g = (double *)calloc((size_t)k * k, sizeof(double));
    if (g == NULL) {
        free(sv);
        free(uf);
        free(vtf);
        return INFINITY;
    }
    cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, (int)k, (int)m, 1.0, uf,
                (int)k, 0.0, g, (int)k);
    double ou2 = 0.0;
    for (uint32_t i = 0u; i < k; i++) {
        const double dd = g[(size_t)i * k + i] - 1.0;
        ou2 += dd * dd;
        for (uint32_t j = i + 1u; j < k; j++) {
            const double v = g[(size_t)i * k + j];
            ou2 += 2.0 * v * v;
        }
    }
    memset(g, 0, (size_t)k * k * sizeof(double));
    cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans, (int)k, (int)n, 1.0,
                vtf, (int)n, 0.0, g, (int)k);
    double ov2 = 0.0;
    for (uint32_t i = 0u; i < k; i++) {
        const double dd = g[(size_t)i * k + i] - 1.0;
        ov2 += dd * dd;
        for (uint32_t j = i + 1u; j < k; j++) {
            const double v = g[(size_t)i * k + j];
            ov2 += 2.0 * v * v;
        }
    }
    free(g);

    // 2. Reconstruction ||A - U*diag(s)*VT||_F in row strips (100% elements!)
    const uint32_t strip = m < 512u ? m : 512u;
    double *us = (double *)malloc((size_t)strip * k * sizeof(double));
    double *prod = (double *)malloc((size_t)strip * n * sizeof(double));
    if (us == NULL || prod == NULL) {
        free(us);
        free(prod);
        free(sv);
        free(uf);
        free(vtf);
        return INFINITY;
    }
    double an2 = 0.0, r2 = 0.0;
    for (uint32_t r0 = 0u; r0 < m; r0 += strip) {
        const uint32_t rows = (m - r0) < strip ? (m - r0) : strip;
        for (uint32_t r = 0u; r < rows; r++) {
            const double *ur = uf + (size_t)(r0 + r) * k;
            double *usr = us + (size_t)r * k;
            for (uint32_t c = 0u; c < k; c++) {
                usr[c] = ur[c] * sv[c];
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rows,
                    (int)n, (int)k, 1.0, us, (int)k, vtf, (int)n, 0.0, prod,
                    (int)n);
        const size_t cnt = (size_t)rows * n;
        if (a_d != NULL) {
            const double *ar = a_d + (size_t)r0 * n;
            for (size_t idx = 0u; idx < cnt; idx++) {
                const double av = ar[idx];
                const double dv = av - prod[idx];
                an2 += av * av;
                r2 += dv * dv;
            }
        } else {
            const float *ar = a_f + (size_t)r0 * n;
            for (size_t idx = 0u; idx < cnt; idx++) {
                const double av = (double)ar[idx];
                const double dv = av - prod[idx];
                an2 += av * av;
                r2 += dv * dv;
            }
        }
    }
    free(us);
    free(prod);
    free(sv);
    free(uf);
    free(vtf);

    const double mx = (double)(m > n ? m : n);
    const double ou = sqrt(ou2) / (eps * mx);
    const double ov = sqrt(ov2) / (eps * mx);
    const double orth = ou > ov ? ou : ov;
    const double anrm = sqrt(an2);
    const double rec = anrm > 0.0 ? sqrt(r2) / (anrm * eps * mx) : INFINITY;
    *rec_out = rec;
    *orth_out = orth;
    if (!isfinite(rec) || !isfinite(orth)) {
        return INFINITY;
    }
    return rec > orth ? rec : orth;
}

// ---------------------------------------------------------------------------
// Input Restore Outside Timing & Side Execution
// ---------------------------------------------------------------------------

static void restore_eigen_input(vs_eigen_state *st, int side)
{
    switch (st->kind) {
    case EIG_CASE_CPU_SYEVD_F64:
        if (side == VS_OURS) {
            memcpy(st->d_a_ours, st->d_a_orig,
                   (size_t)st->n * st->n * sizeof(double));
        } else {
            memcpy(st->d_a_base, st->d_a_orig,
                   (size_t)st->n * st->n * sizeof(double));
        }
        break;
    case EIG_CASE_CPU_GESVD_F64:
        if (side == VS_OURS) {
            memcpy(st->d_a_ours, st->d_a_orig,
                   (size_t)st->m * st->n * sizeof(double));
        } else {
            memcpy(st->d_a_base, st->d_a_col_orig,
                   (size_t)st->m * st->n * sizeof(double));
        }
        break;
    case EIG_CASE_GPU_SYEVD_F32:
    case EIG_CASE_HETERO_SYEVD_F32:
        if (side == VS_OURS) {
            memcpy(st->f_a_ours.contents, st->f_a_orig,
                   (size_t)st->n * st->n * sizeof(float));
        } else {
            memcpy(st->f_a_base, st->f_a_orig,
                   (size_t)st->n * st->n * sizeof(float));
        }
        break;
    case EIG_CASE_HETERO_GESVD_F32:
        if (side == VS_OURS) {
            memcpy(st->f_a_ours.contents, st->f_a_orig,
                   (size_t)st->m * st->n * sizeof(float));
        } else {
            memcpy(st->f_a_base, st->f_a_col_orig,
                   (size_t)st->m * st->n * sizeof(float));
        }
        break;
    case EIG_CASE_HETERO_RSVD_F32:
        // RSVD does not modify A on either side!
        break;
    }
}

static bm_status run_ours_once(vs_eigen_state *st)
{
    switch (st->kind) {
    case EIG_CASE_CPU_SYEVD_F64:
        return bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, st->n,
                                   st->d_a_ours, st->n, st->d_w_ours, 0u);
    case EIG_CASE_CPU_GESVD_F64:
        return bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, st->m, st->n, st->d_a_ours,
                                   st->n, st->d_w_ours, st->d_u_ours, st->k,
                                   st->d_vt_ours, st->n, 0u);
    case EIG_CASE_GPU_SYEVD_F32:
    case EIG_CASE_HETERO_SYEVD_F32:
        return bm_gpu_eigen_ssyevd(st->eng, BM_EIGEN_VECTORS, BM_EIGEN_LOWER,
                                   st->n, (__bridge void *)st->f_a_ours, st->n,
                                   (__bridge void *)st->f_w_ours, NULL);
    case EIG_CASE_HETERO_GESVD_F32:
        return bm_gpu_eigen_sgesvd(st->eng, BM_EIGEN_VECTORS, st->m, st->n,
                                   (__bridge void *)st->f_a_ours, st->n,
                                   (__bridge void *)st->f_w_ours,
                                   (__bridge void *)st->f_u_ours, st->k,
                                   (__bridge void *)st->f_vt_ours, st->n, NULL);
    case EIG_CASE_HETERO_RSVD_F32:
        return bm_gpu_eigen_srsvd(st->eng, st->m, st->n, st->rank,
                                  st->oversample, st->power_iters, st->seed,
                                  (__bridge void *)st->f_a_ours, st->n,
                                  (__bridge void *)st->f_u_ours, st->rank,
                                  (__bridge void *)st->f_w_ours,
                                  (__bridge void *)st->f_vt_ours, st->n, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status apple_mps_wait(vs_eigen_state *st, id<MTLCommandBuffer> cb,
                                int use_ev)
{
    if (!use_ev) {
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    const uint64_t sig = ++st->apple_sig;
    [cb encodeSignalEvent:st->apple_ev value:sig];
    [cb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (st->apple_ev.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - t0 > 60000000000ull) {
            [cb waitUntilCompleted];
            break;
        }
    }
    atomic_thread_fence(memory_order_acquire);
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// Apple exact same HMT RSVD algorithm (rank, p, q, identical Omega, zero
// transpose layout!) using MPSMatrixMultiplication (wait or .ev) or cblas_sgemm
// + $NEWLAPACK sgeqrf_/sorgqr_/sgesdd_.
static bm_status run_apple_rsvd_once(vs_eigen_state *st, eig_base_kind bkind)
{
    const uint32_t m = st->m, n = st->n, ell = st->ell, rank = st->rank;
    const int use_mps =
        (bkind == EIG_BASE_RSVD_MPS_WAIT || bkind == EIG_BASE_RSVD_MPS_EV);
    const int use_ev = (bkind == EIG_BASE_RSVD_MPS_EV);

    float *omega_p = (float *)st->r_omega_mps.contents;
    float *y_p = (float *)st->r_y_mps.contents;
    float *z_p = (float *)st->r_z_mps.contents;
    const float *a_p = (const float *)st->r_a_mps.contents;

    // 1. Identical deterministic Omega & initial sketch Y = A * Omega
    fill_omega_col_f32(omega_p, n, ell, st->seed);
    if (use_mps) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [st->queue commandBuffer];
            [st->mm_ao encodeToCommandBuffer:cb
                                  leftMatrix:st->mps_omega_t
                                 rightMatrix:st->mps_a
                                resultMatrix:st->mps_y_t];
            bm_status rc = apple_mps_wait(st, cb, use_ev);
            if (rc != BM_OK) {
                return rc;
            }
        }
    } else {
        // Row-major Y^T (ell x m) = Omega^T (ell x n) * A^T (n x m)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)ell, (int)m,
                    (int)n, 1.0f, omega_p, (int)n, a_p, (int)n, 0.0f, y_p,
                    (int)m);
    }

    __LAPACK_int M = (__LAPACK_int)m, N = (__LAPACK_int)n,
                 E = (__LAPACK_int)ell, info = 0;
    sgeqrf_(&M, &E, y_p, &M, st->r_tau, st->r_qr_work, &st->r_qr_lwork, &info);
    if (info != 0) {
        return BM_ERR_GPU;
    }
    sorgqr_(&M, &E, &E, y_p, &M, st->r_tau, st->r_qr_work, &st->r_qr_lwork,
            &info);
    if (info != 0) {
        return BM_ERR_GPU;
    }

    // 2. q stabilized subspace power iterations (identical to ours)
    for (uint32_t it = 0u; it < st->power_iters; it++) {
        if (use_mps) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [st->queue commandBuffer];
                [st->mm_atq encodeToCommandBuffer:cb
                                       leftMatrix:st->mps_y_t
                                      rightMatrix:st->mps_a
                                     resultMatrix:st->mps_z_t];
                bm_status rc = apple_mps_wait(st, cb, use_ev);
                if (rc != BM_OK) {
                    return rc;
                }
            }
        } else {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)ell,
                        (int)n, (int)m, 1.0f, y_p, (int)m, a_p, (int)n, 0.0f,
                        z_p, (int)n);
        }
        sgeqrf_(&N, &E, z_p, &N, st->r_tau, st->r_qr_work, &st->r_qr_lwork,
                &info);
        if (info != 0) {
            return BM_ERR_GPU;
        }
        sorgqr_(&N, &E, &E, z_p, &N, st->r_tau, st->r_qr_work, &st->r_qr_lwork,
                &info);
        if (info != 0) {
            return BM_ERR_GPU;
        }

        if (use_mps) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [st->queue commandBuffer];
                [st->mm_ao encodeToCommandBuffer:cb
                                      leftMatrix:st->mps_z_t
                                     rightMatrix:st->mps_a
                                    resultMatrix:st->mps_y_t];
                bm_status rc = apple_mps_wait(st, cb, use_ev);
                if (rc != BM_OK) {
                    return rc;
                }
            }
        } else {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)ell,
                        (int)m, (int)n, 1.0f, z_p, (int)n, a_p, (int)n, 0.0f,
                        y_p, (int)m);
        }
        sgeqrf_(&M, &E, y_p, &M, st->r_tau, st->r_qr_work, &st->r_qr_lwork,
                &info);
        if (info != 0) {
            return BM_ERR_GPU;
        }
        sorgqr_(&M, &E, &E, y_p, &M, st->r_tau, st->r_qr_work, &st->r_qr_lwork,
                &info);
        if (info != 0) {
            return BM_ERR_GPU;
        }
    }

    // 3. Projection B^T (col-major n x ell) = A^T * Q
    if (use_mps) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [st->queue commandBuffer];
            [st->mm_atq encodeToCommandBuffer:cb
                                   leftMatrix:st->mps_y_t
                                  rightMatrix:st->mps_a
                                 resultMatrix:st->mps_z_t];
            bm_status rc = apple_mps_wait(st, cb, use_ev);
            if (rc != BM_OK) {
                return rc;
            }
        }
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)ell, (int)n,
                    (int)m, 1.0f, y_p, (int)m, a_p, (int)n, 0.0f, z_p, (int)n);
    }

    // 4. Exact small SVD of B^T (n x ell) via $NEWLAPACK sgesdd_
    char jobz = 'S';
    sgesdd_(&jobz, &N, &E, z_p, &N, st->r_bt_s, st->r_bt_u, &N, st->r_bt_vt, &E,
            st->r_svd_work, &st->r_svd_lwork, st->r_svd_iwork, &info);
    if (info != 0) {
        return BM_ERR_GPU;
    }

    // 5. Truncate to rank: s = r_bt_s[0..rank-1], VT = (r_bt_u[:, 0..rank-1])^T,
    //    U = Q * (r_bt_vt[0..rank-1, :])^T  (in col-major: U^T = r_bt_vt[0..rank-1,:] * Q^T!)
    memcpy(st->f_w_base, st->r_bt_s, (size_t)rank * sizeof(float));
    // r_bt_vt is col-major ell x ell; row r, col j is r_bt_vt[j * ell + r].
    // We want row-major rank x ell in r_usm_mps: usm_t[r * ell + j] = r_bt_vt[j * ell + r]!
    float *usm_t = (float *)st->r_usm_mps.contents;
    for (uint32_t r = 0u; r < rank; r++) {
        for (uint32_t j = 0u; j < ell; j++) {
            usm_t[(size_t)r * ell + j] = st->r_bt_vt[(size_t)j * ell + r];
        }
    }
    if (use_mps) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [st->queue commandBuffer];
            [st->mm_qu encodeToCommandBuffer:cb
                                  leftMatrix:st->mps_usm_t
                                 rightMatrix:st->mps_y_t
                                resultMatrix:st->mps_u_t];
            bm_status rc = apple_mps_wait(st, cb, use_ev);
            if (rc != BM_OK) {
                return rc;
            }
        }
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rank,
                    (int)m, (int)ell, 1.0f, usm_t, (int)ell, y_p, (int)m, 0.0f,
                    (float *)st->r_u_mps.contents, (int)m);
    }
    // r_bt_u is col-major n x ell: column r is ALREADY row r of row-major VT (rank x n)!
    memcpy(st->f_vt_base, st->r_bt_u, (size_t)rank * n * sizeof(float));
    return BM_OK;
}

static bm_status run_base_once(vs_eigen_state *st, eig_base_kind bkind)
{
    __LAPACK_int info = 0;
    if (st->kind == EIG_CASE_CPU_SYEVD_F64) {
        char jobz = 'V', uplo = 'L', range = 'A';
        __LAPACK_int N = (__LAPACK_int)st->n, m_found = 0;
        double vl = 0.0, vu = 0.0, abstol = 0.0;
        __LAPACK_int il = 0, iu = 0;
        if (bkind == EIG_BASE_SYEVD_NEW) {
            dsyevd_(&jobz, &uplo, &N, st->d_a_base, &N, st->d_w_base,
                    st->d_work, &st->d_lwork, st->iwork, &st->liwork, &info);
            return info == 0 ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_SYEVR_NEW) {
            dsyevr_(&jobz, &range, &uplo, &N, st->d_a_base, &N, &vl, &vu, &il,
                    &iu, &abstol, &m_found, st->d_w_base, st->d_u_base, &N,
                    st->isuppz, st->d_work, &st->d_lwork, st->iwork,
                    &st->liwork, &info);
            return (info == 0 && m_found == N) ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_SYEV_NEW) {
            dsyev_(&jobz, &uplo, &N, st->d_a_base, &N, st->d_w_base, st->d_work,
                   &st->d_lwork, &info);
            return info == 0 ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_SYEVD_2STAGE_NEW &&
            st->sym_dsyevd_2stage != NULL) {
            st->sym_dsyevd_2stage(&jobz, &uplo, &N, st->d_a_base, &N,
                                  st->d_w_base, st->d_work, &st->d_lwork,
                                  st->iwork, &st->liwork, &info);
            return info == 0 ? BM_OK : BM_ERR_UNSUPPORTED;
        }
        if (bkind == EIG_BASE_SYEVD_LEG && st->leg_dsyevd != NULL) {
            int ni = (int)st->n, inf = 0;
            st->leg_dsyevd(&jobz, &uplo, &ni, st->d_a_base, &ni, st->d_w_base,
                           st->d_work, &st->lwork_leg, st->iwork_leg,
                           &st->liwork_leg, &inf);
            return inf == 0 ? BM_OK : BM_ERR_GPU;
        }
        return BM_ERR_UNSUPPORTED;
    }

    if (st->kind == EIG_CASE_CPU_GESVD_F64) {
        char jobz = 'S';
        __LAPACK_int M = (__LAPACK_int)st->m, N = (__LAPACK_int)st->n,
                     K = (__LAPACK_int)st->k;
        if (bkind == EIG_BASE_GESDD_NEW) {
            dgesdd_(&jobz, &M, &N, st->d_a_base, &M, st->d_w_base, st->d_u_base,
                    &M, st->d_vt_base, &K, st->d_work, &st->d_lwork, st->iwork,
                    &info);
            return info == 0 ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_GESVD_NEW) {
            dgesvd_(&jobz, &jobz, &M, &N, st->d_a_base, &M, st->d_w_base,
                    st->d_u_base, &M, st->d_vt_base, &K, st->d_work,
                    &st->d_lwork, &info);
            return info == 0 ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_GESVDQ_NEW && st->m >= st->n) {
            char joba = 'H', jobp = 'N', jobr = 'N', jobu = 'S', jobv = 'A';
            __LAPACK_int numrank = 0, lrwork = 2;
            double rwork[4] = {0};
            dgesvdq_(&joba, &jobp, &jobr, &jobu, &jobv, &M, &N, st->d_a_base,
                     &M, st->d_w_base, st->d_u_base, &M, st->d_vt_base, &N,
                     &numrank, st->iwork, &st->liwork, st->d_work, &st->d_lwork,
                     rwork, &lrwork, &info);
            return info == 0 ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_GESDD_LEG && st->leg_dgesdd != NULL) {
            int mi = (int)st->m, ni = (int)st->n, ki = (int)st->k, inf = 0;
            st->leg_dgesdd(&jobz, &mi, &ni, st->d_a_base, &mi, st->d_w_base,
                           st->d_u_base, &mi, st->d_vt_base, &ki, st->d_work,
                           &st->lwork_leg, st->iwork_leg, &inf);
            return inf == 0 ? BM_OK : BM_ERR_GPU;
        }
        return BM_ERR_UNSUPPORTED;
    }

    if (st->kind == EIG_CASE_GPU_SYEVD_F32 ||
        st->kind == EIG_CASE_HETERO_SYEVD_F32) {
        char jobz = 'V', uplo = 'L', range = 'A';
        __LAPACK_int N = (__LAPACK_int)st->n, m_found = 0;
        float vl = 0.0f, vu = 0.0f, abstol = 0.0f;
        __LAPACK_int il = 0, iu = 0;
        if (bkind == EIG_BASE_SYEVD_NEW) {
            ssyevd_(&jobz, &uplo, &N, st->f_a_base, &N, st->f_w_base,
                    st->f_work, &st->f_lwork, st->iwork, &st->liwork, &info);
            return info == 0 ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_SYEVR_NEW) {
            ssyevr_(&jobz, &range, &uplo, &N, st->f_a_base, &N, &vl, &vu, &il,
                    &iu, &abstol, &m_found, st->f_w_base, st->f_u_base, &N,
                    st->isuppz, st->f_work, &st->f_lwork, st->iwork,
                    &st->liwork, &info);
            return (info == 0 && m_found == N) ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_SYEV_NEW) {
            ssyev_(&jobz, &uplo, &N, st->f_a_base, &N, st->f_w_base, st->f_work,
                   &st->f_lwork, &info);
            return info == 0 ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_SYEVD_2STAGE_NEW &&
            st->sym_ssyevd_2stage != NULL) {
            st->sym_ssyevd_2stage(&jobz, &uplo, &N, st->f_a_base, &N,
                                  st->f_w_base, st->f_work, &st->f_lwork,
                                  st->iwork, &st->liwork, &info);
            return info == 0 ? BM_OK : BM_ERR_UNSUPPORTED;
        }
        if (bkind == EIG_BASE_SYEVD_LEG && st->leg_ssyevd != NULL) {
            int ni = (int)st->n, inf = 0;
            st->leg_ssyevd(&jobz, &uplo, &ni, st->f_a_base, &ni, st->f_w_base,
                           st->f_work, &st->f_lwork_leg, st->iwork_leg,
                           &st->liwork_leg, &inf);
            return inf == 0 ? BM_OK : BM_ERR_GPU;
        }
        return BM_ERR_UNSUPPORTED;
    }

    if (st->kind == EIG_CASE_HETERO_GESVD_F32) {
        char jobz = 'S';
        __LAPACK_int M = (__LAPACK_int)st->m, N = (__LAPACK_int)st->n,
                     K = (__LAPACK_int)st->k;
        if (bkind == EIG_BASE_GESDD_NEW) {
            sgesdd_(&jobz, &M, &N, st->f_a_base, &M, st->f_w_base, st->f_u_base,
                    &M, st->f_vt_base, &K, st->f_work, &st->f_lwork, st->iwork,
                    &info);
            return info == 0 ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_GESVD_NEW) {
            sgesvd_(&jobz, &jobz, &M, &N, st->f_a_base, &M, st->f_w_base,
                    st->f_u_base, &M, st->f_vt_base, &K, st->f_work,
                    &st->f_lwork, &info);
            return info == 0 ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_GESVDQ_NEW && st->m >= st->n) {
            char joba = 'H', jobp = 'N', jobr = 'N', jobu = 'S', jobv = 'A';
            __LAPACK_int numrank = 0, lrwork = 2;
            float rwork[4] = {0};
            sgesvdq_(&joba, &jobp, &jobr, &jobu, &jobv, &M, &N, st->f_a_base,
                     &M, st->f_w_base, st->f_u_base, &M, st->f_vt_base, &N,
                     &numrank, st->iwork, &st->liwork, st->f_work, &st->f_lwork,
                     rwork, &lrwork, &info);
            return info == 0 ? BM_OK : BM_ERR_GPU;
        }
        if (bkind == EIG_BASE_GESDD_LEG && st->leg_sgesdd != NULL) {
            int mi = (int)st->m, ni = (int)st->n, ki = (int)st->k, inf = 0;
            st->leg_sgesdd(&jobz, &mi, &ni, st->f_a_base, &mi, st->f_w_base,
                           st->f_u_base, &mi, st->f_vt_base, &ki, st->f_work,
                           &st->f_lwork_leg, st->iwork_leg, &inf);
            return inf == 0 ? BM_OK : BM_ERR_GPU;
        }
        return BM_ERR_UNSUPPORTED;
    }

    if (st->kind == EIG_CASE_HETERO_RSVD_F32) {
        return run_apple_rsvd_once(st, bkind);
    }
    return BM_ERR_ARG;
}

static double verify_eigen_side(vs_eigen_state *st, int side,
                                eig_base_kind bkind, int corrupt,
                                double *limit_out, char *msg, size_t msg_sz)
{
    double rec = INFINITY, orth = INFINITY, val = INFINITY;
    switch (st->kind) {
    case EIG_CASE_CPU_SYEVD_F64:
        *limit_out = 10.0;
        if (side == VS_OURS) {
            if (corrupt) {
                st->d_w_ours[0] = (double)NAN;
            }
            val = check_syevd_100pct(st->n, st->d_a_orig, NULL, st->d_a_ours,
                                     NULL, 0, st->d_w_ours, NULL, DBL_EPSILON,
                                     &rec, &orth);
        } else {
            double *qsrc = (bkind == EIG_BASE_SYEVR_NEW) ? st->d_u_base
                                                         : st->d_a_base;
            if (corrupt) {
                st->d_w_base[0] = (double)NAN;
            }
            val = check_syevd_100pct(st->n, st->d_a_orig, NULL, qsrc, NULL, 1,
                                     st->d_w_base, NULL, DBL_EPSILON, &rec,
                                     &orth);
        }
        snprintf(msg, msg_sz, "recon=%.2g orth=%.2g (limit 10)", rec, orth);
        return val;

    case EIG_CASE_CPU_GESVD_F64:
        *limit_out = 10.0;
        if (side == VS_OURS) {
            if (corrupt) {
                st->d_w_ours[0] = (double)NAN;
            }
            val = check_svd_100pct(st->m, st->n, st->k, st->d_a_orig, NULL,
                                   st->d_w_ours, NULL, st->d_u_ours, NULL, 0,
                                   st->d_vt_ours, NULL, 0, DBL_EPSILON, &rec,
                                   &orth);
        } else {
            if (corrupt) {
                st->d_w_base[0] = (double)NAN;
            }
            // Note: dgesvdq_ returns V (n x n col-major) instead of V^T (k x n col-major)!
            int vt_cm = (bkind == EIG_BASE_GESVDQ_NEW) ? 0 : 1;
            val = check_svd_100pct(st->m, st->n, st->k, st->d_a_orig, NULL,
                                   st->d_w_base, NULL, st->d_u_base, NULL, 1,
                                   st->d_vt_base, NULL, vt_cm, DBL_EPSILON,
                                   &rec, &orth);
        }
        snprintf(msg, msg_sz, "recon=%.2g orth=%.2g (limit 10)", rec, orth);
        return val;

    case EIG_CASE_GPU_SYEVD_F32:
    case EIG_CASE_HETERO_SYEVD_F32:
        *limit_out = 10.0;
        if (side == VS_OURS) {
            float *wp = (float *)st->f_w_ours.contents;
            if (corrupt) {
                wp[0] = NAN;
            }
            val = check_syevd_100pct(st->n, NULL, st->f_a_orig, NULL,
                                     (const float *)st->f_a_ours.contents, 0,
                                     NULL, wp, (double)FLT_EPSILON, &rec,
                                     &orth);
        } else {
            float *qsrc = (bkind == EIG_BASE_SYEVR_NEW) ? st->f_u_base
                                                        : st->f_a_base;
            if (corrupt) {
                st->f_w_base[0] = NAN;
            }
            val = check_syevd_100pct(st->n, NULL, st->f_a_orig, NULL, qsrc, 1,
                                     NULL, st->f_w_base, (double)FLT_EPSILON,
                                     &rec, &orth);
        }
        snprintf(msg, msg_sz, "recon=%.2g orth=%.2g (limit 10)", rec, orth);
        return val;

    case EIG_CASE_HETERO_GESVD_F32:
        *limit_out = 10.0;
        if (side == VS_OURS) {
            float *sp = (float *)st->f_w_ours.contents;
            if (corrupt) {
                sp[0] = NAN;
            }
            val = check_svd_100pct(st->m, st->n, st->k, NULL, st->f_a_orig,
                                   NULL, sp, NULL,
                                   (const float *)st->f_u_ours.contents, 0,
                                   NULL, (const float *)st->f_vt_ours.contents,
                                   0, (double)FLT_EPSILON, &rec, &orth);
        } else {
            if (corrupt) {
                st->f_w_base[0] = NAN;
            }
            int vt_cm = (bkind == EIG_BASE_GESVDQ_NEW) ? 0 : 1;
            val = check_svd_100pct(st->m, st->n, st->k, NULL, st->f_a_orig,
                                   NULL, st->f_w_base, NULL, st->f_u_base, 1,
                                   NULL, st->f_vt_base, vt_cm,
                                   (double)FLT_EPSILON, &rec, &orth);
        }
        snprintf(msg, msg_sz, "recon=%.2g orth=%.2g (limit 10)", rec, orth);
        return val;

    case EIG_CASE_HETERO_RSVD_F32:
        *limit_out = 25.0;
        if (side == VS_OURS) {
            float *sp = (float *)st->f_w_ours.contents;
            if (corrupt) {
                sp[0] = NAN;
            }
            val = check_svd_100pct(st->m, st->n, st->rank, NULL, st->f_a_orig,
                                   NULL, sp, NULL,
                                   (const float *)st->f_u_ours.contents, 0,
                                   NULL, (const float *)st->f_vt_ours.contents,
                                   0, (double)FLT_EPSILON, &rec, &orth);
        } else {
            if (corrupt) {
                st->f_w_base[0] = NAN;
            }
            // r_u_mps stores row-major rank x m == col-major m x rank (u_cm = 1),
            // f_vt_base stores row-major rank x n (vt_cm = 0)!
            val = check_svd_100pct(st->m, st->n, st->rank, NULL, st->f_a_orig,
                                   NULL, st->f_w_base, NULL,
                                   (const float *)st->r_u_mps.contents, 1, NULL,
                                   st->f_vt_base, 0, (double)FLT_EPSILON, &rec,
                                   &orth);
        }
        snprintf(msg, msg_sz, "recon=%.2g orth=%.2g (limit 25)", rec, orth);
        return val;
    }
    *limit_out = 10.0;
    return INFINITY;
}

static bm_status vs_eigen_sample(void *vstate, int side, uint32_t calls,
                                 uint64_t *ns)
{
    vs_eigen_state *st = (vs_eigen_state *)vstate;
    uint64_t total = 0ull;
    for (uint32_t c = 0u; c < calls; c++) {
        restore_eigen_input(st, side);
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

static void vs_eigen_release(void *vstate)
{
    if (vstate == NULL) {
        return;
    }
    vs_eigen_state *st = (vs_eigen_state *)vstate;
    @autoreleasepool {
        bm_gpu_eigen_free(st->eng);
        free(st->d_a_orig);
        free(st->d_a_col_orig);
        free(st->d_a_ours);
        free(st->d_a_base);
        free(st->d_w_ours);
        free(st->d_w_base);
        free(st->d_u_ours);
        free(st->d_vt_ours);
        free(st->d_u_base);
        free(st->d_vt_base);
        free(st->d_work);
        free(st->iwork);
        free(st->isuppz);
        free(st->iwork_leg);
        free(st->f_a_orig);
        free(st->f_a_col_orig);
        free(st->f_a_base);
        free(st->f_w_base);
        free(st->f_u_base);
        free(st->f_vt_base);
        free(st->f_work);
        free(st->r_tau);
        free(st->r_bt_u);
        free(st->r_bt_vt);
        free(st->r_bt_s);
        free(st->r_qr_work);
        free(st->r_svd_work);
        free(st->r_svd_iwork);
        st->f_a_ours = nil;
        st->f_w_ours = nil;
        st->f_u_ours = nil;
        st->f_vt_ours = nil;
        st->r_a_mps = nil;
        st->r_omega_mps = nil;
        st->r_y_mps = nil;
        st->r_z_mps = nil;
        st->r_usm_mps = nil;
        st->r_u_mps = nil;
        st->mps_a = nil;
        st->mps_omega_t = nil;
        st->mps_y_t = nil;
        st->mps_z_t = nil;
        st->mps_usm_t = nil;
        st->mps_u_t = nil;
        st->mm_ao = nil;
        st->mm_atq = nil;
        st->mm_qu = nil;
        st->apple_ev = nil;
        st->queue = nil;
        st->dev = nil;
        free(st);
    }
}

static int eig_cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint64_t trial_eigen_base(vs_eigen_state *st, eig_base_kind bkind,
                                 int *ok_out)
{
    *ok_out = 0;
    restore_eigen_input(st, VS_BASE);
    const uint64_t t0 = bm_cpu_now_ns();
    if (run_base_once(st, bkind) != BM_OK) {
        return UINT64_MAX;
    }
    const uint64_t dt0 = bm_cpu_now_ns() - t0;
    double lim = 10.0;
    char tmp[160];
    double res = verify_eigen_side(st, VS_BASE, bkind, 0, &lim, tmp, sizeof tmp);
    if (!isfinite(res) || res > lim) {
        return UINT64_MAX;
    }
    *ok_out = 1;

    // For large slow candidates (> 200 ms per call), 1-2 trials avoids long setup.
    const int ntrials = (dt0 > 200000000ull) ? 1 : 3;
    uint64_t times[3] = {dt0, dt0, dt0};
    for (int t = 1; t < ntrials; t++) {
        restore_eigen_input(st, VS_BASE);
        const uint64_t ta = bm_cpu_now_ns();
        bm_status rc = run_base_once(st, bkind);
        const uint64_t dt = bm_cpu_now_ns() - ta;
        if (rc != BM_OK) {
            *ok_out = 0;
            return UINT64_MAX;
        }
        times[t] = dt;
    }
    qsort(times, (size_t)ntrials, sizeof times[0], eig_cmp_u64);
    return times[ntrials / 2];
}

static const char *base_kind_name(vs_eigen_state *st, eig_base_kind b)
{
    const int f64 = (st->kind == EIG_CASE_CPU_SYEVD_F64 ||
                     st->kind == EIG_CASE_CPU_GESVD_F64);
    switch (b) {
    case EIG_BASE_SYEVD_NEW:
        return f64 ? "dsyevd$NEW" : "ssyevd$NEW";
    case EIG_BASE_SYEVR_NEW:
        return f64 ? "dsyevr$NEW" : "ssyevr$NEW";
    case EIG_BASE_SYEV_NEW:
        return f64 ? "dsyev$NEW" : "ssyev$NEW";
    case EIG_BASE_SYEVD_2STAGE_NEW:
        return f64 ? "dsyevd_2st$NEW" : "ssyevd_2st$NEW";
    case EIG_BASE_SYEVD_LEG:
        return f64 ? "dsyevd_leg" : "ssyevd_leg";
    case EIG_BASE_GESDD_NEW:
        return f64 ? "dgesdd$NEW" : "sgesdd$NEW";
    case EIG_BASE_GESVD_NEW:
        return f64 ? "dgesvd$NEW" : "sgesvd$NEW";
    case EIG_BASE_GESVDQ_NEW:
        return f64 ? "dgesvdq$NEW" : "sgesvdq$NEW";
    case EIG_BASE_GESDD_LEG:
        return f64 ? "dgesdd_leg" : "sgesdd_leg";
    case EIG_BASE_RSVD_MPS_WAIT:
        return "mps.wait+lapack";
    case EIG_BASE_RSVD_MPS_EV:
        return "mps.ev+lapack";
    case EIG_BASE_RSVD_CBLAS:
        return "cblas+lapack";
    }
    return "unknown";
}

static int alloc_syevd_workspaces(vs_eigen_state *st, int is_f64)
{
    char jobz = 'V', uplo = 'L', range = 'A';
    __LAPACK_int N = (__LAPACK_int)st->n, m_found = 0, il = 0, iu = 0,
                 lw = -1, liw = -1, info = 0;
    size_t max_lw = (size_t)st->n * 64u + 1024u;
    size_t max_liw = (size_t)st->n * 10u + 128u;
    if (is_f64) {
        double wq = 0.0, vl = 0.0, vu = 0.0, abstol = 0.0;
        __LAPACK_int iwq = 0;
        dsyevd_(&jobz, &uplo, &N, NULL, &N, NULL, &wq, &lw, &iwq, &liw, &info);
        if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
        if (info == 0 && (size_t)iwq > max_liw) max_liw = (size_t)iwq;
        lw = -1; liw = -1; info = 0;
        dsyevr_(&jobz, &range, &uplo, &N, NULL, &N, &vl, &vu, &il, &iu,
                &abstol, &m_found, NULL, NULL, &N, NULL, &wq, &lw, &iwq, &liw,
                &info);
        if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
        if (info == 0 && (size_t)iwq > max_liw) max_liw = (size_t)iwq;
        lw = -1; info = 0;
        dsyev_(&jobz, &uplo, &N, NULL, &N, NULL, &wq, &lw, &info);
        if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
        max_lw += 64u;
        max_liw += 64u;
        st->d_lwork = (__LAPACK_int)max_lw;
        st->lwork_leg = (int)max_lw;
        st->liwork = (__LAPACK_int)max_liw;
        st->liwork_leg = (int)max_liw;
        st->d_work = (double *)malloc(max_lw * sizeof(double));
        st->iwork = (__LAPACK_int *)malloc(max_liw * sizeof(__LAPACK_int));
        st->iwork_leg = (int *)malloc(max_liw * sizeof(int));
        st->isuppz =
            (__LAPACK_int *)malloc((size_t)(2u * st->n + 4u) * sizeof(__LAPACK_int));
        return st->d_work && st->iwork && st->iwork_leg && st->isuppz;
    } else {
        float wq = 0.0f, vl = 0.0f, vu = 0.0f, abstol = 0.0f;
        __LAPACK_int iwq = 0;
        ssyevd_(&jobz, &uplo, &N, NULL, &N, NULL, &wq, &lw, &iwq, &liw, &info);
        if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
        if (info == 0 && (size_t)iwq > max_liw) max_liw = (size_t)iwq;
        lw = -1; liw = -1; info = 0;
        ssyevr_(&jobz, &range, &uplo, &N, NULL, &N, &vl, &vu, &il, &iu,
                &abstol, &m_found, NULL, NULL, &N, NULL, &wq, &lw, &iwq, &liw,
                &info);
        if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
        if (info == 0 && (size_t)iwq > max_liw) max_liw = (size_t)iwq;
        lw = -1; info = 0;
        ssyev_(&jobz, &uplo, &N, NULL, &N, NULL, &wq, &lw, &info);
        if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
        max_lw += 64u;
        max_liw += 64u;
        st->f_lwork = (__LAPACK_int)max_lw;
        st->f_lwork_leg = (int)max_lw;
        st->liwork = (__LAPACK_int)max_liw;
        st->liwork_leg = (int)max_liw;
        st->f_work = (float *)malloc(max_lw * sizeof(float));
        st->iwork = (__LAPACK_int *)malloc(max_liw * sizeof(__LAPACK_int));
        st->iwork_leg = (int *)malloc(max_liw * sizeof(int));
        st->isuppz =
            (__LAPACK_int *)malloc((size_t)(2u * st->n + 4u) * sizeof(__LAPACK_int));
        return st->f_work && st->iwork && st->iwork_leg && st->isuppz;
    }
}

static int alloc_gesvd_workspaces(vs_eigen_state *st, int is_f64)
{
    char jobz = 'S';
    __LAPACK_int M = (__LAPACK_int)st->m, N = (__LAPACK_int)st->n,
                 K = (__LAPACK_int)st->k, lw = -1, info = 0;
    size_t max_lw = (size_t)(st->m + st->n) * 64u + 1024u;
    size_t max_liw = (size_t)(8u * st->k + st->n + 64u);
    if (is_f64) {
        double wq = 0.0;
        dgesdd_(&jobz, &M, &N, NULL, &M, NULL, NULL, &M, NULL, &K, &wq, &lw,
                NULL, &info);
        if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
        lw = -1; info = 0;
        dgesvd_(&jobz, &jobz, &M, &N, NULL, &M, NULL, NULL, &M, NULL, &K, &wq,
                &lw, &info);
        if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
        if (st->m >= st->n) {
            char joba = 'H', jobp = 'N', jobr = 'N', jobu = 'S', jobv = 'A';
            __LAPACK_int numrank = 0, iwq = 0, liwq = -1, lwq = -1, lrwq = -1;
            double rwq = 0.0;
            dgesvdq_(&joba, &jobp, &jobr, &jobu, &jobv, &M, &N, NULL, &M, NULL,
                     NULL, &M, NULL, &N, &numrank, &iwq, &liwq, &wq, &lwq, &rwq,
                     &lrwq, &info);
            if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
            if (info == 0 && (size_t)iwq > max_liw) max_liw = (size_t)iwq;
        }
        max_lw += 64u;
        st->d_lwork = (__LAPACK_int)max_lw;
        st->lwork_leg = (int)max_lw;
        st->liwork = (__LAPACK_int)max_liw;
        st->liwork_leg = (int)max_liw;
        st->d_work = (double *)malloc(max_lw * sizeof(double));
        st->iwork = (__LAPACK_int *)malloc(max_liw * sizeof(__LAPACK_int));
        st->iwork_leg = (int *)malloc(max_liw * sizeof(int));
        return st->d_work && st->iwork && st->iwork_leg;
    } else {
        float wq = 0.0f;
        sgesdd_(&jobz, &M, &N, NULL, &M, NULL, NULL, &M, NULL, &K, &wq, &lw,
                NULL, &info);
        if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
        lw = -1; info = 0;
        sgesvd_(&jobz, &jobz, &M, &N, NULL, &M, NULL, NULL, &M, NULL, &K, &wq,
                &lw, &info);
        if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
        if (st->m >= st->n) {
            char joba = 'H', jobp = 'N', jobr = 'N', jobu = 'S', jobv = 'A';
            __LAPACK_int numrank = 0, iwq = 0, liwq = -1, lwq = -1, lrwq = -1;
            float rwq = 0.0f;
            sgesvdq_(&joba, &jobp, &jobr, &jobu, &jobv, &M, &N, NULL, &M, NULL,
                     NULL, &M, NULL, &N, &numrank, &iwq, &liwq, &wq, &lwq, &rwq,
                     &lrwq, &info);
            if (info == 0 && (size_t)wq > max_lw) max_lw = (size_t)wq;
            if (info == 0 && (size_t)iwq > max_liw) max_liw = (size_t)iwq;
        }
        max_lw += 64u;
        st->f_lwork = (__LAPACK_int)max_lw;
        st->f_lwork_leg = (int)max_lw;
        st->liwork = (__LAPACK_int)max_liw;
        st->liwork_leg = (int)max_liw;
        st->f_work = (float *)malloc(max_lw * sizeof(float));
        st->iwork = (__LAPACK_int *)malloc(max_liw * sizeof(__LAPACK_int));
        st->iwork_leg = (int *)malloc(max_liw * sizeof(int));
        return st->f_work && st->iwork && st->iwork_leg;
    }
}

static int alloc_rsvd_apple(vs_eigen_state *st)
{
    const uint32_t m = st->m, n = st->n, ell = st->ell, rank = st->rank;
    st->r_a_mps = [st->dev newBufferWithLength:(size_t)m * n * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    st->r_omega_mps =
        [st->dev newBufferWithLength:(size_t)n * ell * sizeof(float)
                             options:MTLResourceStorageModeShared];
    st->r_y_mps = [st->dev newBufferWithLength:(size_t)m * ell * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    st->r_z_mps = [st->dev newBufferWithLength:(size_t)n * ell * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    st->r_usm_mps =
        [st->dev newBufferWithLength:(size_t)rank * ell * sizeof(float)
                             options:MTLResourceStorageModeShared];
    st->r_u_mps = [st->dev newBufferWithLength:(size_t)rank * m * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    if (!st->r_a_mps || !st->r_omega_mps || !st->r_y_mps || !st->r_z_mps ||
        !st->r_usm_mps || !st->r_u_mps) {
        return 0;
    }
    memcpy(st->r_a_mps.contents, st->f_a_orig, (size_t)m * n * sizeof(float));

    MPSMatrixDescriptor *d_a =
        [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                              columns:n
                                             rowBytes:(NSUInteger)n * 4u
                                             dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *d_ot =
        [MPSMatrixDescriptor matrixDescriptorWithRows:ell
                                              columns:n
                                             rowBytes:(NSUInteger)n * 4u
                                             dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *d_yt =
        [MPSMatrixDescriptor matrixDescriptorWithRows:ell
                                              columns:m
                                             rowBytes:(NSUInteger)m * 4u
                                             dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *d_zt =
        [MPSMatrixDescriptor matrixDescriptorWithRows:ell
                                              columns:n
                                             rowBytes:(NSUInteger)n * 4u
                                             dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *d_usmt =
        [MPSMatrixDescriptor matrixDescriptorWithRows:rank
                                              columns:ell
                                             rowBytes:(NSUInteger)ell * 4u
                                             dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *d_ut =
        [MPSMatrixDescriptor matrixDescriptorWithRows:rank
                                              columns:m
                                             rowBytes:(NSUInteger)m * 4u
                                             dataType:MPSDataTypeFloat32];

    st->mps_a = [[MPSMatrix alloc] initWithBuffer:st->r_a_mps descriptor:d_a];
    st->mps_omega_t =
        [[MPSMatrix alloc] initWithBuffer:st->r_omega_mps descriptor:d_ot];
    st->mps_y_t = [[MPSMatrix alloc] initWithBuffer:st->r_y_mps descriptor:d_yt];
    st->mps_z_t = [[MPSMatrix alloc] initWithBuffer:st->r_z_mps descriptor:d_zt];
    st->mps_usm_t =
        [[MPSMatrix alloc] initWithBuffer:st->r_usm_mps descriptor:d_usmt];
    st->mps_u_t = [[MPSMatrix alloc] initWithBuffer:st->r_u_mps descriptor:d_ut];

    // Y^T (ell x m) = Omega^T (ell x n) * A^T (n x m)
    st->mm_ao = [[MPSMatrixMultiplication alloc] initWithDevice:st->dev
                                                  transposeLeft:NO
                                                 transposeRight:YES
                                                     resultRows:ell
                                                  resultColumns:m
                                                interiorColumns:n
                                                          alpha:1.0
                                                           beta:0.0];
    // Z^T (ell x n) = Q^T (ell x m) * A (m x n)
    st->mm_atq = [[MPSMatrixMultiplication alloc] initWithDevice:st->dev
                                                   transposeLeft:NO
                                                  transposeRight:NO
                                                      resultRows:ell
                                                   resultColumns:n
                                                 interiorColumns:m
                                                           alpha:1.0
                                                            beta:0.0];
    // U^T (rank x m) = U_sm^T (rank x ell) * Q^T (ell x m)
    st->mm_qu = [[MPSMatrixMultiplication alloc] initWithDevice:st->dev
                                                  transposeLeft:NO
                                                 transposeRight:NO
                                                     resultRows:rank
                                                  resultColumns:m
                                                interiorColumns:ell
                                                          alpha:1.0
                                                           beta:0.0];

    // $NEWLAPACK sgeqrf_ / sorgqr_ / sgesdd_ workspaces
    __LAPACK_int M = (__LAPACK_int)m, N = (__LAPACK_int)n,
                 E = (__LAPACK_int)ell, lw = -1, info = 0;
    float wq = 0.0f;
    size_t qr_lw = (size_t)ell * 64u + 1024u;
    sgeqrf_(&M, &E, NULL, &M, NULL, &wq, &lw, &info);
    if (info == 0 && (size_t)wq > qr_lw) qr_lw = (size_t)wq;
    lw = -1; info = 0;
    sorgqr_(&M, &E, &E, NULL, &M, NULL, &wq, &lw, &info);
    if (info == 0 && (size_t)wq > qr_lw) qr_lw = (size_t)wq;
    lw = -1; info = 0;
    sgeqrf_(&N, &E, NULL, &N, NULL, &wq, &lw, &info);
    if (info == 0 && (size_t)wq > qr_lw) qr_lw = (size_t)wq;
    lw = -1; info = 0;
    sorgqr_(&N, &E, &E, NULL, &N, NULL, &wq, &lw, &info);
    if (info == 0 && (size_t)wq > qr_lw) qr_lw = (size_t)wq;
    st->r_qr_lwork = (__LAPACK_int)(qr_lw + 64u);

    char jobz = 'S';
    lw = -1; info = 0;
    sgesdd_(&jobz, &N, &E, NULL, &N, NULL, NULL, &N, NULL, &E, &wq, &lw, NULL,
            &info);
    size_t svd_lw = (info == 0 && wq > 1.0f) ? (size_t)wq + 64u
                                             : (size_t)(n + ell) * 64u + 1024u;
    st->r_svd_lwork = (__LAPACK_int)svd_lw;

    st->r_tau = (float *)malloc((size_t)ell * sizeof(float));
    st->r_bt_u = (float *)malloc((size_t)n * ell * sizeof(float));
    st->r_bt_vt = (float *)malloc((size_t)ell * ell * sizeof(float));
    st->r_bt_s = (float *)malloc((size_t)ell * sizeof(float));
    st->r_qr_work = (float *)malloc((size_t)st->r_qr_lwork * sizeof(float));
    st->r_svd_work = (float *)malloc((size_t)st->r_svd_lwork * sizeof(float));
    st->r_svd_iwork =
        (__LAPACK_int *)malloc((size_t)(8u * ell + 16u) * sizeof(__LAPACK_int));
    return st->r_tau && st->r_bt_u && st->r_bt_vt && st->r_bt_s &&
           st->r_qr_work && st->r_svd_work && st->r_svd_iwork;
}

bm_status vs_eigen_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    eig_case_kind kind;
    int expected_dims = 1;
    if (strcmp(request->name, "cpu.syevd.f64") == 0) {
        kind = EIG_CASE_CPU_SYEVD_F64;
        expected_dims = 1;
    } else if (strcmp(request->name, "cpu.gesvd.f64") == 0) {
        kind = EIG_CASE_CPU_GESVD_F64;
        expected_dims = 2;
    } else if (strcmp(request->name, "gpu.syevd.f32") == 0) {
        kind = EIG_CASE_GPU_SYEVD_F32;
        expected_dims = 1;
    } else if (strcmp(request->name, "eigen.hetero.syevd.f32") == 0) {
        kind = EIG_CASE_HETERO_SYEVD_F32;
        expected_dims = 1;
    } else if (strcmp(request->name, "eigen.hetero.gesvd.f32") == 0) {
        kind = EIG_CASE_HETERO_GESVD_F32;
        expected_dims = 2;
    } else if (strcmp(request->name, "eigen.hetero.rsvd.f32") == 0) {
        kind = EIG_CASE_HETERO_RSVD_F32;
        expected_dims = 3;
    } else {
        snprintf(message, message_size, "unknown eigen case: %s",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != expected_dims) {
        snprintf(message, message_size, "%s expects %d dimension(s), got %d",
                 request->name, expected_dims, request->dim_count);
        return BM_ERR_ARG;
    }

    vs_eigen_state *st = (vs_eigen_state *)calloc(1u, sizeof(vs_eigen_state));
    if (st == NULL) {
        snprintf(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->corrupt = request->corrupt;
    st->seed = 94949494ull;
    if (expected_dims == 1) {
        st->m = (uint32_t)request->dims[0];
        st->n = st->m;
        st->k = st->m;
    } else if (expected_dims == 2) {
        st->m = (uint32_t)request->dims[0];
        st->n = (uint32_t)request->dims[1];
        st->k = st->m < st->n ? st->m : st->n;
    } else {
        st->m = (uint32_t)request->dims[0];
        st->n = (uint32_t)request->dims[1];
        st->rank = (uint32_t)request->dims[2];
        st->k = st->m < st->n ? st->m : st->n;
        st->oversample = 16u;
        st->power_iters = 2u;
        st->ell = (st->rank + st->oversample < st->k)
                      ? (st->rank + st->oversample)
                      : st->k;
        if (st->rank == 0u || st->rank > st->k) {
            snprintf(message, message_size, "invalid rank %u for %ux%u",
                     st->rank, st->m, st->n);
            vs_eigen_release(st);
            return BM_ERR_ARG;
        }
    }
    if (st->m == 0u || st->n == 0u) {
        snprintf(message, message_size, "zero dimension");
        vs_eigen_release(st);
        return BM_ERR_ARG;
    }

    st->leg_dsyevd = (legacy_dsyevd_fn)dlsym(RTLD_DEFAULT, "dsyevd_");
    st->leg_ssyevd = (legacy_ssyevd_fn)dlsym(RTLD_DEFAULT, "ssyevd_");
    st->leg_dgesdd = (legacy_dgesdd_fn)dlsym(RTLD_DEFAULT, "dgesdd_");
    st->leg_sgesdd = (legacy_sgesdd_fn)dlsym(RTLD_DEFAULT, "sgesdd_");
    st->sym_dsyevd_2stage = (new_dsyevd_2stage_fn)dlsym(
        RTLD_DEFAULT, "dsyevd_2stage_$NEWLAPACK");
    st->sym_ssyevd_2stage = (new_ssyevd_2stage_fn)dlsym(
        RTLD_DEFAULT, "ssyevd_2stage_$NEWLAPACK");

    @autoreleasepool {
        if (kind == EIG_CASE_CPU_SYEVD_F64) {
            const size_t nn = (size_t)st->n * st->n;
            st->d_a_orig = (double *)malloc(nn * sizeof(double));
            st->d_a_ours = (double *)malloc(nn * sizeof(double));
            st->d_a_base = (double *)malloc(nn * sizeof(double));
            st->d_u_base = (double *)malloc(nn * sizeof(double));
            st->d_w_ours = (double *)malloc((size_t)st->n * sizeof(double));
            st->d_w_base = (double *)malloc((size_t)st->n * sizeof(double));
            if (!st->d_a_orig || !st->d_a_ours || !st->d_a_base ||
                !st->d_u_base || !st->d_w_ours || !st->d_w_base ||
                !alloc_syevd_workspaces(st, 1)) {
                snprintf(message, message_size, "out of memory");
                vs_eigen_release(st);
                return BM_ERR_MEMORY;
            }
            fill_sym_f64(st->d_a_orig, st->n, 0x9401ULL);
            pair->flops = (10.0 / 3.0) * (double)st->n * (double)st->n * (double)st->n;
            pair->bytes = 2.0 * (double)nn * sizeof(double);
        } else if (kind == EIG_CASE_CPU_GESVD_F64) {
            const size_t mn = (size_t)st->m * st->n;
            const size_t mk = (size_t)st->m * st->k;
            const size_t kn = (size_t)st->k * st->n;
            const size_t nn_vt = (size_t)st->n * st->n > kn ? (size_t)st->n * st->n : kn;
            st->d_a_orig = (double *)malloc(mn * sizeof(double));
            st->d_a_col_orig = (double *)malloc(mn * sizeof(double));
            st->d_a_ours = (double *)malloc(mn * sizeof(double));
            st->d_a_base = (double *)malloc(mn * sizeof(double));
            st->d_w_ours = (double *)malloc((size_t)st->k * sizeof(double));
            st->d_w_base = (double *)malloc((size_t)st->k * sizeof(double));
            st->d_u_ours = (double *)malloc(mk * sizeof(double));
            st->d_vt_ours = (double *)malloc(kn * sizeof(double));
            st->d_u_base = (double *)malloc(mk * sizeof(double));
            st->d_vt_base = (double *)malloc(nn_vt * sizeof(double));
            if (!st->d_a_orig || !st->d_a_col_orig || !st->d_a_ours ||
                !st->d_a_base || !st->d_w_ours || !st->d_w_base ||
                !st->d_u_ours || !st->d_vt_ours || !st->d_u_base ||
                !st->d_vt_base || !alloc_gesvd_workspaces(st, 1)) {
                snprintf(message, message_size, "out of memory");
                vs_eigen_release(st);
                return BM_ERR_MEMORY;
            }
            fill_rect_f64(st->d_a_orig, st->d_a_col_orig, st->m, st->n,
                          0x9402ULL);
            const double big = (double)(st->m > st->n ? st->m : st->n);
            const double sml = (double)st->k;
            pair->flops = 4.0 * big * sml * sml + 8.0 * sml * sml * sml;
            pair->bytes = (double)(mn + mk + kn) * sizeof(double);
        } else {
            // Metal GPU / HETERO FP32 cases
            st->dev = MTLCreateSystemDefaultDevice();
            if (st->dev == nil) {
                snprintf(message, message_size, "no Metal device");
                vs_eigen_release(st);
                return BM_ERR_METAL;
            }
            st->queue = [st->dev newCommandQueue];
            st->apple_ev = [st->dev newSharedEvent];
            if (st->queue == nil || st->apple_ev == nil) {
                snprintf(message, message_size, "Metal queue creation failed");
                vs_eigen_release(st);
                return BM_ERR_METAL;
            }
            bm_eigen_mode mode = (kind == EIG_CASE_GPU_SYEVD_F32)
                                     ? BM_EIGEN_GPU
                                     : BM_EIGEN_HETERO;
            bm_status est = bm_gpu_eigen_create(
                (__bridge void *)st->dev, (__bridge void *)st->queue, mode,
                &st->eng, message, message_size);
            if (est != BM_OK) {
                vs_eigen_release(st);
                return est;
            }

            if (kind == EIG_CASE_GPU_SYEVD_F32 ||
                kind == EIG_CASE_HETERO_SYEVD_F32) {
                const size_t nn = (size_t)st->n * st->n;
                st->f_a_orig = (float *)malloc(nn * sizeof(float));
                st->f_a_base = (float *)malloc(nn * sizeof(float));
                st->f_u_base = (float *)malloc(nn * sizeof(float));
                st->f_w_base = (float *)malloc((size_t)st->n * sizeof(float));
                st->f_a_ours = [st->dev
                    newBufferWithLength:nn * sizeof(float)
                                options:MTLResourceStorageModeShared];
                st->f_w_ours = [st->dev
                    newBufferWithLength:(size_t)st->n * sizeof(float)
                                options:MTLResourceStorageModeShared];
                if (!st->f_a_orig || !st->f_a_base || !st->f_u_base ||
                    !st->f_w_base || !st->f_a_ours || !st->f_w_ours ||
                    !alloc_syevd_workspaces(st, 0)) {
                    snprintf(message, message_size, "out of memory");
                    vs_eigen_release(st);
                    return BM_ERR_MEMORY;
                }
                fill_sym_f32(st->f_a_orig, st->n, 0x9403ULL);
                pair->flops = (10.0 / 3.0) * (double)st->n * (double)st->n *
                              (double)st->n;
                pair->bytes = 2.0 * (double)nn * sizeof(float);
            } else if (kind == EIG_CASE_HETERO_GESVD_F32) {
                const size_t mn = (size_t)st->m * st->n;
                const size_t mk = (size_t)st->m * st->k;
                const size_t kn = (size_t)st->k * st->n;
                const size_t nn_vt =
                    (size_t)st->n * st->n > kn ? (size_t)st->n * st->n : kn;
                st->f_a_orig = (float *)malloc(mn * sizeof(float));
                st->f_a_col_orig = (float *)malloc(mn * sizeof(float));
                st->f_a_base = (float *)malloc(mn * sizeof(float));
                st->f_w_base = (float *)malloc((size_t)st->k * sizeof(float));
                st->f_u_base = (float *)malloc(mk * sizeof(float));
                st->f_vt_base = (float *)malloc(nn_vt * sizeof(float));
                st->f_a_ours = [st->dev
                    newBufferWithLength:mn * sizeof(float)
                                options:MTLResourceStorageModeShared];
                st->f_w_ours = [st->dev
                    newBufferWithLength:(size_t)st->k * sizeof(float)
                                options:MTLResourceStorageModeShared];
                st->f_u_ours = [st->dev
                    newBufferWithLength:mk * sizeof(float)
                                options:MTLResourceStorageModeShared];
                st->f_vt_ours = [st->dev
                    newBufferWithLength:kn * sizeof(float)
                                options:MTLResourceStorageModeShared];
                if (!st->f_a_orig || !st->f_a_col_orig || !st->f_a_base ||
                    !st->f_w_base || !st->f_u_base || !st->f_vt_base ||
                    !st->f_a_ours || !st->f_w_ours || !st->f_u_ours ||
                    !st->f_vt_ours || !alloc_gesvd_workspaces(st, 0)) {
                    snprintf(message, message_size, "out of memory");
                    vs_eigen_release(st);
                    return BM_ERR_MEMORY;
                }
                fill_rect_f32(st->f_a_orig, st->f_a_col_orig, st->m, st->n,
                              0x9404ULL);
                const double big = (double)(st->m > st->n ? st->m : st->n);
                const double sml = (double)st->k;
                pair->flops = 4.0 * big * sml * sml + 8.0 * sml * sml * sml;
                pair->bytes = (double)(mn + mk + kn) * sizeof(float);
            } else {
                // EIG_CASE_HETERO_RSVD_F32
                const size_t mn = (size_t)st->m * st->n;
                const size_t mr = (size_t)st->m * st->rank;
                const size_t rn = (size_t)st->rank * st->n;
                st->f_a_orig = (float *)malloc(mn * sizeof(float));
                st->f_w_base =
                    (float *)malloc((size_t)st->rank * sizeof(float));
                st->f_vt_base = (float *)malloc(rn * sizeof(float));
                st->f_a_ours = [st->dev
                    newBufferWithLength:mn * sizeof(float)
                                options:MTLResourceStorageModeShared];
                st->f_w_ours = [st->dev
                    newBufferWithLength:(size_t)st->rank * sizeof(float)
                                options:MTLResourceStorageModeShared];
                st->f_u_ours = [st->dev
                    newBufferWithLength:mr * sizeof(float)
                                options:MTLResourceStorageModeShared];
                st->f_vt_ours = [st->dev
                    newBufferWithLength:rn * sizeof(float)
                                options:MTLResourceStorageModeShared];
                if (!st->f_a_orig || !st->f_w_base || !st->f_vt_base ||
                    !st->f_a_ours || !st->f_w_ours || !st->f_u_ours ||
                    !st->f_vt_ours ||
                    !fill_lowrank_f32(st->f_a_orig, st->m, st->n, st->rank,
                                      0x9405ULL) ||
                    !alloc_rsvd_apple(st)) {
                    snprintf(message, message_size, "out of memory");
                    vs_eigen_release(st);
                    return BM_ERR_MEMORY;
                }
                memcpy(st->f_a_ours.contents, st->f_a_orig, mn * sizeof(float));
                const double n_gemms = (double)(2u * st->power_iters + 2u);
                pair->flops = n_gemms * 2.0 * (double)st->m * (double)st->n *
                                  (double)st->ell +
                              2.0 * (double)st->m * (double)st->rank *
                                  (double)st->ell;
                pair->bytes = (n_gemms * (double)mn + (double)(mr + rn)) *
                              sizeof(float);
            }
        }

        // Candidate selection for Apple baseline (cached per (kind,m,n,rank)
        // across sweeps within one bm vs process so large shapes do not re-run
        // redundant multi-second candidate trials 10x!).
        typedef struct {
            int valid;
            eig_case_kind kind;
            uint32_t m, n, rank;
            eig_base_kind best_b;
            char trials[192];
        } eig_trial_cache_entry;
        static eig_trial_cache_entry g_trial_cache[32];

        int cache_hit = 0;
        for (size_t ci = 0u; ci < 32u; ci++) {
            if (g_trial_cache[ci].valid && g_trial_cache[ci].kind == kind &&
                g_trial_cache[ci].m == st->m && g_trial_cache[ci].n == st->n &&
                g_trial_cache[ci].rank == st->rank) {
                st->base_kind = g_trial_cache[ci].best_b;
                snprintf(pair->base_call, sizeof pair->base_call, "%s",
                         base_kind_name(st, st->base_kind));
                snprintf(pair->trials, sizeof pair->trials, "%s",
                         g_trial_cache[ci].trials);
                cache_hit = 1;
                break;
            }
        }

        if (!cache_hit) {
            eig_base_kind cands[5];
            int ncands = 0;
            const uint32_t max_mn = st->m > st->n ? st->m : st->n;
            if (kind == EIG_CASE_CPU_SYEVD_F64 ||
                kind == EIG_CASE_GPU_SYEVD_F32 ||
                kind == EIG_CASE_HETERO_SYEVD_F32) {
                cands[ncands++] = EIG_BASE_SYEVD_NEW;
                cands[ncands++] = EIG_BASE_SYEVR_NEW;
                if (max_mn <= 1024u) {
                    cands[ncands++] = EIG_BASE_SYEV_NEW;
                }
                cands[ncands++] = EIG_BASE_SYEVD_2STAGE_NEW;
                cands[ncands++] = EIG_BASE_SYEVD_LEG;
            } else if (kind == EIG_CASE_CPU_GESVD_F64 ||
                       kind == EIG_CASE_HETERO_GESVD_F32) {
                cands[ncands++] = EIG_BASE_GESDD_NEW;
                if (max_mn <= 1024u) {
                    cands[ncands++] = EIG_BASE_GESVD_NEW;
                }
                if (st->m >= st->n) {
                    cands[ncands++] = EIG_BASE_GESVDQ_NEW;
                }
                cands[ncands++] = EIG_BASE_GESDD_LEG;
            } else {
                cands[ncands++] = EIG_BASE_RSVD_MPS_WAIT;
                cands[ncands++] = EIG_BASE_RSVD_MPS_EV;
                cands[ncands++] = EIG_BASE_RSVD_CBLAS;
            }

            uint64_t best_ns = UINT64_MAX;
            eig_base_kind best_b = cands[0];
            int any_ok = 0;
            size_t tpos = 0u;
            for (int ci = 0; ci < ncands; ci++) {
                int ok = 0;
                uint64_t ns = trial_eigen_base(st, cands[ci], &ok);
                const char *cname = base_kind_name(st, cands[ci]);
                if (ok) {
                    if (tpos < sizeof(pair->trials) - 1u) {
                        int w = snprintf(pair->trials + tpos,
                                         sizeof(pair->trials) - tpos,
                                         "%s%s=%.2fms", tpos > 0u ? " " : "",
                                         cname, (double)ns * 1e-6);
                        if (w > 0) {
                            tpos += (size_t)w;
                            if (tpos >= sizeof(pair->trials)) {
                                tpos = sizeof(pair->trials) - 1u;
                            }
                        }
                    }
                    if (ns < best_ns) {
                        best_ns = ns;
                        best_b = cands[ci];
                        any_ok = 1;
                    }
                }
            }
            if (!any_ok) {
                snprintf(message, message_size,
                         "no Apple baseline candidate passed verification");
                vs_eigen_release(st);
                return BM_ERR_GPU;
            }
            st->base_kind = best_b;
            snprintf(pair->base_call, sizeof pair->base_call, "%s",
                     base_kind_name(st, best_b));
            for (size_t ci = 0u; ci < 32u; ci++) {
                if (!g_trial_cache[ci].valid) {
                    g_trial_cache[ci].valid = 1;
                    g_trial_cache[ci].kind = kind;
                    g_trial_cache[ci].m = st->m;
                    g_trial_cache[ci].n = st->n;
                    g_trial_cache[ci].rank = st->rank;
                    g_trial_cache[ci].best_b = best_b;
                    snprintf(g_trial_cache[ci].trials,
                             sizeof g_trial_cache[ci].trials, "%s",
                             pair->trials);
                    break;
                }
            }
        }

        // Final verified run of BOTH sides on fresh inputs (with --corrupt hook)
        restore_eigen_input(st, VS_BASE);
        bm_status brc = run_base_once(st, st->base_kind);
        if (brc != BM_OK) {
            snprintf(message, message_size, "base run failed (%d)", brc);
            vs_eigen_release(st);
            return brc;
        }
        double blim = 10.0;
        double bres =
            verify_eigen_side(st, VS_BASE, st->base_kind,
                              request->corrupt == VS_BASE, &blim,
                              pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
        pair->check_pass[VS_BASE] = isfinite(bres) && bres <= blim;

        restore_eigen_input(st, VS_OURS);
        bm_status orc = run_ours_once(st);
        if (orc != BM_OK) {
            snprintf(message, message_size, "ours run failed (%d)", orc);
            vs_eigen_release(st);
            return orc;
        }
        double olim = 10.0;
        double ores =
            verify_eigen_side(st, VS_OURS, st->base_kind,
                              request->corrupt == VS_OURS, &olim,
                              pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        pair->check_pass[VS_OURS] = isfinite(ores) && ores <= olim;

        pair->state = st;
        pair->sample = vs_eigen_sample;
        pair->release = vs_eigen_release;
        pair->calls = 1u;
        return BM_OK;
    }
}
