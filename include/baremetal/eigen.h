// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_EIGEN_H
#define BAREMETAL_EIGEN_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Floating-point element precision for symmetric eigensolvers and SVD.
typedef enum bm_eigen_dtype {
    BM_EIGEN_F32 = 0,
    BM_EIGEN_F64 = 1,
} bm_eigen_dtype;

// Active input triangle for symmetric matrices. Only the active triangle is
// read; entries in the opposite triangle are never inspected.
typedef enum bm_eigen_uplo {
    BM_EIGEN_LOWER = 0,
    BM_EIGEN_UPPER = 1,
} bm_eigen_uplo;

// Output mode for eigendecomposition and exact SVD.
typedef enum bm_eigen_job {
    BM_EIGEN_VALUES_ONLY = 0,
    BM_EIGEN_VECTORS = 1,
} bm_eigen_job;

// Execution placement for bm_gpu_eigen.
typedef enum bm_eigen_mode {
    BM_EIGEN_AUTO = 0,
    BM_EIGEN_GPU = 1,
    BM_EIGEN_CPU = 2,
    BM_EIGEN_HETERO = 3,
} bm_eigen_mode;

// ---------------------------------------------------------------------------
// CPU SME2 + ARM64 NEON 2-Stage SYEVD, Exact GESVD, and Randomized RSVD
// ---------------------------------------------------------------------------
// All matrices are stored in row-major order with leading dimensions
// lda >= n (SYEVD / GESVD / RSVD), ldu >= k (GESVD) or ldu >= rank (RSVD),
// and ldvt >= n. Passing threads == 0 selects the optimal thread schedule
// automatically; threads past BM_SME_MAX_THREADS returns BM_ERR_RANGE.

// Computes all eigenvalues (and optionally orthonormal eigenvectors) of an
// n x n real symmetric matrix A via 2-stage successive band reduction,
// cache-resident bulge chasing, Gu-Eisenstat tridiagonal divide-and-conquer,
// and blocked Level-3 back-transformation.
//
// Only the active triangle specified by uplo is read. On return:
//   - w[0..n-1] holds eigenvalues in ascending order w[0] <= ... <= w[n-1].
//   - When job == BM_EIGEN_VECTORS, A is overwritten with orthonormal
//     eigenvectors stored in columns (row-major n x n, stride lda) satisfying
//     A_orig * Q = Q * diag(w) and Q^T * Q = I.
//   - When job == BM_EIGEN_VALUES_ONLY, A is used as workspace and destroyed.
bm_status bm_cpu_eigen_dsyevd(bm_eigen_job job, bm_eigen_uplo uplo, uint32_t n,
                              double *a, uint32_t lda, double *w,
                              uint32_t threads);

bm_status bm_cpu_eigen_ssyevd(bm_eigen_job job, bm_eigen_uplo uplo, uint32_t n,
                              float *a, uint32_t lda, float *w,
                              uint32_t threads);

// Computes the exact singular value decomposition A = U * diag(s) * V^T of an
// m x n real matrix A with k = min(m, n) via QR-first reduction for tall/wide
// matrices and 2-stage bidiagonalization + bidiagonal divide-and-conquer for
// square and near-square matrices (never forming normal equations A^T * A).
//
// On return:
//   - s[0..k-1] holds singular values in descending non-negative order.
//   - When job == BM_EIGEN_VECTORS, u (m x k, ldu >= k) holds orthonormal left
//     singular vectors and vt (k x n, ldvt >= n) holds orthonormal right
//     singular vectors in rows.
//   - When job == BM_EIGEN_VALUES_ONLY, u and vt may be NULL.
//   - A is used as workspace and destroyed.
bm_status bm_cpu_eigen_dgesvd(bm_eigen_job job, uint32_t m, uint32_t n,
                              double *a, uint32_t lda, double *s, double *u,
                              uint32_t ldu, double *vt, uint32_t ldvt,
                              uint32_t threads);

bm_status bm_cpu_eigen_sgesvd(bm_eigen_job job, uint32_t m, uint32_t n,
                              float *a, uint32_t lda, float *s, float *u,
                              uint32_t ldu, float *vt, uint32_t ldvt,
                              uint32_t threads);

// Computes a deterministic Halko-Martinsson-Tropp randomized rank-r SVD
// approximation A ~= U * diag(s) * V^T of an m x n real matrix A without
// modifying A, using oversampling p (sketch width ell = min(r + p, min(m, n))),
// q stabilized subspace power iterations, and deterministic Gaussian test
// matrix seeded by seed.
//
// On return:
//   - s[0..rank-1] holds approximate singular values in descending order.
//   - u (m x rank, ldu >= rank) and vt (rank x n, ldvt >= n) hold orthonormal
//     left and right singular vectors.
bm_status bm_cpu_eigen_drsvd(uint32_t m, uint32_t n, uint32_t rank,
                             uint32_t oversample, uint32_t power_iters,
                             uint64_t seed, const double *a, uint32_t lda,
                             double *u, uint32_t ldu, double *s, double *vt,
                             uint32_t ldvt, uint32_t threads);

bm_status bm_cpu_eigen_srsvd(uint32_t m, uint32_t n, uint32_t rank,
                             uint32_t oversample, uint32_t power_iters,
                             uint64_t seed, const float *a, uint32_t lda,
                             float *u, uint32_t ldu, float *s, float *vt,
                             uint32_t ldvt, uint32_t threads);

#ifdef __cplusplus
}
#endif

#endif
