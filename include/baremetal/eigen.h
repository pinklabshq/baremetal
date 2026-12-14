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

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (GPU + CPU SME2) FP32 SYEVD, GESVD, and RSVD
// ---------------------------------------------------------------------------

typedef struct bm_gpu_eigen bm_gpu_eigen;

// Reports whether (dtype, mode) is supported. Returns BM_ERR_UNSUPPORTED for
// BM_EIGEN_F64 on BM_EIGEN_GPU or BM_EIGEN_HETERO, and BM_ERR_ARG for invalid
// enum values.
bm_status bm_gpu_eigen_supports(bm_eigen_dtype dtype, bm_eigen_mode mode);

// Creates a thread-safe Metal GPU / whole-machine FP32 eigensolver and SVD
// engine backed purely by custom Metal shaders and baremetal CPU SME2/NEON
// kernels. device and queue are bridged id<MTLDevice> and id<MTLCommandQueue>
// handles. When device == NULL and queue != NULL, the device is derived from
// queue; when both are non-NULL and queue.device != device, returns BM_ERR_ARG.
bm_status bm_gpu_eigen_create(void *device, void *queue, bm_eigen_mode mode,
                              bm_gpu_eigen **out, char *message,
                              size_t message_size);

// Releases an engine handle created by bm_gpu_eigen_create. NULL is a no-op.
void bm_gpu_eigen_free(bm_gpu_eigen *eng);

// Sets an explicit GPU workload fraction in (0, 1] for BM_EIGEN_HETERO, or
// restores automatic split scheduling when gpu_frac <= 0. Rejects non-finite
// values or gpu_frac > 1 with BM_ERR_ARG.
bm_status bm_gpu_eigen_set_split(bm_gpu_eigen *eng, float gpu_frac);

// Computes FP32 symmetric eigendecomposition on Metal buffers a_buf (n x n,
// stride lda >= n) and w_buf (n floats). Only the active triangle specified by
// uplo is read. Rejects MTLStorageModePrivate buffers with BM_ERR_ARG on
// BM_EIGEN_CPU and BM_EIGEN_HETERO across every active buffer slot; accepts
// MTLStorageModePrivate on BM_EIGEN_GPU and BM_EIGEN_AUTO. If gpu_ns_out is
// non-NULL, stores GPU execution nanoseconds (0.0 on pure CPU execution).
bm_status bm_gpu_eigen_ssyevd(bm_gpu_eigen *eng, bm_eigen_job job,
                              bm_eigen_uplo uplo, uint32_t n, void *a_buf,
                              uint32_t lda, void *w_buf, double *gpu_ns_out);

// Computes FP32 exact thin singular value decomposition A = U * diag(s) * V^T
// on Metal buffers a_buf (m x n, lda >= n), s_buf (k = min(m, n) floats), and
// when job == BM_EIGEN_VECTORS, u_buf (m x k, ldu >= k) and vt_buf (k x n,
// ldvt >= n). u_buf and vt_buf may be NULL when job == BM_EIGEN_VALUES_ONLY.
bm_status bm_gpu_eigen_sgesvd(bm_gpu_eigen *eng, bm_eigen_job job, uint32_t m,
                              uint32_t n, void *a_buf, uint32_t lda,
                              void *s_buf, void *u_buf, uint32_t ldu,
                              void *vt_buf, uint32_t ldvt, double *gpu_ns_out);

// Computes FP32 deterministic Halko-Martinsson-Tropp randomized rank-r SVD on
// Metal buffers without modifying a_buf (m x n, lda >= n), writing u_buf
// (m x rank, ldu >= rank), s_buf (rank floats), and vt_buf (rank x n,
// ldvt >= n).
bm_status bm_gpu_eigen_srsvd(bm_gpu_eigen *eng, uint32_t m, uint32_t n,
                             uint32_t rank, uint32_t oversample,
                             uint32_t power_iters, uint64_t seed, void *a_buf,
                             uint32_t lda, void *u_buf, uint32_t ldu,
                             void *s_buf, void *vt_buf, uint32_t ldvt,
                             double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
