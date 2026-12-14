// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_LAPACK_H
#define BAREMETAL_LAPACK_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Floating-point element precision for dense linear algebra solvers.
typedef enum bm_lapack_dtype {
    BM_LAPACK_F32 = 0,
    BM_LAPACK_F64 = 1,
} bm_lapack_dtype;

// Active triangle for symmetric and triangular matrices.
typedef enum bm_lapack_uplo {
    BM_LAPACK_LOWER = 0,
    BM_LAPACK_UPPER = 1,
} bm_lapack_uplo;

// Side on which a triangular matrix multiplies X in TRSM.
typedef enum bm_lapack_side {
    BM_LAPACK_LEFT = 0,
    BM_LAPACK_RIGHT = 1,
} bm_lapack_side;

// Matrix transpose flag for TRSM and GETRS.
typedef enum bm_lapack_trans {
    BM_LAPACK_NO_TRANS = 0,
    BM_LAPACK_TRANS = 1,
} bm_lapack_trans;

// Diagonal assumption for triangular matrices in TRSM.
typedef enum bm_lapack_diag {
    BM_LAPACK_NON_UNIT = 0,
    BM_LAPACK_UNIT = 1,
} bm_lapack_diag;

// Execution placement for bm_gpu_lapack.
typedef enum bm_lapack_exec {
    BM_LAPACK_AUTO = 0,
    BM_LAPACK_GPU = 1,
    BM_LAPACK_CPU = 2,
    BM_LAPACK_HETERO = 3,
} bm_lapack_exec;

// ---------------------------------------------------------------------------
// CPU SME2 FMOPA / FMOPA.D + ARM64 NEON Dense Linear Algebra Solvers
// ---------------------------------------------------------------------------
// All matrices are stored in row-major order with leading dimensions lda >=
// columns(A) and ldb >= columns(B). Passing threads == 0 selects the thread
// count automatically (both SME2 matrix engines plus performance-core NEON
// helpers for panel packing, row swaps, and leaf triangular solves).
//
// Factorization status (*info, optional — may be NULL):
//   0      factorization succeeded
//   k > 0  1-based leading minor k is not positive-definite (POTRF), or
//          1-based diagonal factor U(k-1, k-1) is exactly zero (GETRF)
//
// Pivot convention (GETRF / GETRS):
//   ipiv has length min(m, n) and stores 0-based row indices ipiv[i] >= i
//   indicating that row i was interchanged with row ipiv[i] at step i.

// Solves op(A) * X = alpha * B (BM_LAPACK_LEFT) or X * op(A) = alpha * B
// (BM_LAPACK_RIGHT) in place in B (m x n), where A is a triangular matrix of
// order m (LEFT) or n (RIGHT).
bm_status bm_cpu_strsm(bm_lapack_side side, bm_lapack_uplo uplo,
                       bm_lapack_trans trans, bm_lapack_diag diag, size_t m,
                       size_t n, float alpha, const float *a, size_t lda,
                       float *b, size_t ldb, uint32_t threads);

bm_status bm_cpu_dtrsm(bm_lapack_side side, bm_lapack_uplo uplo,
                       bm_lapack_trans trans, bm_lapack_diag diag, size_t m,
                       size_t n, double alpha, const double *a, size_t lda,
                       double *b, size_t ldb, uint32_t threads);

// Computes the Cholesky factorization of a symmetric positive-definite n x n
// matrix A in place: A = L * L^T (BM_LAPACK_LOWER) or A = U^T * U
// (BM_LAPACK_UPPER). The strictly opposite triangle is never modified.
bm_status bm_cpu_spotrf(bm_lapack_uplo uplo, size_t n, float *a, size_t lda,
                        int32_t *info, uint32_t threads);

bm_status bm_cpu_dpotrf(bm_lapack_uplo uplo, size_t n, double *a, size_t lda,
                        int32_t *info, uint32_t threads);

// Solves A * X = B in place in B (n x nrhs) using a Cholesky factor produced
// by bm_cpu_spotrf / bm_cpu_dpotrf.
bm_status bm_cpu_spotrs(bm_lapack_uplo uplo, size_t n, size_t nrhs,
                        const float *a, size_t lda, float *b, size_t ldb,
                        uint32_t threads);

bm_status bm_cpu_dpotrs(bm_lapack_uplo uplo, size_t n, size_t nrhs,
                        const double *a, size_t lda, double *b, size_t ldb,
                        uint32_t threads);

// Computes the LU factorization with partial pivoting P * A = L * U of an
// m x n matrix A in place, storing 1-diagonal lower L below the diagonal, U on and
// above the diagonal, and 0-based row swap indices in ipiv[min(m, n)]. On an
// exact zero pivot at column k, records the first 1-based *info = k + 1 and
// completes factorization of the remaining columns.
bm_status bm_cpu_sgetrf(size_t m, size_t n, float *a, size_t lda,
                        int32_t *ipiv, int32_t *info, uint32_t threads);

bm_status bm_cpu_dgetrf(size_t m, size_t n, double *a, size_t lda,
                        int32_t *ipiv, int32_t *info, uint32_t threads);

// Solves op(A) * X = B in place in B (n x nrhs) using an LU factorization and
// 0-based pivot vector produced by bm_cpu_sgetrf / bm_cpu_dgetrf.
bm_status bm_cpu_sgetrs(bm_lapack_trans trans, size_t n, size_t nrhs,
                        const float *a, size_t lda, const int32_t *ipiv,
                        float *b, size_t ldb, uint32_t threads);

bm_status bm_cpu_dgetrs(bm_lapack_trans trans, size_t n, size_t nrhs,
                        const double *a, size_t lda, const int32_t *ipiv,
                        double *b, size_t ldb, uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (GPU + CPU SME2 Lookahead) FP32 Solver Engine
// ---------------------------------------------------------------------------

typedef struct bm_gpu_lapack bm_gpu_lapack;

// Reports whether (dtype, exec) is supported on this engine. Returns
// BM_ERR_UNSUPPORTED for BM_LAPACK_F64 on BM_LAPACK_GPU or BM_LAPACK_HETERO.
bm_status bm_gpu_lapack_supports(bm_lapack_dtype dtype, bm_lapack_exec exec);

// Creates a Metal GPU / whole-machine FP32 solver handle backed purely by
// custom Metal shaders and baremetal CPU SME2/NEON kernels. device and queue
// are bridged id<MTLDevice> and id<MTLCommandQueue> handles; either or both
// may be NULL to use the default Metal device and a new command queue.
bm_status bm_gpu_lapack_create(void *device, void *queue, bm_lapack_exec exec,
                               bm_gpu_lapack **out, char *message,
                               size_t message_size);

// Releases a solver handle created by bm_gpu_lapack_create. Passing NULL is a
// no-op.
void bm_gpu_lapack_free(bm_gpu_lapack *eng);

// Sets an explicit GPU trailing-update share in (0, 1] for BM_LAPACK_HETERO,
// or restores automatic GPU/CPU split calibration when gpu_frac <= 0.
bm_status bm_gpu_lapack_set_split(bm_gpu_lapack *eng, float gpu_frac);

// Solves op(A) * X = alpha * B or X * op(A) = alpha * B in place in b_buf.
// Byte offsets a_off and b_off must be 4-byte aligned. Rejects
// MTLStorageModePrivate buffers with BM_ERR_ARG on BM_LAPACK_CPU and
// BM_LAPACK_HETERO. Thread-safe across concurrent callers sharing eng.
bm_status bm_gpu_lapack_strsm(bm_gpu_lapack *eng, bm_lapack_side side,
                              bm_lapack_uplo uplo, bm_lapack_trans trans,
                              bm_lapack_diag diag, size_t m, size_t n,
                              float alpha, void *a_buf, size_t a_off,
                              size_t lda, void *b_buf, size_t b_off,
                              size_t ldb);

// Encodes pure Metal GPU FP32 TRSM into a caller-supplied MTLCommandBuffer
// with zero host waits. Accepts both MTLStorageModePrivate and
// MTLStorageModeShared buffers.
bm_status bm_gpu_lapack_strsm_encode(bm_gpu_lapack *eng, void *command_buffer,
                                     bm_lapack_side side, bm_lapack_uplo uplo,
                                     bm_lapack_trans trans,
                                     bm_lapack_diag diag, size_t m, size_t n,
                                     float alpha, void *a_buf, size_t a_off,
                                     size_t lda, void *b_buf, size_t b_off,
                                     size_t ldb);

// Computes FP32 Cholesky factorization in place in a_buf. Supports pure GPU
// (including MTLStorageModePrivate buffers), pure CPU SME2, and whole-machine
// zero-copy GPU + CPU SME2 lookahead (BM_LAPACK_HETERO / BM_LAPACK_AUTO).
bm_status bm_gpu_lapack_spotrf(bm_gpu_lapack *eng, bm_lapack_uplo uplo,
                               size_t n, void *a_buf, size_t a_off, size_t lda,
                               int32_t *info);

// Solves A * X = B in place in b_buf using a Cholesky factor in a_buf.
bm_status bm_gpu_lapack_spotrs(bm_gpu_lapack *eng, bm_lapack_uplo uplo,
                               size_t n, size_t nrhs, void *a_buf,
                               size_t a_off, size_t lda, void *b_buf,
                               size_t b_off, size_t ldb);

// Computes FP32 LU factorization with partial pivoting P * A = L * U in place
// in a_buf, writing 0-based pivot indices to host array ipiv[min(m, n)].
bm_status bm_gpu_lapack_sgetrf(bm_gpu_lapack *eng, size_t m, size_t n,
                               void *a_buf, size_t a_off, size_t lda,
                               int32_t *ipiv, int32_t *info);

// Solves op(A) * X = B in place in b_buf using an LU factor in a_buf and
// 0-based host pivot array ipiv[n].
bm_status bm_gpu_lapack_sgetrs(bm_gpu_lapack *eng, bm_lapack_trans trans,
                               size_t n, size_t nrhs, void *a_buf,
                               size_t a_off, size_t lda, const int32_t *ipiv,
                               void *b_buf, size_t b_off, size_t ldb);

#ifdef __cplusplus
}
#endif

#endif
