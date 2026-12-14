// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_QR_H
#define BAREMETAL_QR_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Floating-point element precision for orthogonal factorizations and least
// squares.
typedef enum bm_qr_dtype {
    BM_QR_F32 = 0,
    BM_QR_F64 = 1,
} bm_qr_dtype;

// Execution placement for bm_gpu_qr.
typedef enum bm_qr_mode {
    BM_QR_AUTO = 0,
    BM_QR_GPU = 1,
    BM_QR_CPU = 2,
    BM_QR_HETERO = 3,
} bm_qr_mode;

// Orthogonal factor application mode for ORMQR (C <- Q * C or C <- Q^T * C).
typedef enum bm_qr_trans {
    BM_QR_NO_TRANS = 0,
    BM_QR_TRANS = 1,
} bm_qr_trans;

// ---------------------------------------------------------------------------
// CPU SME2 + ARM64 NEON Blocked Compact-WY QR, ORMQR, GELS, and TSQR
// ---------------------------------------------------------------------------
// All matrices are stored in row-major order with leading dimensions lda >=
// columns(A), ldc >= nrhs, ldb >= nrhs, ldr >= n, and ldx >= nrhs.
// Passing threads == 0 selects the thread count automatically; threads past
// BM_SME_MAX_THREADS returns BM_ERR_RANGE.
//
// Householder storage convention (GEQRF / ORMQR):
//   For an m x n matrix A with k = min(m, n), GEQRF overwrites the upper
//   trapezoid (i <= j) with R and stores the subdiagonal entries of the k
//   elementary Householder reflectors v_j (implicit 1-diagonal v_j[j] = 1)
//   in the strictly lower trapezoid (i > j) of columns 0..k-1, with scalar
//   factors tau[0..k-1] so that H_j = I - tau[j] * v_j * v_j^T and
//   Q = H_0 * H_1 * ... * H_{k-1}.

// Computes the blocked Compact-WY Householder QR factorization A = Q * R in
// place for an m x n matrix A (square m == n, tall m > n, or wide m < n).
// Returns BM_OK, BM_ERR_ARG (null pointers, zero m/n, lda < n), BM_ERR_RANGE
// (threads > BM_SME_MAX_THREADS or size_t overflow), or BM_ERR_MEMORY.
bm_status bm_cpu_qr_dgeqrf(uint32_t m, uint32_t n, double *a, uint32_t lda,
                           double *tau, uint32_t threads);

bm_status bm_cpu_qr_sgeqrf(uint32_t m, uint32_t n, float *a, uint32_t lda,
                           float *tau, uint32_t threads);

// Multiplies an m x nrhs matrix C in place from the left by the orthogonal
// matrix Q (BM_QR_NO_TRANS) or Q^T (BM_QR_TRANS) represented by k <= m
// Householder reflectors stored in the lower trapezoid of A (m x k, lda >= k)
// and scalar factors tau[0..k-1]. k == 0 is a valid identity no-op.
bm_status bm_cpu_qr_dormqr(bm_qr_trans trans, uint32_t m, uint32_t nrhs,
                           uint32_t k, const double *a, uint32_t lda,
                           const double *tau, double *c, uint32_t ldc,
                           uint32_t threads);

bm_status bm_cpu_qr_sormqr(bm_qr_trans trans, uint32_t m, uint32_t nrhs,
                           uint32_t k, const float *a, uint32_t lda,
                           const float *tau, float *c, uint32_t ldc,
                           uint32_t threads);

// Solves the overdetermined (m >= n) linear least-squares problem
//   min_X ||A * X - B||_F
// via Householder QR factorization (GEQRF/TSQR) + orthogonal projection +
// backward-stable triangular solve (never normal equations A^T A).
// Overwrites A with factorization workspace and writes the n x nrhs solution X
// into the top n rows of B (m x nrhs, ldb >= nrhs). Returns BM_ERR_ARG for
// m < n or invalid arguments, and BM_ERR_RANGE if R has a zero or non-finite
// diagonal entry (rank-deficient / singular system).
bm_status bm_cpu_qr_dgels(uint32_t m, uint32_t n, uint32_t nrhs, double *a,
                          uint32_t lda, double *b, uint32_t ldb,
                          uint32_t threads);

bm_status bm_cpu_qr_sgels(uint32_t m, uint32_t n, uint32_t nrhs, float *a,
                          uint32_t lda, float *b, uint32_t ldb,
                          uint32_t threads);

// Communication-avoiding Tall-Skinny QR (TSQR) for m >= n matrices. Reads A
// (m x n, lda >= n) without modifying it and writes the canonical n x n
// upper-triangular factor R (non-negative diagonal, exact zeros below the
// diagonal, satisfying R^T R = A^T A to machine precision) into r_out
// (ldr >= n). Returns BM_ERR_ARG for m < n or invalid arguments.
bm_status bm_cpu_qr_tsqr_f64(uint32_t m, uint32_t n, const double *a,
                             uint32_t lda, double *r_out, uint32_t ldr,
                             uint32_t threads);

bm_status bm_cpu_qr_tsqr_f32(uint32_t m, uint32_t n, const float *a,
                             uint32_t lda, float *r_out, uint32_t ldr,
                             uint32_t threads);

// Communication-avoiding Tall-Skinny QR least-squares solver for m >= n.
// Solves min_X ||A * X - B||_F without modifying A (m x n) or B (m x nrhs),
// writing the n x nrhs solution X into x (ldx >= nrhs). Returns BM_ERR_ARG
// for m < n or invalid arguments, and BM_ERR_RANGE if R is singular.
bm_status bm_cpu_qr_tsqr_gels_f64(uint32_t m, uint32_t n, uint32_t nrhs,
                                  const double *a, uint32_t lda,
                                  const double *b, uint32_t ldb, double *x,
                                  uint32_t ldx, uint32_t threads);

bm_status bm_cpu_qr_tsqr_gels_f32(uint32_t m, uint32_t n, uint32_t nrhs,
                                  const float *a, uint32_t lda, const float *b,
                                  uint32_t ldb, float *x, uint32_t ldx,
                                  uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (GPU + CPU SME2 Lookahead) FP32 QR & TSQR Engine
// ---------------------------------------------------------------------------

typedef struct bm_gpu_qr bm_gpu_qr;

// Reports whether (dtype, mode) is supported. Returns BM_ERR_UNSUPPORTED for
// BM_QR_F64 on BM_QR_GPU or BM_QR_HETERO, and BM_ERR_ARG for invalid enums.
bm_status bm_gpu_qr_supports(bm_qr_dtype dtype, bm_qr_mode mode);

// Creates a thread-safe Metal GPU / whole-machine FP32 QR engine handle backed
// purely by custom Metal shaders and baremetal CPU SME2/NEON kernels. device
// and queue are bridged id<MTLDevice> and id<MTLCommandQueue> handles; either
// or both may be NULL to use the default Metal device and a new command queue.
bm_status bm_gpu_qr_create(void *device, void *queue, bm_qr_mode mode,
                           bm_gpu_qr **out, char *message, size_t message_size);

// Releases an engine handle created by bm_gpu_qr_create. Passing NULL is a
// no-op.
void bm_gpu_qr_free(bm_gpu_qr *eng);

// Sets an explicit GPU trailing-update column fraction in (0, 1] for
// BM_QR_HETERO, or restores automatic split calibration when gpu_frac <= 0.
bm_status bm_gpu_qr_set_split(bm_gpu_qr *eng, float gpu_frac);

// Computes FP32 Householder QR factorization A = Q * R in place in a_buf
// (m x n, stride lda >= n), writing min(m, n) reflector weights into tau_buf.
// Rejects MTLStorageModePrivate buffers with BM_ERR_ARG on BM_QR_CPU and
// BM_QR_HETERO across every active buffer slot. Accepts MTLStorageModePrivate
// on BM_QR_GPU and BM_QR_AUTO. If gpu_ns_out is non-NULL, stores GPU execution
// nanoseconds (0.0 when executed purely on CPU). Thread-safe across callers.
bm_status bm_gpu_qr_sgeqrf(bm_gpu_qr *eng, uint32_t m, uint32_t n, void *a_buf,
                           uint32_t lda, void *tau_buf, double *gpu_ns_out);

// Applies Q (BM_QR_NO_TRANS) or Q^T (BM_QR_TRANS) from the left in place to
// c_buf (m x nrhs, ldc >= nrhs) using k <= m reflectors stored in a_buf
// (m x k, lda >= k) and tau_buf (k floats). k == 0 is a valid identity no-op.
bm_status bm_gpu_qr_sormqr(bm_gpu_qr *eng, bm_qr_trans trans, uint32_t m,
                           uint32_t nrhs, uint32_t k, void *a_buf, uint32_t lda,
                           void *tau_buf, void *c_buf, uint32_t ldc,
                           double *gpu_ns_out);

// Solves the overdetermined (m >= n) FP32 least-squares problem
//   min_X ||A * X - B||_F
// in place, overwriting a_buf and writing the n x nrhs solution X into the top
// n rows of b_buf (m x nrhs, ldb >= nrhs). Returns BM_ERR_ARG for m < n or
// invalid / private-on-CPU/HETERO buffers, and BM_ERR_RANGE if R is singular.
bm_status bm_gpu_qr_sgels(bm_gpu_qr *eng, uint32_t m, uint32_t n, uint32_t nrhs,
                          void *a_buf, uint32_t lda, void *b_buf, uint32_t ldb,
                          double *gpu_ns_out);

// Communication-avoiding FP32 Tall-Skinny QR (TSQR) for m >= n matrices. Reads
// a_buf (m x n, lda >= n) without modifying it and writes the canonical n x n
// upper-triangular factor R (non-negative diagonal, exact zeros below the
// diagonal) into r_buf (ldr >= n).
bm_status bm_gpu_qr_tsqr_f32(bm_gpu_qr *eng, uint32_t m, uint32_t n,
                             void *a_buf, uint32_t lda, void *r_buf,
                             uint32_t ldr, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
