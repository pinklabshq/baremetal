// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_TENSOR_H
#define BAREMETAL_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal N-D tensor algebra engine across 10-core ARM64 NEON
// and Dual-SME2 CPU, Metal GPU (MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution:
//   1. General 1D..8D strided tensor permute / transpose in FP32, FP16, FP64
//      with automatic contiguous-axis collapse.
//   2. Batched and broadcast strided GEMM (C[b] = alpha * op(A[b]) * op(B[b])
//      + beta * C[b], stride_a/stride_b == 0 broadcasts across batch) in FP32,
//      FP16 (strict FP32 accumulation), and FP64.
//   3. Multi-index tensor contraction / einsum via zero-copy stride folding
//      or fused tiled pack-on-the-fly contraction in FP32 and FP64.
//   4. Fused mode-n Tensor-Matrix Product (TTM: Y = X x_mode U) and single-
//      pass 3D MTTKRP (modes 0, 1, 2) without materializing unfolded tensors
//      or explicit Khatri-Rao products in DRAM.

#define BM_TENSOR_MAX_THREADS 16u
#define BM_TENSOR_MAX_NDIM 8u

typedef enum bm_tensor_mode {
    BM_TENSOR_AUTO = 0,
    BM_TENSOR_GPU = 1,
    BM_TENSOR_CPU = 2,
    BM_TENSOR_HETERO = 3
} bm_tensor_mode;

typedef enum bm_tensor_dtype {
    BM_TENSOR_F32 = 0,
    BM_TENSOR_F16 = 1,
    BM_TENSOR_F64 = 2
} bm_tensor_dtype;

// ---------------------------------------------------------------------------
// 1. General 1D..8D Tensor Permute & Transpose
// ---------------------------------------------------------------------------
// Output shape satisfies out_shape[d] = shape[perm[d]] for d in [0, ndim).
// When all entries of in_strides are 0, input is tightly packed C-order
// row-major; otherwise in_strides gives explicit element strides for each
// input axis (0 allowed on broadcast or size-1 axes).
// When all entries of out_strides are 0, output is tightly packed C-order
// row-major for out_shape; otherwise out_strides gives explicit injective
// element strides for each output axis.

typedef struct bm_tensor_permute_desc {
    uint32_t ndim;
    uint32_t shape[BM_TENSOR_MAX_NDIM];
    uint32_t perm[BM_TENSOR_MAX_NDIM];
    uint64_t in_strides[BM_TENSOR_MAX_NDIM];
    uint64_t out_strides[BM_TENSOR_MAX_NDIM];
} bm_tensor_permute_desc;

bm_status bm_tensor_permute_desc_check(const bm_tensor_permute_desc *desc);

// Computes the exact required element spans (1 + max accessed offset) for the
// input and output buffers described by desc.
bm_status bm_tensor_permute_spans(const bm_tensor_permute_desc *desc,
                                  uint64_t *in_elems_out,
                                  uint64_t *out_elems_out);

// ---------------------------------------------------------------------------
// 2. Batched & Broadcast Strided GEMM
// ---------------------------------------------------------------------------
// For each b in [0, batch):
//   C[b] = alpha * op(A[b]) * op(B[b]) + beta * C[b]
// where op(A[b]) is [m, k], op(B[b]) is [k, n], and C[b] is [m, n].
//   trans_a == 0: A[b] stored row-major [m, k] with stride lda (>= k; 0 -> k)
//   trans_a != 0: A[b] stored row-major [k, m] with stride lda (>= m; 0 -> m)
//   trans_b == 0: B[b] stored row-major [k, n] with stride ldb (>= n; 0 -> n)
//   trans_b != 0: B[b] stored row-major [n, k] with stride ldb (>= k; 0 -> k)
//   C[b] stored row-major [m, n] with stride ldc (>= n; 0 -> n)
//   stride_a == 0 broadcasts A[0] across all batches; stride_b == 0 broadcasts
//   B[0] across all batches. For batch > 1, stride_c == 0 selects tightly
//   packed m * eff_ldc; explicit stride_c must keep output matrices disjoint.
//   When beta == 0.0, C is never read prior to writing.

typedef struct bm_tensor_bmm_desc {
    uint32_t batch;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t trans_a;
    uint32_t trans_b;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint64_t stride_a;
    uint64_t stride_b;
    uint64_t stride_c;
    double alpha;
    double beta;
} bm_tensor_bmm_desc;

bm_status bm_tensor_bmm_desc_check(const bm_tensor_bmm_desc *desc);

bm_status bm_tensor_bmm_spans(const bm_tensor_bmm_desc *desc,
                              uint64_t *a_elems_out, uint64_t *b_elems_out,
                              uint64_t *c_elems_out);

// ---------------------------------------------------------------------------
// 3. Fused Multi-Index Tensor Contraction / Einsum
// ---------------------------------------------------------------------------
// Computes C = alpha * contract(A, B) + beta * C on tightly packed row-major
// tensors A (ndim_a, shape_a) and B (ndim_b, shape_b) producing C (ndim_c).
// axes_a, axes_b, axes_c carry arbitrary distinct uint32_t axis labels (e.g.
// ASCII 'b','i','j' or integer IDs):
//   - Label in A, B, and C: batch axis (matched extents)
//   - Label in A and B, not C: contracted axis (matched extents, summed)
//   - Label in A and C, not B: free-A axis
//   - Label in B and C, not A: free-B axis
// Each label appears at most once within A, within B, and within C; every
// input axis must appear in C or in the other input; every output axis must
// appear in A or B. ndim_c == 0 denotes a 1-element scalar output.
// batch_axes and contract_axes may be left 0 (auto-derived) or set explicitly
// to enforce the expected counts.

typedef struct bm_tensor_contract_desc {
    uint32_t ndim_a;
    uint32_t ndim_b;
    uint32_t ndim_c;
    uint32_t shape_a[BM_TENSOR_MAX_NDIM];
    uint32_t shape_b[BM_TENSOR_MAX_NDIM];
    uint32_t axes_a[BM_TENSOR_MAX_NDIM];
    uint32_t axes_b[BM_TENSOR_MAX_NDIM];
    uint32_t axes_c[BM_TENSOR_MAX_NDIM];
    uint32_t batch_axes;
    uint32_t contract_axes;
    double alpha;
    double beta;
} bm_tensor_contract_desc;

bm_status bm_tensor_contract_desc_check(const bm_tensor_contract_desc *desc);

bm_status bm_tensor_contract_spans(const bm_tensor_contract_desc *desc,
                                   uint64_t *a_elems_out, uint64_t *b_elems_out,
                                   uint64_t *c_elems_out,
                                   uint32_t shape_c_out[BM_TENSOR_MAX_NDIM]);

// ---------------------------------------------------------------------------
// 4. Fused Mode-n Tensor-Matrix Product (TTM) & 3D MTTKRP
// ---------------------------------------------------------------------------
// TTM: Y = X x_mode U
//   X: row-major [I_0, ..., I_{ndim-1}] (ndim in [1, BM_TENSOR_MAX_NDIM])
//   U: row-major [rank, I_mode]
//   Y: row-major [I_0, ..., I_{mode-1}, rank, I_{mode+1}, ..., I_{ndim-1}]
//   Y[o, r, j] = sum_{k=0}^{I_mode-1} U[r, k] * X[o, k, j]

typedef struct bm_tensor_ttm_desc {
    uint32_t ndim;
    uint32_t shape[BM_TENSOR_MAX_NDIM];
    uint32_t mode;
    uint32_t rank;
} bm_tensor_ttm_desc;

bm_status bm_tensor_ttm_desc_check(const bm_tensor_ttm_desc *desc);

bm_status bm_tensor_ttm_spans(const bm_tensor_ttm_desc *desc,
                              uint64_t *x_elems_out, uint64_t *u_elems_out,
                              uint64_t *y_elems_out);

// 3D MTTKRP on row-major X [dim0, dim1, dim2] with rank R >= 1:
//   mode == 0: f1 = B [dim1, R], f2 = C [dim2, R], out = M [dim0, R]
//              M[i, r] = sum_{j,k} X[i, j, k] * B[j, r] * C[k, r]
//   mode == 1: f1 = A [dim0, R], f2 = C [dim2, R], out = M [dim1, R]
//              M[j, r] = sum_{i,k} X[i, j, k] * A[i, r] * C[k, r]
//   mode == 2: f1 = A [dim0, R], f2 = B [dim1, R], out = M [dim2, R]
//              M[k, r] = sum_{i,j} X[i, j, k] * A[i, r] * B[j, r]

typedef struct bm_tensor_mttkrp_desc {
    uint32_t dim0;
    uint32_t dim1;
    uint32_t dim2;
    uint32_t rank;
    uint32_t mode;
} bm_tensor_mttkrp_desc;

bm_status bm_tensor_mttkrp_desc_check(const bm_tensor_mttkrp_desc *desc);

bm_status bm_tensor_mttkrp_spans(const bm_tensor_mttkrp_desc *desc,
                                 uint64_t *x_elems_out, uint64_t *f1_elems_out,
                                 uint64_t *f2_elems_out,
                                 uint64_t *out_elems_out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core ARM64 NEON & Dual-SME2)
// threads == 0 selects automatic sizing; threads > BM_TENSOR_MAX_THREADS
// returns BM_ERR_RANGE. IEEE-754 binary16 tensors are passed as uint16_t.
// Safe for concurrent callers.
// ---------------------------------------------------------------------------

bm_status bm_cpu_tensor_permute_f32(const bm_tensor_permute_desc *desc,
                                    const float *in, float *out,
                                    uint32_t threads);

bm_status bm_cpu_tensor_permute_f16(const bm_tensor_permute_desc *desc,
                                    const uint16_t *in, uint16_t *out,
                                    uint32_t threads);

bm_status bm_cpu_tensor_permute_f64(const bm_tensor_permute_desc *desc,
                                    const double *in, double *out,
                                    uint32_t threads);

bm_status bm_cpu_tensor_bmm_f32(const bm_tensor_bmm_desc *desc, const float *a,
                                const float *b, float *c, uint32_t threads);

bm_status bm_cpu_tensor_bmm_f16(const bm_tensor_bmm_desc *desc,
                                const uint16_t *a, const uint16_t *b,
                                uint16_t *c, uint32_t threads);

bm_status bm_cpu_tensor_bmm_f64(const bm_tensor_bmm_desc *desc, const double *a,
                                const double *b, double *c, uint32_t threads);

bm_status bm_cpu_tensor_contract_f32(const bm_tensor_contract_desc *desc,
                                     const float *a, const float *b, float *c,
                                     uint32_t threads);

bm_status bm_cpu_tensor_contract_f64(const bm_tensor_contract_desc *desc,
                                     const double *a, const double *b,
                                     double *c, uint32_t threads);

bm_status bm_cpu_tensor_ttm_f32(const bm_tensor_ttm_desc *desc, const float *x,
                                const float *u, float *y, uint32_t threads);

bm_status bm_cpu_tensor_mttkrp_f32(const bm_tensor_mttkrp_desc *desc,
                                   const float *x, const float *f1,
                                   const float *f2, float *out,
                                   uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core Dual-SME2/NEON) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_tensor bm_gpu_tensor;

// Creates a thread-safe Metal GPU and whole-machine tensor engine. Either or
// both of device and queue may be NULL; passing both requires queue.device ==
// device (else BM_ERR_ARG). Shaders compile at runtime under MTLMathModeSafe
// into a per-device cached MTLLibrary.
bm_status bm_gpu_tensor_create(void *device, void *queue, bm_tensor_mode mode,
                               bm_gpu_tensor **out, char *message,
                               size_t message_size);

// Releases all Metal resources and scratch pools owned by eng. Accepts NULL.
void bm_gpu_tensor_free(bm_gpu_tensor *eng);

// Configures the GPU work fraction for BM_TENSOR_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores automatic
// adaptive balancing, and any non-finite or out-of-range value returns
// BM_ERR_ARG.
bm_status bm_gpu_tensor_set_split(bm_gpu_tensor *eng, float gpu_frac);

// Composable single-command-buffer GPU encoders (zero host waits). Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with element-aligned
// byte offsets (4 B for FP32, 2 B for FP16, 8 B for FP64). Recycle temporary
// scratch via a per-slot MTLSharedEvent pool.
bm_status bm_gpu_tensor_permute_f32_encode(bm_gpu_tensor *eng,
                                           void *command_buffer,
                                           const bm_tensor_permute_desc *desc,
                                           void *in_buf, size_t in_off,
                                           void *out_buf, size_t out_off);

bm_status bm_gpu_tensor_permute_f16_encode(bm_gpu_tensor *eng,
                                           void *command_buffer,
                                           const bm_tensor_permute_desc *desc,
                                           void *in_buf, size_t in_off,
                                           void *out_buf, size_t out_off);

bm_status bm_gpu_tensor_permute_f64_encode(bm_gpu_tensor *eng,
                                           void *command_buffer,
                                           const bm_tensor_permute_desc *desc,
                                           void *in_buf, size_t in_off,
                                           void *out_buf, size_t out_off);

bm_status bm_gpu_tensor_bmm_f32_encode(bm_gpu_tensor *eng, void *command_buffer,
                                       const bm_tensor_bmm_desc *desc,
                                       void *a_buf, size_t a_off, void *b_buf,
                                       size_t b_off, void *c_buf, size_t c_off);

bm_status bm_gpu_tensor_bmm_f16_encode(bm_gpu_tensor *eng, void *command_buffer,
                                       const bm_tensor_bmm_desc *desc,
                                       void *a_buf, size_t a_off, void *b_buf,
                                       size_t b_off, void *c_buf, size_t c_off);

bm_status bm_gpu_tensor_contract_f32_encode(bm_gpu_tensor *eng,
                                            void *command_buffer,
                                            const bm_tensor_contract_desc *desc,
                                            void *a_buf, size_t a_off,
                                            void *b_buf, size_t b_off,
                                            void *c_buf, size_t c_off);

bm_status bm_gpu_tensor_ttm_f32_encode(bm_gpu_tensor *eng, void *command_buffer,
                                       const bm_tensor_ttm_desc *desc,
                                       void *x_buf, size_t x_off, void *u_buf,
                                       size_t u_off, void *y_buf, size_t y_off);

bm_status bm_gpu_tensor_mttkrp_f32_encode(bm_gpu_tensor *eng,
                                          void *command_buffer,
                                          const bm_tensor_mttkrp_desc *desc,
                                          void *x_buf, size_t x_off,
                                          void *f1_buf, size_t f1_off,
                                          void *f2_buf, size_t f2_off,
                                          void *out_buf, size_t out_off);

// Blocking execution APIs honoring the mode chosen at bm_gpu_tensor_create.
// Strictly reject MTLStorageModePrivate buffers (BM_ERR_ARG) on every active
// buffer slot when mode is BM_TENSOR_CPU or BM_TENSOR_HETERO; BM_TENSOR_AUTO
// routes private buffers to GPU for GPU-native ops. FP64 arithmetic ops
// (bmm_f64, contract_f64) execute on Dual-SME2 CPU under BM_TENSOR_CPU and
// BM_TENSOR_AUTO on shared buffers, and return BM_ERR_UNSUPPORTED under
// BM_TENSOR_GPU, BM_TENSOR_HETERO, or private buffers; permute_f64 executes
// natively on GPU, CPU, and HETERO as 64-bit data movement.
// When gpu_ns_out is non-NULL and GPU execution occurred, writes pure GPU
// timestamp duration in nanoseconds (0.0 on pure CPU runs).

bm_status bm_gpu_tensor_permute_f32(bm_gpu_tensor *eng,
                                    const bm_tensor_permute_desc *desc,
                                    void *in_buf, void *out_buf,
                                    double *gpu_ns_out);

bm_status bm_gpu_tensor_permute_f16(bm_gpu_tensor *eng,
                                    const bm_tensor_permute_desc *desc,
                                    void *in_buf, void *out_buf,
                                    double *gpu_ns_out);

bm_status bm_gpu_tensor_permute_f64(bm_gpu_tensor *eng,
                                    const bm_tensor_permute_desc *desc,
                                    void *in_buf, void *out_buf,
                                    double *gpu_ns_out);

bm_status bm_gpu_tensor_bmm_f32(bm_gpu_tensor *eng,
                                const bm_tensor_bmm_desc *desc, void *a_buf,
                                void *b_buf, void *c_buf, double *gpu_ns_out);

bm_status bm_gpu_tensor_bmm_f16(bm_gpu_tensor *eng,
                                const bm_tensor_bmm_desc *desc, void *a_buf,
                                void *b_buf, void *c_buf, double *gpu_ns_out);

bm_status bm_gpu_tensor_bmm_f64(bm_gpu_tensor *eng,
                                const bm_tensor_bmm_desc *desc, void *a_buf,
                                void *b_buf, void *c_buf, double *gpu_ns_out);

bm_status bm_gpu_tensor_contract_f32(bm_gpu_tensor *eng,
                                     const bm_tensor_contract_desc *desc,
                                     void *a_buf, void *b_buf, void *c_buf,
                                     double *gpu_ns_out);

bm_status bm_gpu_tensor_contract_f64(bm_gpu_tensor *eng,
                                     const bm_tensor_contract_desc *desc,
                                     void *a_buf, void *b_buf, void *c_buf,
                                     double *gpu_ns_out);

bm_status bm_gpu_tensor_ttm_f32(bm_gpu_tensor *eng,
                                const bm_tensor_ttm_desc *desc, void *x_buf,
                                void *u_buf, void *y_buf, double *gpu_ns_out);

bm_status bm_gpu_tensor_mttkrp_f32(bm_gpu_tensor *eng,
                                   const bm_tensor_mttkrp_desc *desc,
                                   void *x_buf, void *f1_buf, void *f2_buf,
                                   void *out_buf, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
