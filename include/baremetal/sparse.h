// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SPARSE_H
#define BAREMETAL_SPARSE_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Sparse matrix storage layout:
// - BM_SPARSE_CSR: Compressed Sparse Row with scalar non-zeros (block_size == 1).
// - BM_SPARSE_BSR: Block Sparse Row with dense row-major [bs, bs] blocks
//   (block_size in {8, 16, 32}).
typedef enum bm_sparse_format {
    BM_SPARSE_CSR = 0,
    BM_SPARSE_BSR = 1,
} bm_sparse_format;

// Element data type. BM_SPARSE_F16 encodes IEEE-754 binary16 as uint16_t and
// accumulates strictly in float32 across the full reduction depth before a
// single narrowing conversion on store.
typedef enum bm_sparse_dtype {
    BM_SPARSE_F32 = 0,
    BM_SPARSE_F16 = 1,
    BM_SPARSE_F64 = 2,
} bm_sparse_dtype;

// Execution placement for bm_gpu_sparse_prepare and bm_gpu_sparse_run.
typedef enum bm_sparse_mode {
    BM_SPARSE_AUTO = 0,
    BM_SPARSE_GPU = 1,
    BM_SPARSE_CPU = 2,
    BM_SPARSE_HETERO = 3,
} bm_sparse_mode;

// Descriptor for sparse-dense product:
//   C = alpha * A * B + beta * C
// where A is sparse [m, k], B is dense row-major [k, n], and C is dense
// row-major [m, n]. Setting n == 1 performs SpMV (y = alpha * A * x + beta * y).
//
// For BM_SPARSE_CSR: block_size == 1, row_ptr has m + 1 entries, col_idx has
// nnz entries in [0, k), and values holds nnz scalars.
// For BM_SPARSE_BSR: block_size in {8, 16, 32}, m and k are multiples of
// block_size, row_ptr has (m / block_size) + 1 entries, col_idx has nnz block
// column indices in [0, k / block_size), and values holds nnz dense row-major
// [block_size, block_size] blocks.
//
// Duplicate or unsorted column indices within a row are supported and summed
// cleanly. nnz == 0 is valid and yields C = beta * C (with beta == 0 writing
// zeros without reading C, ignoring NaN entries).
typedef struct bm_sparse_desc {
    bm_sparse_format format;
    bm_sparse_dtype dtype;
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t nnz;
    uint32_t block_size;
} bm_sparse_desc;

// Validates desc dimensions, format/dtype enums, block-size divisibility, and
// byte-length size_t overflows for all sparse and dense arrays.
// Returns BM_OK, BM_ERR_ARG, or BM_ERR_RANGE.
bm_status bm_sparse_desc_check(const bm_sparse_desc *desc);

// Validates desc and the CSR/BSR index structure: row_ptr[0] == 0, monotonic
// non-decreasing row_ptr[r] <= row_ptr[r + 1], row_ptr[row_blocks] == nnz, and
// every col_idx[p] < col_blocks. col_idx may be NULL only when nnz == 0.
// Returns BM_OK, BM_ERR_ARG, or BM_ERR_RANGE.
bm_status bm_sparse_structure_check(const bm_sparse_desc *desc,
                                    const uint32_t *row_ptr,
                                    const uint32_t *col_idx);

// Returns the byte size of the sparse values buffer for desc, or 0 if desc is
// invalid or nnz == 0.
size_t bm_sparse_values_bytes(const bm_sparse_desc *desc);

// ---------------------------------------------------------------------------
// CPU NEON CSR SpMV/SpMM + SME2 FMOPA BSR Block-Sparse SpMM Engine
// ---------------------------------------------------------------------------

typedef struct bm_cpu_sparse bm_cpu_sparse;

// Creates a CPU sparse plan for (desc, row_ptr, col_idx, values). Copies
// structure and values internally (pre-packing BSR blocks for SME2 when
// available), so caller buffers need not persist after creation. values and
// col_idx may be NULL only when desc->nnz == 0. threads == 0 picks
// automatically; threads past BM_SME_MAX_THREADS returns BM_ERR_RANGE.
// Leaves *out untouched on failure.
bm_status bm_cpu_sparse_create(const bm_sparse_desc *desc,
                               const uint32_t *row_ptr,
                               const uint32_t *col_idx, const void *values,
                               uint32_t threads, bm_cpu_sparse **out);

// Releases a CPU sparse plan created by bm_cpu_sparse_create. NULL is a no-op.
void bm_cpu_sparse_free(bm_cpu_sparse *plan);

// Computes C = alpha * A * B + beta * C on CPU. Thread-safe across concurrent
// callers sharing plan. When beta == 0.0, C is overwritten without reading
// existing elements (ignoring NaN).
bm_status bm_cpu_sparse_run(bm_cpu_sparse *plan, double alpha, double beta,
                            const void *b, void *c);

// Computes rows [row_start, row_start + row_count) of C = alpha * A * B +
// beta * C without touching any element outside those rows. For BM_SPARSE_BSR,
// both row_start and row_count must be multiples of block_size.
bm_status bm_cpu_sparse_run_rows(bm_cpu_sparse *plan, double alpha, double beta,
                                 const void *b, void *c, uint32_t row_start,
                                 uint32_t row_count);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + CPU SME2/NEON) Sparse Engine
// ---------------------------------------------------------------------------

typedef struct bm_gpu_sparse bm_gpu_sparse;

// Creates a Metal GPU / whole-machine sparse plan backed purely by custom
// Metal shaders and baremetal CPU NEON/SME2 kernels (zero MPS, MPSGraph, or
// Accelerate compute). device and queue are bridged id<MTLDevice> and
// id<MTLCommandQueue> handles; either or both may be NULL to use the system
// default device and a new command queue. Copies and indexes sparse structure
// and values at creation.
bm_status bm_gpu_sparse_create(void *device, void *queue,
                               const bm_sparse_desc *desc,
                               const uint32_t *row_ptr,
                               const uint32_t *col_idx, const void *values,
                               bm_gpu_sparse **out, char *message,
                               size_t message_size);

// Releases a GPU sparse plan created by bm_gpu_sparse_create. NULL is a no-op.
void bm_gpu_sparse_free(bm_gpu_sparse *plan);

// Compiles Metal pipelines, allocates private scratch, and prepares the paired
// CPU plan as needed for mode. Returns BM_ERR_UNSUPPORTED for BM_SPARSE_F64 on
// BM_SPARSE_GPU or BM_SPARSE_HETERO.
bm_status bm_gpu_sparse_prepare(bm_gpu_sparse *plan, bm_sparse_mode mode,
                                char *message, size_t message_size);

// Composable non-blocking single-command-buffer Metal encode accepting both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets b_off and c_off. Returns BM_ERR_UNSUPPORTED for BM_SPARSE_F64.
bm_status bm_gpu_sparse_encode(bm_gpu_sparse *plan, void *command_buffer,
                               double alpha, double beta, void *b_buf,
                               size_t b_off, void *c_buf, size_t c_off);

// Runs C = alpha * A * B + beta * C in mode (AUTO, GPU, CPU, or HETERO).
// Strictly rejects MTLStorageModePrivate buffers (BM_ERR_ARG) on both b_buf
// and c_buf when mode is BM_SPARSE_CPU or BM_SPARSE_HETERO (and on AUTO when
// routed to CPU), and falls back to GPU on BM_SPARSE_AUTO with private F32/F16
// buffers. Returns BM_ERR_UNSUPPORTED for BM_SPARSE_F64 on GPU or HETERO.
// When gpu_ns_out is non-NULL and GPU execution occurred, writes the GPU
// timestamp duration in nanoseconds. Thread-safe across concurrent callers.
bm_status bm_gpu_sparse_run(bm_gpu_sparse *plan, double alpha, double beta,
                            void *b_buf, void *c_buf, bm_sparse_mode mode,
                            double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
