// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SORT_H
#define BAREMETAL_SORT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Parallel stable radix sort, key-value / arg-sort, prefix scan, and exact
// Top-K selection engine for 32-bit unsigned integer, signed integer, and
// IEEE-754 single-precision floating-point keys across multi-threaded ARM64
// NEON CPU, Metal GPU, and whole-machine concurrent GPU + CPU execution.
//
// Ordering & determinism contracts:
//   - BM_SORT_U32: standard unsigned 32-bit integer order.
//   - BM_SORT_I32: standard signed two's-complement 32-bit integer order
//     (mapped via bits ^ 0x80000000u).
//   - BM_SORT_F32: exact IEEE-754 total-order bit-flip bijection
//     u = (bits >> 31) ? ~bits : (bits ^ 0x80000000u), preserving exact order
//     across -Inf < finite negatives < -0.0 < +0.0 < subnormals < finite
//     positives < +Inf.
//   - Stability: equal keys always preserve original input order (in KV and
//     ARGSORT, original indices appear in strictly ascending order).
//   - Top-K tie-breaking: equal keys always break ties by lowest original
//     index first, in both descending (largest-K) and ascending (smallest-K).
//   - Prefix scan: exact modular 2^32 arithmetic for U32 and I32; strict
//     IEEE-754 float32 accumulation (MTLMathModeSafe on GPU) for F32.

#define BM_SORT_MAX_TOPK 256u
#define BM_SORT_MAX_THREADS 16u

typedef enum bm_sort_dtype {
    BM_SORT_U32 = 0,
    BM_SORT_I32 = 1,
    BM_SORT_F32 = 2,
} bm_sort_dtype;

typedef enum bm_sort_op {
    BM_SORT_OP_KEYS = 0,     // sort keys only
    BM_SORT_OP_KV = 1,       // sort keys + uint32_t values
    BM_SORT_OP_ARGSORT = 2,  // emit sorted uint32_t indices (optional sorted keys)
    BM_SORT_OP_SCAN_INC = 3, // inclusive prefix sum
    BM_SORT_OP_SCAN_EXC = 4, // exclusive prefix sum
    BM_SORT_OP_TOPK = 5,     // top-k values + uint32_t indices
} bm_sort_op;

typedef enum bm_sort_mode {
    BM_SORT_AUTO = 0,
    BM_SORT_GPU = 1,
    BM_SORT_CPU = 2,
    BM_SORT_HETERO = 3,
} bm_sort_mode;

typedef struct bm_sort_desc {
    bm_sort_op op;
    bm_sort_dtype dtype;
    uint32_t batch; // >= 1 independent rows
    uint32_t n;     // elements per row >= 1
    uint32_t k;     // required 1 <= k <= min(n, 256) for TOPK; ignored otherwise
    int descending; // 0 = ascending / smallest-k, 1 = descending / largest-k
} bm_sort_desc;

// Validates desc: non-NULL, batch >= 1, n >= 1, valid op and dtype enums,
// descending in {0, 1}, valid k for BM_SORT_OP_TOPK (1 <= k <= min(n, 256)),
// and overflow-free 4-byte element buffer lengths.
// Returns BM_OK or BM_ERR_ARG.
bm_status bm_sort_desc_check(const bm_sort_desc *desc);

// Byte sizes of the active buffers for desc, or 0 if invalid or unused.
size_t bm_sort_keys_in_bytes(const bm_sort_desc *desc);
size_t bm_sort_keys_out_bytes(const bm_sort_desc *desc);
size_t bm_sort_vals_out_bytes(const bm_sort_desc *desc);

// ---------------------------------------------------------------------------
// Multi-threaded ARM64 NEON CPU Sort, Top-K & Prefix Scan engine
// ---------------------------------------------------------------------------

typedef struct bm_cpu_sort bm_cpu_sort;

// Creates a CPU sort/scan/top-k plan for desc.
// threads == 0 automatically selects all performance cores.
bm_status bm_cpu_sort_create(const bm_sort_desc *desc, uint32_t threads,
                             bm_cpu_sort **out);

// Releases all resources held by plan. Accepts NULL.
void bm_cpu_sort_free(bm_cpu_sort *plan);

// Executes the full batch [0, desc.batch).
//   - KEYS / SCAN_INC / SCAN_EXC: keys_in and keys_out required; supports
//     in-place (keys_out == keys_in). vals_in/vals_out ignored.
//   - KV: keys_in, vals_in, keys_out, vals_out required; supports in-place
//     (keys_out == keys_in and/or vals_out == vals_in).
//   - ARGSORT: keys_in and vals_out required; keys_out may be NULL (indices
//     only) or non-NULL (both sorted keys and indices; may equal keys_in).
//   - TOPK: keys_in ([batch, n]), keys_out ([batch, k]), and vals_out
//     ([batch, k]) required and non-overlapping.
// Safe for concurrent calls sharing the same plan handle.
bm_status bm_cpu_sort_run(bm_cpu_sort *plan, const void *keys_in,
                          const uint32_t *vals_in, void *keys_out,
                          uint32_t *vals_out);

// Executes the contiguous batch slice [batch_start, batch_start + batch_count).
// Buffer pointers refer to the start of the full batch buffers; rows outside
// [batch_start, batch_start + batch_count) are never read or written.
bm_status bm_cpu_sort_run_range(bm_cpu_sort *plan, const void *keys_in,
                                const uint32_t *vals_in, void *keys_out,
                                uint32_t *vals_out, uint32_t batch_start,
                                uint32_t batch_count);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (GPU + 10-Core CPU) Sort, Top-K & Prefix Scan
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_sort bm_gpu_sort;

// Creates a Metal GPU and whole-machine sort/scan/top-k plan for desc.
// Passing NULL for device or queue selects the default Metal device and
// creates a command queue; passing both requires queue.device == device.
bm_status bm_gpu_sort_create(void *device, void *queue,
                             const bm_sort_desc *desc, bm_gpu_sort **out,
                             char *message, size_t message_size);

// Releases all Metal pipelines, scratch buffers, and CPU plans held by plan.
// Accepts NULL.
void bm_gpu_sort_free(bm_gpu_sort *plan);

// Precompiles Metal compute pipelines, allocates private GPU scratch, and
// initializes the CPU plan when mode uses CPU or HETERO.
bm_status bm_gpu_sort_prepare(bm_gpu_sort *plan, bm_sort_mode mode,
                              char *message, size_t message_size);

// Appends all Metal passes onto command_buffer without committing or waiting.
// Accepts MTLStorageModePrivate and MTLStorageModeShared buffers with
// 4-byte-aligned byte offsets. Supports in-place aliasing for KEYS, KV,
// ARGSORT (keys_out == keys_in), and SCAN_*.
bm_status bm_gpu_sort_encode(bm_gpu_sort *plan, void *command_buffer,
                             void *keys_in, size_t keys_in_off,
                             void *vals_in, size_t vals_in_off,
                             void *keys_out, size_t keys_out_off,
                             void *vals_out, size_t vals_out_off);

// Executes plan according to mode (BM_SORT_AUTO, BM_SORT_GPU, BM_SORT_CPU,
// or BM_SORT_HETERO). Strictly rejects MTLStorageModePrivate buffers (or
// buffers with NULL contents) with BM_ERR_ARG across every active buffer slot
// on BM_SORT_CPU and BM_SORT_HETERO; BM_SORT_AUTO falls back to GPU for
// private buffers. Safe for concurrent calls sharing the same plan handle.
// When gpu_ns_out is non-NULL and GPU execution occurred, stores pure GPU
// duration in nanoseconds (0.0 on pure CPU runs).
bm_status bm_gpu_sort_run(bm_gpu_sort *plan, void *keys_in, void *vals_in,
                          void *keys_out, void *vals_out, bm_sort_mode mode,
                          double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
