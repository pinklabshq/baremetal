// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_QGEMM_H
#define BAREMETAL_QGEMM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Blockwise 4-bit weight-quantized matrix multiplication (W4A16):
//   C[m, n] = A[m, k] * dequant(W_q[n, k])^T
//
// Weight layout matches Apple's MPSGraph blockwise MPSDataTypeUInt4 contract:
// - A is row-major [m, k] IEEE-754 binary16 stored as uint16_t.
// - W_q is row-major [n, k] packed uint4 (n * (k / 2) bytes): within each byte,
//   the low nibble (b & 0x0F) holds the even k index and the high nibble
//   ((b >> 4) & 0x0F) holds the odd k index.
// - group_size must be 32, 64, or 128, and k must be a multiple of group_size.
// - scales_f16 is row-major [n, ng] binary16 (ng = k / group_size).
// - zeros_u4 is either NULL (symmetric mode, zero-point 0) or row-major [n, ng]
//   uint4 tightly bit-packed linearly across rows (((size_t)n * ng + 1) / 2
//   bytes, low nibble = even linear index, high nibble = odd linear index).
// - Dequantized FP16 weights are w = (half)(scale * (half)(q - z)).
// - C is row-major [m, n] binary16, accumulated strictly in float32 across the
//   full k depth before converting once to binary16 on store (bound=acc_f32).

// Returns 1 when group_size is supported (32, 64, or 128), else 0.
int bm_qgemm_group_size_valid(uint32_t group_size);

// Exact byte sizes for packed W_q, scales count, and packed zeros_u4.
// Returns 0 on invalid arguments or size_t overflow.
size_t bm_qgemm_w_bytes(size_t n, size_t k);
size_t bm_qgemm_scales_count(size_t n, size_t k, uint32_t group_size);
size_t bm_qgemm_zeros_bytes(size_t n, size_t k, uint32_t group_size);

// Quantizes row-major [n, k] float32 weights into W4A16 format.
// When zeros_u4 is non-NULL, uses affine per-group quantization with uint4
// zero-points in [0, 15]; when zeros_u4 is NULL, uses symmetric non-negative
// quantization (zero-point 0).
bm_status bm_qgemm_quantize_w4a16(uint32_t n, uint32_t k, uint32_t group_size,
                                  const float *w_f32, uint8_t *w_u4,
                                  uint16_t *scales_f16, uint8_t *zeros_u4);

// Dequantizes W4A16 weights into row-major [n, k] IEEE-754 binary16 stored as
// uint16_t, matching MPSGraph dequantizeTensor(MPSDataTypeUInt4) bit for bit.
bm_status bm_qgemm_dequantize_w4a16(uint32_t n, uint32_t k, uint32_t group_size,
                                    const uint8_t *w_u4,
                                    const uint16_t *scales_f16,
                                    const uint8_t *zeros_u4, uint16_t *w_f16);

// CPU SME2 + NEON W4A16 GEMM/GEMV: C[m, n] = A[m, k] * dequant(W_q[n, k])^T.
// Uses multi-threaded NEON streaming for decode (m <= 4) and SME2 widening
// FMOPA with parallel NEON on-the-fly B-panel dequantization for prefill.
// threads is 0 for bm_sme_qgemm_w4a16_default_threads, or 1..BM_SME_MAX_THREADS.
// Returns BM_OK; BM_ERR_ARG on null pointers, unsupported group_size, or
// k % group_size != 0; BM_ERR_RANGE on thread count or byte overflow;
// BM_ERR_MEMORY on scratch allocation failure. Every error leaves c_f16
// untouched.
bm_status bm_sme_qgemm_w4a16(uint32_t m, uint32_t n, uint32_t k,
                             uint32_t group_size, const uint16_t *a_f16,
                             const uint8_t *w_u4, const uint16_t *scales_f16,
                             const uint8_t *zeros_u4, uint16_t *c_f16,
                             uint32_t threads);

// Default thread count bm_sme_qgemm_w4a16 picks when threads == 0.
uint32_t bm_sme_qgemm_w4a16_default_threads(uint32_t m, uint32_t n, uint32_t k);

#ifdef __OBJC__

// Standalone Metal GPU fused W4A16 decode GEMV and tiled prefill GEMM engine.
// Compiles and caches MSL kernels per (group_size, has_zeros) at runtime with
// zero dequantized FP16 weight matrix ever materialized in device memory.
typedef struct bm_gpu_qgemm bm_gpu_qgemm;

bm_status bm_gpu_qgemm_create(id<MTLDevice> device, id<MTLCommandQueue> queue,
                              bm_gpu_qgemm **out, char *message,
                              size_t message_size);

void bm_gpu_qgemm_free(bm_gpu_qgemm *engine);

// Pre-compiles and caches all GPU pipelines needed for (m, n, k, group_size,
// has_zeros) so subsequent timed dispatches never trigger shader compilation.
bm_status bm_gpu_qgemm_prepare(bm_gpu_qgemm *engine, uint32_t m, uint32_t n,
                               uint32_t k, uint32_t group_size, int has_zeros,
                               char *message, size_t message_size);

// Encodes C[m, n] = A[m, k] * dequant(W_q[n, k])^T onto encoder. zeros_u4 may
// be nil for symmetric mode (zero-point 0).
bm_status bm_gpu_qgemm_encode(bm_gpu_qgemm *engine,
                              id<MTLComputeCommandEncoder> encoder, uint32_t m,
                              uint32_t n, uint32_t k, uint32_t group_size,
                              id<MTLBuffer> a_f16, id<MTLBuffer> w_u4,
                              id<MTLBuffer> scales_f16, id<MTLBuffer> zeros_u4,
                              id<MTLBuffer> c_f16);

// Encodes, commits, and waits for one GPU W4A16 call. When gpu_ns_out is
// non-NULL, stores the command buffer's GPU execution duration in nanoseconds.
bm_status bm_gpu_qgemm_run(bm_gpu_qgemm *engine, uint32_t m, uint32_t n,
                           uint32_t k, uint32_t group_size, id<MTLBuffer> a_f16,
                           id<MTLBuffer> w_u4, id<MTLBuffer> scales_f16,
                           id<MTLBuffer> zeros_u4, id<MTLBuffer> c_f16,
                           uint64_t *gpu_ns_out);

// Passed as gpu_rows to size a whole-machine call's split from the rates the
// calls before it measured.
#define BM_QGEMM_HETERO_BALANCE UINT32_MAX

typedef struct bm_qgemm_hetero bm_qgemm_hetero;

typedef struct bm_qgemm_hetero_call {
    uint32_t gpu_rows;
    uint32_t cpu_rows;
    uint64_t gpu_ns;
    uint64_t cpu_ns;
    uint64_t wall_ns;
} bm_qgemm_hetero_call;

// Whole-machine W4A16 engine splitting M rows dynamically across the Metal GPU
// and CPU SME2/NEON simultaneously over unified MTLStorageModeShared buffers.
bm_status bm_qgemm_hetero_create(id<MTLDevice> device,
                                 id<MTLCommandQueue> queue, uint32_t m,
                                 uint32_t n, uint32_t k, uint32_t group_size,
                                 int has_zeros, bm_qgemm_hetero **out,
                                 char *message, size_t message_size);

void bm_qgemm_hetero_free(bm_qgemm_hetero *hetero);

// Runs C = A * dequant(W_q)^T with rows [0, gpu_rows) on the Metal GPU and
// [gpu_rows, m) on CPU SME2/NEON simultaneously. Rejects private buffers
// (storageMode == MTLStorageModePrivate || contents == NULL) on every operand
// and every split with BM_ERR_ARG.
bm_status bm_qgemm_hetero_run(bm_qgemm_hetero *hetero, id<MTLBuffer> a_f16,
                              id<MTLBuffer> w_u4, id<MTLBuffer> scales_f16,
                              id<MTLBuffer> zeros_u4, id<MTLBuffer> c_f16,
                              uint32_t gpu_rows, bm_qgemm_hetero_call *call);

uint32_t bm_qgemm_hetero_split(const bm_qgemm_hetero *hetero);
double bm_qgemm_hetero_gpu_rate(const bm_qgemm_hetero *hetero);
double bm_qgemm_hetero_cpu_rate(const bm_qgemm_hetero *hetero);

#endif

#ifdef __cplusplus
}
#endif

#endif
