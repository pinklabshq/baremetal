// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_I16GEMM_H
#define BAREMETAL_I16GEMM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Exact row-major signed 16-bit integer matrix multiplication on Apple Silicon
// Metal GPU and across the whole machine (Metal GPU + CPU SME2 simultaneously):
//   C[m, n] = A[m, k] * B[k, n]
//
// Strict exactness contract (zero caller range hints):
// - BM_I16GEMM_OUT_I32: exact two's-complement mod-2^32 int32_t output for
//   every int16_t input in [-32768, 32767] and arbitrary m, n, k, matching
//   bm_sme_i16gemm_i32 bit-for-bit.
// - BM_I16GEMM_OUT_I64: exact full signed 64-bit int64_t output for every
//   int16_t input in [-32768, 32767] and arbitrary m, n, k with zero
//   intermediate truncation or overflow, matching bm_sme_i16gemm_i64
//   bit-for-bit.
//
// All layouts are tightly packed row-major (lda = k, ldb = n, ldc = n) with
// caller-supplied byte offsets (a_off and b_off 2-byte aligned; c_off 4-byte
// aligned for I32 and 8-byte aligned for I64).

#define BM_I16GEMM_HETERO_AUTO UINT32_MAX

typedef enum bm_i16gemm_out_mode {
    // Exact two's-complement mod-2^32 signed 32-bit integer output.
    BM_I16GEMM_OUT_I32 = 0,
    // Exact full signed 64-bit integer output (no overflow or truncation).
    BM_I16GEMM_OUT_I64 = 1,
} bm_i16gemm_out_mode;

typedef struct bm_i16gemm_hetero_call {
    uint32_t gpu_rows;
    uint32_t cpu_rows;
    uint64_t gpu_ns;
    uint64_t cpu_ns;
    uint64_t wall_ns;
} bm_i16gemm_hetero_call;

// ---------------------------------------------------------------------------
// Metal GPU engine (C11-compatible opaque handle; void * accepts bridged
// id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_i16gemm bm_gpu_i16gemm;

bm_status bm_gpu_i16gemm_create(void *device, void *queue,
                                bm_gpu_i16gemm **out, char *message,
                                size_t message_size);

void bm_gpu_i16gemm_free(bm_gpu_i16gemm *eng);

// Pre-compiles and caches Metal pipelines for (m, n, k, out_mode) so timed
// dispatches perform zero shader compilation or allocation.
bm_status bm_gpu_i16gemm_prepare(bm_gpu_i16gemm *eng, uint32_t m, uint32_t n,
                                 uint32_t k, bm_i16gemm_out_mode out_mode,
                                 char *message, size_t message_size);

// Encodes exact C[m, n] = A[m, k] * B[k, n] onto command_buffer without
// committing or waiting. Accepts both MTLStorageModeShared and
// MTLStorageModePrivate buffers. An m or n of 0 is a no-op; k == 0 zeros C on
// the GPU.
bm_status bm_gpu_i16gemm_encode(bm_gpu_i16gemm *eng, void *command_buffer,
                                uint32_t m, uint32_t n, uint32_t k,
                                void *a_buf, size_t a_off, void *b_buf,
                                size_t b_off, void *c_buf, size_t c_off,
                                bm_i16gemm_out_mode out_mode);

// Encodes, commits, and waits for one exact GPU int16 GEMM. When gpu_ns_out is
// non-NULL, stores the command buffer's GPU execution duration in nanoseconds.
bm_status bm_gpu_i16gemm_run(bm_gpu_i16gemm *eng, uint32_t m, uint32_t n,
                             uint32_t k, void *a_buf, size_t a_off,
                             void *b_buf, size_t b_off, void *c_buf,
                             size_t c_off, bm_i16gemm_out_mode out_mode,
                             double *gpu_ns_out);

// ---------------------------------------------------------------------------
// Whole-Machine Hetero Engine (Metal GPU + CPU SME2 SMOPA.S / SMOPA.D)
// ---------------------------------------------------------------------------

typedef struct bm_i16gemm_hetero bm_i16gemm_hetero;

bm_status bm_i16gemm_hetero_create(void *device, void *queue,
                                   bm_i16gemm_hetero **out, char *message,
                                   size_t message_size);

void bm_i16gemm_hetero_free(bm_i16gemm_hetero *h);

bm_status bm_i16gemm_hetero_prepare(bm_i16gemm_hetero *h, uint32_t m,
                                    uint32_t n, uint32_t k,
                                    bm_i16gemm_out_mode out_mode,
                                    char *message, size_t message_size);

// Returns the gpu_rows split used on the most recent call (or configured).
uint32_t bm_i16gemm_hetero_last_split(const bm_i16gemm_hetero *h);

// Sets an explicit gpu_rows override, or BM_I16GEMM_HETERO_AUTO to re-enable
// adaptive split balancing.
void bm_i16gemm_hetero_set_split(bm_i16gemm_hetero *h, uint32_t gpu_rows);

// Runs exact C = A * B across Metal GPU (rows [0, m_gpu)) and CPU SME2
// SMOPA.S/SMOPA.D (rows [m_gpu, m)) simultaneously over unified
// MTLStorageModeShared buffers. Rejects MTLStorageModePrivate buffers on every
// operand (a, b, c) and every split (including CPU-only m_gpu == 0) with
// BM_ERR_ARG.
bm_status bm_i16gemm_hetero_run(bm_i16gemm_hetero *h, uint32_t m, uint32_t n,
                                uint32_t k, void *a_buf, size_t a_off,
                                void *b_buf, size_t b_off, void *c_buf,
                                size_t c_off, bm_i16gemm_out_mode out_mode,
                                bm_i16gemm_hetero_call *call_out);

#ifdef __cplusplus
}
#endif

#endif
