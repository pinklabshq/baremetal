// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SGEMM_HETERO_H
#define BAREMETAL_SGEMM_HETERO_H

#import <Metal/Metal.h>

#include <stddef.h>
#include <stdint.h>

#include "gemm_plan.h"

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// One product C = A B of dense row-major float32, binary16, bfloat16, or
// signed int8 (exact int32 or float32 output) matrices split between the GPU
// and the CPU: the rows of C are cut in two, the GPU's tile kernel takes the
// first gpu_rows and the CPU's routine the rest, and the two run at the same
// time over one MTLBuffer per matrix, which both sides read and write where
// the other does not. Nothing is copied between the two.

// The CPU half: rows by n of C from rows by k of a and k by n of b, all dense
// row-major, on the calling thread, which returns BM_OK or an error. ctx is
// what bm_hetero_create was given.
typedef bm_status (*bm_hetero_cpu_gemm)(void *ctx, uint32_t rows, uint32_t n,
                                        uint32_t k, const float *a,
                                        const float *b, float *c);

// Binary16 CPU half: same contract as bm_hetero_cpu_gemm over IEEE-754
// binary16 elements stored as uint16_t.
typedef bm_status (*bm_hetero_cpu_hgemm)(void *ctx, uint32_t rows, uint32_t n,
                                         uint32_t k, const uint16_t *a,
                                         const uint16_t *b, uint16_t *c);

// BFloat16 CPU half: same contract as bm_hetero_cpu_gemm over bfloat16
// elements stored as uint16_t.
typedef bm_status (*bm_hetero_cpu_bfgemm)(void *ctx, uint32_t rows, uint32_t n,
                                          uint32_t k, const uint16_t *a,
                                          const uint16_t *b, uint16_t *c);

// Signed int8 -> exact int32 CPU half: same contract as bm_hetero_cpu_gemm.
typedef bm_status (*bm_hetero_cpu_igemm)(void *ctx, uint32_t rows, uint32_t n,
                                         uint32_t k, const int8_t *a,
                                         const int8_t *b, int32_t *c);

// Signed int8 -> exact int32 -> float32 CPU half: same contract as
// bm_hetero_cpu_gemm.
typedef bm_status (*bm_hetero_cpu_igemm_f32)(void *ctx, uint32_t rows,
                                             uint32_t n, uint32_t k,
                                             const int8_t *a, const int8_t *b,
                                             float *c);

// Built-in CPU half backed by bm_sme_sgemm. ctx may be null to use
// bm_sme_sgemm's default thread policy, or point to a uint32_t thread count
// passed directly to bm_sme_sgemm. Returns BM_ERR_UNSUPPORTED on a CPU without
// FEAT_SME2.
bm_status bm_hetero_cpu_sme(void *ctx, uint32_t rows, uint32_t n, uint32_t k,
                            const float *a, const float *b, float *c);

// Built-in binary16 CPU half backed by bm_sme_hgemm (strict float32
// accumulation). ctx may be null for bm_sme_hgemm's default thread policy or
// point to a uint32_t thread count. Returns BM_ERR_UNSUPPORTED without
// widening float16 SME2.
bm_status bm_hetero_cpu_sme_f16(void *ctx, uint32_t rows, uint32_t n,
                                uint32_t k, const uint16_t *a,
                                const uint16_t *b, uint16_t *c);

// Built-in bfloat16 CPU half backed by bm_sme_bfgemm (strict float32
// accumulation). ctx may be null for bm_sme_bfgemm's default thread policy or
// point to a uint32_t thread count. Returns BM_ERR_UNSUPPORTED without
// widening bfloat16 SME2.
bm_status bm_hetero_cpu_sme_bf16(void *ctx, uint32_t rows, uint32_t n,
                                 uint32_t k, const uint16_t *a,
                                 const uint16_t *b, uint16_t *c);

// Built-in signed int8 -> exact int32 CPU half backed by bm_sme_igemm. ctx may
// be null for bm_sme_igemm's default thread policy or point to a uint32_t
// thread count. Returns BM_ERR_UNSUPPORTED without int8 SME2.
bm_status bm_hetero_cpu_sme_i8_i32(void *ctx, uint32_t rows, uint32_t n,
                                   uint32_t k, const int8_t *a, const int8_t *b,
                                   int32_t *c);

// Built-in signed int8 -> exact int32 -> float32 CPU half backed by
// bm_sme_igemm_f32. ctx may be null for bm_sme_igemm_default_threads or point
// to a uint32_t thread count. Returns BM_ERR_UNSUPPORTED without int8 SME2.
bm_status bm_hetero_cpu_sme_i8_f32(void *ctx, uint32_t rows, uint32_t n,
                                   uint32_t k, const int8_t *a, const int8_t *b,
                                   float *c);

// Passed as gpu_rows to size a call's split from the rates the calls before it
// measured.
#define BM_HETERO_BALANCE UINT32_MAX

typedef struct bm_hetero bm_hetero;

// What one call did. The two rates come from these times: each side's flops
// over its own duration, both measured while the other side ran, so the
// balance they set is the one the parts actually see.
typedef struct bm_hetero_call {
    uint32_t gpu_rows;
    uint32_t cpu_rows;
    // The command buffer's GPU timestamps.
    uint64_t gpu_ns;
    // The CPU routine alone, on the system counter.
    uint64_t cpu_ns;
    // The whole call, on the mach clock: from before the command buffer to
    // after both sides finished.
    uint64_t wall_ns;
} bm_hetero_call;

// Builds the tile kernel for m by n by k and the shared event the sides join
// on. tile is the shape the GPU half runs, or null for the one bm_gemm_choose
// picks. cpu is the CPU half, which may be null until bm_hetero_set_cpu names
// one; a call with no CPU half puts every row on the GPU. message, when not
// null, receives the reason a Metal call failed.
// Returns BM_OK; BM_ERR_ARG for a null out, a null queue, a shape the kernel
// cannot index or a tile it cannot build for; or BM_ERR_METAL, BM_ERR_MEMORY.
bm_status bm_hetero_create(id<MTLDevice> device, id<MTLCommandQueue> queue,
                           uint32_t m, uint32_t n, uint32_t k,
                           const bm_gemm_tile *tile, bm_hetero_cpu_gemm cpu,
                           void *ctx, bm_hetero **out, char *message,
                           size_t message_size);

// Same as bm_hetero_create for binary16 matrices with strict float32
// accumulation on both the GPU and CPU halves.
bm_status bm_hetero_create_f16(id<MTLDevice> device, id<MTLCommandQueue> queue,
                               uint32_t m, uint32_t n, uint32_t k,
                               const bm_gemm_tile *tile,
                               bm_hetero_cpu_hgemm cpu, void *ctx,
                               bm_hetero **out, char *message,
                               size_t message_size);

// Same as bm_hetero_create for bfloat16 matrices with strict float32
// accumulation on both the GPU and CPU halves.
bm_status bm_hetero_create_bf16(id<MTLDevice> device, id<MTLCommandQueue> queue,
                                uint32_t m, uint32_t n, uint32_t k,
                                const bm_gemm_tile *tile,
                                bm_hetero_cpu_bfgemm cpu, void *ctx,
                                bm_hetero **out, char *message,
                                size_t message_size);

// Same as bm_hetero_create for signed int8 inputs and exact int32 outputs on
// both the GPU and CPU halves.
bm_status bm_hetero_create_i8_i32(id<MTLDevice> device,
                                  id<MTLCommandQueue> queue, uint32_t m,
                                  uint32_t n, uint32_t k,
                                  const bm_gemm_tile *tile,
                                  bm_hetero_cpu_igemm cpu, void *ctx,
                                  bm_hetero **out, char *message,
                                  size_t message_size);

// Same as bm_hetero_create for signed int8 inputs accumulated as exact int32
// and converted once to float32 on output on both the GPU and CPU halves.
bm_status bm_hetero_create_i8_f32(id<MTLDevice> device,
                                  id<MTLCommandQueue> queue, uint32_t m,
                                  uint32_t n, uint32_t k,
                                  const bm_gemm_tile *tile,
                                  bm_hetero_cpu_igemm_f32 cpu, void *ctx,
                                  bm_hetero **out, char *message,
                                  size_t message_size);

// Replaces the CPU half. The rates measured before it are dropped, since they
// were another routine's. Ignored if hetero was created for another element
// precision.
void bm_hetero_set_cpu(bm_hetero *hetero, bm_hetero_cpu_gemm cpu, void *ctx);
void bm_hetero_set_cpu_f16(bm_hetero *hetero, bm_hetero_cpu_hgemm cpu,
                           void *ctx);
void bm_hetero_set_cpu_bf16(bm_hetero *hetero, bm_hetero_cpu_bfgemm cpu,
                            void *ctx);
void bm_hetero_set_cpu_i8_i32(bm_hetero *hetero, bm_hetero_cpu_igemm cpu,
                              void *ctx);
void bm_hetero_set_cpu_i8_f32(bm_hetero *hetero, bm_hetero_cpu_igemm_f32 cpu,
                              void *ctx);

// Releases hetero. Accepts a null one.
void bm_hetero_free(bm_hetero *hetero);

// Computes C = A B for the shape the engine was made for, with its first
// gpu_rows rows on the GPU and the rest on the CPU at the same time, then
// measures what each side took and re-balances the next call from those rates.
// gpu_rows of BM_HETERO_BALANCE takes the balance, 0 runs the CPU half alone
// and the shape's row count runs the GPU alone. A shape of one GPU block row or
// fewer leaves the balance no rows to measure the CPU half with, so for such a
// product small enough that the CPU half finishes it before a GPU dispatch the
// balance also gives the GPU no rows and the call runs the CPU half alone; a
// gpu_rows the caller passes instead is always honoured.
//
// a, b and c are MTLStorageModeShared buffers of m by k, k by n and m by n
// elements matching the engine's precision: the CPU half reads and writes them
// at their addresses while the GPU works on the other rows, so the buffers
// must not be private. call, when not null, receives what the call did.
//
// Returns BM_OK; BM_ERR_ARG for a null argument, a precision mismatch between
// the call and engine, a gpu_rows above the shape's rows, a buffer that cannot
// be read on the CPU, or an engine with no CPU half given fewer rows than the
// shape's; BM_ERR_MEMORY when a plan cannot be made; BM_ERR_GPU when a command
// buffer failed or the join timed out; or what the CPU half returned, which
// leaves c part-written.
bm_status bm_sgemm_hetero(bm_hetero *hetero, id<MTLBuffer> a, id<MTLBuffer> b,
                          id<MTLBuffer> c, uint32_t gpu_rows,
                          bm_hetero_call *call);

bm_status bm_hgemm_hetero(bm_hetero *hetero, id<MTLBuffer> a, id<MTLBuffer> b,
                          id<MTLBuffer> c, uint32_t gpu_rows,
                          bm_hetero_call *call);

bm_status bm_bfgemm_hetero(bm_hetero *hetero, id<MTLBuffer> a, id<MTLBuffer> b,
                           id<MTLBuffer> c, uint32_t gpu_rows,
                           bm_hetero_call *call);

bm_status bm_igemm_hetero(bm_hetero *hetero, id<MTLBuffer> a, id<MTLBuffer> b,
                          id<MTLBuffer> c, uint32_t gpu_rows,
                          bm_hetero_call *call);

bm_status bm_igemm_f32_hetero(bm_hetero *hetero, id<MTLBuffer> a,
                              id<MTLBuffer> b, id<MTLBuffer> c,
                              uint32_t gpu_rows, bm_hetero_call *call);

// The rows the next balanced call gives the GPU, which is no rows for a product
// below the dispatch floor, and the two rates the last calls measured, in flops
// per nanosecond: 0 until a call has measured one.
uint32_t bm_hetero_split(const bm_hetero *hetero);
double bm_hetero_gpu_rate(const bm_hetero *hetero);
double bm_hetero_cpu_rate(const bm_hetero *hetero);

// The tile the GPU half of the engine runs, and the rows it aligns its splits
// to.
bm_gemm_tile bm_hetero_tile(const bm_hetero *hetero);

#ifdef __cplusplus
}
#endif

#endif
