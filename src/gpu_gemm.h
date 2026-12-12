// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GPU_GEMM_H
#define BAREMETAL_GPU_GEMM_H

#import <Metal/Metal.h>

#include <stddef.h>

#include "gemm_plan.h"

// The kernels bm_gemm_pipeline can build for one tile. BM_GEMM_SHIFTED is the
// one a pass over part of C needs, whose blocks start at a row and column; a
// whole product, and every pass that starts at the origin, takes the plain one,
// which is the kernel the tiles were measured as. BM_GEMM_RAGGED is the one
// for a pass whose last blocks run past C, which reads whole every staged
// vector that lies inside A or B, where the plain one reads a whole block's
// vectors an element at a time once any of them runs past. BM_GEMM_SPLIT_K
// divides k across a 2-D grid of slices and writes float32 partial sums to a
// scratch buffer for bm_gemm_reduce_pipeline to sum into C. BM_GEMM_EDGE_K
// skips empty 8-element k slices on the final partial k step when k is not a
// multiple of tile->bk. BM_GEMM_EDGE_VEC vectorizes in-bounds edge loads and
// float16 stores on passes with ragged dimensions or non-8-aligned n, keeping
// whole-multiple passes on the minimal kernel. BM_GEMM_FAST_K enables a
// branch-free interior k loop and zero-extra-register cross-slice
// simdgroup_load pipelining on 2-stage tiles with k > 32 and on single-stage
// tiles at least 16 by 16 (excluding 16 by 16 float32). BM_GEMM_WIDE_STAGE
// stages 8 float16 elements per thread in an 8-padded threadgroup buffer when
// k or n is not a multiple of 8, using 16-byte loads on whichever operand is
// 8-aligned (BM_GEMM_ALIGN_A8 / BM_GEMM_ALIGN_B8) and two packed_half4 loads
// on any unaligned operand. BM_GEMM_STAGED_STORE stages float32 C output tiles
// through threadgroup memory for coalesced float4 / packed_float4 stores on
// non-split passes with bm >= 32, bn >= 32 and m * n >= 65536.
#define BM_GEMM_SHIFTED 1u
#define BM_GEMM_RAGGED 2u
#define BM_GEMM_SPLIT_K 4u
#define BM_GEMM_EDGE_K 8u
#define BM_GEMM_EDGE_VEC 16u
#define BM_GEMM_FAST_K 32u
#define BM_GEMM_WIDE_STAGE 64u
#define BM_GEMM_ALIGN_A8 128u
#define BM_GEMM_ALIGN_B8 256u
#define BM_GEMM_STAGED_STORE 512u
// For BM_GEMM_I8_I32 and BM_GEMM_I8_F32 when every k slice is guaranteed to be
// at most 1024 elements, omitting the 1024-step int32 chunk-flush accumulator
// while remaining bit-for-bit exact. Leaving this flag unset always enables
// exact 1024-step chunk flushing for arbitrarily large k.
#define BM_GEMM_I8_NOCHUNK 1024u

// The kernel variant pass of plan takes.
unsigned bm_gemm_pass_variant(const bm_gemm_plan *plan,
                              const bm_gemm_pass *pass);

// Same as bm_gemm_pass_variant, adding BM_GEMM_I8_NOCHUNK for int8 dtypes when
// every k slice in plan fits inside one exact 1024-step chunk. Returns the
// exact value of bm_gemm_pass_variant for F32, F16, and BF16.
unsigned bm_gemm_pass_variant_dtype(const bm_gemm_plan *plan,
                                    const bm_gemm_pass *pass,
                                    bm_gemm_dtype dtype);

// Builds the GEMM kernel for tile on device. element_bytes is 4 for float32
// inputs and output, or 2 for float16 inputs and output with products summed
// in float32. variant holds BM_GEMM_SHIFTED, BM_GEMM_RAGGED, BM_GEMM_SPLIT_K,
// BM_GEMM_EDGE_K, BM_GEMM_EDGE_VEC, BM_GEMM_FAST_K, BM_GEMM_WIDE_STAGE,
// BM_GEMM_ALIGN_A8, BM_GEMM_ALIGN_B8 and BM_GEMM_STAGED_STORE flags. Returns
// nil with the reason in message when the tile is refused or Metal cannot
// build it.
id<MTLComputePipelineState> bm_gemm_pipeline(id<MTLDevice> device,
                                             const bm_gemm_tile *tile,
                                             uint32_t element_bytes,
                                             unsigned variant, char *message,
                                             size_t message_size);

// Same as bm_gemm_pipeline, selecting the exact input/output element type
// (BM_GEMM_F32, BM_GEMM_F16, BM_GEMM_BF16 with Metal 3.1+ bfloat matrices
// accumulated strictly in float32, or BM_GEMM_I8_I32 / BM_GEMM_I8_F32 with
// lossless int8->half staging and exact 32-bit integer chunk accumulation).
id<MTLComputePipelineState> bm_gemm_pipeline_dtype(id<MTLDevice> device,
                                                   const bm_gemm_tile *tile,
                                                   bm_gemm_dtype dtype,
                                                   unsigned variant,
                                                   char *message,
                                                   size_t message_size);

// Builds the direct kernel a small product runs: one 8 by 8 block of C per
// simdgroup, BM_GEMM_SMALL_SIMDGROUPS simdgroups a threadgroup, every block
// read straight from A and B. Returns nil with the reason in message when Metal
// refuses it. Only float32 products use it, so it names no element type.
id<MTLComputePipelineState> bm_gemm_small_pipeline(id<MTLDevice> device,
                                                   char *message,
                                                   size_t message_size);

// Builds the reduction kernel that sums plan->splits float32 partial slices
// in deterministic slice order 0..splits-1 and writes float32 (element_bytes 4)
// or float16 (element_bytes 2) results to C. Returns nil with the reason in
// message when Metal refuses it.
id<MTLComputePipelineState> bm_gemm_reduce_pipeline(id<MTLDevice> device,
                                                    uint32_t element_bytes,
                                                    char *message,
                                                    size_t message_size);

// Same as bm_gemm_reduce_pipeline for any bm_gemm_dtype (float32, float16,
// bfloat16, or exact int32 partials for BM_GEMM_I8_I32 / BM_GEMM_I8_F32).
id<MTLComputePipelineState>
bm_gemm_reduce_pipeline_dtype(id<MTLDevice> device, bm_gemm_dtype dtype,
                              char *message, size_t message_size);

// Encodes the dispatches that compute C = A B for plan into encoder, one per
// pass: pipelines holds plan->pass_count of them, each the one
// bm_gemm_pipeline builds from that pass's tile, or for a plan whose small flag
// is set the one bm_gemm_small_pipeline builds. a, b and c hold dense row-major
// matrices of the pipelines' element type.
void bm_gemm_encode(id<MTLComputeCommandEncoder> encoder,
                    id<MTLComputePipelineState> const *pipelines,
                    const bm_gemm_plan *plan, id<MTLBuffer> a, id<MTLBuffer> b,
                    id<MTLBuffer> c);

// Encodes plan into a serial encoder, supporting both unsplit plans
// (plan->splits <= 1, delegating to bm_gemm_encode) and split-K plans
// (plan->splits > 1, writing float32 partial sums to scratch and reducing them
// into c with reduce inside the same serial encoder).
void bm_gemm_encode_split(id<MTLComputeCommandEncoder> encoder,
                          id<MTLComputePipelineState> const *pipelines,
                          id<MTLComputePipelineState> reduce,
                          const bm_gemm_plan *plan, id<MTLBuffer> a,
                          id<MTLBuffer> b, id<MTLBuffer> c,
                          id<MTLBuffer> scratch);

#endif
