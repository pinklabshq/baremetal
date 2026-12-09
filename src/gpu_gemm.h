// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GPU_GEMM_H
#define BAREMETAL_GPU_GEMM_H

#import <Metal/Metal.h>

#include <stddef.h>

#include "gemm_plan.h"

// Builds the GEMM kernel for tile on device. element_bytes is 4 for float32
// inputs and output, or 2 for float16 inputs and output with products summed
// in float32. shifted asks for the kernel a pass over part of C needs, whose
// blocks start at a row and column; a whole product, and every pass that starts
// at the origin, takes the plain one, which is the kernel the tiles were
// measured as. Returns nil with the reason in message when the tile is refused
// or Metal cannot build it.
id<MTLComputePipelineState> bm_gemm_pipeline(id<MTLDevice> device,
                                             const bm_gemm_tile *tile,
                                             uint32_t element_bytes,
                                             int shifted, char *message,
                                             size_t message_size);

// Builds the direct kernel a small product runs: one 8 by 8 block of C per
// simdgroup, BM_GEMM_SMALL_SIMDGROUPS simdgroups a threadgroup, every block
// read straight from A and B. Returns nil with the reason in message when Metal
// refuses it. Only float32 products use it, so it names no element type.
id<MTLComputePipelineState> bm_gemm_small_pipeline(id<MTLDevice> device,
                                                   char *message,
                                                   size_t message_size);

// Encodes the dispatches that compute C = A B for plan into encoder, one per
// pass: pipelines holds plan->pass_count of them, each the one
// bm_gemm_pipeline builds from that pass's tile, or for a plan whose small flag
// is set the one bm_gemm_small_pipeline builds. a, b and c hold dense row-major
// matrices of the pipelines' element type.
void bm_gemm_encode(id<MTLComputeCommandEncoder> encoder,
                    id<MTLComputePipelineState> const *pipelines,
                    const bm_gemm_plan *plan, id<MTLBuffer> a, id<MTLBuffer> b,
                    id<MTLBuffer> c);

#endif
