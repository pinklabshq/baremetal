// SPDX-License-Identifier: Apache-2.0
#ifndef BM_TOOL_APPLE_OURS_H
#define BM_TOOL_APPLE_OURS_H

#import <Metal/Metal.h>

#include <stddef.h>
#include <stdint.h>

#include "apple.h"
#include "gemm_plan.h"

#include <baremetal/status.h>

// The largest m * n * k the exact-input check recomputes on the CPU.
#define APPLE_OURS_EXACT_LIMIT (1ull << 26)

typedef void (^apple_ours_encoder)(id<MTLCommandBuffer> buffer);

// Plans our GEMM kernel for an m by n by k product of dense row-major
// matrices in a, b and c, float16 when half is set and float32 otherwise,
// and gives back in *encode a block that encodes its one dispatch into a
// command buffer. Returns BM_OK, BM_ERR_ARG for a shape the kernel cannot
// index, or BM_ERR_METAL with the reason in message.
bm_status apple_ours_prepare(id<MTLDevice> device, int half, uint64_t m,
                             uint64_t n, uint64_t k, id<MTLBuffer> a,
                             id<MTLBuffer> b, id<MTLBuffer> c,
                             apple_ours_encoder *encode, bm_gemm_plan *plan,
                             char *message, size_t message_size);

// What the exact-input check found: whether it ran and how many elements
// of C differ bit for bit from the exact product.
typedef struct apple_ours_exact {
    int ran;
    uint64_t mismatches;
} apple_ours_exact;

// Runs the kernel once on inputs of -1, 0 and 1, whose products and sums
// are exact in either precision while |C| stays at or below 2048 in float16,
// and compares every element of C with the exact product. C starts filled
// with NaN, so an element no threadgroup writes counts as a mismatch. Skips
// (ran = 0) when m * n * k passes APPLE_OURS_EXACT_LIMIT or, in float16,
// when k passes 2048.
bm_status apple_ours_check_exact(id<MTLDevice> device,
                                 id<MTLCommandQueue> queue, int half,
                                 uint64_t m, uint64_t n, uint64_t k,
                                 apple_ours_exact *exact, char *message,
                                 size_t message_size);

// Holds our result to the float32-accumulation bound alone, whatever the
// precision, adds the exact-input check to its verdict, and records the tile
// and the grid.
bm_status apple_ours_judge(const bm_gemm_plan *plan,
                           const apple_ours_exact *exact, bm_result *result,
                           apple_outcome *out);

#endif
