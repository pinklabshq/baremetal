// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple_ours.h"
#include "gpu_gemm.h"

// Pipelines built so far in this process, by tile and element size, with the
// direct small-product kernel and reduction kernels kept apart.
#define PIPELINE_CACHE 32

static id<MTLComputePipelineState> pipelines[PIPELINE_CACHE];
static bm_gemm_tile pipeline_tiles[PIPELINE_CACHE];
static uint32_t pipeline_bytes[PIPELINE_CACHE];
static unsigned pipeline_variant[PIPELINE_CACHE];
static size_t pipeline_count;
static id<MTLComputePipelineState> small_pipeline;
static int small_pipeline_built;
static id<MTLComputePipelineState> reduce_pipelines[2];
static int reduce_built[2];

static id<MTLComputePipelineState> small_pipeline_for(id<MTLDevice> device,
                                                      char *message,
                                                      size_t message_size)
{
    if (!small_pipeline_built) {
        small_pipeline =
            bm_gemm_small_pipeline(device, message, message_size);
        small_pipeline_built = 1;
    }
    return small_pipeline;
}

static id<MTLComputePipelineState> reduce_pipeline_for(id<MTLDevice> device,
                                                       uint32_t element_bytes,
                                                       char *message,
                                                       size_t message_size)
{
    int slot = element_bytes == 2 ? 0 : 1;
    if (!reduce_built[slot]) {
        reduce_pipelines[slot] = bm_gemm_reduce_pipeline(
            device, element_bytes, message, message_size);
        if (reduce_pipelines[slot] != nil) {
            reduce_built[slot] = 1;
        }
    }
    return reduce_pipelines[slot];
}

static id<MTLComputePipelineState> pipeline_for(id<MTLDevice> device,
                                                const bm_gemm_tile *tile,
                                                uint32_t element_bytes,
                                                unsigned variant, char *message,
                                                size_t message_size)
{
    for (size_t i = 0; i < pipeline_count; i++) {
        if (pipeline_bytes[i] == element_bytes &&
            pipeline_variant[i] == variant &&
            memcmp(&pipeline_tiles[i], tile, sizeof *tile) == 0) {
            return pipelines[i];
        }
    }
    id<MTLComputePipelineState> pipeline =
        bm_gemm_pipeline(device, tile, element_bytes, variant, message,
                         message_size);
    if (pipeline != nil && pipeline_count < PIPELINE_CACHE) {
        pipelines[pipeline_count] = pipeline;
        pipeline_tiles[pipeline_count] = *tile;
        pipeline_bytes[pipeline_count] = element_bytes;
        pipeline_variant[pipeline_count++] = variant;
    }
    return pipeline;
}

// The pipelines one product's dispatches use, in the plan's pass order.
typedef struct gemm_pipelines {
    id<MTLComputePipelineState> state[BM_GEMM_PASS_MAX];
} gemm_pipelines;

bm_status apple_ours_prepare(id<MTLDevice> device, int half, uint64_t m,
                             uint64_t n, uint64_t k, id<MTLBuffer> a,
                             id<MTLBuffer> b, id<MTLBuffer> c,
                             apple_ours_encoder *encode, bm_gemm_plan *plan,
                             char *message, size_t message_size)
{
    uint32_t element_bytes = half ? 2 : 4;
    bm_gemm_tile tile = bm_gemm_choose(m, n, k, element_bytes);
    // A float16 tile staged in rows of 8 halfs is loaded 16 bytes at a time,
    // which faults on a row that does not start on one. Only a product whose k
    // and n are multiples of 8 puts every row there, which is the only place
    // bm_gemm_choose asks for such a tile; one named for any other product is
    // refused rather than faulted.
    if (element_bytes == 2 && tile.pad == 8 && (k % 8 != 0 || n % 8 != 0)) {
        snprintf(message, message_size,
                 "a float16 tile staged in rows of 8 halfs needs k and n "
                 "multiples of 8, not %llu and %llu",
                 (unsigned long long)k, (unsigned long long)n);
        return BM_ERR_ARG;
    }
    if (bm_gemm_plan_make(m, n, k, &tile, element_bytes, plan) != BM_OK) {
        snprintf(message, message_size,
                 "the GEMM kernel cannot index a %llux%llux%llu product",
                 (unsigned long long)m, (unsigned long long)n,
                 (unsigned long long)k);
        return BM_ERR_ARG;
    }
    gemm_pipelines built;
    for (uint32_t p = 0; p < plan->pass_count; p++) {
        const bm_gemm_pass *pass = &plan->passes[p];
        built.state[p] =
            plan->small
                ? small_pipeline_for(device, message, message_size)
                : pipeline_for(device, &pass->tile, element_bytes,
                               bm_gemm_pass_variant(plan, pass),
                               message, message_size);
        if (built.state[p] == nil) {
            return BM_ERR_METAL;
        }
    }
    id<MTLComputePipelineState> reduce = nil;
    id<MTLBuffer> scratch = nil;
    size_t scratch_bytes = bm_gemm_scratch_bytes(plan);
    if (scratch_bytes > 0) {
        reduce =
            reduce_pipeline_for(device, element_bytes, message, message_size);
        if (reduce == nil) {
            return BM_ERR_METAL;
        }
        scratch =
            [device newBufferWithLength:scratch_bytes
                                options:MTLResourceStorageModePrivate];
        if (scratch == nil) {
            snprintf(message, message_size,
                     "cannot allocate %zu bytes of split-K scratch",
                     scratch_bytes);
            return BM_ERR_MEMORY;
        }
    }
    bm_gemm_plan copy = *plan;
    *encode = ^(id<MTLCommandBuffer> buffer) {
      // A concurrent encoder lets the threadgroups of one pass's dispatch run
      // beside those of the next, so a pass of part blocks fills the last wave
      // of the main pass rather than waiting for it. The passes write disjoint
      // parts of C, so nothing needs an order between them. Split-K plans keep
      // copy.concurrent == 0 so the reduction pass follows the partial sums in
      // one serial encoder.
      id<MTLComputeCommandEncoder> encoder =
          copy.concurrent
              ? [buffer computeCommandEncoderWithDispatchType:
                            MTLDispatchTypeConcurrent]
              : [buffer computeCommandEncoder];
      bm_gemm_encode_split(encoder, built.state, reduce, &copy, a, b, c,
                           scratch);
      [encoder endEncoding];
    };
    return BM_OK;
}

static uint32_t xorshift(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void fill_unit(int8_t *x, size_t count, uint32_t seed)
{
    uint32_t state = seed;
    for (size_t i = 0; i < count; i++) {
        x[i] = (int8_t)(xorshift(&state) % 3u) - 1;
    }
}

static id<MTLBuffer> unit_buffer(id<MTLDevice> device, const int8_t *x,
                                 size_t count, int half)
{
    id<MTLBuffer> buffer =
        [device newBufferWithLength:count * (half ? 2 : 4)
                            options:MTLResourceStorageModeShared];
    for (size_t i = 0; buffer != nil && i < count; i++) {
        if (half) {
            ((_Float16 *)buffer.contents)[i] = (_Float16)x[i];
        } else {
            ((float *)buffer.contents)[i] = (float)x[i];
        }
    }
    return buffer;
}

bm_status apple_ours_check_exact(id<MTLDevice> device,
                                 id<MTLCommandQueue> queue, int half,
                                 uint64_t m, uint64_t n, uint64_t k,
                                 apple_ours_exact *exact, char *message,
                                 size_t message_size)
{
    memset(exact, 0, sizeof *exact);
    if (m * n * k > APPLE_OURS_EXACT_LIMIT || (half && k > 2048)) {
        return BM_OK;
    }
    int8_t *a = malloc(m * k);
    int8_t *b = malloc(k * n);
    if (a == NULL || b == NULL) {
        free(a);
        free(b);
        snprintf(message, message_size, "cannot allocate the exact inputs");
        return BM_ERR_MEMORY;
    }
    fill_unit(a, m * k, 0x6b43a9b5u);
    fill_unit(b, k * n, 0x1f83d9abu);
    bm_status status = BM_OK;
    @autoreleasepool {
        id<MTLBuffer> a_buffer = unit_buffer(device, a, m * k, half);
        id<MTLBuffer> b_buffer = unit_buffer(device, b, k * n, half);
        id<MTLBuffer> c_buffer =
            [device newBufferWithLength:m * n * (half ? 2 : 4)
                                options:MTLResourceStorageModeShared];
        if (a_buffer == nil || b_buffer == nil || c_buffer == nil) {
            snprintf(message, message_size,
                     "cannot allocate the exact buffers");
            status = BM_ERR_MEMORY;
        }
        apple_ours_encoder encode = nil;
        bm_gemm_plan plan;
        if (status == BM_OK) {
            memset(c_buffer.contents, 0xff, c_buffer.length);
            status = apple_ours_prepare(device, half, m, n, k, a_buffer,
                                        b_buffer, c_buffer, &encode, &plan,
                                        message, message_size);
        }
        if (status == BM_OK) {
            id<MTLCommandBuffer> buffer = [queue commandBuffer];
            encode(buffer);
            [buffer commit];
            [buffer waitUntilCompleted];
            if (buffer.status != MTLCommandBufferStatusCompleted) {
                snprintf(message, message_size,
                         "the exact-input GEMM failed: %s",
                         buffer.error.localizedDescription.UTF8String);
                status = BM_ERR_METAL;
            }
        }
        for (uint64_t r = 0; status == BM_OK && r < m; r++) {
            for (uint64_t col = 0; col < n; col++) {
                int32_t want = 0;
                for (uint64_t i = 0; i < k; i++) {
                    want += a[r * k + i] * b[i * n + col];
                }
                uint64_t at = r * n + col;
                int same;
                if (half) {
                    _Float16 w = (_Float16)want;
                    same = memcmp(&w, (const _Float16 *)c_buffer.contents + at,
                                  sizeof w) == 0;
                } else {
                    float w = (float)want;
                    same = memcmp(&w, (const float *)c_buffer.contents + at,
                                  sizeof w) == 0;
                }
                exact->mismatches += (uint64_t)!same;
            }
        }
        exact->ran = status == BM_OK;
    }
    free(a);
    free(b);
    return status;
}

bm_status apple_ours_judge(const bm_gemm_plan *plan,
                           const apple_ours_exact *exact, bm_result *result,
                           apple_outcome *out)
{
    int bound = strstr(out->check, "bound=acc_f32") != NULL;
    int exact_pass = !exact->ran || exact->mismatches == 0;
    out->check_pass = out->check_pass && bound && exact_pass;
    size_t used = strlen(out->check);
    if (exact->ran) {
        snprintf(out->check + used, sizeof out->check - used,
                 " exact_mismatches=%llu",
                 (unsigned long long)exact->mismatches);
    } else {
        snprintf(out->check + used, sizeof out->check - used,
                 " exact=skipped");
    }
    const bm_gemm_tile *t = &plan->passes[0].tile;
    bm_status status = apple_param(result, "tile", "%ux%ux%u sg=%ux%u pad=%u "
                                   "swizzle=%u stages=%u",
                                   t->bm, t->bn, t->bk, t->sg_m, t->sg_n,
                                   t->pad, t->swizzle, t->stages);
    uint32_t groups = 0;
    for (uint32_t p = 0; p < plan->pass_count; p++) {
        groups += plan->passes[p].groups;
    }
    if (status == BM_OK) {
        status = apple_param(result, "passes", "%u", plan->pass_count);
    }
    if (status == BM_OK) {
        status = apple_param(result, "splits", "%u", plan->splits);
    }
    if (status == BM_OK) {
        status = apple_param(result, "encode", "%s",
                             plan->concurrent ? "concurrent" : "serial");
    }
    if (status == BM_OK) {
        status = apple_param(result, "threadgroups", "%llu",
                             (unsigned long long)groups * plan->splits);
    }
    return status;
}
