// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple_gap.h"
#include "gpu_chain.h"
#include "gpu_submit.h"

const char bm_chain_source[] =
    "// SPDX-License-Identifier: Apache-2.0\n"
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "// Op 0 adds y, 1 multiplies by y, 2 is fma(a * c + y), 3 is max(c, y).\n"
    "inline float chain_apply(float c, float y, uint op, float a)\n"
    "{\n"
    "    switch (op) {\n"
    "    case 0: return c + y;\n"
    "    case 1: return c * y;\n"
    "    case 2: return fma(a, c, y);\n"
    "    default: return fmax(c, y);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void chain_op(device const float *in [[buffer(0)]],\n"
    "                     device const float *y [[buffer(1)]],\n"
    "                     device float *out [[buffer(2)]],\n"
    "                     constant uint &n [[buffer(3)]],\n"
    "                     constant uint &op [[buffer(4)]],\n"
    "                     constant float &a [[buffer(5)]],\n"
    "                     uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    if (i >= n) {\n"
    "        return;\n"
    "    }\n"
    "    out[i] = chain_apply(in[i], y[i], op, a);\n"
    "}\n";

// Threads per threadgroup for every chain dispatch: a chain is memory bound at
// every size it is timed at, so the width only has to keep the GPU's cores fed.
#define CHAIN_THREADS 256

// The longest chain a caller may ask for.
#define CHAIN_MAX_OPS 64

// The fused kernel's source for a chain of ops ops: one statement per op, over
// the running value and the element of y, both held in registers. The chain is
// then a straight sequence the compiler schedules and keeps fused, rather than
// a loop over a table read at run time, which cost three times as much at a
// million values: sixteen dependent passes through a switch inside a loop the
// compiler cannot unroll.
static NSString *fused_source(unsigned ops)
{
    NSMutableString *source = [NSMutableString string];
    [source
        appendString:
            @"#include <metal_stdlib>\n"
             "using namespace metal;\n"
             "\n"
             "kernel void chain_fused(device const float *x [[buffer(0)]],\n"
             "                        device const float *y [[buffer(1)]],\n"
             "                        device float *out [[buffer(2)]],\n"
             "                        constant uint &n [[buffer(3)]],\n"
             "                        constant float &a [[buffer(4)]],\n"
             "                        uint i [[thread_position_in_grid]])\n"
             "{\n"
             "    if (i >= n) {\n"
             "        return;\n"
             "    }\n"
             "    float c = x[i];\n"
             "    float t = y[i];\n"];
    for (unsigned op = 0; op < ops; op++) {
        switch (bm_chain_op_at(op)) {
        case 0:
            [source appendString:@"    c = c + t;\n"];
            break;
        case 1:
            [source appendString:@"    c = c * t;\n"];
            break;
        case 2:
            [source appendString:@"    c = fma(a, c, t);\n"];
            break;
        default:
            [source appendString:@"    c = fmax(c, t);\n"];
            break;
        }
    }
    [source appendString:@"    out[i] = c;\n}\n"];
    return source;
}

unsigned bm_chain_op_at(unsigned index)
{
    return index % BM_CHAIN_OPS;
}

const char *bm_chain_mode_name(bm_chain_mode mode)
{
    switch (mode) {
    case BM_CHAIN_FUSED:
        return "fused";
    case BM_CHAIN_ENCODED:
        return "encoded";
    }
    return NULL;
}

void bm_chain_reference(const float *x, const float *y, size_t n, unsigned ops,
                        float a, float *out)
{
    for (size_t i = 0; i < n; i++) {
        float c = x[i];
        for (unsigned o = 0; o < ops; o++) {
            switch (bm_chain_op_at(o)) {
            case 0:
                c = c + y[i];
                break;
            case 1:
                c = c * y[i];
                break;
            case 2:
                c = fmaf(a, c, y[i]);
                break;
            default:
                c = fmaxf(c, y[i]);
                break;
            }
        }
        out[i] = c;
    }
}

struct bm_chain {
    unsigned ops;
    size_t n;
    uint32_t threads;
    bm_submit *submit;
    // Every Metal object retained, the way src/clocks.m holds a GPU load.
    void *x;
    void *y;
    void *scratch[2];
    void *out;
    void *fused;
    void *op_pipeline;
    // The chain's constants: n, the op of each command, and the fma scalar.
    void *width;
    void *indices;
    void *scalar;
};

static void release(void *object)
{
    if (object != NULL) {
        CFRelease((CFTypeRef)object);
    }
}

static id<MTLBuffer> new_shared(id<MTLDevice> device, size_t bytes)
{
    return [device newBufferWithLength:bytes > 0 ? bytes : 4
                               options:MTLResourceStorageModeShared];
}

// Where op index of a chain of dispatches reads and writes. The running value
// alternates between two scratch buffers and the last op writes the output, so
// a chain of ops ops is ops dispatches and no copy.
static id<MTLBuffer> encoded_input(const bm_chain *chain, unsigned index)
{
    if (index == 0) {
        return (__bridge id<MTLBuffer>)chain->x;
    }
    return (__bridge id<MTLBuffer>)(index % 2 == 1 ? chain->scratch[0]
                                                 : chain->scratch[1]);
}

static id<MTLBuffer> encoded_output(const bm_chain *chain, unsigned index)
{
    if (index + 1 == chain->ops) {
        return (__bridge id<MTLBuffer>)chain->out;
    }
    return (__bridge id<MTLBuffer>)(index % 2 == 0 ? chain->scratch[0]
                                                 : chain->scratch[1]);
}

bm_status bm_chain_open(bm_submit *submit, unsigned ops, size_t n,
                        bm_chain **out, char *message, size_t message_size)
{
    if (submit == NULL || out == NULL || ops == 0 || ops > CHAIN_MAX_OPS ||
        n == 0 || n > UINT32_MAX) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_chain *chain = calloc(1, sizeof *chain);
    if (chain == NULL) {
        return BM_ERR_MEMORY;
    }
    chain->ops = ops;
    chain->n = n;
    chain->submit = submit;
    chain->threads =
        (uint32_t)(n < CHAIN_THREADS ? n : (size_t)CHAIN_THREADS);

    float *x = malloc(n * sizeof(float));
    float *y = malloc(n * sizeof(float));
    if (x == NULL || y == NULL) {
        free(x);
        free(y);
        free(chain);
        return BM_ERR_MEMORY;
    }
    bm_apple_fill(x, n, 0x9e3779b9u);
    bm_apple_fill(y, n, 0x2545f491u);

    @autoreleasepool {
        id<MTLDevice> device = bm_submit_device(submit);
        id<MTLBuffer> buffers[6];
        buffers[0] = new_shared(device, n * sizeof(float)); // x
        buffers[1] = new_shared(device, n * sizeof(float)); // y
        buffers[2] = new_shared(device, n * sizeof(float)); // scratch
        buffers[3] = new_shared(device, n * sizeof(float)); // scratch
        buffers[4] = new_shared(device, n * sizeof(float)); // out
        buffers[5] = new_shared(device, sizeof(uint32_t));  // n
        id<MTLBuffer> indices = new_shared(device, ops * sizeof(uint32_t));
        id<MTLBuffer> scalar = new_shared(device, sizeof(float));
        int allocated = indices != nil && scalar != nil;
        for (size_t i = 0; i < 6; i++) {
            allocated = allocated && buffers[i] != nil;
        }
        if (!allocated) {
            free(x);
            free(y);
            free(chain);
            snprintf(message, message_size, "cannot allocate the chain buffers");
            return BM_ERR_MEMORY;
        }
        memcpy(buffers[0].contents, x, n * sizeof(float));
        memcpy(buffers[1].contents, y, n * sizeof(float));
        uint32_t width = (uint32_t)n;
        memcpy(buffers[5].contents, &width, sizeof width);
        for (unsigned op = 0; op < ops; op++) {
            uint32_t value = bm_chain_op_at(op);
            memcpy((uint32_t *)indices.contents + op, &value, sizeof value);
        }
        float a = BM_CHAIN_A;
        memcpy(scalar.contents, &a, sizeof a);

        chain->x = (void *)CFBridgingRetain(buffers[0]);
        chain->y = (void *)CFBridgingRetain(buffers[1]);
        chain->scratch[0] = (void *)CFBridgingRetain(buffers[2]);
        chain->scratch[1] = (void *)CFBridgingRetain(buffers[3]);
        chain->out = (void *)CFBridgingRetain(buffers[4]);
        chain->width = (void *)CFBridgingRetain(buffers[5]);
        chain->indices = (void *)CFBridgingRetain(indices);
        chain->scalar = (void *)CFBridgingRetain(scalar);

        id<MTLComputePipelineState> fused = bm_submit_pipeline(
            submit, fused_source(ops).UTF8String, "chain_fused", message,
            message_size);
        id<MTLComputePipelineState> one = bm_submit_pipeline(
            submit, bm_chain_source, "chain_op", message, message_size);
        if (fused == nil || one == nil) {
            chain->fused = (void *)CFBridgingRetain(fused);
            chain->op_pipeline = (void *)CFBridgingRetain(one);
            bm_chain_close(chain);
            return BM_ERR_METAL;
        }
        chain->fused = (void *)CFBridgingRetain(fused);
        chain->op_pipeline = (void *)CFBridgingRetain(one);
    }
    free(x);
    free(y);
    *out = chain;
    return BM_OK;
}

void bm_chain_close(bm_chain *chain)
{
    if (chain == NULL) {
        return;
    }
    release(chain->x);
    release(chain->y);
    release(chain->scratch[0]);
    release(chain->scratch[1]);
    release(chain->out);
    release(chain->width);
    release(chain->indices);
    release(chain->scalar);
    release(chain->fused);
    release(chain->op_pipeline);
    free(chain);
}

static void encode_op(id<MTLComputeCommandEncoder> encoder, bm_chain *chain,
                      unsigned op)
{
    id<MTLBuffer> indices = (__bridge id<MTLBuffer>)chain->indices;
    [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)
                                         chain->op_pipeline];
    [encoder setBuffer:encoded_input(chain, op) offset:0 atIndex:0];
    [encoder setBuffer:(__bridge id<MTLBuffer>)chain->y offset:0 atIndex:1];
    [encoder setBuffer:encoded_output(chain, op) offset:0 atIndex:2];
    [encoder setBuffer:(__bridge id<MTLBuffer>)chain->width
                offset:0
               atIndex:3];
    [encoder setBuffer:indices offset:op * sizeof(uint32_t) atIndex:4];
    [encoder setBuffer:(__bridge id<MTLBuffer>)chain->scalar
                offset:0
               atIndex:5];
    [encoder dispatchThreads:MTLSizeMake(chain->n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(chain->threads, 1, 1)];
}

bm_status bm_chain_run(bm_chain *chain, bm_chain_mode mode,
                       bm_submit_completion completion, bm_gpu_timing *out)
{
    if (chain == NULL || bm_chain_mode_name(mode) == NULL) {
        return BM_ERR_ARG;
    }
    bm_submit_encode encode = nil;
    switch (mode) {
    case BM_CHAIN_FUSED:
        encode = ^(id<MTLCommandBuffer> buffer) {
          id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
          [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)
                                               chain->fused];
          [encoder setBuffer:(__bridge id<MTLBuffer>)chain->x
                      offset:0
                     atIndex:0];
          [encoder setBuffer:(__bridge id<MTLBuffer>)chain->y
                      offset:0
                     atIndex:1];
          [encoder setBuffer:(__bridge id<MTLBuffer>)chain->out
                      offset:0
                     atIndex:2];
          [encoder setBuffer:(__bridge id<MTLBuffer>)chain->width
                      offset:0
                     atIndex:3];
          [encoder setBuffer:(__bridge id<MTLBuffer>)chain->scalar
                      offset:0
                     atIndex:4];
          [encoder dispatchThreads:MTLSizeMake(chain->n, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(chain->threads, 1, 1)];
          [encoder endEncoding];
        };
        break;
    case BM_CHAIN_ENCODED:
        encode = ^(id<MTLCommandBuffer> buffer) {
          id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
          for (unsigned op = 0; op < chain->ops; op++) {
              encode_op(encoder, chain, op);
          }
          [encoder endEncoding];
        };
        break;
    default:
        return BM_ERR_ARG;
    }
    return bm_submit_run(chain->submit, completion, encode, out);
}

void bm_chain_invalidate(bm_chain *chain)
{
    if (chain == NULL) {
        return;
    }
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)chain->out;
    float *values = out.contents;
    for (size_t i = 0; i < chain->n; i++) {
        values[i] = NAN;
    }
}

const float *bm_chain_x(const bm_chain *chain)
{
    return chain != NULL
               ? (const float *)((__bridge id<MTLBuffer>)chain->x).contents
               : NULL;
}

const float *bm_chain_y(const bm_chain *chain)
{
    return chain != NULL
               ? (const float *)((__bridge id<MTLBuffer>)chain->y).contents
               : NULL;
}

const float *bm_chain_output(const bm_chain *chain, bm_chain_mode mode)
{
    if (chain == NULL || bm_chain_mode_name(mode) == NULL) {
        return NULL;
    }
    return (const float *)((__bridge id<MTLBuffer>)chain->out).contents;
}

unsigned bm_chain_ops(const bm_chain *chain)
{
    return chain != NULL ? chain->ops : 0;
}

double bm_chain_bytes(const bm_chain *chain, bm_chain_mode mode)
{
    if (chain == NULL || bm_chain_mode_name(mode) == NULL) {
        return 0.0;
    }
    double values = (double)chain->n * sizeof(float);
    // The fused kernel reads both inputs once and writes the output once; a
    // chain of dispatches moves the running value in and out once per op.
    return mode == BM_CHAIN_FUSED ? 3.0 * values
                                  : 2.0 * values * (double)chain->ops;
}
