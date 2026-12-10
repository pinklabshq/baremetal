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

// The four ops, once each and once for four values at a time, so a generated
// kernel applies an op by calling one of these. A hop through an inline
// function the compiler inlines away is what lets one generator write the
// single chain, a chain of four values a thread and a batch of chains.
static NSString *op_helpers(void)
{
    return @"inline float4 op_add4(float4 c, float4 t, float a) "
            "{ return c + t; }\n"
            "inline float4 op_mul4(float4 c, float4 t, float a) "
            "{ return c * t; }\n"
            "inline float4 op_fma4(float4 c, float4 t, float a) "
            "{ return fma(float4(a), c, t); }\n"
            "inline float4 op_max4(float4 c, float4 t, float a) "
            "{ return fmax(c, t); }\n"
            "inline float op_add(float c, float t, float a) "
            "{ return c + t; }\n"
            "inline float op_mul(float c, float t, float a) "
            "{ return c * t; }\n"
            "inline float op_fma(float c, float t, float a) "
            "{ return fma(a, c, t); }\n"
            "inline float op_max(float c, float t, float a) "
            "{ return fmax(c, t); }\n";
}

static const char *op_helper_name(unsigned op, int four)
{
    switch (op) {
    case 0:
        return four ? "op_add4" : "op_add";
    case 1:
        return four ? "op_mul4" : "op_mul";
    case 2:
        return four ? "op_fma4" : "op_fma";
    default:
        return four ? "op_max4" : "op_max";
    }
}

// One statement an op over the values a thread holds: c through op against t.
static void emit_ops(NSMutableString *source, unsigned ops, int four)
{
    for (unsigned op = 0; op < ops; op++) {
        [source appendFormat:@"        c = %s(c, t, a);\n",
                             op_helper_name(bm_chain_op_at(op), four)];
    }
}

// The source for a chain of ops ops: one statement per op over the running
// value and the element of y, both held in registers, rather than a loop over a
// table read at run time, which cost three times as much at a million values:
// sixteen dependent passes through a switch inside a loop the compiler cannot
// unroll.
//
// The fused kernel takes four values a thread and does the four chains beside
// each other, so the sixteen dependent steps of one element no longer stand
// between a thread and its next load. The grid covers ceil(n / 4) threads and
// the last of them takes the one to three values that do not fill a group:
// one dispatch at every size, and the same rounded operations in the same order
// per element, so every answer is bit for bit what a scalar chain gives.
//
// The batch kernels are the same chain over jobs jobs at once, each job n values
// long and stride values after the last. Their grid's x is a group of four
// values within a job and its y is the job, so one dispatch covers the batch
// and no thread divides to find which job it is in. The chain keeps its buffers
// where a job starts on a multiple of four values; a stride that does not is
// read one value a thread.
static NSString *chain_source(unsigned ops)
{
    NSMutableString *source = [NSMutableString string];
    [source appendString:@"#include <metal_stdlib>\n"
                           "using namespace metal;\n"
                           "\n"];
    [source appendString:op_helpers()];
    [source
        appendString:
            @"kernel void chain_fused(device const float *x [[buffer(0)]],\n"
             "                        device const float *y [[buffer(1)]],\n"
             "                        device float *out [[buffer(2)]],\n"
             "                        constant uint &n [[buffer(3)]],\n"
             "                        constant float &a [[buffer(4)]],\n"
             "                        uint i [[thread_position_in_grid]])\n"
             "{\n"
             "    if (i >= n) {\n        return;\n    }\n"
             "    float c = x[i];\n"
             "    float t = y[i];\n"];
    emit_ops(source, ops, 0);
    [source appendString:@"    out[i] = c;\n}\n"];

    [source
        appendString:
            @"\n"
             "kernel void chain_batch4(device const float *x [[buffer(0)]],\n"
             "                         device const float *y [[buffer(1)]],\n"
             "                         device float *out [[buffer(2)]],\n"
             "                         constant uint &n [[buffer(3)]],\n"
             "                         constant uint &stride [[buffer(4)]],\n"
             "                         constant float &a [[buffer(5)]],\n"
             "                         uint2 i [[thread_position_in_grid]])\n"
             "{\n"
             "    uint in_job = i.x * 4;\n"
             "    uint at = i.y * stride + in_job;\n"
             "    if (in_job + 4 <= n) {\n"
             "        float4 c = *(device const float4 *)(x + at);\n"
             "        float4 t = *(device const float4 *)(y + at);\n"];
    emit_ops(source, ops, 1);
    [source appendString:
                @"        *(device float4 *)(out + at) = c;\n"
                 "    } else if (in_job < n) {\n"
                 "        for (uint k = in_job; k < n; k++) {\n"
                 "            float c = x[at + k - in_job];\n"
                 "            float t = y[at + k - in_job];\n"];
    emit_ops(source, ops, 0);
    [source appendString:
                @"            out[at + k - in_job] = c;\n"
                 "        }\n    }\n}\n"];

    [source
        appendString:
            @"\n"
             "kernel void chain_batch1(device const float *x [[buffer(0)]],\n"
             "                         device const float *y [[buffer(1)]],\n"
             "                         device float *out [[buffer(2)]],\n"
             "                         constant uint &n [[buffer(3)]],\n"
             "                         constant uint &stride [[buffer(4)]],\n"
             "                         constant float &a [[buffer(5)]],\n"
             "                         uint2 i [[thread_position_in_grid]])\n"
             "{\n"
             "    if (i.x >= n) {\n        return;\n    }\n"
             "    uint at = i.y * stride + i.x;\n"
             "    float c = x[at];\n"
             "    float t = y[at];\n"];
    emit_ops(source, ops, 0);
    [source appendString:@"    out[at] = c;\n}\n"];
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
    // Threads per threadgroup of each grid: the encoded path and the fused path
    // both dispatch a thread a value.
    uint32_t threads;
    uint32_t fused_threads;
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
    chain->fused_threads =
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
            submit, chain_source(ops).UTF8String, "chain_fused", message,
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
              threadsPerThreadgroup:MTLSizeMake(chain->fused_threads, 1, 1)];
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

struct bm_chain_batch {
    unsigned ops;
    unsigned jobs;
    size_t n;
    size_t stride;
    // The grid's shape: a group of four values within a job in x, the job in y.
    uint32_t groups;
    uint32_t threads;
    bm_submit *submit;
    void *x;
    void *y;
    void *out;
    void *pipeline;
    // The batch's constants: the values a job, the values between jobs, and the
    // chain's fma scalar.
    void *width;
    void *gap;
    void *scalar;
};

// The longest chain a caller may ask for, and the most jobs one batch carries.
#define BATCH_MAX_JOBS (1u << 20)

bm_status bm_chain_batch_open(bm_submit *submit, unsigned jobs, size_t n,
                              size_t stride, unsigned ops,
                              bm_chain_batch **out, char *message,
                              size_t message_size)
{
    if (submit == NULL || out == NULL || ops == 0 || ops > CHAIN_MAX_OPS ||
        jobs == 0 || jobs > BATCH_MAX_JOBS || n == 0 || n > UINT32_MAX) {
        return BM_ERR_ARG;
    }
    if (stride == 0) {
        stride = n;
    }
    if (stride < n || stride > UINT32_MAX || (size_t)jobs > SIZE_MAX / stride ||
        (size_t)jobs * stride > SIZE_MAX / sizeof(float) / 3) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_chain_batch *batch = calloc(1, sizeof *batch);
    if (batch == NULL) {
        return BM_ERR_MEMORY;
    }
    batch->ops = ops;
    batch->jobs = jobs;
    batch->n = n;
    batch->stride = stride;
    batch->submit = submit;
    batch->groups = (uint32_t)((n + 3) / 4);
    // A stride of four values or more keeps every job's first value a whole
    // group in, which is what the four-value kernel needs; anything else is read
    // a value a thread.
    const int four = (int)(stride % 4 == 0);
    uint32_t width = four ? batch->groups : (uint32_t)n;
    batch->threads = width < CHAIN_THREADS ? width : CHAIN_THREADS;

    size_t values = (size_t)jobs * stride;
    float *x = malloc(values * sizeof(float));
    float *y = malloc(values * sizeof(float));
    if (x == NULL || y == NULL) {
        free(x);
        free(y);
        free(batch);
        return BM_ERR_MEMORY;
    }
    bm_apple_fill(x, values, 0x9e3779b9u);
    bm_apple_fill(y, values, 0x2545f491u);

    @autoreleasepool {
        id<MTLDevice> device = bm_submit_device(submit);
        id<MTLBuffer> buffers[3];
        buffers[0] = new_shared(device, values * sizeof(float));
        buffers[1] = new_shared(device, values * sizeof(float));
        buffers[2] = new_shared(device, values * sizeof(float));
        id<MTLBuffer> width_buffer = new_shared(device, sizeof(uint32_t));
        id<MTLBuffer> gap_buffer = new_shared(device, sizeof(uint32_t));
        id<MTLBuffer> scalar = new_shared(device, sizeof(float));
        int allocated = width_buffer != nil && gap_buffer != nil &&
                        scalar != nil;
        for (size_t i = 0; i < 3; i++) {
            allocated = allocated && buffers[i] != nil;
        }
        if (!allocated) {
            free(x);
            free(y);
            free(batch);
            snprintf(message, message_size,
                     "cannot allocate the batch's buffers");
            return BM_ERR_MEMORY;
        }
        memcpy(buffers[0].contents, x, values * sizeof(float));
        memcpy(buffers[1].contents, y, values * sizeof(float));
        uint32_t size = (uint32_t)n;
        memcpy(width_buffer.contents, &size, sizeof size);
        uint32_t gap = (uint32_t)stride;
        memcpy(gap_buffer.contents, &gap, sizeof gap);
        float a = BM_CHAIN_A;
        memcpy(scalar.contents, &a, sizeof a);

        batch->x = (void *)CFBridgingRetain(buffers[0]);
        batch->y = (void *)CFBridgingRetain(buffers[1]);
        batch->out = (void *)CFBridgingRetain(buffers[2]);
        batch->width = (void *)CFBridgingRetain(width_buffer);
        batch->gap = (void *)CFBridgingRetain(gap_buffer);
        batch->scalar = (void *)CFBridgingRetain(scalar);

        id<MTLComputePipelineState> kernel = bm_submit_pipeline(
            submit, chain_source(ops).UTF8String,
            four ? "chain_batch4" : "chain_batch1", message, message_size);
        if (kernel == nil) {
            bm_chain_batch_close(batch);
            return BM_ERR_METAL;
        }
        batch->pipeline = (void *)CFBridgingRetain(kernel);
    }
    free(x);
    free(y);
    *out = batch;
    return BM_OK;
}

void bm_chain_batch_close(bm_chain_batch *batch)
{
    if (batch == NULL) {
        return;
    }
    release(batch->x);
    release(batch->y);
    release(batch->out);
    release(batch->pipeline);
    release(batch->width);
    release(batch->gap);
    release(batch->scalar);
    free(batch);
}

bm_status bm_chain_batch_run(bm_chain_batch *batch,
                             bm_submit_completion completion,
                             bm_gpu_timing *out)
{
    if (batch == NULL) {
        return BM_ERR_ARG;
    }
    bm_submit_encode encode = ^(id<MTLCommandBuffer> buffer) {
      id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
      [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)
                                           batch->pipeline];
      [encoder setBuffer:(__bridge id<MTLBuffer>)batch->x offset:0 atIndex:0];
      [encoder setBuffer:(__bridge id<MTLBuffer>)batch->y offset:0 atIndex:1];
      [encoder setBuffer:(__bridge id<MTLBuffer>)batch->out offset:0 atIndex:2];
      [encoder setBuffer:(__bridge id<MTLBuffer>)batch->width
                  offset:0
                 atIndex:3];
      [encoder setBuffer:(__bridge id<MTLBuffer>)batch->gap offset:0 atIndex:4];
      [encoder
          setBuffer:(__bridge id<MTLBuffer>)batch->scalar
             offset:0
            atIndex:5];
      [encoder dispatchThreads:MTLSizeMake(batch->stride % 4 == 0
                                              ? (NSUInteger)batch->groups
                                              : (NSUInteger)batch->n,
                                          batch->jobs, 1)
          threadsPerThreadgroup:MTLSizeMake(batch->threads, 1, 1)];
      [encoder endEncoding];
    };
    return bm_submit_run(batch->submit, completion, encode, out);
}

void bm_chain_batch_invalidate(bm_chain_batch *batch)
{
    if (batch == NULL) {
        return;
    }
    float *values = ((__bridge id<MTLBuffer>)batch->out).contents;
    size_t count = (size_t)batch->jobs * batch->stride;
    for (size_t i = 0; i < count; i++) {
        values[i] = NAN;
    }
}

const float *bm_chain_batch_x(const bm_chain_batch *batch)
{
    return batch != NULL
               ? (const float *)((__bridge id<MTLBuffer>)batch->x).contents
               : NULL;
}

const float *bm_chain_batch_y(const bm_chain_batch *batch)
{
    return batch != NULL
               ? (const float *)((__bridge id<MTLBuffer>)batch->y).contents
               : NULL;
}

const float *bm_chain_batch_output(const bm_chain_batch *batch)
{
    return batch != NULL
               ? (const float *)((__bridge id<MTLBuffer>)batch->out).contents
               : NULL;
}

unsigned bm_chain_batch_ops(const bm_chain_batch *batch)
{
    return batch != NULL ? batch->ops : 0;
}

unsigned bm_chain_batch_jobs(const bm_chain_batch *batch)
{
    return batch != NULL ? batch->jobs : 0;
}

size_t bm_chain_batch_n(const bm_chain_batch *batch)
{
    return batch != NULL ? batch->n : 0;
}

size_t bm_chain_batch_stride(const bm_chain_batch *batch)
{
    return batch != NULL ? batch->stride : 0;
}

double bm_chain_batch_bytes(const bm_chain_batch *batch)
{
    if (batch == NULL) {
        return 0.0;
    }
    return 3.0 * (double)batch->jobs * (double)batch->n * sizeof(float);
}

void bm_chain_batch_reference(const float *x, const float *y, size_t jobs,
                              size_t n, size_t stride, unsigned ops, float a,
                              float *out)
{
    if (x == NULL || y == NULL || out == NULL) {
        return;
    }
    if (stride == 0) {
        stride = n;
    }
    for (size_t job = 0; job < jobs; job++) {
        size_t at = job * stride;
        bm_chain_reference(x + at, y + at, n, ops, a, out + at);
    }
}
