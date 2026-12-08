// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <baremetal/bandwidth.h>
#include <baremetal/timing.h>

static const char stream_source[] =
    "// SPDX-License-Identifier: Apache-2.0\n"
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "kernel void bm_stream_fill(device float4 *x [[buffer(0)]],\n"
    "                           constant float &value [[buffer(1)]],\n"
    "                           uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    x[i] = float4(value);\n"
    "}\n"
    "\n"
    "kernel void bm_stream_copy(device float4 *a [[buffer(0)]],\n"
    "                           device float4 *b [[buffer(1)]],\n"
    "                           device float4 *c [[buffer(2)]],\n"
    "                           constant float &s [[buffer(3)]],\n"
    "                           uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    c[i] = a[i];\n"
    "}\n"
    "\n"
    "kernel void bm_stream_scale(device float4 *a [[buffer(0)]],\n"
    "                            device float4 *b [[buffer(1)]],\n"
    "                            device float4 *c [[buffer(2)]],\n"
    "                            constant float &s [[buffer(3)]],\n"
    "                            uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    b[i] = s * c[i];\n"
    "}\n"
    "\n"
    "kernel void bm_stream_add(device float4 *a [[buffer(0)]],\n"
    "                          device float4 *b [[buffer(1)]],\n"
    "                          device float4 *c [[buffer(2)]],\n"
    "                          constant float &s [[buffer(3)]],\n"
    "                          uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    c[i] = a[i] + b[i];\n"
    "}\n"
    "\n"
    "kernel void bm_stream_triad(device float4 *a [[buffer(0)]],\n"
    "                            device float4 *b [[buffer(1)]],\n"
    "                            device float4 *c [[buffer(2)]],\n"
    "                            constant float &s [[buffer(3)]],\n"
    "                            uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    a[i] = b[i] + s * c[i];\n"
    "}\n";

// GPU threads per threadgroup of every dispatch.
#define GROUP_THREADS 256

static NSString *const op_kernels[BM_STREAM_OP_COUNT] = {
    @"bm_stream_copy",
    @"bm_stream_scale",
    @"bm_stream_add",
    @"bm_stream_triad",
};

const char *bm_stream_kernel_source(void)
{
    return stream_source;
}

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message != NULL && message_size > 0) {
        snprintf(message, message_size, "%s", text);
    }
}

static void set_error_message(char *message, size_t message_size,
                              NSError *error, const char *fallback)
{
    const char *text = error != nil ? error.localizedDescription.UTF8String
                                    : NULL;
    set_message(message, message_size, text != NULL ? text : fallback);
}

// One size's buffers and the pipeline of the operation being timed.
typedef struct gpu_run {
    __unsafe_unretained id<MTLCommandQueue> queue;
    __unsafe_unretained id<MTLComputePipelineState> pipeline;
    __unsafe_unretained id<MTLBuffer> arrays[3];
    NSUInteger elements;
} gpu_run;

static void dispatch_over(id<MTLComputeCommandEncoder> encoder,
                          NSUInteger elements)
{
    [encoder dispatchThreads:MTLSizeMake(elements, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(GROUP_THREADS, 1, 1)];
}

static bm_status gpu_sample(void *ctx, uint64_t *ns)
{
    const gpu_run *run = ctx;
    @autoreleasepool {
        id<MTLCommandBuffer> buffer = [run->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
        if (buffer == nil || encoder == nil) {
            return BM_ERR_METAL;
        }
        float scalar = (float)BM_STREAM_SCALAR;
        [encoder setComputePipelineState:run->pipeline];
        for (NSUInteger k = 0; k < 3; k++) {
            [encoder setBuffer:run->arrays[k] offset:0 atIndex:k];
        }
        [encoder setBytes:&scalar length:sizeof scalar atIndex:3];
        dispatch_over(encoder, run->elements);
        [encoder endEncoding];

        bm_gpu_timing timing;
        bm_status status = bm_gpu_time(buffer, &timing);
        if (status != BM_OK) {
            return status;
        }
        *ns = timing.gpu_ns;
    }
    return BM_OK;
}

static bm_status finish(id<MTLCommandBuffer> buffer)
{
    [buffer commit];
    [buffer waitUntilCompleted];
    return buffer.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                             : BM_ERR_GPU;
}

// Writes a = 2, b = 2 and c = 0 into every element.
static bm_status fill(const gpu_run *run,
                      id<MTLComputePipelineState> fill_pipeline)
{
    static const float values[3] = {2.0f, 2.0f, 0.0f};
    @autoreleasepool {
        id<MTLCommandBuffer> buffer = [run->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
        if (buffer == nil || encoder == nil) {
            return BM_ERR_METAL;
        }
        [encoder setComputePipelineState:fill_pipeline];
        for (NSUInteger k = 0; k < 3; k++) {
            [encoder setBuffer:run->arrays[k] offset:0 atIndex:0];
            [encoder setBytes:&values[k] length:sizeof values[k] atIndex:1];
            dispatch_over(encoder, run->elements);
        }
        [encoder endEncoding];
        return finish(buffer);
    }
}

// Copies each array into staging and compares every float with expect, so the
// check reads what the GPU wrote and nothing the CPU kept.
static bm_status check(const gpu_run *run, id<MTLBuffer> staging,
                       const double expect[3], double *sum,
                       uint64_t *mismatches)
{
    *sum = 0.0;
    *mismatches = 0;
    NSUInteger floats = run->elements * 4;
    for (NSUInteger k = 0; k < 3; k++) {
        @autoreleasepool {
            id<MTLCommandBuffer> buffer = [run->queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [buffer blitCommandEncoder];
            if (buffer == nil || blit == nil) {
                return BM_ERR_METAL;
            }
            [blit copyFromBuffer:run->arrays[k]
                     sourceOffset:0
                         toBuffer:staging
                destinationOffset:0
                             size:floats * sizeof(float)];
            [blit endEncoding];
            bm_status status = finish(buffer);
            if (status != BM_OK) {
                return status;
            }
        }
        const float *values = staging.contents;
        float target = (float)expect[k];
        double part = 0.0;
        uint64_t wrong = 0;
        for (NSUInteger i = 0; i < floats; i++) {
            part += values[i];
            wrong += values[i] != target;
        }
        *sum += part;
        *mismatches += wrong;
    }
    return BM_OK;
}

static bm_status run_gpu_op(gpu_run *run, bm_stream_op op,
                            id<MTLComputePipelineState> pipeline,
                            id<MTLBuffer> staging,
                            const bm_stream_options *options,
                            const bm_timer_test *test, bm_result *result)
{
    char name[64];
    snprintf(name, sizeof name, "mem.stream.%s.gpu", bm_stream_op_name(op));
    run->pipeline = pipeline;
    bm_status status = bm_run_samples(name, &options->policy, gpu_sample, run,
                                      test, result);
    if (status != BM_OK) {
        return status;
    }

    double expect[3];
    bm_stream_expected(op, &expect[0], &expect[1], &expect[2]);
    bm_stream_run described = {
        .target = "gpu",
        .op = op,
        .threads = run->elements,
        .array_bytes = run->elements * 16,
        .element_bytes = 16,
        .clock = "mach_absolute_time",
        .expected_checksum =
            (double)run->elements * 4 * (expect[0] + expect[1] + expect[2]),
        .tick_ns = test->clocks[BM_CLOCK_ABSOLUTE].tick_ns,
    };
    status = check(run, staging, expect, &described.checksum,
                   &described.mismatches);
    if (status == BM_OK) {
        status = bm_stream_describe(result, &described);
    }
    if (status != BM_OK) {
        bm_result_free(result);
    }
    return status;
}

static bm_status run_gpu_size(id<MTLDevice> device, gpu_run *run,
                              uint64_t array_bytes,
                              id<MTLComputePipelineState> fill_pipeline,
                              NSArray<id<MTLComputePipelineState>> *pipelines,
                              const bm_stream_options *options,
                              const bm_timer_test *test,
                              bm_stream_results *out, char *message,
                              size_t message_size)
{
    @autoreleasepool {
        id<MTLBuffer> arrays[3];
        for (NSUInteger k = 0; k < 3; k++) {
            arrays[k] =
                [device newBufferWithLength:array_bytes
                                    options:MTLResourceStorageModePrivate];
        }
        id<MTLBuffer> staging =
            [device newBufferWithLength:array_bytes
                                options:MTLResourceStorageModeShared];
        if (arrays[0] == nil || arrays[1] == nil || arrays[2] == nil ||
            staging == nil) {
            set_message(message, message_size, "Metal refused a buffer");
            return BM_ERR_METAL;
        }
        for (NSUInteger k = 0; k < 3; k++) {
            run->arrays[k] = arrays[k];
        }
        run->elements = array_bytes / 16;

        bm_status status = fill(run, fill_pipeline);
        for (int op = 0; op < BM_STREAM_OP_COUNT && status == BM_OK; op++) {
            bm_result result;
            status = run_gpu_op(run, (bm_stream_op)op, pipelines[op], staging,
                                options, test, &result);
            if (status == BM_OK) {
                status = bm_stream_results_append(out, &result);
                if (status != BM_OK) {
                    bm_result_free(&result);
                } else if (options->report != NULL) {
                    options->report(&out->items[out->count - 1],
                                    options->report_ctx);
                }
            }
        }
        if (status == BM_ERR_GPU) {
            set_message(message, message_size, "a command buffer failed");
        }
        return status;
    }
}

bm_status bm_stream_gpu(const bm_stream_options *options,
                        bm_stream_results *out, char *message,
                        size_t message_size)
{
    if (options == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t low = options->min_array_bytes;
    if (low < (16u << 10) || (low & (low - 1)) != 0 ||
        options->max_array_bytes < low || options->policy.min_samples == 0 ||
        options->policy.max_samples < options->policy.min_samples) {
        return BM_ERR_ARG;
    }
    set_message(message, message_size, "");

    bm_timer_test test;
    bm_status status = bm_timer_measure(&test, NULL);
    if (status == BM_OK) {
        status = bm_timer_measure_gpu(&test, message, message_size);
    }
    if (status != BM_OK) {
        return status;
    }

    @autoreleasepool {
        NSError *error = nil;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_message(message, message_size,
                        "this machine has no Metal device");
            return BM_ERR_METAL;
        }
        NSString *source = [NSString stringWithUTF8String:stream_source];
        id<MTLLibrary> library = [device newLibraryWithSource:source
                                                      options:nil
                                                        error:&error];
        if (library == nil) {
            set_error_message(message, message_size, error,
                              "the stream kernels did not compile");
            return BM_ERR_METAL;
        }
        NSMutableArray<id<MTLComputePipelineState>> *pipelines =
            [NSMutableArray arrayWithCapacity:BM_STREAM_OP_COUNT + 1];
        for (int k = 0; k <= BM_STREAM_OP_COUNT; k++) {
            NSString *name =
                k < BM_STREAM_OP_COUNT ? op_kernels[k] : @"bm_stream_fill";
            id<MTLFunction> function = [library newFunctionWithName:name];
            id<MTLComputePipelineState> pipeline = nil;
            if (function != nil) {
                pipeline = [device newComputePipelineStateWithFunction:function
                                                                 error:&error];
            }
            if (pipeline == nil) {
                set_error_message(message, message_size, error,
                                  "Metal refused a stream pipeline");
                return BM_ERR_METAL;
            }
            [pipelines addObject:pipeline];
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            set_message(message, message_size, "Metal refused a queue");
            return BM_ERR_METAL;
        }

        gpu_run run = {.queue = queue};
        for (uint64_t bytes = low; status == BM_OK; bytes *= 2) {
            status = run_gpu_size(device, &run, bytes,
                                  pipelines[BM_STREAM_OP_COUNT], pipelines,
                                  options, &test, out, message, message_size);
            if (bytes > options->max_array_bytes / 2) {
                break;
            }
        }
    }
    return status;
}
