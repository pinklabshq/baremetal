// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple.h"
#include "apple_gap.h"
#include "apple_ours.h"

// Entries of a matrix product the check recomputes in double.
#define APPLE_GPU_MATRIX_CHECKS 256

typedef struct apple_device {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> add_one;
    id<MTLComputePipelineState> peak_f32;
    id<MTLComputePipelineState> peak_f16;
    // The shared event a spin submission signals, and how many times it has.
    id<MTLSharedEvent> event;
    uint64_t signals;
} apple_device;

static apple_device shared_device;

static void set_error(char *message, size_t size, const char *what,
                      NSError *error)
{
    snprintf(message, size, "%s: %s", what,
             error != nil ? error.localizedDescription.UTF8String
                          : "no reason given");
}

static id<MTLComputePipelineState> make_pipeline(id<MTLLibrary> library,
                                                 NSString *name, char *message,
                                                 size_t message_size)
{
    NSError *error = nil;
    id<MTLFunction> function = [library newFunctionWithName:name];
    id<MTLComputePipelineState> pipeline =
        function == nil ? nil
                        : [library.device
                              newComputePipelineStateWithFunction:function
                                                            error:&error];
    if (pipeline == nil) {
        set_error(message, message_size, "Metal refused a pipeline", error);
    }
    return pipeline;
}

static bm_status open_device(char *message, size_t message_size)
{
    if (shared_device.device != nil) {
        return BM_OK;
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    NSError *error = nil;
    id<MTLLibrary> library =
        [device newLibraryWithSource:@(bm_apple_kernel_source)
                             options:options
                               error:&error];
    if (library == nil) {
        set_error(message, message_size, "Metal refused the kernels", error);
        return BM_ERR_METAL;
    }
    apple_device opened = {
        .device = device,
        .queue = [device newCommandQueue],
        .add_one = make_pipeline(library, @"add_one", message, message_size),
        .peak_f32 = make_pipeline(library, @"peak_f32", message, message_size),
        .peak_f16 = make_pipeline(library, @"peak_f16", message, message_size),
        .event = [device newSharedEvent],
    };
    if (opened.queue == nil || opened.add_one == nil ||
        opened.peak_f32 == nil || opened.peak_f16 == nil ||
        opened.event == nil) {
        return BM_ERR_METAL;
    }
    shared_device = opened;
    return BM_OK;
}

static id<MTLBuffer> new_buffer(NSUInteger bytes)
{
    return [shared_device.device
        newBufferWithLength:bytes > 0 ? bytes : 4
                    options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> buffer_of(const float *values, size_t count)
{
    id<MTLBuffer> buffer = new_buffer(count * sizeof(float));
    if (buffer != nil) {
        memcpy(buffer.contents, values, count * sizeof(float));
    }
    return buffer;
}

typedef void (^apple_encode)(id<MTLCommandBuffer> buffer);

// One timed call: a command buffer the encode block fills, wrapped for MPSGraph
// when graph is set. A sample is the GPU time of the buffer, or with wall set
// the mach clock from before the command buffer is made to the return of
// waitUntilCompleted, which is what a caller of the library waits for. Every
// MPSGraph case is timed by the wall: a float16 matrix product of 64 cubed
// left its command buffer with a GPU time of 0 to 83 ns and a correct result,
// so its work ran where the buffer's timestamps do not see it.
typedef struct gpu_job {
    apple_encode encode;
    int graph;
    int wall;
    // Submitted through a shared event and a spin rather than
    // waitUntilCompleted, which is what a caller that pays the launch floor
    // wants and what the wall time then measures.
    int spin;
    // The GPU time and the wall time of every call, warmup included, and the
    // calls whose MPSGraph work did not stay in the one command buffer.
    bm_samples gpu;
    bm_samples walls;
    uint64_t splits;
} gpu_job;

static bm_status job_sample(void *ctx, uint64_t *ns)
{
    gpu_job *job = ctx;
    @autoreleasepool {
        uint64_t start = bm_cpu_now_ns();
        id<MTLCommandBuffer> root = [shared_device.queue commandBuffer];
        if (root == nil) {
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> buffer = root;
        if (job->graph) {
            buffer = [MPSCommandBuffer commandBufferWithCommandBuffer:root];
        }
        job->encode(buffer);
        if (job->graph && ((MPSCommandBuffer *)buffer).commandBuffer != root) {
            job->splits++;
        }
        bm_gpu_timing timing;
        bm_status status;
        if (job->spin) {
            uint64_t value = ++shared_device.signals;
            [root encodeSignalEvent:shared_device.event value:value];
            status = bm_gpu_time_event(root, shared_device.event, value,
                                       &timing);
        } else {
            status = bm_gpu_time(buffer, &timing);
        }
        if (status != BM_OK) {
            return status;
        }
        uint64_t wall = timing.completed_ns - start;
        *ns = job->wall ? wall : timing.gpu_ns;
        status = bm_samples_push(&job->walls, wall);
        return status == BM_OK ? bm_samples_push(&job->gpu, timing.gpu_ns)
                               : status;
    }
}

static bm_status sampled_median(const bm_samples *all, uint32_t warmup,
                                double *median)
{
    bm_samples sampled = {
        .values = all->values + warmup,
        .count = all->count - warmup,
    };
    bm_summary summary;
    bm_status status = bm_summary_compute(&sampled, &summary);
    *median = summary.median;
    return status;
}

// Times job and records the medians of its GPU and wall times, from the calls
// after the warmup, and its splits beside the samples.
static bm_status time_job(const apple_request *request, gpu_job *job,
                          bm_result *result, char *message,
                          size_t message_size)
{
    job->wall |= job->graph;
    bm_run_policy policy = apple_policy(request->reps);
    char name[64];
    snprintf(name, sizeof name, "apple.%s", request->name);
    bm_status status = bm_run_samples(name, &policy, job_sample, job,
                                      request->timer, result);
    double gpu_median = 0.0;
    double wall_median = 0.0;
    if (status != BM_OK) {
        snprintf(message, message_size, "%s: a timed call failed (%s)",
                 request->name, bm_status_str(status));
    } else {
        status = sampled_median(&job->gpu, policy.warmup, &gpu_median);
    }
    if (status == BM_OK) {
        status = sampled_median(&job->walls, policy.warmup, &wall_median);
    }
    bm_samples_free(&job->gpu);
    bm_samples_free(&job->walls);
    if (status == BM_OK) {
        status = apple_param(result, "clock", "%s",
                             job->wall ? "mach_absolute_time"
                                       : "gpu_timestamps");
    }
    if (status == BM_OK) {
        status = apple_param(result, "gpu_median_ns", "%.1f", gpu_median);
    }
    if (status == BM_OK) {
        status = apple_param(result, "wall_median_ns", "%.1f", wall_median);
    }
    if (status == BM_OK) {
        status = apple_param(result, "split_buffers", "%llu",
                             (unsigned long long)job->splits);
    }
    return status;
}

static void check_exact(const float *got, const float *want, size_t n,
                        apple_outcome *out)
{
    uint64_t differ = bm_apple_count_differ((const uint32_t *)got,
                                            (const uint32_t *)want, n);
    out->check_pass = differ == 0;
    snprintf(out->check, sizeof out->check, "exact mismatches=%llu",
             (unsigned long long)differ);
}

static void check_sum(const float *terms, size_t n, float got,
                      apple_outcome *out)
{
    bm_apple_float_check check;
    bm_apple_check_dot(terms, 1, NULL, 0, n, got, BM_APPLE_U_F32,
                       BM_APPLE_U_F32, &check);
    out->check_pass = check.pass;
    snprintf(out->check, sizeof out->check, "got=%.9g ref=%.17g err=%.3g "
             "tol=%.3g", (double)got, check.reference, check.error,
             check.tolerance);
}

// Runs job once more, untimed, on inputs whose terms are all integers with a
// sum under 2^24, where every summation order gives the sum exactly, and
// checks the result bit for bit beside the bound check of the timed inputs:
// x in {0, 1} for sum, and x in {0, 2} with y in {0, 1} for sum(a * x + y)
// with a = 0.5. Overwrites x, y, terms and both buffers.
static bm_status check_sum_exact(gpu_job *job, int fused, float *x, float *y,
                                 float *terms, size_t n, float a,
                                 id<MTLBuffer> x_buffer, id<MTLBuffer> y_buffer,
                                 const float *got, apple_outcome *out)
{
    bm_apple_fill_sparse(x, n, fused ? 2.0f : 1.0f,
                         fused ? 1u << 22 : 1u << 24, 0x9e3779b9u);
    memcpy(x_buffer.contents, x, n * sizeof(float));
    if (fused) {
        bm_apple_fill_sparse(y, n, 1.0f, 1u << 23, 0x2545f491u);
        memcpy(y_buffer.contents, y, n * sizeof(float));
        for (size_t i = 0; i < n; i++) {
            terms[i] = fmaf(a, x[i], y[i]);
        }
    } else {
        memcpy(terms, x, n * sizeof(float));
    }
    bm_status status;
    @autoreleasepool {
        id<MTLCommandBuffer> root = [shared_device.queue commandBuffer];
        if (root == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *buffer =
            [MPSCommandBuffer commandBufferWithCommandBuffer:root];
        job->encode(buffer);
        bm_gpu_timing timing;
        status = bm_gpu_time(buffer, &timing);
    }
    if (status != BM_OK) {
        return status;
    }
    bm_apple_float_check exact;
    bm_apple_check_dot_exact(terms, 1, NULL, 0, n, got[0], &exact);
    size_t used = strlen(out->check);
    snprintf(out->check + used, sizeof out->check - used,
             "; exact got=%.9g ref=%.9g", (double)got[0], exact.reference);
    out->check_pass = out->check_pass && exact.pass;
    return BM_OK;
}

// A matrix in a Metal buffer, row-major with row_bytes per row.
typedef struct apple_matrix {
    id<MTLBuffer> buffer;
    NSUInteger rows;
    NSUInteger columns;
    NSUInteger row_bytes;
    MPSDataType type;
} apple_matrix;

static size_t type_bytes(MPSDataType type)
{
    return type == MPSDataTypeFloat16 ? 2 : 4;
}

// Copies values (rows by columns, dense) into a buffer of the given type,
// with row_bytes per row: dense when tight is set, else what MPS recommends.
static apple_matrix make_matrix(const float *values, NSUInteger rows,
                                NSUInteger columns, MPSDataType type, int tight)
{
    size_t element = type_bytes(type);
    NSUInteger row_bytes =
        tight ? columns * element
              : [MPSMatrixDescriptor rowBytesForColumns:columns dataType:type];
    apple_matrix matrix = {
        .buffer = new_buffer(rows * row_bytes),
        .rows = rows,
        .columns = columns,
        .row_bytes = row_bytes,
        .type = type,
    };
    if (matrix.buffer == nil || values == NULL) {
        return matrix;
    }
    uint8_t *base = matrix.buffer.contents;
    for (NSUInteger r = 0; r < rows; r++) {
        const float *row = values + r * columns;
        if (type == MPSDataTypeFloat16) {
            _Float16 *to = (_Float16 *)(base + r * row_bytes);
            for (NSUInteger c = 0; c < columns; c++) {
                to[c] = (_Float16)row[c];
            }
        } else {
            memcpy(base + r * row_bytes, row, columns * sizeof(float));
        }
    }
    return matrix;
}

static float matrix_at(const apple_matrix *matrix, uint64_t row, uint64_t col)
{
    const uint8_t *base = matrix->buffer.contents;
    const uint8_t *at =
        base + row * matrix->row_bytes + col * type_bytes(matrix->type);
    if (matrix->type == MPSDataTypeFloat16) {
        return (float)*(const _Float16 *)at;
    }
    return *(const float *)at;
}

static MPSMatrix *mps_matrix(const apple_matrix *matrix)
{
    MPSMatrixDescriptor *descriptor =
        [MPSMatrixDescriptor matrixDescriptorWithRows:matrix->rows
                                              columns:matrix->columns
                                             rowBytes:matrix->row_bytes
                                             dataType:matrix->type];
    return [[MPSMatrix alloc] initWithBuffer:matrix->buffer
                                  descriptor:descriptor];
}

static MPSGraphTensorData *tensor_data(id<MTLBuffer> buffer,
                                       NSArray<NSNumber *> *shape,
                                       MPSDataType type)
{
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer
                                                   shape:shape
                                                dataType:type];
}

static void matrix_set(const apple_matrix *matrix, uint64_t row, uint64_t col,
                       float value)
{
    uint8_t *base = matrix->buffer.contents;
    uint8_t *at =
        base + row * matrix->row_bytes + col * type_bytes(matrix->type);
    if (matrix->type == MPSDataTypeFloat16) {
        *(_Float16 *)at = (_Float16)value;
    } else {
        *(float *)at = value;
    }
}

// Checks APPLE_GPU_MATRIX_CHECKS entries of the m by n product of a (m by k)
// and b (k by n), dense floats, against c. A float16 result passes when every
// entry sits inside the float32-accumulation bound, and failing that, inside
// the float16-accumulation bound; the check names which.
static void check_entries(const float *a, const float *b,
                          const apple_matrix *c, uint64_t m, uint64_t n,
                          uint64_t k, apple_outcome *out)
{
    uint64_t index[APPLE_GPU_MATRIX_CHECKS];
    bm_apple_sample_indices(m, n, 0x51u, index, APPLE_GPU_MATRIX_CHECKS);
    int half = c->type == MPSDataTypeFloat16;
    double u_out = half ? BM_APPLE_U_F16 : BM_APPLE_U_F32;
    const double accumulations[2] = {BM_APPLE_U_F32, BM_APPLE_U_F16};
    for (int level = 0; level < (half ? 2 : 1); level++) {
        uint64_t failed = 0;
        double worst = 0.0;
        double worst_tolerance = 0.0;
        for (size_t e = 0; e < APPLE_GPU_MATRIX_CHECKS; e++) {
            uint64_t row = index[e] / n;
            uint64_t col = index[e] % n;
            bm_apple_float_check check;
            bm_apple_check_dot(a + row * k, 1, b + col, (size_t)n, (size_t)k,
                               matrix_at(c, row, col), accumulations[level],
                               u_out, &check);
            failed += (uint64_t)!check.pass;
            if (check.error >= worst) {
                worst = check.error;
                worst_tolerance = check.tolerance;
            }
        }
        out->check_pass = failed == 0;
        snprintf(out->check, sizeof out->check,
                 "sampled=%d failed=%llu bound=acc_%s max_err=%.3g "
                 "tol_at_max=%.3g",
                 APPLE_GPU_MATRIX_CHECKS, (unsigned long long)failed,
                 level == 0 ? "f32" : "f16", worst, worst_tolerance);
        if (out->check_pass) {
            return;
        }
    }
}

// Checks c as check_entries does, then shows the check can fail: entry (0, 0),
// which it always samples, is moved past twice the loosest bound and checked
// again, and a check that accepts it fails the result. The entry is restored.
static void check_product(const float *a, const float *b,
                          const apple_matrix *c, uint64_t m, uint64_t n,
                          uint64_t k, apple_outcome *out)
{
    check_entries(a, b, c, m, n, k, out);
    float kept = matrix_at(c, 0, 0);
    bm_apple_float_check loose;
    bm_apple_check_dot(a, 1, b, (size_t)n, (size_t)k, kept, BM_APPLE_U_F16,
                       BM_APPLE_U_F16, &loose);
    matrix_set(c, 0, 0,
               (float)(loose.reference + 2.0 * loose.tolerance + 1.0));
    apple_outcome corrupted = {0};
    check_entries(a, b, c, m, n, k, &corrupted);
    matrix_set(c, 0, 0, kept);
    if (corrupted.check_pass) {
        out->check_pass = 0;
        snprintf(out->check, sizeof out->check,
                 "the check accepted entry (0, 0) moved outside its bound");
    }
}

static bm_status run_peak(const apple_request *request, int half,
                          bm_result *result, apple_outcome *out, char *message,
                          size_t message_size)
{
    uint64_t threads = request->dims[0];
    id<MTLComputePipelineState> pipeline =
        half ? shared_device.peak_f16 : shared_device.peak_f32;
    uint32_t trips = BM_APPLE_PEAK_TRIPS;
    struct {
        float m;
        float k;
    } mk = {0.5f, 0.5f};
    id<MTLBuffer> output = new_buffer(threads * sizeof(float));
    if (output == nil) {
        snprintf(message, message_size, "cannot allocate the output");
        return BM_ERR_MEMORY;
    }
    NSUInteger width = pipeline.maxTotalThreadsPerThreadgroup;
    gpu_job job = {
        .encode =
            ^(id<MTLCommandBuffer> buffer) {
              id<MTLComputeCommandEncoder> encoder =
                  [buffer computeCommandEncoder];
              [encoder setComputePipelineState:pipeline];
              [encoder setBuffer:output offset:0 atIndex:0];
              [encoder setBytes:&trips length:sizeof trips atIndex:1];
              [encoder setBytes:&mk length:sizeof mk atIndex:2];
              [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
              [encoder endEncoding];
            },
    };
    bm_status status = time_job(request, &job, result, message, message_size);
    if (status != BM_OK) {
        return status;
    }
    const float *got = output.contents;
    uint64_t differ = 0;
    for (uint64_t i = 0; i < threads; i++) {
        differ += got[i] != 16.0f;
    }
    out->check_pass = differ == 0;
    snprintf(out->check, sizeof out->check, "exact (every output 16) "
             "mismatches=%llu", (unsigned long long)differ);
    status = apple_rate(result, out, "TFLOPS", out->flops, 1e12);
    if (status == BM_OK) {
        status = apple_param(result, "library", "own kernel");
    }
    if (status == BM_OK) {
        status = apple_param(result, "fma_per_thread", "%u",
                             trips * BM_APPLE_PEAK_FMAS_PER_TRIP);
    }
    return status;
}

static bm_status run_launch(const apple_request *request, bm_result *result,
                            apple_outcome *out, char *message,
                            size_t message_size)
{
    uint64_t ops = request->dims[0];
    float a = 0.75f;
    float b = -0.125f;
    id<MTLBuffer> a_buffer = buffer_of(&a, 1);
    id<MTLBuffer> b_buffer = buffer_of(&b, 1);
    id<MTLBuffer> c_buffer = new_buffer(sizeof(float));
    if (a_buffer == nil || b_buffer == nil || c_buffer == nil) {
        snprintf(message, message_size, "cannot allocate the buffers");
        return BM_ERR_MEMORY;
    }
    // The same kernel submitted through a shared event and a spin, which is
    // the round trip a caller that pays the launch floor can reach.
    int spin = strcmp(request->name, "launch.own.spin") == 0;
    gpu_job job = {.wall = 1, .spin = spin};
    const char *library = NULL;
    if (strcmp(request->name, "launch.own") == 0 || spin) {
        id<MTLComputePipelineState> pipeline = shared_device.add_one;
        job.encode = ^(id<MTLCommandBuffer> buffer) {
          id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
          [encoder setComputePipelineState:pipeline];
          [encoder setBuffer:a_buffer offset:0 atIndex:0];
          [encoder setBuffer:b_buffer offset:0 atIndex:1];
          [encoder setBuffer:c_buffer offset:0 atIndex:2];
          for (uint64_t i = 0; i < ops; i++) {
              [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          }
          [encoder endEncoding];
        };
        library = spin ? "own kernel, shared-event spin" : "own kernel";
    } else if (strcmp(request->name, "launch.mps") == 0) {
        MPSMatrixSum *sum =
            [[MPSMatrixSum alloc] initWithDevice:shared_device.device
                                           count:2
                                            rows:1
                                         columns:1
                                       transpose:NO];
        MPSMatrixDescriptor *descriptor =
            [MPSMatrixDescriptor matrixDescriptorWithRows:1
                                                  columns:1
                                                 rowBytes:sizeof(float)
                                                 dataType:MPSDataTypeFloat32];
        NSArray<MPSMatrix *> *sources = @[
            [[MPSMatrix alloc] initWithBuffer:a_buffer descriptor:descriptor],
            [[MPSMatrix alloc] initWithBuffer:b_buffer descriptor:descriptor],
        ];
        MPSMatrix *target = [[MPSMatrix alloc] initWithBuffer:c_buffer
                                                   descriptor:descriptor];
        job.encode = ^(id<MTLCommandBuffer> buffer) {
          for (uint64_t i = 0; i < ops; i++) {
              [sum encodeToCommandBuffer:buffer
                          sourceMatrices:sources
                            resultMatrix:target
                             scaleVector:nil
                            offsetVector:nil
                              biasVector:nil
                              startIndex:0];
          }
        };
        library = "MPSMatrixSum";
    } else {
        MPSGraph *graph = [MPSGraph new];
        MPSGraphTensor *x = [graph placeholderWithShape:@[ @1 ]
                                               dataType:MPSDataTypeFloat32
                                                   name:nil];
        MPSGraphTensor *y = [graph placeholderWithShape:@[ @1 ]
                                               dataType:MPSDataTypeFloat32
                                                   name:nil];
        MPSGraphTensor *sum = [graph additionWithPrimaryTensor:x
                                               secondaryTensor:y
                                                          name:nil];
        NSDictionary *feeds = @{
            x : tensor_data(a_buffer, @[ @1 ], MPSDataTypeFloat32),
            y : tensor_data(b_buffer, @[ @1 ], MPSDataTypeFloat32),
        };
        NSDictionary *results =
            @{sum : tensor_data(c_buffer, @[ @1 ], MPSDataTypeFloat32)};
        job.graph = 1;
        job.encode = ^(id<MTLCommandBuffer> buffer) {
          for (uint64_t i = 0; i < ops; i++) {
              [graph encodeToCommandBuffer:(MPSCommandBuffer *)buffer
                                     feeds:feeds
                          targetOperations:nil
                         resultsDictionary:results
                       executionDescriptor:nil];
          }
        };
        library = "MPSGraph";
    }
    bm_status status = time_job(request, &job, result, message, message_size);
    if (status != BM_OK) {
        return status;
    }
    float want = a + b;
    check_exact(c_buffer.contents, &want, 1, out);
    status = apple_rate(result, out, "Mops/s", (double)ops, 1e6);
    if (status == BM_OK) {
        status = apple_param(result, "library", "%s", library);
    }
    if (status == BM_OK) {
        status = apple_param(result, "ops_per_buffer", "%llu",
                             (unsigned long long)ops);
    }
    return status;
}

// add, fma, sum and fused: one MPSGraph over 1-D float32 tensors of n.
static bm_status run_stream(const apple_request *request, bm_result *result,
                            apple_outcome *out, char *message,
                            size_t message_size)
{
    const char *name = request->name;
    uint64_t n = request->dims[0];
    float *x = malloc(n * sizeof(float));
    float *y = malloc(n * sizeof(float));
    float *want = malloc(n * sizeof(float));
    id<MTLBuffer> x_buffer = new_buffer(n * sizeof(float));
    id<MTLBuffer> y_buffer = new_buffer(n * sizeof(float));
    id<MTLBuffer> out_buffer = new_buffer(n * sizeof(float));
    if (x == NULL || y == NULL || want == NULL || x_buffer == nil ||
        y_buffer == nil || out_buffer == nil) {
        free(x);
        free(y);
        free(want);
        snprintf(message, message_size, "%s: cannot allocate the arrays", name);
        return BM_ERR_MEMORY;
    }
    bm_apple_fill(x, n, 0x9e3779b9u);
    bm_apple_fill(y, n, 0x2545f491u);
    memcpy(x_buffer.contents, x, n * sizeof(float));
    memcpy(y_buffer.contents, y, n * sizeof(float));
    const float a = 0.5f;

    NSArray<NSNumber *> *shape = @[ @(n) ];
    MPSGraph *graph = [MPSGraph new];
    MPSGraphTensor *xt = [graph placeholderWithShape:shape
                                            dataType:MPSDataTypeFloat32
                                                name:nil];
    MPSGraphTensor *yt = [graph placeholderWithShape:shape
                                            dataType:MPSDataTypeFloat32
                                                name:nil];
    NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
    feeds[xt] = tensor_data(x_buffer, shape, MPSDataTypeFloat32);
    MPSGraphTensor *result_tensor = nil;
    NSArray<NSNumber *> *out_shape = shape;
    if (strcmp(name, "add") == 0) {
        feeds[yt] = tensor_data(y_buffer, shape, MPSDataTypeFloat32);
        result_tensor = [graph additionWithPrimaryTensor:xt
                                         secondaryTensor:yt
                                                    name:nil];
    } else if (strcmp(name, "sum") == 0) {
        result_tensor = [graph reductionSumWithTensor:xt axis:0 name:nil];
        out_shape = @[ @1 ];
    } else {
        feeds[yt] = tensor_data(y_buffer, shape, MPSDataTypeFloat32);
        MPSGraphTensor *scale = [graph constantWithScalar:a
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *product = [graph multiplicationWithPrimaryTensor:xt
                                                         secondaryTensor:scale
                                                                    name:nil];
        result_tensor = [graph additionWithPrimaryTensor:product
                                         secondaryTensor:yt
                                                    name:nil];
        if (strcmp(name, "fused") == 0) {
            result_tensor = [graph reductionSumWithTensor:result_tensor
                                                     axis:0
                                                     name:nil];
            out_shape = @[ @1 ];
        }
    }
    NSDictionary *results = @{
        result_tensor : tensor_data(out_buffer, out_shape, MPSDataTypeFloat32)
    };
    gpu_job job = {
        .graph = 1,
        .encode =
            ^(id<MTLCommandBuffer> buffer) {
              [graph encodeToCommandBuffer:(MPSCommandBuffer *)buffer
                                     feeds:feeds
                          targetOperations:nil
                         resultsDictionary:results
                       executionDescriptor:nil];
            },
    };
    bm_status status = time_job(request, &job, result, message, message_size);
    if (status == BM_OK) {
        const float *got = out_buffer.contents;
        if (strcmp(name, "add") == 0) {
            for (uint64_t i = 0; i < n; i++) {
                want[i] = x[i] + y[i];
            }
            check_exact(got, want, n, out);
        } else if (strcmp(name, "sum") == 0) {
            check_sum(x, n, got[0], out);
            status = check_sum_exact(&job, 0, x, y, want, n, a, x_buffer,
                                     y_buffer, got, out);
        } else if (strcmp(name, "fma") == 0) {
            bm_apple_axpy_check axpy;
            bm_apple_check_axpy(a, x, y, got, n, &axpy);
            out->check_pass = axpy.mismatches == 0;
            snprintf(out->check, sizeof out->check,
                     "fused=%llu separate=%llu mismatches=%llu",
                     (unsigned long long)axpy.fused,
                     (unsigned long long)axpy.separate,
                     (unsigned long long)axpy.mismatches);
        } else {
            for (uint64_t i = 0; i < n; i++) {
                want[i] = fmaf(a, x[i], y[i]);
            }
            check_sum(want, n, got[0], out);
            status = check_sum_exact(&job, 1, x, y, want, n, a, x_buffer,
                                     y_buffer, got, out);
        }
    }
    if (status == BM_OK) {
        status = apple_rate(result, out, "GB/s", out->bytes, 1e9);
    }
    if (status == BM_OK) {
        status = apple_param(result, "library", "MPSGraph");
    }
    free(x);
    free(y);
    free(want);
    return status;
}

static bm_status run_gemv(const apple_request *request, bm_result *result,
                          apple_outcome *out, char *message,
                          size_t message_size)
{
    uint64_t rows = request->dims[0];
    uint64_t columns = request->dims[1];
    float *a = malloc(rows * columns * sizeof(float));
    float *x = malloc(columns * sizeof(float));
    if (a == NULL || x == NULL) {
        free(a);
        free(x);
        snprintf(message, message_size, "gemv: cannot allocate the arrays");
        return BM_ERR_MEMORY;
    }
    bm_apple_fill(a, rows * columns, 0x9e3779b9u);
    bm_apple_fill(x, columns, 0x2545f491u);
    apple_matrix matrix = make_matrix(a, rows, columns, MPSDataTypeFloat32, 1);
    id<MTLBuffer> x_buffer = buffer_of(x, columns);
    id<MTLBuffer> y_buffer = new_buffer(rows * sizeof(float));
    if (matrix.buffer == nil || x_buffer == nil || y_buffer == nil) {
        free(a);
        free(x);
        snprintf(message, message_size, "gemv: cannot allocate the buffers");
        return BM_ERR_MEMORY;
    }
    MPSMatrix *mps_a = mps_matrix(&matrix);
    MPSVector *mps_x = [[MPSVector alloc]
        initWithBuffer:x_buffer
            descriptor:[MPSVectorDescriptor
                           vectorDescriptorWithLength:columns
                                             dataType:MPSDataTypeFloat32]];
    MPSVector *mps_y = [[MPSVector alloc]
        initWithBuffer:y_buffer
            descriptor:[MPSVectorDescriptor
                           vectorDescriptorWithLength:rows
                                             dataType:MPSDataTypeFloat32]];
    MPSMatrixVectorMultiplication *kernel =
        [[MPSMatrixVectorMultiplication alloc]
            initWithDevice:shared_device.device
                 transpose:NO
                      rows:rows
                   columns:columns
                     alpha:1.0
                      beta:0.0];
    gpu_job job = {
        .encode =
            ^(id<MTLCommandBuffer> buffer) {
              [kernel encodeToCommandBuffer:buffer
                                inputMatrix:mps_a
                                inputVector:mps_x
                               resultVector:mps_y];
            },
    };
    bm_status status = time_job(request, &job, result, message, message_size);
    if (status == BM_OK) {
        apple_matrix y_matrix = {
            .buffer = y_buffer, .rows = rows, .columns = 1,
            .row_bytes = sizeof(float), .type = MPSDataTypeFloat32,
        };
        check_product(a, x, &y_matrix, rows, 1, columns, out);
        status = apple_rate(result, out, "GB/s", out->bytes, 1e9);
    }
    if (status == BM_OK) {
        status =
            apple_param(result, "library", "MPSMatrixVectorMultiplication");
    }
    free(a);
    free(x);
    return status;
}

static bm_status run_gemm(const apple_request *request, bm_result *result,
                          apple_outcome *out, char *message,
                          size_t message_size)
{
    uint64_t m = request->dims[0];
    uint64_t n = request->dims[1];
    uint64_t k = request->dims[2];
    int graph_impl = strncmp(request->name, "gemm.graph", 10) == 0;
    int level0 = strncmp(request->name, "gemm.graph0.", 12) == 0;
    int ours = strncmp(request->name, "gemm.ours.", 10) == 0;
    MPSDataType type = strstr(request->name, ".f16") != NULL
                           ? MPSDataTypeFloat16
                           : MPSDataTypeFloat32;
    float *a = malloc(m * k * sizeof(float));
    float *b = malloc(k * n * sizeof(float));
    if (a == NULL || b == NULL) {
        free(a);
        free(b);
        snprintf(message, message_size, "%s: cannot allocate the arrays",
                 request->name);
        return BM_ERR_MEMORY;
    }
    bm_apple_fill(a, m * k, 0x9e3779b9u);
    bm_apple_fill(b, k * n, 0x2545f491u);
    apple_matrix ma = make_matrix(a, m, k, type, graph_impl || ours);
    apple_matrix mb = make_matrix(b, k, n, type, graph_impl || ours);
    apple_matrix mc = make_matrix(NULL, m, n, type, graph_impl || ours);
    if (ma.buffer == nil || mb.buffer == nil || mc.buffer == nil) {
        free(a);
        free(b);
        snprintf(message, message_size, "%s: cannot allocate the buffers",
                 request->name);
        return BM_ERR_MEMORY;
    }
    gpu_job job = {.graph = graph_impl};
    bm_gemm_plan plan;
    apple_ours_exact exact = {0};
    if (ours) {
        int half = type == MPSDataTypeFloat16;
        apple_ours_encoder encode = nil;
        bm_status status = apple_ours_check_exact(
            shared_device.device, shared_device.queue, half, m, n, k, &exact,
            message, message_size);
        if (status == BM_OK) {
            status = apple_ours_prepare(shared_device.device, half, m, n, k,
                                        ma.buffer, mb.buffer, mc.buffer,
                                        &encode, &plan, message, message_size);
        }
        if (status != BM_OK) {
            free(a);
            free(b);
            return status;
        }
        job.encode = encode;
    } else if (graph_impl) {
        MPSGraph *graph = [MPSGraph new];
        MPSGraphTensor *at = [graph placeholderWithShape:@[ @(m), @(k) ]
                                                dataType:type
                                                    name:nil];
        MPSGraphTensor *bt = [graph placeholderWithShape:@[ @(k), @(n) ]
                                                dataType:type
                                                    name:nil];
        MPSGraphTensor *ct = [graph matrixMultiplicationWithPrimaryTensor:at
                                                          secondaryTensor:bt
                                                                     name:nil];
        NSDictionary *feeds = @{
            at : tensor_data(ma.buffer, @[ @(m), @(k) ], type),
            bt : tensor_data(mb.buffer, @[ @(k), @(n) ], type),
        };
        NSDictionary *results =
            @{ct : tensor_data(mc.buffer, @[ @(m), @(n) ], type)};
        MPSGraphExecutionDescriptor *execution = nil;
        if (level0) {
            MPSGraphCompilationDescriptor *compilation =
                [MPSGraphCompilationDescriptor new];
            compilation.optimizationLevel = MPSGraphOptimizationLevel0;
            execution = [MPSGraphExecutionDescriptor new];
            execution.compilationDescriptor = compilation;
        }
        job.encode = ^(id<MTLCommandBuffer> buffer) {
          [graph encodeToCommandBuffer:(MPSCommandBuffer *)buffer
                                 feeds:feeds
                      targetOperations:nil
                     resultsDictionary:results
                   executionDescriptor:execution];
        };
    } else {
        MPSMatrixMultiplication *kernel = [[MPSMatrixMultiplication alloc]
            initWithDevice:shared_device.device
             transposeLeft:NO
            transposeRight:NO
                resultRows:m
             resultColumns:n
           interiorColumns:k
                     alpha:1.0
                      beta:0.0];
        MPSMatrix *left = mps_matrix(&ma);
        MPSMatrix *right = mps_matrix(&mb);
        MPSMatrix *target = mps_matrix(&mc);
        job.encode = ^(id<MTLCommandBuffer> buffer) {
          [kernel encodeToCommandBuffer:buffer
                             leftMatrix:left
                            rightMatrix:right
                           resultMatrix:target];
        };
    }
    bm_status status = time_job(request, &job, result, message, message_size);
    if (status == BM_OK) {
        check_product(a, b, &mc, m, n, k, out);
        status = apple_rate(result, out, "TFLOPS", out->flops, 1e12);
    }
    if (status == BM_OK && ours) {
        status = apple_ours_judge(&plan, &exact, result, out);
    }
    if (status == BM_OK) {
        status = apple_param(result, "library", "%s",
                             ours         ? "own kernel"
                             : graph_impl ? "MPSGraph"
                                          : "MPSMatrixMultiplication");
    }
    if (status == BM_OK && graph_impl) {
        status = apple_param(result, "optimization_level", "%s",
                             level0 ? "Level0" : "default (Level1)");
    }
    if (status == BM_OK) {
        status = apple_param(result, "row_bytes", "%lu,%lu,%lu",
                             (unsigned long)ma.row_bytes,
                             (unsigned long)mb.row_bytes,
                             (unsigned long)mc.row_bytes);
    }
    free(a);
    free(b);
    return status;
}

bm_status apple_gpu_run(const apple_request *request, bm_result *result,
                        apple_outcome *out, char *message, size_t message_size)
{
    memset(out, 0, sizeof *out);
    out->calls = 1;
    const char *name = request->name;
    int want_dims = 1;
    if (strcmp(name, "gemv") == 0) {
        want_dims = 2;
    } else if (strncmp(name, "gemm.", 5) == 0) {
        want_dims = 3;
    }
    bm_apple_work work;
    if (bm_apple_case_work(name, request->dims, request->dim_count, &work) !=
        BM_OK) {
        snprintf(message, message_size, "%s takes a size of %s", name,
                 want_dims == 1 ? "n" : want_dims == 2 ? "RxC" : "MxNxK");
        return BM_ERR_ARG;
    }
    out->bytes = work.bytes;
    out->flops = work.flops;
    out->ops = work.ops;
    const uint64_t *d = request->dims;
    uint64_t largest = d[0];
    if (want_dims == 2) {
        largest = d[0] * d[1];
    } else if (want_dims == 3) {
        uint64_t sides[3] = {d[0] * d[2], d[2] * d[1], d[0] * d[1]};
        largest = sides[0];
        for (int s = 1; s < 3; s++) {
            largest = sides[s] > largest ? sides[s] : largest;
        }
    }
    if (largest > (1ull << 28)) {
        snprintf(message, message_size,
                 "%s: an array past 2^28 elements", name);
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        bm_status status = open_device(message, message_size);
        if (status != BM_OK) {
            return status;
        }
        if (strcmp(name, "peak.f32") == 0 || strcmp(name, "peak.f16") == 0) {
            return run_peak(request, strcmp(name, "peak.f16") == 0, result,
                            out, message, message_size);
        }
        if (strncmp(name, "launch.", 7) == 0) {
            return run_launch(request, result, out, message, message_size);
        }
        if (strcmp(name, "gemv") == 0) {
            return run_gemv(request, result, out, message, message_size);
        }
        if (strncmp(name, "gemm.", 5) == 0) {
            return run_gemm(request, result, out, message, message_size);
        }
        return run_stream(request, result, out, message, message_size);
    }
}
