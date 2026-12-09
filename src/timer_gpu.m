// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#include <baremetal/timing.h>

// How long bm_gpu_time_event spins on a shared event before it hands the wait
// to Metal. Long enough for every dispatch this machine finishes in one go,
// short enough that a driver which never signals ends a run instead of hanging
// it.
#define BM_GPU_EVENT_SPIN_NS 10000000000ull

// An empty kernel, compiled at runtime so no offline Metal toolchain is needed.
// tests/kernels/empty.metal holds the same source, which the GPU test compiles
// from disk.
static const char empty_kernel[] = "// SPDX-License-Identifier: Apache-2.0\n"
                                   "kernel void bm_empty()\n"
                                   "{\n"
                                   "}\n";

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message == NULL || message_size == 0) {
        return;
    }
    snprintf(message, message_size, "%s", text);
}

static void set_error_message(char *message, size_t message_size,
                              NSError *error, const char *fallback)
{
    if (message == NULL || message_size == 0) {
        return;
    }

    const char *text = error != nil ? error.localizedDescription.UTF8String
                                    : NULL;
    snprintf(message, message_size, "%s", text != NULL ? text : fallback);
}

// GPUStartTime and GPUEndTime are seconds of the mach_absolute_time clock, so
// rounding them to the nearest nanosecond lands them on the same scale as
// bm_cpu_now_ns, which rounds the same way.
static uint64_t host_seconds_ns(CFTimeInterval seconds)
{
    return seconds > 0.0 ? (uint64_t)llround(seconds * 1e9) : 0;
}

bm_status bm_gpu_time(bm_gpu_buffer buffer, bm_gpu_timing *out)
{
    if (buffer == nil || out == NULL) {
        return BM_ERR_ARG;
    }

    uint64_t commit = bm_cpu_now_ns();
    [buffer commit];
    [buffer waitUntilCompleted];
    uint64_t completed = bm_cpu_now_ns();

    // Metal fills both timestamps in only once the buffer has finished.
    out->commit_ns = commit;
    out->gpu_start_ns = host_seconds_ns(buffer.GPUStartTime);
    out->gpu_end_ns = host_seconds_ns(buffer.GPUEndTime);
    out->completed_ns = completed;
    out->gpu_ns = out->gpu_end_ns > out->gpu_start_ns
                      ? out->gpu_end_ns - out->gpu_start_ns
                      : 0;
    out->wall_ns = completed > commit ? completed - commit : 0;

    if (buffer.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return BM_OK;
}

bm_status bm_gpu_time_event(bm_gpu_buffer buffer, id<MTLSharedEvent> event,
                            uint64_t value, bm_gpu_timing *out)
{
    if (buffer == nil || event == nil || out == NULL) {
        return BM_ERR_ARG;
    }

    uint64_t commit = bm_cpu_now_ns();
    [buffer commit];
    uint64_t deadline = commit + BM_GPU_EVENT_SPIN_NS;
    while (event.signaledValue < value) {
        if (bm_cpu_now_ns() > deadline) {
            // A driver that never signals would hang the caller, so the spin
            // gives up after ten seconds and hands the wait to Metal.
            [event waitUntilSignaledValue:value timeoutMS:1000];
            if (event.signaledValue < value) {
                return BM_ERR_GPU;
            }
            break;
        }
    }
    uint64_t completed = bm_cpu_now_ns();

    out->commit_ns = commit;
    out->gpu_start_ns = host_seconds_ns(buffer.GPUStartTime);
    out->gpu_end_ns = host_seconds_ns(buffer.GPUEndTime);
    out->completed_ns = completed;
    out->gpu_ns = out->gpu_end_ns > out->gpu_start_ns
                      ? out->gpu_end_ns - out->gpu_start_ns
                      : 0;
    out->wall_ns = completed > commit ? completed - commit : 0;

    if (buffer.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return BM_OK;
}

bm_status bm_timer_measure_gpu(bm_timer_test *out, char *message,
                               size_t message_size)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    if (message != NULL && message_size > 0) {
        message[0] = '\0';
    }
    out->gpu.measured = 0;
    out->gpu.dispatches = 0;
    out->gpu.min_delta_ns = 0.0;

    @autoreleasepool {
        NSError *error = nil;

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_message(message, message_size,
                        "this machine has no Metal device");
            return BM_ERR_METAL;
        }

        NSString *source = [NSString stringWithUTF8String:empty_kernel];
        id<MTLLibrary> library = [device newLibraryWithSource:source
                                                      options:nil
                                                        error:&error];
        if (library == nil) {
            set_error_message(message, message_size, error,
                              "the empty kernel did not compile");
            return BM_ERR_METAL;
        }

        id<MTLFunction> function = [library newFunctionWithName:@"bm_empty"];
        if (function == nil) {
            set_message(message, message_size,
                        "the empty kernel defines no bm_empty");
            return BM_ERR_METAL;
        }

        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function error:&error];
        if (pipeline == nil) {
            set_error_message(message, message_size, error,
                              "Metal refused the empty pipeline");
            return BM_ERR_METAL;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            set_message(message, message_size,
                        "Metal refused a command queue");
            return BM_ERR_METAL;
        }

        // One threadgroup of 32 threads is the smallest dispatch Metal
        // schedules, so the duration that comes back is the floor a GPU time
        // can fall to rather than the cost of any work.
        MTLSize threadgroups = MTLSizeMake(1, 1, 1);
        MTLSize threads = MTLSizeMake(32, 1, 1);

        uint64_t smallest = 0;
        for (uint64_t i = 0; i < BM_TIMER_GPU_DISPATCHES; i++) {
            id<MTLCommandBuffer> buffer = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder =
                [buffer computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder dispatchThreadgroups:threadgroups
                    threadsPerThreadgroup:threads];
            [encoder endEncoding];

            bm_gpu_timing time;
            bm_status status = bm_gpu_time(buffer, &time);
            if (status == BM_ERR_GPU) {
                set_message(message, message_size,
                            "a dispatch finished with an error");
                return BM_ERR_GPU;
            }
            if (status != BM_OK) {
                set_message(message, message_size,
                            "a dispatch could not be timed");
                return status;
            }
            if (time.gpu_ns != 0 && (smallest == 0 || time.gpu_ns < smallest)) {
                smallest = time.gpu_ns;
            }
        }

        // A zero here means every dispatch finished inside one timestamp, so
        // the machine reports no GPU duration this test can stand behind.
        if (smallest == 0) {
            set_message(message, message_size,
                        "no dispatch reported a duration above zero");
            return BM_ERR_GPU;
        }

        out->gpu.measured = 1;
        out->gpu.dispatches = BM_TIMER_GPU_DISPATCHES;
        out->gpu.min_delta_ns = (double)smallest;
    }

    return BM_OK;
}
