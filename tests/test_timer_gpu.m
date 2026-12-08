// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

#ifndef BM_KERNEL_PATH
#define BM_KERNEL_PATH "tests/kernels/empty.metal"
#endif

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

// The smallest GPU duration the self-test keeps has to be above 0, because a 0
// says the machine reported no duration at all, and below 100 us, because an
// empty dispatch that took longer than that measured the queue rather than the
// GPU.
static void check_gpu_measure(void)
{
    bm_timer_test test;
    char message[256];

    bm_status status = bm_timer_measure(&test, NULL);
    CHECK(status == BM_OK);
    if (status != BM_OK) {
        return;
    }

    status = bm_timer_measure_gpu(&test, message, sizeof message);
    CHECK(status == BM_OK);
    if (status != BM_OK) {
        fprintf(stderr, "GPU self-test: %s\n",
                message[0] != '\0' ? message : bm_status_str(status));
        return;
    }

    CHECK(test.gpu.measured == 1);
    CHECK(test.gpu.dispatches == BM_TIMER_GPU_DISPATCHES);
    CHECK(test.gpu.min_delta_ns > 0.0);
    CHECK(test.gpu.min_delta_ns < 100000.0);
}

// Command buffers timed one at a time, from the kernel file the tests ship,
// are what every GPU benchmark repeats. Metal's timestamps and the CPU's reads
// are on one clock, so each buffer's four times come in order between two
// reads of bm_cpu_now_ns taken around the call: the CPU commits, the GPU starts
// and ends, and the CPU sees it finish. A GPU time on the wrong scale, or a CPU
// time from a clock further from mach_absolute_time than one dispatch lasts,
// lands outside that order. As in the self-test, one dispatch may start and end
// on the same timestamp, but not every one of them.
static void check_dispatches(void)
{
    @autoreleasepool {
        NSError *error = nil;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        CHECK(device != nil);
        if (device == nil) {
            return;
        }

        NSString *path = [NSString stringWithUTF8String:BM_KERNEL_PATH];
        NSString *source = [NSString stringWithContentsOfFile:path
                                                    encoding:NSUTF8StringEncoding
                                                       error:&error];
        CHECK(source != nil);
        if (source == nil) {
            return;
        }

        id<MTLLibrary> library = [device newLibraryWithSource:source
                                                     options:nil
                                                       error:&error];
        CHECK(library != nil);
        if (library == nil) {
            fprintf(stderr, "compile: %s\n",
                    error.localizedDescription.UTF8String);
            return;
        }

        id<MTLFunction> function = [library newFunctionWithName:@"bm_empty"];
        CHECK(function != nil);
        if (function == nil) {
            return;
        }

        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function error:&error];
        CHECK(pipeline != nil);
        if (pipeline == nil) {
            return;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        CHECK(queue != nil);
        if (queue == nil) {
            return;
        }

        int out_of_order = 0;
        int inconsistent = 0;
        int timed = 0;
        id<MTLCommandBuffer> buffer = nil;
        for (int i = 0; i < 100; i++) {
            buffer = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder =
                [buffer computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [encoder endEncoding];

            bm_gpu_timing t;
            uint64_t before = bm_cpu_now_ns();
            CHECK(bm_gpu_time(buffer, &t) == BM_OK);
            uint64_t after = bm_cpu_now_ns();
            int ordered = before <= t.commit_ns &&
                          t.commit_ns <= t.gpu_start_ns &&
                          t.gpu_start_ns <= t.gpu_end_ns &&
                          t.gpu_end_ns <= t.completed_ns &&
                          t.completed_ns <= after;
            int consistent = t.gpu_ns == t.gpu_end_ns - t.gpu_start_ns &&
                             t.wall_ns == t.completed_ns - t.commit_ns &&
                             t.gpu_ns < t.wall_ns;
            if (!ordered || !consistent) {
                fprintf(stderr,
                        "dispatch %d: before %llu commit %llu start %llu "
                        "end %llu completed %llu after %llu gpu %llu "
                        "wall %llu\n",
                        i, (unsigned long long)before,
                        (unsigned long long)t.commit_ns,
                        (unsigned long long)t.gpu_start_ns,
                        (unsigned long long)t.gpu_end_ns,
                        (unsigned long long)t.completed_ns,
                        (unsigned long long)after,
                        (unsigned long long)t.gpu_ns,
                        (unsigned long long)t.wall_ns);
            }
            out_of_order += !ordered;
            inconsistent += !consistent;
            timed += t.gpu_ns > 0;
        }
        CHECK(out_of_order == 0);
        CHECK(inconsistent == 0);
        CHECK(timed > 0);

        bm_gpu_timing timing;
        CHECK(bm_gpu_time(nil, &timing) == BM_ERR_ARG);
        CHECK(bm_gpu_time(buffer, NULL) == BM_ERR_ARG);
    }
}

int main(void)
{
    check_gpu_measure();
    check_dispatches();

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
