// SPDX-License-Identifier: Apache-2.0
#ifndef BM_TOOL_APPLE_H
#define BM_TOOL_APPLE_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/results.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

// One (case, size) to run.
typedef struct apple_request {
    const char *name;  // the case, such as "gemm.mps.f16"
    uint64_t dims[3];  // the size, as many dims as the case reads
    int dim_count;
    uint32_t reps;     // 0 for the default run policy
    // The timer self-test every GPU result carries; null for CPU cases.
    const bm_timer_test *timer;
} apple_request;

// What a case reports beside its samples. Bytes and flops are the ideal
// work: what a single pass over the inputs and outputs must move and the
// arithmetic the result needs, not what the library did.
typedef struct apple_outcome {
    double bytes;
    double flops;
    // Ops per sample for the launch cases.
    double ops;
    // Calls a sample times, back to back; bytes and flops are per call.
    uint32_t calls;
    // What the rate counts, such as "GB/s".
    const char *rate_name;
    int check_pass;
    char check[224];
} apple_outcome;

// Runs a GPU case through Metal Performance Shaders, MPSGraph, or the
// runtime-compiled kernels the floors are measured with. result must be as
// bm_result_init leaves it. Returns BM_OK with the check's verdict in out, or
// the error that stopped the run with the reason in message.
bm_status apple_gpu_run(const apple_request *request, bm_result *result,
                        apple_outcome *out, char *message, size_t message_size);

// Runs a CPU case through Accelerate.
bm_status apple_cpu_run(const apple_request *request, bm_result *result,
                        apple_outcome *out, char *message, size_t message_size);

// The run policy for reps: the default, or exactly reps samples.
bm_run_policy apple_policy(uint32_t reps);

// Gives result the rate of work_per_sample units of name per second over
// scale, and records name in out.
bm_status apple_rate(bm_result *result, apple_outcome *out, const char *name,
                     double work_per_sample, double scale);

// Adds a parameter whose value printf formats. Returns what
// bm_result_add_param returns.
bm_status apple_param(bm_result *result, const char *key, const char *format,
                      ...) __attribute__((format(printf, 3, 4)));

#endif
