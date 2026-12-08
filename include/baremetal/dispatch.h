// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_DISPATCH_H
#define BAREMETAL_DISPATCH_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/results.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// The four ways a dispatch is timed. Every dispatch is one threadgroup of 32
// threads, and every time is read on the mach_absolute_time clock, whose tick
// is 41.667 ns on the M4 Pro this was measured on. Each sample is one timed
// region, so a result's min_region_ticks parameter is its smallest sample in
// ticks of that clock.
typedef enum bm_dispatch_mode {
    // One dispatch per command buffer, from the CPU clock just before commit
    // to the first statement of the buffer's completion handler. The result's
    // details split every sample into submit (commit to GPUStartTime), gpu
    // (GPUStartTime to GPUEndTime) and delivery (GPUEndTime to the handler),
    // which add up to the sample exactly.
    BM_DISPATCH_ROUNDTRIP = 0,
    // GPUEndTime minus GPUStartTime of command buffers made the same way, in a
    // run of their own.
    BM_DISPATCH_GPU = 1,
    // One command buffer per count in BM_DISPATCH_BATCH_COUNTS, each holding
    // that many dispatches in one compute encoder and committed after the one
    // before it finished. A sample is the GPU duration of the largest; the
    // details hold the duration at every count and the smallest of each in
    // ticks, so the result's min_region_ticks covers the 4096 series only and
    // details.min_region_ticks covers each count. The per-dispatch cost is the
    // least-squares slope through the median duration at each count, because
    // the GPU's clock moves between samples by a quarter or more and that
    // spread is not the dispatch's.
    BM_DISPATCH_ENCODER_BATCH = 2,
    // BM_DISPATCH_BUFFER_EACH_COUNT command buffers of one dispatch each,
    // encoded first, then committed back to back. A sample runs from the CPU
    // clock before the first commit to the completion handler of the last, so
    // the per-dispatch cost is a sample over that count.
    BM_DISPATCH_BUFFER_EACH = 3,
} bm_dispatch_mode;

#define BM_DISPATCH_MODE_COUNT 4

// The dispatch counts of BM_DISPATCH_ENCODER_BATCH, smallest first.
#define BM_DISPATCH_BATCH_COUNTS {1, 16, 256, 4096}
#define BM_DISPATCH_BATCH_COUNT_COUNT 4

// The command buffers one BM_DISPATCH_BUFFER_EACH sample commits.
#define BM_DISPATCH_BUFFER_EACH_COUNT 64

// How long a mode runs before its counted warmup when the warmup is not 0.
// The GPU's clock follows its load over longer than 100 rounds of a light mode
// last: an empty dispatch measured 1.8 us at the start of a run and 6.1 us
// once the clock had dropped a few hundred rounds later.
#define BM_DISPATCH_SETTLE_NS 500000000u

// The kernels in tests/kernels/dispatch.metal.
typedef enum bm_dispatch_kernel {
    // An empty body: the floor of a dispatch.
    BM_DISPATCH_KERNEL_EMPTY = 0,
    // Thread 0 adds 1 to an atomic counter, so the count read back after a run
    // says how many dispatches ran.
    BM_DISPATCH_KERNEL_COUNT = 1,
} bm_dispatch_kernel;

// The fewest samples a mode takes: the drift rule compares fifths of them.
#define BM_DISPATCH_MIN_SAMPLES 5

typedef struct bm_dispatch_options {
    bm_dispatch_kernel kernel;
    uint32_t warmup;  // dispatch rounds run before the first sample of a mode
    uint32_t samples; // samples per mode
} bm_dispatch_options;

// The count kernel, 100 warmup rounds and 1000 samples per mode.
bm_dispatch_options bm_dispatch_options_default(void);

// The result name of mode, such as "gpu.dispatch.roundtrip", or null when mode
// is not one of bm_dispatch_mode.
const char *bm_dispatch_mode_name(bm_dispatch_mode mode);

// The name a command line gives kernel, "empty" or "count", or null.
const char *bm_dispatch_kernel_name(bm_dispatch_kernel kernel);

// The Metal source the measurement compiles at runtime. tests/kernels/
// dispatch.metal holds the same bytes.
const char *bm_dispatch_kernel_source(void);

// A least-squares line through points (x, y).
typedef struct bm_dispatch_fit {
    double slope;
    double intercept;
    double r_squared; // 1 minus residual over total sum of squares
} bm_dispatch_fit;

// Fits y = slope * x + intercept through count points. Returns BM_OK,
// BM_ERR_ARG for a null pointer or fewer than two points, BM_ERR_RANGE when
// every x is the same, or BM_ERR_NONFINITE when a point is NaN or infinite.
// r_squared is 1 when every y is the same and the line passes through them.
bm_status bm_dispatch_fit_line(const double *x, const double *y, size_t count,
                               bm_dispatch_fit *out);

// The medians of the first and the last fifth of a sample set, in the order the
// samples were taken, and whether they differ by more than 10 percent of the
// first. A fifth is count / 5 samples, rounded down.
typedef struct bm_dispatch_drift {
    double first_fifth_median_ns;
    double last_fifth_median_ns;
    int drift;
} bm_dispatch_drift;

// Returns BM_OK, BM_ERR_ARG for a null argument, BM_ERR_EMPTY for fewer than
// five samples, or BM_ERR_MEMORY.
bm_status bm_dispatch_drift_compute(const bm_samples *samples,
                                    bm_dispatch_drift *out);

// Measures every mode in bm_dispatch_mode order and fills results[mode] with
// its samples through bm_run_samples, so each carries the run policy, the timer
// self-test with the GPU half measured, the clocks around the timed run, and
// these parameters as strings:
//
//   clock, kernel, threads, dispatches_per_sample  what ran
//   work_count            the counter read back after the mode, 0 for the
//                         empty kernel
//   expected_work_count   (warmup + samples) * dispatches_per_sample
//   errors                command buffers whose status was an error,
//                         settling included
//   settle_rounds, settle_ns  the rounds and time run before the warmup,
//                         outside the clocks snapshot
//   min_region_ticks      the smallest sample over the mach tick
//   drift, first_fifth_median_ns, last_fifth_median_ns
//
// plus submit_median_ns, gpu_median_ns and delivery_median_ns on the
// roundtrip; batch_counts, slope_ns, intercept_ns, r_squared (of the fit
// through the four medians) and r_squared_all (of the same kind of fit through
// every sample at every count) on the encoder batch; and
// per_dispatch_median_ns on both batch modes.
//
// Each result starts as bm_result_init leaves it and the caller releases it
// with bm_result_free. message, when not null, receives the reason a Metal call
// failed. Returns BM_OK; BM_ERR_ARG for a null argument, a kernel that is not
// one of bm_dispatch_kernel or fewer than BM_DISPATCH_MIN_SAMPLES samples,
// before anything runs; BM_ERR_CLOCK when a clock cannot be read; BM_ERR_METAL
// when Metal refuses the kernel, the pipeline, the queue or a buffer;
// BM_ERR_GPU when the timer self-test's GPU half fails; or BM_ERR_MEMORY. Any
// error leaves every result empty. A command buffer that ends in an error
// during a mode is counted, not fatal, so the caller decides what a nonzero
// errors parameter means.
bm_status bm_gpu_dispatch_measure(const bm_dispatch_options *options,
                                  bm_result results[BM_DISPATCH_MODE_COUNT],
                                  char *message, size_t message_size);

#ifdef __cplusplus
}
#endif

#endif
