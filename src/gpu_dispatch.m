// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <inttypes.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xlocale.h>

#include <baremetal/dispatch.h>
#include <baremetal/timing.h>

#include "json_write.h"

static const char dispatch_source[] =
    "// SPDX-License-Identifier: Apache-2.0\n"
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "kernel void bm_empty()\n"
    "{\n"
    "}\n"
    "\n"
    "kernel void bm_count(device atomic_uint *counter [[buffer(0)]],\n"
    "                     uint index [[thread_position_in_grid]])\n"
    "{\n"
    "    if (index == 0) {\n"
    "        atomic_fetch_add_explicit(counter, 1, memory_order_relaxed);\n"
    "    }\n"
    "}\n";

static const uint32_t batch_counts[BM_DISPATCH_BATCH_COUNT_COUNT] =
    BM_DISPATCH_BATCH_COUNTS;

#define THREADS_PER_GROUP 32

bm_dispatch_options bm_dispatch_options_default(void)
{
    bm_dispatch_options options = {
        .kernel = BM_DISPATCH_KERNEL_COUNT,
        .warmup = 100,
        .samples = 1000,
    };
    return options;
}

const char *bm_dispatch_mode_name(bm_dispatch_mode mode)
{
    switch (mode) {
    case BM_DISPATCH_ROUNDTRIP:
        return "gpu.dispatch.roundtrip";
    case BM_DISPATCH_GPU:
        return "gpu.dispatch.gpu";
    case BM_DISPATCH_ENCODER_BATCH:
        return "gpu.dispatch.encoder_batch";
    case BM_DISPATCH_BUFFER_EACH:
        return "gpu.dispatch.buffer_each";
    }
    return NULL;
}

const char *bm_dispatch_kernel_name(bm_dispatch_kernel kernel)
{
    switch (kernel) {
    case BM_DISPATCH_KERNEL_EMPTY:
        return "empty";
    case BM_DISPATCH_KERNEL_COUNT:
        return "count";
    }
    return NULL;
}

const char *bm_dispatch_kernel_source(void)
{
    return dispatch_source;
}

bm_status bm_dispatch_fit_line(const double *x, const double *y, size_t count,
                               bm_dispatch_fit *out)
{
    if (x == NULL || y == NULL || out == NULL || count < 2) {
        return BM_ERR_ARG;
    }

    double mean_x = 0.0;
    double mean_y = 0.0;
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(x[i]) || !isfinite(y[i])) {
            return BM_ERR_NONFINITE;
        }
        mean_x += x[i];
        mean_y += y[i];
    }
    mean_x /= (double)count;
    mean_y /= (double)count;

    // Sums about the means rather than raw sums of squares, which cancel
    // catastrophically when the durations are large and close together.
    double sxx = 0.0;
    double sxy = 0.0;
    double syy = 0.0;
    for (size_t i = 0; i < count; i++) {
        double dx = x[i] - mean_x;
        double dy = y[i] - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    if (sxx == 0.0) {
        return BM_ERR_RANGE;
    }

    double slope = sxy / sxx;
    double intercept = mean_y - slope * mean_x;
    double residual = 0.0;
    for (size_t i = 0; i < count; i++) {
        double e = y[i] - (slope * x[i] + intercept);
        residual += e * e;
    }

    out->slope = slope;
    out->intercept = intercept;
    out->r_squared = syy == 0.0 ? 1.0 : 1.0 - residual / syy;
    return BM_OK;
}

bm_status bm_dispatch_drift_compute(const bm_samples *samples,
                                    bm_dispatch_drift *out)
{
    if (samples == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    size_t fifth = samples->count / 5;
    if (fifth == 0) {
        return BM_ERR_EMPTY;
    }

    // Views into the samples, which bm_summary_compute only reads.
    bm_samples first = {samples->values, fifth, fifth};
    bm_samples last = {samples->values + samples->count - fifth, fifth, fifth};
    bm_summary head;
    bm_summary tail;
    bm_status status = bm_summary_compute(&first, &head);
    if (status != BM_OK) {
        return status;
    }
    status = bm_summary_compute(&last, &tail);
    if (status != BM_OK) {
        return status;
    }

    out->first_fifth_median_ns = head.median;
    out->last_fifth_median_ns = tail.median;
    out->drift = fabs(tail.median - head.median) > 0.1 * head.median;
    return BM_OK;
}

// What the details attachment of a mode holds: named series of signed
// nanoseconds, each aligned with the result's samples. The encoder batch keys
// its series by dispatch count under one "gpu_ns" object; the roundtrip keeps
// its three parts at the top level.
#define MAX_SERIES BM_DISPATCH_BATCH_COUNT_COUNT

typedef struct series_details {
    const char *group;
    size_t series_count;
    char names[MAX_SERIES][16];
    int64_t *values[MAX_SERIES];
    size_t count;
    size_t capacity;
    double tick_ns;
} series_details;

static void series_details_free(void *ctx)
{
    series_details *details = ctx;
    if (details == NULL) {
        return;
    }
    for (size_t i = 0; i < details->series_count; i++) {
        free(details->values[i]);
    }
    free(details);
}

static series_details *series_details_new(const char *group, size_t series,
                                           size_t capacity, double tick_ns)
{
    series_details *details = calloc(1, sizeof *details);
    if (details == NULL) {
        return NULL;
    }
    details->group = group;
    details->series_count = series;
    details->capacity = capacity;
    details->tick_ns = tick_ns;
    for (size_t i = 0; i < series; i++) {
        details->values[i] = calloc(capacity, sizeof *details->values[i]);
        if (details->values[i] == NULL) {
            series_details_free(details);
            return NULL;
        }
    }
    return details;
}

static bm_status write_series(FILE *out, const series_details *details,
                              size_t index, int indent, int level, int last)
{
    bm_status status =
        bm_json_write_name(out, indent, level, details->names[index]);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("[\n", out));
    for (size_t i = 0; i < details->count; i++) {
        status = bm_json_write_indent(out, indent, level + 1);
        if (status != BM_OK) {
            return status;
        }
        BM_WRITE(fprintf(out, "%" PRId64 "%s", details->values[index][i],
                         i + 1 == details->count ? "\n" : ",\n"));
    }
    status = bm_json_write_indent(out, indent, level);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("]", out));
    return bm_json_write_end(out, last);
}

// The smallest value of each series in ticks, so a reader sees the shortest
// region behind every point of the fit, not only behind the samples.
static bm_status write_min_ticks(FILE *out, const series_details *details,
                                 int indent, int level)
{
    bm_status status = bm_json_write_name(out, indent, level,
                                          "min_region_ticks");
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("{\n", out));
    for (size_t s = 0; s < details->series_count; s++) {
        int64_t smallest = details->count > 0 ? details->values[s][0] : 0;
        for (size_t i = 1; i < details->count; i++) {
            if (details->values[s][i] < smallest) {
                smallest = details->values[s][i];
            }
        }
        status = bm_json_write_name(out, indent, level + 1,
                                    details->names[s]);
        if (status == BM_OK) {
            status = bm_json_write_double(out,
                                          (double)smallest / details->tick_ns);
        }
        if (status == BM_OK) {
            status = bm_json_write_end(out, s + 1 == details->series_count);
        }
        if (status != BM_OK) {
            return status;
        }
    }
    status = bm_json_write_indent(out, indent, level);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return bm_json_write_end(out, 1);
}

static bm_status series_details_write(FILE *out, const void *ctx, int indent,
                                      int depth)
{
    const series_details *details = ctx;
    bm_status status = BM_OK;
    int level = depth + 1;

    BM_WRITE(fputs("{\n", out));
    if (details->group != NULL) {
        status = bm_json_write_name(out, indent, level, details->group);
        if (status != BM_OK) {
            return status;
        }
        BM_WRITE(fputs("{\n", out));
        level++;
    }
    for (size_t i = 0; i < details->series_count && status == BM_OK; i++) {
        status = write_series(out, details, i, indent, level,
                              i + 1 == details->series_count);
    }
    if (status != BM_OK) {
        return status;
    }
    if (details->group != NULL) {
        level--;
        status = bm_json_write_indent(out, indent, level);
        if (status != BM_OK) {
            return status;
        }
        BM_WRITE(fputs("},\n", out));
        status = write_min_ticks(out, details, indent, level);
        if (status != BM_OK) {
            return status;
        }
    }
    status = bm_json_write_indent(out, indent, depth);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return BM_OK;
}

// Everything one mode's workload needs, and what it keeps beside the samples.
typedef struct dispatch_run {
    __unsafe_unretained id<MTLCommandQueue> queue;
    __unsafe_unretained id<MTLComputePipelineState> pipeline;
    __unsafe_unretained id<MTLBuffer> counter;
    __unsafe_unretained dispatch_semaphore_t done;
    // When the last completion handler in the run's work ran. The handler
    // holds this address, so it belongs to the run and not to one sample's
    // stack, which a late completion would write after it was gone.
    _Atomic uint64_t handled;
    uint32_t warmup;
    uint64_t calls;
    uint64_t errors;
    uint64_t settle_rounds;
    uint64_t settle_ns;
    series_details *details;
} dispatch_run;

// GPUStartTime and GPUEndTime are seconds of the mach_absolute_time clock;
// rounded to the nearest nanosecond they sit on the scale bm_cpu_now_ns uses.
static uint64_t host_seconds_ns(CFTimeInterval seconds)
{
    return seconds > 0.0 ? (uint64_t)llround(seconds * 1e9) : 0;
}

static id<MTLCommandBuffer> encode(const dispatch_run *run, uint32_t dispatches)
{
    id<MTLCommandBuffer> buffer = [run->queue commandBuffer];
    if (buffer == nil) {
        return nil;
    }
    id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
    if (encoder == nil) {
        return nil;
    }
    [encoder setComputePipelineState:run->pipeline];
    [encoder setBuffer:run->counter offset:0 atIndex:0];
    MTLSize groups = MTLSizeMake(1, 1, 1);
    MTLSize threads = MTLSizeMake(THREADS_PER_GROUP, 1, 1);
    for (uint32_t i = 0; i < dispatches; i++) {
        [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    }
    [encoder endEncoding];
    return buffer;
}

// The times of one command buffer on the mach clock: the CPU just before
// commit, the GPU's start and end, and the first statement of the completion
// handler. It holds no delivery time of its own: the handler outlives this
// struct when a buffer finishes late, so it writes into the run's own flag,
// which lives as long as the run does.
typedef struct buffer_times {
    uint64_t commit;
    uint64_t gpu_start;
    uint64_t gpu_end;
    uint64_t handled;
} buffer_times;

static void watch(id<MTLCommandBuffer> buffer, dispatch_semaphore_t done,
                  _Atomic uint64_t *handled)
{
    [buffer addCompletedHandler:^(id<MTLCommandBuffer> finished) {
        atomic_store_explicit(handled, bm_cpu_now_ns(), memory_order_release);
        (void)finished;
        dispatch_semaphore_signal(done);
    }];
}

static void count_error(dispatch_run *run, id<MTLCommandBuffer> buffer)
{
    if (buffer.status == MTLCommandBufferStatusError) {
        run->errors++;
    }
}

static bm_status time_buffer(dispatch_run *run, uint32_t dispatches,
                             buffer_times *out)
{
    id<MTLCommandBuffer> buffer = encode(run, dispatches);
    if (buffer == nil) {
        return BM_ERR_METAL;
    }
    watch(buffer, run->done, &run->handled);
    out->commit = bm_cpu_now_ns();
    [buffer commit];
    dispatch_semaphore_wait(run->done, DISPATCH_TIME_FOREVER);
    out->handled = atomic_load_explicit(&run->handled, memory_order_acquire);

    out->gpu_start = host_seconds_ns(buffer.GPUStartTime);
    out->gpu_end = host_seconds_ns(buffer.GPUEndTime);
    count_error(run, buffer);
    return BM_OK;
}

static uint64_t span(uint64_t from, uint64_t to)
{
    return to > from ? to - from : 0;
}

// The index of this call among the sampled ones, or -1 during the warmup, which
// the run calls the same way.
static int64_t sample_index(dispatch_run *run)
{
    uint64_t call = run->calls++;
    if (call < run->warmup) {
        return -1;
    }
    uint64_t index = call - run->warmup;
    return run->details != NULL && index >= run->details->capacity
               ? -2
               : (int64_t)index;
}

static void keep(dispatch_run *run, int64_t index, size_t series, int64_t value)
{
    if (index < 0 || run->details == NULL) {
        return;
    }
    run->details->values[series][index] = value;
    if ((size_t)index + 1 > run->details->count) {
        run->details->count = (size_t)index + 1;
    }
}

static bm_status roundtrip_sample(void *ctx, uint64_t *ns)
{
    dispatch_run *run = ctx;
    int64_t index = sample_index(run);
    if (index == -2) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        buffer_times t;
        bm_status status = time_buffer(run, 1, &t);
        if (status != BM_OK) {
            return status;
        }
        keep(run, index, 0, (int64_t)t.gpu_start - (int64_t)t.commit);
        keep(run, index, 1, (int64_t)t.gpu_end - (int64_t)t.gpu_start);
        keep(run, index, 2, (int64_t)t.handled - (int64_t)t.gpu_end);
        *ns = span(t.commit, t.handled);
    }
    return BM_OK;
}

static bm_status gpu_sample(void *ctx, uint64_t *ns)
{
    dispatch_run *run = ctx;
    run->calls++;
    @autoreleasepool {
        buffer_times t;
        bm_status status = time_buffer(run, 1, &t);
        if (status != BM_OK) {
            return status;
        }
        *ns = span(t.gpu_start, t.gpu_end);
    }
    return BM_OK;
}

static bm_status encoder_batch_sample(void *ctx, uint64_t *ns)
{
    dispatch_run *run = ctx;
    int64_t index = sample_index(run);
    if (index == -2) {
        return BM_ERR_RANGE;
    }
    uint64_t gpu = 0;
    for (size_t k = 0; k < BM_DISPATCH_BATCH_COUNT_COUNT; k++) {
        @autoreleasepool {
            buffer_times t;
            bm_status status = time_buffer(run, batch_counts[k], &t);
            if (status != BM_OK) {
                return status;
            }
            gpu = span(t.gpu_start, t.gpu_end);
            keep(run, index, k, (int64_t)gpu);
        }
    }
    *ns = gpu;
    return BM_OK;
}

static bm_status buffer_each_sample(void *ctx, uint64_t *ns)
{
    dispatch_run *run = ctx;
    run->calls++;
    @autoreleasepool {
        id<MTLCommandBuffer> buffers[BM_DISPATCH_BUFFER_EACH_COUNT];
        for (size_t i = 0; i < BM_DISPATCH_BUFFER_EACH_COUNT; i++) {
            buffers[i] = encode(run, 1);
            if (buffers[i] == nil) {
                return BM_ERR_METAL;
            }
        }
        watch(buffers[BM_DISPATCH_BUFFER_EACH_COUNT - 1], run->done,
              &run->handled);

        uint64_t start = bm_cpu_now_ns();
        for (size_t i = 0; i < BM_DISPATCH_BUFFER_EACH_COUNT; i++) {
            [buffers[i] commit];
        }
        dispatch_semaphore_wait(run->done, DISPATCH_TIME_FOREVER);
        *ns = span(start, atomic_load_explicit(&run->handled,
                                              memory_order_acquire));

        // One queue runs its buffers in order, so these have all finished;
        // the wait only makes their status final before it is read.
        for (size_t i = 0; i < BM_DISPATCH_BUFFER_EACH_COUNT; i++) {
            [buffers[i] waitUntilCompleted];
            count_error(run, buffers[i]);
        }
    }
    return BM_OK;
}

static const bm_sample_workload workloads[BM_DISPATCH_MODE_COUNT] = {
    roundtrip_sample,
    gpu_sample,
    encoder_batch_sample,
    buffer_each_sample,
};

// Runs mode's rounds for BM_DISPATCH_SETTLE_NS before its warmup, keeping no
// side series and leaving the call count at 0, so the GPU's clock has followed
// the mode's load before the rounds the counter and the samples cover.
static bm_status settle(bm_dispatch_mode mode, dispatch_run *run)
{
    series_details *kept = run->details;
    run->details = NULL;
    run->settle_rounds = 0;
    uint64_t start = bm_cpu_now_ns();
    uint64_t elapsed = 0;
    bm_status status = BM_OK;
    while (status == BM_OK && elapsed < BM_DISPATCH_SETTLE_NS) {
        uint64_t ns;
        status = workloads[mode](run, &ns);
        run->settle_rounds++;
        elapsed = bm_cpu_now_ns() - start;
    }
    run->settle_ns = elapsed;
    run->details = kept;
    run->calls = 0;
    return status;
}

static uint32_t dispatches_per_sample(bm_dispatch_mode mode)
{
    uint32_t total = 0;
    switch (mode) {
    case BM_DISPATCH_ROUNDTRIP:
    case BM_DISPATCH_GPU:
        return 1;
    case BM_DISPATCH_ENCODER_BATCH:
        for (size_t k = 0; k < BM_DISPATCH_BATCH_COUNT_COUNT; k++) {
            total += batch_counts[k];
        }
        return total;
    case BM_DISPATCH_BUFFER_EACH:
        return BM_DISPATCH_BUFFER_EACH_COUNT;
    }
    return 0;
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

static bm_status add_u64(bm_result *result, const char *key, uint64_t value)
{
    char text[24];
    snprintf(text, sizeof text, "%" PRIu64, value);
    return bm_result_add_param(result, key, text);
}

static bm_status add_double(bm_result *result, const char *key, double value)
{
    char text[32];
    snprintf_l(text, sizeof text, NULL, "%.17g", value);
    return bm_result_add_param(result, key, text);
}

static double series_median(const series_details *details, size_t series)
{
    bm_samples values = {NULL, 0, 0};
    bm_summary summary = {0};
    for (size_t i = 0; i < details->count; i++) {
        int64_t v = details->values[series][i];
        if (bm_samples_push(&values, v > 0 ? (uint64_t)v : 0) != BM_OK) {
            bm_samples_free(&values);
            return NAN;
        }
    }
    bm_status status = bm_summary_compute(&values, &summary);
    bm_samples_free(&values);
    return status == BM_OK ? summary.median : NAN;
}

// The fit runs through the median duration at each count rather than every
// sample, because the GPU's clock moves between samples by a quarter or more,
// and that spread is the power state, not the cost of a dispatch.
static bm_status fit_batch(const series_details *details, bm_dispatch_fit *fit)
{
    double x[BM_DISPATCH_BATCH_COUNT_COUNT];
    double y[BM_DISPATCH_BATCH_COUNT_COUNT];
    for (size_t k = 0; k < BM_DISPATCH_BATCH_COUNT_COUNT; k++) {
        x[k] = (double)batch_counts[k];
        y[k] = series_median(details, k);
    }
    return bm_dispatch_fit_line(x, y, BM_DISPATCH_BATCH_COUNT_COUNT, fit);
}

// The same line through every sample at every count, whose R squared the
// clock's spread does move, unlike the four medians' near 1.
static bm_status fit_batch_all(const series_details *details,
                               bm_dispatch_fit *fit)
{
    size_t count = BM_DISPATCH_BATCH_COUNT_COUNT * details->count;
    double *x = malloc(count * sizeof *x);
    double *y = malloc(count * sizeof *y);
    bm_status status = BM_ERR_MEMORY;
    if (x != NULL && y != NULL) {
        size_t n = 0;
        for (size_t k = 0; k < BM_DISPATCH_BATCH_COUNT_COUNT; k++) {
            for (size_t i = 0; i < details->count; i++) {
                x[n] = (double)batch_counts[k];
                y[n] = (double)details->values[k][i];
                n++;
            }
        }
        status = bm_dispatch_fit_line(x, y, count, fit);
    }
    free(x);
    free(y);
    return status;
}

// The parameters every mode records once its run is over.
static bm_status describe(bm_result *result, bm_dispatch_mode mode,
                          const bm_dispatch_options *options,
                          const dispatch_run *run, uint32_t work_count,
                          double tick_ns)
{
    uint32_t per_sample = dispatches_per_sample(mode);
    bm_dispatch_drift drift;
    bm_status status = bm_dispatch_drift_compute(&result->samples, &drift);

    if (status == BM_OK) {
        status = bm_result_add_param(result, "clock", "mach_absolute_time");
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "kernel",
                                     bm_dispatch_kernel_name(options->kernel));
    }
    if (status == BM_OK) {
        status = add_u64(result, "threads", THREADS_PER_GROUP);
    }
    if (status == BM_OK) {
        status = add_u64(result, "dispatches_per_sample", per_sample);
    }
    if (status == BM_OK) {
        status = add_u64(result, "work_count", work_count);
    }
    if (status == BM_OK) {
        uint64_t rounds = (uint64_t)options->warmup + options->samples;
        status = add_u64(result, "expected_work_count",
                         options->kernel == BM_DISPATCH_KERNEL_COUNT
                             ? rounds * per_sample
                             : 0);
    }
    if (status == BM_OK) {
        status = add_u64(result, "errors", run->errors);
    }
    if (status == BM_OK) {
        status = add_u64(result, "settle_rounds", run->settle_rounds);
    }
    if (status == BM_OK) {
        status = add_u64(result, "settle_ns", run->settle_ns);
    }
    if (status == BM_OK) {
        status = add_double(result, "min_region_ticks",
                            (double)result->summary.min / tick_ns);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "drift",
                                     drift.drift ? "true" : "false");
    }
    if (status == BM_OK) {
        status = add_double(result, "first_fifth_median_ns",
                            drift.first_fifth_median_ns);
    }
    if (status == BM_OK) {
        status = add_double(result, "last_fifth_median_ns",
                            drift.last_fifth_median_ns);
    }
    if (status != BM_OK) {
        return status;
    }

    if (mode == BM_DISPATCH_ROUNDTRIP) {
        static const char *const keys[] = {"submit_median_ns", "gpu_median_ns",
                                           "delivery_median_ns"};
        for (size_t s = 0; s < 3 && status == BM_OK; s++) {
            status = add_double(result, keys[s], series_median(run->details, s));
        }
    } else if (mode == BM_DISPATCH_ENCODER_BATCH) {
        bm_dispatch_fit fit;
        status = fit_batch(run->details, &fit);
        if (status == BM_OK) {
            char counts[64];
            size_t used = 0;
            for (size_t k = 0; k < BM_DISPATCH_BATCH_COUNT_COUNT; k++) {
                used += (size_t)snprintf(counts + used, sizeof counts - used,
                                         "%s%" PRIu32, k == 0 ? "" : ",",
                                         batch_counts[k]);
            }
            status = bm_result_add_param(result, "batch_counts", counts);
        }
        if (status == BM_OK) {
            status = add_double(result, "slope_ns", fit.slope);
        }
        if (status == BM_OK) {
            status = add_double(result, "intercept_ns", fit.intercept);
        }
        if (status == BM_OK) {
            status = add_double(result, "r_squared", fit.r_squared);
        }
        bm_dispatch_fit all;
        if (status == BM_OK) {
            status = fit_batch_all(run->details, &all);
        }
        if (status == BM_OK) {
            status = add_double(result, "r_squared_all", all.r_squared);
        }
        if (status == BM_OK) {
            status = add_double(result, "per_dispatch_median_ns",
                                result->summary.median /
                                    batch_counts[BM_DISPATCH_BATCH_COUNT_COUNT -
                                                 1]);
        }
    } else if (mode == BM_DISPATCH_BUFFER_EACH) {
        status = add_double(result, "per_dispatch_median_ns",
                            result->summary.median / per_sample);
    }
    return status;
}

static series_details *details_for(bm_dispatch_mode mode, uint32_t samples,
                                   double tick_ns)
{
    series_details *details = NULL;
    if (mode == BM_DISPATCH_ROUNDTRIP) {
        details = series_details_new(NULL, 3, samples, tick_ns);
        if (details != NULL) {
            strcpy(details->names[0], "submit_ns");
            strcpy(details->names[1], "gpu_ns");
            strcpy(details->names[2], "delivery_ns");
        }
    } else if (mode == BM_DISPATCH_ENCODER_BATCH) {
        details = series_details_new("gpu_ns", BM_DISPATCH_BATCH_COUNT_COUNT,
                                     samples, tick_ns);
        for (size_t k = 0; details != NULL && k < BM_DISPATCH_BATCH_COUNT_COUNT;
             k++) {
            snprintf(details->names[k], sizeof details->names[k],
                     "%" PRIu32, batch_counts[k]);
        }
    }
    return details;
}

static bm_status measure_mode(bm_dispatch_mode mode,
                              const bm_dispatch_options *options,
                              dispatch_run *run, const bm_timer_test *test,
                              bm_result *result)
{
    double tick_ns = test->clocks[BM_CLOCK_ABSOLUTE].tick_ns;
    run->calls = 0;
    run->errors = 0;
    run->settle_rounds = 0;
    run->settle_ns = 0;
    run->details = NULL;
    if (mode == BM_DISPATCH_ROUNDTRIP || mode == BM_DISPATCH_ENCODER_BATCH) {
        run->details = details_for(mode, options->samples, tick_ns);
        if (run->details == NULL) {
            return BM_ERR_MEMORY;
        }
    }
    bm_status status = options->warmup > 0 ? settle(mode, run) : BM_OK;
    if (status != BM_OK) {
        series_details_free(run->details);
        run->details = NULL;
        return status;
    }
    memset(run->counter.contents, 0, sizeof(uint32_t));

    bm_run_policy policy = {
        .warmup = options->warmup,
        .min_samples = options->samples,
        .min_duration_ns = 0,
        .max_samples = options->samples,
    };
    status = bm_run_samples(bm_dispatch_mode_name(mode), &policy,
                            workloads[mode], run, test, result);
    if (status != BM_OK) {
        series_details_free(run->details);
        run->details = NULL;
        return status;
    }

    uint32_t work_count = 0;
    memcpy(&work_count, run->counter.contents, sizeof work_count);
    status = describe(result, mode, options, run, work_count, tick_ns);
    if (status == BM_OK && run->details != NULL) {
        bm_attachment details = {"details", series_details_write, run->details,
                                 series_details_free};
        status = bm_result_attach(result, &details);
    }
    if (status != BM_OK) {
        series_details_free(run->details);
        bm_result_free(result);
    }
    run->details = NULL;
    return status;
}

bm_status bm_gpu_dispatch_measure(const bm_dispatch_options *options,
                                  bm_result results[BM_DISPATCH_MODE_COUNT],
                                  char *message, size_t message_size)
{
    if (options == NULL || results == NULL ||
        options->samples < BM_DISPATCH_MIN_SAMPLES ||
        bm_dispatch_kernel_name(options->kernel) == NULL) {
        return BM_ERR_ARG;
    }
    set_message(message, message_size, "");
    for (size_t m = 0; m < BM_DISPATCH_MODE_COUNT; m++) {
        bm_result_init(&results[m]);
    }

    bm_timer_test test;
    bm_status status = bm_timer_measure(&test, NULL);
    if (status != BM_OK) {
        return status;
    }
    status = bm_timer_measure_gpu(&test, message, message_size);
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
        NSString *source = [NSString stringWithUTF8String:dispatch_source];
        id<MTLLibrary> library = [device newLibraryWithSource:source
                                                      options:nil
                                                        error:&error];
        if (library == nil) {
            set_error_message(message, message_size, error,
                              "the dispatch kernels did not compile");
            return BM_ERR_METAL;
        }
        NSString *name = options->kernel == BM_DISPATCH_KERNEL_EMPTY
                             ? @"bm_empty"
                             : @"bm_count";
        id<MTLFunction> function = [library newFunctionWithName:name];
        if (function == nil) {
            set_message(message, message_size,
                        "the dispatch source lacks the kernel");
            return BM_ERR_METAL;
        }
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function error:&error];
        if (pipeline == nil) {
            set_error_message(message, message_size, error,
                              "Metal refused the dispatch pipeline");
            return BM_ERR_METAL;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> counter =
            [device newBufferWithLength:sizeof(uint32_t)
                                options:MTLResourceStorageModeShared];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        if (queue == nil || counter == nil || done == nil) {
            set_message(message, message_size,
                        "Metal refused a queue or a buffer");
            return BM_ERR_METAL;
        }

        dispatch_run run = {
            .queue = queue,
            .pipeline = pipeline,
            .counter = counter,
            .done = done,
            .warmup = options->warmup,
        };
        for (size_t m = 0; m < BM_DISPATCH_MODE_COUNT; m++) {
            status = measure_mode((bm_dispatch_mode)m, options, &run, &test,
                                  &results[m]);
            if (status != BM_OK) {
                set_message(message, message_size, "a dispatch run failed");
                for (size_t r = 0; r < m; r++) {
                    bm_result_free(&results[r]);
                }
                return status;
            }
        }
    }
    return BM_OK;
}
