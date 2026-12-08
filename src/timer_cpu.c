// SPDX-License-Identifier: Apache-2.0
#include <inttypes.h>
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/timing.h>

#include "json_write.h"

// What the document calls each clock, in bm_clock order. The counter is named
// by the register the read names, so a reader can check the tick against the
// register's frequency.
static const char *const clock_names[BM_CLOCK_COUNT] = {
    "cntvct_el0",
    "mach_absolute_time",
};

// mach_timebase_info says how many nanoseconds one mach_absolute_time tick is.
// It answers from a fixed table, but the call is still a Mach trap, so the ratio
// is read once for the process rather than beside every reading.
static mach_timebase_info_data_t timebase;
static pthread_once_t timebase_once = PTHREAD_ONCE_INIT;

static void read_timebase(void)
{
    (void)mach_timebase_info(&timebase);
}

static int timebase_known(void)
{
    pthread_once(&timebase_once, read_timebase);
    return timebase.numer != 0 && timebase.denom != 0;
}

// Nanoseconds of ticks ticks of the mach timebase, rounded to the nearest one.
// The product keeps all 64 bits while it fits, which is 200 years of ticks;
// past that the ratio carries the rounding, which is one part in 2^53.
static uint64_t absolute_ns(uint64_t ticks)
{
    if (!timebase_known()) {
        return 0;
    }
    if (ticks <= (UINT64_MAX - timebase.denom / 2) / timebase.numer) {
        return (ticks * timebase.numer + timebase.denom / 2) / timebase.denom;
    }
    return (uint64_t)llround((double)ticks * (double)timebase.numer /
                             (double)timebase.denom);
}

uint64_t bm_cpu_ticks(void)
{
    uint64_t ticks;
    // The barrier keeps the read from moving across the work it times: without
    // it a load could be hoisted above the first instruction of the loop it
    // measures and report a duration that never happened.
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(ticks));
    return ticks;
}

uint64_t bm_cpu_counter_hz(void)
{
    uint64_t hz;
    __asm__ __volatile__("isb\n\tmrs %0, cntfrq_el0" : "=r"(hz));
    return hz;
}

uint64_t bm_cpu_now_ns(void)
{
    return absolute_ns(mach_absolute_time());
}

double bm_clock_tick_ns(bm_clock clock)
{
    switch (clock) {
    case BM_CLOCK_COUNTER: {
        uint64_t hz = bm_cpu_counter_hz();
        return hz == 0 ? 0.0 : 1e9 / (double)hz;
    }
    case BM_CLOCK_ABSOLUTE:
        return timebase_known()
                   ? (double)timebase.numer / (double)timebase.denom
                   : 0.0;
    }
    return 0.0;
}

const char *bm_clock_name(bm_clock clock)
{
    if (clock != BM_CLOCK_COUNTER && clock != BM_CLOCK_ABSOLUTE) {
        return NULL;
    }
    return clock_names[clock];
}

static int compare_doubles(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

// The median over blocks of BM_TIMER_BLOCK_READS reads of each block's mean
// difference, in ticks. Fewer reads than one block make one block.
static bm_status block_median(const uint64_t *values, uint32_t reads,
                              double *out)
{
    uint32_t size = reads < BM_TIMER_BLOCK_READS ? reads : BM_TIMER_BLOCK_READS;
    uint32_t blocks = reads / size;
    double *means = malloc(blocks * sizeof *means);
    if (means == NULL) {
        return BM_ERR_MEMORY;
    }
    for (uint32_t b = 0; b < blocks; b++) {
        const uint64_t *block = values + (size_t)b * size;
        means[b] = (double)(block[size - 1] - block[0]) / (double)(size - 1);
    }
    qsort(means, blocks, sizeof *means, compare_doubles);
    *out = blocks % 2 == 1
               ? means[blocks / 2]
               : (means[blocks / 2 - 1] + means[blocks / 2]) / 2.0;
    free(means);
    return BM_OK;
}

bm_status bm_clock_measure(bm_clock clock, uint32_t reads, bm_samples *deltas,
                           bm_clock_test *out)
{
    if (out == NULL || reads < 2 ||
        (clock != BM_CLOCK_COUNTER && clock != BM_CLOCK_ABSOLUTE)) {
        return BM_ERR_ARG;
    }
    double tick_ns = bm_clock_tick_ns(clock);
    if (!(tick_ns > 0.0)) {
        return BM_ERR_CLOCK;
    }

    // The reads go into memory whose pages are touched before the loop, so the
    // loop holds nothing but the reads and the stores of what they returned,
    // and no page fault. The stores are volatile so the compiler keeps them.
    uint64_t *values = malloc((size_t)reads * sizeof *values);
    if (values == NULL) {
        return BM_ERR_MEMORY;
    }
    volatile uint64_t *touch = values;
    for (uint32_t i = 0; i < reads; i += 512) {
        touch[i] = 0;
    }
    if (clock == BM_CLOCK_COUNTER) {
        for (uint32_t i = 0; i < reads; i++) {
            values[i] = bm_cpu_ticks();
        }
    } else {
        for (uint32_t i = 0; i < reads; i++) {
            values[i] = mach_absolute_time();
        }
    }

    uint64_t smallest = 0;
    for (uint32_t i = 1; i < reads; i++) {
        uint64_t delta = values[i] - values[i - 1];
        if (delta != 0 && (smallest == 0 || delta < smallest)) {
            smallest = delta;
        }
    }

    // A clock that never moved between two reads cannot time anything, and
    // reporting its tick would say every duration it took was zero.
    if (smallest == 0) {
        free(values);
        return BM_ERR_CLOCK;
    }

    double median_ticks;
    bm_status status = block_median(values, reads, &median_ticks);
    if (status != BM_OK) {
        free(values);
        return status;
    }

    bm_samples costs;
    memset(&costs, 0, sizeof costs);
    for (uint32_t i = 1; i < reads && deltas != NULL; i++) {
        uint64_t delta = values[i] - values[i - 1];
        status = bm_samples_push(&costs,
                                 (uint64_t)llround((double)delta * tick_ns));
        if (status != BM_OK) {
            bm_samples_free(&costs);
            free(values);
            return status;
        }
    }
    free(values);

    out->tick_ns = tick_ns;
    out->min_delta_ns = (double)smallest * tick_ns;
    out->read_cost_ns = median_ticks * tick_ns;
    out->reads = reads;

    if (deltas != NULL) {
        *deltas = costs;
    }
    return BM_OK;
}

bm_status bm_timer_measure(bm_timer_test *out, bm_samples *deltas)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }

    out->counter_hz = bm_cpu_counter_hz();
    out->gpu.measured = 0;
    out->gpu.dispatches = 0;
    out->gpu.min_delta_ns = 0.0;

    for (int i = 0; i < BM_CLOCK_COUNT; i++) {
        bm_status status =
            bm_clock_measure((bm_clock)i, BM_TIMER_READS,
                             deltas != NULL ? &deltas[i] : NULL,
                             &out->clocks[i]);
        if (status != BM_OK) {
            return status;
        }
    }
    return BM_OK;
}

static bm_status write_u64_field(FILE *out, int indent, int level,
                                 const char *name, uint64_t value, int last)
{
    bm_status status = bm_json_write_name(out, indent, level, name);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "%" PRIu64, value));
    return bm_json_write_end(out, last);
}

static bm_status write_double_field(FILE *out, int indent, int level,
                                    const char *name, double value, int last)
{
    bm_status status = bm_json_write_name(out, indent, level, name);
    if (status != BM_OK) {
        return status;
    }
    status = bm_json_write_double(out, value);
    if (status != BM_OK) {
        return status;
    }
    return bm_json_write_end(out, last);
}

static bm_status write_clock(FILE *out, int indent, int level,
                             const char *name, const bm_clock_test *clock,
                             int last)
{
    bm_status status = bm_json_write_name(out, indent, level, name);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("{\n", out));

    status = write_double_field(out, indent, level + 1, "tick_ns",
                                clock->tick_ns, 0);
    if (status == BM_OK) {
        status = write_double_field(out, indent, level + 1, "min_delta_ns",
                                    clock->min_delta_ns, 0);
    }
    if (status == BM_OK) {
        status = write_double_field(out, indent, level + 1, "read_cost_ns",
                                    clock->read_cost_ns, 0);
    }
    if (status == BM_OK) {
        status = write_u64_field(out, indent, level + 1, "reads",
                                 clock->reads, 1);
    }
    if (status != BM_OK) {
        return status;
    }

    status = bm_json_write_indent(out, indent, level);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return bm_json_write_end(out, last);
}

bm_status bm_timer_write_json(FILE *out, const bm_timer_test *test, int indent,
                              int depth)
{
    if (out == NULL || test == NULL || indent < 0 || depth < 0) {
        return BM_ERR_ARG;
    }

    int level = depth + 1;
    BM_WRITE(fputs("{\n", out));
    bm_status status =
        write_u64_field(out, indent, level, "cntfrq_hz", test->counter_hz, 0);

    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "clocks");
    }
    if (status == BM_OK) {
        BM_WRITE(fputs("{\n", out));
        for (int i = 0; i < BM_CLOCK_COUNT && status == BM_OK; i++) {
            status = write_clock(out, indent, level + 1, clock_names[i],
                                 &test->clocks[i], i + 1 == BM_CLOCK_COUNT);
        }
        if (status == BM_OK) {
            status = bm_json_write_indent(out, indent, level);
        }
        if (status == BM_OK) {
            BM_WRITE(fputs("}", out));
            status = bm_json_write_end(out, 0);
        }
    }

    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "gpu");
    }
    if (status == BM_OK && !test->gpu.measured) {
        BM_WRITE(fputs("null", out));
        status = bm_json_write_end(out, 1);
    } else if (status == BM_OK) {
        BM_WRITE(fputs("{\n", out));
        status = write_u64_field(out, indent, level + 1, "dispatches",
                                 test->gpu.dispatches, 0);
        if (status == BM_OK) {
            status = write_double_field(out, indent, level + 1, "min_delta_ns",
                                        test->gpu.min_delta_ns, 1);
        }
        if (status == BM_OK) {
            status = bm_json_write_indent(out, indent, level);
        }
        if (status == BM_OK) {
            BM_WRITE(fputs("}", out));
            status = bm_json_write_end(out, 1);
        }
    }
    if (status != BM_OK) {
        return status;
    }

    status = bm_json_write_indent(out, indent, depth);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return BM_OK;
}

static bm_status write_timer(FILE *out, const void *ctx, int indent, int depth)
{
    return bm_timer_write_json(out, ctx, indent, depth);
}

bm_status bm_timer_attach(bm_result *result, const bm_timer_test *test)
{
    if (result == NULL || test == NULL) {
        return BM_ERR_ARG;
    }
    bm_timer_test *copy = malloc(sizeof *copy);
    if (copy == NULL) {
        return BM_ERR_MEMORY;
    }
    *copy = *test;

    bm_attachment attachment = {"timer", write_timer, copy, free};
    bm_status status = bm_result_attach(result, &attachment);
    if (status != BM_OK) {
        free(copy);
    }
    return status;
}
