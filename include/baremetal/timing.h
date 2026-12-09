// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_TIMING_H
#define BAREMETAL_TIMING_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <baremetal/results.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// The clocks this library times CPU work with. Both count up, both can be read
// from userspace, and neither can go backwards, so a difference of two readings
// is a duration.
//
// What they resolve, on the M4 Pro this was measured on: both move on the
// same 24 MHz grid, one step every 41.667 ns, so a region read from
// either clock is quantized to that step. Count "one tick" of a timed region as
// that step, which every result's timer object carries as the
// mach_absolute_time entry's tick_ns, whichever clock the region was read
// from. Metal's GPU timestamps sit on the same grid.
typedef enum bm_clock {
    // cntvct_el0, the system counter. On the M4 Pro this was measured on,
    // cntfrq_el0 reads 1,000,000,000 Hz, so one count is 1 ns, and a read
    // costs about 10 ns. The count does not move by 1, though: it steps by 41
    // or 42 counts on the 24 MHz grid, and every 30.518 us (1/32768 s) one
    // step is corrected to 17 or 18, or 58 or 59, to keep the count in phase
    // with a 32.768 kHz reference. A smallest difference of 17 or 18 ns is
    // that correction, not a resolution.
    BM_CLOCK_COUNTER = 0,
    // mach_absolute_time, scaled by mach_timebase_info. On the M4 Pro this was
    // measured on, the timebase is 125/3, so one tick is 41.667 ns, a read
    // costs about 5 ns, and back to back reads differ by 0 or by whole ticks.
    // Metal reports a command buffer's GPU timestamps in seconds of this same
    // clock, so a GPU time and a CPU time are comparable through it.
    BM_CLOCK_ABSOLUTE = 1,
} bm_clock;

// How many clocks a timer test records.
#define BM_CLOCK_COUNT 2

// Reads of one clock the timer test takes back to back.
#define BM_TIMER_READS 100000

// Reads in one block of the read cost: see bm_clock_measure.
#define BM_TIMER_BLOCK_READS 1000

// Empty GPU dispatches the timer test times one at a time.
#define BM_TIMER_GPU_DISPATCHES 1000

// The system counter, read behind an instruction barrier so the processor
// cannot move the read across the work it measures. It counts
// bm_cpu_counter_hz() ticks a second, from a different origin than
// mach_absolute_time and Metal's GPU timestamps: on the M4 Pro this was
// measured on, the two were about 22.7 h apart. Only a difference of two
// readings of one clock means anything, so a counter reading is never compared
// with bm_cpu_now_ns or a GPU time.
uint64_t bm_cpu_ticks(void);

// The system counter's frequency in Hz, from cntfrq_el0: 1,000,000,000 on the
// M4 Pro this was measured on, where hw.tbfrequency reports 24,000,000 because
// that is the mach timebase, a different clock. Returns 0 when the register
// cannot be read, which a caller treats as a broken timer rather than a
// frequency.
uint64_t bm_cpu_counter_hz(void);

// mach_absolute_time in nanoseconds, rounded to the nearest one. An absolute
// time, so only a difference of two readings means anything. The timebase
// ratio is read once, with the clock.
uint64_t bm_cpu_now_ns(void);

// Nanoseconds of one tick of clock, as the clock itself reports it, or 0 for a
// clock whose frequency cannot be read.
double bm_clock_tick_ns(bm_clock clock);

// The name a document gives clock: "cntvct_el0" or "mach_absolute_time", or
// null when clock is not one of bm_clock.
const char *bm_clock_name(bm_clock clock);

// What one clock turned out to resolve and what one read of it costs.
typedef struct bm_clock_test {
    double tick_ns;      // nanoseconds per tick, from the clock's frequency
    double min_delta_ns; // smallest nonzero difference between two reads
    double read_cost_ns; // see bm_clock_measure
    uint64_t reads;      // reads the three numbers came from
} bm_clock_test;

// What the GPU half of the timer test found.
typedef struct bm_gpu_test {
    // 0 until bm_timer_measure_gpu has run, so a document can say the GPU
    // duration was not measured rather than record a 0 as one.
    int measured;
    uint64_t dispatches;  // empty dispatches the smallest duration came from
    double min_delta_ns;  // smallest nonzero GPUEndTime minus GPUStartTime
} bm_gpu_test;

// The timer self-test: what each CPU clock resolves and costs, and the finest
// GPU duration this machine reported. Every result bm_run fills carries one,
// so a reader of a document can tell which part of a number is the clock's and
// which is the work's.
typedef struct bm_timer_test {
    uint64_t counter_hz;
    bm_clock_test clocks[BM_CLOCK_COUNT];
    bm_gpu_test gpu;
} bm_timer_test;

// Reads clock reads times back to back, storing each read into a preallocated
// array before taking the next, and fills out from the differences afterwards:
// the tick, the smallest nonzero difference times the tick, and the read cost,
// which therefore includes one store.
//
// The read cost is the median, over the blocks of BM_TIMER_BLOCK_READS
// consecutive reads, of each block's mean difference times the tick. A block's
// mean rather than one difference, because a clock that steps on its own
// schedule leaves most back-to-back differences at 0. The median of the
// blocks, so a preemption inside one block moves only that block. Reads past
// the last whole block count towards the smallest difference only, and fewer
// than BM_TIMER_BLOCK_READS reads make one block of all of them.
//
// deltas, when not null, receives every difference in the order it was taken,
// in nanoseconds rounded to the nearest one, so a document can carry the read
// costs as raw samples, and is left empty otherwise. It holds reads - 1 values,
// and the caller releases it with bm_samples_free.
//
// Returns BM_OK, BM_ERR_ARG for a null out, fewer than two reads or a clock that
// is not one of bm_clock, BM_ERR_CLOCK when the clock's frequency is 0 or it did
// not advance across any of the reads, or BM_ERR_MEMORY when the reads or the
// differences cannot be held.
bm_status bm_clock_measure(bm_clock clock, uint32_t reads, bm_samples *deltas,
                           bm_clock_test *out);

// Measures both CPU clocks with BM_TIMER_READS reads each and leaves the GPU
// half unmeasured. deltas, when not null, holds BM_CLOCK_COUNT sample sets in
// bm_clock order, and each receives that clock's read costs; a caller that sees
// an error still owns every set and releases them with bm_samples_free.
//
// Costs 200,000 reads, which is a few milliseconds, and needs no GPU.
bm_status bm_timer_measure(bm_timer_test *out, bm_samples *deltas);

// Adds the GPU half to out: compiles an empty kernel at runtime, commits and
// waits on BM_TIMER_GPU_DISPATCHES dispatches of it one at a time, and keeps the
// smallest nonzero duration along with the count it came from. That smallest
// duration follows the GPU's power state, so two runs minutes apart can differ
// by a factor of four or more.
//
// message, when not null, receives the reason a Metal call failed. Needs the GPU
// and takes about a tenth of a second. Returns BM_OK, BM_ERR_ARG for a null out,
// BM_ERR_METAL when Metal refuses the kernel or the pipeline, or BM_ERR_GPU when
// a command buffer fails or no dispatch reported a duration above 0, because
// then nothing about the GPU's resolution is known.
bm_status bm_timer_measure_gpu(bm_timer_test *out, char *message,
                               size_t message_size);

// Writes test as JSON: the counter frequency, one entry per clock, and the GPU
// entry, or null when the GPU half was not measured.
//
// Keys at depth d sit indent * d spaces in, so the object can stand alone as
// the output of a command or be the value of a result's "timer" key, with its
// keys at depth + 1, the closing brace at depth, and no newline after it.
//
// Returns BM_OK, BM_ERR_ARG for a null argument or a negative indent or depth,
// or BM_ERR_WRITE when a write to out fails. As with the device writer, a
// buffered stream reports a failed write only at its next flush, so a caller
// checks fflush and fclose as well as this result.
bm_status bm_timer_write_json(FILE *out, const bm_timer_test *test, int indent,
                              int depth);

// Attaches a copy of test to result as its "timer" object, which result then
// owns and frees with it. Returns BM_OK, BM_ERR_ARG for a null argument, or
// BM_ERR_MEMORY when the copy cannot be allocated, in which case the result is
// unchanged.
bm_status bm_timer_attach(bm_result *result, const bm_timer_test *test);

// The times of one command buffer, in nanoseconds. The four absolute times are
// on the mach_absolute_time clock, as bm_cpu_now_ns reads it, and come in the
// order commit_ns <= gpu_start_ns <= gpu_end_ns <= completed_ns, so a caller can
// split the wall time into submission, GPU work and delivery.
typedef struct bm_gpu_timing {
    uint64_t gpu_ns;       // gpu_end_ns minus gpu_start_ns
    uint64_t wall_ns;      // completed_ns minus commit_ns
    uint64_t commit_ns;    // the CPU clock just before commit
    uint64_t gpu_start_ns; // GPUStartTime
    uint64_t gpu_end_ns;   // GPUEndTime
    uint64_t completed_ns; // the CPU clock once waitUntilCompleted returned
} bm_gpu_timing;

#ifdef __OBJC__
#import <Metal/Metal.h>
typedef id<MTLCommandBuffer> bm_gpu_buffer;
#else
// An id<MTLCommandBuffer>. Only Objective-C can make one and fill its encoder,
// so C callers name the pointer rather than build a command buffer.
typedef void *bm_gpu_buffer;
#endif

// Commits buffer, waits for it to finish, and fills out with the times above.
// The GPU duration is bounded by the wall time: the GPU cannot finish work
// before the CPU has waited long enough to see it.
//
// Returns BM_OK, BM_ERR_ARG for a null argument, or BM_ERR_GPU when the command
// buffer finished with an error, which leaves out holding what it measured.
bm_status bm_gpu_time(bm_gpu_buffer buffer, bm_gpu_timing *out);

// As bm_gpu_time, for a caller that has already asked buffer to signal event
// with value: commits, spins on the event's own value instead of parking the
// thread on waitUntilCompleted's semaphore, and fills the same four times. The
// spin returns from a finished submission in a few microseconds where the
// semaphore costs tens; it also spends the CPU it waits with, which the caller
// should report beside any win. Returns BM_OK, BM_ERR_ARG for a null argument,
// BM_ERR_GPU for a finished buffer whose status is an error, or BM_ERR_GPU when
// the event has not reached value ten seconds after the commit, so a driver
// that never signals ends the run instead of hanging it.
#ifdef __OBJC__
bm_status bm_gpu_time_event(bm_gpu_buffer buffer, id<MTLSharedEvent> event,
                            uint64_t value, bm_gpu_timing *out);
#endif

// How a benchmark repeats its workload: warmup iterations whose time is thrown
// away, then timed ones until the run has enough samples and has lasted long
// enough.
typedef struct bm_run_policy {
    uint32_t warmup;          // iterations run before the first sample
    uint32_t min_samples;     // samples to take before the duration is checked
    uint64_t min_duration_ns; // time the samples must cover before the run stops
    uint32_t max_samples;     // most samples one run may take
} bm_run_policy;

// One iteration of a workload that bm_run times. ctx is the pointer bm_run was
// given.
typedef void (*bm_workload)(void *ctx);

// One iteration of a workload that times itself, such as a GPU dispatch read
// from its own timestamps. It stores the iteration's duration in nanoseconds
// in *ns and returns BM_OK, or returns an error, which ends the run. The run
// calls it the same way for warmup iterations as for sampled ones, so a
// workload that keeps data of its own beside the samples it returns skips its
// first policy.warmup calls itself.
typedef bm_status (*bm_sample_workload)(void *ctx, uint64_t *ns);

// 5 warmup iterations, then at least 30 samples covering at least 200 ms, and
// never more than 10,000 samples. A workload faster than the machine can time
// therefore lands on the cap, and a slower one lands on the duration.
bm_run_policy bm_run_policy_default(void);

// Runs work under policy in the calling thread and fills result with the
// nanoseconds of every timed iteration, their summary, the policy and the clock
// as parameters, a timer self-test as the result's "timer" object, and the
// clock and power snapshot bm_clocks_begin and bm_clocks_end take before the
// warmup and after the last sample as its "clocks" object, which a machine
// without IOReport's counters leaves out. Each
// iteration is timed with the system counter, so a sample is quantized to the
// 41.667 ns step described at bm_clock.
//
// test, when not null, is the self-test to attach, so a benchmark that already
// measured the GPU resolution records it. When it is null, bm_run measures the
// CPU clocks itself and leaves the GPU half unmeasured, because a CPU benchmark
// must not compile a Metal kernel.
//
// result must hold nothing, as bm_result_init leaves it; the result then owns
// everything bm_run allocated.
//
// Returns BM_OK; BM_ERR_ARG for a null name, policy, work or result, or a
// policy whose min_samples is 0 or whose max_samples is below min_samples;
// BM_ERR_CLOCK when the counter cannot be read; BM_ERR_MEMORY when the samples
// or the self-test cannot be allocated; or the status the measurement or the
// summary reported. A failed run leaves result as bm_result_init leaves it.
bm_status bm_run(const char *name, const bm_run_policy *policy,
                 bm_workload work, void *ctx, const bm_timer_test *test,
                 bm_result *result);

// bm_run for a workload that returns its own samples: the same warmup, the same
// stop rule over the nanoseconds work reports, the same policy parameters, and
// the same timer and clocks objects. No clock parameter is recorded, because the
// workload's own clock took the samples; a caller adds one naming it.
//
// Returns what bm_run returns, with BM_ERR_ARG for a null work, or the first
// error work returns, warmup included, which stops the run and leaves result
// as bm_result_init leaves it.
bm_status bm_run_samples(const char *name, const bm_run_policy *policy,
                         bm_sample_workload work, void *ctx,
                         const bm_timer_test *test, bm_result *result);

#ifdef __cplusplus
}
#endif

#endif
