// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_BANDWIDTH_H
#define BAREMETAL_BANDWIDTH_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/clocks.h>
#include <baremetal/results.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#ifdef __cplusplus
extern "C" {
#endif

// The four STREAM operations over three arrays a, b and c, with the scalar s:
//
//   copy   c = a
//   scale  b = s * c
//   add    c = a + b
//   triad  a = b + s * c
//
// Every sweep runs them in this order over the same arrays, which start as
// a = 2, b = 2, c = 0 and s = 3, as STREAM's do. Each operation runs all its
// iterations before the next starts, and its destination then takes a value
// it did not hold before (c = 2, b = 6, c = 8, a = 30). The check after its run
// proves that one iteration wrote every element. A repeat leaves the value as
// it is, so the check cannot tell whether every iteration did.
typedef enum bm_stream_op {
    BM_STREAM_COPY = 0,
    BM_STREAM_SCALE = 1,
    BM_STREAM_ADD = 2,
    BM_STREAM_TRIAD = 3,
} bm_stream_op;

#define BM_STREAM_OP_COUNT 4

// The scalar of scale and triad.
#define BM_STREAM_SCALAR 3.0

// The smallest and largest array a sweep takes by default, per array. At
// 512 MiB the three arrays hold 1.5 GiB, far past any cache on the chip.
#define BM_STREAM_MIN_BYTES (1ull << 20)
#define BM_STREAM_MAX_BYTES (512ull << 20)

// The M4 Pro's memory bandwidth as Apple states it, in GB/s. The counted
// traffic of a run that reaches DRAM cannot exceed it, so one that does
// skipped work or miscounted its bytes.
#define BM_STREAM_CEILING_GBS 273.0

// Arrays this large or larger reach DRAM on every operation, so their medians
// are held to BM_STREAM_CEILING_GBS. Smaller arrays may be served by a cache.
#define BM_STREAM_DRAM_BYTES (256ull << 20)

// The most threads one CPU run takes.
#define BM_STREAM_MAX_THREADS 64

// "copy", "scale", "add" or "triad", or null for a value outside bm_stream_op.
const char *bm_stream_op_name(bm_stream_op op);

// The arrays op reads or writes once per element under the STREAM convention:
// 2 for copy and scale, 3 for add and triad, and 0 outside bm_stream_op. The
// read a write-allocate cache makes before it writes a line is not counted, so
// the counted traffic is at or below the real traffic.
unsigned bm_stream_op_arrays(bm_stream_op op);

// The bytes one iteration of op over arrays of array_bytes each moves:
// bm_stream_op_arrays(op) * array_bytes.
uint64_t bm_stream_bytes_per_iter(bm_stream_op op, uint64_t array_bytes);

// Bytes over nanoseconds, which is GB/s with a GB of 1e9 bytes. Returns 0 for
// a time of 0 or below.
double bm_stream_gbs(uint64_t bytes, double ns);

// The value every element of a, b and c holds once op has run, in the order
// above. Returns BM_OK, or BM_ERR_ARG for a null pointer or an op outside
// bm_stream_op.
bm_status bm_stream_expected(bm_stream_op op, double *a, double *b, double *c);

// Where a CPU run asks the scheduler to put its threads. Neither pins: a
// quality of service steers threads towards a core type, and the result
// records the clusters the run actually used.
typedef enum bm_stream_qos {
    BM_STREAM_QOS_USER_INTERACTIVE = 0, // QOS_CLASS_USER_INTERACTIVE
    BM_STREAM_QOS_BACKGROUND = 1,       // QOS_CLASS_BACKGROUND
} bm_stream_qos;

// "user_interactive" or "background", or null.
const char *bm_stream_qos_name(bm_stream_qos qos);

// Called once per result as soon as it is filled, so a caller can print
// progress through a sweep that takes minutes.
typedef void (*bm_stream_report)(const bm_result *result, void *ctx);

// What a sweep runs. Array sizes run from min_array_bytes to max_array_bytes
// per array, doubling, and each size runs the four operations in order.
typedef struct bm_stream_options {
    uint64_t min_array_bytes; // a power of two, at least 16 KiB
    uint64_t max_array_bytes; // at least min_array_bytes; no size exceeds it
    uint32_t max_threads;     // the CPU sweep runs 1 to max_threads threads
    uint32_t background_threads; // threads of the background run, 0 for none
    bm_run_policy policy;
    bm_stream_report report; // may be null
    void *report_ctx;
} bm_stream_options;

// 1 MiB to 512 MiB, 1 to as many threads as the machine has performance cores
// (hw.perflevel0.logicalcpu), a background run of 4 threads or as many
// efficiency cores as there are when fewer, and bm_run_policy_default.
bm_stream_options bm_stream_options_default(void);

// The results of one sweep, in the order they ran.
typedef struct bm_stream_results {
    bm_result *items;
    size_t count;
    size_t capacity;
} bm_stream_results;

// Moves result to the end of results, which then owns it, and leaves result as
// bm_result_init does. Returns BM_OK, BM_ERR_ARG for a null argument, or
// BM_ERR_MEMORY, which leaves both as they were.
bm_status bm_stream_results_append(bm_stream_results *results,
                                   bm_result *result);

// Releases every result and the array, and leaves the set empty. Accepts a null
// set.
void bm_stream_results_free(bm_stream_results *results);

// What one run of one operation was and what the check after its timed loop
// found, which bm_stream_describe records.
typedef struct bm_stream_run {
    const char *target; // "cpu", "cpu_background" or "gpu"
    bm_stream_op op;
    const char *qos; // bm_stream_qos_name, or null for the GPU
    uint64_t threads;
    uint64_t array_bytes;
    uint64_t element_bytes; // 8 for a double, 16 for a float4
    const char *clock;      // the clock the samples were read from
    double checksum;
    double expected_checksum;
    uint64_t mismatches;
    double tick_ns; // the mach tick min_region_ticks counts in
} bm_stream_run;

// Adds the parameters bm_stream_cpu lists, apart from the cluster pair, and
// the GB/s rate to a result whose samples and summary bm_run_samples filled.
// validated is "true" only when mismatches is 0 and the two checksums are
// equal. Returns BM_OK, BM_ERR_ARG for a null argument, an op outside
// bm_stream_op, an array_bytes that is not a multiple of element_bytes, or a
// tick of 0; BM_ERR_EMPTY for a result with no samples; or what adding a
// parameter or the rate returns.
bm_status bm_stream_describe(bm_result *result, const bm_stream_run *run);

// Each CPU cluster's busy share of its span from bm_clocks_cluster_shares, as
// "ECPU=0.03,PCPU=1.00,PCPU1=0.98" in the order the snapshot lists them, into
// active. A stalled cluster's entry ends in "(stalled)": its busy share is a
// lower bound. A cluster without a span reads "null". used receives the
// clusters busy at least half their span, joined by "+", or "none". Returns
// BM_OK, BM_ERR_ARG for a null argument or a buffer of 0 bytes, BM_ERR_EMPTY
// when the snapshot holds no CPU residency, or BM_ERR_RANGE when a buffer is
// too small.
bm_status bm_stream_clusters(const bm_clock_snapshot *snapshot, char *active,
                             size_t active_size, char *used, size_t used_size);

// The CPU sweep. For each size, smallest first, it runs threads 1 to
// max_threads under QOS_CLASS_USER_INTERACTIVE, then background_threads under
// QOS_CLASS_BACKGROUND, and each of those runs the four operations over three
// double arrays it allocates for that size and thread count.
//
// Each thread owns one contiguous slice of every array, whose bounds fall on
// page boundaries, and first-touches it before any timed iteration, so page
// faults land outside every timed region. A sample is one iteration of one
// operation across all threads: the threads spin until the calling thread reads
// the system counter and releases them together, and the thread that finishes
// last reads the counter again. After an operation's timed loop the threads
// compare every element of a, b and c with bm_stream_expected and sum them.
//
// Each result, named "mem.stream.<op>.cpu", or "mem.stream.<op>.cpu_background"
// for the background run, goes through bm_run_samples, so it carries the run
// policy, the timer self-test and the clocks snapshot. A name repeats across
// sizes and thread counts, so a reader keys a result by its name, array_bytes
// and threads. bm_stream_describe adds these parameters as strings:
//
//   target, op, qos, threads, array_bytes, elements, element_bytes, clock
//   bytes_per_iter     bm_stream_bytes_per_iter
//   validated          "true" when every element matched and the checksums are
//                      equal
//   checksum, expected_checksum  the sum of every element of a, b and c, and
//                      that sum from bm_stream_expected; both are integers
//                      below 2^53, so a double holds them exactly
//   mismatches         elements that did not match
//   min_region_ticks   the smallest sample over the 41.667 ns tick
//   drift, first_fifth_median_ns, last_fifth_median_ns
//                      bm_dispatch_drift_compute over the samples
//   median_gbs, fraction_of_ceiling  the median as GB/s and over
//                      BM_STREAM_CEILING_GBS
//   cluster_active, clusters  bm_stream_clusters over the snapshot, or "" when
//                      the result has none
//
// and a GB/s rate over bytes_per_iter. Results are appended to out, which
// starts empty or holds an earlier sweep's results. Returns BM_OK; BM_ERR_ARG
// for a null argument or options outside the ranges above; BM_ERR_MEMORY when
// the arrays or a thread cannot be had; BM_ERR_CLOCK when the counter cannot be
// read; or what bm_run_samples returns. A failed sweep keeps the results it
// finished in out.
bm_status bm_stream_cpu(const bm_stream_options *options,
                        bm_stream_results *out);

// The GPU sweep: the four operations of tests/kernels/stream.metal, compiled at
// runtime, over float4 elements of three MTLStorageModePrivate buffers per
// size. A sample is GPUEndTime minus GPUStartTime of one command buffer holding
// one dispatch of the operation. A fill kernel writes the starting values
// before the first timed iteration, and after each operation's timed loop the
// buffers are copied into a shared one and checked on the CPU as above.
//
// Results are named "mem.stream.<op>.gpu" and carry the same parameters, with
// threads the number of GPU threads per dispatch and qos and the cluster pair
// left out; the timer self-test has its GPU half measured. options'
// max_threads and background_threads are ignored. message, when not null,
// receives the reason a Metal call failed. Returns what bm_stream_cpu returns,
// plus BM_ERR_METAL when Metal refuses the kernels, a pipeline or a buffer, and
// BM_ERR_GPU when a command buffer fails.
bm_status bm_stream_gpu(const bm_stream_options *options,
                        bm_stream_results *out, char *message,
                        size_t message_size);

// The Metal source bm_stream_gpu compiles. tests/kernels/stream.metal holds the
// same bytes.
const char *bm_stream_kernel_source(void);

#ifdef __cplusplus
}
#endif

#endif
