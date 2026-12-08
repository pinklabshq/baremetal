// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_RESULTS_H
#define BAREMETAL_RESULTS_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <baremetal/device.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// The raw nanosecond samples of one benchmark, in the order they were taken.
// values is owned by the sample set and grows by doubling.
typedef struct bm_samples {
    uint64_t *values;
    size_t count;
    size_t capacity;
} bm_samples;

// Appends value, growing the array. Returns BM_OK, BM_ERR_ARG for a null set,
// or BM_ERR_MEMORY when the array cannot grow; a failed push leaves the set as
// it was.
bm_status bm_samples_push(bm_samples *samples, uint64_t value);

// Releases the array and sets the set back to empty. Accepts a null set.
void bm_samples_free(bm_samples *samples);

// Summary statistics of a sample set, as Python's statistics module computes
// them for the same integers: p5 and p95 are statistics.quantiles(data, n=100,
// method="inclusive")[4] and [94], median is statistics.median(data), and mad
// is statistics.median of abs(x - median), the unscaled median absolute
// deviation. Percentiles interpolate linearly between the closest ranks, so
// the integers 1 to 100 give a p5 of 5.95, a median of 50.5, a p95 of 95.05
// and a mad of 25.0.
//
// min and max are the exact integers. p5, median, p95 and mad are doubles:
// for samples below 2^53 ns (about 104 days) each equals Python's result bit
// for bit, and above that each is the double nearest Python's exact result,
// which may be an integer a double cannot hold.
typedef struct bm_summary {
    size_t n;
    uint64_t min;
    double p5;
    double median;
    double p95;
    uint64_t max;
    double mad;
} bm_summary;

// Fills out from samples. Returns BM_OK, BM_ERR_ARG for a null argument,
// BM_ERR_EMPTY when the set holds no samples and writes nothing, or
// BM_ERR_MEMORY when the scratch array cannot be allocated. The sample set is
// left untouched, in the order it was taken.
bm_status bm_summary_compute(const bm_samples *samples, bm_summary *out);

// One input to a benchmark, such as a count or a policy setting. The result
// that holds it owns both strings. They are written as JSON strings, so a
// reader parses them as the types the benchmark documents.
typedef struct bm_param {
    char *key;
    char *value;
} bm_param;

// A rate a benchmark reports beside its times, such as GB/s for a copy or
// GFLOPS for a matrix product. Every sample did work_per_sample units of work,
// such as bytes or floating-point operations, and scale turns work per second
// into the reported unit, such as 1e9 for GB/s. The rate never replaces the
// times: the samples and the summary stay in nanoseconds.
typedef struct bm_rate {
    const char *unit;
    double work_per_sample;
    double scale;
} bm_rate;

// The rate of a time of ns nanoseconds, evaluated as
// work_per_sample / (ns * 1e-9) / scale in that order, the expression a reader
// repeats to check a document's rate block.
double bm_rate_from_ns(const bm_rate *rate, double ns);

// An object that code outside the results writer adds to a result, such as
// the clock and power state around a run or the timer self-test beside it.
// The writer knows which keys the schema allows, not what the objects hold, so
// the code that attaches one supplies the function that writes it.
//
// key is one of the keys the schema lists for a result's objects: "clocks",
// "timer" or "details" in version 1. "details" holds whatever structured fields
// a benchmark records beside its samples, such as core counts or the hardware
// features it found. write writes the object to out as the value of key,
// the way bm_device_info_write_json does: an opening brace, each field on its
// own line with its key indent * (depth + 1) spaces in, and the closing brace
// indent * depth spaces in, with no newline after it. It formats doubles in
// the C locale and returns BM_OK or the status of the write that failed. ctx is
// passed to write, and to free, when free is not null, once the result is
// released.
typedef struct bm_attachment {
    const char *key;
    bm_status (*write)(FILE *out, const void *ctx, int indent, int depth);
    void *ctx;
    void (*free)(void *ctx);
} bm_attachment;

// The most objects one result carries.
#define BM_RESULT_MAX_ATTACHMENTS 4

// One benchmark result: what ran, with which inputs, and the samples it took.
// The samples and every statistic in the summary are nanoseconds, and the
// document records that as a unit of "ns" on each result.
//
// A result owns its name, its parameters, its samples, its rate unit and its
// attachments. Start one with bm_result_init, fill it with the functions below
// and bm_samples_push, which copy what they are given, so the caller's strings
// can go out of scope, and release everything with one bm_result_free. The
// caller fills summary with bm_summary_compute once the samples are in. A copy
// made by assigning a bm_result shares everything the original owns, so only
// one of the two may be passed to bm_result_free.
typedef struct bm_result {
    char *name;
    bm_param *params;
    size_t param_count;
    size_t param_capacity;
    bm_samples samples;
    bm_summary summary;
    bm_rate rate;
    bm_attachment attachments[BM_RESULT_MAX_ATTACHMENTS];
    size_t attachment_count;
} bm_result;

// Sets result to an empty result with no name, parameters or samples.
void bm_result_init(bm_result *result);

// Replaces the name with a copy of name. Returns BM_OK, BM_ERR_ARG for a null
// argument, or BM_ERR_MEMORY, which leaves the old name in place.
bm_status bm_result_set_name(bm_result *result, const char *name);

// Appends a parameter holding copies of key and value. Returns BM_OK,
// BM_ERR_ARG for a null argument or a key the result already holds, because a
// reader looks parameters up by key, or BM_ERR_MEMORY, which leaves the
// parameters as they were.
bm_status bm_result_add_param(bm_result *result, const char *key,
                              const char *value);

// Gives result a rate, with its own copy of rate->unit, in place of any it had.
// rate.unit stays null on a result that reports no rate. Returns BM_OK,
// BM_ERR_ARG for a null argument, an empty unit, or a work_per_sample or scale
// that is not above 0, BM_ERR_NONFINITE when either is NaN or infinite, or
// BM_ERR_MEMORY, which leaves the old rate in place.
bm_status bm_result_set_rate(bm_result *result, const bm_rate *rate);

// Adds a copy of attachment to result, which then owns its ctx. Returns BM_OK,
// or BM_ERR_ARG for a null argument, a null write, a key the schema does not
// list, a key the result already carries, or a result that is full. On an
// error the result is unchanged and the caller still owns ctx.
bm_status bm_result_attach(bm_result *result, const bm_attachment *attachment);

// Releases everything the result owns, passing each attachment's ctx to its
// free, and leaves the result as bm_result_init does. Accepts a null result.
void bm_result_free(bm_result *result);

// Writes a complete results document to out: the schema version, machine, and
// results. The machine object is the one bm_device_info_write_json writes at
// depth 1, indented by two spaces like the rest of the document, and the
// document ends with a newline.
//
// Integers are written as exact decimal uint64_t, doubles with %.17g in the C
// locale, and strings escaped as RFC 8259 requires, with each sequence that is
// not well-formed UTF-8 replaced by U+FFFD. Every key the schema lists for an
// attached object is written for every result: the attachment's object when
// the result carries one, and null when it does not. A result with a rate gets
// a rate block computed from its summary with bm_rate_from_ns. A longer time is
// a lower rate, so the rate's p5 comes from the summary's p95, its min from
// the summary's max, and the reverse for p95 and max. A result without one
// gets "rate": null.
//
// Returns BM_OK, BM_ERR_ARG for a null argument, a result with no name, a
// parameter key that repeats, an attachment the schema does not allow, or a
// result whose summary does not cover its samples, BM_ERR_EMPTY for a result
// with no samples, BM_ERR_NONFINITE when a statistic or a rate is NaN or
// infinite, as a rate is for a time of 0, the status an attachment's write
// returns, or BM_ERR_WRITE when a write to out fails. A failed write can leave
// a partial document in out, so a caller that needs all or nothing writes
// through a temporary file.
bm_status bm_results_write_json(FILE *out, const bm_device_info *machine,
                                const bm_result *results, size_t count);

// Writes the same document to path, through a temporary file in the same
// directory that is renamed into place, so a failed write leaves either the old
// file or nothing rather than a partial document. When path names a regular
// file, the document takes that file's permission bits; otherwise it gets 0666
// less the process umask. A symbolic link at path is replaced by a regular
// file, and the file it pointed to is left as it was. Returns BM_OK or one of
// the statuses bm_results_write_json reports, plus BM_ERR_MEMORY when the
// temporary name cannot be formed; on BM_ERR_WRITE errno holds the reason, and
// the caller reports path with it.
bm_status bm_results_write_json_file(const char *path,
                                     const bm_device_info *machine,
                                     const bm_result *results, size_t count);

#ifdef __cplusplus
}
#endif

#endif
