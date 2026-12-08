// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_RESULTS_H
#define BAREMETAL_RESULTS_H

#include <stddef.h>
#include <stdint.h>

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

#ifdef __cplusplus
}
#endif

#endif
