// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/results.h>

#define BM_SAMPLES_INITIAL_CAPACITY 64

bm_status bm_samples_push(bm_samples *samples, uint64_t value)
{
    if (samples == NULL) {
        return BM_ERR_ARG;
    }

    if (samples->count == samples->capacity) {
        size_t capacity = samples->capacity == 0
                              ? BM_SAMPLES_INITIAL_CAPACITY
                              : samples->capacity * 2;
        // A wrap makes capacity smaller than it was, so the two tests together
        // catch a set that would ask for more memory than the array can index.
        if (capacity < samples->capacity ||
            capacity > SIZE_MAX / sizeof *samples->values) {
            return BM_ERR_MEMORY;
        }
        uint64_t *values =
            realloc(samples->values, capacity * sizeof *values);
        if (values == NULL) {
            return BM_ERR_MEMORY;
        }
        samples->values = values;
        samples->capacity = capacity;
    }

    samples->values[samples->count++] = value;
    return BM_OK;
}

void bm_samples_free(bm_samples *samples)
{
    if (samples == NULL) {
        return;
    }
    free(samples->values);
    samples->values = NULL;
    samples->count = 0;
    samples->capacity = 0;
}

void bm_result_init(bm_result *result)
{
    if (result != NULL) {
        memset(result, 0, sizeof *result);
    }
}

static char *copy_string(const char *text)
{
    size_t length = strlen(text) + 1;
    char *copy = malloc(length);
    if (copy != NULL) {
        memcpy(copy, text, length);
    }
    return copy;
}

bm_status bm_result_set_name(bm_result *result, const char *name)
{
    if (result == NULL || name == NULL) {
        return BM_ERR_ARG;
    }
    char *copy = copy_string(name);
    if (copy == NULL) {
        return BM_ERR_MEMORY;
    }
    free(result->name);
    result->name = copy;
    return BM_OK;
}

bm_status bm_result_add_param(bm_result *result, const char *key,
                              const char *value)
{
    if (result == NULL || key == NULL || value == NULL) {
        return BM_ERR_ARG;
    }
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            return BM_ERR_ARG;
        }
    }

    if (result->param_count == result->param_capacity) {
        size_t capacity =
            result->param_capacity == 0 ? 8 : result->param_capacity * 2;
        if (capacity < result->param_capacity ||
            capacity > SIZE_MAX / sizeof *result->params) {
            return BM_ERR_MEMORY;
        }
        bm_param *params =
            realloc(result->params, capacity * sizeof *params);
        if (params == NULL) {
            return BM_ERR_MEMORY;
        }
        result->params = params;
        result->param_capacity = capacity;
    }

    char *key_copy = copy_string(key);
    char *value_copy = copy_string(value);
    if (key_copy == NULL || value_copy == NULL) {
        free(key_copy);
        free(value_copy);
        return BM_ERR_MEMORY;
    }
    result->params[result->param_count].key = key_copy;
    result->params[result->param_count].value = value_copy;
    result->param_count++;
    return BM_OK;
}

double bm_rate_from_ns(const bm_rate *rate, double ns)
{
    return rate->work_per_sample / (ns * 1e-9) / rate->scale;
}

bm_status bm_result_set_rate(bm_result *result, const bm_rate *rate)
{
    if (result == NULL || rate == NULL || rate->unit == NULL ||
        rate->unit[0] == '\0') {
        return BM_ERR_ARG;
    }
    if (!isfinite(rate->work_per_sample) || !isfinite(rate->scale)) {
        return BM_ERR_NONFINITE;
    }
    if (!(rate->work_per_sample > 0.0) || !(rate->scale > 0.0)) {
        return BM_ERR_ARG;
    }
    char *unit = copy_string(rate->unit);
    if (unit == NULL) {
        return BM_ERR_MEMORY;
    }
    free((char *)result->rate.unit);
    result->rate = *rate;
    result->rate.unit = unit;
    return BM_OK;
}

void bm_result_free(bm_result *result)
{
    if (result == NULL) {
        return;
    }
    free(result->name);
    for (size_t i = 0; i < result->param_count; i++) {
        free(result->params[i].key);
        free(result->params[i].value);
    }
    free(result->params);
    free((char *)result->rate.unit);
    bm_samples_free(&result->samples);
    for (size_t i = 0; i < result->attachment_count; i++) {
        if (result->attachments[i].free != NULL) {
            result->attachments[i].free(result->attachments[i].ctx);
        }
    }
    bm_result_init(result);
}

static int compare_u64(const void *left, const void *right)
{
    uint64_t a = *(const uint64_t *)left;
    uint64_t b = *(const uint64_t *)right;

    return (a > b) - (a < b);
}

static int compare_double(const void *left, const void *right)
{
    double a = *(const double *)left;
    double b = *(const double *)right;

    return (a > b) - (a < b);
}

typedef unsigned __int128 bm_u128;

static int bit_length(bm_u128 value)
{
    uint64_t high = (uint64_t)(value >> 64);
    if (high != 0) {
        return 128 - __builtin_clzll(high);
    }
    uint64_t low = (uint64_t)value;
    return low == 0 ? 0 : 64 - __builtin_clzll(low);
}

// numerator / divisor rounded once to the nearest double, ties to even, which
// is what Python's int / int true division returns. The quotient is formed with
// 55 or more significant bits plus a sticky bit for everything below them, and
// then rounded to the 53 a double holds. numerator stays below 2^72, so it
// shifts left by up to 61 bits without leaving 128.
static double divide_rounded(bm_u128 numerator, uint64_t divisor)
{
    if (numerator == 0) {
        return 0.0;
    }

    int shift = 62 - bit_length(numerator);
    bm_u128 quotient;
    int sticky;

    if (shift >= 0) {
        bm_u128 scaled = numerator << shift;
        quotient = scaled / divisor;
        sticky = scaled % divisor != 0;
    } else {
        quotient = numerator / divisor;
        sticky = numerator % divisor != 0;
        bm_u128 dropped = quotient & (((bm_u128)1 << -shift) - 1);
        sticky |= dropped != 0;
        quotient >>= -shift;
    }

    int excess = bit_length(quotient) - 53;
    if (excess > 0) {
        bm_u128 rest = quotient & (((bm_u128)1 << excess) - 1);
        bm_u128 half = (bm_u128)1 << (excess - 1);
        quotient >>= excess;
        if (rest > half || (rest == half && (sticky || (quotient & 1) != 0))) {
            quotient++;
        }
        shift -= excess;
    }
    return ldexp((double)(uint64_t)quotient, -shift);
}

// The quantile cut points Python's statistics.quantiles(n=100,
// method="inclusive") returns, entry at - 1: the rank at * (count - 1) / 100
// splits into an index and a remainder, and the two neighbouring values are
// blended with integer weights before one rounded division by 100.
static double percentile_sorted(const uint64_t *sorted, size_t count,
                                unsigned at)
{
    if (count == 1) {
        return (double)sorted[0];
    }
    bm_u128 rank = (bm_u128)at * (count - 1);
    size_t index = (size_t)(rank / 100);
    unsigned remainder = (unsigned)(rank % 100);
    bm_u128 blend = (bm_u128)sorted[index] * (100 - remainder) +
                    (bm_u128)sorted[index + 1] * remainder;
    return divide_rounded(blend, 100);
}

// Python's statistics.median: the middle value of an odd count, or the two
// middle values added as integers and divided once.
static double median_sorted(const uint64_t *sorted, size_t count)
{
    if (count % 2 == 1) {
        return (double)sorted[count / 2];
    }
    bm_u128 sum = (bm_u128)sorted[count / 2 - 1] + sorted[count / 2];
    return divide_rounded(sum, 2);
}

// The median of the absolute deviations from median, with the arithmetic the
// Python expression statistics.median([abs(x - m) for x in data]) performs.
// An odd count has an integer median, so the deviations are exact integers;
// an even count has a float median, so each deviation is a double
// subtraction and the middle two are added as doubles. scratch holds the
// sorted samples on entry and is overwritten.
static double mad_sorted(uint64_t *scratch, size_t count, double median)
{
    if (count % 2 == 1) {
        uint64_t middle = scratch[count / 2];
        for (size_t i = 0; i < count; i++) {
            uint64_t value = scratch[i];
            scratch[i] = value > middle ? value - middle : middle - value;
        }
        qsort(scratch, count, sizeof *scratch, compare_u64);
        return median_sorted(scratch, count);
    }

    double *deviations = (double *)(void *)scratch;
    for (size_t i = 0; i < count; i++) {
        double value = (double)scratch[i];
        deviations[i] = fabs(value - median);
    }
    qsort(deviations, count, sizeof *deviations, compare_double);
    return (deviations[count / 2 - 1] + deviations[count / 2]) / 2.0;
}

bm_status bm_summary_compute(const bm_samples *samples, bm_summary *out)
{
    if (samples == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (samples->count == 0) {
        return BM_ERR_EMPTY;
    }

    size_t n = samples->count;
    if (n > SIZE_MAX / sizeof(uint64_t)) {
        return BM_ERR_MEMORY;
    }
    // One allocation serves both sorts: the samples first, then their
    // deviations, as integers or as doubles of the same size.
    uint64_t *scratch = malloc(n * sizeof *scratch);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }
    memcpy(scratch, samples->values, n * sizeof *scratch);
    qsort(scratch, n, sizeof *scratch, compare_u64);

    uint64_t min = scratch[0];
    uint64_t max = scratch[n - 1];
    double p5 = percentile_sorted(scratch, n, 5);
    double median = median_sorted(scratch, n);
    double p95 = percentile_sorted(scratch, n, 95);
    double mad = mad_sorted(scratch, n, median);

    free(scratch);

    out->n = n;
    out->min = min;
    out->p5 = p5;
    out->median = median;
    out->p95 = p95;
    out->max = max;
    out->mad = mad;
    return BM_OK;
}
