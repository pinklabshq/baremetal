// SPDX-License-Identifier: Apache-2.0
#include <ctype.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>
#include <baremetal/dispatch.h>

#ifndef BM_KERNEL_PATH
#define BM_KERNEL_PATH "tests/kernels/dispatch.metal"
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

// Durations of 500 ns a dispatch over a fixed cost, at the counts the encoder
// batch uses, with noise of up to 40 ns that sums to zero at each count. The
// slope must come back within 1 ns.
static void check_fit(void)
{
    static const double counts[] = {1, 16, 256, 4096};
    static const double noise[] = {-40, 25, 15, 0, 30, -30};
    double x[24];
    double y[24];
    size_t n = 0;
    for (size_t k = 0; k < 4; k++) {
        for (size_t j = 0; j < 6; j++) {
            x[n] = counts[k];
            y[n] = 500.0 * counts[k] + 1800.0 + noise[(j + k) % 6];
            n++;
        }
    }

    bm_dispatch_fit fit;
    CHECK(bm_dispatch_fit_line(x, y, n, &fit) == BM_OK);
    CHECK(fabs(fit.slope - 500.0) < 1.0);
    CHECK(fabs(fit.intercept - 1800.0) < 40.0);
    CHECK(fit.r_squared > 0.99 && fit.r_squared <= 1.0);

    double exact_y[] = {1500.0, 9000.0};
    double exact_x[] = {1.0, 16.0};
    CHECK(bm_dispatch_fit_line(exact_x, exact_y, 2, &fit) == BM_OK);
    CHECK(fit.slope == 500.0);
    CHECK(fit.intercept == 1000.0);
    CHECK(fit.r_squared == 1.0);

    double flat_y[] = {7.0, 7.0, 7.0};
    double flat_x[] = {1.0, 2.0, 3.0};
    CHECK(bm_dispatch_fit_line(flat_x, flat_y, 3, &fit) == BM_OK);
    CHECK(fit.slope == 0.0 && fit.r_squared == 1.0);

    double same_x[] = {4.0, 4.0, 4.0};
    CHECK(bm_dispatch_fit_line(same_x, flat_y, 3, &fit) == BM_ERR_RANGE);
    CHECK(bm_dispatch_fit_line(x, y, 1, &fit) == BM_ERR_ARG);
    CHECK(bm_dispatch_fit_line(NULL, y, n, &fit) == BM_ERR_ARG);
    double bad_y[] = {1.0, NAN};
    CHECK(bm_dispatch_fit_line(exact_x, bad_y, 2, &fit) == BM_ERR_NONFINITE);

    // Points that a line explains only in part: slope 0.8, r 0.8, R squared
    // 0.64.
    double loose_x[] = {1.0, 2.0, 3.0, 4.0};
    double loose_y[] = {1.0, 3.0, 2.0, 4.0};
    CHECK(bm_dispatch_fit_line(loose_x, loose_y, 4, &fit) == BM_OK);
    CHECK(fabs(fit.slope - 0.8) < 1e-12);
    CHECK(fabs(fit.intercept - 0.5) < 1e-12);
    CHECK(fabs(fit.r_squared - 0.64) < 1e-12);
}

// Bad options are refused before anything runs, so this needs no GPU.
static void check_options(void)
{
    bm_result results[BM_DISPATCH_MODE_COUNT];
    bm_dispatch_options options = bm_dispatch_options_default();
    options.samples = BM_DISPATCH_MIN_SAMPLES - 1;
    CHECK(bm_gpu_dispatch_measure(&options, results, NULL, 0) == BM_ERR_ARG);
    options.samples = 0;
    CHECK(bm_gpu_dispatch_measure(&options, results, NULL, 0) == BM_ERR_ARG);
    options = bm_dispatch_options_default();
    options.kernel = (bm_dispatch_kernel)2;
    CHECK(bm_gpu_dispatch_measure(&options, results, NULL, 0) == BM_ERR_ARG);
    CHECK(bm_gpu_dispatch_measure(NULL, results, NULL, 0) == BM_ERR_ARG);
}

static void fill(bm_samples *samples, size_t count, uint64_t head,
                 uint64_t middle, uint64_t tail)
{
    for (size_t i = 0; i < count; i++) {
        uint64_t value = i < count / 5 ? head
                         : i >= count - count / 5 ? tail
                                                  : middle;
        CHECK(bm_samples_push(samples, value) == BM_OK);
    }
}

// A run whose last fifth is 10 percent slower than its first is at the edge;
// one tick more is drift, and what happens in between does not count.
static void check_drift(void)
{
    bm_samples samples = {NULL, 0, 0};
    bm_dispatch_drift drift;

    fill(&samples, 1000, 1000, 5000, 1100);
    CHECK(bm_dispatch_drift_compute(&samples, &drift) == BM_OK);
    CHECK(drift.first_fifth_median_ns == 1000.0);
    CHECK(drift.last_fifth_median_ns == 1100.0);
    CHECK(drift.drift == 0);
    bm_samples_free(&samples);

    fill(&samples, 1000, 1000, 1000, 1101);
    CHECK(bm_dispatch_drift_compute(&samples, &drift) == BM_OK);
    CHECK(drift.drift == 1);
    bm_samples_free(&samples);

    fill(&samples, 1000, 1000, 1000, 899);
    CHECK(bm_dispatch_drift_compute(&samples, &drift) == BM_OK);
    CHECK(drift.drift == 1);
    bm_samples_free(&samples);

    fill(&samples, 4, 1, 1, 1);
    CHECK(bm_dispatch_drift_compute(&samples, &drift) == BM_ERR_EMPTY);
    bm_samples_free(&samples);
    CHECK(bm_dispatch_drift_compute(NULL, &drift) == BM_ERR_ARG);
}

static const char *param(const bm_result *result, const char *key)
{
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            return result->params[i].value;
        }
    }
    return NULL;
}

static uint64_t param_u64(const bm_result *result, const char *key)
{
    const char *value = param(result, key);
    CHECK(value != NULL);
    return value != NULL ? strtoull(value, NULL, 10) : 0;
}

// The details attachment as a results document writes it.
static char *details_json(const bm_result *result)
{
    for (size_t a = 0; a < result->attachment_count; a++) {
        const bm_attachment *attachment = &result->attachments[a];
        if (strcmp(attachment->key, "details") != 0) {
            continue;
        }
        char *text = NULL;
        size_t size = 0;
        FILE *out = open_memstream(&text, &size);
        if (out == NULL) {
            return NULL;
        }
        bm_status status = attachment->write(out, attachment->ctx, 2, 0);
        if (fclose(out) != 0 || status != BM_OK) {
            free(text);
            return NULL;
        }
        return text;
    }
    return NULL;
}

static const char *skip_space(const char *p)
{
    while (isspace((unsigned char)*p)) {
        p++;
    }
    return p;
}

// Reads the first array of integers under key into values and returns how many
// it holds, or SIZE_MAX when json has no such array.
static size_t series(const char *json, const char *key, int64_t *values,
                     size_t capacity)
{
    char quoted[32];
    snprintf(quoted, sizeof quoted, "\"%s\":", key);
    const char *p = strstr(json, quoted);
    if (p == NULL) {
        return SIZE_MAX;
    }
    p = skip_space(p + strlen(quoted));
    if (*p != '[') {
        return SIZE_MAX;
    }
    size_t n = 0;
    for (p = skip_space(p + 1); *p != ']'; p = skip_space(p)) {
        char *end = NULL;
        long long value = strtoll(p, &end, 10);
        if (end == p) {
            return SIZE_MAX;
        }
        if (n < capacity) {
            values[n] = value;
        }
        n++;
        p = skip_space(end);
        if (*p == ',') {
            p++;
        }
    }
    return n;
}

static double param_double(const bm_result *result, const char *key)
{
    const char *value = param(result, key);
    CHECK(value != NULL);
    return value != NULL ? strtod(value, NULL) : NAN;
}

// The median of one split series, computed the way a result's summary is.
static double part_median(const int64_t *values, size_t count)
{
    bm_samples samples = {NULL, 0, 0};
    bm_summary summary = {0};
    double median = NAN;
    size_t i = 0;
    while (i < count && values[i] >= 0 &&
           bm_samples_push(&samples, (uint64_t)values[i]) == BM_OK) {
        i++;
    }
    if (i == count && bm_summary_compute(&samples, &summary) == BM_OK) {
        median = summary.median;
    }
    bm_samples_free(&samples);
    return median;
}

// Every roundtrip sample is its submit, gpu and delivery parts exactly, with
// one part per sample, and each printed median is its own series' median.
static void check_split(const bm_result *roundtrip)
{
    size_t count = roundtrip->samples.count;
    char *json = details_json(roundtrip);
    CHECK(json != NULL);
    int64_t *parts[3];
    static const char *const names[] = {"submit_ns", "gpu_ns", "delivery_ns"};
    static const char *const medians[] = {"submit_median_ns", "gpu_median_ns",
                                          "delivery_median_ns"};
    for (size_t s = 0; s < 3; s++) {
        parts[s] = calloc(count, sizeof *parts[s]);
        CHECK(parts[s] != NULL);
        CHECK(json != NULL && parts[s] != NULL &&
              series(json, names[s], parts[s], count) == count);
    }
    size_t mismatched = 0;
    for (size_t i = 0; parts[0] && parts[1] && parts[2] && i < count; i++) {
        int64_t sum = parts[0][i] + parts[1][i] + parts[2][i];
        mismatched += sum != (int64_t)roundtrip->samples.values[i];
    }
    CHECK(mismatched == 0);
    for (size_t s = 0; s < 3; s++) {
        if (parts[s] != NULL) {
            CHECK(param_double(roundtrip, medians[s]) ==
                  part_median(parts[s], count));
        }
        free(parts[s]);
    }
    free(json);
}

// The batch's samples are its 4096 series, the slope is the 4096 median per
// dispatch within 10 percent, and r_squared_all is the fit through every
// series point.
static void check_batch(const bm_result *batch)
{
    static const uint32_t counts[] = BM_DISPATCH_BATCH_COUNTS;
    size_t count = batch->samples.count;
    size_t points = BM_DISPATCH_BATCH_COUNT_COUNT * count;
    char *json = details_json(batch);
    int64_t *values = calloc(count, sizeof *values);
    double *x = calloc(points, sizeof *x);
    double *y = calloc(points, sizeof *y);
    CHECK(json != NULL && values != NULL && x != NULL && y != NULL);
    if (json == NULL || values == NULL || x == NULL || y == NULL) {
        free(json);
        free(values);
        free(x);
        free(y);
        return;
    }

    size_t n = 0;
    for (size_t k = 0; k < BM_DISPATCH_BATCH_COUNT_COUNT; k++) {
        char key[16];
        snprintf(key, sizeof key, "%" PRIu32, counts[k]);
        CHECK(series(json, key, values, count) == count);
        for (size_t i = 0; i < count; i++) {
            x[n] = counts[k];
            y[n] = (double)values[i];
            n++;
        }
    }
    size_t mismatched = 0;
    for (size_t i = 0; i < count; i++) {
        mismatched += (uint64_t)values[i] != batch->samples.values[i];
    }
    CHECK(mismatched == 0);

    double per_dispatch =
        batch->summary.median / counts[BM_DISPATCH_BATCH_COUNT_COUNT - 1];
    CHECK(fabs(param_double(batch, "slope_ns") - per_dispatch) <=
          0.1 * per_dispatch);

    bm_dispatch_fit all;
    CHECK(bm_dispatch_fit_line(x, y, points, &all) == BM_OK);
    CHECK(fabs(param_double(batch, "r_squared_all") - all.r_squared) < 1e-9);

    free(json);
    free(values);
    free(x);
    free(y);
}

// Without the count kernel nothing adds to the counter, so work_count reads
// what the GPU wrote, not what the host dispatched. A warmup of 0 skips the
// settle as well.
static void check_empty(void)
{
    bm_dispatch_options options = {
        .kernel = BM_DISPATCH_KERNEL_EMPTY,
        .warmup = 0,
        .samples = BM_DISPATCH_MIN_SAMPLES,
    };
    bm_result results[BM_DISPATCH_MODE_COUNT];
    char message[256];
    bm_status status =
        bm_gpu_dispatch_measure(&options, results, message, sizeof message);
    CHECK(status == BM_OK);
    if (status != BM_OK) {
        fprintf(stderr, "dispatch: %s\n",
                message[0] != '\0' ? message : bm_status_str(status));
        return;
    }
    for (size_t m = 0; m < BM_DISPATCH_MODE_COUNT; m++) {
        CHECK(results[m].samples.count == BM_DISPATCH_MIN_SAMPLES);
        CHECK(param_u64(&results[m], "work_count") == 0);
        CHECK(param_u64(&results[m], "expected_work_count") == 0);
        CHECK(param_u64(&results[m], "settle_rounds") == 0);
        CHECK(param_u64(&results[m], "errors") == 0);
        bm_result_free(&results[m]);
    }
}

// The kernel file the tests ship is the source the library compiles.
static void check_source(void)
{
    FILE *file = fopen(BM_KERNEL_PATH, "rb");
    CHECK(file != NULL);
    if (file == NULL) {
        return;
    }
    char text[4096];
    size_t length = fread(text, 1, sizeof text - 1, file);
    fclose(file);
    text[length] = '\0';
    CHECK(strcmp(text, bm_dispatch_kernel_source()) == 0);
}

// The defaults, then 100 samples of the count kernel after the settle and a
// warmup of 10. The counter proves every dispatch ran, warmup included, and no
// GPU duration may be 0, because a 0 means the timestamps saw no work. Only the
// loop counts differ from the default run.
static void check_hw(void)
{
    check_source();

    bm_dispatch_options options = bm_dispatch_options_default();
    CHECK(options.kernel == BM_DISPATCH_KERNEL_COUNT);
    CHECK(options.warmup == 100);
    CHECK(options.samples == 1000);
    options.warmup = 10;
    options.samples = 100;
    uint64_t total = options.warmup + options.samples;

    bm_result results[BM_DISPATCH_MODE_COUNT];
    char message[256];
    bm_status status =
        bm_gpu_dispatch_measure(&options, results, message, sizeof message);
    CHECK(status == BM_OK);
    if (status != BM_OK) {
        fprintf(stderr, "dispatch: %s\n",
                message[0] != '\0' ? message : bm_status_str(status));
        return;
    }

    for (size_t m = 0; m < BM_DISPATCH_MODE_COUNT; m++) {
        const bm_result *result = &results[m];
        CHECK(strcmp(result->name, bm_dispatch_mode_name((bm_dispatch_mode)m)) ==
              0);
        CHECK(result->samples.count == options.samples);
        CHECK(result->summary.n == options.samples);
        uint64_t per_sample = param_u64(result, "dispatches_per_sample");
        CHECK(param_u64(result, "work_count") == total * per_sample);
        CHECK(param_u64(result, "expected_work_count") == total * per_sample);
        CHECK(param_u64(result, "settle_rounds") > 0);
        CHECK(param_u64(result, "errors") == 0);
        for (size_t i = 0; i < result->samples.count; i++) {
            CHECK(result->samples.values[i] != 0);
        }
        CHECK(param(result, "drift") != NULL);
        int has_details =
            m == BM_DISPATCH_ROUNDTRIP || m == BM_DISPATCH_ENCODER_BATCH;
        CHECK(result->attachment_count == (has_details ? 3u : 2u));
        CHECK(result->attachments[0].key != NULL &&
              strcmp(result->attachments[0].key, "timer") == 0);
        CHECK(result->attachments[1].key != NULL &&
              strcmp(result->attachments[1].key, "clocks") == 0);
        CHECK(param_double(result, "min_region_ticks") ==
              (double)result->summary.min /
                  bm_clock_tick_ns(BM_CLOCK_ABSOLUTE));
    }
    CHECK(param_u64(&results[BM_DISPATCH_ROUNDTRIP], "dispatches_per_sample") ==
          1);
    CHECK(param_u64(&results[BM_DISPATCH_GPU], "dispatches_per_sample") == 1);
    CHECK(param_u64(&results[BM_DISPATCH_ENCODER_BATCH],
                    "dispatches_per_sample") == 1 + 16 + 256 + 4096);
    CHECK(param_u64(&results[BM_DISPATCH_BUFFER_EACH],
                    "dispatches_per_sample") == BM_DISPATCH_BUFFER_EACH_COUNT);

    // One dispatch's GPU time is a few microseconds; the CPU's path to the
    // GPU before it is tens.
    CHECK(results[BM_DISPATCH_GPU].summary.median <
          param_double(&results[BM_DISPATCH_ROUNDTRIP], "submit_median_ns"));
    check_split(&results[BM_DISPATCH_ROUNDTRIP]);
    check_batch(&results[BM_DISPATCH_ENCODER_BATCH]);

    for (size_t m = 0; m < BM_DISPATCH_MODE_COUNT; m++) {
        bm_result_free(&results[m]);
    }
    check_empty();
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        check_hw();
    } else {
        check_fit();
        check_drift();
        check_options();
    }
    if (failures != 0) {
        fprintf(stderr, "%d checks failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
