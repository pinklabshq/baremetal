// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

// Every statistic is compared for equality: the summary promises the same
// double Python's statistics module returns, not one close to it.
static void check_equal(const char *field, double actual, double expected)
{
    if (actual != expected) {
        fprintf(stderr, "%s: expected %a (%.17g), got %a (%.17g)\n", field,
                expected, expected, actual, actual);
        failures++;
    }
}

static void check_summary(const bm_samples *samples, size_t n, uint64_t min,
                          double p5, double median, double p95, uint64_t max,
                          double mad)
{
    bm_summary summary;

    CHECK(bm_summary_compute(samples, &summary) == BM_OK);
    CHECK(summary.n == n);
    CHECK(summary.min == min);
    check_equal("p5", summary.p5, p5);
    check_equal("median", summary.median, median);
    check_equal("p95", summary.p95, p95);
    CHECK(summary.max == max);
    check_equal("mad", summary.mad, mad);
}

static void check_growth(void)
{
    bm_samples samples = {0};

    CHECK(bm_samples_push(NULL, 1) == BM_ERR_ARG);

    for (uint64_t value = 1; value <= 1000; value++) {
        CHECK(bm_samples_push(&samples, value) == BM_OK);
    }
    CHECK(samples.count == 1000);
    CHECK(samples.capacity >= samples.count);

    int ordered = 1;
    for (size_t i = 0; i < samples.count; i++) {
        if (samples.values[i] != i + 1) {
            ordered = 0;
        }
    }
    CHECK(ordered);

    bm_samples_free(&samples);
    CHECK(samples.values == NULL);
    CHECK(samples.count == 0);
    CHECK(samples.capacity == 0);

    bm_samples_free(NULL);
    bm_samples_free(&samples);
}

static void check_values(const uint64_t *values, size_t count, double p5,
                         double median, double p95, double mad)
{
    bm_samples samples = {0};
    uint64_t min = values[0];
    uint64_t max = values[0];

    for (size_t i = 0; i < count; i++) {
        CHECK(bm_samples_push(&samples, values[i]) == BM_OK);
        min = values[i] < min ? values[i] : min;
        max = values[i] > max ? values[i] : max;
    }
    check_summary(&samples, count, min, p5, median, p95, max, mad);
    bm_samples_free(&samples);
}

// Expected values are the doubles statistics.quantiles(data, n=100,
// method="inclusive")[4] and [94], statistics.median(data) and
// statistics.median([abs(x - median) for x in data]) return in Python 3.13,
// written in hex so no decimal rounding sits between them and the check.
// Blending the two neighbours in floating point instead lands one or two units
// in the last place away from some of these.
static void check_python_values(void)
{
    const uint64_t three[] = {817402642, 3, 1000000007};
    check_values(three, 3, 0x1.37d07ab99999ap+26, 0x1.85c4989000000p+29,
                 0x1.d421577400000p+29, 0x1.5c46dea000000p+27);

    const uint64_t seven[] = {548718159, 179486159, 722734650, 33809256,
                              575205150, 898671281, 725068379};
    check_values(seven, 7, 0x1.27afa1b99999ap+26, 0x1.124778f000000p+29,
                 0x1.93af8e5333333p+29, 0x1.1dd767a000000p+27);

    const uint64_t ten[] = {5568844211243, 4117503114379, 9117501486158,
                            7701363370499, 6505264867745, 1010602959098,
                            3632470671389, 2266498912591, 5806576884035,
                            1236639779439};
    check_values(ten, 10, 0x1.02fb690d3b733p+40, 0x1.19e8e95416c00p+42,
                 0x1.ed9d69ccb7dcdp+42, 0x1.ed7511cc29000p+40);

    const uint64_t near_limit[] = {1006856966266615, 522908721339135,
                                   6106885888254216, 1553018030423639,
                                   3076858103795309, 7409359882083381};
    check_values(near_limit, 6, 0x1.24cf55b23dfe8p+49, 0x1.072d90a558cc4p+51,
                 0x1.92aa010da0d6ap+52, 0x1.607116bdea59cp+50);
}

int main(void)
{
    bm_samples samples = {0};
    bm_samples empty = {0};
    bm_summary untouched;

    check_growth();
    check_python_values();

    const uint64_t one_to_hundred[100] = {
        100, 1,  99, 2,  98, 3,  97, 4,  96, 5,  95, 6,  94, 7,  93, 8,  92,
        9,   91, 10, 90, 11, 89, 12, 88, 13, 87, 14, 86, 15, 85, 16, 84, 17,
        83, 18, 82, 19, 81, 20, 80, 21, 79, 22, 78, 23, 77, 24, 76, 25, 75,
        26, 74, 27, 73, 28, 72, 29, 71, 30, 70, 31, 69, 32, 68, 33, 67, 34,
        66, 35, 65, 36, 64, 37, 63, 38, 62, 39, 61, 40, 60, 41, 59, 42, 58,
        43, 57, 44, 56, 45, 55, 46, 54, 47, 53, 48, 52, 49, 51, 50,
    };
    for (size_t i = 0; i < sizeof one_to_hundred / sizeof one_to_hundred[0];
         i++) {
        CHECK(bm_samples_push(&samples, one_to_hundred[i]) == BM_OK);
    }
    check_summary(&samples, 100, 1, 5.95, 50.5, 95.05, 100, 25.0);
    bm_samples_free(&samples);

    CHECK(bm_samples_push(&samples, 5) == BM_OK);
    CHECK(bm_samples_push(&samples, 1) == BM_OK);
    CHECK(bm_samples_push(&samples, 3) == BM_OK);
    check_summary(&samples, 3, 1, 1.2, 3.0, 4.8, 5, 2.0);
    bm_samples_free(&samples);

    CHECK(bm_samples_push(&samples, 7) == BM_OK);
    check_summary(&samples, 1, 7, 7.0, 7.0, 7.0, 7, 0.0);
    bm_samples_free(&samples);

    memset(&untouched, 0, sizeof untouched);
    untouched.n = 1234;
    CHECK(bm_summary_compute(&empty, &untouched) == BM_ERR_EMPTY);
    CHECK(untouched.n == 1234);
    CHECK(bm_summary_compute(NULL, &untouched) == BM_ERR_ARG);
    CHECK(bm_summary_compute(&empty, NULL) == BM_ERR_ARG);

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
