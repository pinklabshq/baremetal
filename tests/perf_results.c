// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

// A long benchmark produces about 1.05 million (2^20) samples, so this accepts
// anything up to a hundred million before it refuses the count.
#define BM_MAX_SAMPLES 100000000ULL

static void usage(FILE *out)
{
    fprintf(out, "usage: perf_results --n <count> [--out <file>] [--rate] "
                 "[--timer]\n\n"
                 "Summarizes the integers 1 to <count> as one result and prints\n"
                 "the summary, so a runner can compare the statistics with\n"
                 "another implementation. With --out, writes the result as a\n"
                 "results document. --rate adds a GB/s rate for 4096 bytes per\n"
                 "sample, and --timer attaches a made-up timer object, so the\n"
                 "optional parts of a document can be checked against the\n"
                 "schema.\n");
}

static bm_status write_timer(FILE *out, const void *ctx, int indent, int depth)
{
    (void)ctx;
    int inner = indent * (depth + 1);
    int clock = indent * (depth + 2);

    if (fprintf(out,
                "{\n%*s\"cntfrq_hz\": 1000000000,\n"
                "%*s\"clocks\": {\n"
                "%*s\"cntvct_el0\": { \"tick_ns\": 1, \"min_delta_ns\": 17, "
                "\"read_cost_ns\": 8.75, \"reads\": 100000 },\n"
                "%*s\"mach_absolute_time\": { \"tick_ns\": 41.666666666666664, "
                "\"min_delta_ns\": 41.666666666666664, \"read_cost_ns\": 4.75, "
                "\"reads\": 100000 }\n"
                "%*s},\n"
                "%*s\"gpu\": { \"dispatches\": 1000, \"min_delta_ns\": 1417 }\n"
                "%*s}",
                inner, "", inner, "", clock, "", clock, "", inner, "", inner,
                "", indent * depth, "") < 0) {
        return BM_ERR_WRITE;
    }
    return BM_OK;
}

int main(int argc, char **argv)
{
    const char *out_path = NULL;
    unsigned long long count = 0;
    int have_count = 0;
    int with_rate = 0;
    int with_timer = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
            const char *text = argv[++i];
            char *end = NULL;
            errno = 0;
            count = strtoull(text, &end, 10);
            if (errno != 0 || end == text || *end != '\0' || count == 0 ||
                count > BM_MAX_SAMPLES) {
                fprintf(stderr, "perf_results: bad count '%s'\n", text);
                usage(stderr);
                return 2;
            }
            have_count = 1;
            continue;
        }
        if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
            continue;
        }
        if (strcmp(argv[i], "--rate") == 0) {
            with_rate = 1;
            continue;
        }
        if (strcmp(argv[i], "--timer") == 0) {
            with_timer = 1;
            continue;
        }
        fprintf(stderr, "perf_results: unknown option '%s'\n", argv[i]);
        usage(stderr);
        return 2;
    }

    if (!have_count) {
        usage(stderr);
        return 2;
    }

    char count_text[32];
    snprintf(count_text, sizeof count_text, "%llu", count);

    bm_result result;
    bm_result_init(&result);
    bm_status status = bm_result_set_name(&result, "integers");
    if (status == BM_OK) {
        status = bm_result_add_param(&result, "count", count_text);
    }
    for (unsigned long long value = 1; value <= count && status == BM_OK;
         value++) {
        status = bm_samples_push(&result.samples, value);
    }
    if (status == BM_OK) {
        status = bm_summary_compute(&result.samples, &result.summary);
    }
    if (status == BM_OK && with_rate) {
        bm_rate rate = {"GB/s", 4096.0, 1e9};
        status = bm_result_set_rate(&result, &rate);
    }
    if (status == BM_OK && with_timer) {
        bm_attachment timer = {"timer", write_timer, NULL, NULL};
        status = bm_result_attach(&result, &timer);
    }
    if (status != BM_OK) {
        fprintf(stderr, "perf_results: cannot build the result: %s\n",
                bm_status_str(status));
        bm_result_free(&result);
        return EXIT_FAILURE;
    }

    printf("n=%zu min=%" PRIu64 " p5=%.17g median=%.17g p95=%.17g max=%" PRIu64
           " mad=%.17g\n",
           result.summary.n, result.summary.min, result.summary.p5,
           result.summary.median, result.summary.p95, result.summary.max,
           result.summary.mad);

    int exit_code = EXIT_SUCCESS;
    if (out_path != NULL) {
        bm_device_info info;
        status = bm_device_info_read(&info);
        if (status != BM_OK) {
            fprintf(stderr, "perf_results: cannot read device information: %s\n",
                    bm_status_str(status));
            exit_code = EXIT_FAILURE;
        } else {
            status = bm_results_write_json_file(out_path, &info, &result, 1);
            if (status != BM_OK) {
                const char *reason = status == BM_ERR_WRITE
                                         ? strerror(errno)
                                         : bm_status_str(status);
                fprintf(stderr, "perf_results: cannot write '%s': %s\n",
                        out_path, reason);
                exit_code = EXIT_FAILURE;
            }
        }
    }

    bm_result_free(&result);
    return exit_code;
}
