// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>
#include <baremetal/dispatch.h>
#include <baremetal/timing.h>

// The one line the command table and the usage text below both print, so the
// two cannot drift.
const char cmd_gpu_dispatch_summary[] =
    "time a dispatch four ways and split the roundtrip";

static void dispatch_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu dispatch [--kernel empty|count] [--warmup <n>]\n"
            "                       [--samples <n>] [--json-out <file>]\n\n"
            "%s.\n\n"
            "Each dispatch is one threadgroup of 32 threads, timed on the\n"
            "mach_absolute_time clock:\n"
            "  roundtrip      one per command buffer, commit to completion\n"
            "                 handler, split into submit, gpu and delivery\n"
            "  gpu            GPUEndTime minus GPUStartTime of such buffers\n"
            "  encoder_batch  1, 16, 256 and 4096 dispatches in one encoder;\n"
            "                 the per-dispatch cost is the slope of GPU time\n"
            "                 over the count\n"
            "  buffer_each    %d buffers of one dispatch, committed back to\n"
            "                 back, timed to the handler of the last\n\n"
            "  --kernel <k>       empty, or count (the default), whose thread 0\n"
            "                     adds 1 to a counter read back as work_count\n"
            "  --warmup <n>       untimed rounds before each mode (100); any\n"
            "                     value above 0 also runs the mode for 500 ms\n"
            "                     first so the GPU's clock settles, outside the\n"
            "                     clocks a document records, and 0 skips that\n"
            "                     settle as well\n"
            "  --samples <n>      samples per mode, at least %d (1000)\n"
            "  --json-out <file>  also write a results document to <file>\n\n"
            "Exits 0, 1 when a command buffer failed or the count kernel's\n"
            "counter does not match the dispatches that ran, or 2 for a usage\n"
            "error.\n",
            cmd_gpu_dispatch_summary, BM_DISPATCH_BUFFER_EACH_COUNT,
            BM_DISPATCH_MIN_SAMPLES);
}

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

static int parse_count(const char *text, uint32_t low, uint32_t *value)
{
    char *end = NULL;
    errno = 0;
    unsigned long parsed = strtoul(text, &end, 10);
    if (text[0] == '-' || end == text || *end != '\0' || errno != 0 ||
        parsed < low || parsed > 1000000) {
        return 0;
    }
    *value = (uint32_t)parsed;
    return 1;
}

static const char *param(const bm_result *result, const char *key)
{
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            return result->params[i].value;
        }
    }
    return "";
}

static double param_double(const bm_result *result, const char *key)
{
    return strtod(param(result, key), NULL);
}

static void print_result(const bm_result *result, bm_dispatch_mode mode)
{
    const bm_summary *s = &result->summary;
    printf("%s n=%zu median_ns=%.1f p5_ns=%.1f p95_ns=%.1f mad_ns=%.1f "
           "drift=%s",
           result->name, s->n, s->median, s->p5, s->p95, s->mad,
           param(result, "drift"));
    if (mode == BM_DISPATCH_ROUNDTRIP) {
        printf(" submit_ns=%.1f gpu_ns=%.1f delivery_ns=%.1f",
               param_double(result, "submit_median_ns"),
               param_double(result, "gpu_median_ns"),
               param_double(result, "delivery_median_ns"));
    } else if (mode == BM_DISPATCH_ENCODER_BATCH) {
        printf(" slope_ns=%.2f intercept_ns=%.1f r_squared=%.5f "
               "r_squared_all=%.5f",
               param_double(result, "slope_ns"),
               param_double(result, "intercept_ns"),
               param_double(result, "r_squared"),
               param_double(result, "r_squared_all"));
    }
    if (mode == BM_DISPATCH_ENCODER_BATCH || mode == BM_DISPATCH_BUFFER_EACH) {
        printf(" per_dispatch_ns=%.1f",
               param_double(result, "per_dispatch_median_ns"));
    }
    printf(" min_region_ticks=%.1f work_count=%s errors=%s\n",
           param_double(result, "min_region_ticks"),
           param(result, "work_count"), param(result, "errors"));
}

static int write_document(const char *path, const bm_result *results)
{
    bm_device_info machine;
    bm_status status = bm_device_info_read(&machine);
    if (status != BM_OK) {
        fprintf(stderr, "bm: gpu dispatch: cannot read device information: "
                        "%s\n",
                bm_status_str(status));
        return EXIT_FAILURE;
    }
    status = bm_results_write_json_file(path, &machine, results,
                                        BM_DISPATCH_MODE_COUNT);
    if (status == BM_ERR_WRITE) {
        int error = errno;
        fprintf(stderr, "bm: gpu dispatch: cannot write '%s': %s\n", path,
                strerror(error));
        return EXIT_FAILURE;
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: gpu dispatch: cannot write '%s': %s\n", path,
                bm_status_str(status));
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int cmd_gpu_dispatch(int argc, char **argv)
{
    bm_dispatch_options options = bm_dispatch_options_default();
    const char *json_path = NULL;

    for (int i = 0; i < argc; i += 2) {
        if (is_help(argv[i])) {
            dispatch_usage(stdout);
            return EXIT_SUCCESS;
        }
        const char *option = argv[i];
        const char *value = i + 1 < argc ? argv[i + 1] : NULL;
        int ok = value != NULL;
        if (strcmp(option, "--kernel") == 0) {
            if (ok && strcmp(value, "empty") == 0) {
                options.kernel = BM_DISPATCH_KERNEL_EMPTY;
            } else if (ok && strcmp(value, "count") == 0) {
                options.kernel = BM_DISPATCH_KERNEL_COUNT;
            } else {
                ok = 0;
            }
        } else if (strcmp(option, "--warmup") == 0) {
            ok = ok && parse_count(value, 0, &options.warmup);
        } else if (strcmp(option, "--samples") == 0) {
            ok = ok && parse_count(value, BM_DISPATCH_MIN_SAMPLES,
                                  &options.samples);
        } else if (strcmp(option, "--json-out") == 0) {
            json_path = value;
        } else {
            fprintf(stderr, "bm: gpu dispatch: unknown option '%s'\n", option);
            dispatch_usage(stderr);
            return 2;
        }
        if (!ok) {
            fprintf(stderr, "bm: gpu dispatch: bad value for %s\n", option);
            dispatch_usage(stderr);
            return 2;
        }
    }

    bm_result results[BM_DISPATCH_MODE_COUNT];
    char message[512];
    bm_status status =
        bm_gpu_dispatch_measure(&options, results, message, sizeof message);
    if (status != BM_OK) {
        fprintf(stderr, "bm: gpu dispatch: %s: %s\n",
                message[0] != '\0' ? message : "cannot measure",
                bm_status_str(status));
        return EXIT_FAILURE;
    }

    int code = EXIT_SUCCESS;
    for (size_t m = 0; m < BM_DISPATCH_MODE_COUNT; m++) {
        const bm_result *result = &results[m];
        print_result(result, (bm_dispatch_mode)m);
        if (strcmp(param(result, "errors"), "0") != 0) {
            fprintf(stderr, "bm: gpu dispatch: %s: %s command buffers failed\n",
                    result->name, param(result, "errors"));
            code = EXIT_FAILURE;
        }
        if (strcmp(param(result, "work_count"),
                   param(result, "expected_work_count")) != 0) {
            fprintf(stderr,
                    "bm: gpu dispatch: %s: work_count %s, expected %s\n",
                    result->name, param(result, "work_count"),
                    param(result, "expected_work_count"));
            code = EXIT_FAILURE;
        }
    }
    if (fflush(stdout) != 0 || ferror(stdout)) {
        int error = errno;
        fprintf(stderr, "bm: write error: %s\n", strerror(error));
        code = EXIT_FAILURE;
    }

    if (json_path != NULL && write_document(json_path, results) != 0) {
        code = EXIT_FAILURE;
    }
    for (size_t m = 0; m < BM_DISPATCH_MODE_COUNT; m++) {
        bm_result_free(&results[m]);
    }
    return code;
}
