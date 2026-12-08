// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

// The one line the command table in main.c and the usage text below both print,
// so the two cannot drift.
const char cmd_timer_summary[] =
    "report what the CPU and GPU clocks resolve and cost";

static void timer_usage(FILE *out)
{
    fprintf(out,
            "usage: bm timer [-h | --help] [--json-out <file>]\n\n"
            "%s.\n\n"
            "Reads both CPU clocks back to back %d times each and times %d "
            "empty GPU\ndispatches, then prints what each clock resolves, what "
            "one read of it costs,\nand the finest GPU duration this machine "
            "reports, as JSON.\n\n"
            "  --json-out <file>  also write a results document to <file>,\n"
            "                     holding each clock's read costs as raw "
            "samples with\n"
            "                     the self-test on every result; standard "
            "output does\n"
            "                     not change\n",
            cmd_timer_summary, BM_TIMER_READS, BM_TIMER_GPU_DISPATCHES);
}

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

static int report_write_error(void)
{
    int error = errno;
    fprintf(stderr, "bm: write error: %s\n", strerror(error));
    return EXIT_FAILURE;
}

// Fills one result from a clock's read costs, which the result takes over, and
// attaches the self-test they were measured in and the clocks around it.
static bm_status fill_result(bm_result *result, bm_clock clock,
                             bm_samples *costs, const bm_timer_test *test,
                             const bm_clock_snapshot *snapshot)
{
    char name[64];
    snprintf(name, sizeof name, "timer.read.%s", bm_clock_name(clock));

    bm_result_init(result);
    bm_status status = bm_result_set_name(result, name);
    if (status != BM_OK) {
        return status;
    }

    result->samples = *costs;
    *costs = (bm_samples){NULL, 0, 0};

    status = bm_summary_compute(&result->samples, &result->summary);
    if (status != BM_OK) {
        return status;
    }
    status = bm_timer_attach(result, test);
    if (status != BM_OK || snapshot == NULL) {
        return status;
    }
    return bm_clocks_attach(result, snapshot);
}

static int write_document(const char *path, bm_samples *costs,
                          const bm_timer_test *test,
                          const bm_clock_snapshot *snapshot)
{
    bm_device_info machine;
    bm_status status = bm_device_info_read(&machine);
    if (status != BM_OK) {
        fprintf(stderr, "bm: timer: cannot read device information: %s\n",
                bm_status_str(status));
        return EXIT_FAILURE;
    }

    bm_result results[BM_CLOCK_COUNT];
    size_t count = 0;
    while (count < BM_CLOCK_COUNT) {
        status = fill_result(&results[count], (bm_clock)count, &costs[count],
                             test, snapshot);
        if (status != BM_OK) {
            break;
        }
        count++;
    }

    bm_status written = status;
    if (written == BM_OK) {
        written = bm_results_write_json_file(path, &machine, results, count);
    }
    for (size_t i = 0; i < count; i++) {
        bm_result_free(&results[i]);
    }

    if (written == BM_ERR_WRITE) {
        int error = errno;
        fprintf(stderr, "bm: timer: cannot write '%s': %s\n", path,
                strerror(error));
        return EXIT_FAILURE;
    }
    if (written != BM_OK) {
        fprintf(stderr, "bm: timer: cannot write '%s': %s\n", path,
                bm_status_str(written));
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int cmd_timer(int argc, char **argv)
{
    const char *json_path = NULL;
    int code = EXIT_FAILURE;

    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            timer_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "--json-out") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "bm: timer: --json-out needs a file\n");
                timer_usage(stderr);
                return 2;
            }
            if (json_path != NULL) {
                fprintf(stderr, "bm: timer: --json-out given more than once\n");
                timer_usage(stderr);
                return 2;
            }
            json_path = argv[++i];
            continue;
        }
        fprintf(stderr, "bm: timer: unknown option '%s'\n", argv[i]);
        timer_usage(stderr);
        return 2;
    }

    // A clock's read costs are kept only when a document will carry them, so a
    // plain run holds no sample set at all.
    bm_samples costs[BM_CLOCK_COUNT];
    memset(&costs, 0, sizeof costs);
    bm_timer_test test;
    char message[256];

    // The snapshot brackets both halves of the test, and is taken only when a
    // document will carry it.
    bm_clocks_mark mark;
    int marked = json_path != NULL && bm_clocks_begin(&mark) == BM_OK;
    bm_clock_snapshot snapshot;
    int snapped = 0;

    bm_status status = bm_timer_measure(&test, json_path != NULL ? costs : NULL);
    if (status != BM_OK) {
        fprintf(stderr, "bm: timer: cannot measure the clocks: %s\n",
                bm_status_str(status));
        goto done;
    }

    status = bm_timer_measure_gpu(&test, message, sizeof message);
    if (marked) {
        marked = 0;
        snapped = bm_clocks_end(&mark, &snapshot) == BM_OK;
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: timer: cannot measure the GPU: %s\n",
                message[0] != '\0' ? message : bm_status_str(status));
        goto done;
    }

    status = bm_timer_write_json(stdout, &test, 2, 0);
    if (status == BM_ERR_WRITE) {
        code = report_write_error();
        goto done;
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: timer: cannot write the self-test: %s\n",
                bm_status_str(status));
        goto done;
    }
    if (fputs("\n", stdout) < 0 || fflush(stdout) != 0 || ferror(stdout)) {
        code = report_write_error();
        goto done;
    }

    code = EXIT_SUCCESS;
    if (json_path != NULL) {
        code = write_document(json_path, costs, &test,
                              snapped ? &snapshot : NULL);
    }

done:
    if (marked) {
        bm_clocks_discard(&mark);
    }
    for (int i = 0; i < BM_CLOCK_COUNT; i++) {
        bm_samples_free(&costs[i]);
    }
    return code;
}
