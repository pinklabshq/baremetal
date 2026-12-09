// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <libgen.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <baremetal/baremetal.h>

#include "bm_describe.h"
#include "suite.h"

const char cmd_run_summary[] =
    "run every benchmark in order and write one results file";

static void run_usage(FILE *out)
{
    fprintf(out,
            "usage: bm run all [-h | --help] [--only <name>] [--sudo-power]\n"
            "                  [--json-out <file>]\n\n"
            "%s.\n\n"
            "Runs each benchmark below one at a time, in this order, prints "
            "one line per\nbenchmark and ends with\n\n"
            "  run all benchmarks=<n> failed=<n> noisy=<true|false> "
            "wall_s=<t>\n\n"
            "A benchmark fails when its measurement returns an error or one "
            "of its results\nfails its own check: errors other than 0, "
            "validated false, or a work_count\nor end_index that differs "
            "from the expected one. noisy is true when the\n1-minute load "
            "average before the run is above %.1f, or cannot be read. When "
            "the\nload after the run is above it too, a line before the last "
            "says so. Exits 0\nwhen no benchmark failed and 1 otherwise, "
            "and 1 at once when --json-out\nnames a file that cannot be "
            "written.\n\n"
            "  --only <name>      run one benchmark\n"
            "  --sudo-power       read CPU energy and cluster frequencies with "
            "`sudo -n\n"
            "                     powermetrics` for the clocks benchmarks, "
            "which never\n"
            "                     prompts; a refusal fails them. Without it "
            "CPU energy\n"
            "                     is null with the reason \"needs "
            "--sudo-power\"\n"
            "  --json-out <file>  write every result to <file> with a run "
            "object: the\n"
            "                     start time, wall time, git describe of "
            "this build,\n"
            "                     macOS build, load average before and after, "
            "and where\n"
            "                     each benchmark's results start\n\n"
            "benchmarks:\n",
            cmd_run_summary, BM_SUITE_NOISY_LOAD);
    size_t count = 0;
    const bm_suite_entry *entries = bm_suite_entries(&count);
    for (size_t i = 0; i < count; i++) {
        fprintf(out, "  %-16s %s%s%s\n", entries[i].name,
                entries[i].measure_name, entries[i].params[0] ? " " : "",
                entries[i].params);
    }
}

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

static int usage_error(const char *message)
{
    fprintf(stderr, "bm: run: %s\n", message);
    run_usage(stderr);
    return 2;
}

// Whether a results document could be written at path: it is not a
// directory, and its directory exists and can be written. Checked before the
// run so a bad path fails at once rather than after minutes of measuring.
static int writable(const char *path)
{
    struct stat st;
    if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
        errno = EISDIR;
        return 0;
    }
    char dir[PATH_MAX];
    if (snprintf(dir, sizeof dir, "%s", path) >= (int)sizeof dir) {
        errno = ENAMETOOLONG;
        return 0;
    }
    return access(dirname(dir), W_OK | X_OK) == 0;
}

static uint64_t now_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
}

// Runs entry, appending its results to results, and fills record.
static void run_entry(const bm_suite_entry *entry,
                      const bm_suite_options *options,
                      bm_stream_results *results, bm_suite_entry_run *record)
{
    memset(record, 0, sizeof *record);
    record->name = entry->name;
    record->params = entry->params;
    record->measure_name = entry->measure_name;
    record->first = results->count;

    char message[256] = "";
    uint64_t start = now_ns();
    bm_status status = entry->run(options, results, message, sizeof message);
    record->wall_ns = now_ns() - start;
    record->count = results->count - record->first;
    record->ok = status == BM_OK;

    if (!record->ok) {
        snprintf(record->reason, sizeof record->reason, "%s%s%s",
                 message, message[0] ? ": " : "", bm_status_str(status));
        return;
    }
    if (record->count == 0) {
        record->ok = false;
        snprintf(record->reason, sizeof record->reason, "no results");
        return;
    }
    for (size_t i = record->first; i < results->count; i++) {
        if (!bm_suite_result_ok(&results->items[i], record->reason,
                                sizeof record->reason)) {
            record->ok = false;
            return;
        }
    }
}

static int write_document(const char *path, const bm_suite_run_info *run,
                          const bm_device_info *machine,
                          const bm_stream_results *results)
{
    bm_status status = bm_suite_write_json_file(path, machine, run,
                                                results->items, results->count);
    if (status == BM_ERR_WRITE) {
        int error = errno;
        fprintf(stderr, "bm: run: cannot write '%s': %s\n", path,
                strerror(error));
        return 0;
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: run: cannot write '%s': %s\n", path,
                bm_status_str(status));
        return 0;
    }
    return 1;
}

int cmd_run(int argc, char **argv)
{
    if (argc >= 1 && is_help(argv[0])) {
        run_usage(stdout);
        return EXIT_SUCCESS;
    }
    if (argc < 1 || strcmp(argv[0], "all") != 0) {
        return usage_error("expected 'all'");
    }

    bm_suite_options options = {.sudo_power = false};
    const char *only = NULL;
    const char *json_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (is_help(argv[i])) {
            run_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "--sudo-power") == 0) {
            options.sudo_power = true;
        } else if (strcmp(argv[i], "--only") == 0) {
            if (i + 1 >= argc || only != NULL) {
                return usage_error("--only needs one benchmark name");
            }
            only = argv[++i];
            if (bm_suite_find(only) == NULL) {
                fprintf(stderr, "bm: run: no benchmark named '%s'\n", only);
                run_usage(stderr);
                return 2;
            }
        } else if (strcmp(argv[i], "--json-out") == 0) {
            if (i + 1 >= argc || json_path != NULL) {
                return usage_error("--json-out needs one file");
            }
            json_path = argv[++i];
        } else {
            fprintf(stderr, "bm: run: unknown option '%s'\n", argv[i]);
            run_usage(stderr);
            return 2;
        }
    }

    if (json_path != NULL && !writable(json_path)) {
        int error = errno;
        fprintf(stderr, "bm: run: cannot write '%s': %s\n", json_path,
                strerror(error));
        return EXIT_FAILURE;
    }

    bm_device_info machine;
    bm_status status = bm_device_info_read(&machine);
    if (status != BM_OK) {
        fprintf(stderr, "bm: run: cannot read device information: %s\n",
                bm_status_str(status));
        return EXIT_FAILURE;
    }

    size_t entry_count = 0;
    const bm_suite_entry *entries = bm_suite_entries(&entry_count);
    bm_suite_entry_run *records = calloc(entry_count, sizeof *records);
    if (records == NULL) {
        fprintf(stderr, "bm: run: %s\n", bm_status_str(BM_ERR_MEMORY));
        return EXIT_FAILURE;
    }

    bm_suite_run_info run = {0};
    time_t started = time(NULL);
    struct tm utc;
    gmtime_r(&started, &utc);
    strftime(run.start_time, sizeof run.start_time, "%Y-%m-%dT%H:%M:%SZ", &utc);
    snprintf(run.git_describe, sizeof run.git_describe, "%s", BM_GIT_DESCRIBE);
    snprintf(run.macos_build, sizeof run.macos_build, "%s", machine.macos_build);
    run.load_before = bm_suite_load_now();
    run.sudo_power = options.sudo_power;
    run.only = only;
    run.entries = records;

    bm_stream_results results = {0};
    size_t failed = 0;
    uint64_t start = now_ns();
    for (size_t i = 0; i < entry_count; i++) {
        if (only != NULL && strcmp(only, entries[i].name) != 0) {
            continue;
        }
        bm_suite_entry_run *record = &records[run.entry_count++];
        run_entry(&entries[i], &options, &results, record);
        printf("run %s results=%zu ok=%s wall_s=%.1f", record->name,
               record->count, record->ok ? "true" : "false",
               (double)record->wall_ns / 1e9);
        if (!record->ok) {
            failed++;
            printf(" reason=\"%s\"", record->reason);
        }
        printf("\n");
        fflush(stdout);
    }
    run.wall_ns = now_ns() - start;
    run.load_after = bm_suite_load_now();

    int code = failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    if (json_path != NULL &&
        !write_document(json_path, &run, &machine, &results)) {
        code = EXIT_FAILURE;
    }
    if (bm_suite_noisy(run.load_after)) {
        if (run.load_after.known) {
            printf("run load_1m_after=%.2f above %.1f: the machine got busy "
                   "during the run\n",
                   run.load_after.value, BM_SUITE_NOISY_LOAD);
        } else {
            printf("run load_1m_after unknown: getloadavg failed\n");
        }
    }
    printf("run all benchmarks=%zu failed=%zu noisy=%s wall_s=%.1f\n",
           run.entry_count, failed,
           bm_suite_noisy(run.load_before) ? "true" : "false",
           (double)run.wall_ns / 1e9);
    if (fflush(stdout) != 0 || ferror(stdout)) {
        int error = errno;
        fprintf(stderr, "bm: write error: %s\n", strerror(error));
        code = EXIT_FAILURE;
    }

    bm_stream_results_free(&results);
    free(records);
    return code;
}
