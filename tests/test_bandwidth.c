// SPDX-License-Identifier: Apache-2.0
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

#include <baremetal/baremetal.h>

#ifndef BM_KERNEL_PATH
#define BM_KERNEL_PATH "tests/kernels/stream.metal"
#endif

#ifndef BM_BINARY
#define BM_BINARY "bm"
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

static const char *param(const bm_result *result, const char *key)
{
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            return result->params[i].value;
        }
    }
    return NULL;
}

static double param_double(const bm_result *result, const char *key)
{
    const char *value = param(result, key);
    CHECK(value != NULL);
    return value != NULL ? strtod(value, NULL) : NAN;
}

static int param_is(const bm_result *result, const char *key,
                    const char *expected)
{
    const char *value = param(result, key);
    return value != NULL && strcmp(value, expected) == 0;
}

// STREAM counts the arrays an operation names, never the line a write-allocate
// cache reads first.
static void check_bytes(void)
{
    const uint64_t mib = 1u << 20;
    CHECK(bm_stream_op_arrays(BM_STREAM_COPY) == 2);
    CHECK(bm_stream_op_arrays(BM_STREAM_SCALE) == 2);
    CHECK(bm_stream_op_arrays(BM_STREAM_ADD) == 3);
    CHECK(bm_stream_op_arrays(BM_STREAM_TRIAD) == 3);
    CHECK(bm_stream_op_arrays((bm_stream_op)4) == 0);
    CHECK(bm_stream_bytes_per_iter(BM_STREAM_COPY, 512 * mib) == 1024 * mib);
    CHECK(bm_stream_bytes_per_iter(BM_STREAM_SCALE, 8 * mib) == 16 * mib);
    CHECK(bm_stream_bytes_per_iter(BM_STREAM_ADD, 8 * mib) == 24 * mib);
    CHECK(bm_stream_bytes_per_iter(BM_STREAM_TRIAD, 512 * mib) == 1536 * mib);
    CHECK(strcmp(bm_stream_op_name(BM_STREAM_TRIAD), "triad") == 0);
    CHECK(bm_stream_op_name((bm_stream_op)4) == NULL);

    CHECK(bm_stream_gbs(273000, 1000.0) == 273.0);
    CHECK(bm_stream_gbs(1, 0.0) == 0.0);
}

// The closed form is STREAM's first iteration from a = 2, b = 2, c = 0, s = 3,
// and each operation changes its destination.
static void check_expected(void)
{
    static const double want[BM_STREAM_OP_COUNT][3] = {
        {2, 2, 2}, {2, 6, 2}, {2, 6, 8}, {30, 6, 8}};
    double a;
    double b;
    double c;
    for (int op = 0; op < BM_STREAM_OP_COUNT; op++) {
        CHECK(bm_stream_expected((bm_stream_op)op, &a, &b, &c) == BM_OK);
        CHECK(a == want[op][0] && b == want[op][1] && c == want[op][2]);
    }
    CHECK(bm_stream_expected((bm_stream_op)4, &a, &b, &c) == BM_ERR_ARG);
    CHECK(bm_stream_expected(BM_STREAM_COPY, NULL, &b, &c) == BM_ERR_ARG);
}

static void fill_result(bm_result *result, const uint64_t *samples,
                        size_t count)
{
    bm_result_init(result);
    CHECK(bm_result_set_name(result, "mem.stream.triad.cpu") == BM_OK);
    for (size_t i = 0; i < count; i++) {
        CHECK(bm_samples_push(&result->samples, samples[i]) == BM_OK);
    }
    CHECK(bm_summary_compute(&result->samples, &result->summary) == BM_OK);
}

// A triad over 1 MiB arrays moves 3 MiB; a median of 3000 ns is then
// 3145728 / 3000 = 1048.576 GB/s, and the shortest sample of 1250 ns is 30
// ticks of 41.667 ns.
static void check_describe(void)
{
    static const uint64_t samples[] = {3000, 3000, 1250, 2000, 4000,
                                       5000, 3000, 3000, 3000, 3000};
    const double tick = 125.0 / 3.0;
    bm_stream_run run = {
        .target = "cpu",
        .op = BM_STREAM_TRIAD,
        .qos = "user_interactive",
        .threads = 10,
        .array_bytes = 1u << 20,
        .element_bytes = 8,
        .clock = "cntvct_el0",
        .checksum = 44.0 * 131072,
        .expected_checksum = 44.0 * 131072,
        .tick_ns = tick,
    };

    bm_result result;
    fill_result(&result, samples, 10);
    CHECK(bm_stream_describe(&result, &run) == BM_OK);
    CHECK(param_is(&result, "bytes_per_iter", "3145728"));
    CHECK(param_is(&result, "elements", "131072"));
    CHECK(param_is(&result, "validated", "true"));
    CHECK(param_is(&result, "checksum", "5767168"));
    CHECK(param_is(&result, "expected_checksum", "5767168"));
    CHECK(param_double(&result, "median_gbs") == 1048.576);
    CHECK(param_double(&result, "fraction_of_ceiling") == 1048.576 / 273.0);
    CHECK(param_double(&result, "min_region_ticks") == 1250.0 / tick);
    CHECK(fabs(param_double(&result, "min_region_ticks") - 30.0) < 1e-9);
    CHECK(param_is(&result, "drift", "false"));
    CHECK(param_is(&result, "qos", "user_interactive"));
    CHECK(result.rate.work_per_sample == 3145728.0);
    CHECK(bm_rate_from_ns(&result.rate, result.summary.median) == 1048.576);
    bm_result_free(&result);

    // One wrong element, or checksums that differ, is a failed check.
    run.mismatches = 1;
    fill_result(&result, samples, 10);
    CHECK(bm_stream_describe(&result, &run) == BM_OK);
    CHECK(param_is(&result, "validated", "false"));
    bm_result_free(&result);
    run.mismatches = 0;
    run.checksum -= 1.0;
    fill_result(&result, samples, 10);
    CHECK(bm_stream_describe(&result, &run) == BM_OK);
    CHECK(param_is(&result, "validated", "false"));
    bm_result_free(&result);

    // The GPU records no quality of service.
    run.checksum = run.expected_checksum;
    run.qos = NULL;
    fill_result(&result, samples, 10);
    CHECK(bm_stream_describe(&result, &run) == BM_OK);
    CHECK(param(&result, "qos") == NULL);
    bm_result_free(&result);

    run.element_bytes = 3;
    fill_result(&result, samples, 10);
    CHECK(bm_stream_describe(&result, &run) == BM_ERR_ARG);
    bm_result_free(&result);
    run.element_bytes = 8;
    bm_result_init(&result);
    CHECK(bm_stream_describe(&result, &run) == BM_ERR_EMPTY);
    CHECK(bm_stream_describe(NULL, &run) == BM_ERR_ARG);
}

static void add_state(bm_cpu_cluster *cluster, const char *name, uint64_t ns)
{
    bm_clock_state *state = &cluster->states[cluster->state_count++];
    snprintf(state->name, sizeof state->name, "%s", name);
    state->residency_ns = ns;
}

static void check_clusters(void)
{
    static bm_clock_snapshot snapshot;
    memset(&snapshot, 0, sizeof snapshot);
    char active[128];
    char used[64];
    CHECK(bm_stream_clusters(&snapshot, active, sizeof active, used,
                             sizeof used) == BM_ERR_EMPTY);

    snapshot.interval_ns = 1000;
    snapshot.has_cpu_residency = 1;
    snapshot.cpu_cluster_count = 3;
    bm_cpu_cluster *e = &snapshot.cpu_clusters[0];
    bm_cpu_cluster *p0 = &snapshot.cpu_clusters[1];
    bm_cpu_cluster *p1 = &snapshot.cpu_clusters[2];
    strcpy(e->name, "ECPU");
    strcpy(p0->name, "PCPU");
    strcpy(p1->name, "PCPU1");
    add_state(e, "DOWN", 0);
    add_state(e, "IDLE", 900);
    add_state(e, "V0P6", 100);
    add_state(p0, "DOWN", 0);
    add_state(p0, "IDLE", 0);
    add_state(p0, "V18P0", 1000);
    add_state(p1, "IDLE", 500);
    add_state(p1, "V2P18", 200);
    add_state(p1, "V9P18", 300);

    CHECK(bm_stream_clusters(&snapshot, active, sizeof active, used,
                             sizeof used) == BM_OK);
    CHECK(strcmp(active, "ECPU=null,PCPU=null,PCPU1=null") == 0);
    CHECK(strcmp(used, "none") == 0);

    // Shares are of each cluster's span, which runs past the interval, so a
    // cluster busy for its whole span reads 1.00, not 1.04. The second P
    // cluster's counters stalled through 300 of its 1000 ns.
    p0->states[2].residency_ns = 1040;
    p1->states[2].residency_ns = 0;
    CHECK(bm_clocks_set_span(e, 1000) == BM_OK);
    CHECK(bm_clocks_set_span(p0, 1040) == BM_OK);
    CHECK(bm_clocks_set_span(p1, 1000) == BM_OK);
    CHECK(bm_stream_clusters(&snapshot, active, sizeof active, used,
                             sizeof used) == BM_OK);
    CHECK(strcmp(active, "ECPU=0.10,PCPU=1.00,PCPU1=0.20(stalled)") == 0);
    CHECK(strcmp(used, "PCPU") == 0);

    p0->states[2].residency_ns = 0;
    CHECK(bm_stream_clusters(&snapshot, active, sizeof active, used,
                             sizeof used) == BM_OK);
    CHECK(strcmp(used, "none") == 0);
    CHECK(bm_stream_clusters(&snapshot, active, 8, used, sizeof used) ==
          BM_ERR_RANGE);
    CHECK(bm_stream_clusters(NULL, active, sizeof active, used, sizeof used) ==
          BM_ERR_ARG);
}

// Options outside their ranges are refused before any thread, array or Metal
// object exists, so this needs no hardware.
static void check_options(void)
{
    bm_stream_options good = bm_stream_options_default();
    CHECK(good.min_array_bytes == 1u << 20);
    CHECK(good.max_array_bytes == 512u << 20);
    CHECK(good.max_threads >= 1);

    bm_stream_results results = {0};
    bm_stream_options bad = good;
    bad.min_array_bytes = 3u << 20;
    CHECK(bm_stream_cpu(&bad, &results) == BM_ERR_ARG);
    CHECK(bm_stream_gpu(&bad, &results, NULL, 0) == BM_ERR_ARG);
    bad = good;
    bad.min_array_bytes = 8u << 10;
    CHECK(bm_stream_cpu(&bad, &results) == BM_ERR_ARG);
    CHECK(bm_stream_gpu(&bad, &results, NULL, 0) == BM_ERR_ARG);
    bad = good;
    bad.max_array_bytes = good.min_array_bytes - 1;
    CHECK(bm_stream_cpu(&bad, &results) == BM_ERR_ARG);
    CHECK(bm_stream_gpu(&bad, &results, NULL, 0) == BM_ERR_ARG);
    bad = good;
    bad.max_threads = 0;
    CHECK(bm_stream_cpu(&bad, &results) == BM_ERR_ARG);
    bad.max_threads = BM_STREAM_MAX_THREADS + 1;
    CHECK(bm_stream_cpu(&bad, &results) == BM_ERR_ARG);
    bad = good;
    bad.policy.min_samples = 0;
    CHECK(bm_stream_cpu(&bad, &results) == BM_ERR_ARG);
    CHECK(bm_stream_gpu(&bad, &results, NULL, 0) == BM_ERR_ARG);
    CHECK(bm_stream_cpu(NULL, &results) == BM_ERR_ARG);
    CHECK(results.count == 0);
}

// The kernel file the tests ship is the source the library compiles.
static void check_source(void)
{
    FILE *file = fopen(BM_KERNEL_PATH, "rb");
    CHECK(file != NULL);
    if (file == NULL) {
        return;
    }
    char text[8192];
    size_t length = fread(text, 1, sizeof text - 1, file);
    fclose(file);
    text[length] = '\0';
    CHECK(strcmp(text, bm_stream_kernel_source()) == 0);
}

static int has_attachment(const bm_result *result, const char *key)
{
    for (size_t i = 0; i < result->attachment_count; i++) {
        if (strcmp(result->attachments[i].key, key) == 0) {
            return 1;
        }
    }
    return 0;
}

// Every result of a sweep at 8 MiB passed its check, carries the timer and the
// clocks, and counts the bytes of its operation.
static void check_results(const bm_stream_results *results, size_t expected,
                          const char *target)
{
    static const char *const ops[] = {"copy", "scale", "add", "triad"};
    CHECK(results->count == expected);
    for (size_t i = 0; i < results->count; i++) {
        const bm_result *result = &results->items[i];
        int op = (int)(i % BM_STREAM_OP_COUNT);
        char name[64];
        snprintf(name, sizeof name, "mem.stream.%s.%s", ops[op],
                 param(result, "target"));
        CHECK(strcmp(result->name, name) == 0);
        CHECK(strncmp(param(result, "target"), target, strlen(target)) == 0);
        CHECK(param_is(result, "array_bytes", "8388608"));
        uint64_t bytes = bm_stream_bytes_per_iter((bm_stream_op)op, 8u << 20);
        char text[24];
        snprintf(text, sizeof text, "%" PRIu64, bytes);
        CHECK(param_is(result, "bytes_per_iter", text));
        CHECK(param_is(result, "validated", "true"));
        CHECK(param_is(result, "mismatches", "0"));
        const char *checksum = param(result, "checksum");
        const char *expected_checksum = param(result, "expected_checksum");
        CHECK(checksum != NULL && expected_checksum != NULL &&
              strcmp(checksum, expected_checksum) == 0);
        CHECK(result->samples.count == 5);
        CHECK(result->summary.min > 0);
        CHECK(has_attachment(result, "timer"));
        CHECK(has_attachment(result, "clocks"));
        CHECK(result->rate.work_per_sample == (double)bytes);
        CHECK(param_double(result, "min_region_ticks") ==
              (double)result->summary.min /
                  bm_clock_tick_ns(BM_CLOCK_ABSOLUTE));
    }
}

static void check_hw(void)
{
    bm_stream_options options = bm_stream_options_default();
    options.min_array_bytes = 8u << 20;
    options.max_array_bytes = 8u << 20;
    options.max_threads = 2;
    options.background_threads = 2;
    options.policy.warmup = 1;
    options.policy.min_samples = 5;
    options.policy.max_samples = 5;
    options.policy.min_duration_ns = 0;

    bm_stream_results results = {0};
    bm_status status = bm_stream_cpu(&options, &results);
    CHECK(status == BM_OK);
    check_results(&results, 3 * BM_STREAM_OP_COUNT, "cpu");
    for (size_t i = 0; i < results.count; i++) {
        const bm_result *result = &results.items[i];
        const char *threads = i < 4 ? "1" : "2";
        CHECK(param_is(result, "threads", threads));
        CHECK(param_is(result, "qos", i < 8 ? "user_interactive"
                                             : "background"));
        CHECK(param(result, "clusters") != NULL);
    }
    bm_stream_results_free(&results);

    char message[256];
    status = bm_stream_gpu(&options, &results, message, sizeof message);
    CHECK(status == BM_OK);
    if (status != BM_OK) {
        fprintf(stderr, "gpu: %s\n",
                message[0] != '\0' ? message : bm_status_str(status));
    }
    check_results(&results, BM_STREAM_OP_COUNT, "gpu");
    for (size_t i = 0; i < results.count; i++) {
        CHECK(param_is(&results.items[i], "threads", "524288"));
        CHECK(param(&results.items[i], "qos") == NULL);
    }
    bm_stream_results_free(&results);
}

// Runs command through the shell and returns its exit status, keeping what it
// wrote to standard output and standard error in out. A minute of CPU time
// stops a command that should have refused but sweeps instead.
static int run_command(const char *command, char *out, size_t capacity)
{
    char line[1024];
    snprintf(line, sizeof line, "ulimit -t 60; %s 2>&1", command);
    FILE *pipe = popen(line, "r");
    if (pipe == NULL) {
        return -1;
    }
    size_t used = 0;
    int ch;
    while ((ch = fgetc(pipe)) != EOF) {
        if (used + 1 < capacity) {
            out[used++] = (char)ch;
        }
    }
    out[used] = '\0';
    int status = pclose(pipe);
    return status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// Usage errors exit 2 before anything is measured, a size past the
// recommended working set names it, and a run that fits succeeds.
static void check_cli(void)
{
    bm_device_info info;
    CHECK(bm_device_info_read(&info) == BM_OK);
    char working_set[32];
    snprintf(working_set, sizeof working_set, "%zu bytes",
             info.gpu_working_set_bytes);

    char out[8192];
    CHECK(run_command(BM_BINARY " mem bandwidth --max-size 64GiB", out,
                      sizeof out) == 2);
    CHECK(strstr(out, "recommended working set") != NULL);
    CHECK(strstr(out, working_set) != NULL);

    // The GPU holds three arrays and a staging copy, so the first refused
    // size is the smallest power of two past a quarter of the working set.
    uint64_t refused = 1;
    while (refused <= info.gpu_working_set_bytes / 4) {
        refused <<= 1;
    }
    char command[256];
    snprintf(command, sizeof command,
             "%s mem bandwidth --max-size %" PRIu64, BM_BINARY, refused);
    CHECK(run_command(command, out, sizeof out) == 2);
    char needs[64];
    snprintf(needs, sizeof needs, "needs 4 arrays of %" PRIu64 " bytes",
             refused);
    CHECK(strstr(out, needs) != NULL);

    // Small arrays run past the 273 GB/s ceiling from the caches, which is
    // no failure, and of two targets the last one runs.
    int code = run_command(BM_BINARY " mem bandwidth --target cpu --target gpu"
                                     " --max-size 2MiB --reps 3",
                           out, sizeof out);
    if (code != 0) {
        fprintf(stderr, "%s", out);
    }
    CHECK(code == 0);
    CHECK(strstr(out, "mem.stream.triad.gpu size=2MiB ") != NULL);
    CHECK(strstr(out, ".cpu ") == NULL);

    static const char *const usage_errors[] = {
        " mem",
        " mem latency",
        " mem bandwidth --target fpga",
        " mem bandwidth --max-size 512KiB",
        " mem bandwidth --max-size 1TB",
        " mem bandwidth --max-size",
        " mem bandwidth --sizes 1",
        " mem bandwidth --reps 0",
        " mem bandwidth --reps 100001",
        " mem bandwidth --reps 3x",
        " mem bandwidth --reps",
    };
    for (size_t i = 0; i < sizeof usage_errors / sizeof usage_errors[0];
         i++) {
        snprintf(command, sizeof command, "%s%s", BM_BINARY, usage_errors[i]);
        code = run_command(command, out, sizeof out);
        if (code != 2) {
            fprintf(stderr, "'%s' exited %d\n", command, code);
        }
        CHECK(code == 2);
    }
    CHECK(run_command(BM_BINARY " mem bandwidth --help", out, sizeof out) ==
          0);
    CHECK(strstr(out, "--max-size") != NULL);
    CHECK(strstr(out, "--reps") != NULL);
    CHECK(run_command(BM_BINARY " --help", out, sizeof out) == 0);
    CHECK(strstr(out, "  mem ") != NULL);
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        check_hw();
    } else if (argc > 1 && strcmp(argv[1], "cli") == 0) {
        check_cli();
    } else {
        check_bytes();
        check_expected();
        check_describe();
        check_clusters();
        check_options();
        check_source();
    }
    if (failures != 0) {
        fprintf(stderr, "%d checks failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
