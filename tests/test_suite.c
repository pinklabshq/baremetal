// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include <baremetal/baremetal.h>
#include <baremetal/clocks.h>
#include <baremetal/cpu_cache.h>
#include <baremetal/dispatch.h>
#include <baremetal/gpu_cache.h>

#include "suite.h"

extern char **environ;

#define SKIP 77

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

// The measurements of the dispatch, bandwidth, cache and clocks code, the
// only functions a registry entry may name.
static const struct {
    const char *name;
    bm_suite_fn fn;
} measurements[] = {
    {"bm_gpu_dispatch_measure", (bm_suite_fn)bm_gpu_dispatch_measure},
    {"bm_stream_cpu", (bm_suite_fn)bm_stream_cpu},
    {"bm_stream_gpu", (bm_suite_fn)bm_stream_gpu},
    {"bm_cpu_chase_measure", (bm_suite_fn)bm_cpu_chase_measure},
    {"bm_gpu_chase_measure", (bm_suite_fn)bm_gpu_chase_measure},
    {"bm_clocks_begin", (bm_suite_fn)bm_clocks_begin},
};

#define MEASUREMENT_COUNT (sizeof measurements / sizeof measurements[0])

static void test_registry(void)
{
    size_t count = 0;
    const bm_suite_entry *entries = bm_suite_entries(&count);
    CHECK(entries != NULL);
    CHECK(count > 0);

    int used[MEASUREMENT_COUNT] = {0};
    for (size_t i = 0; i < count; i++) {
        const bm_suite_entry *e = &entries[i];
        CHECK(e->name != NULL && e->name[0] != '\0');
        CHECK(e->params != NULL);
        CHECK(e->run != NULL);
        for (size_t j = 0; j < i; j++) {
            if (strcmp(entries[j].name, e->name) == 0) {
                fprintf(stderr, "name %s repeats\n", e->name);
                failures++;
            }
        }
        CHECK(bm_suite_find(e->name) == e);

        int found = 0;
        for (size_t m = 0; m < MEASUREMENT_COUNT; m++) {
            if (e->measure == measurements[m].fn) {
                CHECK(strcmp(e->measure_name, measurements[m].name) == 0);
                used[m] = 1;
                found = 1;
            }
        }
        if (!found) {
            fprintf(stderr, "%s points at no known measurement\n", e->name);
            failures++;
        }
    }
    for (size_t m = 0; m < MEASUREMENT_COUNT; m++) {
        if (!used[m]) {
            fprintf(stderr, "no entry runs %s\n", measurements[m].name);
            failures++;
        }
    }
    CHECK(bm_suite_find("no.such.benchmark") == NULL);
    CHECK(bm_suite_find(NULL) == NULL);
}

static void result_with(bm_result *result, const char *key, const char *value,
                        const char *key2, const char *value2)
{
    bm_result_init(result);
    bm_result_set_name(result, "r");
    if (key != NULL) {
        bm_result_add_param(result, key, value);
    }
    if (key2 != NULL) {
        bm_result_add_param(result, key2, value2);
    }
}

static int ok_with(const char *key, const char *value, const char *key2,
                   const char *value2, char *why, size_t why_size)
{
    bm_result result;
    result_with(&result, key, value, key2, value2);
    int ok = bm_suite_result_ok(&result, why, why_size);
    bm_result_free(&result);
    return ok;
}

static void test_result_checks(void)
{
    char why[128];
    CHECK(ok_with(NULL, NULL, NULL, NULL, why, sizeof why));
    CHECK(why[0] == '\0');
    CHECK(ok_with("errors", "0", "validated", "true", why, sizeof why));
    CHECK(!ok_with("errors", "2", NULL, NULL, why, sizeof why));
    CHECK(strcmp(why, "r: errors 2") == 0);
    CHECK(!ok_with("validated", "false", NULL, NULL, why, sizeof why));
    CHECK(strcmp(why, "r: validated false") == 0);
    CHECK(ok_with("work_count", "1100", "expected_work_count", "1100", why,
                  sizeof why));
    CHECK(!ok_with("work_count", "1099", "expected_work_count", "1100", why,
                   sizeof why));
    CHECK(strcmp(why, "r: work_count 1099, expected 1100") == 0);
    CHECK(!ok_with("end_index", "7", "expected_end_index", "8", why,
                   sizeof why));
    CHECK(ok_with("end_index", "7", NULL, NULL, why, sizeof why));
    CHECK(!bm_suite_result_ok(NULL, NULL, 0));
}

static void test_run_json(void)
{
    bm_suite_entry_run entries[2] = {
        {.name = "a", .params = "", .measure_name = "f", .first = 0,
         .count = 3, .wall_ns = 5, .ok = true},
        {.name = "b", .params = "k=v", .measure_name = "g", .first = 3,
         .count = 0, .wall_ns = 7, .ok = false},
    };
    snprintf(entries[1].reason, sizeof entries[1].reason, "says \"no\"");
    bm_suite_run_info run = {
        .start_time = "2026-12-09T13:20:05Z",
        .wall_ns = 12,
        .git_describe = "abc1234-dirty",
        .macos_build = "26B123",
        .load_before = {.known = true, .value = 2.5},
        .load_after = {.known = true, .value = 1.25},
        .sudo_power = false,
        .only = NULL,
        .entries = entries,
        .entry_count = 2,
    };
    static const char expected[] =
        "{\n"
        "    \"start_time\": \"2026-12-09T13:20:05Z\",\n"
        "    \"wall_ns\": 12,\n"
        "    \"git_describe\": \"abc1234-dirty\",\n"
        "    \"macos_build\": \"26B123\",\n"
        "    \"load_1m_before\": 2.5,\n"
        "    \"load_1m_after\": 1.25,\n"
        "    \"noisy\": true,\n"
        "    \"noisy_reason\": \"1-minute load 2.50 above 2.0\",\n"
        "    \"noisy_after\": false,\n"
        "    \"sudo_power\": false,\n"
        "    \"only\": null,\n"
        "    \"entries\": [\n"
        "      {\n"
        "        \"name\": \"a\",\n"
        "        \"params\": \"\",\n"
        "        \"measure\": \"f\",\n"
        "        \"first\": 0,\n"
        "        \"count\": 3,\n"
        "        \"wall_ns\": 5,\n"
        "        \"ok\": true,\n"
        "        \"reason\": null\n"
        "      },\n"
        "      {\n"
        "        \"name\": \"b\",\n"
        "        \"params\": \"k=v\",\n"
        "        \"measure\": \"g\",\n"
        "        \"first\": 3,\n"
        "        \"count\": 0,\n"
        "        \"wall_ns\": 7,\n"
        "        \"ok\": false,\n"
        "        \"reason\": \"says \\\"no\\\"\"\n"
        "      }\n"
        "    ]\n"
        "  }";
    char *text = NULL;
    size_t size = 0;
    FILE *out = open_memstream(&text, &size);
    CHECK(bm_suite_write_run_json(out, &run, 2, 1) == BM_OK);
    fclose(out);
    if (strcmp(text, expected) != 0) {
        fprintf(stderr, "run object:\n%s\n", text);
        failures++;
    }
    free(text);

    run.entry_count = 0;
    out = open_memstream(&text, &size);
    CHECK(bm_suite_write_run_json(out, &run, 2, 1) == BM_OK);
    fclose(out);
    CHECK(strstr(text, "\"entries\": []\n  }") != NULL);
    free(text);

    run.load_before = (bm_suite_load){.known = true, .value = 1.5};
    run.load_after = (bm_suite_load){.known = true, .value = 4.0};
    out = open_memstream(&text, &size);
    CHECK(bm_suite_write_run_json(out, &run, 2, 1) == BM_OK);
    fclose(out);
    CHECK(strstr(text, "\"noisy\": false,\n    \"noisy_reason\": null,\n"
                       "    \"noisy_after\": true,\n") != NULL);
    free(text);

    run.load_before = (bm_suite_load){.known = false};
    out = open_memstream(&text, &size);
    CHECK(bm_suite_write_run_json(out, &run, 2, 1) == BM_OK);
    fclose(out);
    CHECK(strstr(text, "\"load_1m_before\": null,\n") != NULL);
    CHECK(strstr(text, "\"noisy\": true,\n    \"noisy_reason\": \"the "
                       "1-minute load average could not be read\",\n") !=
          NULL);
    free(text);

    run.load_after = (bm_suite_load){.known = true, .value = 0.0 / 0.0};
    out = open_memstream(&text, &size);
    CHECK(bm_suite_write_run_json(out, &run, 2, 1) == BM_ERR_NONFINITE);
    fclose(out);
    free(text);
}

// The plan's rule: noisy above a 1-minute load of 2.0, not at it, and noisy
// whenever the load cannot be read.
static void test_noisy(void)
{
    CHECK(BM_SUITE_NOISY_LOAD == 2.0);
    CHECK(!bm_suite_noisy((bm_suite_load){.known = true, .value = 0.0}));
    CHECK(!bm_suite_noisy((bm_suite_load){.known = true, .value = 1.99}));
    CHECK(!bm_suite_noisy((bm_suite_load){.known = true, .value = 2.0}));
    CHECK(bm_suite_noisy((bm_suite_load){.known = true, .value = 2.01}));
    CHECK(bm_suite_noisy((bm_suite_load){.known = true, .value = 14.0}));
    CHECK(bm_suite_noisy((bm_suite_load){.known = false, .value = 0.0}));
    bm_suite_load now = bm_suite_load_now();
    CHECK(now.known && now.value >= 0.0);
}

static void test_document(void)
{
    bm_device_info machine;
    if (bm_device_info_read(&machine) != BM_OK) {
        fprintf(stderr, "cannot read device information\n");
        failures++;
        return;
    }
    bm_result result;
    bm_result_init(&result);
    bm_result_set_name(&result, "x");
    bm_samples_push(&result.samples, 3);
    bm_summary_compute(&result.samples, &result.summary);
    bm_suite_entry_run entry = {.name = "x", .params = "", .measure_name = "f",
                                .count = 1, .ok = true};
    bm_suite_run_info run = {.start_time = "t", .git_describe = "d",
                             .macos_build = "b", .entries = &entry,
                             .entry_count = 1};

    char path[] = "/tmp/bm-suite-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    close(fd);
    CHECK(bm_suite_write_json_file(path, &machine, &run, &result, 1) == BM_OK);
    bm_result_free(&result);

    FILE *in = fopen(path, "r");
    char head[64] = "";
    CHECK(in != NULL && fread(head, 1, sizeof head - 1, in) > 0);
    if (in != NULL) {
        fclose(in);
    }
    CHECK(strncmp(head, "{\n  \"schema_version\": 1,\n  \"run\": {\n", 36) == 0);
    unlink(path);

    CHECK(bm_suite_write_json_file("/nonexistent/dir/x.json", &machine, &run,
                                   NULL, 0) == BM_ERR_WRITE);
}

// Runs argv with standard output into *out, which the caller frees, and
// returns the exit status, or -1 when it could not run.
static int run_capture(char *const argv[], char **out)
{
    int pipe_fds[2];
    if (pipe(pipe_fds) != 0) {
        return -1;
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, pipe_fds[0]);
    pid_t pid;
    int spawned = posix_spawn(&pid, argv[0], &actions, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    close(pipe_fds[1]);

    size_t size = 0;
    FILE *memory = open_memstream(out, &size);
    char buffer[65536];
    ssize_t n;
    while ((n = read(pipe_fds[0], buffer, sizeof buffer)) > 0) {
        fwrite(buffer, 1, (size_t)n, memory);
    }
    fclose(memory);
    close(pipe_fds[0]);
    if (spawned != 0) {
        return -1;
    }
    int status;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static int has_jsonschema(void)
{
    char *argv[] = {BM_PYTHON, "-c", "import jsonschema", NULL};
    char *out = NULL;
    int code = run_capture(argv, &out);
    free(out);
    return code == 0;
}

static int test_fixtures(void)
{
    if (!has_jsonschema()) {
        fprintf(stderr, "skipped: %s has no jsonschema\n", BM_PYTHON);
        return SKIP;
    }
    static const struct {
        const char *file;
        int code;
        const char *expect;
    } cases[] = {
        {"valid.json", 0, "ok "},
        {"missing-samples.json", 1,
         "$.results[1]: 'samples_ns' is a required property"},
        {"median-mismatch.json", 1, "$.results[1].summary.median: "},
        {"bandwidth-300.json", 1,
         "$.results[1].rate.median: 300.0 GB/s exceeds 273 GB/s"},
        {"gpu-frequency.json", 1,
         "$.results[0].clocks.gpu_mhz_mean: 1600.0 MHz exceeds the top "
         "P-state, 1578 MHz"},
        {"rate-mismatch.json", 1, "$.results[1].rate.p95: "},
        {"run-tiling.json", 1, "$.run.entries[1].first: 2 but"},
        {"noisy-mismatch.json", 1,
         "$.run.noisy: False but load_1m_before 5.0 makes it True"},
        {"rate-null.json", 1, "$.results[1].rate: null on a bandwidth result"},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char path[1024];
        snprintf(path, sizeof path, "%s/tests/fixtures/results/%s",
                 BM_SOURCE_DIR, cases[i].file);
        char *argv[] = {BM_PYTHON, BM_SOURCE_DIR "/tools/validate_results.py",
                        path, NULL};
        char *out = NULL;
        int code = run_capture(argv, &out);
        if (code != cases[i].code || strstr(out, cases[i].expect) == NULL) {
            fprintf(stderr, "%s: exit %d, expected %d and '%s' in:\n%s",
                    cases[i].file, code, cases[i].code, cases[i].expect, out);
            failures++;
        }
        free(out);
    }
    return failures == 0 ? 0 : 1;
}

static int test_hw(void)
{
    if (!has_jsonschema()) {
        fprintf(stderr, "skipped: %s has no jsonschema\n", BM_PYTHON);
        return SKIP;
    }
    char path[] = "/tmp/bm-suite-run-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    close(fd);
    char *run[] = {BM_BINARY, "run", "all", "--only", "clocks.idle",
                   "--json-out", path, NULL};
    char *out = NULL;
    CHECK(run_capture(run, &out) == 0);
    CHECK(strstr(out, "run all benchmarks=1 failed=0 ") != NULL);
    free(out);
    char *validate[] = {BM_PYTHON, BM_SOURCE_DIR "/tools/validate_results.py",
                        path, NULL};
    CHECK(run_capture(validate, &out) == 0);
    CHECK(strstr(out, "ok ") != NULL);
    free(out);
    unlink(path);

    char *bad[] = {BM_BINARY, "run", "all", "--only", "no.such", NULL};
    CHECK(run_capture(bad, &out) == 2);
    free(out);

    char *unwritable[] = {BM_BINARY, "run", "all", "--only", "clocks.idle",
                          "--json-out", "/nonexistent/dir/x.json", NULL};
    CHECK(run_capture(unwritable, &out) == 1);
    CHECK(out[0] == '\0');
    free(out);
    return failures == 0 ? 0 : 1;
}

// docs/results.md is the table tools/results_table.py prints for the committed
// results file, followed by a section written by hand. Fails when the script
// or the results file changed and the document was not regenerated.
static int test_table(void)
{
    char *argv[] = {BM_PYTHON, BM_SOURCE_DIR "/tools/results_table.py",
                    BM_RESULTS_FILE, NULL};
    char *table = NULL;
    CHECK(run_capture(argv, &table) == 0);

    FILE *f = fopen(BM_SOURCE_DIR "/docs/results.md", "rb");
    CHECK(f != NULL);
    if (f == NULL) {
        free(table);
        return 1;
    }
    char *doc = NULL;
    size_t size = 0;
    FILE *memory = open_memstream(&doc, &size);
    char buffer[65536];
    size_t n;
    while ((n = fread(buffer, 1, sizeof buffer, f)) > 0) {
        fwrite(buffer, 1, n, memory);
    }
    fclose(memory);
    fclose(f);

    size_t length = strlen(table);
    CHECK(length > 0);
    CHECK(size >= length && memcmp(doc, table, length) == 0);
    CHECK(strncmp(doc + (size >= length ? length : 0), "\n## ", 4) == 0);
    if (failures != 0) {
        fprintf(stderr, "docs/results.md does not start with the output of "
                        "tools/results_table.py %s: rerun it\n",
                BM_RESULTS_FILE);
    }
    free(doc);
    free(table);
    return failures == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "fixtures") == 0) {
        return test_fixtures();
    }
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return test_hw();
    }
    if (argc > 1 && strcmp(argv[1], "table") == 0) {
        return test_table();
    }
    test_registry();
    test_result_checks();
    test_run_json();
    test_noisy();
    test_document();
    return failures == 0 ? 0 : 1;
}
