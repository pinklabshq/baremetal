// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <baremetal/baremetal.h>
#include <baremetal/clocks.h>
#include <baremetal/cpu_cache.h>
#include <baremetal/dispatch.h>
#include <baremetal/gpu_cache.h>

#include "suite.h"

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
        .load_1m_before = 2.5,
        .load_1m_after = 1.25,
        .noisy = true,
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

    run.load_1m_after = 0.0 / 0.0;
    out = open_memstream(&text, &size);
    CHECK(bm_suite_write_run_json(out, &run, 2, 1) == BM_ERR_NONFINITE);
    fclose(out);
    free(text);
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

int main(void)
{
    test_registry();
    test_result_checks();
    test_run_json();
    test_document();
    return failures == 0 ? 0 : 1;
}
