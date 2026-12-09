// SPDX-License-Identifier: Apache-2.0
#include "suite.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <baremetal/clocks.h>
#include <baremetal/cpu_cache.h>
#include <baremetal/dispatch.h>
#include <baremetal/gpu_cache.h>

#include "json_write.h"

#define CLOCKS_INTERVAL_MS 1000u

static void set_message(char *message, size_t size, const char *text)
{
    if (message != NULL && size > 0) {
        snprintf(message, size, "%s", text);
    }
}

// Moves results[0..count) into out, releasing whatever does not fit.
static bm_status append_all(bm_result *results, size_t count,
                            bm_stream_results *out)
{
    bm_status status = BM_OK;
    for (size_t i = 0; i < count; i++) {
        if (status == BM_OK) {
            status = bm_stream_results_append(out, &results[i]);
        }
        bm_result_free(&results[i]);
    }
    return status;
}

static void sleep_ms(uint32_t ms)
{
    struct timespec left = {ms / 1000, (long)(ms % 1000) * 1000000L};
    while (nanosleep(&left, &left) != 0 && errno == EINTR) {
    }
}

// One clocks snapshot over CLOCKS_INTERVAL_MS, idle or under the built-in GPU
// load, recorded as bm clocks --json-out records it.
static bm_status run_clocks(const bm_suite_options *options, bool load,
                            bm_stream_results *out, char *message,
                            size_t message_size)
{
    bm_gpu_load *gpu_load = NULL;
    if (load) {
        bm_status created = bm_gpu_load_create(&gpu_load, message, message_size);
        if (created != BM_OK) {
            return created;
        }
    }

    bm_power_run power_run;
    if (options->sudo_power) {
        bm_status started = bm_power_start(CLOCKS_INTERVAL_MS, &power_run,
                                           message, message_size);
        if (started != BM_OK) {
            bm_gpu_load_free(gpu_load);
            return started;
        }
    }

    bm_clocks_mark mark;
    bm_status status = bm_clocks_begin(&mark);
    bm_clock_snapshot snapshot;
    if (status == BM_OK) {
        bm_status loaded = BM_OK;
        if (load) {
            loaded =
                bm_gpu_load_run(gpu_load, (uint64_t)CLOCKS_INTERVAL_MS * 1000000u);
        } else {
            sleep_ms(CLOCKS_INTERVAL_MS);
        }
        status = bm_clocks_end(&mark, &snapshot);
        if (status == BM_OK && loaded != BM_OK) {
            set_message(message, message_size, "the GPU load failed");
            status = loaded;
        }
    }
    bm_gpu_load_free(gpu_load);

    if (options->sudo_power) {
        bm_cpu_power power;
        char reason[256] = "";
        bm_status finished =
            bm_power_finish(&power_run, &power, reason, sizeof reason);
        if (status == BM_OK && finished != BM_OK) {
            set_message(message, message_size, reason);
            status = finished;
        }
        if (status == BM_OK) {
            bm_clocks_set_cpu_power(&snapshot, &power);
        }
    }
    if (status != BM_OK) {
        return status;
    }

    char interval[16];
    snprintf(interval, sizeof interval, "%u", CLOCKS_INTERVAL_MS);
    bm_result result;
    bm_result_init(&result);
    status = bm_result_set_name(&result, load ? "clocks.load.gpu" : "clocks.idle");
    if (status == BM_OK) {
        status = bm_result_add_param(&result, "interval_ms", interval);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(&result, "load", load ? "gpu" : "none");
    }
    if (status == BM_OK) {
        status = bm_result_add_param(&result, "sudo_power",
                                     options->sudo_power ? "true" : "false");
    }
    if (status == BM_OK) {
        status = bm_samples_push(&result.samples, snapshot.interval_ns);
    }
    if (status == BM_OK) {
        status = bm_summary_compute(&result.samples, &result.summary);
    }
    if (status == BM_OK) {
        status = bm_clocks_attach(&result, &snapshot);
    }
    if (status != BM_OK) {
        bm_result_free(&result);
        return status;
    }
    return append_all(&result, 1, out);
}

static bm_status run_clocks_idle(const bm_suite_options *options,
                                 bm_stream_results *out, char *message,
                                 size_t message_size)
{
    return run_clocks(options, false, out, message, message_size);
}

static bm_status run_clocks_load(const bm_suite_options *options,
                                 bm_stream_results *out, char *message,
                                 size_t message_size)
{
    return run_clocks(options, true, out, message, message_size);
}

static bm_status run_dispatch(const bm_suite_options *options,
                              bm_stream_results *out, char *message,
                              size_t message_size)
{
    (void)options;
    bm_dispatch_options dispatch = bm_dispatch_options_default();
    bm_result results[BM_DISPATCH_MODE_COUNT];
    bm_status status =
        bm_gpu_dispatch_measure(&dispatch, results, message, message_size);
    if (status != BM_OK) {
        return status;
    }
    return append_all(results, BM_DISPATCH_MODE_COUNT, out);
}

static bm_status run_stream_gpu(const bm_suite_options *options,
                                bm_stream_results *out, char *message,
                                size_t message_size)
{
    (void)options;
    bm_stream_options stream = bm_stream_options_default();
    return bm_stream_gpu(&stream, out, message, message_size);
}

static bm_status run_stream_cpu(const bm_suite_options *options,
                                bm_stream_results *out, char *message,
                                size_t message_size)
{
    (void)options;
    (void)message;
    (void)message_size;
    bm_stream_options stream = bm_stream_options_default();
    return bm_stream_cpu(&stream, out);
}

static bm_status run_chase(bm_chase_core core, bm_stream_results *out)
{
    bm_chase_options chase = bm_chase_options_default();
    chase.core = core;
    bm_chase_sweep sweep = {0};
    bm_status status = bm_cpu_chase_measure(&chase, &sweep);
    if (status == BM_OK) {
        status = append_all(sweep.results, sweep.count, out);
        sweep.count = 0;
    }
    bm_chase_sweep_free(&sweep);
    return status;
}

static bm_status run_chase_p(const bm_suite_options *options,
                             bm_stream_results *out, char *message,
                             size_t message_size)
{
    (void)options;
    (void)message;
    (void)message_size;
    return run_chase(BM_CHASE_CORE_P, out);
}

static bm_status run_chase_e(const bm_suite_options *options,
                             bm_stream_results *out, char *message,
                             size_t message_size)
{
    (void)options;
    (void)message;
    (void)message_size;
    return run_chase(BM_CHASE_CORE_E, out);
}

static bm_status run_gpu_chase(const bm_suite_options *options,
                               bm_stream_results *out, char *message,
                               size_t message_size)
{
    (void)options;
    bm_gpu_chase_options chase = bm_gpu_chase_options_default();
    bm_result *results = calloc(BM_GPU_CHASE_MAX_SIZES, sizeof *results);
    if (results == NULL) {
        return BM_ERR_MEMORY;
    }
    size_t count = 0;
    bm_status status = bm_gpu_chase_measure(&chase, results, &count, NULL,
                                            message, message_size);
    if (status == BM_OK) {
        status = append_all(results, count, out);
    }
    free(results);
    return status;
}

#define MEASURE(fn) #fn, (bm_suite_fn)fn

static const bm_suite_entry entries[] = {
    {"clocks.idle", "interval_ms=1000", MEASURE(bm_clocks_begin),
     run_clocks_idle},
    {"clocks.load.gpu", "interval_ms=1000 load=gpu", MEASURE(bm_clocks_begin),
     run_clocks_load},
    {"gpu.dispatch", "", MEASURE(bm_gpu_dispatch_measure), run_dispatch},
    {"mem.stream.gpu", "", MEASURE(bm_stream_gpu), run_stream_gpu},
    {"cpu.chase.p", "core=p", MEASURE(bm_cpu_chase_measure), run_chase_p},
    {"gpu.chase", "", MEASURE(bm_gpu_chase_measure), run_gpu_chase},
    {"mem.stream.cpu", "", MEASURE(bm_stream_cpu), run_stream_cpu},
    {"cpu.chase.e", "core=e", MEASURE(bm_cpu_chase_measure), run_chase_e},
};

const bm_suite_entry *bm_suite_entries(size_t *count)
{
    if (count != NULL) {
        *count = sizeof entries / sizeof entries[0];
    }
    return entries;
}

const bm_suite_entry *bm_suite_find(const char *name)
{
    if (name == NULL) {
        return NULL;
    }
    for (size_t i = 0; i < sizeof entries / sizeof entries[0]; i++) {
        if (strcmp(entries[i].name, name) == 0) {
            return &entries[i];
        }
    }
    return NULL;
}

bm_suite_load bm_suite_load_now(void)
{
    double load[1];
    if (getloadavg(load, 1) != 1 || !isfinite(load[0])) {
        return (bm_suite_load){.known = false, .value = 0.0};
    }
    return (bm_suite_load){.known = true, .value = load[0]};
}

bool bm_suite_noisy(bm_suite_load load)
{
    return !load.known || load.value > BM_SUITE_NOISY_LOAD;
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

static bool expected_matches(const bm_result *result, const char *key,
                             char *why, size_t why_size)
{
    char expected_key[64];
    snprintf(expected_key, sizeof expected_key, "expected_%s", key);
    const char *value = param(result, key);
    const char *expected = param(result, expected_key);
    if (value == NULL || expected == NULL || strcmp(value, expected) == 0) {
        return true;
    }
    snprintf(why, why_size, "%s: %s %s, expected %s", result->name, key, value,
             expected);
    return false;
}

bool bm_suite_result_ok(const bm_result *result, char *why, size_t why_size)
{
    char scratch[1];
    if (why == NULL || why_size == 0) {
        why = scratch;
        why_size = sizeof scratch;
    }
    why[0] = '\0';
    if (result == NULL || result->name == NULL) {
        snprintf(why, why_size, "result without a name");
        return false;
    }
    const char *errors = param(result, "errors");
    if (errors != NULL && strcmp(errors, "0") != 0) {
        snprintf(why, why_size, "%s: errors %s", result->name, errors);
        return false;
    }
    const char *validated = param(result, "validated");
    if (validated != NULL && strcmp(validated, "false") == 0) {
        snprintf(why, why_size, "%s: validated false", result->name);
        return false;
    }
    return expected_matches(result, "work_count", why, why_size) &&
           expected_matches(result, "end_index", why, why_size);
}

static bm_status write_field_string(FILE *out, int indent, int depth,
                                    const char *key, const char *value,
                                    bool last)
{
    bm_status status = bm_json_write_indent(out, indent, depth);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "\"%s\": ", key));
    status = value != NULL ? bm_json_write_string(out, value)
                           : (fputs("null", out) < 0 ? BM_ERR_WRITE : BM_OK);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs(last ? "\n" : ",\n", out));
    return BM_OK;
}

static bm_status write_field_u64(FILE *out, int indent, int depth,
                                 const char *key, uint64_t value, bool last)
{
    bm_status status = bm_json_write_indent(out, indent, depth);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "\"%s\": %llu%s", key, (unsigned long long)value,
                     last ? "\n" : ",\n"));
    return BM_OK;
}

static bm_status write_field_double(FILE *out, int indent, int depth,
                                    const char *key, double value)
{
    bm_status status = bm_json_write_indent(out, indent, depth);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "\"%s\": ", key));
    status = bm_json_write_double(out, value);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs(",\n", out));
    return BM_OK;
}

static bm_status write_field_load(FILE *out, int indent, int depth,
                                  const char *key, bm_suite_load load)
{
    if (load.known) {
        return write_field_double(out, indent, depth, key, load.value);
    }
    bm_status status = bm_json_write_indent(out, indent, depth);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "\"%s\": null,\n", key));
    return BM_OK;
}

static bm_status write_field_bool(FILE *out, int indent, int depth,
                                  const char *key, bool value, bool last)
{
    bm_status status = bm_json_write_indent(out, indent, depth);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "\"%s\": %s%s", key, value ? "true" : "false",
                     last ? "\n" : ",\n"));
    return BM_OK;
}

static bm_status write_entry(FILE *out, const bm_suite_entry_run *entry,
                             int indent, int depth)
{
    BM_WRITE(fputs("{\n", out));
    int in = depth + 1;
    bm_status status = write_field_string(out, indent, in, "name", entry->name,
                                          false);
    if (status == BM_OK) {
        status = write_field_string(out, indent, in, "params", entry->params,
                                    false);
    }
    if (status == BM_OK) {
        status = write_field_string(out, indent, in, "measure",
                                    entry->measure_name, false);
    }
    if (status == BM_OK) {
        status = write_field_u64(out, indent, in, "first", entry->first, false);
    }
    if (status == BM_OK) {
        status = write_field_u64(out, indent, in, "count", entry->count, false);
    }
    if (status == BM_OK) {
        status = write_field_u64(out, indent, in, "wall_ns", entry->wall_ns,
                                 false);
    }
    if (status == BM_OK) {
        status = write_field_bool(out, indent, in, "ok", entry->ok, false);
    }
    if (status == BM_OK) {
        status = write_field_string(out, indent, in, "reason",
                                    entry->ok ? NULL : entry->reason, true);
    }
    if (status != BM_OK) {
        return status;
    }
    status = bm_json_write_indent(out, indent, depth);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return BM_OK;
}

bm_status bm_suite_write_run_json(FILE *out, const bm_suite_run_info *run,
                                  int indent, int depth)
{
    if (out == NULL || run == NULL ||
        (run->entries == NULL && run->entry_count > 0)) {
        return BM_ERR_ARG;
    }
    if ((run->load_before.known && !isfinite(run->load_before.value)) ||
        (run->load_after.known && !isfinite(run->load_after.value))) {
        return BM_ERR_NONFINITE;
    }
    bool noisy = bm_suite_noisy(run->load_before);
    char reason[96];
    if (!run->load_before.known) {
        snprintf(reason, sizeof reason,
                 "the 1-minute load average could not be read");
    } else {
        snprintf(reason, sizeof reason, "1-minute load %.2f above %.1f",
                 run->load_before.value, BM_SUITE_NOISY_LOAD);
    }
    BM_WRITE(fputs("{\n", out));
    int in = depth + 1;
    bm_status status = write_field_string(out, indent, in, "start_time",
                                          run->start_time, false);
    if (status == BM_OK) {
        status = write_field_u64(out, indent, in, "wall_ns", run->wall_ns, false);
    }
    if (status == BM_OK) {
        status = write_field_string(out, indent, in, "git_describe",
                                    run->git_describe, false);
    }
    if (status == BM_OK) {
        status = write_field_string(out, indent, in, "macos_build",
                                    run->macos_build, false);
    }
    if (status == BM_OK) {
        status = write_field_load(out, indent, in, "load_1m_before",
                                  run->load_before);
    }
    if (status == BM_OK) {
        status = write_field_load(out, indent, in, "load_1m_after",
                                  run->load_after);
    }
    if (status == BM_OK) {
        status = write_field_bool(out, indent, in, "noisy", noisy, false);
    }
    if (status == BM_OK) {
        status = write_field_string(out, indent, in, "noisy_reason",
                                    noisy ? reason : NULL, false);
    }
    if (status == BM_OK) {
        status = write_field_bool(out, indent, in, "noisy_after",
                                  bm_suite_noisy(run->load_after), false);
    }
    if (status == BM_OK) {
        status = write_field_bool(out, indent, in, "sudo_power",
                                  run->sudo_power, false);
    }
    if (status == BM_OK) {
        status = write_field_string(out, indent, in, "only", run->only, false);
    }
    if (status == BM_OK) {
        status = bm_json_write_indent(out, indent, in);
    }
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("\"entries\": [", out));
    for (size_t i = 0; i < run->entry_count; i++) {
        BM_WRITE(fputs(i == 0 ? "\n" : ",\n", out));
        status = bm_json_write_indent(out, indent, in + 1);
        if (status == BM_OK) {
            status = write_entry(out, &run->entries[i], indent, in + 1);
        }
        if (status != BM_OK) {
            return status;
        }
    }
    if (run->entry_count > 0) {
        BM_WRITE(fputs("\n", out));
        status = bm_json_write_indent(out, indent, in);
        if (status != BM_OK) {
            return status;
        }
    }
    BM_WRITE(fputs("]\n", out));
    status = bm_json_write_indent(out, indent, depth);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return BM_OK;
}

// The line bm_results_write_json opens every document with. The run object
// goes right after it.
static const char document_head[] = "{\n  \"schema_version\": 1,\n";

static bm_status write_document(FILE *out, const bm_device_info *machine,
                                const bm_suite_run_info *run,
                                const bm_result *results, size_t count)
{
    char *body = NULL;
    size_t body_size = 0;
    FILE *memory = open_memstream(&body, &body_size);
    if (memory == NULL) {
        return BM_ERR_MEMORY;
    }
    bm_status status = bm_results_write_json(memory, machine, results, count);
    if (fclose(memory) != 0 && status == BM_OK) {
        status = BM_ERR_MEMORY;
    }
    size_t head = sizeof document_head - 1;
    if (status == BM_OK &&
        (body_size < head || memcmp(body, document_head, head) != 0)) {
        status = BM_ERR_FORMAT;
    }
    if (status == BM_OK && fwrite(body, 1, head, out) != head) {
        status = BM_ERR_WRITE;
    }
    if (status == BM_OK && fputs("  \"run\": ", out) < 0) {
        status = BM_ERR_WRITE;
    }
    if (status == BM_OK) {
        status = bm_suite_write_run_json(out, run, 2, 1);
    }
    if (status == BM_OK && fputs(",\n", out) < 0) {
        status = BM_ERR_WRITE;
    }
    if (status == BM_OK &&
        fwrite(body + head, 1, body_size - head, out) != body_size - head) {
        status = BM_ERR_WRITE;
    }
    free(body);
    return status;
}

bm_status bm_suite_write_json_file(const char *path,
                                   const bm_device_info *machine,
                                   const bm_suite_run_info *run,
                                   const bm_result *results, size_t count)
{
    if (path == NULL || machine == NULL || run == NULL) {
        return BM_ERR_ARG;
    }
    char temp[PATH_MAX];
    if (snprintf(temp, sizeof temp, "%s.XXXXXX", path) >= (int)sizeof temp) {
        return BM_ERR_MEMORY;
    }
    int fd = mkstemp(temp);
    if (fd < 0) {
        return BM_ERR_WRITE;
    }
    mode_t mask = umask(0);
    umask(mask);
    struct stat existing;
    mode_t mode = stat(path, &existing) == 0 && S_ISREG(existing.st_mode)
                      ? existing.st_mode & 07777
                      : 0666 & ~mask;
    FILE *out = fdopen(fd, "w");
    if (out == NULL) {
        int error = errno;
        close(fd);
        unlink(temp);
        errno = error;
        return BM_ERR_WRITE;
    }
    bm_status status = fchmod(fd, mode) == 0 ? BM_OK : BM_ERR_WRITE;
    if (status == BM_OK) {
        status = write_document(out, machine, run, results, count);
    }
    int error = errno;
    if (fclose(out) != 0 && status == BM_OK) {
        error = errno;
        status = BM_ERR_WRITE;
    }
    if (status == BM_OK && rename(temp, path) != 0) {
        error = errno;
        status = BM_ERR_WRITE;
    }
    if (status != BM_OK) {
        unlink(temp);
        errno = error;
    }
    return status;
}
