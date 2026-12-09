// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SUITE_H
#define BAREMETAL_SUITE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <baremetal/bandwidth.h>
#include <baremetal/device.h>
#include <baremetal/results.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bm_suite_options {
    // Read CPU energy and cluster frequencies with powermetrics through
    // `sudo -n` for the clocks entries. Without it their CPU energy is null
    // with the reason BM_CLOCKS_CPU_ENERGY_REASON.
    bool sudo_power;
} bm_suite_options;

// Runs one entry and appends its results to out in the order they were taken.
// message receives the reason a call failed, or stays empty.
typedef bm_status (*bm_suite_run_fn)(const bm_suite_options *options,
                                     bm_stream_results *out, char *message,
                                     size_t message_size);

// Any library function, compared by address only.
typedef void (*bm_suite_fn)(void);

typedef struct bm_suite_entry {
    const char *name;
    // What the entry passes to its measurement besides that function's
    // defaults, as key=value pairs, or "" for the defaults alone.
    const char *params;
    // The measurement the entry calls, by name and by address.
    const char *measure_name;
    bm_suite_fn measure;
    bm_suite_run_fn run;
} bm_suite_entry;

// The registry, in the order bm run all runs it: the short entries first and
// the long sweeps that reach DRAM last, shortest of those first.
const bm_suite_entry *bm_suite_entries(size_t *count);

// The entry called name, or null.
const bm_suite_entry *bm_suite_find(const char *name);

// Whether a result's own checks passed: no "errors" parameter other than "0",
// no "validated" of "false", and "work_count" and "end_index" equal to their
// "expected_" parameters where the result has both. On a failure why receives
// the first check that failed.
bool bm_suite_result_ok(const bm_result *result, char *why, size_t why_size);

// What one entry did within a run.
typedef struct bm_suite_entry_run {
    const char *name;
    const char *params;
    const char *measure_name;
    size_t first; // index of the entry's first result in the document
    size_t count; // results it added
    uint64_t wall_ns;
    bool ok;
    char reason[256]; // why it failed, or empty
} bm_suite_entry_run;

// A 1-minute load average. known is false when getloadavg could not read it.
typedef struct bm_suite_load {
    bool known;
    double value;
} bm_suite_load;

// The 1-minute load average now.
bm_suite_load bm_suite_load_now(void);

// The 1-minute load average above which a run is noisy.
#define BM_SUITE_NOISY_LOAD 2.0

// Whether load makes a run noisy: it is above BM_SUITE_NOISY_LOAD, or it is
// not known, because a run whose load cannot be read cannot be shown to have
// had the machine to itself.
bool bm_suite_noisy(bm_suite_load load);

// The run object of a results document.
typedef struct bm_suite_run_info {
    char start_time[32]; // UTC, as 2026-12-09T13:20:05Z
    uint64_t wall_ns;
    char git_describe[64];
    char macos_build[32];
    bm_suite_load load_before; // just before the first benchmark
    bm_suite_load load_after;  // just after the last
    bool sudo_power;
    const char *only; // the one entry asked for, or null for all
    const bm_suite_entry_run *entries;
    size_t entry_count;
} bm_suite_run_info;

// Writes the run object to out as the value of "run", the way
// bm_device_info_write_json writes the machine: an opening brace, one field
// per line indent * (depth + 1) spaces in, and the closing brace indent *
// depth spaces in, with no newline after it. Each load is a number, or null
// when it is not known. noisy is bm_suite_noisy of the load before, with
// noisy_reason saying why, or null when it is false; noisy_after is the same
// rule over the load after, so a run that the machine got busy during shows.
bm_status bm_suite_write_run_json(FILE *out, const bm_suite_run_info *run,
                                  int indent, int depth);

// Writes the results document bm_results_write_json writes, with the run
// object after schema_version, to path through a temporary file in the same
// directory that is renamed into place. Returns BM_OK, what
// bm_results_write_json returns, BM_ERR_MEMORY, or BM_ERR_WRITE with errno
// set.
bm_status bm_suite_write_json_file(const char *path,
                                   const bm_device_info *machine,
                                   const bm_suite_run_info *run,
                                   const bm_result *results, size_t count);

#ifdef __cplusplus
}
#endif

#endif
