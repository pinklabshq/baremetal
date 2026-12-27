// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/bandwidth.h>
#include <baremetal/baremetal.h>

const char cmd_mem_summary[] = "measure the memory system";

static int cmd_bandwidth(int argc, char **argv);

static const char bandwidth_summary[] =
    "STREAM copy, scale, add and triad on the CPU and the GPU";

struct mem_command {
    const char *name;
    const char *summary;
    int (*run)(int argc, char **argv);
};

static const struct mem_command mem_commands[] = {
    {"bandwidth", bandwidth_summary, cmd_bandwidth},
};

#define MEM_COMMAND_COUNT (sizeof mem_commands / sizeof mem_commands[0])

static void mem_usage(FILE *out)
{
    fprintf(out, "usage: bm mem <subcommand> [options]\n\n%s\n\nsubcommands:\n",
            cmd_mem_summary);
    for (size_t i = 0; i < MEM_COMMAND_COUNT; i++) {
        fprintf(out, "  %-12s %s\n", mem_commands[i].name,
                mem_commands[i].summary);
    }
}

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

int cmd_mem(int argc, char **argv)
{
    if (argc < 1) {
        mem_usage(stderr);
        return 2;
    }
    if (is_help(argv[0])) {
        mem_usage(stdout);
        return EXIT_SUCCESS;
    }
    for (size_t i = 0; i < MEM_COMMAND_COUNT; i++) {
        if (strcmp(argv[0], mem_commands[i].name) == 0) {
            return mem_commands[i].run(argc - 1, argv + 1);
        }
    }
    fprintf(stderr, "bm: mem: unknown subcommand '%s'\n", argv[0]);
    mem_usage(stderr);
    return 2;
}

static void bandwidth_usage(FILE *out)
{
    bm_run_policy policy = bm_run_policy_default();
    fprintf(out,
            "usage: bm mem bandwidth [--target cpu|gpu|all] "
            "[--max-size <bytes>]\n"
            "                        [--reps <n>] [--json-out <file>]\n\n"
            "%s.\n\n"
            "Sweeps the size of each of three arrays from 1 MiB to 512 MiB\n"
            "in powers of two. The CPU runs doubles at 1 thread up to one per\n"
            "performance core under QOS_CLASS_USER_INTERACTIVE, then 4\n"
            "threads under QOS_CLASS_BACKGROUND; the GPU runs float4 elements\n"
            "in private buffers, one command buffer per iteration. Copy and\n"
            "scale count 2 arrays of traffic per iteration, add and triad 3.\n"
            "Every run is checked against STREAM's closed-form values\n"
            "afterwards. The full sweep takes several minutes.\n\n"
            "  --target <t>       cpu, gpu, or all (the default); the last\n"
            "                     one given wins\n"
            "  --max-size <bytes> the largest array, a count of bytes with an\n"
            "                     optional KiB, MiB or GiB suffix, at least\n"
            "                     1MiB (512MiB); the three arrays, and on the\n"
            "                     GPU a staging copy, must fit in the GPU's\n"
            "                     recommended working set\n"
            "  --reps <n>         exactly n samples per run, 1 to 100000,\n"
            "                     after %" PRIu32 " warmup iterations "
            "(default: at\n"
            "                     least %" PRIu32 " samples and %" PRIu64
            " ms of them,\n"
            "                     at most %" PRIu32 ")\n"
            "  --json-out <file>  also write a results document to <file>\n\n"
            "Prints one line per operation, target and size. Exits 0, 1 when\n"
            "a run failed its check or a median at %" PRIu64 " MiB or more\n"
            "exceeds %.0f GB/s, or 2 for a usage error.\n",
            bandwidth_summary, policy.warmup, policy.min_samples,
            policy.min_duration_ns / 1000000, policy.max_samples,
            (uint64_t)(BM_STREAM_DRAM_BYTES >> 20), BM_STREAM_CEILING_GBS);
}

// Parses a count of bytes with an optional binary suffix. Returns 0 for text
// that is not one, or one that does not fit in 64 bits.
static int parse_size(const char *text, uint64_t *out)
{
    static const struct {
        const char *suffix;
        unsigned shift;
    } units[] = {{"", 0}, {"KiB", 10}, {"MiB", 20}, {"GiB", 30}};

    if (text[0] < '0' || text[0] > '9') {
        return 0;
    }
    char *end = NULL;
    errno = 0;
    unsigned long long value = strtoull(text, &end, 10);
    if (errno != 0) {
        return 0;
    }
    for (size_t i = 0; i < sizeof units / sizeof units[0]; i++) {
        if (strcmp(end, units[i].suffix) == 0) {
            if (value > (UINT64_MAX >> units[i].shift)) {
                return 0;
            }
            *out = (uint64_t)value << units[i].shift;
            return 1;
        }
    }
    return 0;
}

// Parses a sample count from 1 to 100000 into a policy that takes exactly that
// many samples, whatever time they cover.
static int parse_reps(const char *text, bm_run_policy *policy)
{
    if (text[0] < '1' || text[0] > '9') {
        return 0;
    }
    char *end = NULL;
    errno = 0;
    unsigned long reps = strtoul(text, &end, 10);
    if (*end != '\0' || errno != 0 || reps > 100000) {
        return 0;
    }
    policy->min_samples = (uint32_t)reps;
    policy->max_samples = (uint32_t)reps;
    policy->min_duration_ns = 0;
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

static void format_size(uint64_t bytes, char *text, size_t size)
{
    if (bytes >= (1ull << 30) && bytes % (1ull << 30) == 0) {
        snprintf(text, size, "%" PRIu64 "GiB", bytes >> 30);
    } else if (bytes >= (1ull << 20) && bytes % (1ull << 20) == 0) {
        snprintf(text, size, "%" PRIu64 "MiB", bytes >> 20);
    } else {
        snprintf(text, size, "%" PRIu64 "KiB", bytes >> 10);
    }
}

// One line per result, flushed at once, so a sweep that takes minutes shows
// where it is.
static void print_result(const bm_result *result, void *ctx)
{
    (void)ctx;
    char size[32];
    format_size(strtoull(param(result, "array_bytes"), NULL, 10), size,
                sizeof size);
    printf("%s size=%s", result->name, size);
    if (strcmp(param(result, "target"), "gpu") != 0) {
        printf(" threads=%s clusters=%s", param(result, "threads"),
               param(result, "clusters"));
    }
    printf(" median_gbs=%.1f fraction_of_273=%.3f validated=%s drift=%s\n",
           strtod(param(result, "median_gbs"), NULL),
           strtod(param(result, "fraction_of_ceiling"), NULL),
           param(result, "validated"), param(result, "drift"));
    fflush(stdout);
}

// A result that failed its check, or a DRAM-sized one whose counted traffic is
// past what the memory can carry.
static int failed(const bm_result *result)
{
    if (strcmp(param(result, "validated"), "true") != 0) {
        fprintf(stderr, "bm: mem bandwidth: %s size=%s threads=%s: "
                        "%s mismatched elements, checksum %s, expected %s\n",
                result->name, param(result, "array_bytes"),
                param(result, "threads"), param(result, "mismatches"),
                param(result, "checksum"), param(result, "expected_checksum"));
        return 1;
    }
    double gbs = strtod(param(result, "median_gbs"), NULL);
    uint64_t bytes = strtoull(param(result, "array_bytes"), NULL, 10);
    if (bytes >= BM_STREAM_DRAM_BYTES && gbs > BM_STREAM_CEILING_GBS) {
        fprintf(stderr, "bm: mem bandwidth: %s size=%s threads=%s: "
                        "%.1f GB/s exceeds the %.0f GB/s the memory carries\n",
                result->name, param(result, "array_bytes"),
                param(result, "threads"), gbs, BM_STREAM_CEILING_GBS);
        return 1;
    }
    return 0;
}

static int write_document(const char *path, const bm_device_info *machine,
                          const bm_stream_results *results)
{
    bm_status status = bm_results_write_json_file(path, machine, results->items,
                                                  results->count);
    if (status == BM_ERR_WRITE) {
        int error = errno;
        fprintf(stderr, "bm: mem bandwidth: cannot write '%s': %s\n", path,
                strerror(error));
        return EXIT_FAILURE;
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: mem bandwidth: cannot write '%s': %s\n", path,
                bm_status_str(status));
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

static int cmd_bandwidth(int argc, char **argv)
{
    int cpu = 1;
    int gpu = 1;
    const char *json_path = NULL;
    bm_stream_options options = bm_stream_options_default();

    for (int i = 0; i < argc; i += 2) {
        if (is_help(argv[i])) {
            bandwidth_usage(stdout);
            return EXIT_SUCCESS;
        }
        const char *option = argv[i];
        const char *value = i + 1 < argc ? argv[i + 1] : NULL;
        int ok = value != NULL;
        if (strcmp(option, "--target") == 0) {
            cpu = 1;
            gpu = 1;
            if (ok && strcmp(value, "cpu") == 0) {
                gpu = 0;
            } else if (ok && strcmp(value, "gpu") == 0) {
                cpu = 0;
            } else {
                ok = ok && strcmp(value, "all") == 0;
            }
        } else if (strcmp(option, "--max-size") == 0) {
            ok = ok && parse_size(value, &options.max_array_bytes) &&
                 options.max_array_bytes >= options.min_array_bytes;
        } else if (strcmp(option, "--reps") == 0) {
            ok = ok && parse_reps(value, &options.policy);
        } else if (strcmp(option, "--json-out") == 0) {
            json_path = value;
        } else {
            fprintf(stderr, "bm: mem bandwidth: unknown option '%s'\n", option);
            bandwidth_usage(stderr);
            return 2;
        }
        if (!ok) {
            fprintf(stderr, "bm: mem bandwidth: bad value for %s\n", option);
            bandwidth_usage(stderr);
            return 2;
        }
    }

    bm_device_info machine;
    bm_status status = bm_device_info_read(&machine);
    if (status != BM_OK) {
        fprintf(stderr, "bm: mem bandwidth: cannot read device information: "
                        "%s\n",
                bm_status_str(status));
        return EXIT_FAILURE;
    }
    uint64_t largest = options.max_array_bytes;
    while ((largest & (largest - 1)) != 0) {
        largest &= largest - 1;
    }
    // The GPU stages each array through a shared buffer of the same size to
    // check it.
    unsigned arrays = gpu ? 4 : 3;
    if (largest > machine.gpu_working_set_bytes / arrays) {
        fprintf(stderr,
                "bm: mem bandwidth: --max-size %" PRIu64 " bytes needs %u "
                "arrays of %" PRIu64 " bytes, past the recommended working "
                "set of %zu bytes\n",
                options.max_array_bytes, arrays, largest,
                machine.gpu_working_set_bytes);
        return 2;
    }

    options.report = print_result;
    bm_stream_results results = {0};
    char message[512] = "";
    if (cpu) {
        status = bm_stream_cpu(&options, &results);
    }
    if (status == BM_OK && gpu) {
        status = bm_stream_gpu(&options, &results, message, sizeof message);
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: mem bandwidth: %s: %s\n",
                message[0] != '\0' ? message : "cannot measure",
                bm_status_str(status));
        bm_stream_results_free(&results);
        return EXIT_FAILURE;
    }

    int code = EXIT_SUCCESS;
    for (size_t i = 0; i < results.count; i++) {
        if (failed(&results.items[i])) {
            code = EXIT_FAILURE;
        }
    }
    if (fflush(stdout) != 0 || ferror(stdout)) {
        int error = errno;
        fprintf(stderr, "bm: write error: %s\n", strerror(error));
        code = EXIT_FAILURE;
    }
    if (json_path != NULL &&
        write_document(json_path, &machine, &results) != EXIT_SUCCESS) {
        code = EXIT_FAILURE;
    }
    bm_stream_results_free(&results);
    return code;
}
