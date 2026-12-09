// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>
#include <baremetal/gpu_cache.h>

const char cmd_gpu_cache_summary[] =
    "map the GPU's cache levels and memory latency";

static void cache_usage(FILE *out)
{
    bm_gpu_chase_options d = bm_gpu_chase_options_default();
    fprintf(out,
            "usage: bm gpu cache [--pattern random|sequential] [--seed <n>]\n"
            "                    [--warmup-ms <n>] [--min-size <bytes>]\n"
            "                    [--max-size <bytes>] [--steps <short>,<long>]\n"
            "                    [--samples <n>] [--json-out <file>]\n\n"
            "%s.\n\n"
            "One GPU thread follows a chain of indices with one slot per %u\n"
            "bytes, at sizes from 1KiB up at four per octave. Each sample\n"
            "times a short and a long walk, each in its own command buffer;\n"
            "the per-load latency is the difference of their median GPU times\n"
            "over the difference of their steps, so the dispatch cost cancels\n"
            "and is reported as fixed_ns. A size with more slots than the\n"
            "short walk has steps doubles both until it has, while the long\n"
            "one stays within %u steps; where it cannot, both are halved\n"
            "until the long one is shorter than the chain. Each walk's end\n"
            "index is checked against the host's own walk; an attempt that\n"
            "differs, or whose command buffer fails, is counted in errors and\n"
            "run again, never kept as a sample. The check catches a walk\n"
            "whose loads differ in number from its steps by less than the\n"
            "chain's slots, and one that made none only where the slots do\n"
            "not divide its steps. The default long walk is prime for that;\n"
            "a power of two, as in --steps 131072,524288, ends on its start\n"
            "at every power-of-two size up to 32MiB, so a long walk that\n"
            "made no loads passes there.\n\n"
            "The levels follow bm cpu cache's rule, with the GPU's mean clock\n"
            "over each size's samples (clocked=) as the cycles a step must\n"
            "also hold in; that mean counts time the GPU was off as 0 MHz.\n"
            "The command ends with\n"
            "  gpu.chase l1_ns=<n> l2_ns=<n> slc_ns=<n> dram_ns=<n> last_ns=<n>\n"
            "  steps=<sizes> levels=<n> open=<ratios> tail=level|climbing\n"
            "  clocked=<n>/<n> clock_refused=<n> fixed_ns=<n>\n"
            "where steps lists the last size of each level. dram is the last\n"
            "level when the sweep reached 1GiB and last when --max-size cut it\n"
            "short; a curve that ends climbing has neither, and one of fewer\n"
            "than %u sizes has no level at all.\n\n"
            "  --pattern <p>       random (the default), Sattolo's single cycle\n"
            "                      in a random order, or sequential\n"
            "  --seed <n>          the random chain's seed (%" PRIu64 ")\n"
            "  --warmup-ms <n>     chase this long before the sweep so the GPU\n"
            "                      leaves its idle state (%" PRIu32 "); 0 skips it\n"
            "  --min-size <bytes>  the smallest size (1KiB)\n"
            "  --max-size <bytes>  the largest size (1GiB); past the GPU's\n"
            "                      recommended working set, it exits 2\n"
            "  --steps <s>,<l>     the two walk lengths (%" PRIu32 ",%" PRIu32 ")\n"
            "  --samples <n>       samples per size, at least %d (%" PRIu32 ")\n"
            "  --json-out <file>   also write a results document to <file>\n\n"
            "Sizes take a KiB, MiB or GiB suffix. Exits 0, 1 when a measurement\n"
            "failed or any size counted errors, or 2 for a usage error or a\n"
            "size Metal cannot hold.\n",
            cmd_gpu_cache_summary, BM_GPU_CHASE_SLOT_BYTES,
            BM_GPU_CHASE_MAX_SCALED_STEPS, BM_CACHE_SETTLE_SIZES, d.seed,
            d.warmup_ms,
            d.short_steps, d.long_steps, BM_GPU_CHASE_MIN_SAMPLES, d.samples);
}

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

static int parse_u64(const char *text, uint64_t *value, char **end)
{
    errno = 0;
    unsigned long long parsed = strtoull(text, end, 10);
    if (text[0] < '0' || text[0] > '9' || *end == text || errno != 0) {
        return 0;
    }
    *value = parsed;
    return 1;
}

static int parse_u32(const char *text, uint32_t low, uint32_t *value)
{
    uint64_t parsed;
    char *end = NULL;
    if (!parse_u64(text, &parsed, &end) || *end != '\0' || parsed < low ||
        parsed > UINT32_MAX) {
        return 0;
    }
    *value = (uint32_t)parsed;
    return 1;
}

static int parse_size(const char *text, uint64_t *bytes)
{
    static const struct {
        const char *suffix;
        unsigned shift;
    } suffixes[] = {{"", 0}, {"KiB", 10}, {"MiB", 20}, {"GiB", 30}};
    uint64_t value;
    char *end = NULL;
    if (!parse_u64(text, &value, &end)) {
        return 0;
    }
    for (size_t i = 0; i < sizeof suffixes / sizeof suffixes[0]; i++) {
        if (strcmp(end, suffixes[i].suffix) == 0) {
            if (value > UINT64_MAX >> suffixes[i].shift) {
                return 0;
            }
            *bytes = value << suffixes[i].shift;
            return 1;
        }
    }
    return 0;
}

static int parse_steps(const char *text, uint32_t *short_steps,
                       uint32_t *long_steps)
{
    uint64_t first;
    uint64_t second;
    char *end = NULL;
    if (!parse_u64(text, &first, &end) || *end != ',' ||
        !parse_u64(end + 1, &second, &end) || *end != '\0' || first == 0 ||
        second <= first || second > UINT32_MAX) {
        return 0;
    }
    *short_steps = (uint32_t)first;
    *long_steps = (uint32_t)second;
    return 1;
}

// bytes in the largest of B, KiB, MiB and GiB that leaves at least 1, with
// up to three significant digits, such as 1.19KiB or 24MiB.
static void format_size(uint64_t bytes, char *text, size_t size)
{
    static const char *const suffixes[] = {"B", "KiB", "MiB", "GiB"};
    double value = (double)bytes;
    size_t s = 0;
    while (s + 1 < sizeof suffixes / sizeof suffixes[0] && value >= 1024.0) {
        value /= 1024.0;
        s++;
    }
    snprintf(text, size, "%.3g%s", value, suffixes[s]);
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

static void print_size(const bm_result *result)
{
    char size[16];
    format_size(strtoull(param(result, "size_bytes"), NULL, 10), size,
                sizeof size);
    printf("%s size=%s latency_ns=%.2f fixed_ns=%.1f level=%s drift=%s "
           "end_index=%s expected_end_index=%s errors=%s "
           "min_region_ticks=%.1f",
           result->name, size, param_double(result, "latency_ns"),
           param_double(result, "fixed_ns"), param(result, "level"),
           param(result, "drift"), param(result, "end_index"),
           param(result, "expected_end_index"), param(result, "errors"),
           param_double(result, "min_region_ticks"));
    bm_gpu_power_state state;
    if (bm_gpu_chase_power_state(result, &state) == BM_OK) {
        printf(" gpu_w=%.3f gpu_state=%s:%.0f%%", state.gpu_w, state.state,
               100.0 * state.state_share);
    }
    putchar('\n');
}

// The line the command ends with. The five named levels always appear, as
// none when the sweep found no level of that name, and steps lists every step.
// fixed_ns is the smallest size's: every command buffer starts with the GPU's
// caches cold and pays a first lap of misses that grows with the chain, so the
// smallest chain's intercept is the closest to the cost of the dispatch alone.
static void print_levels(const bm_gpu_cache_levels *levels, size_t count,
                         const bm_result *results)
{
    static const char *const named[] = {"l1", "l2", "slc", "dram", "last"};
    printf("gpu.chase");
    for (size_t n = 0; n < sizeof named / sizeof named[0]; n++) {
        const bm_cache_level *found =
            bm_gpu_cache_level_named(levels, named[n]);
        if (found != NULL) {
            printf(" %s_ns=%.1f", named[n], found->plateau_ns);
        } else {
            printf(" %s_ns=none", named[n]);
        }
    }
    printf(" steps=");
    size_t steps = 0;
    for (size_t l = 0; l < levels->count; l++) {
        if (levels->levels[l].step_bytes == 0) {
            continue;
        }
        char size[16];
        format_size(levels->levels[l].step_bytes, size, sizeof size);
        printf("%s%s", steps++ == 0 ? "" : ",", size);
    }
    if (steps == 0) {
        printf("none");
    }
    printf(" levels=%zu open=", levels->count);
    for (size_t l = 0; l < levels->count; l++) {
        printf("%s%.3f", l == 0 ? "" : ",", levels->levels[l].open_ratio);
    }
    if (levels->count == 0) {
        printf("none");
    }
    printf(" tail=%s clocked=%zu/%zu clock_refused=%zu fixed_ns=%.1f\n",
           bm_cache_tail_name(levels->curve.tail), levels->clocked, count,
           levels->curve.clock_refused, param_double(&results[0], "fixed_ns"));
}

static int write_document(const char *path, const bm_result *results,
                          size_t count)
{
    bm_device_info machine;
    bm_status status = bm_device_info_read(&machine);
    if (status != BM_OK) {
        fprintf(stderr, "bm: gpu cache: cannot read device information: %s\n",
                bm_status_str(status));
        return EXIT_FAILURE;
    }
    status = bm_results_write_json_file(path, &machine, results, count);
    if (status != BM_OK) {
        int error = errno;
        fprintf(stderr, "bm: gpu cache: cannot write '%s': %s\n", path,
                status == BM_ERR_WRITE ? strerror(error)
                                       : bm_status_str(status));
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int cmd_gpu_cache(int argc, char **argv)
{
    bm_gpu_chase_options options = bm_gpu_chase_options_default();
    const char *json_path = NULL;

    for (int i = 0; i < argc; i += 2) {
        if (is_help(argv[i])) {
            cache_usage(stdout);
            return EXIT_SUCCESS;
        }
        const char *option = argv[i];
        const char *value = i + 1 < argc ? argv[i + 1] : NULL;
        int ok = value != NULL;
        if (strcmp(option, "--pattern") == 0) {
            if (ok && strcmp(value, "random") == 0) {
                options.pattern = BM_GPU_CHASE_RANDOM;
            } else if (ok && strcmp(value, "sequential") == 0) {
                options.pattern = BM_GPU_CHASE_SEQUENTIAL;
            } else {
                ok = 0;
            }
        } else if (strcmp(option, "--seed") == 0) {
            char *end = NULL;
            ok = ok && parse_u64(value, &options.seed, &end) && *end == '\0';
        } else if (strcmp(option, "--warmup-ms") == 0) {
            ok = ok && parse_u32(value, 0, &options.warmup_ms);
        } else if (strcmp(option, "--min-size") == 0) {
            ok = ok && parse_size(value, &options.min_bytes);
        } else if (strcmp(option, "--max-size") == 0) {
            ok = ok && parse_size(value, &options.max_bytes);
        } else if (strcmp(option, "--steps") == 0) {
            ok = ok && parse_steps(value, &options.short_steps,
                                   &options.long_steps);
        } else if (strcmp(option, "--samples") == 0) {
            ok = ok && parse_u32(value, BM_GPU_CHASE_MIN_SAMPLES,
                                 &options.samples);
        } else if (strcmp(option, "--json-out") == 0) {
            json_path = value;
        } else {
            fprintf(stderr, "bm: gpu cache: unknown option '%s'\n", option);
            cache_usage(stderr);
            return 2;
        }
        if (!ok) {
            fprintf(stderr, "bm: gpu cache: bad value for %s\n", option);
            cache_usage(stderr);
            return 2;
        }
    }

    bm_result results[BM_GPU_CHASE_MAX_SIZES];
    size_t count = 0;
    bm_gpu_cache_levels levels;
    char message[512];
    bm_status status = bm_gpu_chase_measure(&options, results, &count, &levels,
                                            message, sizeof message);
    if (status != BM_OK) {
        fprintf(stderr, "bm: gpu cache: %s\n",
                message[0] != '\0' ? message : bm_status_str(status));
        return status == BM_ERR_ARG || status == BM_ERR_RANGE ? 2
                                                              : EXIT_FAILURE;
    }

    int code = EXIT_SUCCESS;
    for (size_t i = 0; i < count; i++) {
        print_size(&results[i]);
        if (strcmp(param(&results[i], "errors"), "0") != 0) {
            fprintf(stderr, "bm: gpu cache: %s: %s attempts failed\n",
                    results[i].name, param(&results[i], "errors"));
            code = EXIT_FAILURE;
        }
    }
    print_levels(&levels, count, results);
    if (fflush(stdout) != 0 || ferror(stdout)) {
        int error = errno;
        fprintf(stderr, "bm: write error: %s\n", strerror(error));
        code = EXIT_FAILURE;
    }
    if (json_path != NULL &&
        write_document(json_path, results, count) != EXIT_SUCCESS) {
        code = EXIT_FAILURE;
    }
    for (size_t i = 0; i < count; i++) {
        bm_result_free(&results[i]);
    }
    return code;
}
