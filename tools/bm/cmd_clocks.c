// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <baremetal/baremetal.h>

const char cmd_clocks_summary[] =
    "report GPU and CPU clocks and power over an interval";

// The exit code when --sudo-power was given and sudo could not run
// powermetrics: it refused without a password, or could not be started.
#define EXIT_NO_SUDO 3

#define MAX_INTERVAL_MS 3600000u

static void clocks_usage(FILE *out)
{
    fprintf(out,
            "usage: bm clocks [-h | --help] [--interval-ms <n>] [--load gpu]\n"
            "                 [--sudo-power] [--json-out <file>]\n\n"
            "%s.\n\n"
            "Reads the GPU P-state residency, the GPU frequency table and "
            "energy, and\neach CPU cluster's state residency from IOReport "
            "before and after the\ninterval, and prints one line:\n\n"
            "  clocks interval_ms=<n> gpu_mhz_mean=<n> gpu_energy_mj=<n> "
            "gpu_w=<n>\n         cpu_busy=<cluster>:<share>,... "
            "cpu_stalled=<cluster>:<share>,... | none\n         cpu_energy=null "
            "cpu_energy_reason=\"" BM_CLOCKS_CPU_ENERGY_REASON "\"\n\n"
            "cpu_busy is each cluster's time outside DOWN and IDLE as a share "
            "of the span\nits counters cover. The P clusters' counters can "
            "stall and leave time\nuncounted that may have been busy; "
            "cpu_stalled lists the clusters with more\nthan 2%% of the span "
            "uncounted and that share, so busy is a lower bound and\nbusy "
            "plus the uncounted share an upper bound.\n\n"
            "With --sudo-power, cpu_energy_mj=<n> takes the place of the "
            "two cpu_energy\nfields.\n\n"
            "  --interval-ms <n>  length of the interval, 1 to %u; default "
            "1000\n"
            "  --load gpu         keep the GPU busy with a built-in kernel "
            "for the\n"
            "                     interval instead of leaving it idle\n"
            "  --sudo-power       also read CPU energy and cluster "
            "frequencies from\n"
            "                     powermetrics. Needs sudo: runs `sudo -n "
            "powermetrics`,\n"
            "                     which never prompts; when sudo refuses "
            "or cannot\n"
            "                     start, bm exits 3 before the interval.\n"
            "                     Without it CPU energy is null\n"
            "  --json-out <file>  also write a results document to <file> "
            "with one\n"
            "                     result whose sample is the interval in ns "
            "and whose\n"
            "                     clocks object holds the snapshot\n",
            cmd_clocks_summary, MAX_INTERVAL_MS);
}

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

static int usage_error(const char *message)
{
    fprintf(stderr, "bm: clocks: %s\n", message);
    clocks_usage(stderr);
    return 2;
}

static int parse_interval(const char *text, uint32_t *out)
{
    char *end = NULL;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (text[0] < '0' || text[0] > '9' || *end != '\0' || errno != 0 ||
        value == 0 || value > MAX_INTERVAL_MS) {
        return 0;
    }
    *out = (uint32_t)value;
    return 1;
}

static void sleep_ms(uint32_t ms)
{
    struct timespec left = {ms / 1000, (long)(ms % 1000) * 1000000L};
    while (nanosleep(&left, &left) != 0 && errno == EINTR) {
    }
}

// Waits for a powermetrics run whose result is no longer wanted, so it does
// not outlive the command.
static void abandon_power(int started, bm_power_run *run)
{
    if (started) {
        bm_cpu_power ignored;
        bm_power_finish(run, &ignored, NULL, 0);
    }
}

// Reports why --sudo-power could not read CPU energy and returns the exit
// code: EXIT_NO_SUDO when sudo could not run powermetrics, 1 when powermetrics
// ran and failed.
static int report_power(bm_status status, const char *reason)
{
    const char *text = reason[0] != '\0' ? reason : bm_status_str(status);
    if (status == BM_ERR_PRIVILEGE) {
        fprintf(stderr,
                "bm: clocks: --sudo-power: sudo -n did not run powermetrics: "
                "%s\n",
                text);
        return EXIT_NO_SUDO;
    }
    if (status == BM_ERR_UNSUPPORTED) {
        fprintf(stderr, "bm: clocks: --sudo-power: cannot start sudo: %s\n",
                text);
        return EXIT_NO_SUDO;
    }
    fprintf(stderr, "bm: clocks: --sudo-power: powermetrics failed: %s\n", text);
    return EXIT_FAILURE;
}

static int print_line(uint32_t interval_ms, const bm_clock_snapshot *s)
{
    if (printf("clocks interval_ms=%u", interval_ms) < 0) {
        return 0;
    }
    if (s->has_gpu_mhz_mean) {
        printf(" gpu_mhz_mean=%.1f", s->gpu_mhz_mean);
    } else {
        printf(" gpu_mhz_mean=null");
    }
    if (s->has_gpu_energy) {
        printf(" gpu_energy_mj=%.3f gpu_w=%.3f", s->gpu_energy_nj / 1e6,
               s->gpu_w);
    } else {
        printf(" gpu_energy_mj=null gpu_w=null");
    }
    printf(" ");
    if (bm_clocks_write_cpu_busy(stdout, s) != BM_OK) {
        return 0;
    }
    if (s->has_cpu_energy) {
        printf(" cpu_energy_mj=%.3f\n", s->cpu_energy_nj / 1e6);
    } else {
        printf(" cpu_energy=null cpu_energy_reason=\"%s\"\n",
               s->cpu_energy_reason);
    }
    return fflush(stdout) == 0 && !ferror(stdout);
}

static int write_document(const char *path, uint32_t interval_ms, int load,
                          int sudo_power, const bm_clock_snapshot *snapshot)
{
    bm_device_info machine;
    bm_status status = bm_device_info_read(&machine);
    if (status != BM_OK) {
        fprintf(stderr, "bm: clocks: cannot read device information: %s\n",
                bm_status_str(status));
        return EXIT_FAILURE;
    }

    char value[16];
    snprintf(value, sizeof value, "%u", interval_ms);
    bm_result result;
    bm_result_init(&result);
    status = bm_result_set_name(&result, load ? "clocks.load.gpu" : "clocks.idle");
    if (status == BM_OK) {
        status = bm_result_add_param(&result, "interval_ms", value);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(&result, "load", load ? "gpu" : "none");
    }
    if (status == BM_OK) {
        status = bm_result_add_param(&result, "sudo_power",
                                     sudo_power ? "true" : "false");
    }
    if (status == BM_OK) {
        status = bm_samples_push(&result.samples, snapshot->interval_ns);
    }
    if (status == BM_OK) {
        status = bm_summary_compute(&result.samples, &result.summary);
    }
    if (status == BM_OK) {
        status = bm_clocks_attach(&result, snapshot);
    }
    if (status == BM_OK) {
        status = bm_results_write_json_file(path, &machine, &result, 1);
    }
    bm_result_free(&result);

    if (status == BM_ERR_WRITE) {
        int error = errno;
        fprintf(stderr, "bm: clocks: cannot write '%s': %s\n", path,
                strerror(error));
        return EXIT_FAILURE;
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: clocks: cannot write '%s': %s\n", path,
                bm_status_str(status));
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int cmd_clocks(int argc, char **argv)
{
    uint32_t interval_ms = 1000;
    int load = 0;
    int sudo_power = 0;
    const char *json_path = NULL;

    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            clocks_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "--interval-ms") == 0) {
            if (i + 1 >= argc || !parse_interval(argv[i + 1], &interval_ms)) {
                return usage_error("--interval-ms needs a number of "
                                   "milliseconds from 1 to 3600000");
            }
            i++;
            continue;
        }
        if (strcmp(argv[i], "--load") == 0) {
            if (i + 1 >= argc || strcmp(argv[i + 1], "gpu") != 0) {
                return usage_error("--load takes gpu");
            }
            load = 1;
            i++;
            continue;
        }
        if (strcmp(argv[i], "--sudo-power") == 0) {
            sudo_power = 1;
            continue;
        }
        if (strcmp(argv[i], "--json-out") == 0) {
            if (i + 1 >= argc) {
                return usage_error("--json-out needs a file");
            }
            if (json_path != NULL) {
                return usage_error("--json-out given more than once");
            }
            json_path = argv[++i];
            continue;
        }
        fprintf(stderr, "bm: clocks: unknown option '%s'\n", argv[i]);
        clocks_usage(stderr);
        return 2;
    }

    bm_power_run power_run;
    if (sudo_power) {
        char reason[256] = "";
        bm_status started =
            bm_power_start(interval_ms, &power_run, reason, sizeof reason);
        if (started != BM_OK) {
            return report_power(started, reason);
        }
    }

    bm_gpu_load *gpu_load = NULL;
    if (load) {
        char message[256];
        bm_status created =
            bm_gpu_load_create(&gpu_load, message, sizeof message);
        if (created != BM_OK) {
            fprintf(stderr, "bm: clocks: --load gpu: %s\n",
                    message[0] != '\0' ? message : bm_status_str(created));
            abandon_power(sudo_power, &power_run);
            return EXIT_FAILURE;
        }
    }

    bm_clocks_mark mark;
    bm_status status = bm_clocks_begin(&mark);
    if (status != BM_OK) {
        fprintf(stderr, "bm: clocks: cannot read IOReport: %s\n",
                bm_status_str(status));
        bm_gpu_load_free(gpu_load);
        abandon_power(sudo_power, &power_run);
        return EXIT_FAILURE;
    }

    bm_status loaded = BM_OK;
    if (load) {
        loaded = bm_gpu_load_run(gpu_load, (uint64_t)interval_ms * 1000000u);
    } else {
        sleep_ms(interval_ms);
    }

    bm_clock_snapshot snapshot;
    status = bm_clocks_end(&mark, &snapshot);
    bm_gpu_load_free(gpu_load);

    if (sudo_power) {
        bm_cpu_power power;
        char reason[256] = "";
        bm_status finished =
            bm_power_finish(&power_run, &power, reason, sizeof reason);
        if (finished != BM_OK) {
            return report_power(finished, reason);
        }
        bm_clocks_set_cpu_power(&snapshot, &power);
    }

    if (loaded != BM_OK) {
        fprintf(stderr, "bm: clocks: --load gpu: %s\n", bm_status_str(loaded));
        return EXIT_FAILURE;
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: clocks: cannot read IOReport: %s\n",
                bm_status_str(status));
        return EXIT_FAILURE;
    }

    if (!print_line(interval_ms, &snapshot)) {
        int error = errno;
        fprintf(stderr, "bm: write error: %s\n", strerror(error));
        return EXIT_FAILURE;
    }
    if (json_path != NULL) {
        return write_document(json_path, interval_ms, load, sudo_power,
                              &snapshot);
    }
    return EXIT_SUCCESS;
}
