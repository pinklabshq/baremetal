// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

struct bm_command {
    const char *name;
    const char *summary;
    int (*run)(int argc, char **argv);
};

static int cmd_info(int argc, char **argv);

extern int cmd_archive(int argc, char **argv);
extern const char cmd_archive_summary[];

extern int cmd_gpu(int argc, char **argv);
extern const char cmd_gpu_summary[];

extern int cmd_timer(int argc, char **argv);
extern const char cmd_timer_summary[];

extern int cmd_clocks(int argc, char **argv);
extern const char cmd_clocks_summary[];

extern int cmd_mem(int argc, char **argv);
extern const char cmd_mem_summary[];

extern int cmd_apple(int argc, char **argv);
extern const char cmd_apple_summary[];

extern int cmd_cpu(int argc, char **argv);
extern const char cmd_cpu_summary[];

extern int cmd_vs(int argc, char **argv);
extern const char cmd_vs_summary[];

extern int cmd_run(int argc, char **argv);
extern const char cmd_run_summary[];

extern int cmd_hetero(int argc, char **argv);
extern const char cmd_hetero_summary[];

static const char info_summary[] =
    "print this machine's device information as JSON";

static const struct bm_command commands[] = {
    {"info", info_summary, cmd_info},
    {"archive", cmd_archive_summary, cmd_archive},
    {"gpu", cmd_gpu_summary, cmd_gpu},
    {"timer", cmd_timer_summary, cmd_timer},
    {"clocks", cmd_clocks_summary, cmd_clocks},
    {"mem", cmd_mem_summary, cmd_mem},
    {"apple", cmd_apple_summary, cmd_apple},
    {"cpu", cmd_cpu_summary, cmd_cpu},
    {"vs", cmd_vs_summary, cmd_vs},
    {"run", cmd_run_summary, cmd_run},
    {"hetero", cmd_hetero_summary, cmd_hetero},
};

#define COMMAND_COUNT (sizeof commands / sizeof commands[0])

static void usage(FILE *out, const char *progname)
{
    fprintf(out, "usage: %s <command> [options]\n\ncommands:\n", progname);
    for (size_t i = 0; i < COMMAND_COUNT; i++) {
        fprintf(out, "  %-8s %s\n", commands[i].name, commands[i].summary);
    }
}

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

static void info_usage(FILE *out)
{
    fprintf(out,
            "usage: bm info [-h | --help] [--json-out <file>]\n\n%s\n\n"
            "  --json-out <file>  also write a results document to <file>,\n"
            "                     holding the same machine information and an\n"
            "                     empty results array; standard output does not\n"
            "                     change\n",
            info_summary);
}

static int cmd_info(int argc, char **argv)
{
    const char *json_path = NULL;

    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            info_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "--json-out") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "bm: info: --json-out needs a file\n");
                info_usage(stderr);
                return 2;
            }
            if (json_path != NULL) {
                fprintf(stderr, "bm: info: --json-out given more than once\n");
                info_usage(stderr);
                return 2;
            }
            json_path = argv[++i];
            continue;
        }
        fprintf(stderr, "bm: info: unknown option '%s'\n", argv[i]);
        info_usage(stderr);
        return 2;
    }

    bm_device_info info;
    bm_status status = bm_device_info_read(&info);
    if (status != BM_OK) {
        fprintf(stderr, "bm: info: cannot read device information: %s\n",
                bm_status_str(status));
        return EXIT_FAILURE;
    }

    status = bm_device_info_write_json(stdout, &info, 2, 0);
    if (status == BM_ERR_WRITE) {
        int error = errno;
        fprintf(stderr, "bm: write error: %s\n", strerror(error));
        return EXIT_FAILURE;
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: info: cannot write device information: %s\n",
                bm_status_str(status));
        return EXIT_FAILURE;
    }

    if (fputs("\n", stdout) < 0 || fflush(stdout) != 0 || ferror(stdout)) {
        int error = errno;
        fprintf(stderr, "bm: write error: %s\n", strerror(error));
        return EXIT_FAILURE;
    }

    if (json_path != NULL) {
        bm_status written = bm_results_write_json_file(json_path, &info, NULL,
                                                       0);
        if (written == BM_ERR_WRITE) {
            int error = errno;
            fprintf(stderr, "bm: info: cannot write '%s': %s\n", json_path,
                    strerror(error));
            return EXIT_FAILURE;
        }
        if (written != BM_OK) {
            fprintf(stderr, "bm: info: cannot write '%s': %s\n", json_path,
                    bm_status_str(written));
            return EXIT_FAILURE;
        }
    }

    return EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    const char *progname = argv[0];

    if (argc < 2) {
        usage(stderr, progname);
        return 2;
    }

    const char *name = argv[1];
    if (is_help(name)) {
        usage(stdout, progname);
        return EXIT_SUCCESS;
    }

    for (size_t i = 0; i < COMMAND_COUNT; i++) {
        if (strcmp(name, commands[i].name) == 0) {
            return commands[i].run(argc - 2, argv + 2);
        }
    }

    fprintf(stderr, "bm: unknown command '%s'\n", name);
    usage(stderr, progname);
    return 2;
}
