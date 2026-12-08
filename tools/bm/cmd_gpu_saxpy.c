// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu_saxpy.h"

#include <baremetal/device.h>
#include <baremetal/results.h>

const char cmd_gpu_saxpy_summary[] =
    "run a hand-written or the compiled saxpy kernel";

static void saxpy_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu saxpy (--asm <file.s> | --compiled) [--n <n>] "
            "[--a <a>]\n"
            "                    [--host <kernel.metal>] [--special] "
            "[--ref fused|separate]\n"
            "                    [--dump <file>] [--reps <r>] [--json-out "
            "<file>]\n"
            "                    [--keep-archive <file>]\n\n"
            "Computes out[i] = a * x[i] + y[i] on the GPU over n threads "
            "(default\n16777216, a 2.5) and compares every output word bit "
            "for bit with the\nCPU reference: fmaf(a, x[i], y[i]), or with "
            "--ref separate the product\nand the sum each rounded. --asm "
            "assembles the listing and writes it over\n_agc.main in the "
            "archive of the host kernel (default\n"
            "tests/kernels/saxpy_host.metal), keeping its constant program; "
            "--compiled\nruns the corpus row saxpy-f32 as the compiler wrote "
            "it. Either way the\npipeline comes from the archive alone, with "
            "MTLPipelineOptionFailOnBinaryArchiveMiss.\n\n"
            "Inputs come from a fixed xorshift seed with exponents from -4 "
            "to 3, so no\nproduct or sum is subnormal. --special cycles the "
            "elements through signed\nzeros, infinities, NaNs, subnormal "
            "inputs, subnormal results and FLT_MAX\nand prints how many "
            "differ from the CPU in each class; the exit status then\nonly "
            "counts the normal class. 64 words after out hold a sentinel, "
            "and\neach one that changes counts as a mismatch.\n\n"
            "--dump writes out[0..n) as the check left it. --reps times that "
            "many\ndispatches from GPUStartTime and GPUEndTime after 5 "
            "untimed ones, checks\nthe output again, and prints the median "
            "and its GB/s at 12 bytes per\nelement; --json-out writes them as "
            "a results document with the clocks\naround the run. "
            "--keep-archive copies the archive that ran.\n\n"
            "Exits 0 with no mismatch, 1 with one or when Metal fails, and 2 "
            "for an\nargument or a listing line it refuses.\n");
}

// Reads a decimal count with no sign and no leading zero.
static int parse_count(const char *text, unsigned long long limit,
                       unsigned long long *value)
{
    if (text[0] < '1' || text[0] > '9') {
        return 0;
    }
    errno = 0;
    char *end = NULL;
    *value = strtoull(text, &end, 10);
    return errno == 0 && *end == '\0' && *value <= limit;
}

static int write_document(const char *path, const bm_result *timed)
{
    bm_device_info machine;
    bm_status status = bm_device_info_read(&machine);
    if (status != BM_OK) {
        fprintf(stderr, "bm: gpu saxpy: cannot read device information: %s\n",
                bm_status_str(status));
        return 0;
    }
    status = bm_results_write_json_file(path, &machine, timed, 1);
    if (status != BM_OK) {
        fprintf(stderr, "bm: gpu saxpy: cannot write '%s': %s\n", path,
                status == BM_ERR_WRITE ? strerror(errno)
                                       : bm_status_str(status));
        return 0;
    }
    return 1;
}

int cmd_gpu_saxpy(int argc, char **argv)
{
    bm_saxpy_options options = {
        .host_path = "tests/kernels/saxpy_host.metal",
        .n = 16777216u,
        .a = 2.5f,
        .reference = BM_SAXPY_REF_FUSED,
    };
    int compiled = 0;
    const char *json_path = NULL;
    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            saxpy_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(arg, "--compiled") == 0) {
            compiled = 1;
            continue;
        }
        if (strcmp(arg, "--special") == 0) {
            options.special = 1;
            continue;
        }
        if (i + 1 == argc || arg[0] != '-') {
            fprintf(stderr, "bm: gpu saxpy: unexpected argument '%s'\n", arg);
            saxpy_usage(stderr);
            return 2;
        }
        const char *value = argv[++i];
        unsigned long long count = 0;
        if (strcmp(arg, "--asm") == 0) {
            options.listing_path = value;
        } else if (strcmp(arg, "--host") == 0) {
            options.host_path = value;
        } else if (strcmp(arg, "--dump") == 0) {
            options.dump_path = value;
        } else if (strcmp(arg, "--json-out") == 0) {
            json_path = value;
        } else if (strcmp(arg, "--keep-archive") == 0) {
            options.archive_path = value;
        } else if (strcmp(arg, "--n") == 0) {
            if (!parse_count(value, 0xffffffffull - BM_SAXPY_GUARD_WORDS,
                             &count)) {
                fprintf(stderr, "bm: gpu saxpy: --n wants a count from 1 to "
                                "%u, not '%s'\n",
                        0xffffffffu - BM_SAXPY_GUARD_WORDS, value);
                return 2;
            }
            options.n = (uint32_t)count;
        } else if (strcmp(arg, "--reps") == 0) {
            if (!parse_count(value, 100000, &count)) {
                fprintf(stderr, "bm: gpu saxpy: --reps wants a count from 1 to "
                                "100000, not '%s'\n",
                        value);
                return 2;
            }
            options.reps = (uint32_t)count;
        } else if (strcmp(arg, "--a") == 0) {
            char *end = NULL;
            errno = 0;
            options.a = strtof(value, &end);
            if (value[0] == '\0' || *end != '\0' || errno != 0 ||
                !isfinite(options.a)) {
                fprintf(stderr, "bm: gpu saxpy: --a wants a finite float, not "
                                "'%s'\n",
                        value);
                return 2;
            }
        } else if (strcmp(arg, "--ref") == 0) {
            if (strcmp(value, "fused") == 0) {
                options.reference = BM_SAXPY_REF_FUSED;
            } else if (strcmp(value, "separate") == 0) {
                options.reference = BM_SAXPY_REF_SEPARATE;
            } else {
                fprintf(stderr, "bm: gpu saxpy: --ref wants fused or separate, "
                                "not '%s'\n",
                        value);
                return 2;
            }
        } else {
            fprintf(stderr, "bm: gpu saxpy: unknown option '%s'\n", arg);
            saxpy_usage(stderr);
            return 2;
        }
    }
    if ((options.listing_path != NULL) == compiled) {
        fprintf(stderr, "bm: gpu saxpy: give exactly one of --asm and "
                        "--compiled\n");
        saxpy_usage(stderr);
        return 2;
    }
    if (json_path != NULL && options.reps == 0) {
        fprintf(stderr, "bm: gpu saxpy: --json-out needs --reps\n");
        return 2;
    }

    bm_saxpy_result result;
    bm_result timed;
    bm_result_init(&timed);
    char message[1600];
    bm_status status =
        bm_gpu_saxpy_run(&options, &result, &timed, message, sizeof message);
    if (status != BM_OK) {
        if (status == BM_ERR_FORMAT && options.listing_path != NULL &&
            strncmp(message, options.listing_path,
                    strlen(options.listing_path)) == 0) {
            fprintf(stderr, "%s\n", message);
            return 2;
        }
        fprintf(stderr, "bm: gpu saxpy: %s\n",
                message[0] != '\0' ? message : bm_status_str(status));
        return status == BM_ERR_ARG ? 2 : EXIT_FAILURE;
    }

    printf("saxpy source=%s n=%u a=%g", compiled ? "compiled" : "asm",
           options.n, (double)options.a);
    if (options.special) {
        printf(" inputs=special");
    }
    if (options.reference == BM_SAXPY_REF_SEPARATE) {
        printf(" ref=separate");
    }
    printf(" mismatches=%llu gpu_ms=%.4f", (unsigned long long)result.mismatches,
           result.gpu_ms);
    if (options.reps > 0) {
        double median = timed.summary.median / 1e6;
        printf(" reps=%u gpu_ms_median=%.4f gpu_ms_min=%.4f gpu_ms_max=%.4f "
               "gbs=%.1f",
               options.reps, median, timed.summary.min / 1e6,
               timed.summary.max / 1e6, 12.0 * options.n / (median * 1e6));
    }
    printf("\n");
    if (options.special) {
        for (int c = 0; c < BM_SAXPY_CLASS_COUNT; c++) {
            printf("  class=%s elements=%llu differ=%llu\n",
                   bm_saxpy_class_name((bm_saxpy_class)c),
                   (unsigned long long)result.classes[c].elements,
                   (unsigned long long)result.classes[c].differ);
        }
    }
    if (result.guard_changed > 0) {
        fprintf(stderr, "bm: gpu saxpy: %llu guard words after out changed\n",
                (unsigned long long)result.guard_changed);
    }

    int exit_code = EXIT_SUCCESS;
    uint64_t counted = options.special
                           ? result.classes[0].differ + result.guard_changed
                           : result.mismatches;
    if (counted > 0) {
        exit_code = EXIT_FAILURE;
    }
    if (json_path != NULL && !write_document(json_path, &timed)) {
        exit_code = EXIT_FAILURE;
    }
    bm_result_free(&timed);
    if (fflush(stdout) != 0) {
        exit_code = EXIT_FAILURE;
    }
    return exit_code;
}
