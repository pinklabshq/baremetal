// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

#include "patch_test.h"

// The one line the command table and the usage text below both print, so the
// two cannot drift.
const char cmd_gpu_patch_summary[] =
    "replace a kernel's constant and run the edited archive";

static void patch_test_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu patch-test [--value <float>] [--json-out <file>]\n\n"
            "Compiles the kernel at tests/kernels/scale.metal into an archive,\n"
            "writes a copy with the bytes of the 3.14159f constant it carries\n"
            "replaced, and runs the edited archive and the unedited one over\n"
            "%u elements each. Each pipeline is built with fail-on-miss from\n"
            "a library made for its archive. The unedited one is compiled under\n"
            "a renamed entry point, because while a function is alive Metal\n"
            "returns the same MTLFunction for the same source and options, even\n"
            "from a new library, and that function keeps its first pipeline.\n"
            "Fail-on-miss proves only that the archive holds the key, so every\n"
            "edited output must equal the value only the new constant produces,\n"
            "and every unedited output the value 3.14159f produces. A value\n"
            "equal to 3.14159f writes the same bytes back and cannot tell the\n"
            "two apart.\n\n"
            "The report goes to standard output as JSON. It holds the verdict,\n"
            "the SIP state, the macOS build, where the constant sits and what\n"
            "it held, the mismatches of both runs against the two references a\n"
            "CPU can reach for an element with the first outputs that differ,\n"
            "and the error of any call Metal refused.\n\n"
            "  --value <float>    the value written over 3.14159f (10 by\n"
            "                     default); nan and inf are accepted\n"
            "  --json-out <file>  also write a results document to <file>\n"
            "\nThe exit code is 0 only for the verdict edited_code_ran, 1 for\n"
            "every other verdict, outputs that reach no verdict, or a run that\n"
            "could not finish, and 2 for a usage error.\n",
            BM_PATCH_ELEMENTS);
}

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

static int is_option(const char *arg)
{
    return arg[0] == '-' && arg[1] != '\0';
}

// Reads a float as the whole argument: strtof takes a prefix of "10x", so the
// end pointer has to land on the terminator for the value to be the one typed.
// strtof also reports a subnormal result as out of range, although a float
// holds it, so only a value that overflowed or underflowed to zero is refused.
static int parse_value(const char *text, float *value)
{
    char *end = NULL;
    errno = 0;
    float parsed = strtof(text, &end);
    if (end == text || *end != '\0') {
        return 0;
    }
    if (errno == ERANGE && (parsed == 0.0f || isinf(parsed))) {
        return 0;
    }
    *value = parsed;
    return 1;
}

int cmd_gpu_patch_test(int argc, char **argv)
{
    float value = 10.0f;
    const char *json_path = NULL;
    // A caller can hand the command an archive of its own and a pipeline
    // function the archive does not hold, which is how a corrupted file and a
    // refused miss are checked. Neither is part of the command's own use.
    const char *archive_path = NULL;
    const char *function = BM_PATCH_KERNEL;

    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            patch_test_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "--value") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "bm: gpu: patch-test: --value needs a number\n");
                patch_test_usage(stderr);
                return 2;
            }
            if (!parse_value(argv[++i], &value)) {
                fprintf(stderr,
                        "bm: gpu: patch-test: --value wants one number, not "
                        "'%s'\n",
                        argv[i]);
                patch_test_usage(stderr);
                return 2;
            }
            continue;
        }
        if (strcmp(argv[i], "--json-out") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "bm: gpu: patch-test: --json-out needs a file\n");
                patch_test_usage(stderr);
                return 2;
            }
            json_path = argv[++i];
            continue;
        }
        if (strcmp(argv[i], "--archive") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "bm: gpu: patch-test: --archive needs a file\n");
                patch_test_usage(stderr);
                return 2;
            }
            archive_path = argv[++i];
            continue;
        }
        if (strcmp(argv[i], "--function") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "bm: gpu: patch-test: --function needs a name\n");
                patch_test_usage(stderr);
                return 2;
            }
            function = argv[++i];
            if (!bm_patch_function_name_valid(function)) {
                fprintf(stderr,
                        "bm: gpu: patch-test: --function wants a Metal "
                        "identifier shorter than %d bytes, not '%s'\n",
                        BM_PATCH_FUNCTION_BYTES, function);
                patch_test_usage(stderr);
                return 2;
            }
            continue;
        }
        if (is_option(argv[i])) {
            fprintf(stderr, "bm: gpu: patch-test: unknown option '%s'\n",
                    argv[i]);
            patch_test_usage(stderr);
            return 2;
        }
        fprintf(stderr, "bm: gpu: patch-test: unexpected argument '%s'\n",
                argv[i]);
        patch_test_usage(stderr);
        return 2;
    }

    bm_patch_options options;
    memset(&options, 0, sizeof options);
    options.source_path = "tests/kernels/scale.metal";
    options.function = function;
    options.archive_path = archive_path;
    options.value = value;
    char message[512];
    options.message = message;
    options.message_size = sizeof message;

    // A document's result carries the clocks around the run, so the snapshot
    // is taken only when there is a document to carry it.
    bm_clocks_mark mark;
    int marked = json_path != NULL && bm_clocks_begin(&mark) == BM_OK;
    bm_patch_test test;
    bm_status status = bm_patch_test_run(&options, &test);
    bm_clock_snapshot snapshot;
    int snapped = marked && bm_clocks_end(&mark, &snapshot) == BM_OK;
    if (status != BM_OK && status != BM_ERR_MISMATCH) {
        fprintf(stderr, "bm: gpu: patch-test: %s\n",
                message[0] != '\0' ? message : bm_status_str(status));
        return status == BM_ERR_ARG ? 2 : EXIT_FAILURE;
    }
    // A run whose output matches no reference still has a report, and the
    // outputs in it are what explain the result.
    if (status == BM_ERR_MISMATCH) {
        fprintf(stderr, "bm: gpu: patch-test: %s\n", message);
    }

    status = bm_patch_report_write_json(stdout, test.report, 2, 0);
    int exit_code = test.report->verdict == BM_PATCH_EDITED_CODE_RAN
                        ? EXIT_SUCCESS
                        : EXIT_FAILURE;

    if (status == BM_OK && fputs("\n", stdout) < 0) {
        status = BM_ERR_WRITE;
    }
    if (status == BM_OK && (fflush(stdout) != 0 || ferror(stdout))) {
        status = BM_ERR_WRITE;
    }
    if (status != BM_OK) {
        int error = errno;
        fprintf(stderr, "bm: write error: %s\n", strerror(error));
        bm_patch_test_free(&test);
        return EXIT_FAILURE;
    }

    if (json_path != NULL) {
        // A result needs a sample, so a run that dispatched nothing writes a
        // document with no result; its report is the one on standard output.
        size_t results = test.result.samples.count > 0 ? 1 : 0;
        if (results == 0) {
            fprintf(stderr,
                    "bm: gpu: patch-test: %s holds no result, because the run "
                    "dispatched nothing\n",
                    json_path);
        }
        if (snapped && results > 0) {
            bm_status attached = bm_clocks_attach(&test.result, &snapshot);
            if (attached != BM_OK) {
                fprintf(stderr, "bm: gpu: patch-test: cannot attach the clocks: %s\n",
                        bm_status_str(attached));
                exit_code = EXIT_FAILURE;
            }
        }
        bm_device_info machine;
        bm_status read = bm_device_info_read(&machine);
        if (read != BM_OK) {
            fprintf(stderr,
                    "bm: gpu: patch-test: cannot read device information: %s\n",
                    bm_status_str(read));
            exit_code = EXIT_FAILURE;
        } else {
            bm_status written = bm_results_write_json_file(
                json_path, &machine, &test.result, results);
            if (written == BM_ERR_WRITE) {
                int error = errno;
                fprintf(stderr, "bm: gpu: patch-test: cannot write '%s': %s\n",
                        json_path, strerror(error));
                exit_code = EXIT_FAILURE;
            } else if (written != BM_OK) {
                fprintf(stderr, "bm: gpu: patch-test: cannot write '%s': %s\n",
                        json_path, bm_status_str(written));
                exit_code = EXIT_FAILURE;
            }
        }
    }

    bm_patch_test_free(&test);
    return exit_code;
}
