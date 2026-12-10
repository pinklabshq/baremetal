// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

const char cmd_gpu_summary[] = "compile, inspect and run kernels on the GPU";

static int cmd_corpus(int argc, char **argv);
static int cmd_run_corpus(int argc, char **argv);

extern int cmd_gpu_patch_test(int argc, char **argv);
extern const char cmd_gpu_patch_summary[];
extern int cmd_gpu_coverage(int argc, char **argv);
extern const char cmd_gpu_coverage_summary[];
extern int cmd_gpu_stop_walk(int argc, char **argv);
extern const char cmd_gpu_stop_walk_summary[];
extern int cmd_gpu_isa_table(int argc, char **argv);
extern const char cmd_gpu_isa_table_summary[];

extern int cmd_gpu_disasm(int argc, char **argv);
extern const char cmd_gpu_disasm_summary[];
extern int cmd_gpu_diff(int argc, char **argv);
extern const char cmd_gpu_diff_summary[];
extern int cmd_gpu_confirm(int argc, char **argv);
extern const char cmd_gpu_confirm_summary[];

extern int cmd_gpu_dispatch(int argc, char **argv);
extern const char cmd_gpu_dispatch_summary[];
extern int cmd_gpu_asm(int argc, char **argv);
extern const char cmd_gpu_asm_summary[];

extern int cmd_gpu_cache(int argc, char **argv);
extern const char cmd_gpu_cache_summary[];
extern int cmd_gpu_saxpy(int argc, char **argv);
extern const char cmd_gpu_saxpy_summary[];
extern int cmd_gpu_doorbell(int argc, char **argv);
extern const char cmd_gpu_doorbell_summary[];

struct gpu_command {
    const char *name;
    const char *summary;
    int (*run)(int argc, char **argv);
};

static const struct gpu_command gpu_commands[] = {
    {"corpus", "compile the kernel matrix and write or check its bodies",
     cmd_corpus},
    {"run-corpus", "run corpus rows against their CPU references",
     cmd_run_corpus},
    {"patch-test", cmd_gpu_patch_summary, cmd_gpu_patch_test},
    {"dispatch", cmd_gpu_dispatch_summary, cmd_gpu_dispatch},
    {"coverage", cmd_gpu_coverage_summary, cmd_gpu_coverage},
    {"stop-walk", cmd_gpu_stop_walk_summary, cmd_gpu_stop_walk},
    {"isa-table", cmd_gpu_isa_table_summary, cmd_gpu_isa_table},
    {"disasm", cmd_gpu_disasm_summary, cmd_gpu_disasm},
    {"diff", cmd_gpu_diff_summary, cmd_gpu_diff},
    {"confirm", cmd_gpu_confirm_summary, cmd_gpu_confirm},
    {"asm", cmd_gpu_asm_summary, cmd_gpu_asm},
    {"cache", cmd_gpu_cache_summary, cmd_gpu_cache},
    {"saxpy", cmd_gpu_saxpy_summary, cmd_gpu_saxpy},
    {"doorbell", cmd_gpu_doorbell_summary, cmd_gpu_doorbell},
};

#define GPU_COMMAND_COUNT (sizeof gpu_commands / sizeof gpu_commands[0])

static void gpu_usage(FILE *out)
{
    fprintf(out, "usage: bm gpu <subcommand> [options]\n\n%s\n\nsubcommands:\n",
            cmd_gpu_summary);
    for (size_t i = 0; i < GPU_COMMAND_COUNT; i++) {
        fprintf(out, "  %-12s %s\n", gpu_commands[i].name,
                gpu_commands[i].summary);
    }
}

static void corpus_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu corpus --out <dir>\n"
            "       bm gpu corpus --check [--dir <dir>]\n"
            "       bm gpu corpus --random <n> --seed <s> --out <dir>\n\n"
            "Compiles every row of the kernel matrix at runtime and writes a\n"
            "<name>.metal and <name>.bin pair per row plus index.json. --check\n"
            "compiles the matrix again and compares every body, every source\n"
            "and the index with the ones in the directory (default\n"
            "tests/corpus), naming each file and offset that differs.\n"
            "--random writes n held-out kernels instead of the matrix: each\n"
            "sets two axes of the base kernel, drawn from seed, and none\n"
            "shares a source with a row.\n");
}

static void run_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu run-corpus <name> [--n <count>] [--body <file>]\n"
            "                         [--ref <name>] [--const <value>]\n"
            "       bm gpu run-corpus --all [--n <count>]\n"
            "       bm gpu run-corpus --cross [--n <count>]\n\n"
            "Compiles one row, reloads its pipeline from a binary archive with\n"
            "MTLPipelineOptionFailOnBinaryArchiveMiss, and counts the outputs\n"
            "that differ from the CPU reference. --body replaces the row's\n"
            "code bytes before the reload, --ref compares against another\n"
            "row's reference of the same type, and --const sets the literal\n"
            "that reference reads. --all runs every row on its own reference.\n"
            "--cross runs every row once and compares it with the reference\n"
            "of every row of its type: it fails when two rows that compute\n"
            "different functions agree, or two that compute the same one do\n"
            "not. Exits 2 for a bad argument, 1 for a mismatch or a failure.\n");
}

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

static int fail(const char *command, const char *what, bm_status status,
                const char *message)
{
    fprintf(stderr, "bm: %s: %s: %s\n", command, what,
            message != NULL && message[0] != '\0' ? message
                                                  : bm_status_str(status));
    return status == BM_ERR_ARG ? 2 : EXIT_FAILURE;
}

// Writes each line of report to stderr behind prefix.
static void print_report(const char *prefix, char *report)
{
    for (char *line = report; line != NULL && *line != '\0';) {
        char *end = strchr(line, '\n');
        if (end != NULL) {
            *end = '\0';
        }
        fprintf(stderr, "%s%s\n", prefix, line);
        line = end != NULL ? end + 1 : NULL;
    }
}

static int write_random(const char *out, size_t count, uint64_t seed)
{
    char arch[64];
    char build[64];
    bm_status status =
        bm_corpus_environment(arch, sizeof arch, build, sizeof build);
    if (status != BM_OK) {
        return fail("gpu corpus", "cannot read the machine", status, NULL);
    }
    char message[512] = "";
    status = bm_corpus_write_random(out, count, seed, arch, build, message,
                                    sizeof message);
    if (status != BM_OK) {
        return fail("gpu corpus", out, status, message);
    }
    printf("corpus random kernels=%zu seed=%llu arch=%s build=%s\n", count,
           (unsigned long long)seed, arch, build);
    return EXIT_SUCCESS;
}

static int cmd_corpus(int argc, char **argv)
{
    const char *out = NULL;
    const char *directory = "tests/corpus";
    int check = 0;
    unsigned long random_count = 0;
    unsigned long long seed = 0;
    int have_seed = 0;

    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            corpus_usage(stdout);
            return EXIT_SUCCESS;
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out = argv[++i];
        } else if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            directory = argv[++i];
        } else if (strcmp(argv[i], "--check") == 0) {
            check = 1;
        } else if (strcmp(argv[i], "--random") == 0 && i + 1 < argc) {
            char *end = NULL;
            errno = 0;
            random_count = strtoul(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || errno != 0 ||
                random_count == 0 || random_count > BM_CORPUS_MAX_ROWS) {
                fprintf(stderr, "bm: gpu corpus: --random takes a count from "
                                "1 to %d\n",
                        BM_CORPUS_MAX_ROWS);
                return 2;
            }
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            char *end = NULL;
            errno = 0;
            seed = strtoull(argv[++i], &end, 0);
            if (end == argv[i] || *end != '\0' || errno != 0) {
                fprintf(stderr, "bm: gpu corpus: --seed takes a number\n");
                return 2;
            }
            have_seed = 1;
        } else {
            fprintf(stderr, "bm: gpu corpus: unknown option '%s'\n", argv[i]);
            corpus_usage(stderr);
            return 2;
        }
    }
    if (out == NULL && !check) {
        corpus_usage(stderr);
        return 2;
    }
    if (random_count != 0 || have_seed) {
        if (random_count == 0 || !have_seed || out == NULL || check) {
            fprintf(stderr, "bm: gpu corpus: --random needs --seed and --out, "
                            "and does not take --check\n");
            return 2;
        }
        return write_random(out, random_count, seed);
    }

    char message[512];
    bm_status status = bm_corpus_generate(message, sizeof message);
    if (status != BM_OK) {
        bm_corpus_release();
        return fail("gpu corpus", "cannot generate the corpus", status,
                    message);
    }
    size_t count = bm_corpus_count();

    char arch[64];
    char build[64];
    status = bm_corpus_environment(arch, sizeof arch, build, sizeof build);
    if (status != BM_OK) {
        bm_corpus_release();
        return fail("gpu corpus", "cannot read the machine", status, NULL);
    }

    int result = EXIT_SUCCESS;
    if (out != NULL) {
        status = bm_corpus_write(out, arch, build, message, sizeof message);
        if (status != BM_OK) {
            bm_corpus_release();
            return fail("gpu corpus", out, status, message);
        }
        size_t sources = 0;
        size_t bodies = 0;
        bm_corpus_distinct(&sources, &bodies);
        printf("corpus sources=%zu bodies=%zu\n", sources, bodies);
        printf("corpus kernels=%zu arch=%s build=%s\n", count, arch, build);
    }

    if (check) {
        char *report = NULL;
        size_t report_size = 0;
        size_t differences = 0;
        FILE *memory = open_memstream(&report, &report_size);
        if (memory == NULL) {
            bm_corpus_release();
            return fail("gpu corpus", "corpus check", BM_ERR_MEMORY, NULL);
        }
        status = bm_corpus_check(directory, arch, build, memory, &differences);
        fclose(memory);
        print_report("bm: gpu: corpus check: ", report);
        free(report);
        if (status != BM_OK) {
            bm_corpus_release();
            return fail("gpu corpus", "corpus check", status, NULL);
        }
        if (differences != 0) {
            result = EXIT_FAILURE;
        } else {
            printf("corpus check ok kernels=%zu\n", count);
        }
    }

    bm_corpus_release();
    return result;
}

static int run_all(uint32_t elements)
{
    size_t count = bm_corpus_count();
    size_t failed = 0;
    uint64_t total = 0;
    for (size_t i = 0; i < count; i++) {
        const bm_corpus_entry *row = bm_corpus_entry_at(i);
        char message[512];
        bm_corpus_result result;
        bm_status status = bm_corpus_run(row->name, NULL, NULL, 0, 0.0f,
                                         elements, &result, message,
                                         sizeof message);
        if (status != BM_OK) {
            fail("gpu run-corpus", row->name, status, message);
            failed++;
            continue;
        }
        printf("%s n=%u mismatches=%u\n", row->name, result.elements,
               result.mismatches);
        total += result.mismatches;
        failed += result.mismatches != 0;
    }
    printf("run-corpus rows=%zu mismatches=%llu\n", count,
           (unsigned long long)total);
    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

// Runs every row once and compares its output with the reference of every row
// of its type.
static int run_cross(uint32_t elements)
{
    size_t count = bm_corpus_count();
    bm_corpus_output *outputs = calloc(count, sizeof *outputs);
    if (outputs == NULL) {
        return fail("gpu run-corpus", "--cross", BM_ERR_MEMORY, NULL);
    }

    int result = EXIT_SUCCESS;
    char message[512] = "";
    for (size_t i = 0; i < count && result == EXIT_SUCCESS; i++) {
        bm_status status =
            bm_corpus_dispatch(bm_corpus_entry_at(i)->name, NULL, elements,
                               &outputs[i], message, sizeof message);
        if (status != BM_OK) {
            result = fail("gpu run-corpus", bm_corpus_entry_at(i)->name,
                          status, message);
        }
    }

    bm_corpus_cross_result crossed;
    if (result == EXIT_SUCCESS) {
        char *report = NULL;
        size_t report_size = 0;
        FILE *memory = open_memstream(&report, &report_size);
        bm_status status = BM_ERR_MEMORY;
        if (memory != NULL) {
            status = bm_corpus_cross(outputs, memory, &crossed, message,
                                     sizeof message);
            fclose(memory);
        }
        print_report("bm: gpu run-corpus: ", report);
        free(report);
        if (status != BM_OK) {
            result = fail("gpu run-corpus", "--cross", status, message);
        }
    }

    for (size_t i = 0; i < count; i++) {
        bm_corpus_output_free(&outputs[i]);
    }
    free(outputs);
    if (result != EXIT_SUCCESS) {
        return result;
    }
    printf("run-corpus cross rows=%zu pairs=%zu mismatched=%zu equal=%zu "
           "unexpected=%zu\n",
           count, crossed.pairs, crossed.mismatched, crossed.equal,
           crossed.unexpected);
    return crossed.unexpected == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

static int cmd_run_corpus(int argc, char **argv)
{
    const char *name = NULL;
    const char *body = NULL;
    const char *ref = NULL;
    uint32_t elements = 4096;
    int have_constant = 0;
    float constant = 0.0f;
    int all = 0;
    int cross = 0;

    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            run_usage(stdout);
            return EXIT_SUCCESS;
        } else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
            char *end = NULL;
            errno = 0;
            unsigned long value = strtoul(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || errno != 0 || value == 0 ||
                value > 16777216) {
                fprintf(stderr, "bm: gpu run-corpus: --n takes a count from 1 "
                                "to 16777216\n");
                return 2;
            }
            elements = (uint32_t)value;
        } else if (strcmp(argv[i], "--body") == 0 && i + 1 < argc) {
            body = argv[++i];
        } else if (strcmp(argv[i], "--ref") == 0 && i + 1 < argc) {
            ref = argv[++i];
        } else if (strcmp(argv[i], "--const") == 0 && i + 1 < argc) {
            char *end = NULL;
            constant = strtof(argv[++i], &end);
            if (end == argv[i] || *end != '\0') {
                fprintf(stderr, "bm: gpu run-corpus: --const takes a number\n");
                return 2;
            }
            have_constant = 1;
        } else if (strcmp(argv[i], "--all") == 0) {
            all = 1;
        } else if (strcmp(argv[i], "--cross") == 0) {
            cross = 1;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "bm: gpu run-corpus: unknown option '%s'\n",
                    argv[i]);
            run_usage(stderr);
            return 2;
        } else if (name == NULL) {
            name = argv[i];
        } else {
            fprintf(stderr, "bm: gpu run-corpus: one row at a time\n");
            return 2;
        }
    }

    if (all || cross) {
        if (all && cross) {
            fprintf(stderr, "bm: gpu run-corpus: --all and --cross are two "
                            "different runs\n");
            return 2;
        }
        if (name != NULL || body != NULL || ref != NULL || have_constant) {
            fprintf(stderr, "bm: gpu run-corpus: %s runs every row on the "
                            "references it already has, without a row, "
                            "--body, --ref or --const\n",
                    all ? "--all" : "--cross");
            return 2;
        }
        return all ? run_all(elements) : run_cross(elements);
    }

    if (name == NULL) {
        run_usage(stderr);
        return 2;
    }

    char message[512];
    bm_corpus_result result;
    bm_status status = bm_corpus_run(name, body, ref, have_constant, constant,
                                     elements, &result, message,
                                     sizeof message);
    if (status != BM_OK) {
        return fail("gpu run-corpus", name, status, message);
    }
    printf("%s n=%u mismatches=%u\n", name, result.elements,
           result.mismatches);
    if (result.mismatches != 0) {
        fprintf(stderr, "bm: gpu run-corpus: %s: first mismatch at %u\n", name,
                result.first_mismatch);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int cmd_gpu(int argc, char **argv)
{
    if (argc < 1) {
        gpu_usage(stderr);
        return 2;
    }
    if (is_help(argv[0])) {
        gpu_usage(stdout);
        return EXIT_SUCCESS;
    }
    for (size_t i = 0; i < GPU_COMMAND_COUNT; i++) {
        if (strcmp(argv[0], gpu_commands[i].name) == 0) {
            return gpu_commands[i].run(argc - 1, argv + 1);
        }
    }
    fprintf(stderr, "bm: gpu: unknown subcommand '%s'\n", argv[0]);
    gpu_usage(stderr);
    return 2;
}
