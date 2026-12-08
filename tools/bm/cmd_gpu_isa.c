// SPDX-License-Identifier: Apache-2.0
#include <dirent.h>
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <limits.h>
#include <mach-o/dyld.h>
#include <crt_externs.h>
#include <spawn.h>

#include <baremetal/baremetal.h>

#include "json_write.h"

const char cmd_gpu_coverage_summary[] =
    "segment every body of a corpus directory into instructions";
const char cmd_gpu_stop_walk_summary[] =
    "write the stop instruction at each boundary and run the kernel";
const char cmd_gpu_isa_table_summary[] = "print the encoding table";

// The longest one patched run may take before it counts as hung.
#define STOP_WALK_WATCHDOG_MS 2000

// Where a kernel run by path writes its second output: this many elements into
// buffer 0, the only buffer the run path reads back.
#define STOP_WALK_SECOND_OUTPUT BM_CORPUS_HEADROOM

#define MAX_INSNS 8192

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

static unsigned char *read_file(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    size_t capacity = 4096;
    size_t length = 0;
    unsigned char *bytes = malloc(capacity);
    while (bytes != NULL) {
        length += fread(bytes + length, 1, capacity - length, file);
        if (length < capacity) {
            break;
        }
        unsigned char *grown = realloc(bytes, capacity * 2);
        if (grown == NULL) {
            free(bytes);
            bytes = NULL;
            break;
        }
        bytes = grown;
        capacity *= 2;
    }
    int failed = ferror(file);
    fclose(file);
    if (failed) {
        free(bytes);
        errno = EIO;
        return NULL;
    }
    *size = length;
    return bytes;
}

// ---------------------------------------------------------------------------
// coverage

// The programs index.json records for one body.
struct indexed_body {
    char name[BM_CORPUS_NAME_BYTES];
    size_t start_count;
    size_t starts[BM_ISA_MAX_RANGES];
    char names[BM_ISA_MAX_RANGES][48];
};

// Copies the JSON string that starts after the opening quote at text into out.
// The names index.json holds carry no escapes.
static const char *copy_string(const char *text, char *out, size_t size)
{
    size_t n = 0;
    while (text[n] != '\0' && text[n] != '"') {
        n++;
    }
    if (text[n] != '"' || n >= size) {
        return NULL;
    }
    memcpy(out, text, n);
    out[n] = '\0';
    return text + n + 1;
}

// Reads the name and the programs of every entry of an index.json written by
// bm gpu corpus. Returns the number read, or -1 when the text does not have
// that shape.
static long read_index(const char *text, struct indexed_body *bodies,
                       size_t capacity)
{
    const char *at = strstr(text, "\"entries\"");
    if (at == NULL) {
        return -1;
    }
    size_t count = 0;
    while ((at = strstr(at, "{\"name\": \"")) != NULL) {
        if (count == capacity) {
            return -1;
        }
        struct indexed_body *body = &bodies[count];
        memset(body, 0, sizeof *body);
        at = copy_string(at + 10, body->name, sizeof body->name);
        if (at == NULL) {
            return -1;
        }
        const char *programs = strstr(at, "\"programs\": [");
        const char *next = strstr(at, "{\"name\": \"");
        if (programs == NULL) {
            return -1;
        }
        at = programs + 13;
        const char *end = strchr(at, ']');
        if (end == NULL) {
            return -1;
        }
        while ((next = strstr(at, "{\"name\": \"")) != NULL && next < end) {
            if (body->start_count == BM_ISA_MAX_RANGES) {
                return -1;
            }
            at = copy_string(next + 10, body->names[body->start_count],
                             sizeof body->names[0]);
            const char *offset = at != NULL ? strstr(at, "\"offset\": ") : NULL;
            if (offset == NULL || offset > end) {
                return -1;
            }
            body->starts[body->start_count++] =
                (size_t)strtoull(offset + 10, NULL, 10);
            at = offset + 10;
        }
        at = end + 1;
        count++;
    }
    return (long)count;
}

static int compare_names(const void *left, const void *right)
{
    return strcmp(*(char *const *)left, *(char *const *)right);
}

struct coverage_total {
    size_t bodies;
    size_t failed;
    size_t code_bytes;
    size_t padding_bytes;
    size_t segmented_bytes;
    size_t unknown;
};

struct halfword_count {
    unsigned value;
    size_t count;
};

static void count_halfword(struct halfword_count *counts, size_t *used,
                           unsigned value)
{
    for (size_t i = 0; i < *used; i++) {
        if (counts[i].value == value) {
            counts[i].count++;
            return;
        }
    }
    if (*used < 65536) {
        counts[*used].value = value;
        counts[*used].count = 1;
        (*used)++;
    }
}

static int compare_counts(const void *left, const void *right)
{
    const struct halfword_count *a = left;
    const struct halfword_count *b = right;
    if (a->count != b->count) {
        return a->count < b->count ? 1 : -1;
    }
    return a->value < b->value ? -1 : a->value > b->value;
}

// part of whole in tenths of a percent, rounded down, so only part == whole
// prints as 100.0.
static size_t tenths(size_t part, size_t whole)
{
    return whole == 0 ? 1000 : (size_t)((uint64_t)part * 1000 / whole);
}

static void coverage_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu coverage <dir> [--json-out <file>]\n\n"
            "Splits the code of every <name>.bin in <dir> into instructions\n"
            "with the length rule. The programs of a body start where the\n"
            "index.json entry of the same name places them; a body without one\n"
            "is read as programs that each end at a stop, the next starting\n"
            "after the fill that follows it. A program's code ends at its stop\n"
            "and the bytes up to the next program are padding.\n\n"
            "Prints one line per body, then the first halfwords of the\n"
            "instructions no table row matches with their counts, then the\n"
            "total. --json-out writes the totals as JSON. Exits 1 when a\n"
            "program runs out of bytes before its stop, naming the file and\n"
            "the offset, and 2 for a usage error.\n");
}

static int coverage_json(const char *path, const struct coverage_total *total)
{
    FILE *out = fopen(path, "w");
    if (out == NULL) {
        fprintf(stderr, "bm: gpu coverage: cannot write %s: %s\n", path,
                strerror(errno));
        return EXIT_FAILURE;
    }
    size_t percent = tenths(total->segmented_bytes, total->code_bytes);
    int written = fprintf(
        out,
        "{\n  \"bodies\": %zu,\n  \"failed\": %zu,\n  \"code_bytes\": %zu,\n"
        "  \"padding_bytes\": %zu,\n  \"segmented_bytes\": %zu,\n"
        "  \"segmented_percent\": %zu.%zu,\n  \"unknown\": %zu\n}\n",
        total->bodies, total->failed, total->code_bytes, total->padding_bytes,
        total->segmented_bytes, percent / 10, percent % 10, total->unknown);
    if (fclose(out) != 0 || written < 0) {
        fprintf(stderr, "bm: gpu coverage: cannot write %s\n", path);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int cmd_gpu_coverage(int argc, char **argv)
{
    const char *directory = NULL;
    const char *json_path = NULL;
    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            coverage_usage(stdout);
            return EXIT_SUCCESS;
        } else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else if (argv[i][0] == '-' || directory != NULL) {
            fprintf(stderr, "bm: gpu coverage: unexpected argument '%s'\n",
                    argv[i]);
            coverage_usage(stderr);
            return 2;
        } else {
            directory = argv[i];
        }
    }
    if (directory == NULL) {
        coverage_usage(stderr);
        return 2;
    }

    DIR *dir = opendir(directory);
    if (dir == NULL) {
        fprintf(stderr, "bm: gpu coverage: %s: %s\n", directory,
                strerror(errno));
        return 2;
    }
    size_t file_count = 0;
    size_t file_capacity = 256;
    char **files = malloc(file_capacity * sizeof *files);
    struct dirent *entry;
    while (files != NULL && (entry = readdir(dir)) != NULL) {
        size_t length = strlen(entry->d_name);
        if (length <= 4 || strcmp(entry->d_name + length - 4, ".bin") != 0) {
            continue;
        }
        if (file_count == file_capacity) {
            char **grown = realloc(files, 2 * file_capacity * sizeof *files);
            if (grown == NULL) {
                break;
            }
            files = grown;
            file_capacity *= 2;
        }
        files[file_count] = strdup(entry->d_name);
        if (files[file_count] == NULL) {
            break;
        }
        file_count++;
    }
    closedir(dir);
    if (files == NULL) {
        fprintf(stderr, "bm: gpu coverage: out of memory\n");
        return EXIT_FAILURE;
    }
    qsort(files, file_count, sizeof *files, compare_names);

    char path[1024];
    snprintf(path, sizeof path, "%s/index.json", directory);
    size_t index_size = 0;
    unsigned char *index_text = read_file(path, &index_size);
    struct indexed_body *indexed = NULL;
    long indexed_count = 0;
    if (index_text != NULL) {
        char *text = realloc(index_text, index_size + 1);
        indexed = calloc(BM_CORPUS_MAX_ROWS * 4, sizeof *indexed);
        if (text == NULL || indexed == NULL) {
            free(text != NULL ? text : (char *)index_text);
            free(indexed);
            fprintf(stderr, "bm: gpu coverage: out of memory\n");
            return EXIT_FAILURE;
        }
        text[index_size] = '\0';
        indexed_count = read_index(text, indexed, BM_CORPUS_MAX_ROWS * 4);
        free(text);
        if (indexed_count < 0) {
            fprintf(stderr, "bm: gpu coverage: %s is not an index bm gpu "
                            "corpus wrote\n",
                    path);
            free(indexed);
            return EXIT_FAILURE;
        }
    }

    static bm_insn insns[MAX_INSNS];
    static struct halfword_count unmatched[65536];
    size_t unmatched_used = 0;
    struct coverage_total total = {0};
    int result = EXIT_SUCCESS;

    for (size_t f = 0; f < file_count; f++) {
        snprintf(path, sizeof path, "%s/%s", directory, files[f]);
        size_t size = 0;
        unsigned char *body = read_file(path, &size);
        if (body == NULL) {
            fprintf(stderr, "bm: gpu coverage: %s: %s\n", path,
                    strerror(errno));
            result = EXIT_FAILURE;
            total.failed++;
            continue;
        }
        char name[BM_CORPUS_NAME_BYTES];
        snprintf(name, sizeof name, "%.*s", (int)(strlen(files[f]) - 4),
                 files[f]);

        size_t starts[BM_ISA_MAX_RANGES];
        const char *names[BM_ISA_MAX_RANGES];
        size_t start_count = 0;
        for (long i = 0; i < indexed_count; i++) {
            if (strcmp(indexed[i].name, name) == 0) {
                start_count = indexed[i].start_count;
                for (size_t p = 0; p < start_count; p++) {
                    starts[p] = indexed[i].starts[p];
                    names[p] = indexed[i].names[p];
                }
                break;
            }
        }

        bm_isa_body segmented;
        size_t count = 0;
        bm_status status;
        if (start_count == 0) {
            status = bm_isa_program_starts(body, size, starts,
                                           BM_ISA_MAX_RANGES, &start_count,
                                           &segmented);
            for (size_t p = 0; p < start_count; p++) {
                names[p] = NULL;
            }
        } else {
            status = BM_OK;
        }
        if (status == BM_OK) {
            status = bm_isa_segment(body, size, starts, names, start_count,
                                    insns, MAX_INSNS, &count, &segmented);
        }
        total.bodies++;
        if (status == BM_OK && count > MAX_INSNS) {
            status = BM_ERR_RANGE;
        }
        if (status != BM_OK) {
            if (status == BM_ERR_FORMAT && segmented.fault_needed != 0) {
                fprintf(stderr,
                        "bm: gpu coverage: %s: segmentation ran out of bytes "
                        "at 0x%04zx: the instruction there needs %zu bytes and "
                        "%zu are left\n",
                        path, segmented.fault_offset, segmented.fault_needed,
                        segmented.fault_left);
            } else if (status == BM_ERR_FORMAT && segmented.fault_left == 0) {
                fprintf(stderr,
                        "bm: gpu coverage: %s: segmentation ran out of bytes "
                        "at 0x%04zx: the program ends there without a stop\n",
                        path, segmented.fault_offset);
            } else if (status == BM_ERR_FORMAT) {
                fprintf(stderr,
                        "bm: gpu coverage: %s: segmentation ran out of bytes "
                        "at 0x%04zx: %zu left, too few to read the "
                        "instruction's length\n",
                        path, segmented.fault_offset, segmented.fault_left);
            } else {
                fprintf(stderr, "bm: gpu coverage: %s: %s\n", path,
                        bm_status_str(status));
                segmented.code_bytes = size;
                segmented.segmented_bytes = 0;
                segmented.padding_bytes = 0;
            }
            size_t percent =
                tenths(segmented.segmented_bytes, segmented.code_bytes);
            printf("%s code=%zu padding=%zu insns=- unknown=- "
                   "segmented=%zu.%zu%%\n",
                   name, segmented.code_bytes, segmented.padding_bytes,
                   percent / 10, percent % 10);
            total.code_bytes += segmented.code_bytes;
            total.segmented_bytes += segmented.segmented_bytes;
            total.padding_bytes += segmented.padding_bytes;
            total.failed++;
            result = EXIT_FAILURE;
            free(body);
            continue;
        }

        for (size_t i = 0; i < count; i++) {
            if (insns[i].encoding == NULL) {
                const unsigned char *at = body + insns[i].offset;
                count_halfword(unmatched, &unmatched_used,
                               (unsigned)at[0] | (unsigned)at[1] << 8);
            }
        }
        printf("%s code=%zu padding=%zu insns=%zu unknown=%zu "
               "segmented=100.0%%\n",
               name, segmented.code_bytes, segmented.padding_bytes, count,
               segmented.unknown);
        total.code_bytes += segmented.code_bytes;
        total.segmented_bytes += segmented.segmented_bytes;
        total.padding_bytes += segmented.padding_bytes;
        total.unknown += segmented.unknown;
        free(body);
    }
    for (size_t f = 0; f < file_count; f++) {
        free(files[f]);
    }
    free(files);
    free(indexed);

    qsort(unmatched, unmatched_used, sizeof unmatched[0], compare_counts);
    for (size_t i = 0; i < unmatched_used; i++) {
        printf("unmatched 0x%04x count=%zu\n", unmatched[i].value,
               unmatched[i].count);
    }
    size_t percent = tenths(total.segmented_bytes, total.code_bytes);
    printf("coverage bodies=%zu code_bytes=%zu padding_bytes=%zu "
           "segmented=%zu.%zu%% unknown=%zu\n",
           total.bodies, total.code_bytes, total.padding_bytes, percent / 10,
           percent % 10, total.unknown);
    if (json_path != NULL && coverage_json(json_path, &total) != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    return result;
}

// ---------------------------------------------------------------------------
// stop-walk

// What one patched run reported back to the parent.
struct walk_run {
    int status;
    uint32_t out;
    uint32_t out2;
    int compared;
    uint32_t mismatches;
    char message[200];
};

enum walk_outcome {
    WALK_COMPLETED,
    WALK_ERROR,
    WALK_TIMEOUT,
    WALK_CRASHED,
};

static const char *const outcome_names[] = {"completed", "error", "timeout",
                                            "crashed"};

// Runs one step of the walk in a new bm process with a watchdog. Metal does
// not survive a fork, so the child is this executable started afresh with
// --child, and a run that hangs or faults is killed or reaped without leaving
// this process in a bad state.
static enum walk_outcome in_child(const char *mode, const char *target,
                                  const char *archive_path, uint32_t elements,
                                  int timeout_ms, struct walk_run *run)
{
    memset(run, 0, sizeof *run);
    char executable[PATH_MAX];
    uint32_t executable_size = sizeof executable;
    if (_NSGetExecutablePath(executable, &executable_size) != 0) {
        snprintf(run->message, sizeof run->message,
                 "cannot find this executable");
        return WALK_CRASHED;
    }
    int pipes[2];
    if (pipe(pipes) != 0) {
        snprintf(run->message, sizeof run->message, "pipe: %s",
                 strerror(errno));
        return WALK_CRASHED;
    }
    char count[16];
    snprintf(count, sizeof count, "%u", elements);
    char *const arguments[] = {executable,           "gpu",
                               "stop-walk",          "--child",
                               (char *)mode,         (char *)target,
                               (char *)archive_path, count,
                               NULL};
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, pipes[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, pipes[0]);
    pid_t pid;
    fflush(stdout);
    fflush(stderr);
    int spawned = posix_spawn(&pid, executable, &actions, NULL, arguments,
                              *_NSGetEnviron());
    posix_spawn_file_actions_destroy(&actions);
    close(pipes[1]);
    if (spawned != 0) {
        close(pipes[0]);
        snprintf(run->message, sizeof run->message, "posix_spawn: %s",
                 strerror(spawned));
        return WALK_CRASHED;
    }

    struct timespec started;
    clock_gettime(CLOCK_MONOTONIC, &started);
    size_t received = 0;
    enum walk_outcome outcome = WALK_CRASHED;
    for (;;) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        long elapsed = (now.tv_sec - started.tv_sec) * 1000 +
                       (now.tv_nsec - started.tv_nsec) / 1000000;
        if (elapsed >= timeout_ms) {
            outcome = WALK_TIMEOUT;
            break;
        }
        struct pollfd poller = {.fd = pipes[0], .events = POLLIN};
        int ready = poll(&poller, 1, (int)(timeout_ms - elapsed));
        if (ready <= 0) {
            continue;
        }
        ssize_t got = read(pipes[0], (char *)run + received,
                           sizeof *run - received);
        if (got < 0 && errno == EINTR) {
            continue;
        }
        if (got <= 0) {
            break;
        }
        received += (size_t)got;
        if (received == sizeof *run) {
            outcome = run->status == BM_OK ? WALK_COMPLETED : WALK_ERROR;
            break;
        }
    }
    close(pipes[0]);
    if (outcome == WALK_TIMEOUT) {
        kill(pid, SIGKILL);
    }
    int wait_status = 0;
    while (waitpid(pid, &wait_status, 0) < 0 && errno == EINTR) {
    }
    if (outcome == WALK_CRASHED) {
        memset(run, 0, sizeof *run);
        if (WIFSIGNALED(wait_status)) {
            snprintf(run->message, sizeof run->message, "killed by signal %d",
                     WTERMSIG(wait_status));
        } else {
            snprintf(run->message, sizeof run->message,
                     "exited %d without a result", WEXITSTATUS(wait_status));
        }
    }
    return outcome;
}

// The corpus row named name, or a kernel read from the file at name, which
// the run path treats as a row of the base kernel's buffers.
static const bm_corpus_entry *resolve_target(const char *name, int *is_row)
{
    static bm_corpus_entry kernel;
    static char source[BM_CORPUS_SOURCE_BYTES];
    const bm_corpus_entry *row = bm_corpus_find(name);
    *is_row = row != NULL;
    if (row != NULL) {
        return row;
    }
    size_t length = 0;
    unsigned char *text = read_file(name, &length);
    if (text == NULL) {
        return NULL;
    }
    if (length >= sizeof source) {
        free(text);
        errno = EFBIG;
        return NULL;
    }
    memcpy(source, text, length);
    source[length] = '\0';
    free(text);
    memset(&kernel, 0, sizeof kernel);
    snprintf(kernel.name, sizeof kernel.name, "kernel");
    kernel.type = BM_CORPUS_TYPE_F32;
    kernel.live = 1;
    kernel.buffer = 'x';
    kernel.source = source;
    return &kernel;
}

// The child side of in_child: compiles the target into archive_path, or runs
// the archive there, and writes one walk_run to standard output.
static int stop_walk_child(int argc, char **argv)
{
    struct walk_run run;
    memset(&run, 0, sizeof run);
    if (argc != 4) {
        return 2;
    }
    int is_row = 0;
    const bm_corpus_entry *entry = resolve_target(argv[1], &is_row);
    uint32_t elements = (uint32_t)strtoul(argv[3], NULL, 10);
    if (entry == NULL || elements == 0) {
        run.status = BM_ERR_ARG;
        snprintf(run.message, sizeof run.message, "cannot read %s", argv[1]);
    } else if (strcmp(argv[0], "compile") == 0) {
        run.status = bm_corpus_compile(entry, argv[2], run.message,
                                       sizeof run.message);
    } else {
        bm_corpus_output output;
        run.status = bm_corpus_execute(entry, argv[2], elements, &output,
                                       run.message, sizeof run.message);
        if (run.status == BM_OK) {
            memcpy(&run.out, output.out, sizeof run.out);
            memcpy(&run.out2,
                   (const unsigned char *)output.out +
                       (size_t)STOP_WALK_SECOND_OUTPUT * sizeof(float),
                   sizeof run.out2);
            if (is_row) {
                bm_corpus_result compared = {0};
                run.compared = bm_corpus_compare(entry, &output, 0, 0.0f,
                                                 &compared, run.message,
                                                 sizeof run.message) == BM_OK;
                run.mismatches = compared.mismatches;
            }
            bm_corpus_output_free(&output);
        }
    }
    return fwrite(&run, sizeof run, 1, stdout) == 1 && fflush(stdout) == 0
               ? EXIT_SUCCESS
               : EXIT_FAILURE;
}

static void stop_walk_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu stop-walk <row | kernel.metal> [--at <where>] "
            "[--n <count>]\n\n"
            "Compiles a corpus row, or a kernel whose entry point is named "
            BM_CORPUS_FUNCTION " and\n"
            "whose buffers are those of a corpus row, into a binary archive.\n"
            "Then, for each offset, writes the stop instruction there and\n"
            "runs the patched archive through the corpus run path, each run in\n"
            "its own process with a %d ms watchdog. One line per offset gives\n"
            "the length of the instruction it starts, the command buffer's\n"
            "status (completed, error, timeout, crashed) and the first word of\n"
            "each output. A row's output is buffer 0, with its mismatches\n"
            "against the row's reference; a kernel by path writes out at\n"
            "buffer 0 and out2 %u elements into it. A word still zero prints\n"
            "as sentinel.\n\n"
            "  --at all          every instruction start the length rule finds\n"
            "                    (the default)\n"
            "  --at interior     every even offset inside an instruction, each\n"
            "                    after the run at its instruction's start, with\n"
            "                    same_as_start=yes|no\n"
            "  --at 0x44,0x46    the listed body offsets, also in a body the\n"
            "                    length rule cannot split\n"
            "  --n <count>       threads to run (4096 by default, and at most\n"
            "                    4096 for a kernel by path)\n\n"
            "After the total, one line per program gives the same counts for\n"
            "the offsets inside it, so the constant program's runs are read\n"
            "apart from the main program's.\n\n"
            "A hang or a fault is a result: the exit code is 0 when every run\n"
            "reported, 1 when the kernel could not be compiled, or could not\n"
            "be segmented for all or interior, and 2 for a usage error. --child is how the walk starts each\n"
            "step in a new process; it is not meant to be called directly.\n",
            STOP_WALK_WATCHDOG_MS, STOP_WALK_SECOND_OUTPUT);
}

static void print_word(const char *label, uint32_t bits)
{
    if (bits == 0) {
        printf(" %s=sentinel", label);
        return;
    }
    float value;
    memcpy(&value, &bits, sizeof value);
    printf(" %s=%g", label, (double)value);
}

static int same_run(enum walk_outcome a, const struct walk_run *x,
                    enum walk_outcome b, const struct walk_run *y)
{
    return a == b && x->out == y->out && x->out2 == y->out2 &&
           x->mismatches == y->mismatches;
}

// Reads a list of offsets such as 0x44,0x46 into offsets.
static size_t parse_offsets(const char *text, size_t *offsets, size_t capacity,
                            int *bad)
{
    size_t count = 0;
    *bad = 0;
    while (*text != '\0') {
        char *end = NULL;
        errno = 0;
        unsigned long long value = strtoull(text, &end, 0);
        if (end == text || errno != 0 || (*end != ',' && *end != '\0') ||
            count == capacity) {
            *bad = 1;
            return 0;
        }
        offsets[count++] = (size_t)value;
        text = *end == ',' ? end + 1 : end;
    }
    *bad = count == 0;
    return count;
}

int cmd_gpu_stop_walk(int argc, char **argv)
{
    if (argc > 0 && strcmp(argv[0], "--child") == 0) {
        return stop_walk_child(argc - 1, argv + 1);
    }
    const char *target_name = NULL;
    const char *at = "all";
    uint32_t elements = 4096;
    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            stop_walk_usage(stdout);
            return EXIT_SUCCESS;
        } else if (strcmp(argv[i], "--at") == 0 && i + 1 < argc) {
            at = argv[++i];
        } else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
            char *end = NULL;
            errno = 0;
            unsigned long value = strtoul(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || errno != 0 || value == 0 ||
                value > 16777216) {
                fprintf(stderr, "bm: gpu stop-walk: --n takes a count from 1 "
                                "to 16777216\n");
                return 2;
            }
            elements = (uint32_t)value;
        } else if (argv[i][0] == '-' || target_name != NULL) {
            fprintf(stderr, "bm: gpu stop-walk: unexpected argument '%s'\n",
                    argv[i]);
            stop_walk_usage(stderr);
            return 2;
        } else {
            target_name = argv[i];
        }
    }
    if (target_name == NULL) {
        stop_walk_usage(stderr);
        return 2;
    }

    int is_row = 0;
    if (resolve_target(target_name, &is_row) == NULL) {
        fprintf(stderr, "bm: gpu stop-walk: %s is neither a corpus row nor a "
                        "readable kernel of at most %d bytes: %s\n",
                target_name, BM_CORPUS_SOURCE_BYTES - 1, strerror(errno));
        return 2;
    }
    if (!is_row && elements > STOP_WALK_SECOND_OUTPUT) {
        fprintf(stderr, "bm: gpu stop-walk: a kernel by path runs at most %u "
                        "threads, so out and out2 do not overlap\n",
                STOP_WALK_SECOND_OUTPUT);
        return 2;
    }

    char directory[] = "/tmp/bm-stop-walk-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        fprintf(stderr, "bm: gpu stop-walk: mkdtemp: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }
    char base_path[1100];
    char run_path[1100];
    snprintf(base_path, sizeof base_path, "%s/base.archive", directory);
    snprintf(run_path, sizeof run_path, "%s/run.archive", directory);

    int result = EXIT_SUCCESS;
    struct walk_run run;
    // Compiling takes longer than a run, and a compile that hangs is not a
    // result of the walk, so it gets its own, longer limit.
    enum walk_outcome compiled =
        in_child("compile", target_name, base_path, elements, 60000, &run);
    bm_archive archive;
    memset(&archive, 0, sizeof archive);
    bm_archive_section *compute = NULL;
    bm_corpus_code code;
    unsigned char *body = NULL;
    static bm_insn insns[MAX_INSNS];
    size_t count = 0;
    bm_isa_body segmented;
    memset(&segmented, 0, sizeof segmented);

    if (compiled != WALK_COMPLETED) {
        fprintf(stderr, "bm: gpu stop-walk: %s: cannot compile: %s\n",
                target_name,
                run.message[0] != '\0' ? run.message : outcome_names[compiled]);
        result = EXIT_FAILURE;
    } else if (bm_archive_open(base_path, &archive) != BM_OK ||
               (compute = bm_archive_find_section(&archive, "__TEXT",
                                                  "__compute")) == NULL ||
               bm_corpus_code_range(archive.bytes + compute->file_offset,
                                    (size_t)compute->size,
                                    &code) != BM_OK ||
               code.program_count == 0) {
        fprintf(stderr, "bm: gpu stop-walk: %s: the archive holds no code "
                        "with a symbol table\n",
                target_name);
        result = EXIT_FAILURE;
    } else {
        body = malloc(code.size);
        if (body == NULL) {
            result = EXIT_FAILURE;
        } else {
            memcpy(body, archive.bytes + compute->file_offset + code.offset,
                   code.size);
            size_t starts[BM_ISA_MAX_RANGES];
            const char *names[BM_ISA_MAX_RANGES];
            for (size_t p = 0; p < code.program_count; p++) {
                starts[p] = (size_t)code.programs[p].offset;
                names[p] = code.programs[p].name;
            }
            bm_status status = bm_isa_segment(
                body, code.size, starts, names, code.program_count, insns,
                MAX_INSNS, &count, &segmented);
            // Listed offsets need no boundaries, so a body the rule cannot
            // split can still be walked at them; the lines then name the
            // instruction only where segmentation reached it.
            int listed = strcmp(at, "all") != 0 && strcmp(at, "interior") != 0;
            if (count > MAX_INSNS) {
                count = MAX_INSNS;
                status = BM_ERR_RANGE;
            }
            if (status != BM_OK) {
                fprintf(stderr,
                        "bm: gpu stop-walk: %s: segmentation failed at "
                        "0x%04zx%s\n",
                        target_name, segmented.fault_offset,
                        listed ? "; walking the listed offsets anyway" : "");
                result = listed ? EXIT_SUCCESS : EXIT_FAILURE;
            }
        }
    }

    size_t listed[512];
    size_t listed_count = 0;
    int interior = strcmp(at, "interior") == 0;
    if (result == EXIT_SUCCESS && strcmp(at, "all") != 0 && !interior) {
        int bad = 0;
        listed_count = parse_offsets(at, listed, 512, &bad);
        if (bad) {
            fprintf(stderr, "bm: gpu stop-walk: --at takes all, interior or "
                            "a list of offsets such as 0x44,0x46\n");
            result = 2;
        }
    }

    const bm_isa_encoding *stop = bm_isa_stop();
    size_t runs = 0;
    size_t outcomes[4] = {0};
    size_t interior_runs = 0;
    size_t interior_same = 0;
    // The same counts for each program, so the constant program's runs are
    // never read as boundaries of the main one.
    struct {
        size_t runs;
        size_t outcomes[4];
        size_t interior_runs;
        size_t interior_same;
    } per_program[BM_ISA_MAX_RANGES];
    memset(per_program, 0, sizeof per_program);

    // One pass per instruction (all, interior) or per listed offset.
    size_t passes = result != EXIT_SUCCESS ? 0
                    : listed_count != 0    ? listed_count
                                           : count;
    for (size_t pass = 0; pass < passes; pass++) {
        size_t first;
        size_t last;
        const bm_insn *insn = NULL;
        if (listed_count != 0) {
            first = last = listed[pass];
            for (size_t i = 0; i < count; i++) {
                if (insns[i].offset <= first &&
                    first < insns[i].offset + insns[i].length) {
                    insn = &insns[i];
                }
            }
        } else {
            insn = &insns[pass];
            for (size_t p = 0; p < segmented.range_count; p++) {
                if (segmented.ranges[p].start == insn->offset) {
                    printf("program %s 0x%04zx..0x%04zx\n",
                           segmented.ranges[p].name, segmented.ranges[p].start,
                           segmented.ranges[p].end);
                }
            }
            first = insn->offset;
            last = interior ? insn->offset + insn->length - 2 : insn->offset;
        }
        enum walk_outcome start_outcome = WALK_CRASHED;
        struct walk_run start_run;
        memset(&start_run, 0, sizeof start_run);
        for (size_t offset = first; offset <= last; offset += 2) {
            if (offset + stop->length > code.size) {
                printf("0x%04zx skipped: the stop runs past the code\n", offset);
                continue;
            }
            unsigned char saved[BM_ISA_MAX_LENGTH];
            memcpy(saved, body + offset, stop->length);
            bm_status status = bm_archive_patch(
                &archive, "__TEXT", "__compute", code.offset + offset,
                stop->match_bits, stop->length);
            if (status == BM_OK) {
                status = bm_archive_write(&archive, run_path);
            }
            bm_archive_patch(&archive, "__TEXT", "__compute",
                             code.offset + offset, saved, stop->length);
            if (status != BM_OK) {
                fprintf(stderr, "bm: gpu stop-walk: cannot write the patched "
                                "archive: %s\n",
                        bm_status_str(status));
                result = EXIT_FAILURE;
                break;
            }
            enum walk_outcome outcome =
                in_child("execute", target_name, run_path, elements,
                         STOP_WALK_WATCHDOG_MS, &run);
            size_t program = 0;
            while (program + 1 < segmented.range_count &&
                   segmented.ranges[program + 1].start <= offset) {
                program++;
            }
            runs++;
            outcomes[outcome]++;
            per_program[program].runs++;
            per_program[program].outcomes[outcome]++;

            printf("0x%04zx", offset);
            if (insn == NULL) {
                printf(" outside");
            } else if (offset == insn->offset) {
                printf(" len=%u", insn->length);
            } else {
                printf(" in=0x%04zx+%zu", insn->offset, offset - insn->offset);
            }
            printf(" status=%s", outcome_names[outcome]);
            if (outcome == WALK_COMPLETED) {
                print_word("out", run.out);
                if (is_row) {
                    if (run.compared) {
                        printf(" mismatches=%u", run.mismatches);
                    }
                } else {
                    print_word("out2", run.out2);
                }
            }
            if (interior && offset == first) {
                start_outcome = outcome;
                start_run = run;
            } else if (interior) {
                int same = same_run(outcome, &run, start_outcome, &start_run);
                interior_runs++;
                interior_same += (size_t)same;
                per_program[program].interior_runs++;
                per_program[program].interior_same += (size_t)same;
                printf(" same_as_start=%s", same ? "yes" : "no");
            }
            if (outcome != WALK_COMPLETED && run.message[0] != '\0') {
                printf(" message=\"%s\"", run.message);
            }
            printf("\n");
        }
    }

    if (result == EXIT_SUCCESS) {
        printf("stop-walk runs=%zu completed=%zu error=%zu timeout=%zu "
               "crashed=%zu",
               runs, outcomes[WALK_COMPLETED], outcomes[WALK_ERROR],
               outcomes[WALK_TIMEOUT], outcomes[WALK_CRASHED]);
        if (interior) {
            printf(" interior=%zu same_as_start=%zu", interior_runs,
                   interior_same);
        }
        printf("\n");
        for (size_t p = 0; p < segmented.range_count; p++) {
            printf("stop-walk program=%s runs=%zu completed=%zu error=%zu "
                   "timeout=%zu crashed=%zu",
                   segmented.ranges[p].name, per_program[p].runs,
                   per_program[p].outcomes[WALK_COMPLETED],
                   per_program[p].outcomes[WALK_ERROR],
                   per_program[p].outcomes[WALK_TIMEOUT],
                   per_program[p].outcomes[WALK_CRASHED]);
            if (interior) {
                printf(" interior=%zu same_as_start=%zu",
                       per_program[p].interior_runs,
                       per_program[p].interior_same);
            }
            printf("\n");
        }
    }
    free(body);
    bm_archive_close(&archive);
    remove(run_path);
    remove(base_path);
    rmdir(directory);
    return result;
}

// ---------------------------------------------------------------------------
// isa-table

static void isa_table_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu isa-table [--markdown]\n\n"
            "Prints every row of the G16 encoding table: mnemonic, length,\n"
            "match mask and bits, and the command that confirmed it.\n"
            "--markdown prints the table section of docs/isa/g16.md, which\n"
            "the test isa_doc compares with the file.\n");
}

int cmd_gpu_isa_table(int argc, char **argv)
{
    int markdown = 0;
    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            isa_table_usage(stdout);
            return EXIT_SUCCESS;
        } else if (strcmp(argv[i], "--markdown") == 0) {
            markdown = 1;
        } else {
            fprintf(stderr, "bm: gpu isa-table: unexpected argument '%s'\n",
                    argv[i]);
            isa_table_usage(stderr);
            return 2;
        }
    }
    bm_status status = markdown ? bm_isa_write_markdown(stdout)
                                : bm_isa_write_rows(stdout);
    if (status != BM_OK) {
        fprintf(stderr, "bm: gpu isa-table: %s\n", bm_status_str(status));
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
