// SPDX-License-Identifier: Apache-2.0
#include <crt_externs.h>
#include <errno.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <baremetal/baremetal.h>
#include <baremetal/corpus.h>
#include <baremetal/isa.h>

const char cmd_gpu_disasm_summary[] = "print the instructions of a body";
const char cmd_gpu_diff_summary[] =
    "print the instructions two bodies hold differently";
const char cmd_gpu_confirm_summary[] =
    "patch one field, run it, and compare with a predicted reference";

#define CONFIRM_ELEMENTS 16777216u
#define CONFIRM_TIMEOUT_MS 20000
#define MAX_INSNS 4096
#define MAX_PATCHES 4
#define RACE_RUNS 10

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
    unsigned char *bytes = NULL;
    struct stat info;
    if (fstat(fileno(file), &info) == 0 && info.st_size > 0) {
        bytes = malloc((size_t)info.st_size);
        if (bytes != NULL &&
            fread(bytes, 1, (size_t)info.st_size, file) !=
                (size_t)info.st_size) {
            free(bytes);
            bytes = NULL;
        }
        *size = (size_t)info.st_size;
    } else {
        errno = EINVAL;
    }
    fclose(file);
    return bytes;
}

// A body named by path, or by a corpus row's name, read from corpus.
static unsigned char *read_body(const char *name, const char *corpus,
                                size_t *size)
{
    unsigned char *bytes = read_file(name, size);
    if (bytes == NULL && strchr(name, '/') == NULL) {
        char path[PATH_MAX];
        snprintf(path, sizeof path, "%s/%s.bin", corpus, name);
        bytes = read_file(path, size);
    }
    return bytes;
}

// Decodes every instruction of body from offset 0, the fill after each stop
// skipped.
static bm_status decode_all(const unsigned char *body, size_t size,
                            bm_insn *insns, size_t capacity, size_t *count)
{
    *count = 0;
    size_t at = 0;
    while (at < size) {
        if (*count == capacity) {
            return BM_ERR_RANGE;
        }
        bm_insn *insn = &insns[*count];
        bm_status status = bm_isa_decode(body + at, size - at, at, insn);
        if (status != BM_OK) {
            return status;
        }
        (*count)++;
        at += insn->length;
        if (insn->encoding == bm_isa_stop()) {
            while (at + 2 <= size &&
                   (body[at] | body[at + 1] << 8) == BM_ISA_G16_FILL) {
                at += 2;
            }
        }
    }
    return BM_OK;
}

// disasm

static void disasm_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu disasm [--syntax asm] <file>...\n\n"
            "Prints one line per instruction of each body: offset, bytes,\n"
            "mnemonic and operands. --syntax asm prints only the mnemonic and\n"
            "operands. Bytes no row matches print as .raw 0x<hex>, the fill\n"
            "after a stop as .pad <bytes>, and a field no confirm row has\n"
            "proved ends with '?'. A file ending in .metal is compiled at\n"
            "runtime the way the corpus compiles a row (function base) and its\n"
            "code is listed. With several files, each listing follows a\n"
            "'; <file>' line. Exit 1 when a body does not decode.\n");
}

int cmd_gpu_disasm(int argc, char **argv)
{
    int asm_syntax = 0;
    int files = 0;
    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            disasm_usage(stdout);
            return EXIT_SUCCESS;
        } else if (strcmp(argv[i], "--syntax") == 0 && i + 1 < argc &&
                   strcmp(argv[i + 1], "asm") == 0) {
            asm_syntax = 1;
            argv[i++] = NULL;
            argv[i] = NULL;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "bm: gpu disasm: unexpected argument '%s'\n",
                    argv[i]);
            disasm_usage(stderr);
            return 2;
        } else {
            files++;
        }
    }
    if (files == 0) {
        disasm_usage(stderr);
        return 2;
    }
    int failed = 0;
    for (int i = 0; i < argc; i++) {
        if (argv[i] == NULL) {
            continue;
        }
        size_t size = 0;
        unsigned char *body = NULL;
        size_t length = strlen(argv[i]);
        if (length > 6 && strcmp(argv[i] + length - 6, ".metal") == 0) {
            char message[200];
            bm_status status =
                bm_isa_confirm_body(argv[i], &body, &size, message,
                                    sizeof message);
            if (status != BM_OK) {
                fprintf(stderr, "bm: gpu disasm: %s: %s\n", argv[i],
                        message[0] ? message : bm_status_str(status));
                failed = 1;
                continue;
            }
        } else if ((body = read_file(argv[i], &size)) == NULL) {
            fprintf(stderr, "bm: gpu disasm: %s: %s\n", argv[i],
                    strerror(errno));
            failed = 1;
            continue;
        }
        if (files > 1) {
            printf("; %s\n", argv[i]);
        }
        bm_status status = bm_isa_disassemble(stdout, body, size, asm_syntax);
        if (status != BM_OK) {
            fprintf(stderr, "bm: gpu disasm: %s: %s\n", argv[i],
                    bm_status_str(status));
            failed = 1;
        }
        free(body);
    }
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}

// diff

static void diff_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu diff [--corpus <dir>] <a> <b>\n\n"
            "Decodes two bodies, files or corpus row names, pairs their\n"
            "instructions by a longest common subsequence of their bytes and\n"
            "prints each pair that differs side by side. Under a pair of one\n"
            "length, a line marks the differing bits with their xor and names\n"
            "the fields of a's row that hold them. An instruction only one body\n"
            "holds prints on its side alone. Exit 1 when the bodies differ.\n");
}

static int same_insn(const unsigned char *a, const bm_insn *x,
                     const unsigned char *b, const bm_insn *y)
{
    return x->length == y->length &&
           memcmp(a + x->offset, b + y->offset, x->length) == 0;
}

static void print_side(const unsigned char *body, const bm_insn *insn)
{
    if (insn == NULL) {
        printf("%-50s", "");
        return;
    }
    char text[64] = "";
    size_t used = (size_t)snprintf(text, sizeof text, "0x%04zx ", insn->offset);
    for (size_t b = 0; b < insn->length && used + 3 < sizeof text; b++) {
        used += (size_t)snprintf(text + used, sizeof text - used, "%02x ",
                                 body[insn->offset + b]);
    }
    printf("%-50s", text);
}

static void print_marks(const unsigned char *a, const bm_insn *x,
                        const unsigned char *b, const bm_insn *y)
{
    printf("  xor   ");
    for (size_t i = 0; i < x->length; i++) {
        unsigned char d = a[x->offset + i] ^ b[y->offset + i];
        printf(d ? "%02x " : ".. ", d);
    }
    const bm_isa_encoding *row = x->encoding;
    printf(" bits");
    for (size_t bit = 0; bit < 8u * x->length; bit++) {
        if (((a[x->offset + bit / 8] ^ b[y->offset + bit / 8]) >> (bit % 8)) &
            1u) {
            printf(" %zu", bit);
        }
    }
    if (row != NULL) {
        printf(" in %s:", row->mnemonic);
        for (size_t f = 0; f < row->field_count; f++) {
            const bm_isa_field *field = &row->fields[f];
            if (bm_isa_field_value(a + x->offset, field) !=
                bm_isa_field_value(b + y->offset, field)) {
                printf(" %s", field->name);
            }
        }
        int matched = 0;
        for (size_t i = 0; i < x->length; i++) {
            matched |= ((a[x->offset + i] ^ b[y->offset + i]) &
                        row->match_mask[i]) != 0;
        }
        if (matched) {
            printf(" (match bits)");
        }
    }
    printf("\n");
}

int cmd_gpu_diff(int argc, char **argv)
{
    const char *corpus = "tests/corpus";
    const char *names[2] = {NULL, NULL};
    size_t given = 0;
    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            diff_usage(stdout);
            return EXIT_SUCCESS;
        } else if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) {
            corpus = argv[++i];
        } else if (argv[i][0] != '-' && given < 2) {
            names[given++] = argv[i];
        } else {
            fprintf(stderr, "bm: gpu diff: unexpected argument '%s'\n",
                    argv[i]);
            diff_usage(stderr);
            return 2;
        }
    }
    if (given != 2) {
        diff_usage(stderr);
        return 2;
    }
    unsigned char *body[2] = {NULL, NULL};
    size_t size[2] = {0, 0};
    bm_insn *insns[2] = {NULL, NULL};
    size_t count[2] = {0, 0};
    int result = 2;
    for (int s = 0; s < 2; s++) {
        body[s] = read_body(names[s], corpus, &size[s]);
        if (body[s] == NULL) {
            fprintf(stderr, "bm: gpu diff: %s: %s\n", names[s],
                    strerror(errno));
            goto done;
        }
        insns[s] = calloc(MAX_INSNS, sizeof *insns[s]);
        bm_status status = insns[s] == NULL
                               ? BM_ERR_MEMORY
                               : decode_all(body[s], size[s], insns[s],
                                            MAX_INSNS, &count[s]);
        if (status != BM_OK) {
            fprintf(stderr, "bm: gpu diff: %s: %s\n", names[s],
                    bm_status_str(status));
            goto done;
        }
    }

    size_t n = count[0];
    size_t m = count[1];
    size_t *table = calloc((n + 1) * (m + 1), sizeof *table);
    if (table == NULL) {
        goto done;
    }
#define LCS(i, j) table[(i) * (m + 1) + (j)]
    for (size_t i = n; i-- > 0;) {
        for (size_t j = m; j-- > 0;) {
            LCS(i, j) = same_insn(body[0], &insns[0][i], body[1], &insns[1][j])
                            ? LCS(i + 1, j + 1) + 1
                        : LCS(i + 1, j) > LCS(i, j + 1) ? LCS(i + 1, j)
                                                        : LCS(i, j + 1);
        }
    }
    printf("diff %s %s\n", names[0], names[1]);
    size_t i = 0;
    size_t j = 0;
    size_t differing = 0;
    while (i < n || j < m) {
        if (i < n && j < m &&
            same_insn(body[0], &insns[0][i], body[1], &insns[1][j])) {
            i++;
            j++;
            continue;
        }
        // A pair is two instructions that each side replaces with the other.
        int pair = i < n && j < m && LCS(i + 1, j + 1) == LCS(i, j);
        differing++;
        if (pair) {
            print_side(body[0], &insns[0][i]);
            printf("| ");
            print_side(body[1], &insns[1][j]);
            printf("\n");
            if (insns[0][i].length == insns[1][j].length) {
                print_marks(body[0], &insns[0][i], body[1], &insns[1][j]);
            }
            i++;
            j++;
        } else if (j >= m || (i < n && LCS(i + 1, j) >= LCS(i, j + 1))) {
            print_side(body[0], &insns[0][i]);
            printf("|\n");
            i++;
        } else {
            print_side(body[0], NULL);
            printf("| ");
            print_side(body[1], &insns[1][j]);
            printf("\n");
            j++;
        }
    }
#undef LCS
    free(table);
    printf("diff instructions=%zu/%zu differing=%zu\n", n, m, differing);
    result = differing ? EXIT_FAILURE : EXIT_SUCCESS;
done:
    for (int s = 0; s < 2; s++) {
        free(body[s]);
        free(insns[s]);
    }
    return result;
}

// confirm

static void confirm_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu confirm <tsv> [--row <id>] [--n <count>]\n"
            "                      [--corpus <dir>]\n"
            "       bm gpu confirm --kernel <name> --body <file> --ref <id>\n"
            "                      [--unpatched <id>] [--n <count>]\n\n"
            "Each row of the table names a corpus kernel or a source under\n"
            "tests/kernels (without .metal), the offset of one of\n"
            "its instructions, a field of that instruction's row, a new value\n"
            "and the reference that predicts the output after the patch. The\n"
            "offset, field and value columns may each hold a comma-separated\n"
            "list of one length, one patch per entry; the field 'row' encodes\n"
            "the instruction again through the row the value names. An\n"
            "offset column naming a .s file, relative to the table, with '-'\n"
            "in the field and value columns, replaces the whole body with\n"
            "that listing assembled; it must be as long as the body. The\n"
            "runner re-encodes the field, runs the patched body over count\n"
            "threads (default %u) in its own process, and counts the elements\n"
            "of out and y that differ from the predicted reference and from\n"
            "the kernel's own. A row passes with 0 against the prediction and\n"
            "more than 0 against the kernel's own. The total line counts the\n"
            "fields of named rows no confirm row has proved. The reference\n"
            "'race' predicts nothing: the patch runs %d times and passes when\n"
            "its mismatch counts differ from run to run while the unpatched\n"
            "body, run as often, never mismatches. Floats take an f\n"
            "suffix (7.5f); other values are decimal or 0x hex.\n\n"
            "--kernel runs a whole body file instead and prints the first\n"
            "output words. Exit 1 when a row fails.\n\n"
            "references: a corpus row's name, the name followed by @<literal>,\n"
            "or one of\n",
            CONFIRM_ELEMENTS, RACE_RUNS);
    bm_isa_confirm_write_references(out);
}

struct child_report {
    bm_status status;
    bm_isa_confirm_result result;
    char message[200];
};

// Runs one patch in a new bm process: Metal hands a live function's first
// pipeline back for the same source, and a patch that faults the GPU takes
// only its own process down.
static int run_child(const char *kernel, const char *original_path,
                     const char *body_path, uint32_t elements,
                     const char *predicted, const char *unpatched,
                     struct child_report *report)
{
    memset(report, 0, sizeof *report);
    char executable[PATH_MAX];
    uint32_t executable_size = sizeof executable;
    if (_NSGetExecutablePath(executable, &executable_size) != 0) {
        snprintf(report->message, sizeof report->message,
                 "cannot find this executable");
        return -1;
    }
    int pipes[2];
    if (pipe(pipes) != 0) {
        snprintf(report->message, sizeof report->message, "pipe: %s",
                 strerror(errno));
        return -1;
    }
    char count[16];
    snprintf(count, sizeof count, "%u", elements);
    char *const arguments[] = {executable,          "gpu",
                               "confirm",           "--child",
                               (char *)kernel,      (char *)original_path,
                               (char *)body_path,   count,
                               (char *)predicted,   (char *)unpatched,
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
        snprintf(report->message, sizeof report->message, "posix_spawn: %s",
                 strerror(spawned));
        return -1;
    }
    struct timespec started;
    clock_gettime(CLOCK_MONOTONIC, &started);
    size_t received = 0;
    int timed_out = 0;
    for (;;) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        long elapsed = (now.tv_sec - started.tv_sec) * 1000 +
                       (now.tv_nsec - started.tv_nsec) / 1000000;
        if (elapsed >= CONFIRM_TIMEOUT_MS) {
            timed_out = 1;
            break;
        }
        struct pollfd poller = {.fd = pipes[0], .events = POLLIN};
        if (poll(&poller, 1, (int)(CONFIRM_TIMEOUT_MS - elapsed)) <= 0) {
            continue;
        }
        ssize_t got = read(pipes[0], (char *)report + received,
                           sizeof *report - received);
        if (got < 0 && errno == EINTR) {
            continue;
        }
        if (got <= 0 || (received += (size_t)got) == sizeof *report) {
            break;
        }
    }
    close(pipes[0]);
    if (timed_out) {
        kill(pid, SIGKILL);
    }
    int wait_status = 0;
    while (waitpid(pid, &wait_status, 0) < 0 && errno == EINTR) {
    }
    if (received != sizeof *report) {
        memset(report, 0, sizeof *report);
        if (timed_out) {
            snprintf(report->message, sizeof report->message,
                     "no result within %d ms", CONFIRM_TIMEOUT_MS);
        } else if (WIFSIGNALED(wait_status)) {
            snprintf(report->message, sizeof report->message,
                     "killed by signal %d", WTERMSIG(wait_status));
        } else {
            snprintf(report->message, sizeof report->message,
                     "exited %d without a result", WEXITSTATUS(wait_status));
        }
        return -1;
    }
    return 0;
}

static int confirm_child(int argc, char **argv)
{
    struct child_report report;
    memset(&report, 0, sizeof report);
    if (argc != 6) {
        return 2;
    }
    size_t original_size = 0;
    size_t body_size = 0;
    unsigned char *original = read_file(argv[1], &original_size);
    unsigned char *body = read_file(argv[2], &body_size);
    uint32_t elements = (uint32_t)strtoul(argv[3], NULL, 10);
    if (original == NULL || body == NULL || original_size != body_size) {
        report.status = BM_ERR_READ;
        snprintf(report.message, sizeof report.message,
                 "cannot read two bodies of one length");
    } else {
        report.status = bm_isa_confirm_run(
            argv[0], original, body, body_size, elements, argv[4], argv[5],
            &report.result, report.message, sizeof report.message);
    }
    free(original);
    free(body);
    return fwrite(&report, sizeof report, 1, stdout) == 1 ? EXIT_SUCCESS
                                                          : EXIT_FAILURE;
}


// One patch of a confirm row: the instruction at offset gets value in field,
// or, when field is "row", is encoded again through the row named value.
struct patch {
    size_t offset;
    char field[32];
    char value[32];
};

struct confirm_row {
    char id[64];
    char kernel[BM_CORPUS_NAME_BYTES];
    char listing[PATH_MAX];
    size_t patch_count;
    struct patch patches[MAX_PATCHES];
    char predicted[64];
};

// Splits text at commas into up to MAX_PATCHES parts.
static size_t split(char *text, char **parts)
{
    size_t count = 0;
    char *save = NULL;
    for (char *part = strtok_r(text, ",", &save); part != NULL;
         part = strtok_r(NULL, ",", &save)) {
        if (count == MAX_PATCHES) {
            return 0;
        }
        parts[count++] = part;
    }
    return count;
}

static int ends_with(const char *text, const char *suffix)
{
    size_t length = strlen(text);
    size_t tail = strlen(suffix);
    return length > tail && strcmp(text + length - tail, suffix) == 0;
}

static int parse_row(char *line, const char *table, struct confirm_row *row)
{
    memset(row, 0, sizeof *row);
    char *columns[6];
    size_t count = 0;
    char *save = NULL;
    for (char *token = strtok_r(line, "\t\n", &save);
         token != NULL && count < 6; token = strtok_r(NULL, "\t\n", &save)) {
        columns[count++] = token;
    }
    if (count != 6 || strtok_r(NULL, "\t\n", &save) != NULL) {
        return -1;
    }
    if (ends_with(columns[2], ".s")) {
        if (strcmp(columns[3], "-") != 0 || strcmp(columns[4], "-") != 0) {
            return -1;
        }
        const char *slash = strrchr(table, '/');
        int directory = slash != NULL && columns[2][0] != '/';
        snprintf(row->listing, sizeof row->listing, "%.*s%s",
                 directory ? (int)(slash - table + 1) : 0, table, columns[2]);
        snprintf(row->id, sizeof row->id, "%s", columns[0]);
        snprintf(row->kernel, sizeof row->kernel, "%s", columns[1]);
        snprintf(row->predicted, sizeof row->predicted, "%s", columns[5]);
        return 0;
    }
    char *offsets[MAX_PATCHES];
    char *fields[MAX_PATCHES];
    char *values[MAX_PATCHES];
    size_t n = split(columns[2], offsets);
    if (n == 0 || split(columns[3], fields) != n ||
        split(columns[4], values) != n) {
        return -1;
    }
    for (size_t p = 0; p < n; p++) {
        char *end = NULL;
        row->patches[p].offset = strtoul(offsets[p], &end, 0);
        if (*end != '\0') {
            return -1;
        }
        snprintf(row->patches[p].field, sizeof row->patches[p].field, "%s",
                 fields[p]);
        snprintf(row->patches[p].value, sizeof row->patches[p].value, "%s",
                 values[p]);
    }
    row->patch_count = n;
    snprintf(row->id, sizeof row->id, "%s", columns[0]);
    snprintf(row->kernel, sizeof row->kernel, "%s", columns[1]);
    snprintf(row->predicted, sizeof row->predicted, "%s", columns[5]);
    return 0;
}

static int parse_value(const bm_isa_field *field, const char *text,
                       uint64_t *value)
{
    size_t length = strlen(text);
    char *end = NULL;
    if (field->kind == BM_ISA_FIELD_FLOAT && length > 1 &&
        text[length - 1] == 'f') {
        float literal = strtof(text, &end);
        return end == text + length - 1 &&
                       bm_isa_float_encode(literal, value) == BM_OK
                   ? 0
                   : -1;
    }
    if (text[0] == 'r' || text[0] == 'u') {
        text++;
    }
    errno = 0;
    *value = strtoull(text, &end, 0);
    return errno == 0 && end != text && *end == '\0' ? 0 : -1;
}

// The row named mnemonic, of length bytes, whose fields include every field
// from has; values become that row's values, the fields from lacks set to 0.
static const bm_isa_encoding *find_row(const char *mnemonic, size_t length,
                                       const bm_isa_encoding *from,
                                       const uint64_t *from_values,
                                       uint64_t *values)
{
    for (size_t r = 0; r < bm_isa_g16_count; r++) {
        const bm_isa_encoding *row = &bm_isa_g16[r];
        if (row->length != length || strcmp(row->mnemonic, mnemonic) != 0) {
            continue;
        }
        size_t found = 0;
        for (size_t f = 0; f < row->field_count; f++) {
            values[f] = 0;
            for (size_t g = 0; g < from->field_count; g++) {
                if (strcmp(row->fields[f].name, from->fields[g].name) == 0) {
                    values[f] = from_values[g];
                    found++;
                }
            }
        }
        if (found == from->field_count) {
            return row;
        }
    }
    return NULL;
}

static int apply_patch(const struct patch *patch, unsigned char *body,
                       size_t size, char *note, size_t note_size, char *why,
                       size_t why_size)
{
    bm_insn insn;
    if (patch->offset >= size ||
        bm_isa_decode(body + patch->offset, size - patch->offset,
                      patch->offset, &insn) != BM_OK ||
        insn.encoding == NULL) {
        snprintf(why, why_size, "no decoded instruction at 0x%04zx",
                 patch->offset);
        return -1;
    }
    const bm_isa_encoding *encoding = insn.encoding;
    if (strcmp(patch->field, "row") == 0) {
        uint64_t values[BM_ISA_MAX_FIELDS];
        const bm_isa_encoding *target = find_row(
            patch->value, encoding->length, encoding, insn.values, values);
        if (target == NULL ||
            bm_isa_encode(target, values, body + patch->offset) !=
                BM_OK) {
            snprintf(why, why_size, "no %s row takes the fields of %s",
                     patch->value, encoding->mnemonic);
            return -1;
        }
        snprintf(note, note_size, "0x%04zx row %s->%s", patch->offset,
                 encoding->mnemonic, target->mnemonic);
        return 0;
    }
    size_t f = 0;
    while (f < encoding->field_count &&
           strcmp(encoding->fields[f].name, patch->field) != 0) {
        f++;
    }
    uint64_t value = 0;
    if (f == encoding->field_count) {
        snprintf(why, why_size, "%s has no field %s", encoding->mnemonic,
                 patch->field);
        return -1;
    }
    uint64_t old = insn.values[f];
    if (parse_value(&encoding->fields[f], patch->value, &value) != 0 ||
        (insn.values[f] = value,
         bm_isa_encode(encoding, insn.values, body + patch->offset)) !=
            BM_OK) {
        snprintf(why, why_size, "%s does not fit %s.%s", patch->value,
                 encoding->mnemonic, patch->field);
        return -1;
    }
    snprintf(note, note_size, "0x%04zx %s %llu->%llu", patch->offset,
             patch->field, (unsigned long long)old,
             (unsigned long long)value);
    return 0;
}

// Assembles the listing at path into body, which it must fill exactly.
static int apply_listing(const char *path, unsigned char *body, size_t size,
                         char *note, size_t note_size, char *why,
                         size_t why_size)
{
    size_t length = 0;
    char *text = (char *)read_file(path, &length);
    if (text == NULL) {
        snprintf(why, why_size, "cannot read %s", path);
        return -1;
    }
    unsigned char *bytes = NULL;
    size_t assembled = 0;
    size_t instructions = 0;
    bm_isa_asm_error error;
    bm_status status = bm_isa_assemble(text, length, &bytes, &assembled,
                                       &instructions, &error);
    free(text);
    const char *name = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
    if (status != BM_OK) {
        snprintf(why, why_size, "%s:%zu: %s", name, error.line,
                 error.message);
        return -1;
    }
    if (assembled != size) {
        snprintf(why, why_size, "%s assembles to %zu bytes, the body has %zu",
                 name, assembled, size);
        free(bytes);
        return -1;
    }
    memcpy(body, bytes, size);
    free(bytes);
    snprintf(note, note_size, "asm %s", name);
    return 0;
}

static int write_temp(const char *directory, const char *name,
                      const unsigned char *bytes, size_t size, char *path,
                      size_t path_size)
{
    snprintf(path, path_size, "%s/%s", directory, name);
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        return -1;
    }
    int ok = fwrite(bytes, 1, size, file) == size;
    return fclose(file) == 0 && ok ? 0 : -1;
}

// The kernel's body as corpus holds it, or, for a kernel source that has no
// body there, its code compiled now and written into directory. path names
// the file the body came from.
static unsigned char *original_body(const char *corpus, const char *kernel,
                                    const char *directory, char *path,
                                    size_t path_size, size_t *size)
{
    snprintf(path, path_size, "%s/%s.bin", corpus, kernel);
    unsigned char *bytes = read_file(path, size);
    if (bytes != NULL) {
        return bytes;
    }
    char message[200];
    if (bm_isa_confirm_body(kernel, &bytes, size, message, sizeof message) !=
        BM_OK) {
        return NULL;
    }
    if (write_temp(directory, "original.bin", bytes, *size, path, path_size) !=
        0) {
        free(bytes);
        return NULL;
    }
    return bytes;
}

static size_t unconfirmed_fields(void)
{
    size_t count = 0;
    for (size_t r = 0; r < bm_isa_g16_count; r++) {
        const bm_isa_encoding *row = &bm_isa_g16[r];
        if (strncmp(row->mnemonic, "unk_", 4) == 0) {
            continue;
        }
        for (size_t f = 0; f < row->field_count; f++) {
            count += row->fields[f].confirm == NULL;
        }
    }
    return count;
}

static void print_words(const char *label, const uint32_t *words)
{
    printf(" %s=", label);
    for (int s = 0; s < BM_ISA_CONFIRM_SAMPLES; s++) {
        printf(s ? ",%08x" : "%08x", words[s]);
    }
}

static int confirm_body(const char *corpus, const char *kernel,
                        const char *body_path, const char *predicted,
                        const char *unpatched, uint32_t elements)
{
    char directory[] = "/tmp/bm-confirm-body-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        fprintf(stderr, "bm: gpu confirm: mkdtemp: %s\n", strerror(errno));
        return 2;
    }
    char original_path[PATH_MAX];
    size_t size = 0;
    unsigned char *original = original_body(corpus, kernel, directory,
                                            original_path, sizeof original_path,
                                            &size);
    struct child_report report;
    memset(&report, 0, sizeof report);
    if (original == NULL) {
        snprintf(report.message, sizeof report.message,
                 "no body or kernel source for %s", kernel);
    } else {
        run_child(kernel, original_path, body_path, elements, predicted,
                  unpatched != NULL ? unpatched : kernel, &report);
    }
    free(original);
    char compiled[PATH_MAX];
    snprintf(compiled, sizeof compiled, "%s/original.bin", directory);
    remove(compiled);
    rmdir(directory);
    if (report.status != BM_OK || report.message[0] != '\0') {
        printf("%s status=error message=\"%s\"\n", kernel,
               report.message[0] ? report.message
                                 : bm_status_str(report.status));
        return EXIT_FAILURE;
    }
    const bm_isa_confirm_result *r = &report.result;
    printf("%s n=%u tpg=%u %s mismatches=%u first=%u | %s mismatches=%u",
           kernel, r->elements, r->threads_per_group, predicted, r->predicted,
           r->first_predicted, unpatched != NULL ? unpatched : kernel,
           r->unpatched);
    print_words("out", r->out);
    print_words("y", r->y);
    printf("\n");
    return r->predicted == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

int cmd_gpu_confirm(int argc, char **argv)
{
    if (argc > 0 && strcmp(argv[0], "--child") == 0) {
        return confirm_child(argc - 1, argv + 1);
    }
    const char *table = NULL;
    const char *only = NULL;
    const char *corpus = "tests/corpus";
    const char *kernel = NULL;
    const char *body_path = NULL;
    const char *reference = NULL;
    const char *unpatched = NULL;
    uint32_t elements = CONFIRM_ELEMENTS;
    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        int has_value = i + 1 < argc;
        if (is_help(arg)) {
            confirm_usage(stdout);
            return EXIT_SUCCESS;
        } else if (strcmp(arg, "--row") == 0 && has_value) {
            only = argv[++i];
        } else if (strcmp(arg, "--corpus") == 0 && has_value) {
            corpus = argv[++i];
        } else if (strcmp(arg, "--kernel") == 0 && has_value) {
            kernel = argv[++i];
        } else if (strcmp(arg, "--body") == 0 && has_value) {
            body_path = argv[++i];
        } else if (strcmp(arg, "--ref") == 0 && has_value) {
            reference = argv[++i];
        } else if (strcmp(arg, "--unpatched") == 0 && has_value) {
            unpatched = argv[++i];
        } else if (strcmp(arg, "--n") == 0 && has_value) {
            char *end = NULL;
            unsigned long n = strtoul(argv[++i], &end, 10);
            if (*end != '\0' || n == 0 || n > CONFIRM_ELEMENTS * 4ul) {
                fprintf(stderr, "bm: gpu confirm: bad --n '%s'\n", argv[i]);
                return 2;
            }
            elements = (uint32_t)n;
        } else if (arg[0] != '-' && table == NULL) {
            table = arg;
        } else {
            fprintf(stderr, "bm: gpu confirm: unexpected argument '%s'\n", arg);
            confirm_usage(stderr);
            return 2;
        }
    }
    if (kernel != NULL || body_path != NULL || reference != NULL) {
        if (kernel == NULL || body_path == NULL || reference == NULL ||
            table != NULL || !bm_isa_confirm_reference_known(reference) ||
            (unpatched != NULL && !bm_isa_confirm_reference_known(unpatched))) {
            confirm_usage(stderr);
            return 2;
        }
        return confirm_body(corpus, kernel, body_path, reference, unpatched,
                            elements);
    }
    if (table == NULL) {
        confirm_usage(stderr);
        return 2;
    }

    FILE *file = fopen(table, "r");
    if (file == NULL) {
        fprintf(stderr, "bm: gpu confirm: %s: %s\n", table, strerror(errno));
        return 2;
    }
    char directory[] = "/tmp/bm-confirm-rows-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        fclose(file);
        fprintf(stderr, "bm: gpu confirm: mkdtemp: %s\n", strerror(errno));
        return 2;
    }
    char line[512];
    unsigned number = 0;
    size_t rows = 0;
    size_t passed = 0;
    int usage_error = 0;
    while (fgets(line, sizeof line, file) != NULL) {
        number++;
        if (line[0] == '#' || line[0] == '\n') {
            continue;
        }
        struct confirm_row row;
        int race = 0;
        if (parse_row(line, table, &row) != 0 ||
            !((race = strcmp(row.predicted, "race") == 0) ||
              bm_isa_confirm_reference_known(row.predicted))) {
            fprintf(stderr, "bm: gpu confirm: %s:%u: bad row\n", table, number);
            usage_error = 1;
            break;
        }
        if (only != NULL && strcmp(only, row.id) != 0) {
            continue;
        }
        rows++;
        size_t size = 0;
        char original_path[PATH_MAX];
        unsigned char *original =
            original_body(corpus, row.kernel, directory, original_path,
                          sizeof original_path, &size);
        unsigned char *patched = original ? malloc(size) : NULL;
        char why[160] = "";
        char notes[MAX_PATCHES * 48] = "";
        char patched_path[PATH_MAX] = "";
        if (original == NULL || patched == NULL) {
            snprintf(why, sizeof why, "no body or kernel source for %s",
                     row.kernel);
        } else {
            memcpy(patched, original, size);
            if (row.listing[0] != '\0') {
                apply_listing(row.listing, patched, size, notes, sizeof notes,
                              why, sizeof why);
            }
            for (size_t p = 0; p < row.patch_count && why[0] == '\0'; p++) {
                char note[48];
                if (apply_patch(&row.patches[p], patched, size, note,
                                sizeof note, why, sizeof why) == 0) {
                    snprintf(notes + strlen(notes), sizeof notes - strlen(notes),
                             "%s%s", p ? " " : "", note);
                }
            }
        }
        if (why[0] == '\0' &&
            write_temp(directory, "patched.bin", patched, size, patched_path,
                       sizeof patched_path) != 0) {
            snprintf(why, sizeof why, "cannot write the patched body");
        }
        // A race has no prediction: it passes when the patched runs disagree
        // with the kernel's own reference by different counts, and the
        // unpatched runs never do.
        int runs = race ? RACE_RUNS : 1;
        uint32_t predicted = 0;
        uint32_t unpatched = 0;
        uint32_t lowest = UINT32_MAX;
        uint32_t highest = 0;
        uint32_t control = 0;
        for (int r = 0; r < runs && why[0] == '\0'; r++) {
            struct child_report report;
            if (run_child(row.kernel, original_path, patched_path, elements,
                          race ? row.kernel : row.predicted, row.kernel,
                          &report) != 0 ||
                report.status != BM_OK) {
                snprintf(why, sizeof why, "%s",
                         report.message[0] ? report.message
                                           : bm_status_str(report.status));
                break;
            }
            predicted += report.result.predicted;
            unpatched += report.result.unpatched;
            lowest = report.result.unpatched < lowest ? report.result.unpatched
                                                      : lowest;
            highest = report.result.unpatched > highest
                          ? report.result.unpatched
                          : highest;
            if (race) {
                if (run_child(row.kernel, original_path, original_path,
                              elements, row.kernel, row.kernel,
                              &report) != 0 ||
                    report.status != BM_OK) {
                    snprintf(why, sizeof why, "the unpatched run failed");
                    break;
                }
                control += report.result.unpatched;
            }
        }
        if (patched_path[0] != '\0') {
            remove(patched_path);
        }
        if (strncmp(original_path, directory, strlen(directory)) == 0) {
            remove(original_path);
        }
        int pass = why[0] == '\0' &&
                   (race ? unpatched > 0 && lowest != highest && control == 0
                         : predicted == 0 && unpatched > 0);
        passed += pass;
        printf("%-14s %-14s %s", row.id, row.kernel, notes);
        if (why[0] != '\0') {
            printf(" error=\"%s\" FAIL\n", why);
        } else if (race) {
            printf(" race runs=%d %s mismatches=%u min=%u max=%u unpatched "
                   "mismatches=%u %s\n",
                   runs, row.kernel, unpatched, lowest, highest, control,
                   pass ? "pass" : "FAIL");
        } else {
            printf(" %s mismatches=%u %s mismatches=%u %s\n", row.predicted,
                   predicted, row.kernel, unpatched, pass ? "pass" : "FAIL");
        }
        free(original);
        free(patched);
    }
    fclose(file);
    rmdir(directory);
    if (usage_error) {
        return 2;
    }
    printf("confirm rows=%zu passed=%zu failed=%zu unconfirmed_fields=%zu\n",
           rows, passed, rows - passed, unconfirmed_fields());
    return passed == rows ? EXIT_SUCCESS : EXIT_FAILURE;
}
