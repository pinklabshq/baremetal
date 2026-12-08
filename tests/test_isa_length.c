// SPDX-License-Identifier: Apache-2.0
#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <baremetal/baremetal.h>

static int failures;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fputc('\n', stderr);                                               \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static char *read_text(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    fseek(file, 0, SEEK_END);
    long length = ftell(file);
    fseek(file, 0, SEEK_SET);
    char *text = malloc((size_t)length + 1);
    if (text != NULL && fread(text, 1, (size_t)length, file) != (size_t)length) {
        free(text);
        text = NULL;
    }
    fclose(file);
    if (text != NULL) {
        text[length] = '\0';
        *size = (size_t)length;
    }
    return text;
}

// The program offsets index.json records for the entry named name.
static size_t program_starts(const char *index, const char *name,
                             size_t *starts)
{
    char key[96];
    snprintf(key, sizeof key, "{\"name\": \"%s\",", name);
    const char *at = strstr(index, key);
    if (at == NULL) {
        return 0;
    }
    at = strstr(at, "\"programs\": [");
    const char *end = at != NULL ? strchr(at, ']') : NULL;
    size_t count = 0;
    while (at != NULL && (at = strstr(at, "\"offset\": ")) != NULL && at < end &&
           count < BM_ISA_MAX_RANGES) {
        starts[count++] = (size_t)strtoull(at + 10, NULL, 10);
        at += 10;
    }
    return count;
}

static void check_corpus(void)
{
    size_t index_size = 0;
    char *index = read_text(BM_CORPUS_DIR "/index.json", &index_size);
    CHECK(index != NULL, "cannot read %s/index.json", BM_CORPUS_DIR);
    if (index == NULL) {
        return;
    }
    DIR *dir = opendir(BM_CORPUS_DIR);
    CHECK(dir != NULL, "cannot open %s", BM_CORPUS_DIR);
    if (dir == NULL) {
        free(index);
        return;
    }

    static bm_insn insns[8192];
    size_t bodies = 0;
    size_t instructions = 0;
    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        size_t length = strlen(entry->d_name);
        if (length <= 4 || strcmp(entry->d_name + length - 4, ".bin") != 0) {
            continue;
        }
        char name[64];
        snprintf(name, sizeof name, "%.*s", (int)(length - 4), entry->d_name);
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", BM_CORPUS_DIR, entry->d_name);
        size_t size = 0;
        unsigned char *body = (unsigned char *)read_text(path, &size);
        size_t starts[BM_ISA_MAX_RANGES];
        size_t start_count = program_starts(index, name, starts);
        CHECK(body != NULL && start_count != 0, "%s: no body or no programs",
              name);
        if (body == NULL || start_count == 0) {
            free(body);
            continue;
        }

        size_t count = 0;
        bm_isa_body result;
        bm_status status =
            bm_isa_segment(body, size, starts, NULL, start_count, insns,
                           sizeof insns / sizeof insns[0], &count, &result);
        CHECK(status == BM_OK, "%s: segmentation failed at 0x%zx", name,
              result.fault_offset);
        CHECK(result.unknown == 0, "%s: %zu instructions match no row", name,
              result.unknown);
        if (status != BM_OK) {
            free(body);
            continue;
        }

        // The instructions of each program are contiguous from its first byte
        // to the end of its stop, and the concatenation of every instruction
        // and every padding run rebuilds the body.
        unsigned char *rebuilt = malloc(size);
        CHECK(rebuilt != NULL, "out of memory");
        if (rebuilt == NULL) {
            free(body);
            continue;
        }
        size_t at = 0;
        size_t next = 0;
        for (size_t p = 0; p < result.range_count; p++) {
            const bm_isa_range *range = &result.ranges[p];
            CHECK(range->start == starts[p], "%s: program %zu starts at 0x%zx",
                  name, p, range->start);
            CHECK(at == range->start, "%s: 0x%zx..0x%zx is neither code nor "
                  "padding", name, at, range->start);
            size_t cursor = range->start;
            const bm_insn *last = NULL;
            while (next < count && insns[next].offset < range->end) {
                CHECK(insns[next].offset == cursor,
                      "%s: gap or overlap at 0x%zx (instruction at 0x%zx)",
                      name, cursor, insns[next].offset);
                memcpy(rebuilt + insns[next].offset, body + insns[next].offset,
                       insns[next].length);
                cursor = insns[next].offset + insns[next].length;
                last = &insns[next];
                next++;
            }
            CHECK(cursor == range->end, "%s: program %zu ends at 0x%zx, not "
                  "0x%zx", name, p, cursor, range->end);
            CHECK(last != NULL && last->encoding == bm_isa_stop(),
                  "%s: program %zu does not end with the stop", name, p);
            size_t limit = p + 1 < result.range_count
                               ? result.ranges[p + 1].start
                               : size;
            for (size_t b = range->end; b + 1 < limit; b += 2) {
                CHECK((body[b] | body[b + 1] << 8) == BM_ISA_G16_FILL,
                      "%s: padding at 0x%zx is not the fill", name, b);
            }
            CHECK((limit - range->end) % 2 == 0, "%s: odd padding", name);
            memcpy(rebuilt + range->end, body + range->end, limit - range->end);
            at = limit;
        }
        CHECK(next == count, "%s: instructions past the last program", name);
        size_t insn_bytes = 0;
        for (size_t i = 0; i < count; i++) {
            insn_bytes += insns[i].length;
        }
        CHECK(result.padding_bytes == size - insn_bytes &&
                  result.code_bytes == insn_bytes &&
                  result.segmented_bytes == insn_bytes,
              "%s: %zu code, %zu segmented and %zu padding bytes reported, "
              "but the instructions cover %zu of %zu", name, result.code_bytes,
              result.segmented_bytes, result.padding_bytes, insn_bytes, size);
        CHECK(at == size && memcmp(rebuilt, body, size) == 0,
              "%s: the instructions and the padding do not rebuild the body",
              name);
        bodies++;
        instructions += count;
        free(rebuilt);
        free(body);
    }
    closedir(dir);
    free(index);
    CHECK(bodies > 0, "no bodies in %s", BM_CORPUS_DIR);
    printf("isa_length bodies=%zu instructions=%zu\n", bodies, instructions);
}

// Every match bit lies inside its mask, every row's length is the one the
// length rule gives for any instruction the row matches, and no two rows of one
// length match one byte string.
static void check_rows(void)
{
    CHECK(bm_isa_g16_count > 0 && bm_isa_stop() == &bm_isa_g16[0],
          "the stop is not the first row");
    for (size_t r = 0; r < bm_isa_g16_count; r++) {
        const bm_isa_encoding *row = &bm_isa_g16[r];
        CHECK(row->length >= 2 && row->length <= BM_ISA_MAX_LENGTH &&
                  row->length % 2 == 0,
              "%s: length %u", row->mnemonic, row->length);
        CHECK(row->confirm != NULL && row->confirm[0] != '\0',
              "%s: no confirm", row->mnemonic);
        for (size_t b = 0; b < row->length; b++) {
            CHECK((row->match_bits[b] & ~row->match_mask[b]) == 0,
                  "%s: match bit outside the mask in byte %zu", row->mnemonic,
                  b);
        }
        for (size_t b = row->length; b < BM_ISA_MAX_LENGTH; b++) {
            CHECK(row->match_mask[b] == 0 && row->match_bits[b] == 0,
                  "%s: mask past the length in byte %zu", row->mnemonic, b);
        }
        CHECK(bm_isa_length(row->match_bits, row->length) == row->length,
              "%s: the rule gives %zu bytes, the row %u", row->mnemonic,
              bm_isa_length(row->match_bits, row->length), row->length);
        // A bit the rule reads must be a match bit, or two instructions of
        // this row could differ in length.
        for (size_t bit = 0; bit < (size_t)row->length * 8; bit++) {
            if (row->match_mask[bit / 8] & (1u << (bit % 8))) {
                continue;
            }
            unsigned char flipped[BM_ISA_MAX_LENGTH];
            memcpy(flipped, row->match_bits, row->length);
            flipped[bit / 8] ^= (unsigned char)(1u << (bit % 8));
            CHECK(bm_isa_length(flipped, row->length) == row->length,
                  "%s: free bit %zu changes the length", row->mnemonic, bit);
        }
        for (size_t f = 0; f < row->field_count; f++) {
            CHECK(row->fields[f].offset + row->fields[f].width <=
                      row->length * 8,
                  "%s: field %s past the end", row->mnemonic,
                  row->fields[f].name);
        }
        for (size_t s = r + 1; s < bm_isa_g16_count; s++) {
            const bm_isa_encoding *other = &bm_isa_g16[s];
            if (other->length != row->length) {
                continue;
            }
            // A named row comes before the catch-all rows and takes the
            // forms it names from them; two named rows or two catch-all rows
            // never share a byte string.
            int disjoint = strncmp(row->mnemonic, "unk_", 4) != 0 &&
                           strncmp(other->mnemonic, "unk_", 4) == 0;
            for (size_t b = 0; b < row->length; b++) {
                if ((row->match_mask[b] & other->match_mask[b]) &
                    (row->match_bits[b] ^ other->match_bits[b])) {
                    disjoint = 1;
                }
            }
            CHECK(disjoint, "%s and %s match one byte string", row->mnemonic,
                  other->mnemonic);
        }
    }
}

// The rule reads no byte past available: every byte string is copied into a
// buffer of exactly that many bytes, so a read past it is a heap overflow the
// address sanitizer reports. A length given from fewer bytes equals the one
// the whole instruction gives.
static size_t length_in_exact_buffer(const unsigned char *bytes, size_t n)
{
    unsigned char *exact = malloc(n == 0 ? 1 : n);
    CHECK(exact != NULL, "out of memory");
    if (exact == NULL) {
        return 0;
    }
    memcpy(exact, bytes, n);
    size_t length = bm_isa_length(exact, n);
    free(exact);
    return length;
}

static void check_bounds(void)
{
    static const unsigned char three[] = {0x00, 0x00, 0x06};
    CHECK(length_in_exact_buffer(three, sizeof three) == 0,
          "00 00 06 needs its fifth byte, yet the rule gives a length");

    static const unsigned char seconds[] = {0x00, 0x01, 0x3f, 0x40, 0x80, 0xff};
    static const unsigned char thirds[] = {0x00, 0x02, 0x03, 0x04,
                                           0x07, 0x08, 0xff};
    static const unsigned char fifths[] = {0x00, 0x01, 0x02, 0x03};
    size_t checked = 0;
    for (unsigned first = 0; first < 256; first++) {
        for (size_t s = 0; s < sizeof seconds; s++) {
            for (size_t t = 0; t < sizeof thirds; t++) {
                for (size_t f = 0; f < sizeof fifths; f++) {
                    unsigned char bytes[BM_ISA_MAX_LENGTH] = {
                        (unsigned char)first, seconds[s], thirds[t], 0x00,
                        fifths[f]};
                    size_t whole = bm_isa_length(bytes, sizeof bytes);
                    CHECK(whole >= 2 && whole <= BM_ISA_MAX_LENGTH,
                          "%02x %02x %02x: length %zu", first, seconds[s],
                          thirds[t], whole);
                    for (size_t n = 0; n <= 5; n++) {
                        size_t length = length_in_exact_buffer(bytes, n);
                        CHECK(length == 0 || length == whole,
                              "%02x %02x %02x .. %02x: %zu bytes give %zu, "
                              "the whole instruction %zu",
                              first, seconds[s], thirds[t], fifths[f], n,
                              length, whole);
                        checked++;
                    }
                }
            }
        }
    }
    for (size_t r = 0; r < bm_isa_g16_count; r++) {
        const bm_isa_encoding *row = &bm_isa_g16[r];
        for (size_t n = 0; n <= row->length; n++) {
            size_t length = length_in_exact_buffer(row->match_bits, n);
            CHECK(length == 0 || length == row->length,
                  "%s: %zu bytes give %zu", row->mnemonic, n, length);
            checked++;
        }
    }
    printf("isa_length bounds=%zu\n", checked);
}

// A body read from a directory bm gpu corpus wrote, with what segmenting it
// found: which offsets start or end an instruction and which lie inside one.
struct set_body {
    char name[160];
    unsigned char *bytes;
    size_t size;
    size_t count;
    bm_insn *insns;
    unsigned char *starts;
    unsigned char *code;
};

struct body_set {
    size_t count;
    size_t capacity;
    struct set_body *bodies;
};

// Reads and segments every body of the index in directory.
static void load_set(struct body_set *set, const char *directory)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/index.json", directory);
    size_t index_size = 0;
    char *index = read_text(path, &index_size);
    CHECK(index != NULL, "cannot read %s", path);
    if (index == NULL) {
        return;
    }
    static bm_insn insns[8192];
    const char *at = index;
    while ((at = strstr(at, "{\"name\": \"")) != NULL) {
        at += 10;
        const char *quote = strchr(at, '"');
        if (quote == NULL || quote - at >= 96) {
            break;
        }
        char name[96];
        snprintf(name, sizeof name, "%.*s", (int)(quote - at), at);
        const char *programs = strstr(at, "\"programs\": [");
        const char *end = programs != NULL ? strchr(programs, ']') : NULL;
        if (end == NULL) {
            break;
        }
        at = end;
        size_t starts[BM_ISA_MAX_RANGES];
        size_t start_count = program_starts(index, name, starts);
        snprintf(path, sizeof path, "%s/%s.bin", directory, name);
        size_t size = 0;
        unsigned char *body = (unsigned char *)read_text(path, &size);
        CHECK(body != NULL && start_count != 0, "%s: no body or no programs",
              path);
        if (body == NULL || start_count == 0) {
            free(body);
            continue;
        }
        size_t count = 0;
        bm_isa_body result;
        bm_status status =
            bm_isa_segment(body, size, starts, NULL, start_count, insns,
                           sizeof insns / sizeof insns[0], &count, &result);
        CHECK(status == BM_OK, "%s: segmentation failed at 0x%zx", path,
              result.fault_offset);
        if (status != BM_OK) {
            free(body);
            continue;
        }
        if (set->count == set->capacity) {
            size_t capacity = set->capacity == 0 ? 256 : set->capacity * 2;
            struct set_body *bodies =
                realloc(set->bodies, capacity * sizeof *set->bodies);
            CHECK(bodies != NULL, "out of memory");
            if (bodies == NULL) {
                free(body);
                break;
            }
            set->bodies = bodies;
            set->capacity = capacity;
        }
        struct set_body entry_value = {
            .bytes = body,
            .size = size,
            .count = count,
            .insns = malloc((count + 1) * sizeof *insns),
            .starts = calloc(size + 1, 1),
            .code = calloc(size + 1, 1),
        };
        CHECK(entry_value.insns != NULL && entry_value.starts != NULL &&
                  entry_value.code != NULL,
              "out of memory");
        if (entry_value.insns == NULL || entry_value.starts == NULL ||
            entry_value.code == NULL) {
            free(entry_value.insns);
            free(entry_value.starts);
            free(entry_value.code);
            free(body);
            break;
        }
        struct set_body *entry = &set->bodies[set->count++];
        *entry = entry_value;
        snprintf(entry->name, sizeof entry->name, "%s/%s", directory, name);
        memcpy(entry->insns, insns, count * sizeof *insns);
        for (size_t i = 0; i < count; i++) {
            entry->starts[insns[i].offset] = 1;
            entry->starts[insns[i].offset + insns[i].length] = 1;
            memset(entry->code + insns[i].offset, 1, insns[i].length);
        }
    }
    free(index);
}

static void free_set(struct body_set *set)
{
    for (size_t b = 0; b < set->count; b++) {
        free(set->bodies[b].bytes);
        free(set->bodies[b].insns);
        free(set->bodies[b].starts);
        free(set->bodies[b].code);
    }
    free(set->bodies);
}

struct piece {
    const unsigned char *bytes;
    size_t length;
    const struct set_body *body;
    size_t offset;
};

static int compare_pieces(const void *left, const void *right)
{
    const struct piece *a = left;
    const struct piece *b = right;
    if (a->length != b->length) {
        return a->length < b->length ? -1 : 1;
    }
    return memcmp(a->bytes, b->bytes, a->length);
}

// The rule gives one instruction the same boundaries in every body. A byte
// string the rule makes one instruction somewhere is one instruction wherever
// it lies at an even offset inside a program, and two bodies that differ only
// inside one four-byte window, as rows that change only a literal do, split
// into the same instructions.
static void check_consistency(const struct body_set *set)
{
    size_t piece_count = 0;
    for (size_t b = 0; b < set->count; b++) {
        piece_count += set->bodies[b].count;
    }
    struct piece *pieces = malloc((piece_count + 1) * sizeof *pieces);
    CHECK(pieces != NULL, "out of memory");
    if (pieces == NULL) {
        return;
    }
    size_t used = 0;
    for (size_t b = 0; b < set->count; b++) {
        const struct set_body *body = &set->bodies[b];
        for (size_t i = 0; i < body->count; i++) {
            pieces[used++] = (struct piece){body->bytes + body->insns[i].offset,
                                          body->insns[i].length, body,
                                          body->insns[i].offset};
        }
    }
    qsort(pieces, used, sizeof *pieces, compare_pieces);

    size_t distinct = 0;
    size_t splits = 0;
    for (size_t u = 0; u < used; u++) {
        if (u > 0 && compare_pieces(&pieces[u], &pieces[u - 1]) == 0) {
            continue;
        }
        distinct++;
        const struct piece *piece = &pieces[u];
        for (size_t b = 0; b < set->count; b++) {
            const struct set_body *body = &set->bodies[b];
            for (size_t p = 0; p + piece->length <= body->size; p += 2) {
                if (!body->code[p] || !body->code[p + piece->length - 1] ||
                    memcmp(body->bytes + p, piece->bytes, piece->length) != 0) {
                    continue;
                }
                int whole = body->starts[p] && body->starts[p + piece->length];
                for (size_t q = p + 1; q < p + piece->length; q++) {
                    whole &= !body->starts[q];
                }
                if (!whole && splits++ < 10) {
                    char hex[3 * BM_ISA_MAX_LENGTH + 1] = "";
                    for (size_t i = 0; i < piece->length; i++) {
                        snprintf(hex + 2 * i, 3, "%02x", piece->bytes[i]);
                    }
                    CHECK(0, "%s is one instruction at 0x%zx of %s but is "
                             "split at 0x%zx of %s",
                          hex, piece->offset, piece->body->name, p, body->name);
                }
            }
        }
    }
    CHECK(splits == 0, "%zu byte strings split differently", splits);

    size_t pairs = 0;
    size_t mismatched = 0;
    for (size_t a = 0; a < set->count; a++) {
        for (size_t b = a + 1; b < set->count; b++) {
            const struct set_body *x = &set->bodies[a];
            const struct set_body *y = &set->bodies[b];
            if (x->size != y->size) {
                continue;
            }
            size_t first = x->size;
            size_t last = 0;
            for (size_t i = 0; i < x->size; i++) {
                if (x->bytes[i] != y->bytes[i]) {
                    first = first < i ? first : i;
                    last = i;
                }
            }
            if (first == x->size || last - first >= 4) {
                continue;
            }
            pairs++;
            int same = x->count == y->count;
            for (size_t i = 0; same && i < x->count; i++) {
                same = x->insns[i].offset == y->insns[i].offset &&
                       x->insns[i].length == y->insns[i].length;
            }
            if (!same && mismatched++ < 10) {
                CHECK(0, "%s and %s differ only at 0x%zx..0x%zx but split "
                         "into %zu and %zu instructions",
                      x->name, y->name, first, last, x->count, y->count);
            }
        }
    }
    CHECK(mismatched == 0, "%zu pairs that differ in one literal split apart",
          mismatched);
    printf("isa_consistency bodies=%zu distinct=%zu splits=%zu pairs=%zu "
           "mismatched=%zu\n",
           set->count, distinct, splits, pairs, mismatched);
    free(pieces);
}

// Runs command and returns its exit status, with its standard output in
// output, which the caller frees.
static int run_command(const char *command, char **output)
{
    *output = NULL;
    size_t size = 0;
    FILE *memory = open_memstream(output, &size);
    FILE *pipe = popen(command, "r");
    CHECK(memory != NULL && pipe != NULL, "cannot run %s", command);
    if (memory == NULL || pipe == NULL) {
        if (memory != NULL) {
            fclose(memory);
        }
        return -1;
    }
    char buffer[4096];
    size_t got;
    while ((got = fread(buffer, 1, sizeof buffer, pipe)) > 0) {
        fwrite(buffer, 1, got, memory);
    }
    int status = pclose(pipe);
    fclose(memory);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static void write_file(const char *path, const unsigned char *bytes,
                       size_t size)
{
    FILE *file = fopen(path, "wb");
    CHECK(file != NULL && fwrite(bytes, 1, size, file) == size,
          "cannot write %s", path);
    if (file != NULL) {
        fclose(file);
    }
}

static const char *line_starting(const char *text, const char *prefix)
{
    for (const char *at = text; at != NULL && *at != '\0';) {
        if (strncmp(at, prefix, strlen(prefix)) == 0) {
            return at;
        }
        at = strchr(at, '\n');
        at = at != NULL ? at + 1 : NULL;
    }
    return NULL;
}

// Runs bm gpu coverage on directory and checks that the total line, the JSON
// and the exit code tell one story: segmented is 100.0 exactly when no body
// failed, and the exit code is 0 exactly then.
static void check_coverage_run(const char *directory, int expect_failed,
                               size_t expect_unknown, const char *expect_line)
{
    char command[2048];
    snprintf(command, sizeof command,
             BM_BINARY " gpu coverage %s --json-out %s/cov.json 2>%s/err.txt",
             directory, directory, directory);
    char *output = NULL;
    int status = run_command(command, &output);
    CHECK(status == (expect_failed ? 1 : 0), "%s: exit %d", directory, status);
    const char *total = output != NULL ? line_starting(output, "coverage ")
                                       : NULL;
    CHECK(total != NULL, "%s: no total line", directory);
    char path[1100];
    snprintf(path, sizeof path, "%s/cov.json", directory);
    size_t json_size = 0;
    char *json = read_text(path, &json_size);
    CHECK(json != NULL, "%s: no JSON", directory);
    if (total != NULL && json != NULL) {
        int full = strstr(total, " segmented=100.0% ") != NULL;
        int json_full = strstr(json, "\"segmented_percent\": 100.0,") != NULL;
        CHECK(full == !expect_failed && json_full == full,
              "%s: total line '%.*s' and JSON disagree with %d failed bodies",
              directory, (int)strcspn(total, "\n"), total, expect_failed);
        char unknown[64];
        snprintf(unknown, sizeof unknown, " unknown=%zu\n", expect_unknown);
        char json_unknown[64];
        snprintf(json_unknown, sizeof json_unknown, "\"unknown\": %zu\n",
                 expect_unknown);
        CHECK(strstr(total, unknown) != NULL &&
                  strstr(json, json_unknown) != NULL,
              "%s: unknown is not %zu in '%.*s' or the JSON", directory,
              expect_unknown, (int)strcspn(total, "\n"), total);
        char failed[64];
        snprintf(failed, sizeof failed, "\"failed\": %d,", expect_failed);
        CHECK(strstr(json, failed) != NULL, "%s: JSON failed is not %d",
              directory, expect_failed);
        if (expect_line != NULL) {
            CHECK(strncmp(total, expect_line, strlen(expect_line)) == 0,
                  "%s: total line '%.*s', expected '%s'", directory,
                  (int)strcspn(total, "\n"), total, expect_line);
        }
    }
    free(json);
    free(output);
}

// The total line of the corpus, then one body each that has an instruction no
// row matches, a program without its stop, and three bytes cut off.
static void check_coverage(void)
{
    char directory[] = "/tmp/bm-isa-coverage-XXXXXX";
    CHECK(mkdtemp(directory) != NULL, "mkdtemp failed");
    char path[1100];
    size_t size = 0;
    unsigned char *base = (unsigned char *)read_text(BM_CORPUS_DIR "/base.bin",
                                                     &size);
    CHECK(base != NULL && size > 0x66, "cannot read base.bin");
    if (base == NULL || size <= 0x66) {
        free(base);
        return;
    }

    size_t insn_bytes = 0;
    size_t padding = 0;
    {
        struct body_set corpus = {0};
        load_set(&corpus, BM_CORPUS_DIR);
        for (size_t b = 0; b < corpus.count; b++) {
            size_t covered = 0;
            for (size_t i = 0; i < corpus.bodies[b].count; i++) {
                covered += corpus.bodies[b].insns[i].length;
            }
            insn_bytes += covered;
            padding += corpus.bodies[b].size - covered;
        }
        char line[160];
        snprintf(line, sizeof line,
                 "coverage bodies=%zu code_bytes=%zu padding_bytes=%zu "
                 "segmented=100.0%% unknown=0\n",
                 corpus.count, insn_bytes, padding);
        free_set(&corpus);
        char *output = NULL;
        int status = run_command(BM_BINARY " gpu coverage " BM_CORPUS_DIR,
                                 &output);
        const char *total = output != NULL ? line_starting(output, "coverage ")
                                           : NULL;
        CHECK(status == 0 && total != NULL && strcmp(total, line) == 0,
              "corpus: exit %d, total line '%s', expected '%s'", status,
              total != NULL ? total : "", line);
        free(output);
    }

    // 0x60 of base starts a six-byte add; with a first byte no row has, it
    // keeps its length and becomes an instruction no row matches.
    unsigned char *edited = malloc(size);
    CHECK(edited != NULL, "out of memory");
    if (edited == NULL) {
        free(base);
        return;
    }
    memcpy(edited, base, size);
    edited[0x60] = 0x01;
    CHECK(bm_isa_length(edited + 0x60, 6) == 6 &&
              bm_isa_match(edited + 0x60, 6) == NULL,
          "the edited instruction is not an unknown six-byte one");
    snprintf(path, sizeof path, "%s/unknown", directory);
    mkdir(path, 0700);
    snprintf(path, sizeof path, "%s/unknown/base.bin", directory);
    write_file(path, edited, size);
    snprintf(path, sizeof path, "%s/unknown", directory);
    check_coverage_run(path, 0, 1, NULL);

    memcpy(edited, base, size);
    memset(edited + size - 4, 0, 4);
    snprintf(path, sizeof path, "%s/nostop", directory);
    mkdir(path, 0700);
    snprintf(path, sizeof path, "%s/nostop/base.bin", directory);
    write_file(path, edited, size);
    snprintf(path, sizeof path, "%s/nostop", directory);
    check_coverage_run(path, 1, 0, NULL);

    snprintf(path, sizeof path, "%s/truncated", directory);
    mkdir(path, 0700);
    snprintf(path, sizeof path, "%s/truncated/base.bin", directory);
    write_file(path, base, size - 3);
    snprintf(path, sizeof path, "%s/truncated", directory);
    check_coverage_run(path, 1, 0, NULL);
    snprintf(path, sizeof path, "%s/truncated/err.txt", directory);
    size_t err_size = 0;
    char *err = read_text(path, &err_size);
    char expected[64];
    snprintf(expected, sizeof expected, "ran out of bytes at 0x%04zx",
             size - 4);
    CHECK(err != NULL && strstr(err, "truncated/base.bin") != NULL &&
              strstr(err, expected) != NULL,
          "truncated: the message names neither the file nor 0x%04zx: %s",
          size - 4, err != NULL ? err : "");
    free(err);

    free(edited);
    free(base);
    char command[1100];
    snprintf(command, sizeof command, "rm -rf %s", directory);
    CHECK(system(command) == 0, "cannot remove %s", directory);
}

// Writes held-out kernels for two seeds and checks the rule on them together
// with the corpus.
static void check_held_out(void)
{
    char directory[] = "/tmp/bm-isa-held-out-XXXXXX";
    CHECK(mkdtemp(directory) != NULL, "mkdtemp failed");
    struct body_set set = {0};
    load_set(&set, BM_CORPUS_DIR);
    static const unsigned seeds[] = {7, 1234};
    for (size_t s = 0; s < sizeof seeds / sizeof seeds[0]; s++) {
        char command[1200];
        snprintf(command, sizeof command,
                 BM_BINARY " gpu corpus --random 50 --seed %u --out %s/%u",
                 seeds[s], directory, seeds[s]);
        char *output = NULL;
        CHECK(run_command(command, &output) == 0, "%s failed", command);
        free(output);
        char path[1100];
        snprintf(path, sizeof path, "%s/%u", directory, seeds[s]);
        load_set(&set, path);
    }
    check_consistency(&set);
    free_set(&set);
    char command[1100];
    snprintf(command, sizeof command, "rm -rf %s", directory);
    CHECK(system(command) == 0, "cannot remove %s", directory);
}

// The value after "key=" on line, or NULL.
static const char *field(const char *line, const char *key)
{
    size_t length = strcspn(line, "\n");
    char pattern[32];
    snprintf(pattern, sizeof pattern, " %s=", key);
    for (const char *at = line; at < line + length; at++) {
        if (strncmp(at, pattern, strlen(pattern)) == 0) {
            return at + strlen(pattern);
        }
    }
    return NULL;
}

static int field_is(const char *line, const char *key, const char *value)
{
    const char *at = field(line, key);
    return at != NULL && strncmp(at, value, strlen(value)) == 0 &&
           (at[strlen(value)] == ' ' || at[strlen(value)] == '\n');
}

// Walks the probe: in the main program every run completes, the first output
// turns from the sentinel to 1 once and stays there, the second keeps the
// sentinel at every boundary but the last, and the stop at its own offset
// leaves 2 there.
static void check_probe_walk(void)
{
    char *output = NULL;
    int status = run_command(BM_BINARY " gpu stop-walk " BM_PROBE_PATH
                                       " --at all",
                             &output);
    CHECK(status == 0 && output != NULL, "probe walk exited %d", status);
    if (output == NULL) {
        return;
    }
    const char *main_program = line_starting(output, "program _agc.main ");
    CHECK(main_program != NULL, "no _agc.main header:\n%s", output);
    size_t boundaries = 0;
    int first_seen = 0;
    const char *last = NULL;
    for (const char *line = main_program != NULL ? strchr(main_program, '\n')
                                                 : NULL;
         line != NULL && line[1] == '0'; line = strchr(line + 1, '\n')) {
        line++;
        boundaries++;
        CHECK(field_is(line, "status", "completed"), "%.*s",
              (int)strcspn(line, "\n"), line);
        int first = field_is(line, "out", "1");
        CHECK(first || (field_is(line, "out", "sentinel") && !first_seen),
              "the first store flips more than once: %.*s",
              (int)strcspn(line, "\n"), line);
        first_seen |= first;
        if (last != NULL) {
            CHECK(field_is(last, "out2", "sentinel"),
                  "the second store ran before the last boundary: %.*s",
                  (int)strcspn(last, "\n"), last);
        }
        last = line;
    }
    CHECK(boundaries >= 4 && last != NULL && field_is(last, "out", "1") &&
              field_is(last, "out2", "2"),
          "the stop at its own offset does not leave out=1 out2=2:\n%s",
          output);
    printf("isa_walk probe boundaries=%zu\n", boundaries);
    free(output);
}

// A kernel that never ends must come back as a timeout from the watchdog,
// not hang the walk. Its loop holds forms the length rule cannot split, so it
// is walked at a listed offset: a stop over the constant program's first
// instruction leaves the main program spinning.
static void check_watchdog(void)
{
    char directory[] = "/tmp/bm-isa-spin-XXXXXX";
    CHECK(mkdtemp(directory) != NULL, "mkdtemp failed");
    char path[1100];
    snprintf(path, sizeof path, "%s/spin.metal", directory);
    static const char source[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void base(device float *out [[buffer(0)]],\n"
        "                 const device float *x [[buffer(1)]],\n"
        "                 const device float *y [[buffer(2)]],\n"
        "                 constant float &a [[buffer(3)]],\n"
        "                 uint i [[thread_position_in_grid]])\n"
        "{\n"
        "    volatile device float *v = out;\n"
        "    while (v[i] != -1.0f) {\n"
        "        v[i] = v[i] + a;\n"
        "    }\n"
        "}\n";
    write_file(path, (const unsigned char *)source, sizeof source - 1);
    char command[1300];
    snprintf(command, sizeof command,
             BM_BINARY " gpu stop-walk %s --at 0x0 --n 64", path);
    char *output = NULL;
    int status = run_command(command, &output);
    const char *total = output != NULL ? line_starting(output, "stop-walk runs=")
                                       : NULL;
    const char *timeout = total != NULL ? field(total, "timeout") : NULL;
    CHECK(status == 0 && timeout != NULL && atoi(timeout) >= 1 &&
              strstr(output, " status=timeout") != NULL,
          "the endless kernel did not come back as a timeout (exit %d):\n%s",
          status, output != NULL ? output : "");
    if (output != NULL) {
        printf("isa_walk %.*s\n", (int)strcspn(total != NULL ? total : "", "\n"),
               total != NULL ? total : "");
    }
    free(output);
    remove(path);
    rmdir(directory);
}

// The path this binary was started by, so it can run itself as a child.
static const char *self_path;

// The child side of check_lengths_on_gpu: runs the archive through the corpus
// run path as the row and prints one line with the first output word and the
// mismatches against the row's reference. A fresh process per archive keeps
// Metal from handing back a pipeline an earlier archive built.
static int run_archive(const char *name, const char *archive)
{
    const bm_corpus_entry *row = bm_corpus_find(name);
    char message[256] = "";
    bm_corpus_output output;
    if (row == NULL || bm_corpus_execute(row, archive, 4096, &output, message,
                                         sizeof message) != BM_OK) {
        printf("status=error message=\"%s\"\n", message);
        return 0;
    }
    bm_corpus_result compared = {0};
    bm_status status = bm_corpus_compare(row, &output, 0, 0.0f, &compared,
                                         message, sizeof message);
    uint32_t out = 0;
    memcpy(&out, output.out, sizeof out);
    bm_corpus_output_free(&output);
    if (status != BM_OK) {
        printf("status=error message=\"%s\"\n", message);
        return 0;
    }
    printf("status=completed out=0x%08x mismatches=%u\n", out,
           compared.mismatches);
    return 0;
}

// Writes body over the row's __TEXT,__text in a copy of base_path and runs it
// in a child. Returns the child's line in line.
static void run_body(const char *base_path, const char *directory,
                     const unsigned char *body, size_t size, char *line,
                     size_t line_size)
{
    char body_path[1100];
    char archive_path[1100];
    snprintf(body_path, sizeof body_path, "%s/body.bin", directory);
    snprintf(archive_path, sizeof archive_path, "%s/run.archive", directory);
    write_file(body_path, body, size);
    char command[4600];
    snprintf(command, sizeof command,
             BM_BINARY " archive replace %s --section __TEXT,__compute "
                       "--inner __TEXT,__text --body %s -o %s >/dev/null",
             base_path, body_path, archive_path);
    char *output = NULL;
    CHECK(run_command(command, &output) == 0, "%s failed", command);
    free(output);
    snprintf(command, sizeof command, "'%s' run-archive op-iadd-f32 %s",
             self_path, archive_path);
    output = NULL;
    run_command(command, &output);
    snprintf(line, line_size, "%.*s",
             output != NULL ? (int)strcspn(output, "\n") : 0,
             output != NULL ? output : "");
    free(output);
}

// The 0x27 group's length on the GPU. op-iadd-f32 holds two 10-byte
// instructions of the group whose byte 1 ends in 111, and a store after them.
// Each of the eight values of byte 1's low three bits is written into one of
// them, and the program is run once as it is and once with the two bytes 05 00
// inserted after the instruction's tenth byte, so it has room for 10 or for
// 12. Only the length the GPU reads keeps the rest of the program in step, so
// the store runs with the room the rule gives and not with the other.
static void check_lengths_on_gpu(void)
{
    char directory[] = "/tmp/bm-isa-lengths-XXXXXX";
    CHECK(mkdtemp(directory) != NULL, "mkdtemp failed");
    char base_path[1100];
    snprintf(base_path, sizeof base_path, "%s/base.archive", directory);
    char message[256] = "";
    bm_status status = bm_corpus_compile(bm_corpus_find("op-iadd-f32"),
                                         base_path, message, sizeof message);
    CHECK(status == BM_OK, "cannot compile op-iadd-f32: %s", message);
    bm_archive archive;
    memset(&archive, 0, sizeof archive);
    bm_archive_section *compute = NULL;
    bm_corpus_code code;
    if (status != BM_OK || bm_archive_open(base_path, &archive) != BM_OK ||
        (compute = bm_archive_find_section(&archive, "__TEXT",
                                           "__compute")) == NULL ||
        bm_corpus_code_range(archive.bytes + compute->file_offset,
                             (size_t)compute->size, &code) != BM_OK) {
        CHECK(0, "%s holds no code", base_path);
        bm_archive_close(&archive);
        return;
    }
    size_t size = code.size;
    unsigned char *body = malloc(size + 2);
    unsigned char *variant = malloc(size + 2);
    CHECK(body != NULL && variant != NULL, "out of memory");
    if (body == NULL || variant == NULL) {
        free(body);
        free(variant);
        bm_archive_close(&archive);
        return;
    }
    memcpy(body, archive.bytes + compute->file_offset + code.offset, size);
    bm_archive_close(&archive);

    size_t starts[BM_ISA_MAX_RANGES];
    for (size_t p = 0; p < code.program_count && p < BM_ISA_MAX_RANGES; p++) {
        starts[p] = (size_t)code.programs[p].offset;
    }
    static bm_insn insns[1024];
    size_t count = 0;
    bm_isa_body segmented;
    status = bm_isa_segment(body, size, starts, NULL,
                            code.program_count < BM_ISA_MAX_RANGES
                                ? code.program_count
                                : BM_ISA_MAX_RANGES,
                            insns, sizeof insns / sizeof insns[0], &count,
                            &segmented);
    size_t sites[8];
    size_t site_count = 0;
    size_t store = 0;
    for (size_t i = 0; status == BM_OK && i < count; i++) {
        const unsigned char *bytes = body + insns[i].offset;
        if (bytes[0] == 0x27 && (bytes[1] & 0x07) == 0x07 && site_count < 8) {
            sites[site_count++] = insns[i].offset;
        } else if (site_count != 0 && (bytes[0] & 0x3f) == 0x27 &&
                   (bytes[0] & 0x40)) {
            store = insns[i].offset;
        }
    }
    CHECK(site_count == 2 && store > sites[1],
          "op-iadd-f32 does not hold two 10-byte 0x27 instructions and a "
          "store after them");

    char nostore[256] = "";
    char line[256] = "";
    if (site_count == 2 && store > sites[1]) {
        run_body(base_path, directory, body, size, line, sizeof line);
        CHECK(strstr(line, " mismatches=0") != NULL,
              "op-iadd-f32 rebuilt from its own body: %s", line);
        memcpy(variant, body, size);
        memcpy(variant + store, bm_isa_stop()->match_bits,
               bm_isa_stop()->length);
        run_body(base_path, directory, variant, size, nostore, sizeof nostore);
        CHECK(strncmp(nostore, "status=completed ", 17) == 0 &&
                  strstr(nostore, " mismatches=0") == NULL,
              "op-iadd-f32 with a stop over its store: %s", nostore);
        printf("isa_lengths op-iadd-f32 store 0x%04zx no-store %s\n", store,
               nostore);
    }
    for (size_t run = 0; nostore[0] != '\0' && run < 8 * site_count; run++) {
        size_t at = sites[run / 8];
        unsigned form = (unsigned)(run % 8);
        unsigned char byte1 = (unsigned char)((body[at + 1] & ~0x07u) | form);
        unsigned char insn[12];
        memcpy(insn, body + at, 10);
        insn[1] = byte1;
        insn[10] = 0x05;
        insn[11] = 0x00;
        size_t rule = bm_isa_length(insn, sizeof insn);
        for (size_t room = 10; room <= 12; room += 2) {
            memcpy(variant, body, at + 10);
            variant[at + 1] = byte1;
            memcpy(variant + at + 10, insn + 10, room - 10);
            memcpy(variant + at + room, body + at + 10, size - at - 10);
            run_body(base_path, directory, variant, size + room - 10, line,
                     sizeof line);
            int ran = strncmp(line, "status=completed ", 17) == 0 &&
                      strcmp(line, nostore) != 0;
            printf("isa_lengths 0x%04zx byte1=%02x room=%zu rule=%zu "
                   "store=%s %s\n",
                   at, byte1, room, rule, ran ? "ran" : "no", line);
            CHECK(ran == (room == rule) && (ran || strcmp(line, nostore) == 0),
                  "27 %02x at 0x%zx with room for %zu bytes, the rule gives "
                  "%zu: %s",
                  byte1, at, room, rule, line);
        }
    }
    free(variant);
    free(body);
    char command[1100];
    snprintf(command, sizeof command, "rm -rf %s", directory);
    CHECK(system(command) == 0, "cannot remove %s", directory);
}

// The table section of docs/isa/g16.md is what isa-table --markdown prints.
static int check_doc(void)
{
    size_t size = 0;
    char *doc = read_text(BM_DOC_PATH, &size);
    CHECK(doc != NULL, "cannot read %s", BM_DOC_PATH);
    if (doc == NULL) {
        return 1;
    }
    static const char begin[] = "<!-- isa-table begin -->\n";
    static const char end[] = "<!-- isa-table end -->\n";
    char *from = strstr(doc, begin);
    char *to = from != NULL ? strstr(from, end) : NULL;
    CHECK(from != NULL && to != NULL, "%s has no isa-table markers",
          BM_DOC_PATH);
    if (from == NULL || to == NULL) {
        free(doc);
        return 1;
    }
    from += strlen(begin);

    char *generated = NULL;
    size_t generated_size = 0;
    FILE *memory = open_memstream(&generated, &generated_size);
    CHECK(memory != NULL && bm_isa_write_markdown(memory) == BM_OK,
          "cannot write the table");
    if (memory != NULL) {
        fclose(memory);
    }

    FILE *tool = popen(BM_BINARY " gpu isa-table --markdown", "r");
    char *printed = calloc(1, generated_size + 2);
    size_t printed_size =
        tool != NULL && printed != NULL
            ? fread(printed, 1, generated_size + 1, tool)
            : 0;
    int tool_status = tool != NULL ? pclose(tool) : -1;
    CHECK(tool_status == 0, "bm gpu isa-table --markdown failed");

    size_t section = (size_t)(to - from);
    CHECK(generated != NULL && printed_size == generated_size &&
              memcmp(printed, generated, generated_size) == 0,
          "bm gpu isa-table --markdown differs from bm_isa_write_markdown");
    if (generated != NULL &&
        (section != generated_size || memcmp(from, generated, section) != 0)) {
        size_t line = 1;
        size_t i = 0;
        while (i < section && i < generated_size && from[i] == generated[i]) {
            line += from[i] == '\n';
            i++;
        }
        CHECK(0, "%s: the table section differs from bm gpu isa-table "
                 "--markdown at line %zu of the section; regenerate it",
              BM_DOC_PATH, line);
    }
    free(printed);
    free(generated);
    free(doc);
    return 0;
}

int main(int argc, char **argv)
{
    self_path = argv[0];
    const char *mode = argc > 1 ? argv[1] : "";
    if (strcmp(mode, "run-archive") == 0 && argc == 4) {
        return run_archive(argv[2], argv[3]);
    } else if (strcmp(mode, "doc") == 0) {
        check_doc();
    } else if (strcmp(mode, "consistency") == 0) {
        struct body_set set = {0};
        load_set(&set, BM_CORPUS_DIR);
        check_consistency(&set);
        free_set(&set);
    } else if (strcmp(mode, "coverage") == 0) {
        check_coverage();
    } else if (strcmp(mode, "held-out") == 0) {
        check_held_out();
    } else if (strcmp(mode, "walk") == 0) {
        check_probe_walk();
        check_watchdog();
    } else if (strcmp(mode, "lengths") == 0) {
        check_lengths_on_gpu();
    } else {
        check_rows();
        check_bounds();
        check_corpus();
    }
    if (failures != 0) {
        fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    return 0;
}
