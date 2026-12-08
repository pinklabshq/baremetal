// SPDX-License-Identifier: Apache-2.0
#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
            int disjoint = 0;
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
    const char *mode = argc > 1 ? argv[1] : "";
    if (strcmp(mode, "doc") == 0) {
        check_doc();
    } else if (strcmp(mode, "consistency") == 0) {
        struct body_set set = {0};
        load_set(&set, BM_CORPUS_DIR);
        check_consistency(&set);
        free_set(&set);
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
