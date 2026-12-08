// SPDX-License-Identifier: Apache-2.0
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/isa.h>

// The corpus kernels every instruction of which a named row decodes.
static const char *const subset[] = {
    "addr-buf-2",        "addr-off-0",        "addr-off-1",
    "addr-off-2",        "addr-off-64",       "base",
    "const-f32-0",       "const-f32-1",       "const-f32-1e30",
    "const-f32-1p5",     "const-f32-2p5",     "const-f32-3p14159",
    "const-f32-neg1",    "op-fadd-f32",       "op-fmul-f32",
    "op-fmul-o1",        "op-fsub-f32",       "op-fsub-k3p14159",
    "op-fsub-o1",        "saxpy-f32",
};

#define SUBSET_COUNT (sizeof subset / sizeof subset[0])

static int failures;

#define CHECK(condition, ...)                                                  \
    do {                                                                       \
        if (!(condition)) {                                                    \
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
    char *text = NULL;
    size_t used = 0;
    size_t capacity = 0;
    int c;
    while ((c = fgetc(file)) != EOF) {
        if (used + 1 >= capacity) {
            capacity = capacity ? 2 * capacity : 4096;
            char *grown = realloc(text, capacity);
            if (grown == NULL) {
                free(text);
                fclose(file);
                return NULL;
            }
            text = grown;
        }
        text[used++] = (char)c;
    }
    fclose(file);
    if (text == NULL) {
        text = calloc(1, 1);
    } else {
        text[used] = '\0';
    }
    if (size != NULL) {
        *size = used;
    }
    return text;
}

static int is_named(const bm_isa_encoding *row)
{
    return strncmp(row->mnemonic, "unk_", 4) != 0;
}

// Every bit of every row is a match bit or lies in exactly one field.
static void check_cover(void)
{
    for (size_t r = 0; r < bm_isa_g16_count; r++) {
        const bm_isa_encoding *row = &bm_isa_g16[r];
        unsigned char count[8 * BM_ISA_MAX_LENGTH] = {0};
        for (size_t bit = 0; bit < 8u * row->length; bit++) {
            count[bit] += (row->match_mask[bit / 8] >> (bit % 8)) & 1u;
        }
        for (size_t f = 0; f < row->field_count; f++) {
            const bm_isa_field *field = &row->fields[f];
            for (unsigned bit = 0; bit < field->width; bit++) {
                unsigned at = field->offset + bit;
                if (at < 8u * row->length) {
                    count[at]++;
                } else {
                    CHECK(0, "cover: %s.%s runs past the row", row->mnemonic,
                          field->name);
                }
            }
        }
        for (size_t bit = 0; bit < 8u * row->length; bit++) {
            CHECK(count[bit] == 1, "cover: %s bit %zu is covered %u times",
                  row->mnemonic, bit, count[bit]);
        }
    }
}

// Decoding and encoding again gives back every instruction of every body.
static size_t check_body(const unsigned char *body, size_t size,
                         const char *name)
{
    size_t instructions = 0;
    size_t at = 0;
    while (at < size) {
        bm_insn insn;
        if (bm_isa_decode(body + at, size - at, at, &insn) != BM_OK) {
            CHECK(0, "bytes: %s does not decode at 0x%zx", name, at);
            return instructions;
        }
        unsigned char again[BM_ISA_MAX_LENGTH];
        CHECK(insn.encoding != NULL, "bytes: %s 0x%zx matches no row", name,
              at);
        if (insn.encoding != NULL) {
            CHECK(bm_isa_encode(insn.encoding, insn.values, again) == BM_OK &&
                      memcmp(again, body + at, insn.length) == 0,
                  "bytes: %s 0x%zx does not encode back", name, at);
        }
        instructions++;
        at += insn.length;
        if (insn.encoding == bm_isa_stop()) {
            while (at + 2 <= size &&
                   (body[at] | body[at + 1] << 8) == BM_ISA_G16_FILL) {
                at += 2;
            }
        }
    }
    return instructions;
}

static void check_corpus(void)
{
    DIR *dir = opendir(BM_CORPUS_DIR);
    CHECK(dir != NULL, "bytes: cannot open %s", BM_CORPUS_DIR);
    if (dir == NULL) {
        return;
    }
    size_t bodies = 0;
    size_t instructions = 0;
    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        size_t length = strlen(entry->d_name);
        if (length <= 4 || strcmp(entry->d_name + length - 4, ".bin") != 0) {
            continue;
        }
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", BM_CORPUS_DIR, entry->d_name);
        size_t size = 0;
        char *body = read_text(path, &size);
        CHECK(body != NULL, "bytes: cannot read %s", path);
        if (body != NULL) {
            instructions +=
                check_body((const unsigned char *)body, size, entry->d_name);
            bodies++;
        }
        free(body);
    }
    closedir(dir);
    printf("bytes bodies=%zu instructions=%zu\n", bodies, instructions);
}

// The listing of every subset kernel equals its golden file, and holds no
// .raw line.
static void check_golden(void)
{
    for (size_t k = 0; k < SUBSET_COUNT; k++) {
        char path[1024];
        snprintf(path, sizeof path, "%s/%s.bin", BM_CORPUS_DIR, subset[k]);
        size_t size = 0;
        char *body = read_text(path, &size);
        snprintf(path, sizeof path, "%s/%s.dis", BM_ISA_DIR, subset[k]);
        char *golden = read_text(path, NULL);
        FILE *listing = tmpfile();
        CHECK(body != NULL && golden != NULL && listing != NULL,
              "golden: cannot read %s", subset[k]);
        if (body != NULL && golden != NULL && listing != NULL) {
            CHECK(bm_isa_disassemble(listing, (const unsigned char *)body,
                                     size, 0) == BM_OK,
                  "golden: %s does not disassemble", subset[k]);
            long length = ftell(listing);
            char *text = calloc(1, (size_t)length + 1);
            rewind(listing);
            if (text != NULL &&
                fread(text, 1, (size_t)length, listing) == (size_t)length) {
                CHECK(strcmp(text, golden) == 0,
                      "golden: %s differs from %s", subset[k], path);
                CHECK(strstr(text, ".raw") == NULL, "golden: %s has .raw",
                      subset[k]);
                const char *unk = text;
                while ((unk = strstr(unk, " unk_")) != NULL) {
                    CHECK(strncmp(unk, " unk_03000700000000000000 ", 26) == 0,
                          "golden: %s has a catch-all row past the constant "
                          "program",
                          subset[k]);
                    unk++;
                }
            }
            free(text);
        }
        if (listing != NULL) {
            fclose(listing);
        }
        free(body);
        free(golden);
    }
    printf("golden kernels=%zu\n", SUBSET_COUNT);
}

// Whether the comma-separated list ids names id.
static int lists(const char *ids, const char *id)
{
    size_t length = strlen(id);
    for (const char *at = ids; at != NULL && *at != '\0';) {
        const char *end = strchr(at, ',');
        size_t part = end ? (size_t)(end - at) : strlen(at);
        if (part == length && strncmp(at, id, length) == 0) {
            return 1;
        }
        at = end ? end + 1 : NULL;
    }
    return 0;
}

// Every field of every named row names confirm rows that the table holds,
// or is listed as blocked in the docs; every id a row's confirm names lies
// in the table.
static void check_confirm(void)
{
    char *table = read_text(BM_ISA_DIR "/g16-confirm.tsv", NULL);
    char *doc = read_text(BM_DOC_PATH, NULL);
    CHECK(table != NULL && doc != NULL, "confirm: cannot read the table or doc");
    if (table == NULL || doc == NULL) {
        free(table);
        free(doc);
        return;
    }
    char ids[4096] = "";
    for (char *line = table; line != NULL && *line != '\0';) {
        char *end = strchr(line, '\n');
        if (*line != '#' && *line != '\n') {
            size_t length = strcspn(line, "\t");
            snprintf(ids + strlen(ids), sizeof ids - strlen(ids), "%.*s,",
                     (int)length, line);
        }
        line = end ? end + 1 : NULL;
    }
    size_t fields = 0;
    size_t blocked = 0;
    for (size_t r = 0; r < bm_isa_g16_count; r++) {
        const bm_isa_encoding *row = &bm_isa_g16[r];
        if (!is_named(row)) {
            continue;
        }
        for (size_t f = 0; f < row->field_count; f++) {
            const bm_isa_field *field = &row->fields[f];
            fields++;
            char entry[96];
            snprintf(entry, sizeof entry, "| `%s.%s` |", row->mnemonic,
                     field->name);
            if (field->confirm == NULL) {
                blocked++;
                CHECK(strstr(doc, entry) != NULL,
                      "confirm: %s.%s has no confirm row and is not blocked",
                      row->mnemonic, field->name);
                continue;
            }
            char list[256];
            snprintf(list, sizeof list, "%s", field->confirm);
            char *save = NULL;
            for (char *id = strtok_r(list, ",", &save); id != NULL;
                 id = strtok_r(NULL, ",", &save)) {
                CHECK(lists(ids, id), "confirm: %s.%s names %s, not in the table",
                      row->mnemonic, field->name, id);
                CHECK(lists(row->confirm, id),
                      "confirm: %s's confirm misses %s", row->mnemonic, id);
            }
        }
    }
    printf("confirm fields=%zu blocked=%zu\n", fields, blocked);
    free(table);
    free(doc);
}

int main(void)
{
    check_cover();
    check_corpus();
    check_golden();
    check_confirm();
    if (failures != 0) {
        fprintf(stderr, "disasm: %d failures\n", failures);
        return EXIT_FAILURE;
    }
    printf("disasm: ok\n");
    return EXIT_SUCCESS;
}
