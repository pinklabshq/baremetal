// SPDX-License-Identifier: Apache-2.0
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include <baremetal/isa.h>

#define FUZZ_VALUES 100000
#define FUZZ_SEED 0x6236u

static int failures;

#define CHECK(condition, ...)                                                  \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, __VA_ARGS__);                                      \
            fputc('\n', stderr);                                               \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static char *read_file(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    fseek(file, 0, SEEK_END);
    long length = ftell(file);
    rewind(file);
    char *bytes = length >= 0 ? malloc((size_t)length + 1) : NULL;
    if (bytes != NULL &&
        fread(bytes, 1, (size_t)length, file) != (size_t)length) {
        free(bytes);
        bytes = NULL;
    }
    fclose(file);
    if (bytes != NULL) {
        bytes[length] = '\0';
        *size = (size_t)length;
    }
    return bytes;
}

// The listing bm_isa_disassemble writes with asm_syntax set.
static char *listing(const unsigned char *body, size_t size, size_t *length)
{
    char *text = NULL;
    FILE *out = open_memstream(&text, length);
    if (out == NULL) {
        return NULL;
    }
    bm_status status = bm_isa_disassemble(out, body, size, 1);
    fclose(out);
    if (status != BM_OK) {
        free(text);
        return NULL;
    }
    return text;
}

// The same body written with every instruction as a .raw line.
static char *raw_listing(const unsigned char *body, size_t size)
{
    char *text = NULL;
    size_t length = 0;
    FILE *out = open_memstream(&text, &length);
    if (out == NULL) {
        return NULL;
    }
    size_t at = 0;
    while (at < size) {
        bm_insn insn;
        if (bm_isa_decode(body + at, size - at, at, &insn) != BM_OK) {
            break;
        }
        fprintf(out, ".raw 0x");
        for (size_t b = 0; b < insn.length; b++) {
            fprintf(out, "%02x", body[at + b]);
        }
        fprintf(out, "\n");
        at += insn.length;
        size_t fill = at;
        while (insn.encoding == bm_isa_stop() && fill + 2 <= size &&
               (body[fill] | body[fill + 1] << 8) == BM_ISA_G16_FILL) {
            fill += 2;
        }
        if (fill > at) {
            fprintf(out, ".pad %zu\n", fill - at);
            at = fill;
        }
    }
    fclose(out);
    return text;
}

// Assembles text and compares the bytes with want; returns 0 when they match.
static int assembles_to(const char *text, const unsigned char *want,
                        size_t want_size, const char *what)
{
    unsigned char *bytes = NULL;
    size_t size = 0;
    size_t instructions = 0;
    bm_isa_asm_error error;
    bm_status status =
        bm_isa_assemble(text, strlen(text), &bytes, &size, &instructions, &error);
    int same = status == BM_OK && size == want_size &&
               memcmp(bytes, want, size) == 0;
    CHECK(same, "%s: %s", what,
          status != BM_OK ? error.message : "the bytes differ");
    if (status != BM_OK) {
        fprintf(stderr, "  line %zu\n", error.line);
    }
    free(bytes);
    return same ? 0 : -1;
}

// Every corpus body assembles back from its listing, and from a listing that
// writes each of its instructions as .raw.
static void check_roundtrip(void)
{
    DIR *dir = opendir(BM_CORPUS_DIR);
    CHECK(dir != NULL, "roundtrip: cannot open %s", BM_CORPUS_DIR);
    if (dir == NULL) {
        return;
    }
    size_t bodies = 0;
    size_t with_raw = 0;
    size_t passed = 0;
    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        size_t length = strlen(entry->d_name);
        if (length <= 4 || strcmp(entry->d_name + length - 4, ".bin") != 0) {
            continue;
        }
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", BM_CORPUS_DIR, entry->d_name);
        size_t size = 0;
        unsigned char *body = (unsigned char *)read_file(path, &size);
        size_t text_length = 0;
        char *text = body ? listing(body, size, &text_length) : NULL;
        char *raw = body ? raw_listing(body, size) : NULL;
        CHECK(text != NULL && raw != NULL, "roundtrip: cannot list %s", path);
        if (text != NULL && raw != NULL) {
            bodies++;
            with_raw += strstr(text, ".raw") != NULL;
            char what[1100];
            snprintf(what, sizeof what, "roundtrip: %s", entry->d_name);
            int ok = assembles_to(text, body, size, what) == 0;
            snprintf(what, sizeof what, "roundtrip: %s as .raw", entry->d_name);
            ok = assembles_to(raw, body, size, what) == 0 && ok;
            passed += ok;
        }
        free(text);
        free(raw);
        free(body);
    }
    closedir(dir);
    CHECK(bodies > 0, "roundtrip: no bodies");
    printf("roundtrip bodies=%zu with_raw=%zu identical=%zu\n", bodies,
           with_raw, passed);
}

static uint64_t next(uint64_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    return *state;
}

// Random values in every field of the rows, both ways: the bytes assemble
// back from their text, and the text lists back from its bytes. Every row
// must assemble at least once, so a draw that collapses onto a few rows fails.
static void check_fuzz(void)
{
    size_t *assembled = calloc(bm_isa_g16_count, sizeof *assembled);
    CHECK(assembled != NULL, "fuzz: out of memory");
    if (assembled == NULL) {
        return;
    }
    size_t named = 0;
    while (named < bm_isa_g16_count &&
           strncmp(bm_isa_g16[named].mnemonic, "unk_", 4) != 0) {
        named++;
    }
    uint64_t state = FUZZ_SEED;
    size_t checked = 0;
    size_t shadowed = 0;
    size_t marked = 0;
    for (size_t i = 0; i < FUZZ_VALUES; i++) {
        // Half the draws land on the named rows, which hold the operands.
        size_t r = i % 2 ? next(&state) % bm_isa_g16_count
                         : next(&state) % named;
        const bm_isa_encoding *row = &bm_isa_g16[r];
        uint64_t values[BM_ISA_MAX_FIELDS];
        for (size_t f = 0; f < row->field_count; f++) {
            unsigned width = row->fields[f].width;
            values[f] = next(&state) & (width < 64 ? (1ull << width) - 1
                                                   : UINT64_MAX);
        }
        unsigned char bytes[BM_ISA_MAX_LENGTH];
        if (bm_isa_encode(row, values, bytes) != BM_OK) {
            CHECK(0, "fuzz: %s does not encode", row->mnemonic);
            continue;
        }
        if (bm_isa_match(bytes, row->length) != row) {
            shadowed++;
            continue;
        }
        bm_insn insn;
        char text[512];
        char again[512];
        if (bm_isa_decode(bytes, row->length, 0, &insn) != BM_OK ||
            bm_isa_format(&insn, bytes, 1, text, sizeof text) != BM_OK) {
            CHECK(0, "fuzz: %s does not list", row->mnemonic);
            continue;
        }
        marked += strchr(text, '?') != NULL;
        unsigned char *out = NULL;
        size_t size = 0;
        size_t count = 0;
        bm_isa_asm_error error;
        if (bm_isa_assemble(text, strlen(text), &out, &size, &count,
                            &error) != BM_OK) {
            CHECK(0, "fuzz: '%s' does not assemble: %s", text, error.message);
            continue;
        }
        int same_bytes = size == row->length && memcmp(out, bytes, size) == 0;
        CHECK(same_bytes, "fuzz: '%s' assembles to other bytes", text);
        if (same_bytes &&
            bm_isa_decode(out, size, 0, &insn) == BM_OK &&
            bm_isa_format(&insn, out, 1, again, sizeof again) == BM_OK) {
            CHECK(strcmp(text, again) == 0, "fuzz: '%s' lists back as '%s'",
                  text, again);
        }
        free(out);
        assembled[r] += same_bytes;
        checked++;
    }
    size_t rows = 0;
    for (size_t r = 0; r < bm_isa_g16_count; r++) {
        CHECK(assembled[r] > 0, "fuzz: no draw assembled through %s",
              bm_isa_g16[r].mnemonic);
        rows += assembled[r] > 0;
    }
    free(assembled);
    printf("fuzz values=%d seed=0x%x checked=%zu shadowed=%zu marked=%zu "
           "rows=%zu/%zu\n",
           FUZZ_VALUES, FUZZ_SEED, checked, shadowed, marked, rows,
           bm_isa_g16_count);
}

// Runs bm gpu asm with arguments and redirections and checks it exits 2 and
// prints exactly want on stderr.
static void check_command(const char *arguments, const char *want)
{
    char output[] = "/tmp/bm-asm-error-XXXXXX";
    int fd = mkstemp(output);
    if (fd < 0) {
        CHECK(0, "errors: mkstemp failed");
        return;
    }
    close(fd);
    char command[4096];
    snprintf(command, sizeof command, "'%s' gpu asm %s 2>'%s' >/dev/null",
             BM_BINARY, arguments, output);
    int code = system(command);
    size_t stderr_size = 0;
    char *printed = read_file(output, &stderr_size);
    CHECK(code != -1 && WIFEXITED(code) && WEXITSTATUS(code) == 2,
          "errors: bm gpu asm %s did not exit 2", arguments);
    CHECK(printed != NULL && strcmp(printed, want) == 0,
          "errors: bm gpu asm %s printed '%s'", arguments,
          printed ? printed : "");
    free(printed);
    remove(output);
}

// Each file in the errors directory names, in a comment on any line, the line
// it fails on and the message: "; error: <line>: <message>". Each is checked
// through the library, through bm gpu asm reading the file, and through
// bm gpu asm reading it from stdin.
static void check_error_files(void)
{
    DIR *dir = opendir(BM_ASM_ERRORS_DIR);
    CHECK(dir != NULL, "errors: cannot open %s", BM_ASM_ERRORS_DIR);
    if (dir == NULL) {
        return;
    }
    size_t files = 0;
    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        size_t length = strlen(entry->d_name);
        if (length <= 2 || strcmp(entry->d_name + length - 2, ".s") != 0) {
            continue;
        }
        files++;
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", BM_ASM_ERRORS_DIR, entry->d_name);
        size_t size = 0;
        char *text = read_file(path, &size);
        char want[256] = "";
        const char *header = text ? strstr(text, "; error: ") : NULL;
        if (header == NULL || sscanf(header, "; error: %255[^\n]", want) != 1) {
            CHECK(0, "errors: %s has no '; error:' header", entry->d_name);
            free(text);
            continue;
        }
        unsigned char *bytes = NULL;
        size_t out = 0;
        size_t count = 0;
        bm_isa_asm_error error;
        bm_status status =
            bm_isa_assemble(text, size, &bytes, &out, &count, &error);
        char got[256];
        snprintf(got, sizeof got, "%zu: %s", error.line, error.message);
        CHECK(status == BM_ERR_FORMAT && strcmp(got, want) == 0,
              "errors: %s gave '%s', expected '%s'", entry->d_name,
              status == BM_OK ? "no error" : got, want);
        free(bytes);
        free(text);

        char arguments[1100];
        char line[1300];
        snprintf(arguments, sizeof arguments, "'%s' -o /dev/null", path);
        snprintf(line, sizeof line, "%s:%s\n", path, want);
        check_command(arguments, line);
        snprintf(arguments, sizeof arguments, "- -o /dev/null <'%s'", path);
        snprintf(line, sizeof line, "<stdin>:%s\n", want);
        check_command(arguments, line);
    }
    closedir(dir);
    CHECK(files > 0, "errors: no files");
    printf("errors files=%zu\n", files);
}

static void check_same(const char *a, const char *b, const char *what)
{
    unsigned char *first = NULL;
    size_t first_size = 0;
    size_t count = 0;
    bm_isa_asm_error error;
    if (bm_isa_assemble(a, strlen(a), &first, &first_size, &count, &error) !=
        BM_OK) {
        CHECK(0, "%s: '%s' does not assemble: %s", what, a, error.message);
        return;
    }
    assembles_to(b, first, first_size, what);
    free(first);
}

// Every listing the assembly confirm table names assembles to a body as long
// as its kernel's and differs from it.
static void check_confirm_listings(void)
{
    size_t size = 0;
    char *table = read_file(BM_ISA_DIR "/g16-asm-confirm.tsv", &size);
    CHECK(table != NULL, "listings: cannot read the table");
    size_t rows = 0;
    char *save = NULL;
    for (char *line = table ? strtok_r(table, "\n", &save) : NULL;
         line != NULL; line = strtok_r(NULL, "\n", &save)) {
        char id[64];
        char kernel[64];
        char name[128];
        if (line[0] == '#' ||
            sscanf(line, "%63s %63s %127s", id, kernel, name) != 3) {
            continue;
        }
        rows++;
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", BM_ISA_DIR, name);
        size_t text_size = 0;
        char *text = read_file(path, &text_size);
        snprintf(path, sizeof path, "%s/%s.bin", BM_CORPUS_DIR, kernel);
        size_t body_size = 0;
        char *body = read_file(path, &body_size);
        unsigned char *bytes = NULL;
        size_t assembled = 0;
        size_t count = 0;
        bm_isa_asm_error error;
        CHECK(text != NULL && body != NULL &&
                  bm_isa_assemble(text, text_size, &bytes, &assembled, &count,
                                  &error) == BM_OK &&
                  assembled == body_size && memcmp(bytes, body, body_size) != 0,
              "listings: %s does not assemble to an edited %s", name, kernel);
        free(bytes);
        free(text);
        free(body);
    }
    CHECK(rows > 0, "listings: the table has no rows");
    free(table);
    printf("listings rows=%zu\n", rows);
}

// A confirm row whose listing assembles shorter than its kernel's body is
// refused before anything is dispatched, so this needs no GPU.
static void check_confirm_length(void)
{
    char directory[] = "/tmp/bm-asm-confirm-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        CHECK(0, "confirm: mkdtemp failed");
        return;
    }
    char listing[64];
    char table[64];
    char output[64];
    snprintf(listing, sizeof listing, "%s/short.s", directory);
    snprintf(table, sizeof table, "%s/short.tsv", directory);
    snprintf(output, sizeof output, "%s/out.txt", directory);
    FILE *file = fopen(listing, "w");
    if (file != NULL) {
        fputs("unk_03000700000000000000 unk1=0xc000000004000\n"
              "stop\n"
              ".pad 50\n"
              "sr 160\n"
              "ld.wait r0, u1, r1 unk0=0x1 unk1=0x1\n"
              "ld.wait r2, u2, r1\n"
              "ffma r0, u8, r2\n"
              "st r0, u0\n",
              file);
        fclose(file);
    }
    file = fopen(table, "w");
    if (file != NULL) {
        fputs("short\tsaxpy-f32\tshort.s\t-\t-\tsaxpy-addend-x\n", file);
        fclose(file);
    }
    char command[4096];
    snprintf(command, sizeof command,
             "'%s' gpu confirm '%s' --corpus '%s' >'%s' 2>&1", BM_BINARY,
             table, BM_CORPUS_DIR, output);
    int code = system(command);
    size_t size = 0;
    char *printed = read_file(output, &size);
    CHECK(code != -1 && WIFEXITED(code) && WEXITSTATUS(code) == 1,
          "confirm: a short listing did not exit 1");
    CHECK(printed != NULL &&
              strstr(printed, "error=\"short.s assembles to 118 bytes, the "
                              "body has 122\" FAIL") != NULL,
          "confirm: a short listing printed '%s'", printed ? printed : "");
    printf("%s", printed ? printed : "");
    free(printed);
    remove(listing);
    remove(table);
    remove(output);
    rmdir(directory);
}

// The parts of the syntax a compiled listing never shows.
static void check_syntax(void)
{
    size_t size = 0;
    unsigned char *saxpy =
        (unsigned char *)read_file(BM_CORPUS_DIR "/saxpy-f32.bin", &size);
    CHECK(saxpy != NULL, "syntax: cannot read saxpy-f32.bin");
    if (saxpy == NULL) {
        return;
    }
    const char *body =
        "; tests/corpus/saxpy-f32.bin\r\n"
        "unk_03000700000000000000 unk1=0xc000000004000\n"
        "stop\n"
        "\t.pad 50   ; fill to the main program\n"
        "\n"
        "sr 0xa0\n"
        "ld.wait r0, u1, r1 unk0=1 unk1=0x1\n"
        "  ld.wait r2,u2 ,r1\n"
        ".raw 0x09010e11810402c2\n"
        "st r0, u0\n"
        "stop";
    assembles_to(body, saxpy, size, "syntax: comments, spacing, hex, .raw");
    free(saxpy);

    check_same("ffma r0, u8, r2", "ffma.l r0, u8, r2",
               "syntax: .l picks the only row");
    check_same("ffma r2, 7.5f, r0", "ffma r2, 0x40f00000, r0",
               "syntax: float decimal and bits");
    check_same("ffma r2, 0.25f, r0", "ffma r2, 2.5e-1f, r0",
               "syntax: float exponent");
    check_same("ffma r2, 0f, r0", "ffma r2, 0x00000000, r0",
               "syntax: float zero");
    check_same("sr 160", "sr 0XA0", "syntax: hex after 0X");
    check_same("sr 0", "sr 0x0", "syntax: a lone zero is decimal");
    check_same("ffma.neg0 r0, u8, r2", "ffma.neg0? r0, u8, r2",
               "syntax: a mark on a confirmed flag");
    check_same("ld.wait r0, u1, r128? unk1=0x1",
               ".raw 0x6700540001802000510100404600",
               "syntax: a marked ld idx");

    unsigned char *bytes = NULL;
    size_t count = 0;
    bm_isa_asm_error error;
    const char *two = "sr 160\n.pad 4\nstop\n";
    CHECK(bm_isa_assemble(two, strlen(two), &bytes, &size, &count, &error) ==
                  BM_OK &&
              count == 2 && size == 12,
          "syntax: two instructions and a pad count %zu, %zu bytes", count,
          size);
    free(bytes);
    printf("syntax: ok\n");
}

int main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "syntax";
    if (strcmp(mode, "roundtrip") == 0) {
        check_roundtrip();
    } else if (strcmp(mode, "fuzz") == 0) {
        check_fuzz();
    } else if (strcmp(mode, "errors") == 0) {
        check_error_files();
    } else if (strcmp(mode, "confirm") == 0) {
        check_confirm_length();
    } else if (strcmp(mode, "syntax") == 0) {
        check_syntax();
        check_confirm_listings();
    } else {
        fprintf(stderr, "usage: test_asm [roundtrip|fuzz|errors|confirm|syntax]\n");
        return 2;
    }
    if (failures != 0) {
        fprintf(stderr, "asm %s: %d failures\n", mode, failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
