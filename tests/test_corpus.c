// SPDX-License-Identifier: Apache-2.0
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <baremetal/baremetal.h>

#ifndef BM_CORPUS_DIR
#define BM_CORPUS_DIR "tests/corpus"
#endif

#ifndef BM_BINARY
#define BM_BINARY "build/bm"
#endif

// The size limit of tests/corpus, in the units du -sk prints.
#define CORPUS_LIMIT_KB 4096

// The ordered pairs of distinct rows of one type that a cross run compares.
#define CORPUS_CROSS_PAIRS 8274

static int failures;

static void check(int condition, const char *what)
{
    if (!condition) {
        fprintf(stderr, "not ok: %s\n", what);
        failures++;
    }
}

static unsigned char *read_file(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    unsigned char *bytes = NULL;
    long length = -1;
    if (fseek(file, 0, SEEK_END) == 0) {
        length = ftell(file);
    }
    if (length >= 0 && fseek(file, 0, SEEK_SET) == 0) {
        bytes = malloc((size_t)length + 1);
        if (bytes != NULL &&
            fread(bytes, 1, (size_t)length, file) != (size_t)length) {
            free(bytes);
            bytes = NULL;
        }
    }
    fclose(file);
    if (bytes != NULL) {
        bytes[length] = '\0';
        *size = (size_t)length;
    }
    return bytes;
}

static int write_file(const char *path, const void *bytes, size_t size)
{
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        return 0;
    }
    size_t written = fwrite(bytes, 1, size, file);
    return fclose(file) == 0 && written == size;
}

static unsigned char *read_row_file(const char *directory,
                                    const bm_corpus_entry *row,
                                    const char *suffix, size_t *size)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%s%s", directory, row->name, suffix);
    return read_file(path, size);
}

// The text of one row's own entry in index.json, from its opening brace to the
// start of the next entry. NULL when no entry carries the name.
static char *index_entry(const char *index, const char *name, size_t *length)
{
    char anchor[BM_CORPUS_NAME_BYTES + 32];
    snprintf(anchor, sizeof anchor, "\n    {\"name\": \"%s\", ", name);
    const char *start = strstr(index, anchor);
    if (start == NULL) {
        return NULL;
    }
    start++;
    if (strstr(start + 1, anchor) != NULL) {
        return NULL;
    }
    const char *end = strstr(start, "\n    {\"name\": ");
    if (end == NULL) {
        end = strstr(start, "\n  ]");
    }
    if (end == NULL) {
        return NULL;
    }
    *length = (size_t)(end - start);
    char *entry = malloc(*length + 1);
    if (entry != NULL) {
        memcpy(entry, start, *length);
        entry[*length] = '\0';
    }
    return entry;
}

// The number that follows key inside text, or -1 when key is absent.
static long long number_after(const char *text, const char *key)
{
    const char *at = strstr(text, key);
    if (at == NULL) {
        return -1;
    }
    return strtoll(at + strlen(key), NULL, 10);
}

static int has_string_field(const char *entry, const char *key,
                            const char *value)
{
    char field[128];
    snprintf(field, sizeof field, "\"%s\": \"%s\"", key, value);
    return strstr(entry, field) != NULL;
}

static size_t count_occurrences(const char *text, const char *needle)
{
    size_t count = 0;
    for (const char *at = strstr(text, needle); at != NULL;
         at = strstr(at + 1, needle)) {
        count++;
    }
    return count;
}

// Checks one row's own index entry against the row and its stored body. The
// body's digest and size come from the .bin; the offsets must describe a code
// range inside __TEXT,__compute whose first program starts it.
static void check_entry(const bm_corpus_entry *row, const char *entry,
                        const unsigned char *body, size_t body_size)
{
    char what[256];
    char digest[65];
    bm_corpus_sha256(body, body_size, digest);

    char field[128];
    snprintf(field, sizeof field, "\"sha256\": \"%s\"", digest);
    snprintf(what, sizeof what, "%s: its index entry carries the digest of "
                                "%s.bin",
             row->name, row->name);
    check(strstr(entry, field) != NULL, what);

    long long size = number_after(entry, "\"body\": {\"size\": ");
    long long offset = number_after(entry, ", \"offset\": ");
    long long compute_offset = number_after(entry, "\"compute\": {\"offset\": ");
    const char *compute = strstr(entry, "\"compute\": ");
    long long compute_size =
        compute != NULL ? number_after(compute, "\"size\": ") : -1;

    snprintf(what, sizeof what, "%s: body.size %lld is the .bin length %zu",
             row->name, size, body_size);
    check(size == (long long)body_size, what);
    snprintf(what, sizeof what,
             "%s: body.offset %lld and size %lld lie inside compute.size %lld",
             row->name, offset, size, compute_size);
    check(offset > 0 && size > 0 && compute_size > 0 &&
              offset + size <= compute_size,
          what);
    snprintf(what, sizeof what, "%s: compute.offset %lld is past the headers",
             row->name, compute_offset);
    check(compute_offset > 0, what);

    snprintf(what, sizeof what, "%s: the entry names its axis, value and type",
             row->name);
    check(has_string_field(entry, "axis", bm_corpus_axis_name(row->axis)) &&
              has_string_field(entry, "value", row->value) &&
              has_string_field(entry, "type", bm_corpus_type_name(row->type)) &&
              has_string_field(entry, "math_mode", "safe") &&
              has_string_field(entry, "function", BM_CORPUS_FUNCTION),
          what);

    const char *programs = strstr(entry, "\"programs\": [");
    snprintf(what, sizeof what, "%s: the entry lists its programs", row->name);
    check(programs != NULL, what);
    if (programs == NULL) {
        return;
    }
    size_t program_count = count_occurrences(programs, "{\"name\": ");
    snprintf(what, sizeof what,
             "%s: the code holds the constant program and the main program",
             row->name);
    check(program_count == 2 &&
              strstr(programs, "\"_agc.main.constant_program\", \"offset\": 0}") !=
                  NULL &&
              strstr(programs, "{\"name\": \"_agc.main\", \"offset\": ") != NULL,
          what);
    long long main_offset =
        number_after(programs, "{\"name\": \"_agc.main\", \"offset\": ");
    snprintf(what, sizeof what, "%s: _agc.main at %lld lies inside the body",
             row->name, main_offset);
    check(main_offset > 0 && main_offset < size, what);
}

// Along each register series the body the index records grows with every
// doubling of the live values, so the values are not folded or rolled into a
// loop.
static void check_register_growth(const char *index)
{
    static const char *const series[] = {"reg-", "reg-f16-", "reg-i32-"};
    for (size_t s = 0; s < sizeof series / sizeof series[0]; s++) {
        long long previous = 0;
        char previous_name[BM_CORPUS_NAME_BYTES] = "";
        for (unsigned live = 2; live <= 128; live *= 2) {
            char name[BM_CORPUS_NAME_BYTES];
            snprintf(name, sizeof name, "%s%u", series[s], live);
            size_t length = 0;
            char *entry = index_entry(index, name, &length);
            long long size =
                entry != NULL ? number_after(entry, "\"body\": {\"size\": ")
                              : -1;
            free(entry);
            char what[256];
            snprintf(what, sizeof what,
                     "%s: body.size %lld is longer than %s's %lld", name, size,
                     previous_name[0] != '\0' ? previous_name : "nothing",
                     previous);
            check(size > previous, what);
            previous = size;
            snprintf(previous_name, sizeof previous_name, "%s", name);
        }
    }
}

// The tokens of a source, in order, ignoring the whitespace between them.
static size_t tokenize(const char *source, char tokens[][32], size_t limit)
{
    size_t count = 0;
    for (const char *at = source; *at != '\0' && count < limit;) {
        while (*at == ' ' || *at == '\t' || *at == '\n' || *at == '\r') {
            at++;
        }
        if (*at == '\0') {
            break;
        }
        size_t length = 0;
        while (*at != '\0' && *at != ' ' && *at != '\t' && *at != '\n' &&
               *at != '\r') {
            if (length + 1 < 32) {
                tokens[count][length++] = *at;
            }
            at++;
        }
        tokens[count][length] = '\0';
        count++;
    }
    return count;
}

// How many tokens of one source differ from the other, position by position.
static size_t differing_tokens(const char *first, const char *second)
{
    static char left[2048][32];
    static char right[2048][32];
    size_t left_count = tokenize(first, left, 2048);
    size_t right_count = tokenize(second, right, 2048);
    size_t differing = left_count > right_count ? left_count - right_count
                                                : right_count - left_count;
    size_t shared = left_count < right_count ? left_count : right_count;
    for (size_t i = 0; i < shared; i++) {
        differing += strcmp(left[i], right[i]) != 0;
    }
    return differing;
}

// The committed corpus: every row's own index entry against its .bin, every
// .metal against the source the matrix renders, the single-change rule over
// the committed sources, no stray file, and the size limit.
static void check_corpus_directory(void)
{
    size_t count = bm_corpus_count();
    check(count >= 150, "the matrix holds at least 150 rows");

    char path[1024];
    char what[256];
    snprintf(path, sizeof path, "%s/index.json", BM_CORPUS_DIR);
    size_t index_size = 0;
    char *index = (char *)read_file(path, &index_size);
    check(index != NULL, "index.json is readable");
    if (index == NULL) {
        return;
    }
    snprintf(what, sizeof what, "index.json counts %zu kernels", count);
    check(number_after(index, "\"kernels\": ") == (long long)count, what);
    snprintf(what, sizeof what, "index.json holds %zu entries", count);
    check(count_occurrences(index, "\n    {\"name\": ") == count, what);

    size_t base_size = 0;
    const bm_corpus_entry *base = bm_corpus_find("base");
    char *base_source =
        base != NULL ? (char *)read_row_file(BM_CORPUS_DIR, base, ".metal",
                                             &base_size)
                     : NULL;
    check(base_source != NULL, "base.metal is readable");

    static char rendered[BM_CORPUS_SOURCE_BYTES];
    for (size_t i = 0; i < count; i++) {
        const bm_corpus_entry *row = bm_corpus_entry_at(i);
        for (size_t j = 0; j < i; j++) {
            snprintf(what, sizeof what, "%s is the name of one row only",
                     row->name);
            check(strcmp(row->name, bm_corpus_entry_at(j)->name) != 0, what);
        }

        size_t body_size = 0;
        unsigned char *body =
            read_row_file(BM_CORPUS_DIR, row, ".bin", &body_size);
        size_t entry_length = 0;
        char *entry = index_entry(index, row->name, &entry_length);
        snprintf(what, sizeof what, "%s.bin is readable", row->name);
        check(body != NULL, what);
        snprintf(what, sizeof what, "%s has exactly one index entry",
                 row->name);
        check(entry != NULL, what);
        if (body != NULL && entry != NULL) {
            check_entry(row, entry, body, body_size);
        }
        free(body);
        free(entry);

        size_t source_size = 0;
        char *source =
            (char *)read_row_file(BM_CORPUS_DIR, row, ".metal", &source_size);
        snprintf(what, sizeof what, "%s.metal is the source the matrix renders",
                 row->name);
        check(source != NULL &&
                  bm_corpus_source(row, rendered, sizeof rendered) == BM_OK &&
                  strcmp(source, rendered) == 0,
              what);
        snprintf(what, sizeof what, "%s.metal starts with its SPDX line",
                 row->name);
        check(source != NULL &&
                  strncmp(source,
                          "// SPDX-License-Identifier: Apache-2.0\n", 39) == 0,
              what);
        if (source != NULL && base_source != NULL &&
            row->axis != BM_CORPUS_AXIS_SPECIAL) {
            size_t differing = differing_tokens(base_source, source);
            snprintf(what, sizeof what,
                     "%s.metal differs from base.metal in %zu tokens, the row "
                     "changes %u",
                     row->name, differing, (unsigned)row->changes);
            check(differing == row->changes, what);
        }
        free(source);
    }
    free(base_source);
    check_register_growth(index);
    free(index);

    DIR *directory = opendir(BM_CORPUS_DIR);
    check(directory != NULL, "the corpus directory opens");
    if (directory == NULL) {
        return;
    }
    long long blocks = 0;
    struct dirent *item;
    while ((item = readdir(directory)) != NULL) {
        if (item->d_name[0] == '.') {
            continue;
        }
        struct stat info;
        snprintf(path, sizeof path, "%s/%s", BM_CORPUS_DIR, item->d_name);
        if (stat(path, &info) == 0) {
            blocks += info.st_blocks;
        }
        char name[BM_CORPUS_NAME_BYTES + 8];
        snprintf(name, sizeof name, "%s", item->d_name);
        char *dot = strrchr(name, '.');
        int known = strcmp(item->d_name, "index.json") == 0;
        if (!known && dot != NULL &&
            (strcmp(dot, ".bin") == 0 || strcmp(dot, ".metal") == 0)) {
            *dot = '\0';
            known = bm_corpus_find(name) != NULL;
        }
        snprintf(what, sizeof what, "%s belongs to a row or is the index",
                 item->d_name);
        check(known, what);
    }
    closedir(directory);
    long long kilobytes = blocks * 512 / 1024;
    snprintf(what, sizeof what, "tests/corpus takes %lld KB, under %d",
             kilobytes, CORPUS_LIMIT_KB);
    check(kilobytes < CORPUS_LIMIT_KB, what);
    printf("corpus rows=%zu size_kb=%lld\n", count, kilobytes);
}

// Each row compiled with the corpus options gives the body stored for it, at
// the offset its index entry records. That body, read from the .bin rather
// than from the archive, written back with bm_archive_patch reproduces the
// archive byte for byte, and a body with one byte flipped changes exactly that
// byte of the archive.
static void check_extract_roundtrip(void)
{
    char directory[] = "/tmp/bm-corpus-roundtrip-XXXXXX";
    check(mkdtemp(directory) != NULL, "a temporary directory opens");
    char archive_path[1024];
    snprintf(archive_path, sizeof archive_path, "%s/row.archive", directory);

    char path[1024];
    snprintf(path, sizeof path, "%s/index.json", BM_CORPUS_DIR);
    size_t index_size = 0;
    char *index = (char *)read_file(path, &index_size);
    check(index != NULL, "index.json is readable");

    size_t count = bm_corpus_count();
    size_t passed = 0;
    char what[256];
    for (size_t i = 0; i < count && index != NULL; i++) {
        const bm_corpus_entry *row = bm_corpus_entry_at(i);
        char message[512] = "";
        int ok = 1;
        if (bm_corpus_compile(row, archive_path, message, sizeof message) !=
            BM_OK) {
            fprintf(stderr, "%s: %s\n", row->name, message);
            failures++;
            continue;
        }

        size_t stored_size = 0;
        unsigned char *stored =
            read_row_file(BM_CORPUS_DIR, row, ".bin", &stored_size);
        size_t entry_length = 0;
        char *entry = index_entry(index, row->name, &entry_length);
        bm_archive archive;
        if (stored == NULL || entry == NULL ||
            bm_archive_open(archive_path, &archive) != BM_OK) {
            snprintf(what, sizeof what, "%s: the body, entry and archive open",
                     row->name);
            check(0, what);
            free(stored);
            free(entry);
            continue;
        }

        unsigned char *original = malloc(archive.size);
        size_t original_size = archive.size;
        if (original != NULL) {
            memcpy(original, archive.bytes, archive.size);
        }
        bm_archive_section *compute =
            bm_archive_find_section(&archive, "__TEXT", "__compute");
        bm_corpus_code code;
        if (original == NULL || compute == NULL ||
            bm_corpus_code_range(archive.bytes + compute->file_offset,
                                 (size_t)compute->size, &code) != BM_OK) {
            snprintf(what, sizeof what, "%s: the code range reads", row->name);
            check(0, what);
            ok = 0;
        }

        if (ok) {
            const char *recorded = strstr(entry, "\"compute\": ");
            snprintf(what, sizeof what,
                     "%s: the entry records __compute at %llu, %llu bytes",
                     row->name, (unsigned long long)compute->offset,
                     (unsigned long long)compute->size);
            check(recorded != NULL &&
                      number_after(recorded, "{\"offset\": ") ==
                          (long long)compute->offset &&
                      number_after(recorded, "\"size\": ") ==
                          (long long)compute->size,
                  what);

            char programs[512];
            size_t used = (size_t)snprintf(programs, sizeof programs,
                                           "\"programs\": [");
            for (size_t p = 0; p < code.program_count && used < sizeof programs;
                 p++) {
                used += (size_t)snprintf(
                    programs + used, sizeof programs - used,
                    "%s{\"name\": \"%s\", \"offset\": %llu}",
                    p == 0 ? "" : ", ", code.programs[p].name,
                    (unsigned long long)code.programs[p].offset);
            }
            if (used < sizeof programs) {
                snprintf(programs + used, sizeof programs - used, "],");
            }
            snprintf(what, sizeof what, "%s: the entry records %s", row->name,
                     programs);
            check(strstr(entry, programs) != NULL, what);

            snprintf(what, sizeof what,
                     "%s: the extracted code is the stored body at the "
                     "recorded offset",
                     row->name);
            ok = code.size == stored_size &&
                 (long long)code.offset ==
                     number_after(entry, ", \"offset\": ") &&
                 memcmp(archive.bytes + compute->file_offset + code.offset,
                        stored, stored_size) == 0;
            check(ok, what);
        }

        if (ok) {
            unsigned char *copy = malloc(stored_size);
            memcpy(copy, stored, stored_size);
            bm_status status = bm_archive_patch(&archive, "__TEXT", "__compute",
                                                code.offset, copy, stored_size);
            snprintf(what, sizeof what,
                     "%s: the stored body patches back byte for byte",
                     row->name);
            ok = status == BM_OK && archive.size == original_size &&
                 memcmp(archive.bytes, original, original_size) == 0;
            check(ok, what);

            size_t flip = stored_size / 2;
            copy[flip] ^= 0xffu;
            status = bm_archive_patch(&archive, "__TEXT", "__compute",
                                      code.offset, copy, stored_size);
            size_t changed = 0;
            size_t where = 0;
            for (size_t b = 0; b < original_size; b++) {
                if (archive.bytes[b] != original[b]) {
                    changed++;
                    where = b;
                }
            }
            snprintf(what, sizeof what,
                     "%s: a flipped body byte changes that one archive byte",
                     row->name);
            check(status == BM_OK && changed == 1 &&
                      where == compute->file_offset + code.offset + flip,
                  what);
            ok = ok && status == BM_OK && changed == 1;
            free(copy);
        }

        passed += (size_t)ok;
        free(original);
        free(stored);
        free(entry);
        bm_archive_close(&archive);
        remove(archive_path);
    }
    free(index);
    rmdir(directory);
    printf("roundtrip rows=%zu passed=%zu\n", count, passed);
    check(passed == count, "every row patches back byte for byte");
}

// Runs bm with arguments through the shell, keeping its standard error in
// stderr_text, and returns its exit status or -1 when it did not exit.
static int run_bm(const char *arguments, char *stderr_text, size_t size)
{
    char error_path[] = "/tmp/bm-corpus-stderr-XXXXXX";
    int descriptor = mkstemp(error_path);
    if (descriptor < 0) {
        return -1;
    }
    close(descriptor);
    char command[4096];
    snprintf(command, sizeof command, "'%s' %s >/dev/null 2>'%s'", BM_BINARY,
             arguments, error_path);
    int status = system(command);
    size_t length = 0;
    unsigned char *text = read_file(error_path, &length);
    remove(error_path);
    if (stderr_text != NULL && size > 0) {
        snprintf(stderr_text, size, "%s", text != NULL ? (char *)text : "");
    }
    free(text);
    if (status == -1 || !WIFEXITED(status)) {
        return -1;
    }
    return WEXITSTATUS(status);
}

static void expect_run(const char *arguments, int code, const char *needle)
{
    char error[2048];
    int status = run_bm(arguments, error, sizeof error);
    char what[1024];
    snprintf(what, sizeof what, "bm %s exits %d (got %d) and says '%s' (said "
                                "'%s')",
             arguments, code, status, needle != NULL ? needle : "",
             error);
    check(status == code && (needle == NULL || strstr(error, needle) != NULL),
          what);
}

static void remove_tree(const char *path)
{
    DIR *directory = opendir(path);
    if (directory != NULL) {
        struct dirent *item;
        char child[1024];
        while ((item = readdir(directory)) != NULL) {
            if (strcmp(item->d_name, ".") == 0 ||
                strcmp(item->d_name, "..") == 0) {
                continue;
            }
            snprintf(child, sizeof child, "%s/%s", path, item->d_name);
            remove(child);
        }
        closedir(directory);
    }
    rmdir(path);
}

// Every file in one directory is in the other with the same bytes.
static size_t compare_directories(const char *expected, const char *actual)
{
    size_t differences = 0;
    DIR *directory = opendir(expected);
    if (directory == NULL) {
        return 1;
    }
    struct dirent *item;
    char left[1024];
    char right[1024];
    while ((item = readdir(directory)) != NULL) {
        if (item->d_name[0] == '.') {
            continue;
        }
        snprintf(left, sizeof left, "%s/%s", expected, item->d_name);
        snprintf(right, sizeof right, "%s/%s", actual, item->d_name);
        size_t left_size = 0;
        size_t right_size = 0;
        unsigned char *left_bytes = read_file(left, &left_size);
        unsigned char *right_bytes = read_file(right, &right_size);
        if (left_bytes == NULL || right_bytes == NULL ||
            left_size != right_size ||
            memcmp(left_bytes, right_bytes, left_size) != 0) {
            fprintf(stderr, "%s and %s differ or one is missing\n", left,
                    right);
            differences++;
        }
        free(left_bytes);
        free(right_bytes);
    }
    closedir(directory);
    return differences;
}

// The generator writes every file of the committed corpus and nothing else.
static void check_regenerate(void)
{
    char directory[] = "/tmp/bm-corpus-regenerate-XXXXXX";
    check(mkdtemp(directory) != NULL, "a temporary directory opens");
    char output[1024];
    snprintf(output, sizeof output, "%s/corpus", directory);
    char arguments[1100];
    snprintf(arguments, sizeof arguments, "gpu corpus --out '%s'", output);
    expect_run(arguments, 0, NULL);

    size_t missing = compare_directories(BM_CORPUS_DIR, output);
    size_t extra = compare_directories(output, BM_CORPUS_DIR);
    char what[256];
    snprintf(what, sizeof what,
             "the generated corpus equals the committed one (%zu committed "
             "files differ, %zu generated files differ)",
             missing, extra);
    check(missing == 0 && extra == 0, what);
    remove_tree(output);
    rmdir(directory);
}

static int copy_corpus(const char *target)
{
    DIR *directory = opendir(BM_CORPUS_DIR);
    if (directory == NULL || mkdir(target, 0777) != 0) {
        if (directory != NULL) {
            closedir(directory);
        }
        return 0;
    }
    struct dirent *item;
    char from[1024];
    char to[1024];
    int ok = 1;
    while ((item = readdir(directory)) != NULL) {
        if (item->d_name[0] == '.') {
            continue;
        }
        snprintf(from, sizeof from, "%s/%s", BM_CORPUS_DIR, item->d_name);
        snprintf(to, sizeof to, "%s/%s", target, item->d_name);
        size_t size = 0;
        unsigned char *bytes = read_file(from, &size);
        ok = ok && bytes != NULL && write_file(to, bytes, size);
        free(bytes);
    }
    closedir(directory);
    return ok;
}

// XORs one byte of file in copy, so the file no longer matches what a
// generation writes.
static void damage(const char *copy, const char *file, size_t offset)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", copy, file);
    size_t size = 0;
    unsigned char *bytes = read_file(path, &size);
    char what[256];
    snprintf(what, sizeof what, "%s holds offset %zu and is damaged", file,
             offset);
    int ok = bytes != NULL && offset < size;
    if (ok) {
        bytes[offset] ^= 0x5au;
        ok = write_file(path, bytes, size);
    }
    check(ok, what);
    free(bytes);
}

// --check reads every row, every source and the index, and goes on past the
// first difference: one run over a copy with the last row's body, one source
// and one index field damaged and one body missing names all four.
static void check_check_fails(void)
{
    char directory[] = "/tmp/bm-corpus-damage-XXXXXX";
    check(mkdtemp(directory) != NULL, "a temporary directory opens");
    char copy[1024];
    snprintf(copy, sizeof copy, "%s/corpus", directory);
    check(copy_corpus(copy), "the corpus copies");

    size_t count = bm_corpus_count();
    const bm_corpus_entry *last = bm_corpus_entry_at(count - 1);
    const bm_corpus_entry *middle = bm_corpus_entry_at(count / 2);
    const bm_corpus_entry *third = bm_corpus_entry_at(count / 3);
    char file[BM_CORPUS_NAME_BYTES + 16];
    char path[1024];

    snprintf(path, sizeof path, "%s/index.json", copy);
    size_t size = 0;
    char *index = (char *)read_file(path, &size);
    const char *anchor = "\"compute\": {\"offset\": ";
    size_t entry_length = 0;
    char *entry =
        index != NULL ? index_entry(index, middle->name, &entry_length) : NULL;
    const char *field = entry != NULL ? strstr(entry, anchor) : NULL;
    check(field != NULL, "the middle row's entry has a compute offset");
    if (field != NULL) {
        damage(copy, "index.json",
               (size_t)(strstr(index, entry) - index) +
                   (size_t)(field - entry) + strlen(anchor));
    }
    free(entry);
    free(index);

    snprintf(file, sizeof file, "%s.bin", last->name);
    damage(copy, file, 4);
    snprintf(file, sizeof file, "%s.metal", middle->name);
    damage(copy, file, 200);
    snprintf(path, sizeof path, "%s/%s.bin", copy, third->name);
    check(remove(path) == 0, "one body is removed");

    char arguments[1100];
    snprintf(arguments, sizeof arguments, "gpu corpus --check --dir '%s'", copy);
    char error[8192];
    int status = run_bm(arguments, error, sizeof error);
    char what[9000];
    snprintf(what, sizeof what, "--check over the damaged copy exits 1 (got %d)",
             status);
    check(status == 1, what);

    char needles[4][256];
    snprintf(needles[0], sizeof needles[0], "%s: body differs at offset 4:",
             last->name);
    snprintf(needles[1], sizeof needles[1],
             "%s: source differs at offset 200:", middle->name);
    snprintf(needles[2], sizeof needles[2], "index.json differs at line");
    snprintf(needles[3], sizeof needles[3], "%s: cannot read", third->name);
    for (size_t i = 0; i < 4; i++) {
        snprintf(what, sizeof what, "--check names '%s' (said '%s')",
                 needles[i], error);
        check(strstr(error, needles[i]) != NULL, what);
    }

    remove_tree(copy);
    rmdir(directory);
}

// The first pair of float rows whose bodies have the same length and whose
// functions differ, so one can run in the other's place.
static int transplant_pair(const bm_corpus_entry **first,
                           const bm_corpus_entry **second)
{
    static const char *const candidates[] = {
        "op-fadd-f32", "op-fsub-f32", "op-fmul-f32", "op-fmin-f32",
        "op-fmax-f32", "op-ffma-f32", "op-fneg-f32", "op-fabs-f32"};
    size_t count = sizeof candidates / sizeof candidates[0];
    for (size_t i = 0; i < count; i++) {
        for (size_t j = i + 1; j < count; j++) {
            const bm_corpus_entry *left = bm_corpus_find(candidates[i]);
            const bm_corpus_entry *right = bm_corpus_find(candidates[j]);
            size_t left_size = 0;
            size_t right_size = 0;
            unsigned char *left_body =
                read_row_file(BM_CORPUS_DIR, left, ".bin", &left_size);
            unsigned char *right_body =
                read_row_file(BM_CORPUS_DIR, right, ".bin", &right_size);
            free(left_body);
            free(right_body);
            if (left_body != NULL && right_body != NULL &&
                left_size == right_size) {
                *first = left;
                *second = right;
                return 1;
            }
        }
    }
    return 0;
}

// The run path: a pipeline missing from the archive is an error rather than a
// compile from source, a patched body runs as patched, a reference is the one
// named, and every refused argument exits 2 with the reason.
static void check_run(void)
{
    char directory[] = "/tmp/bm-corpus-run-XXXXXX";
    check(mkdtemp(directory) != NULL, "a temporary directory opens");
    char archive_path[1024];
    snprintf(archive_path, sizeof archive_path, "%s/row.archive", directory);

    char message[512] = "";
    const bm_corpus_entry *add = bm_corpus_find("op-fadd-f32");
    const bm_corpus_entry *mul = bm_corpus_find("op-fmul-f32");
    check(bm_corpus_compile(add, archive_path, message, sizeof message) ==
              BM_OK,
          "op-fadd-f32 compiles into an archive");
    bm_corpus_output output;
    bm_corpus_result result;
    bm_status status =
        bm_corpus_execute(add, archive_path, 4096, &output, message,
                          sizeof message);
    check(status == BM_OK, "op-fadd-f32 runs from its own archive");
    if (status == BM_OK) {
        check(bm_corpus_compare(add, &output, 0, 0.0f, &result, message,
                                sizeof message) == BM_OK &&
                  result.mismatches == 0,
              "op-fadd-f32 from its archive matches its reference");
        check(bm_corpus_compare(bm_corpus_find("op-fadd-i32"), &output, 0,
                                0.0f, &result, message,
                                sizeof message) == BM_ERR_ARG &&
                  strcmp(message, "the reference op-fadd-i32 stores i32, the "
                                  "output holds f32") == 0,
              "an i32 reference refuses an f32 output of the same size");
        bm_corpus_output_free(&output);
    }
    status = bm_corpus_execute(mul, archive_path, 4096, &output, message,
                               sizeof message);
    check(status == BM_ERR_METAL,
          "op-fmul-f32 asked of an archive holding op-fadd-f32 is a miss, not "
          "a compile from source");
    if (status == BM_OK) {
        bm_corpus_output_free(&output);
    }
    remove(archive_path);

    const bm_corpus_entry *first = NULL;
    const bm_corpus_entry *second = NULL;
    check(transplant_pair(&first, &second),
          "two float operations have bodies of one length");
    char arguments[2048];
    if (first != NULL) {
        snprintf(arguments, sizeof arguments,
                 "gpu run-corpus %s --body '%s/%s.bin' --ref %s", first->name,
                 BM_CORPUS_DIR, second->name, second->name);
        expect_run(arguments, 0, NULL);
        snprintf(arguments, sizeof arguments,
                 "gpu run-corpus %s --body '%s/%s.bin'", first->name,
                 BM_CORPUS_DIR, second->name);
        expect_run(arguments, 1, "first mismatch at");
        snprintf(arguments, sizeof arguments, "gpu run-corpus %s --ref %s",
                 first->name, second->name);
        expect_run(arguments, 1, "first mismatch at");
    }

    snprintf(arguments, sizeof arguments,
             "gpu run-corpus const-f32-1p5 --body '%s/const-f32-2p5.bin' "
             "--const 2.5",
             BM_CORPUS_DIR);
    expect_run(arguments, 0, NULL);
    snprintf(arguments, sizeof arguments,
             "gpu run-corpus const-f32-1p5 --body '%s/const-f32-2p5.bin'",
             BM_CORPUS_DIR);
    expect_run(arguments, 1, "first mismatch at");

    expect_run("gpu run-corpus nosuch-row", 2, "no row by that name");
    expect_run("gpu run-corpus op-fadd-f32 --ref nosuch-row", 2,
               "no reference row by that name");
    expect_run("gpu run-corpus op-fadd-f16 --ref op-fadd-f32", 2,
               "op-fadd-f16 stores f16 and the reference op-fadd-f32 stores "
               "f32");
    expect_run("gpu run-corpus op-fadd-u32 --ref op-fadd-i32", 2,
               "op-fadd-u32 stores u32 and the reference op-fadd-i32 stores "
               "i32");
    expect_run("gpu run-corpus op-fneg-f32 --const 2", 2,
               "does not read a literal");
    expect_run("gpu run-corpus saxpy-f32 --const 2", 2,
               "does not read a literal");
    expect_run("gpu run-corpus --all --const 2", 2, "--all runs every row");

    size_t body_size = 0;
    unsigned char *body =
        read_row_file(BM_CORPUS_DIR, add, ".bin", &body_size);
    char short_path[1024];
    snprintf(short_path, sizeof short_path, "%s/short.bin", directory);
    check(body != NULL && write_file(short_path, body, 4),
          "a four-byte body writes");
    char needle[128];
    snprintf(needle, sizeof needle, "the body is 4 bytes, the row's code is %zu",
             body_size);
    snprintf(arguments, sizeof arguments,
             "gpu run-corpus op-fadd-f32 --body '%s'", short_path);
    expect_run(arguments, 2, needle);
    free(body);
    remove(short_path);
    rmdir(directory);
}

// The index of the row with this name, or bm_corpus_count() when none has it.
static size_t row_index(const char *name)
{
    for (size_t i = 0; i < bm_corpus_count(); i++) {
        if (strcmp(bm_corpus_entry_at(i)->name, name) == 0) {
            return i;
        }
    }
    return bm_corpus_count();
}

// Runs bm_corpus_cross over outputs and returns what it reported, or NULL.
static char *cross_report(const bm_corpus_output *outputs,
                          bm_corpus_cross_result *result)
{
    char *report = NULL;
    size_t size = 0;
    char message[512] = "";
    FILE *memory = open_memstream(&report, &size);
    if (memory == NULL) {
        return NULL;
    }
    bm_status status =
        bm_corpus_cross(outputs, memory, result, message, sizeof message);
    fclose(memory);
    if (status != BM_OK) {
        fprintf(stderr, "cross: %s\n", message);
        free(report);
        return NULL;
    }
    return report;
}

// The cross comparison over every row's real output finds every documented
// pair equal and nothing else; with the outputs of op-fadd-f32 and
// op-fsub-f32 exchanged, each row agrees with the other's reference and not
// its own, and the comparison names both.
static void check_cross(void)
{
    size_t count = bm_corpus_count();
    size_t expected_pairs = 0;
    for (size_t i = 0; i < count; i++) {
        for (size_t j = 0; j < count; j++) {
            expected_pairs += i != j && bm_corpus_entry_at(i)->type ==
                                            bm_corpus_entry_at(j)->type;
        }
    }
    char what[1024];
    snprintf(what, sizeof what, "the matrix has %d ordered same-type pairs "
                                "(counted %zu)",
             CORPUS_CROSS_PAIRS, expected_pairs);
    check(expected_pairs == CORPUS_CROSS_PAIRS, what);

    bm_corpus_output *outputs = calloc(count, sizeof *outputs);
    check(outputs != NULL, "the outputs allocate");
    if (outputs == NULL) {
        return;
    }
    size_t dispatched = 0;
    for (; dispatched < count; dispatched++) {
        char message[512] = "";
        const bm_corpus_entry *row = bm_corpus_entry_at(dispatched);
        if (bm_corpus_dispatch(row->name, NULL, 4096, &outputs[dispatched],
                               message, sizeof message) != BM_OK) {
            snprintf(what, sizeof what, "%s dispatches: %s", row->name,
                     message);
            check(0, what);
            break;
        }
    }

    if (dispatched == count) {
        bm_corpus_cross_result result;
        char *report = cross_report(outputs, &result);
        snprintf(what, sizeof what,
                 "the real outputs give pairs=%d mismatched=%d equal=50 "
                 "unexpected=0 (got pairs=%zu mismatched=%zu equal=%zu "
                 "unexpected=%zu: %s)",
                 CORPUS_CROSS_PAIRS, CORPUS_CROSS_PAIRS - 50,
                 report != NULL ? result.pairs : 0,
                 report != NULL ? result.mismatched : 0,
                 report != NULL ? result.equal : 0,
                 report != NULL ? result.unexpected : 0,
                 report != NULL ? report : "no report");
        check(report != NULL && result.pairs == expected_pairs &&
                  result.equal == 50 && result.unexpected == 0 &&
                  result.mismatched == result.pairs - result.equal &&
                  report[0] == '\0',
              what);
        free(report);

        size_t add = row_index("op-fadd-f32");
        size_t sub = row_index("op-fsub-f32");
        check(add < count && sub < count, "op-fadd-f32 and op-fsub-f32 exist");
        if (add < count && sub < count) {
            bm_corpus_output exchanged = outputs[add];
            outputs[add] = outputs[sub];
            outputs[sub] = exchanged;
            report = cross_report(outputs, &result);
            static const char *const needles[] = {
                "op-fadd-f32 matches the reference of op-fsub-f32 at every "
                "element\n",
                "op-fsub-f32 matches the reference of op-fadd-f32 at every "
                "element\n",
                "op-fadd-f32 computes the same function as op-fadd-f32 but "
                "differs",
                "op-fsub-f32 computes the same function as op-fsub-f32 but "
                "differs"};
            for (size_t n = 0; n < sizeof needles / sizeof needles[0]; n++) {
                snprintf(what, sizeof what,
                         "the exchanged outputs report '%s' (reported '%s')",
                         needles[n], report != NULL ? report : "nothing");
                check(report != NULL && strstr(report, needles[n]) != NULL,
                      what);
            }
            snprintf(what, sizeof what,
                     "the exchanged outputs count as unexpected (got %zu)",
                     report != NULL ? result.unexpected : 0);
            check(report != NULL && result.unexpected >= 4, what);
            free(report);
        }
    }

    for (size_t i = 0; i < count; i++) {
        bm_corpus_output_free(&outputs[i]);
    }
    free(outputs);
}

int main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "files";
    if (strcmp(mode, "files") == 0) {
        check_corpus_directory();
    } else if (strcmp(mode, "roundtrip") == 0) {
        check_extract_roundtrip();
    } else if (strcmp(mode, "regenerate") == 0) {
        check_regenerate();
    } else if (strcmp(mode, "check-fail") == 0) {
        check_check_fails();
    } else if (strcmp(mode, "run") == 0) {
        check_run();
    } else if (strcmp(mode, "cross") == 0) {
        check_cross();
    } else {
        fprintf(stderr, "usage: test_corpus [files | roundtrip | regenerate | "
                        "check-fail | run | cross]\n");
        return 2;
    }

    if (failures != 0) {
        fprintf(stderr, "%d checks failed\n", failures);
        return EXIT_FAILURE;
    }
    printf("ok\n");
    return EXIT_SUCCESS;
}
