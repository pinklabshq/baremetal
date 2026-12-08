// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

// A patch carries the bytes a caller types on a command line, so it stays
// small; changing a section's length is a rewrite of the slice, not a patch.
#define MAX_PATCH_BYTES 4096
#define MAX_SECTION_NAME 32

#define BM_JSON(expr)                                                          \
    do {                                                                       \
        if ((expr) < 0) {                                                      \
            return BM_ERR_WRITE;                                               \
        }                                                                      \
    } while (0)

// The one line the command table in main.c and the usage text below both print,
// so the two cannot drift.
const char cmd_archive_summary[] =
    "build, inspect and patch Metal binary archives";

static void archive_usage(FILE *out)
{
    fprintf(out,
            "usage: bm archive <subcommand> [options]\n\n"
            "subcommands:\n"
            "  build  compile Metal source into a serialized archive\n"
            "  dump   print the slices, sections and notes of an archive as "
            "JSON\n"
            "  patch  replace bytes inside one section of an archive\n\n"
            "%s\n",
            cmd_archive_summary);
}

static void build_usage(FILE *out)
{
    fprintf(out,
            "usage: bm archive build <kernel.metal> --function <name> -o "
            "<out>\n\n"
            "Compiles the source at runtime and serializes the compute "
            "pipeline\nfor the named function into a new Metal binary "
            "archive.\n");
}

static void dump_usage(FILE *out)
{
    fprintf(out,
            "usage: bm archive dump <archive>\n\n"
            "Prints the GPU slice as JSON. Section and note offsets count "
            "from the\nstart of the slice, the way otool prints them, and "
            "file_offset counts\nfrom the start of the file.\n");
}

static void patch_usage(FILE *out)
{
    fprintf(out,
            "usage: bm archive patch <archive> -o <out> --section "
            "<segment>,<section> --offset <n> --bytes <hex>\n\n"
            "Replaces bytes at an offset inside the named section and writes "
            "the\nresult. The patch may not run past the end of the section: "
            "changing a\nsection's length is a rewrite, not a patch. --offset "
            "takes decimal digits\nor a 0x-prefixed hexadecimal number, with no "
            "leading zero and no sign,\nand --bytes takes an even count of "
            "hexadecimal digits.\n");
}

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

static int is_option(const char *arg)
{
    return arg[0] == '-' && arg[1] != '\0';
}

// The number of bytes in the well formed UTF-8 sequence that starts at at,
// given that many left to read, or 0 when the bytes there are not one. Only
// sequences of two bytes or more reach here; the caller takes the one-byte
// range itself. A name field copied out of a file holds whatever bytes the file
// put there, and JSON is only readable when it is valid UTF-8, so anything that
// does not decode is replaced rather than written through.
static size_t utf8_sequence(const unsigned char *at, size_t remaining)
{
    size_t length = 0;
    unsigned char first_low = 0x80;
    unsigned char first_high = 0xbf;

    if (at[0] >= 0xc2 && at[0] <= 0xdf) {
        length = 2;
    } else if (at[0] >= 0xe0 && at[0] <= 0xef) {
        length = 3;
        if (at[0] == 0xe0) {
            first_low = 0xa0;
        } else if (at[0] == 0xed) {
            first_high = 0x9f;
        }
    } else if (at[0] >= 0xf0 && at[0] <= 0xf4) {
        length = 4;
        if (at[0] == 0xf0) {
            first_low = 0x90;
        } else if (at[0] == 0xf4) {
            first_high = 0x8f;
        }
    } else {
        return 0;
    }

    if (length > remaining) {
        return 0;
    }
    for (size_t i = 1; i < length; i++) {
        unsigned char byte = at[i];
        unsigned char low = i == 1 ? first_low : 0x80;
        unsigned char high = i == 1 ? first_high : 0xbf;
        if (byte < low || byte > high) {
            return 0;
        }
    }
    return length;
}

static void write_json_string(FILE *out, const char *text)
{
    fputc('"', out);
    size_t remaining = strlen(text);
    for (const unsigned char *at = (const unsigned char *)text; *at != '\0';) {
        if (*at < 0x80) {
            switch (*at) {
            case '"':
                fputs("\\\"", out);
                break;
            case '\\':
                fputs("\\\\", out);
                break;
            case '\b':
                fputs("\\b", out);
                break;
            case '\f':
                fputs("\\f", out);
                break;
            case '\n':
                fputs("\\n", out);
                break;
            case '\r':
                fputs("\\r", out);
                break;
            case '\t':
                fputs("\\t", out);
                break;
            default:
                if (*at < 0x20) {
                    fprintf(out, "\\u%04x", *at);
                } else {
                    fputc(*at, out);
                }
                break;
            }
            at++;
            remaining--;
            continue;
        }

        size_t length = utf8_sequence(at, remaining);
        if (length == 0) {
            fputs("\\ufffd", out);
            at++;
            remaining--;
            continue;
        }
        fwrite(at, 1, length, out);
        at += length;
        remaining -= length;
    }
    fputc('"', out);
}

static bm_status write_json(FILE *out, const char *path,
                            const bm_archive *archive)
{
    BM_JSON(fputs("{\n  \"path\": ", out));
    write_json_string(out, path);
    BM_JSON(fprintf(out, ",\n  \"size\": %zu,\n", archive->size));
    BM_JSON(fprintf(out, "  \"magic\": \"0x%x\",\n", archive->magic));
    BM_JSON(fprintf(out, "  \"gpu_slice\": %d,\n", archive->gpu_slice));

    BM_JSON(fputs("  \"slices\": [", out));
    for (uint32_t i = 0; i < archive->slice_count; i++) {
        const bm_archive_slice *slice = &archive->slices[i];
        BM_JSON(fprintf(out,
                        "%s\n    {\n"
                        "      \"cputype\": \"0x%x\",\n"
                        "      \"cpusubtype\": \"0x%x\",\n"
                        "      \"align\": %u,\n"
                        "      \"offset\": \"0x%llx\",\n"
                        "      \"size\": \"0x%llx\",\n"
                        "      \"gpu\": %s\n"
                        "    }",
                        i == 0 ? "" : ",", slice->cputype, slice->cpusubtype,
                        slice->align, (unsigned long long)slice->offset,
                        (unsigned long long)slice->size,
                        archive->gpu_slice == (int)i ? "true" : "false"));
    }
    BM_JSON(fputs("\n  ],\n", out));

    BM_JSON(fprintf(out,
                    "  \"header\": {\n"
                    "    \"filetype\": %u,\n"
                    "    \"command_count\": %u,\n"
                    "    \"commands_size\": \"0x%x\",\n"
                    "    \"flags\": \"0x%x\",\n"
                    "    \"file_offset\": \"0x%llx\",\n"
                    "    \"commands_offset\": \"0x%llx\"\n"
                    "  },\n",
                    archive->header.filetype, archive->header.command_count,
                    archive->header.commands_size, archive->header.flags,
                    (unsigned long long)archive->header.file_offset,
                    (unsigned long long)archive->header.commands_offset));

    if (archive->segment_count == 0) {
        BM_JSON(fputs("  \"segments\": [],\n", out));
    } else {
        BM_JSON(fputs("  \"segments\": [", out));
        for (uint32_t i = 0; i < archive->segment_count; i++) {
            const bm_archive_segment *segment = &archive->segments[i];
            BM_JSON(fputs(i == 0 ? "\n    {\n" : ",\n    {\n", out));
            BM_JSON(fputs("      \"name\": ", out));
            write_json_string(out, segment->name);
            BM_JSON(fprintf(out,
                            ",\n"
                            "      \"vmaddr\": \"0x%llx\",\n"
                            "      \"vmsize\": \"0x%llx\",\n"
                            "      \"offset\": \"0x%llx\",\n"
                            "      \"size\": \"0x%llx\",\n"
                            "      \"section_count\": %u,\n"
                            "      \"maxprot\": \"0x%x\",\n"
                            "      \"initprot\": \"0x%x\",\n"
                            "      \"flags\": \"0x%x\",\n"
                            "      \"command_offset\": \"0x%llx\"\n"
                            "    }",
                            (unsigned long long)segment->vmaddr,
                            (unsigned long long)segment->vmsize,
                            (unsigned long long)segment->offset,
                            (unsigned long long)segment->size,
                            segment->section_count, segment->maxprot,
                            segment->initprot, segment->flags,
                            (unsigned long long)segment->command_offset));
        }
        BM_JSON(fputs("\n  ],\n", out));
    }

    if (archive->section_count == 0) {
        BM_JSON(fputs("  \"sections\": [],\n", out));
    } else {
        BM_JSON(fputs("  \"sections\": [", out));
        for (uint32_t i = 0; i < archive->section_count; i++) {
            const bm_archive_section *section = &archive->sections[i];
            BM_JSON(fputs(i == 0 ? "\n    {\n" : ",\n    {\n", out));
            BM_JSON(fputs("      \"segment\": ", out));
            write_json_string(out, section->segment);
            BM_JSON(fputs(",\n      \"name\": ", out));
            write_json_string(out, section->name);
            BM_JSON(fprintf(out,
                            ",\n"
                            "      \"address\": \"0x%llx\",\n"
                            "      \"offset\": \"0x%llx\",\n"
                            "      \"file_offset\": \"0x%llx\",\n"
                            "      \"size\": \"0x%llx\",\n"
                            "      \"align\": %u,\n"
                            "      \"flags\": \"0x%x\",\n"
                            "      \"reloff\": \"0x%x\",\n"
                            "      \"nreloc\": %u,\n"
                            "      \"reserved\": [\"0x%x\", \"0x%x\", \"0x%x\"],\n"
                            "      \"segment_index\": %u,\n"
                            "      \"header_offset\": \"0x%llx\"\n"
                            "    }",
                            (unsigned long long)section->address,
                            (unsigned long long)section->offset,
                            (unsigned long long)section->file_offset,
                            (unsigned long long)section->size, section->align,
                            section->flags, section->reloff, section->nreloc,
                            section->reserved1, section->reserved2,
                            section->reserved3, section->segment_index,
                            (unsigned long long)section->header_offset));
        }
        BM_JSON(fputs("\n  ],\n", out));
    }

    if (archive->note_count == 0) {
        BM_JSON(fputs("  \"notes\": [],\n", out));
    } else {
        BM_JSON(fputs("  \"notes\": [", out));
        for (uint32_t i = 0; i < archive->note_count; i++) {
            const bm_archive_note *note = &archive->notes[i];
            BM_JSON(fputs(i == 0 ? "\n    {\n" : ",\n    {\n", out));
            BM_JSON(fputs("      \"owner\": ", out));
            write_json_string(out, note->owner);
            BM_JSON(fprintf(out,
                            ",\n"
                            "      \"offset\": \"0x%llx\",\n"
                            "      \"file_offset\": \"0x%llx\",\n"
                            "      \"size\": \"0x%llx\",\n"
                            "      \"command_offset\": \"0x%llx\"\n"
                            "    }",
                            (unsigned long long)note->offset,
                            (unsigned long long)note->file_offset,
                            (unsigned long long)note->size,
                            (unsigned long long)note->command_offset));
        }
        BM_JSON(fputs("\n  ],\n", out));
    }

    if (!archive->symtab.present) {
        BM_JSON(fputs("  \"symtab\": null\n", out));
    } else {
        BM_JSON(fprintf(out,
                        "  \"symtab\": {\n"
                        "    \"offset\": \"0x%x\",\n"
                        "    \"symbol_count\": %u,\n"
                        "    \"string_offset\": \"0x%x\",\n"
                        "    \"string_size\": %u,\n"
                        "    \"command_offset\": \"0x%llx\"\n"
                        "  }\n",
                        archive->symtab.offset, archive->symtab.symbol_count,
                        archive->symtab.string_offset,
                        archive->symtab.string_size,
                        (unsigned long long)archive->symtab.command_offset));
    }

    BM_JSON(fputs("}\n", out));
    return BM_OK;
}

static int report_write_error(void)
{
    int error = errno;
    fprintf(stderr, "bm: write error: %s\n", strerror(error));
    return EXIT_FAILURE;
}

static int open_gpu_archive(const char *path, bm_archive *archive)
{
    bm_status status = bm_archive_open(path, archive);
    if (status != BM_OK) {
        // A read reports the error number of the call that failed, which is
        // what tells a missing path from a directory from a permission.
        int error = errno;
        if (status == BM_ERR_READ) {
            fprintf(stderr, "bm: archive: %s: no GPU slice: %s: %s\n", path,
                    bm_status_str(status), strerror(error));
        } else {
            fprintf(stderr, "bm: archive: %s: no GPU slice: %s\n", path,
                    bm_status_str(status));
        }
        return EXIT_FAILURE;
    }
    if (archive->gpu_slice < 0) {
        fprintf(stderr, "bm: archive: %s: no GPU slice: no slice has cputype "
                        "0x%x\n",
                path, BM_ARCHIVE_GPU_CPUTYPE);
        bm_archive_close(archive);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

static int finish_dump(FILE *out)
{
    if (fflush(out) != 0 || ferror(out)) {
        return report_write_error();
    }
    return EXIT_SUCCESS;
}

static int run_dump(int argc, char **argv)
{
    const char *path = NULL;

    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            dump_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (is_option(argv[i])) {
            fprintf(stderr, "bm: archive: dump: unknown option '%s'\n",
                    argv[i]);
            dump_usage(stderr);
            return 2;
        }
        if (path != NULL) {
            fprintf(stderr, "bm: archive: dump: unexpected argument '%s'\n",
                    argv[i]);
            dump_usage(stderr);
            return 2;
        }
        path = argv[i];
    }

    if (path == NULL) {
        dump_usage(stderr);
        return 2;
    }

    bm_archive archive;
    if (open_gpu_archive(path, &archive) != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }

    bm_status status = write_json(stdout, path, &archive);
    bm_archive_close(&archive);

    if (status == BM_ERR_WRITE) {
        return report_write_error();
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: archive: dump: %s: %s\n", path,
                bm_status_str(status));
        return EXIT_FAILURE;
    }

    return finish_dump(stdout);
}

static int run_build(int argc, char **argv)
{
    const char *path = NULL;
    const char *function = NULL;
    const char *out_path = NULL;

    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            build_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "--function") == 0) {
            if (i + 1 == argc) {
                fprintf(stderr, "bm: archive: build: --function needs a name\n");
                build_usage(stderr);
                return 2;
            }
            function = argv[++i];
        } else if (strcmp(argv[i], "-o") == 0 ||
                   strcmp(argv[i], "--output") == 0) {
            if (i + 1 == argc) {
                fprintf(stderr, "bm: archive: build: %s needs a path\n",
                        argv[i]);
                build_usage(stderr);
                return 2;
            }
            out_path = argv[++i];
        } else if (is_option(argv[i])) {
            fprintf(stderr, "bm: archive: build: unknown option '%s'\n",
                    argv[i]);
            build_usage(stderr);
            return 2;
        } else if (path == NULL) {
            path = argv[i];
        } else {
            fprintf(stderr, "bm: archive: build: unexpected argument '%s'\n",
                    argv[i]);
            build_usage(stderr);
            return 2;
        }
    }

    if (path == NULL || function == NULL || out_path == NULL) {
        build_usage(stderr);
        return 2;
    }

    char message[256];
    char reported[256];
    bm_status status =
        bm_archive_compile(path, function, out_path, message, sizeof message);
    if (status != BM_OK) {
        snprintf(reported, sizeof reported, "%s",
                 message[0] != '\0' ? message : bm_status_str(status));
        fprintf(stderr, "bm: archive: build: %s: %s\n", path, reported);
        return status == BM_ERR_ARG ? 2 : EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

static int hex_digit(char digit)
{
    if (digit >= '0' && digit <= '9') {
        return digit - '0';
    }
    if (digit >= 'a' && digit <= 'f') {
        return digit - 'a' + 10;
    }
    if (digit >= 'A' && digit <= 'F') {
        return digit - 'A' + 10;
    }
    return -1;
}

// Reads an even run of hexadecimal digits, with or without a 0x prefix, into
// bytes. Returns the byte count, or 0 when the text is not one whole number
// that fits.
static size_t parse_bytes(const char *text, unsigned char *bytes,
                          size_t capacity)
{
    if (text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        text += 2;
    }

    size_t digits = strlen(text);
    if (digits == 0 || digits % 2 != 0 || digits / 2 > capacity) {
        return 0;
    }

    for (size_t i = 0; i < digits / 2; i++) {
        int high = hex_digit(text[i * 2]);
        int low = hex_digit(text[i * 2 + 1]);
        if (high < 0 || low < 0) {
            return 0;
        }
        bytes[i] = (unsigned char)(high << 4 | low);
    }
    return digits / 2;
}

static int split_section(const char *text, char *segment, char *section)
{
    const char *comma = strchr(text, ',');
    if (comma == NULL || comma == text || comma[1] == '\0') {
        return 0;
    }

    size_t segment_length = (size_t)(comma - text);
    size_t section_length = strlen(comma + 1);
    if (segment_length >= MAX_SECTION_NAME || section_length >= MAX_SECTION_NAME) {
        return 0;
    }

    memcpy(segment, text, segment_length);
    segment[segment_length] = '\0';
    memcpy(section, comma + 1, section_length);
    section[section_length] = '\0';
    return 1;
}

// Reads a decimal number or a 0x-prefixed hexadecimal one, and nothing else.
// A leading zero is a typo rather than octal, a sign is not part of either
// form, and a value that does not fit in 64 bits is out of range, so each of
// those is refused instead of being guessed at.
static int parse_offset(const char *text, uint64_t *value)
{
    uint64_t base = 10;
    if (text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        base = 16;
        text += 2;
    } else if (text[0] == '0' && text[1] != '\0') {
        return 0;
    }
    if (*text == '\0') {
        return 0;
    }

    uint64_t total = 0;
    for (const char *at = text; *at != '\0'; at++) {
        int digit = -1;
        if (base == 16) {
            digit = hex_digit(*at);
        } else if (*at >= '0' && *at <= '9') {
            digit = *at - '0';
        }
        if (digit < 0) {
            return 0;
        }
        if (total > (UINT64_MAX - (uint64_t)digit) / base) {
            return 0;
        }
        total = total * base + (uint64_t)digit;
    }
    *value = total;
    return 1;
}

static int run_patch(int argc, char **argv)
{
    const char *path = NULL;
    const char *out_path = NULL;
    const char *section_text = NULL;
    const char *offset_text = NULL;
    const char *bytes_text = NULL;

    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            patch_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) {
            if (i + 1 == argc) {
                fprintf(stderr, "bm: archive: patch: %s needs a path\n",
                        argv[i]);
                patch_usage(stderr);
                return 2;
            }
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--section") == 0) {
            if (i + 1 == argc) {
                fprintf(stderr,
                        "bm: archive: patch: --section needs <segment>,"
                        "<section>\n");
                patch_usage(stderr);
                return 2;
            }
            section_text = argv[++i];
        } else if (strcmp(argv[i], "--offset") == 0) {
            if (i + 1 == argc) {
                fprintf(stderr, "bm: archive: patch: --offset needs a number\n");
                patch_usage(stderr);
                return 2;
            }
            offset_text = argv[++i];
        } else if (strcmp(argv[i], "--bytes") == 0) {
            if (i + 1 == argc) {
                fprintf(stderr, "bm: archive: patch: --bytes needs digits\n");
                patch_usage(stderr);
                return 2;
            }
            bytes_text = argv[++i];
        } else if (is_option(argv[i])) {
            fprintf(stderr, "bm: archive: patch: unknown option '%s'\n",
                    argv[i]);
            patch_usage(stderr);
            return 2;
        } else if (path == NULL) {
            path = argv[i];
        } else {
            fprintf(stderr, "bm: archive: patch: unexpected argument '%s'\n",
                    argv[i]);
            patch_usage(stderr);
            return 2;
        }
    }

    if (path == NULL || out_path == NULL || section_text == NULL ||
        offset_text == NULL || bytes_text == NULL) {
        patch_usage(stderr);
        return 2;
    }

    char segment[MAX_SECTION_NAME];
    char section[MAX_SECTION_NAME];
    if (!split_section(section_text, segment, section)) {
        fprintf(stderr,
                "bm: archive: patch: --section wants <segment>,<section>, "
                "not '%s'\n",
                section_text);
        patch_usage(stderr);
        return 2;
    }

    uint64_t offset = 0;
    if (!parse_offset(offset_text, &offset)) {
        fprintf(stderr, "bm: archive: patch: --offset wants decimal digits or a "
                        "0x-prefixed hexadecimal number, not '%s'\n",
                offset_text);
        patch_usage(stderr);
        return 2;
    }

    unsigned char bytes[MAX_PATCH_BYTES];
    size_t length = parse_bytes(bytes_text, bytes, sizeof bytes);
    if (length == 0) {
        fprintf(stderr, "bm: archive: patch: --bytes wants an even count of "
                        "hexadecimal digits, not '%s'\n",
                bytes_text);
        patch_usage(stderr);
        return 2;
    }

    bm_archive archive;
    if (open_gpu_archive(path, &archive) != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }

    bm_archive_section *found =
        bm_archive_find_section(&archive, segment, section);
    if (found == NULL) {
        fprintf(stderr, "bm: archive: %s: no section %s,%s\n", path, segment,
                section);
        bm_archive_close(&archive);
        return 2;
    }

    bm_status status =
        bm_archive_patch(&archive, segment, section, offset, bytes, length);
    if (status == BM_ERR_ARG) {
        fprintf(stderr,
                "bm: archive: patch: %s,%s holds no bytes in the file\n",
                segment, section);
        bm_archive_close(&archive);
        return 2;
    }
    if (status == BM_ERR_RANGE) {
        // An offset near the top of the range has no end to report, so it is
        // named as past the end rather than summed into a wrapped number.
        if (offset > UINT64_MAX - length) {
            fprintf(stderr,
                    "bm: archive: patch: %s,%s holds %llu bytes, so %zu bytes "
                    "at offset %llu are past its end\n",
                    segment, section, (unsigned long long)found->size, length,
                    (unsigned long long)offset);
        } else {
            fprintf(stderr,
                    "bm: archive: patch: %s,%s holds %llu bytes, so %zu bytes at "
                    "offset %llu would end at %llu\n",
                    segment, section, (unsigned long long)found->size, length,
                    (unsigned long long)offset,
                    (unsigned long long)(offset + length));
        }
        bm_archive_close(&archive);
        return EXIT_FAILURE;
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: archive: patch: %s: %s\n", path,
                bm_status_str(status));
        bm_archive_close(&archive);
        return EXIT_FAILURE;
    }

    status = bm_archive_write(&archive, out_path);
    bm_archive_close(&archive);
    if (status != BM_OK) {
        fprintf(stderr, "bm: archive: patch: %s: %s\n", out_path,
                bm_status_str(status));
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int cmd_archive(int argc, char **argv)
{
    if (argc < 1) {
        archive_usage(stderr);
        return 2;
    }
    if (is_help(argv[0])) {
        archive_usage(stdout);
        return EXIT_SUCCESS;
    }
    if (strcmp(argv[0], "build") == 0) {
        return run_build(argc - 1, argv + 1);
    }
    if (strcmp(argv[0], "dump") == 0) {
        return run_dump(argc - 1, argv + 1);
    }
    if (strcmp(argv[0], "patch") == 0) {
        return run_patch(argc - 1, argv + 1);
    }

    fprintf(stderr, "bm: archive: unknown subcommand '%s'\n", argv[0]);
    archive_usage(stderr);
    return 2;
}
