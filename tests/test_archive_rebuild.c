// SPDX-License-Identifier: Apache-2.0
#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include <baremetal/baremetal.h>

#ifndef BM_FIXTURE_PATH
#define BM_FIXTURE_PATH "tests/fixtures/grow_host.archive"
#endif
#ifndef BM_KERNELS_DIR
#define BM_KERNELS_DIR "tests/kernels"
#endif
#ifndef BM_BINARY
#define BM_BINARY "build/bm"
#endif
#ifndef BM_REBUILD_MODE
#define BM_REBUILD_MODE "fixture"
#endif

// Where the AIR tables of the fixture name the sections that follow __compute,
// counted from the start of the slice. docs/isa/archive.md lists every pair.
#define AIR_METALLIB_OFFSET 0x400u
#define AIR_DESCRIPTOR_OFFSET 0x460u
#define AIR_OBJECT_COMPUTE 0x480u
#define AIR_OBJECT_REFLECTION 0x488u
#define AIR_OBJECT_REFLECTION_AGAIN 0x490u
#define AIR_HASHES_COMPUTE 0x5a4u
#define AIR_HASHES_REFLECTION 0x5acu

#define RUN_N 16777216u
#define LC_SYMTAB_COMMAND 0x2u

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static unsigned char *read_all(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "cannot read %s\n", path);
        return NULL;
    }
    unsigned char *bytes = NULL;
    long length = -1;
    if (fseek(file, 0, SEEK_END) == 0) {
        length = ftell(file);
    }
    if (length > 0 && fseek(file, 0, SEEK_SET) == 0) {
        bytes = malloc((size_t)length);
        if (bytes != NULL && fread(bytes, 1, (size_t)length, file) != (size_t)length) {
            free(bytes);
            bytes = NULL;
        }
    }
    fclose(file);
    *size = (size_t)length;
    return bytes;
}

static uint32_t le32(const unsigned char *at)
{
    return (uint32_t)at[0] | (uint32_t)at[1] << 8 | (uint32_t)at[2] << 16 |
           (uint32_t)at[3] << 24;
}

static uint64_t le64(const unsigned char *at)
{
    return (uint64_t)le32(at) | (uint64_t)le32(at + 4) << 32;
}

static uint64_t round_up(uint64_t value, uint64_t step)
{
    return (value + step - 1) / step * step;
}

// A parse of a private copy, so the rebuilt archive's own bytes stay as the
// rebuild left them.
static int parse_copy(const unsigned char *bytes, size_t size, bm_archive *out,
                      unsigned char **copy)
{
    *copy = malloc(size);
    if (*copy == NULL) {
        return 0;
    }
    memcpy(*copy, bytes, size);
    return bm_archive_parse(out, *copy, size) == BM_OK && out->gpu_slice >= 0;
}

static int dump_passes(const bm_archive *archive, const char *directory,
                       const char *label)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s.archive", directory, label);
    if (bm_archive_write(archive, path) != BM_OK) {
        return 0;
    }
    char command[1200];
    snprintf(command, sizeof command, "'%s' archive dump '%s' > /dev/null",
             BM_BINARY, path);
    int status = system(command);
    unlink(path);
    return status != -1 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static void put_change(unsigned char *bytes, const bm_archive_change *change)
{
    for (uint32_t i = 0; i < change->width; i++) {
        uint32_t shift = change->big_endian ? 8 * (change->width - 1 - i) : 8 * i;
        bytes[change->file_offset + i] = (unsigned char)(change->new_value >> shift);
    }
}

static const bm_archive_change *find_change(const bm_archive_rebuild *report,
                                            uint64_t file_offset)
{
    for (uint32_t i = 0; i < report->change_count && i < BM_ARCHIVE_MAX_CHANGES;
         i++) {
        if (report->changes[i].file_offset == file_offset) {
            return &report->changes[i];
        }
    }
    return NULL;
}

static void check_layout(const bm_archive *archive)
{
    bm_archive_items *items = malloc(sizeof *items);
    CHECK(items != NULL);
    if (items == NULL) {
        return;
    }
    CHECK(bm_archive_layout(archive, items) == BM_OK);

    const bm_archive_slice *slice = &archive->slices[archive->gpu_slice];
    uint64_t cursor = 0;
    uint32_t sections = 0;
    uint32_t notes = 0;
    uint32_t tables = 0;
    for (uint32_t i = 0; i < items->count; i++) {
        const bm_archive_item *item = &items->items[i];
        CHECK(item->offset >= cursor);
        CHECK(item->offset % ((uint64_t)1 << item->align) == 0);
        CHECK(item->offset - cursor < ((uint64_t)1 << item->align));
        cursor = item->offset + item->size;
        sections += item->kind == BM_ARCHIVE_ITEM_SECTION;
        notes += item->kind == BM_ARCHIVE_ITEM_NOTE;
        tables += item->kind == BM_ARCHIVE_ITEM_BYTES;
    }
    CHECK(items->items[0].kind == BM_ARCHIVE_ITEM_COMMANDS);
    CHECK(cursor == slice->size);
    CHECK(sections == archive->section_count);
    CHECK(notes == archive->note_count);
    CHECK(tables == 1);
    free(items);
}

static void check_identity(const unsigned char *original, size_t size)
{
    bm_archive archive;
    unsigned char *copy = NULL;
    CHECK(parse_copy(original, size, &archive, &copy));
    const bm_archive_section *compute =
        bm_archive_find_section(&archive, "__TEXT", "__compute");
    CHECK(compute != NULL);
    if (compute == NULL) {
        free(copy);
        return;
    }

    bm_archive_rebuild *report = malloc(sizeof *report);
    CHECK(report != NULL);
    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__compute",
                                     original + compute->file_offset,
                                     (size_t)compute->size, report) == BM_OK);
    CHECK(archive.size == size);
    CHECK(memcmp(archive.bytes, original, size) == 0);
    CHECK(report->change_count == 0);
    CHECK(report->moved_count == 0);
    // The archive now owns the rebuilt image, and the copy it borrowed before
    // the rebuild is untouched.
    CHECK(archive.owns_bytes);
    CHECK(memcmp(copy, original, size) == 0);
    bm_archive_close(&archive);
    free(copy);
    free(report);
}

// Grows __compute by growth bytes, checks the result, and shrinks it back.
static void check_growth(const unsigned char *original, size_t size,
                         uint64_t growth, const char *directory)
{
    bm_archive before;
    unsigned char *before_bytes = NULL;
    CHECK(parse_copy(original, size, &before, &before_bytes));
    const bm_archive_section *compute =
        bm_archive_find_section(&before, "__TEXT", "__compute");
    if (compute == NULL) {
        CHECK(compute != NULL);
        free(before_bytes);
        return;
    }
    uint64_t slice_offset = before.slices[before.gpu_slice].offset;

    size_t body_size = (size_t)(compute->size + growth);
    unsigned char *body = malloc(body_size);
    memcpy(body, original + compute->file_offset, (size_t)compute->size);
    memset(body + compute->size, 0xa5, (size_t)growth);

    bm_archive archive;
    unsigned char *copy = NULL;
    CHECK(parse_copy(original, size, &archive, &copy));
    bm_archive_rebuild *report = malloc(sizeof *report);
    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__compute", body,
                                     body_size, report) == BM_OK);
    CHECK(report->old_size == compute->size);
    CHECK(report->new_size == body_size);

    bm_archive grown;
    unsigned char *grown_bytes = NULL;
    CHECK(parse_copy(archive.bytes, archive.size, &grown, &grown_bytes));

    const bm_archive_section *new_compute =
        bm_archive_find_section(&grown, "__TEXT", "__compute");
    CHECK(new_compute != NULL && new_compute->size == body_size);
    CHECK(new_compute != NULL && new_compute->offset == compute->offset);
    CHECK(new_compute != NULL &&
          memcmp(archive.bytes + new_compute->file_offset, body, body_size) == 0);

    // Every section past the body moves by the growth rounded up to its
    // alignment, keeps its address equal to its offset, and keeps its bytes.
    for (uint32_t i = 0; i < before.section_count; i++) {
        const bm_archive_section *old = &before.sections[i];
        const bm_archive_section *now = &grown.sections[i];
        uint64_t shift = 0;
        if (old->offset > compute->offset) {
            shift = round_up(growth, (uint64_t)1 << old->align);
        }
        CHECK(now->offset == old->offset + shift);
        CHECK(now->address == old->address + shift);
        if (i != (uint32_t)(compute - before.sections)) {
            CHECK(now->size == old->size);
            CHECK(memcmp(archive.bytes + now->file_offset,
                         original + old->file_offset, (size_t)old->size) == 0);
        }
    }

    // Nothing before the body changed except the fields the report names.
    uint64_t body_start = slice_offset + compute->offset;
    unsigned char *expected = malloc((size_t)body_start);
    memcpy(expected, original, (size_t)body_start);
    for (uint32_t i = 0; i < report->change_count && i < BM_ARCHIVE_MAX_CHANGES;
         i++) {
        const bm_archive_change *change = &report->changes[i];
        CHECK(change->file_offset + change->width <= body_start);
        if (change->file_offset + change->width <= body_start) {
            put_change(expected, change);
        }
    }
    CHECK(memcmp(expected, archive.bytes, (size_t)body_start) == 0);
    free(expected);

    // The AIR tables name __metallib and __descriptor at their new offsets.
    // The body still holds a Mach-O image of the old extent, so the length
    // Metal reads for __compute stays at that extent.
    const unsigned char *slice = archive.bytes + slice_offset;
    const bm_archive_section *metallib =
        bm_archive_find_section(&grown, "__TEXT", "__metallib");
    const bm_archive_section *descriptor =
        bm_archive_find_section(&grown, "__TEXT", "__descriptor");
    CHECK(le64(slice + AIR_METALLIB_OFFSET) == metallib->offset);
    CHECK(le64(slice + AIR_DESCRIPTOR_OFFSET) == descriptor->offset);
    CHECK(le32(slice + AIR_OBJECT_COMPUTE + 4) == compute->size);
    CHECK(le32(slice + AIR_HASHES_COMPUTE + 4) == compute->size);
    CHECK(find_change(report, slice_offset + AIR_METALLIB_OFFSET) != NULL);
    CHECK(find_change(report, slice_offset + AIR_DESCRIPTOR_OFFSET) != NULL);

    // The slice grows by the same shift, and the other slice is untouched.
    for (uint32_t i = 0; i < before.slice_count; i++) {
        const bm_archive_slice *old = &before.slices[i];
        const bm_archive_slice *now = &grown.slices[i];
        CHECK(now->align == old->align);
        CHECK(now->offset % ((uint64_t)1 << now->align) == 0);
        if ((int)i == before.gpu_slice) {
            CHECK(now->size == old->size + round_up(growth, 16));
        } else {
            CHECK(now->size == old->size);
            CHECK(memcmp(archive.bytes + now->offset, original + old->offset,
                         (size_t)old->size) == 0);
        }
    }

    char label[64];
    snprintf(label, sizeof label, "grown-%llu", (unsigned long long)growth);
    CHECK(dump_passes(&archive, directory, label));

    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__compute",
                                     original + compute->file_offset,
                                     (size_t)compute->size, NULL) == BM_OK);
    CHECK(archive.size == size);
    CHECK(memcmp(archive.bytes, original, size) == 0);

    bm_archive_close(&archive);
    free(copy);
    free(grown_bytes);
    free(before_bytes);
    free(report);
    free(body);
}

// A body that is not a Mach-O image has no extent of its own, so the AIR
// tables record its whole length.
static void check_opaque_body(const unsigned char *original, size_t size,
                              const char *directory)
{
    bm_archive archive;
    unsigned char *copy = NULL;
    CHECK(parse_copy(original, size, &archive, &copy));
    uint64_t slice_offset = archive.slices[archive.gpu_slice].offset;

    unsigned char body[100];
    memset(body, 0x11, sizeof body);
    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__compute", body,
                                     sizeof body, NULL) == BM_OK);
    const unsigned char *slice = archive.bytes + slice_offset;
    CHECK(le32(slice + AIR_OBJECT_COMPUTE + 4) == sizeof body);
    CHECK(le32(slice + AIR_HASHES_COMPUTE + 4) == sizeof body);
    CHECK(dump_passes(&archive, directory, "opaque"));
    bm_archive_close(&archive);
    free(copy);
}

static void check_refusals(const unsigned char *original, size_t size)
{
    bm_archive archive;
    unsigned char *copy = NULL;
    CHECK(parse_copy(original, size, &archive, &copy));
    unsigned char byte = 0;

    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__vertex", &byte, 1,
                                     NULL) == BM_ERR_ARG);
    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__compute", NULL, 1,
                                     NULL) == BM_ERR_ARG);
    CHECK(bm_archive_replace_section(NULL, "__TEXT", "__compute", &byte, 1,
                                     NULL) == BM_ERR_ARG);
    // An empty section has no offset an AIR pair could name, and no length.
    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__compute", &byte, 0,
                                     NULL) == BM_ERR_ARG);
    // __reflection records 0x164 of its 0x170 bytes, so a body keeps that
    // distance only when it is longer than 0xc bytes.
    unsigned char short_body[13] = {0};
    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__reflection",
                                     short_body, 12, NULL) == BM_ERR_ARG);
    CHECK(archive.bytes == copy);
    CHECK(memcmp(copy, original, size) == 0);
    uint64_t slice_offset = archive.slices[archive.gpu_slice].offset;
    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__reflection",
                                     short_body, 13, NULL) == BM_OK);
    CHECK(le32(archive.bytes + slice_offset + AIR_OBJECT_REFLECTION + 4) == 1);
    bm_archive_close(&archive);
    free(copy);

    unsigned char *image = NULL;
    size_t image_size = 0;
    CHECK(bm_archive_replace_image_section(original, size, "__TEXT", "__text",
                                           &byte, 0, &image, &image_size,
                                           NULL) == BM_ERR_ARG);

    bm_archive empty;
    memset(&empty, 0, sizeof empty);
    empty.gpu_slice = -1;
    bm_archive_items items;
    CHECK(bm_archive_layout(&empty, &items) == BM_ERR_ARG);
}

// Grows __text inside the object image __compute holds, which moves the
// metadata sections and the symbol tables after it, then puts the image back
// into the slice. Shrinking __text back restores the image byte for byte.
static void check_inner_growth(const unsigned char *original, size_t size,
                               uint64_t growth, const char *directory)
{
    bm_archive archive;
    unsigned char *copy = NULL;
    CHECK(parse_copy(original, size, &archive, &copy));
    const bm_archive_section *compute =
        bm_archive_find_section(&archive, "__TEXT", "__compute");
    if (compute == NULL) {
        CHECK(compute != NULL);
        free(copy);
        return;
    }
    const unsigned char *image = original + compute->file_offset;
    size_t image_size = (size_t)compute->size;

    // The first section of the object's one segment command is __TEXT,__text.
    const unsigned char *text_header = image + 32 + 72;
    uint64_t text_size = le64(text_header + 40);
    uint32_t text_offset = le32(text_header + 48);
    unsigned char *text = calloc(1, (size_t)(text_size + growth));
    memcpy(text, image + text_offset, (size_t)text_size);

    unsigned char *grown = NULL;
    size_t grown_size = 0;
    bm_archive_rebuild *report = malloc(sizeof *report);
    CHECK(bm_archive_replace_image_section(image, image_size, "__TEXT", "__text",
                                           text, (size_t)(text_size + growth),
                                           &grown, &grown_size, report) == BM_OK);
    if (grown == NULL) {
        free(text);
        free(report);
        bm_archive_close(&archive);
        free(copy);
        return;
    }
    uint64_t shift = round_up(text_offset + text_size + growth, 8) -
                     round_up(text_offset + text_size, 8);
    CHECK(grown_size == image_size + shift);
    CHECK(le64(grown + 32 + 72 + 40) == text_size + growth);
    CHECK(le64(grown + 32 + 48) == le64(image + 32 + 48) + shift);
    for (uint32_t s = 1; s < le32(image + 32 + 64); s++) {
        const unsigned char *old = image + 32 + 72 + 80 * s;
        const unsigned char *now = grown + 32 + 72 + 80 * s;
        CHECK(le32(now + 48) == le32(old + 48) + shift);
        CHECK(le64(now + 32) == le64(old + 32) + shift);
        CHECK(memcmp(grown + le32(now + 48), image + le32(old + 48),
                     (size_t)le64(old + 40)) == 0);
    }

    unsigned char *restored = NULL;
    size_t restored_size = 0;
    CHECK(bm_archive_replace_image_section(grown, grown_size, "__TEXT", "__text",
                                           text, (size_t)text_size, &restored,
                                           &restored_size, NULL) == BM_OK);
    CHECK(restored_size == image_size &&
          memcmp(restored, image, image_size) == 0);

    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__compute", grown,
                                     grown_size, NULL) == BM_OK);
    char label[64];
    snprintf(label, sizeof label, "inner-%llu", (unsigned long long)growth);
    CHECK(dump_passes(&archive, directory, label));

    free(restored);
    free(grown);
    free(text);
    free(report);
    bm_archive_close(&archive);
    free(copy);
}

// Grows __text of the object image __compute holds by growth bytes. The
// caller frees *out.
static int grow_text(const unsigned char *image, size_t image_size,
                     uint64_t growth, unsigned char **out, size_t *out_size)
{
    const unsigned char *text_header = image + 32 + 72;
    uint64_t text_size = le64(text_header + 40);
    uint32_t text_offset = le32(text_header + 48);
    unsigned char *text = calloc(1, (size_t)(text_size + growth));
    if (text == NULL) {
        return 0;
    }
    memcpy(text, image + text_offset, (size_t)text_size);
    bm_status status = bm_archive_replace_image_section(
        image, image_size, "__TEXT", "__text", text,
        (size_t)(text_size + growth), out, out_size, NULL);
    free(text);
    return status == BM_OK;
}

// One AIR (offset, length) pair of the fixture, at a slice offset.
typedef struct air_pair {
    uint32_t at;
    uint32_t width;
} air_pair;

static uint64_t pair_value(const unsigned char *slice, air_pair pair, int length)
{
    const unsigned char *at = slice + pair.at + (length ? pair.width : 0);
    return pair.width == 8 ? le64(at) : le32(at);
}

typedef struct section_rule {
    const char *name;
    air_pair pairs[3];
    uint32_t pair_count;
    // The section's bytes record their own length, which appended bytes leave
    // as it was; any other length moves with the section's size.
    int self_described;
} section_rule;

static const section_rule SECTION_RULES[] = {
    {"__reflection",
     {{AIR_OBJECT_REFLECTION, 4},
      {AIR_OBJECT_REFLECTION_AGAIN, 4},
      {AIR_HASHES_REFLECTION, 4}},
     3,
     0},
    {"__compute", {{AIR_OBJECT_COMPUTE, 4}, {AIR_HASHES_COMPUTE, 4}}, 2, 1},
    {"__descriptor", {{AIR_DESCRIPTOR_OFFSET, 8}}, 1, 0},
    {"__metallib", {{AIR_METALLIB_OFFSET, 8}}, 1, 1},
};

// For every section replace accepts: replacing it with its own bytes changes
// no byte, and growing it then shrinking it back restores the file. While it
// is grown, each AIR pair naming it holds its new offset and a length kept by
// the section's rule.
static void check_section_rules(const unsigned char *original, size_t size,
                                const char *directory)
{
    const uint64_t growths[] = {1, 16, 4096};
    for (size_t r = 0; r < sizeof SECTION_RULES / sizeof SECTION_RULES[0]; r++) {
        const section_rule *rule = &SECTION_RULES[r];
        bm_archive archive;
        unsigned char *copy = NULL;
        CHECK(parse_copy(original, size, &archive, &copy));
        const bm_archive_section *section =
            bm_archive_find_section(&archive, "__TEXT", rule->name);
        if (section == NULL) {
            CHECK(section != NULL);
            free(copy);
            continue;
        }
        uint64_t slice_offset = archive.slices[archive.gpu_slice].offset;
        const unsigned char *old_slice = original + slice_offset;
        uint64_t old_size = section->size;
        const unsigned char *old_bytes = original + section->file_offset;

        bm_archive_rebuild *report = malloc(sizeof *report);
        CHECK(bm_archive_replace_section(&archive, "__TEXT", rule->name,
                                         old_bytes, (size_t)old_size,
                                         report) == BM_OK);
        CHECK(archive.size == size && memcmp(archive.bytes, original, size) == 0);
        CHECK(report->change_count == 0);

        for (size_t g = 0; g < sizeof growths / sizeof growths[0]; g++) {
            size_t body_size = (size_t)(old_size + growths[g]);
            unsigned char *body = malloc(body_size);
            memcpy(body, old_bytes, (size_t)old_size);
            memset(body + old_size, 0xa5, (size_t)growths[g]);
            CHECK(bm_archive_replace_section(&archive, "__TEXT", rule->name, body,
                                             body_size, NULL) == BM_OK);

            const bm_archive_section *grown =
                bm_archive_find_section(&archive, "__TEXT", rule->name);
            const unsigned char *slice = archive.bytes + slice_offset;
            for (uint32_t p = 0; p < rule->pair_count; p++) {
                air_pair pair = rule->pairs[p];
                uint64_t old_length = pair_value(old_slice, pair, 1);
                CHECK(pair_value(slice, pair, 0) == grown->offset);
                CHECK(pair_value(slice, pair, 1) ==
                      (rule->self_described ? old_length
                                            : old_length + growths[g]));
            }
            char label[64];
            snprintf(label, sizeof label, "%s-%llu", rule->name + 2,
                     (unsigned long long)growths[g]);
            CHECK(dump_passes(&archive, directory, label));

            CHECK(bm_archive_replace_section(&archive, "__TEXT", rule->name,
                                             old_bytes, (size_t)old_size,
                                             NULL) == BM_OK);
            CHECK(archive.size == size &&
                  memcmp(archive.bytes, original, size) == 0);
            free(body);
        }
        bm_archive_close(&archive);
        free(copy);
        free(report);
    }
}

// A second replace reads the AIR pairs the first one wrote. After a body
// padded past its object's extent, replacing again gives the same bytes as
// replacing the original archive directly.
static void check_chained(const unsigned char *original, size_t size)
{
    bm_archive archive;
    unsigned char *copy = NULL;
    CHECK(parse_copy(original, size, &archive, &copy));
    const bm_archive_section *compute =
        bm_archive_find_section(&archive, "__TEXT", "__compute");
    if (compute == NULL) {
        CHECK(compute != NULL);
        free(copy);
        return;
    }
    uint64_t slice_offset = archive.slices[archive.gpu_slice].offset;
    const unsigned char *image = original + compute->file_offset;
    size_t image_size = (size_t)compute->size;
    bm_archive_close(&archive);
    free(copy);

    unsigned char *padded = calloc(1, image_size + 16);
    memcpy(padded, image, image_size);
    unsigned char *grown = NULL;
    size_t grown_size = 0;
    CHECK(grow_text(image, image_size, 4100, &grown, &grown_size));
    if (grown == NULL || padded == NULL) {
        free(padded);
        return;
    }

    const unsigned char *seconds[] = {image, grown};
    const size_t second_sizes[] = {image_size, grown_size};
    for (size_t i = 0; i < 2; i++) {
        bm_archive direct;
        unsigned char *direct_bytes = NULL;
        CHECK(parse_copy(original, size, &direct, &direct_bytes));
        CHECK(bm_archive_replace_section(&direct, "__TEXT", "__compute",
                                         seconds[i], second_sizes[i],
                                         NULL) == BM_OK);

        bm_archive chained;
        unsigned char *chained_bytes = NULL;
        CHECK(parse_copy(original, size, &chained, &chained_bytes));
        CHECK(bm_archive_replace_section(&chained, "__TEXT", "__compute", padded,
                                         image_size + 16, NULL) == BM_OK);
        CHECK(le32(chained.bytes + slice_offset + AIR_OBJECT_COMPUTE + 4) ==
              image_size);
        CHECK(bm_archive_replace_section(&chained, "__TEXT", "__compute",
                                         seconds[i], second_sizes[i],
                                         NULL) == BM_OK);
        CHECK(chained.size == direct.size &&
              memcmp(chained.bytes, direct.bytes, direct.size) == 0);

        // The grown object's extent is its whole size, 0x1000 past the
        // original's, and every __compute length says so while the
        // __reflection pairs keep their length.
        const unsigned char *slice = direct.bytes + slice_offset;
        CHECK(le32(slice + AIR_OBJECT_COMPUTE + 4) == second_sizes[i]);
        CHECK(le32(slice + AIR_HASHES_COMPUTE + 4) == second_sizes[i]);
        CHECK(le32(slice + AIR_OBJECT_REFLECTION + 4) ==
              le32(original + slice_offset + AIR_OBJECT_REFLECTION + 4));
        CHECK(le32(slice + AIR_HASHES_REFLECTION + 4) ==
              le32(original + slice_offset + AIR_HASHES_REFLECTION + 4));

        bm_archive_close(&direct);
        bm_archive_close(&chained);
        free(direct_bytes);
        free(chained_bytes);
    }
    CHECK(grown_size == image_size + 0x1000);
    free(grown);
    free(padded);
}

static void put_be32(unsigned char *at, uint32_t value)
{
    at[0] = (unsigned char)(value >> 24);
    at[1] = (unsigned char)(value >> 16);
    at[2] = (unsigned char)(value >> 8);
    at[3] = (unsigned char)value;
}

#define FAT_ENTRY_OFFSET(i) (8u + 20u * (i) + 8u)

// The fixture with its GPU slice moved to the front, so the other slice comes
// after it. Metal writes the GPU slice last, so only a crafted file reaches
// the rule that moves a later slice. The caller frees the result.
static unsigned char *gpu_first(const unsigned char *original, size_t size,
                                size_t *out_size, uint32_t *other)
{
    bm_archive archive;
    unsigned char *copy = NULL;
    if (!parse_copy(original, size, &archive, &copy) || archive.slice_count != 2) {
        free(copy);
        return NULL;
    }
    uint32_t gpu = (uint32_t)archive.gpu_slice;
    *other = 1 - gpu;
    const bm_archive_slice *g = &archive.slices[gpu];
    const bm_archive_slice *o = &archive.slices[*other];
    uint64_t first = o->offset < g->offset ? o->offset : g->offset;
    uint64_t other_offset = round_up(first + g->size, (uint64_t)1 << o->align);
    *out_size = (size_t)(other_offset + o->size);
    unsigned char *file = calloc(1, *out_size);
    memcpy(file, original, (size_t)first);
    memcpy(file + first, original + g->offset, (size_t)g->size);
    memcpy(file + other_offset, original + o->offset, (size_t)o->size);
    put_be32(file + FAT_ENTRY_OFFSET(gpu), (uint32_t)first);
    put_be32(file + FAT_ENTRY_OFFSET(*other), (uint32_t)other_offset);
    free(copy);
    return file;
}

// A slice after the GPU slice moves by the GPU slice's growth rounded up to
// its own alignment, and keeps its bytes; a shrink back restores the file.
// Growing the last section by one byte grows the GPU slice by an amount that
// is not a multiple of the later slice's alignment.
static void check_later_slice(const unsigned char *original, size_t size,
                              const char *directory)
{
    size_t crafted_size = 0;
    uint32_t other = 0;
    unsigned char *crafted = gpu_first(original, size, &crafted_size, &other);
    CHECK(crafted != NULL);
    if (crafted == NULL) {
        return;
    }

    bm_archive before;
    unsigned char *before_bytes = NULL;
    CHECK(parse_copy(crafted, crafted_size, &before, &before_bytes));
    const bm_archive_slice *old_gpu = &before.slices[before.gpu_slice];
    const bm_archive_slice *old_other = &before.slices[other];
    CHECK(old_gpu->offset < old_other->offset);
    const bm_archive_section *last = &before.sections[0];
    for (size_t i = 1; i < before.section_count; i++) {
        if (before.sections[i].file_offset > last->file_offset) {
            last = &before.sections[i];
        }
    }
    CHECK(strcmp(last->name, "__metallib") == 0);

    const struct {
        const char *name;
        uint64_t growth;
    } growths[] = {{"__compute", 4100}, {"__compute", 70000}, {"__metallib", 1}};
    for (size_t g = 0; g < sizeof growths / sizeof growths[0]; g++) {
        const bm_archive_section *section =
            bm_archive_find_section(&before, "__TEXT", growths[g].name);
        size_t body_size = (size_t)(section->size + growths[g].growth);
        unsigned char *body = calloc(1, body_size);
        memcpy(body, crafted + section->file_offset, (size_t)section->size);

        bm_archive archive;
        unsigned char *copy = NULL;
        CHECK(parse_copy(crafted, crafted_size, &archive, &copy));
        CHECK(bm_archive_replace_section(&archive, "__TEXT", growths[g].name,
                                         body, body_size, NULL) == BM_OK);
        const bm_archive_slice *new_gpu = &archive.slices[archive.gpu_slice];
        const bm_archive_slice *new_other = &archive.slices[other];
        uint64_t growth = new_gpu->size - old_gpu->size;
        uint64_t align = (uint64_t)1 << old_other->align;
        CHECK(growth >= growths[g].growth);
        CHECK(new_gpu->offset == old_gpu->offset);
        CHECK(new_other->offset == old_other->offset + round_up(growth, align));
        CHECK(new_other->offset % align == 0);
        CHECK(new_other->size == old_other->size);
        CHECK(memcmp(archive.bytes + new_other->offset,
                     crafted + old_other->offset, (size_t)old_other->size) == 0);
        char label[64];
        snprintf(label, sizeof label, "gpu-first-%s-%llu", growths[g].name,
                 (unsigned long long)growths[g].growth);
        CHECK(dump_passes(&archive, directory, label));

        CHECK(bm_archive_replace_section(&archive, "__TEXT", growths[g].name,
                                         crafted + section->file_offset,
                                         (size_t)section->size, NULL) == BM_OK);
        CHECK(archive.size == crafted_size &&
              memcmp(archive.bytes, crafted, crafted_size) == 0);
        bm_archive_close(&archive);
        free(copy);
        free(body);
    }
    free(before_bytes);
    free(crafted);
}

// Bytes between the arch entries and the first slice are kept as they were.
static void check_fat_gap(const unsigned char *original, size_t size,
                          const char *directory)
{
    bm_archive archive;
    unsigned char *copy = NULL;
    CHECK(parse_copy(original, size, &archive, &copy));
    uint64_t entries_end = 8u + 20u * archive.slice_count;
    uint64_t first = size;
    for (uint32_t i = 0; i < archive.slice_count; i++) {
        if (archive.slices[i].offset < first) {
            first = archive.slices[i].offset;
        }
    }
    const uint64_t extra = 16;
    size_t crafted_size = size + (size_t)extra;
    unsigned char *crafted = malloc(crafted_size);
    memcpy(crafted, original, (size_t)first);
    memset(crafted + first, 0x5a, (size_t)extra);
    memcpy(crafted + first + extra, original + first, size - (size_t)first);
    for (uint32_t i = 0; i < archive.slice_count; i++) {
        put_be32(crafted + FAT_ENTRY_OFFSET(i),
                 (uint32_t)(archive.slices[i].offset + extra));
    }
    CHECK(first == entries_end);
    const bm_archive_section *compute =
        bm_archive_find_section(&archive, "__TEXT", "__compute");
    uint64_t compute_offset = compute->file_offset + extra;
    size_t compute_size = (size_t)compute->size;
    bm_archive_close(&archive);
    free(copy);

    CHECK(parse_copy(crafted, crafted_size, &archive, &copy));
    size_t body_size = compute_size + 4096;
    unsigned char *body = calloc(1, body_size);
    memcpy(body, crafted + compute_offset, compute_size);
    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__compute", body,
                                     body_size, NULL) == BM_OK);
    CHECK(memcmp(archive.bytes + first, crafted + first, (size_t)extra) == 0);
    CHECK(dump_passes(&archive, directory, "fat-gap"));
    CHECK(bm_archive_replace_section(&archive, "__TEXT", "__compute",
                                     crafted + compute_offset, compute_size,
                                     NULL) == BM_OK);
    CHECK(archive.size == crafted_size &&
          memcmp(archive.bytes, crafted, crafted_size) == 0);
    bm_archive_close(&archive);
    free(copy);
    free(body);
    free(crafted);
}

// Metal's objects keep both symbols in __text, which never moves. A crafted
// object with a symbol in __GPU_METADATA shows that a symbol in a section past
// the grown one moves with it.
static void check_symbol_past_body(const unsigned char *original, size_t size)
{
    bm_archive archive;
    unsigned char *copy = NULL;
    CHECK(parse_copy(original, size, &archive, &copy));
    const bm_archive_section *compute =
        bm_archive_find_section(&archive, "__TEXT", "__compute");
    size_t image_size = (size_t)compute->size;
    unsigned char *image = malloc(image_size);
    memcpy(image, original + compute->file_offset, image_size);
    bm_archive_close(&archive);
    free(copy);

    uint64_t symoff = 0;
    uint32_t nsyms = 0;
    uint64_t at = 32;
    for (uint32_t c = 0; c < le32(image + 16); c++) {
        if (le32(image + at) == LC_SYMTAB_COMMAND) {
            symoff = le32(image + at + 8);
            nsyms = le32(image + at + 12);
        }
        at += le32(image + at + 4);
    }
    // Section 2 is __GPU_METADATA, the first one after __text.
    const unsigned char *metadata = image + 32 + 72 + 80;
    uint64_t metadata_address = le64(metadata + 32);
    unsigned char *moved = NULL;
    for (uint32_t s = 0; s < nsyms; s++) {
        unsigned char *entry = image + symoff + 16u * s;
        if (entry[5] == 1 && le64(entry + 8) == 0x40) {
            moved = entry;
        }
    }
    CHECK(moved != NULL);
    if (moved == NULL) {
        free(image);
        return;
    }
    uint64_t value = metadata_address + 0x10;
    moved[5] = 2;
    for (int b = 0; b < 8; b++) {
        moved[8 + b] = (unsigned char)(value >> (8 * b));
    }
    size_t index = (size_t)(moved - (image + symoff)) / 16;

    unsigned char *grown = NULL;
    size_t grown_size = 0;
    CHECK(grow_text(image, image_size, 4100, &grown, &grown_size));
    if (grown != NULL) {
        uint64_t shift = le64(grown + 32 + 72 + 80 + 32) - metadata_address;
        CHECK(shift == 0x1000);
        uint64_t new_symoff = 0;
        at = 32;
        for (uint32_t c = 0; c < le32(grown + 16); c++) {
            if (le32(grown + at) == LC_SYMTAB_COMMAND) {
                new_symoff = le32(grown + at + 8);
            }
            at += le32(grown + at + 4);
        }
        CHECK(new_symoff == symoff + shift);
        const unsigned char *entry = grown + new_symoff + 16u * index;
        CHECK(entry[5] == 2);
        CHECK(le64(entry + 8) == value + shift);

        const unsigned char *text_header = image + 32 + 72;
        unsigned char *restored = NULL;
        size_t restored_size = 0;
        CHECK(bm_archive_replace_image_section(
                  grown, grown_size, "__TEXT", "__text",
                  image + le32(text_header + 48), (size_t)le64(text_header + 40),
                  &restored, &restored_size, NULL) == BM_OK);
        CHECK(restored_size == image_size &&
              memcmp(restored, image, image_size) == 0);
        free(restored);
    }
    free(grown);
    free(image);
}

static int run_fixture(void)
{
    size_t size = 0;
    unsigned char *original = read_all(BM_FIXTURE_PATH, &size);
    if (original == NULL) {
        return 1;
    }

    char directory[] = "/tmp/bm-archive-rebuild-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        free(original);
        return 1;
    }

    bm_archive archive;
    unsigned char *copy = NULL;
    CHECK(parse_copy(original, size, &archive, &copy));
    check_layout(&archive);
    free(copy);

    check_identity(original, size);
    const uint64_t growths[] = {1, 2, 16, 4096, 65536};
    for (size_t i = 0; i < sizeof growths / sizeof growths[0]; i++) {
        check_growth(original, size, growths[i], directory);
    }
    const uint64_t inner_growths[] = {4, 8, 64, 4096};
    for (size_t i = 0; i < sizeof inner_growths / sizeof inner_growths[0]; i++) {
        check_inner_growth(original, size, inner_growths[i], directory);
    }
    check_opaque_body(original, size, directory);
    check_section_rules(original, size, directory);
    check_chained(original, size);
    check_later_slice(original, size, directory);
    check_fat_gap(original, size, directory);
    check_symbol_past_body(original, size);
    check_refusals(original, size);

    rmdir(directory);
    free(original);
    return failures == 0 ? 0 : 1;
}

// The name after "kernel void" in a source file, which every kernel under
// tests/kernels declares once.
static int kernel_name(const char *path, char *name, size_t capacity)
{
    size_t size = 0;
    unsigned char *text = read_all(path, &size);
    if (text == NULL) {
        return 0;
    }
    int found = 0;
    const char *marker = "kernel void ";
    for (size_t i = 0; i + strlen(marker) < size && !found; i++) {
        if (memcmp(text + i, marker, strlen(marker)) != 0) {
            continue;
        }
        size_t start = i + strlen(marker);
        size_t end = start;
        while (end < size && end - start + 1 < capacity &&
               (text[end] == '_' || (text[end] >= 'a' && text[end] <= 'z') ||
                (text[end] >= 'A' && text[end] <= 'Z') ||
                (text[end] >= '0' && text[end] <= '9'))) {
            end++;
        }
        memcpy(name, text + start, end - start);
        name[end - start] = '\0';
        found = end > start;
    }
    free(text);
    return found;
}

static int run_kernels(void)
{
    DIR *kernels = opendir(BM_KERNELS_DIR);
    if (kernels == NULL) {
        fprintf(stderr, "cannot open %s\n", BM_KERNELS_DIR);
        return 1;
    }
    char directory[] = "/tmp/bm-archive-kernels-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        closedir(kernels);
        return 1;
    }

    int checked = 0;
    struct dirent *entry;
    while ((entry = readdir(kernels)) != NULL) {
        size_t length = strlen(entry->d_name);
        if (length < 7 || strcmp(entry->d_name + length - 6, ".metal") != 0) {
            continue;
        }
        char source[1024];
        char out[1024];
        char name[128];
        snprintf(source, sizeof source, "%s/%s", BM_KERNELS_DIR, entry->d_name);
        snprintf(out, sizeof out, "%s/%s.archive", directory, entry->d_name);
        CHECK(kernel_name(source, name, sizeof name));

        char message[256];
        bm_status status =
            bm_archive_compile(source, name, out, message, sizeof message);
        if (status != BM_OK) {
            fprintf(stderr, "%s: %s\n", source, message);
            failures++;
            continue;
        }

        size_t size = 0;
        unsigned char *original = read_all(out, &size);
        CHECK(original != NULL);
        if (original != NULL) {
            check_identity(original, size);
            free(original);
        }
        unlink(out);
        checked++;
        printf("identity %s\n", entry->d_name);
    }
    closedir(kernels);
    rmdir(directory);
    CHECK(checked > 0);
    return failures == 0 ? 0 : 1;
}

static int compile_kernel(const char *kernel, const char *path)
{
    char source[1024];
    char message[256];
    snprintf(source, sizeof source, "%s/%s", BM_KERNELS_DIR, kernel);
    bm_status status = bm_archive_compile(source, "grow", path, message,
                                          sizeof message);
    if (status != BM_OK) {
        fprintf(stderr, "%s: %s\n", source, message);
    }
    return status == BM_OK;
}

// Writes the archive at host_path with one section taken from the archive at
// donor_path.
static int transplant(const char *host_path, const char *donor_path,
                      const char *section, const char *out_path)
{
    bm_archive host;
    bm_archive donor;
    if (bm_archive_open(host_path, &host) != BM_OK) {
        return 0;
    }
    if (bm_archive_open(donor_path, &donor) != BM_OK) {
        bm_archive_close(&host);
        return 0;
    }
    const bm_archive_section *body =
        bm_archive_find_section(&donor, "__TEXT", section);
    int done = body != NULL &&
               bm_archive_replace_section(&host, "__TEXT", section,
                                          donor.bytes + body->file_offset,
                                          (size_t)body->size, NULL) == BM_OK &&
               bm_archive_write(&host, out_path) == BM_OK;
    bm_archive_close(&donor);
    bm_archive_close(&host);
    return done;
}

// Runs bm archive run and checks its one stdout line and its exit status.
static void check_run(const char *archive, const char *kernel,
                      const char *mismatches, const char *rejected,
                      int want_exit)
{
    char command[2048];
    snprintf(command, sizeof command,
             "'%s' archive run '%s' --ref '%s/%s' --n %u 2>/dev/null", BM_BINARY,
             archive, BM_KERNELS_DIR, kernel, RUN_N);
    FILE *pipe = popen(command, "r");
    CHECK(pipe != NULL);
    if (pipe == NULL) {
        return;
    }
    char line[256] = "";
    if (fgets(line, sizeof line, pipe) == NULL) {
        line[0] = '\0';
    }
    int status = pclose(pipe);
    char want[256];
    snprintf(want, sizeof want, "run n=%u mismatches=%s rejected=%s\n", RUN_N,
             mismatches, rejected);
    printf("%s --ref %s: %s", strrchr(archive, '/') + 1, kernel, line);
    CHECK(strcmp(line, want) == 0);
    CHECK(status != -1 && WIFEXITED(status) && WEXITSTATUS(status) == want_exit);
}

// Only the archive's own bytes can make these runs come out as they do: the
// grow_long body in the host archive matches grow_long and differs from
// grow_host in every word, and a library the archive holds no pipeline for is
// refused rather than compiled.
static int run_archives(void)
{
    char directory[] = "/tmp/bm-archive-run-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        return 1;
    }
    char host[1100];
    char long_body[1100];
    char grown[1100];
    char miss[1100];
    snprintf(host, sizeof host, "%s/host.archive", directory);
    snprintf(long_body, sizeof long_body, "%s/long.archive", directory);
    snprintf(grown, sizeof grown, "%s/grown.archive", directory);
    snprintf(miss, sizeof miss, "%s/miss.archive", directory);

    CHECK(compile_kernel("grow_host.metal", host));
    CHECK(compile_kernel("grow_long.metal", long_body));
    CHECK(transplant(host, long_body, "__compute", grown));
    CHECK(transplant(host, long_body, "__metallib", miss));

    char everything[32];
    snprintf(everything, sizeof everything, "%u", RUN_N);
    check_run(grown, "grow_long.metal", "0", "no", 0);
    check_run(grown, "grow_host.metal", everything, "no", 1);
    check_run(miss, "grow_host.metal", "-", "yes", 1);
    check_run(host, "grow_host.metal", "0", "no", 0);

    unlink(host);
    unlink(long_body);
    unlink(grown);
    unlink(miss);
    rmdir(directory);
    return failures == 0 ? 0 : 1;
}

int main(void)
{
    if (strcmp(BM_REBUILD_MODE, "kernels") == 0) {
        return run_kernels();
    }
    if (strcmp(BM_REBUILD_MODE, "run") == 0) {
        return run_archives();
    }
    return run_fixture();
}
