// SPDX-License-Identifier: Apache-2.0
#include <dirent.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <baremetal/baremetal.h>

// The scale kernel is the one the machine code tests edit, so this test needs
// its path and the bytes of its float literal 3.14159f.
#ifndef BM_KERNEL_PATH
#define BM_KERNEL_PATH "tests/kernels/scale.metal"
#endif

#define TRUNCATION_STEP 64u
#define FAT_MAGIC 0xcafebabeu
#define METAL_FAT_MAGIC 0xcbfebabeu
#define MH_MAGIC_64 0xfeedfacfu
#define LC_SYMTAB 0x2u
#define LC_SEGMENT_64 0x19u
#define LC_UUID 0x1bu
#define LC_NOTE 0x31u
#define MACH_HEADER_64_SIZE 32u
#define SEGMENT_COMMAND_64_SIZE 72u
#define SECTION_64_SIZE 80u
#define S_ZEROFILL 0x1u
#define LITERAL_3_14159 "\xd0\x0f\x49\x40"

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static void put_be32(unsigned char *at, uint32_t value)
{
    at[0] = (unsigned char)(value >> 24);
    at[1] = (unsigned char)(value >> 16);
    at[2] = (unsigned char)(value >> 8);
    at[3] = (unsigned char)value;
}

static void put_le32(unsigned char *at, uint32_t value)
{
    at[0] = (unsigned char)value;
    at[1] = (unsigned char)(value >> 8);
    at[2] = (unsigned char)(value >> 16);
    at[3] = (unsigned char)(value >> 24);
}

static void put_le64(unsigned char *at, uint64_t value)
{
    put_le32(at, (uint32_t)value);
    put_le32(at + 4, (uint32_t)(value >> 32));
}

static void put_name(unsigned char *at, const char *name)
{
    memset(at, 0, BM_ARCHIVE_NAME_BYTES);
    memcpy(at, name, strlen(name));
}

static unsigned char *read_all(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "cannot read %s\n", path);
        return NULL;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return NULL;
    }
    long length = ftell(file);
    if (length < 0 || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return NULL;
    }

    size_t bytes_size = (size_t)length;
    unsigned char *bytes = malloc(bytes_size > 0 ? bytes_size : 1);
    if (bytes == NULL) {
        fclose(file);
        return NULL;
    }
    if (bytes_size > 0 && fread(bytes, 1, bytes_size, file) != bytes_size) {
        free(bytes);
        fclose(file);
        return NULL;
    }
    fclose(file);
    *size = bytes_size;
    return bytes;
}

// A copy of exactly size bytes. The parser is handed a buffer that ends where
// the image ends, so a check it is missing becomes a read the sanitizer reports
// instead of a read of spare room at the end of a larger copy.
static unsigned char *copy_exact(const unsigned char *bytes, size_t size)
{
    unsigned char *copy = malloc(size > 0 ? size : 1);
    if (copy == NULL) {
        fprintf(stderr, "cannot allocate a %zu-byte copy\n", size);
        exit(EXIT_FAILURE);
    }
    if (size > 0) {
        memcpy(copy, bytes, size);
    }
    return copy;
}

static void write_section(unsigned char *at, const char *name,
                          const char *segment, uint64_t address, uint64_t size,
                          uint32_t offset)
{
    put_name(at, name);
    put_name(at + 16, segment);
    put_le64(at + 32, address);
    put_le64(at + 40, size);
    put_le32(at + 48, offset);
    put_le32(at + 52, 4);
    put_le32(at + 64, 0);
}

static void write_segment(unsigned char *at, const char *name)
{
    put_le32(at, LC_SEGMENT_64);
    put_le32(at + 4, SEGMENT_COMMAND_64_SIZE);
    put_name(at + 8, name);
    put_le64(at + 24, 0x100);
    put_le64(at + 32, 0x100);
    put_le64(at + 40, 0x100);
    put_le64(at + 48, 0x100);
    put_le32(at + 56, 1);
    put_le32(at + 60, 1);
}

// True when the struct holds nothing but the zeroed layout a failure leaves:
// every field clear and gpu_slice at -1, which is what a caller reads to see
// that nothing was parsed.
static int is_zeroed_except_slice(const bm_archive *archive)
{
    if (archive->gpu_slice != -1) {
        return 0;
    }

    bm_archive copy = *archive;
    bm_archive zero;
    memset(&zero, 0, sizeof zero);
    copy.gpu_slice = 0;
    return memcmp(&copy, &zero, sizeof copy) == 0;
}

static unsigned int count_entries(const char *directory)
{
    DIR *dir = opendir(directory);
    if (dir == NULL) {
        fprintf(stderr, "cannot open %s\n", directory);
        exit(EXIT_FAILURE);
    }

    unsigned int entries = 0;
    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        if (strcmp(entry->d_name, ".") != 0 && strcmp(entry->d_name, "..") != 0) {
            entries++;
        }
    }
    closedir(dir);
    return entries;
}

static int holds(const char *path, const void *bytes, size_t size)
{
    size_t read_size = 0;
    unsigned char *read_bytes = read_all(path, &read_size);
    int same = read_bytes != NULL && read_size == size &&
               memcmp(read_bytes, bytes, size) == 0;
    free(read_bytes);
    return same;
}

// Where each field of the well-formed archive below sits, so a case can change
// one of them without counting bytes by hand.
struct synthetic {
    unsigned char *bytes;
    size_t size;
    size_t first_entry;
    size_t gpu_entry;
    size_t slice;
    size_t slice_size;
    size_t ncmds;
    size_t sizeofcmds;
    size_t segment;
    size_t segment_size;
    size_t compute;
    size_t descriptor;
    size_t note;
    size_t symtab;
};

// A fat file with a slice for another target and one GPU slice that carries a
// segment, two sections, a note and a symbol table. Every field the parser
// reads is present, so the cases below cover all of them without a GPU.
static void build_synthetic(struct synthetic *out)
{
    static const size_t gpu_offset = 0x100;
    static const size_t gpu_size = 0x290;
    static const uint32_t commands_size =
        SEGMENT_COMMAND_64_SIZE + 2 * SECTION_64_SIZE + 40 + 24;

    memset(out, 0, sizeof *out);
    out->size = gpu_offset + gpu_size;
    out->bytes = calloc(out->size, 1);
    if (out->bytes == NULL) {
        fprintf(stderr, "cannot build a synthetic archive\n");
        exit(EXIT_FAILURE);
    }

    out->first_entry = 8;
    out->gpu_entry = 8 + 20;
    out->slice = gpu_offset;
    out->slice_size = gpu_size;
    out->ncmds = gpu_offset + 16;
    out->sizeofcmds = gpu_offset + 20;
    out->segment = gpu_offset + MACH_HEADER_64_SIZE;
    out->segment_size = SEGMENT_COMMAND_64_SIZE + 2 * SECTION_64_SIZE;
    out->compute = out->segment + SEGMENT_COMMAND_64_SIZE;
    out->descriptor = out->compute + SECTION_64_SIZE;
    out->note = out->segment + out->segment_size;
    out->symtab = out->note + 40;

    unsigned char *bytes = out->bytes;
    put_be32(bytes, METAL_FAT_MAGIC);
    put_be32(bytes + 4, 2);
    put_be32(bytes + 8, 0x01000007);
    put_be32(bytes + 16, 0x30);
    put_be32(bytes + 20, 0x10);
    put_be32(bytes + 24, 4);
    put_be32(bytes + 28, BM_ARCHIVE_GPU_CPUTYPE);
    put_be32(bytes + 36, (uint32_t)gpu_offset);
    put_be32(bytes + 40, (uint32_t)gpu_size);
    put_be32(bytes + 44, 8);

    unsigned char *slice = bytes + gpu_offset;
    put_le32(slice, MH_MAGIC_64);
    put_le32(slice + 4, BM_ARCHIVE_GPU_CPUTYPE);
    put_le32(slice + 8, 0x1d3);
    put_le32(slice + 12, 0xd);
    put_le32(slice + 16, 3);
    put_le32(slice + 20, commands_size);

    unsigned char *command = bytes + out->segment;
    put_le32(command, LC_SEGMENT_64);
    put_le32(command + 4, out->segment_size);
    put_name(command + 8, "__TEXT");
    put_le64(command + 32, 0x100);
    put_le64(command + 40, 0x148);
    put_le64(command + 48, 0x100);
    put_le32(command + 56, 1);
    put_le32(command + 60, 1);
    put_le32(command + 64, 2);
    write_section(bytes + out->compute, "__compute", "__TEXT", 0x148, 0x80,
                  0x148);
    write_section(bytes + out->descriptor, "__descriptor", "__TEXT", 0x1c8,
                  0x80, 0x1c8);

    command = bytes + out->note;
    put_le32(command, LC_NOTE);
    put_le32(command + 4, 40);
    put_name(command + 8, "AIR_HASHES");
    put_le64(command + 24, 0x248);
    put_le64(command + 32, 0x10);

    command = bytes + out->symtab;
    put_le32(command, LC_SYMTAB);
    put_le32(command + 4, 24);
    put_le32(command + 8, 0x258);
    put_le32(command + 12, 2);
    put_le32(command + 16, 0x278);
    put_le32(command + 20, 0x10);
}

// Parses an exact-size copy of a case and counts it as a failure when the
// parser does not call it malformed.
static void expect_refused(const char *what, const unsigned char *bytes,
                           size_t size)
{
    unsigned char *exact = copy_exact(bytes, size);
    bm_archive archive;
    bm_status status = bm_archive_parse(&archive, exact, size);
    free(exact);

    if (status != BM_ERR_FORMAT) {
        fprintf(stderr, "%s: returned %s, not a malformed binary layout\n",
                what, bm_status_str(status));
        failures++;
    }
}

// Changes one 32-bit or 64-bit field of a fresh copy and expects a refusal.
static void refuse_field(const struct synthetic *s, const char *what,
                         size_t offset, uint64_t value, int width)
{
    unsigned char *bytes = copy_exact(s->bytes, s->size);
    if (width == 8) {
        put_le64(bytes + offset, value);
    } else {
        put_le32(bytes + offset, (uint32_t)value);
    }
    expect_refused(what, bytes, s->size);
    free(bytes);
}

// The same for one big-endian field of a fat arch entry.
static void refuse_entry(const struct synthetic *s, const char *what,
                         size_t offset, uint32_t value)
{
    unsigned char *bytes = copy_exact(s->bytes, s->size);
    put_be32(bytes + offset, value);
    expect_refused(what, bytes, s->size);
    free(bytes);
}

// Every truncation of the file at 64-byte steps, each in a buffer of exactly
// the truncated length.
static void sweep_file_truncations(const unsigned char *bytes, size_t size,
                                   const char *label)
{
    bm_archive archive;
    unsigned int reported = 0;

    for (size_t cut = 0; cut < size; cut += TRUNCATION_STEP) {
        unsigned char *exact = copy_exact(bytes, cut);
        bm_status status = bm_archive_parse(&archive, exact, cut);
        free(exact);
        if (status != BM_ERR_FORMAT) {
            if (reported < 5) {
                fprintf(stderr,
                        "%s: a %zu-byte file returned %s, not a malformed "
                        "binary layout\n",
                        label, cut, bm_status_str(status));
            }
            reported++;
        }
    }

    if (reported != 0) {
        fprintf(stderr, "%s: %u truncations of the file were not rejected\n",
                label, reported);
        failures++;
    }
}

// Every truncation inside the GPU slice, at 64-byte steps. The slice's fat
// entry is rewritten to the cut and the file is cut where the slice ends, so the
// slice ends exactly where its buffer ends and a read past the slice is a read
// the sanitizer sees. Reaching the slice at all is the point: cutting the file
// alone stops at the fat entry check and never parses the slice.
static void sweep_slice_truncations(const unsigned char *bytes, size_t size,
                                    size_t gpu_entry, uint64_t slice_offset,
                                    uint64_t slice_size, const char *label)
{
    bm_archive archive;
    unsigned int reported = 0;

    for (uint64_t cut = 0; cut < slice_size; cut += TRUNCATION_STEP) {
        size_t length = (size_t)slice_offset + (size_t)cut;
        if (length > size) {
            break;
        }
        unsigned char *exact = copy_exact(bytes, length);
        put_be32(exact + gpu_entry + 12, (uint32_t)cut);
        bm_status status = bm_archive_parse(&archive, exact, length);
        free(exact);
        if (status != BM_ERR_FORMAT) {
            if (reported < 5) {
                fprintf(stderr,
                        "%s: a slice cut to %llu bytes returned %s, not a "
                        "malformed binary layout\n",
                        label, (unsigned long long)cut, bm_status_str(status));
            }
            reported++;
        }
    }

    if (reported != 0) {
        fprintf(stderr, "%s: %u cuts inside the slice were not rejected\n",
                label, reported);
        failures++;
    }
}

static void sweep_every_cut(const unsigned char *bytes, size_t size,
                            size_t gpu_entry, uint64_t slice_offset,
                            uint64_t slice_size, const char *label)
{
    sweep_file_truncations(bytes, size, label);
    sweep_slice_truncations(bytes, size, gpu_entry, slice_offset, slice_size,
                            label);
}

// A copy of the synthetic archive whose GPU slice carries only count commands
// of commands_size bytes, so a case can build a layout the standard one has no
// room for, such as two commands of one kind.
static unsigned char *commands_only(const struct synthetic *s, uint32_t count,
                                    uint32_t commands_size)
{
    unsigned char *bytes = copy_exact(s->bytes, s->size);
    memset(bytes + s->segment, 0, s->symtab + 24 - s->segment);
    put_le32(bytes + s->ncmds, count);
    put_le32(bytes + s->sizeofcmds, commands_size);
    return bytes;
}

// One case per check in the walk. Each of them is inside the file and inside the
// slice unless the case is about leaving one of those, so a case fails only when
// the check it is aimed at is gone.
static void check_layout_refusals(const struct synthetic *s)
{
    // A section inside the slice but outside the segment that carries it.
    unsigned char *bytes = copy_exact(s->bytes, s->size);
    put_le64(bytes + s->compute + 40, 0x10);
    put_le32(bytes + s->compute + 48, 0x250);
    expect_refused("a section outside its segment", bytes, s->size);
    free(bytes);

    // A zero fill section has no bytes, so only the slice bound stands between
    // it and a read past the end of the slice.
    bytes = copy_exact(s->bytes, s->size);
    put_le64(bytes + s->compute + 40, 0x100);
    put_le32(bytes + s->compute + 48, 0x280);
    put_le32(bytes + s->compute + 64, S_ZEROFILL);
    expect_refused("a zero fill section outside the slice", bytes, s->size);
    free(bytes);

    // The same with a segment of no size, which skips the cross-check too.
    bytes = copy_exact(s->bytes, s->size);
    put_le64(bytes + s->segment + 48, 0);
    put_le64(bytes + s->compute + 40, 0x100);
    put_le32(bytes + s->compute + 48, 0x280);
    expect_refused("a section outside a segment of no size", bytes, s->size);
    free(bytes);

    refuse_field(s, "a section name that is not its segment's",
                 s->compute + 16, 0, 0);
    // An alignment is a power of two small enough to describe any offset, and
    // nothing in the file says which values the walk may trust.
    refuse_field(s, "a section off its alignment", s->compute + 52, 31, 4);
    bytes = copy_exact(s->bytes, s->size);
    put_le32(bytes + s->compute + 52, 30);
    bm_archive other;
    CHECK(bm_archive_parse(&other, bytes, s->size) == BM_OK);
    free(bytes);

    bytes = copy_exact(s->bytes, s->size);
    put_name(bytes + s->descriptor, "__compute");
    put_name(bytes + s->descriptor + 16, "__TEXT");
    expect_refused("a duplicate section", bytes, s->size);
    free(bytes);

    bytes = copy_exact(s->bytes, s->size);
    put_le64(bytes + s->note + 24, 0x248);
    put_le64(bytes + s->note + 32, 0x100);
    expect_refused("a note outside the slice", bytes, s->size);
    free(bytes);

    refuse_field(s, "a note that starts past the slice", s->note + 24,
                 (uint64_t)1 << 63, 8);
    refuse_field(s, "a symbol table past the slice", s->symtab + 8, 0x280, 4);
    refuse_field(s, "a string table past the slice", s->symtab + 16, 0x288, 4);

    // sizeofcmds on its own needs a command exactly as long as the header
    // claims, so nothing but the check against the slice can refuse it.
    bytes = copy_exact(s->bytes, s->size);
    put_le32(bytes + s->ncmds, 1);
    put_le32(bytes + s->sizeofcmds, 0x400);
    put_le32(bytes + s->segment + 4, 0x400);
    expect_refused("a sizeofcmds past the slice", bytes, s->size);
    free(bytes);
    refuse_field(s, "a command of no size", s->segment + 4, 0, 4);
    refuse_field(s, "a command smaller than its header", s->segment + 4, 4, 4);
    refuse_field(s, "a command past sizeofcmds", s->segment + 4, 0x1000, 4);
    refuse_field(s, "an ncmds larger than the commands it counts", s->ncmds, 20,
                 4);
    refuse_field(s, "an ncmds smaller than the commands it counts", s->ncmds, 2,
                 4);

    // The last command grows by four and sizeofcmds with it, so it still fits
    // the slice and the count still covers it: the only rule left to refuse the
    // walk is that a command is a multiple of eight bytes long. A shorter
    // command is one the size check refuses before that rule is reached.
    bytes = copy_exact(s->bytes, s->size);
    put_le32(bytes + s->symtab + 4, 28);
    put_le32(bytes + s->sizeofcmds, 300);
    expect_refused("a command that is not a multiple of eight", bytes, s->size);
    free(bytes);

    // The same command grown by eight is a length the walk can follow, so the
    // case above fails on the multiple-of-eight rule alone.
    bytes = copy_exact(s->bytes, s->size);
    put_le32(bytes + s->symtab + 4, 32);
    put_le32(bytes + s->sizeofcmds, 304);
    CHECK(bm_archive_parse(&other, bytes, s->size) == BM_OK);
    free(bytes);

    // Two segments carrying one name leave no answer to which one a lookup by
    // name finds, and every archive Metal writes gives each segment its own.
    bytes = commands_only(s, 2, 2 * SEGMENT_COMMAND_64_SIZE);
    write_segment(bytes + s->segment, "__TEXT");
    write_segment(bytes + s->segment + SEGMENT_COMMAND_64_SIZE, "__AIR_DATA");
    CHECK(bm_archive_parse(&other, bytes, s->size) == BM_OK);
    CHECK(other.segment_count == 2);
    free(bytes);

    bytes = commands_only(s, 2, 2 * SEGMENT_COMMAND_64_SIZE);
    write_segment(bytes + s->segment, "__TEXT");
    write_segment(bytes + s->segment + SEGMENT_COMMAND_64_SIZE, "__TEXT");
    expect_refused("a duplicate segment name", bytes, s->size);
    free(bytes);

    // One UUID identifies the compile, and a second leaves no answer to which
    // value a rewrite should carry across.
    bytes = commands_only(s, 1, 24);
    put_le32(bytes + s->segment, LC_UUID);
    put_le32(bytes + s->segment + 4, 24);
    memset(bytes + s->segment + 8, 0x5a, 16);
    CHECK(bm_archive_parse(&other, bytes, s->size) == BM_OK);
    CHECK(other.uuid.present);
    free(bytes);

    bytes = commands_only(s, 2, 48);
    put_le32(bytes + s->segment, LC_UUID);
    put_le32(bytes + s->segment + 4, 24);
    memset(bytes + s->segment + 8, 0x5a, 16);
    put_le32(bytes + s->segment + 24, LC_UUID);
    put_le32(bytes + s->segment + 28, 24);
    memset(bytes + s->segment + 32, 0xa5, 16);
    expect_refused("a second UUID", bytes, s->size);
    free(bytes);

    refuse_entry(s, "a slice across the fat header", s->first_entry + 8, 0);
    refuse_entry(s, "a slice off its alignment", s->first_entry + 8, 0x31);

    // Both slices claim the same bytes, so the only rule that refuses this is
    // the one about slices overlapping each other: each slice is well formed
    // and aligned on its own.
    bytes = copy_exact(s->bytes, s->size);
    put_be32(bytes + s->first_entry + 8, 0x100);
    put_be32(bytes + s->first_entry + 12, 0x290);
    expect_refused("a slice across another slice", bytes, s->size);
    free(bytes);

    refuse_entry(s, "a second slice for the GPU", s->first_entry,
                 BM_ARCHIVE_GPU_CPUTYPE);

    // A zero fill section parses, but it has no bytes to replace.
    bytes = copy_exact(s->bytes, s->size);
    put_le32(bytes + s->descriptor + 48, 0);
    put_le64(bytes + s->descriptor + 40, 0x80);
    put_le32(bytes + s->descriptor + 64, S_ZEROFILL);
    unsigned char *before = copy_exact(bytes, s->size);
    bm_archive archive;
    CHECK(bm_archive_parse(&archive, bytes, s->size) == BM_OK);
    static const unsigned char patch[4] = {0xde, 0xad, 0xbe, 0xef};
    CHECK(bm_archive_patch(&archive, "__TEXT", "__descriptor", 0, patch, 4) ==
          BM_ERR_ARG);
    CHECK(memcmp(bytes, before, s->size) == 0);
    free(before);
    free(bytes);
}

static void check_corruption(const unsigned char *bytes, size_t size,
                             uint64_t slice_offset)
{
    // A fat magic nothing writes, a slice magic that is not 64-bit, no arch
    // entries at all, and an entry that points past the end of the file.
    unsigned char *copy = copy_exact(bytes, size);
    put_be32(copy, 0xdeadbeef);
    expect_refused("a magic nothing writes", copy, size);

    memcpy(copy, bytes, size);
    put_le32(copy + slice_offset, 0xfeedface);
    expect_refused("a slice magic that is not 64-bit", copy, size);

    memcpy(copy, bytes, size);
    put_be32(copy + 4, 0);
    expect_refused("a fat header with no entries", copy, size);

    memcpy(copy, bytes, size);
    put_be32(copy + 8 + 8, 0xfffffff0);
    expect_refused("an entry past the end of the file", copy, size);

    free(copy);
}

static size_t find_all(const unsigned char *bytes, size_t size,
                       const unsigned char *pattern, size_t *offsets,
                       size_t capacity)
{
    size_t found = 0;
    for (size_t i = 0; i + 4 <= size; i++) {
        if (memcmp(bytes + i, pattern, 4) != 0) {
            continue;
        }
        if (found < capacity) {
            offsets[found] = i;
        }
        found++;
    }
    return found;
}

static void check_synthetic(void)
{
    struct synthetic s;
    build_synthetic(&s);

    bm_archive archive;
    CHECK(bm_archive_parse(&archive, s.bytes, s.size) == BM_OK);
    CHECK(archive.slice_count == 2);
    CHECK(archive.gpu_slice == 1);
    CHECK(archive.magic == METAL_FAT_MAGIC);
    CHECK(archive.section_count == 2);
    CHECK(archive.note_count == 1);
    CHECK(archive.symtab.present);
    CHECK(archive.symtab.symbol_count == 2);

    bm_archive_section *compute =
        bm_archive_find_section(&archive, "__TEXT", "__compute");
    CHECK(compute != NULL);
    if (compute != NULL) {
        CHECK(compute->offset == 0x148);
        CHECK(compute->file_offset == 0x100 + 0x148);
        CHECK(compute->size == 0x80);
    }
    CHECK(bm_archive_find_section(&archive, "__TEXT", "__descriptor") != NULL);
    CHECK(bm_archive_find_section(&archive, "__TEXT", "__absent") == NULL);
    CHECK(bm_archive_find_section(&archive, "__ABSENT", "__compute") == NULL);

    // A standard fat magic carries the same entries, so it parses as well.
    unsigned char *standard = copy_exact(s.bytes, s.size);
    bm_archive other;
    put_be32(standard, FAT_MAGIC);
    CHECK(bm_archive_parse(&other, standard, s.size) == BM_OK);
    CHECK(other.magic == FAT_MAGIC);
    CHECK(bm_archive_find_section(&other, "__TEXT", "__compute") != NULL);
    free(standard);

    // The relocation words and the reserved words are read rather than left at
    // zero, because a rewrite has to move them with the bytes they describe.
    unsigned char *relocs = copy_exact(s.bytes, s.size);
    put_le32(relocs + s.compute + 56, 0x70);
    put_le32(relocs + s.compute + 60, 3);
    put_le32(relocs + s.compute + 68, 7);
    put_le32(relocs + s.compute + 72, 8);
    put_le32(relocs + s.compute + 76, 9);
    bm_archive moved_archive;
    CHECK(bm_archive_parse(&moved_archive, relocs, s.size) == BM_OK);
    bm_archive_section *moved =
        bm_archive_find_section(&moved_archive, "__TEXT", "__compute");
    CHECK(moved != NULL);
    if (moved != NULL) {
        CHECK(moved->reloff == 0x70);
        CHECK(moved->nreloc == 3);
        CHECK(moved->reserved1 == 7);
        CHECK(moved->reserved2 == 8);
        CHECK(moved->reserved3 == 9);
    }
    free(relocs);

    static const unsigned char patch[4] = {0xde, 0xad, 0xbe, 0xef};
    CHECK(bm_archive_patch(&archive, "__TEXT", "__compute", 0x40, patch, 4) ==
          BM_OK);
    CHECK(memcmp(s.bytes + 0x100 + 0x148 + 0x40, patch, 4) == 0);
    CHECK(bm_archive_patch(&archive, "__TEXT", "__compute", 0x7e, patch, 4) ==
          BM_ERR_RANGE);
    CHECK(bm_archive_patch(&archive, "__TEXT", "__compute", 0x80, patch, 1) ==
          BM_ERR_RANGE);
    CHECK(bm_archive_patch(&archive, "__TEXT", "__absent", 0, patch, 4) ==
          BM_ERR_ARG);
    CHECK(bm_archive_patch(NULL, "__TEXT", "__compute", 0, patch, 4) ==
          BM_ERR_ARG);
    CHECK(bm_archive_parse(NULL, s.bytes, s.size) == BM_ERR_ARG);

    check_layout_refusals(&s);
    check_corruption(s.bytes, s.size, s.slice);
    sweep_every_cut(s.bytes, s.size, s.gpu_entry, s.slice, s.slice_size,
                    "synthetic");

    free(s.bytes);
}

// A failed parse and a failed open both leave a layout a caller may close, so
// the struct is filled with a byte no valid layout holds before each one.
static void check_zeroed_on_failure(void)
{
    struct synthetic s;
    build_synthetic(&s);

    unsigned char *bad = copy_exact(s.bytes, s.size);
    put_be32(bad, 0xdeadbeef);

    bm_archive archive;
    memset(&archive, 0xa5, sizeof archive);
    CHECK(bm_archive_parse(&archive, bad, s.size) == BM_ERR_FORMAT);
    CHECK(is_zeroed_except_slice(&archive));
    bm_archive_close(&archive);
    CHECK(is_zeroed_except_slice(&archive));
    free(bad);

    memset(&archive, 0xa5, sizeof archive);
    CHECK(bm_archive_parse(&archive, NULL, 0) == BM_ERR_ARG);
    CHECK(is_zeroed_except_slice(&archive));

    char missing[256];
    snprintf(missing, sizeof missing, "/tmp/bm-archive-missing-%d.bin",
             (int)getpid());
    memset(&archive, 0xa5, sizeof archive);
    CHECK(bm_archive_open(missing, &archive) == BM_ERR_READ);
    CHECK(is_zeroed_except_slice(&archive));
    bm_archive_close(&archive);
    CHECK(is_zeroed_except_slice(&archive));

    memset(&archive, 0xa5, sizeof archive);
    CHECK(bm_archive_open("/tmp", &archive) == BM_ERR_READ);
    CHECK(is_zeroed_except_slice(&archive));

    // A missing path is refused before the file is opened, and it is still a
    // layout a caller may close.
    memset(&archive, 0xa5, sizeof archive);
    CHECK(bm_archive_open(NULL, &archive) == BM_ERR_ARG);
    CHECK(is_zeroed_except_slice(&archive));
    bm_archive_close(&archive);
    CHECK(is_zeroed_except_slice(&archive));

    free(s.bytes);
}

// The image is written through a temporary file that is renamed into place: a
// failure part way leaves the target byte for byte as it was and no temporary
// file behind, and a success gives the name a new inode.
static void check_atomic_write(void)
{
    char directory[] = "/tmp/bm-archive-write-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        fprintf(stderr, "cannot create a temporary directory\n");
        exit(EXIT_FAILURE);
    }

    struct synthetic s;
    build_synthetic(&s);
    bm_archive archive;
    CHECK(bm_archive_parse(&archive, s.bytes, s.size) == BM_OK);

    char target[512];
    snprintf(target, sizeof target, "%s/target.bin", directory);

    mode_t mask = umask(0);
    umask(mask);

    static const char old_image[] = "an older archive";
    FILE *file = fopen(target, "wb");
    CHECK(file != NULL);
    if (file != NULL) {
        fputs(old_image, file);
        CHECK(fclose(file) == 0);
    }

    struct stat before;
    CHECK(chmod(target, 0600) == 0);
    CHECK(stat(target, &before) == 0);
    CHECK(bm_archive_write(&archive, target) == BM_OK);
    struct stat after;
    CHECK(stat(target, &after) == 0);
    CHECK(after.st_ino != before.st_ino);
    CHECK(holds(target, s.bytes, s.size));
    // A target that is already there keeps the mode it carries, which a fresh
    // file would not.
    CHECK((after.st_mode & 07777) == 0600);
    CHECK(count_entries(directory) == 1);

    // A target that is not there gets the mode a plain create would, so the
    // process umask decides it and no temporary file's mode survives.
    char fresh[512];
    snprintf(fresh, sizeof fresh, "%s/fresh.bin", directory);
    CHECK(bm_archive_write(&archive, fresh) == BM_OK);
    CHECK(stat(fresh, &after) == 0);
    CHECK((after.st_mode & 07777) == (0666 & ~mask));
    CHECK(holds(fresh, s.bytes, s.size));
    CHECK(count_entries(directory) == 2);

    // A base name with no room left for a suffix is still written, because the
    // temporary file falls back to a name of its own in the same directory.
    char long_path[512];
    char long_name[251];
    memset(long_name, 'n', sizeof long_name - 1);
    long_name[sizeof long_name - 1] = '\0';
    snprintf(long_path, sizeof long_path, "%s/%s", directory, long_name);
    CHECK(bm_archive_write(&archive, long_path) == BM_OK);
    CHECK(holds(long_path, s.bytes, s.size));
    CHECK(count_entries(directory) == 3);

    // A device is refused rather than replaced by a regular file.
    CHECK(bm_archive_write(&archive, "/dev/null") == BM_ERR_WRITE);

    // A target that is there and is not a regular file is refused before a
    // temporary file is made, so a pipe stays a pipe and nothing is left beside
    // it.
    char fifo[512];
    snprintf(fifo, sizeof fifo, "%s/pipe", directory);
    CHECK(mkfifo(fifo, 0600) == 0);
    CHECK(bm_archive_write(&archive, fifo) == BM_ERR_WRITE);
    struct stat fifo_status;
    CHECK(stat(fifo, &fifo_status) == 0);
    CHECK(S_ISFIFO(fifo_status.st_mode));
    CHECK(count_entries(directory) == 4);

    // A write that stops part way leaves the target alone. Lowering the file
    // size limit makes the write fail the way a full disk would, so no fixture
    // is needed to reach a failure in the middle of one write.
    char kept[512];
    snprintf(kept, sizeof kept, "%s/kept.bin", directory);
    file = fopen(kept, "wb");
    CHECK(file != NULL);
    if (file != NULL) {
        fputs(old_image, file);
        CHECK(fclose(file) == 0);
    }

    struct rlimit original;
    if (getrlimit(RLIMIT_FSIZE, &original) == 0 &&
        (original.rlim_cur == RLIM_INFINITY || original.rlim_cur > 512)) {
        struct sigaction ignore;
        struct sigaction previous;
        memset(&ignore, 0, sizeof ignore);
        ignore.sa_handler = SIG_IGN;
        // A write past the limit raises a signal that would end this process
        // before the library is handed the error.
        CHECK(sigaction(SIGXFSZ, &ignore, &previous) == 0);

        struct rlimit small = original;
        small.rlim_cur = 512;
        if (setrlimit(RLIMIT_FSIZE, &small) == 0) {
            bm_status status = bm_archive_write(&archive, kept);
            // The limit is restored before anything else is written, because it
            // covers every file this process writes, its own output included.
            CHECK(setrlimit(RLIMIT_FSIZE, &original) == 0);
            CHECK(status == BM_ERR_WRITE);
        }
        CHECK(sigaction(SIGXFSZ, &previous, NULL) == 0);
        CHECK(holds(kept, old_image, sizeof old_image - 1));
        CHECK(count_entries(directory) == 5);
    }

    free(s.bytes);
    unlink(target);
    unlink(fresh);
    unlink(long_path);
    unlink(fifo);
    unlink(kept);
    rmdir(directory);
}

// The archive a compile of the kernel in this tree produces, swept the same way
// as the synthetic one. This is the image the parser really meets.
static void check_real_archive(void)
{
    char directory[] = "/tmp/bm-archive-sweep-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        fprintf(stderr, "cannot create a temporary directory\n");
        exit(EXIT_FAILURE);
    }

    char path[256];
    snprintf(path, sizeof path, "%s/scale.bin", directory);

    char message[256];
    bm_status status = bm_archive_compile(BM_KERNEL_PATH, "scale", path, message,
                                          sizeof message);
    CHECK(status == BM_OK);
    if (status != BM_OK) {
        fprintf(stderr, "compile: %s\n", message);
        rmdir(directory);
        return;
    }

    size_t size = 0;
    unsigned char *bytes = read_all(path, &size);
    CHECK(bytes != NULL);
    if (bytes == NULL) {
        unlink(path);
        rmdir(directory);
        return;
    }

    bm_archive archive;
    CHECK(bm_archive_parse(&archive, bytes, size) == BM_OK);
    CHECK(archive.gpu_slice >= 0);
    if (archive.gpu_slice >= 0) {
        const bm_archive_slice *slice =
            &archive.slices[(uint32_t)archive.gpu_slice];
        CHECK(archive.magic == METAL_FAT_MAGIC);
        CHECK(archive.uuid.present);
        CHECK(archive.section_count >= 1);
        CHECK(archive.note_count >= 1);

        size_t gpu_entry = archive.fat_entries_offset +
                           (size_t)archive.gpu_slice * 20;
        sweep_every_cut(bytes, size, gpu_entry, slice->offset, slice->size,
                        "scale.bin");
        check_corruption(bytes, size, slice->offset);
    }

    free(bytes);
    unlink(path);
    rmdir(directory);
}

static void check_hardware(void)
{
    char directory[] = "/tmp/bm-archive-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        fprintf(stderr, "cannot create a temporary directory\n");
        exit(EXIT_FAILURE);
    }

    char original_path[256];
    char patched_path[256];
    snprintf(original_path, sizeof original_path, "%s/scale.bin", directory);
    snprintf(patched_path, sizeof patched_path, "%s/patched.bin", directory);

    char message[256];
    bm_status status = bm_archive_compile(BM_KERNEL_PATH, "scale", original_path,
                                          message, sizeof message);
    CHECK(status == BM_OK);
    if (status != BM_OK) {
        fprintf(stderr, "compile: %s\n", message);
        return;
    }

    bm_archive archive;
    CHECK(bm_archive_open(original_path, &archive) == BM_OK);
    CHECK(archive.gpu_slice >= 0);
    if (archive.gpu_slice < 0) {
        bm_archive_close(&archive);
        return;
    }

    const bm_archive_slice *slice = &archive.slices[(uint32_t)archive.gpu_slice];
    uint64_t slice_offset = slice->offset;
    CHECK(slice->cputype == BM_ARCHIVE_GPU_CPUTYPE);
    CHECK(slice->offset + slice->size <= archive.size);

    static const char *const wanted[] = {"__reflection", "__compute",
                                         "__descriptor", "__metallib"};
    bm_archive_section *compute = NULL;
    for (size_t i = 0; i < sizeof wanted / sizeof wanted[0]; i++) {
        bm_archive_section *section =
            bm_archive_find_section(&archive, "__TEXT", wanted[i]);
        CHECK(section != NULL);
        if (section == NULL) {
            continue;
        }
        CHECK(section->offset + section->size <= slice->size);
        if (strcmp(wanted[i], "__compute") == 0) {
            compute = section;
        }
    }
    CHECK(compute != NULL);
    CHECK(compute->reloff == 0);
    CHECK(compute->nreloc == 0);
    // A patch writes into the image the archive owns, and closing the archive
    // clears the parse, so the numbers the comparison needs are kept here.
    uint64_t compute_offset = compute != NULL ? compute->file_offset : 0;
    uint64_t compute_size = compute != NULL ? compute->size : 0;

    int has_hashes = 0;
    for (uint32_t i = 0; i < archive.note_count; i++) {
        CHECK(archive.notes[i].offset + archive.notes[i].size <= slice->size);
        if (strcmp(archive.notes[i].owner, "AIR_HASHES") == 0) {
            has_hashes = 1;
        }
    }
    CHECK(has_hashes);

    size_t original_size = 0;
    unsigned char *original = read_all(original_path, &original_size);
    CHECK(original != NULL);

    if (original != NULL && compute != NULL) {
        CHECK(compute_size >= 8);
        CHECK(original_size == archive.size);

        size_t offsets[8];
        size_t hits = find_all(original + compute_offset, compute_size,
                               (const unsigned char *)LITERAL_3_14159, offsets,
                               8);
        CHECK(hits == 1);

        uint64_t at = compute_size / 2;
        static const unsigned char patch[4] = {0x0d, 0xf0, 0xad, 0xba};
        CHECK(bm_archive_patch(&archive, "__TEXT", "__compute", at, patch, 4) ==
              BM_OK);
        CHECK(bm_archive_write(&archive, patched_path) == BM_OK);
        bm_archive_close(&archive);

        size_t patched_size = 0;
        unsigned char *patched = read_all(patched_path, &patched_size);
        CHECK(patched != NULL);
        if (patched != NULL) {
            CHECK(patched_size == original_size);
            size_t differing = 0;
            int outside = 0;
            for (size_t i = 0; i < original_size && i < patched_size; i++) {
                if (original[i] == patched[i]) {
                    continue;
                }
                differing++;
                if (i < compute_offset || i >= compute_offset + compute_size) {
                    outside++;
                }
            }
            CHECK(differing == 4);
            CHECK(outside == 0);
            CHECK(memcmp(patched + compute_offset + at, patch, 4) == 0);
            free(patched);
        }
        unlink(patched_path);
    }

    // A patch that would run past the section end leaves the image untouched.
    CHECK(bm_archive_open(original_path, &archive) == BM_OK);
    bm_archive_section *reopened =
        bm_archive_find_section(&archive, "__TEXT", "__compute");
    CHECK(reopened != NULL);
    if (reopened != NULL) {
        static const unsigned char patch[4] = {1, 2, 3, 4};
        CHECK(bm_archive_patch(&archive, "__TEXT", "__compute",
                               reopened->size - 2, patch, 4) == BM_ERR_RANGE);
        CHECK(original != NULL &&
              memcmp(archive.bytes, original, archive.size) == 0);
    }
    CHECK(bm_archive_patch(&archive, "__TEXT", "__absent", 0, "x", 1) ==
          BM_ERR_ARG);
    bm_archive_close(&archive);

    if (original != NULL) {
        bm_archive full;
        unsigned char *bytes = copy_exact(original, original_size);
        CHECK(bm_archive_parse(&full, bytes, original_size) == BM_OK);
        if (full.gpu_slice >= 0) {
            uint32_t gpu = (uint32_t)full.gpu_slice;
            size_t gpu_entry = full.fat_entries_offset + (size_t)gpu * 20;
            sweep_every_cut(original, original_size, gpu_entry,
                            full.slices[gpu].offset, full.slices[gpu].size,
                            "scale.bin");
        }
        free(bytes);
        check_corruption(original, original_size, slice_offset);
        free(original);
    }

    unlink(original_path);
    rmdir(directory);
}

int main(int argc, char **argv)
{
    // The synthetic cases and the writer need no hardware, so they run wherever
    // the tests are built; the archive a compile produces needs the GPU.
    if (argc > 1 && strcmp(argv[1], "sweep") == 0) {
        check_synthetic();
        check_zeroed_on_failure();
        check_atomic_write();
    } else {
        check_hardware();
        check_real_archive();
    }

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
