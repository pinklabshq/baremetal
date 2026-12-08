// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <mach-o/fat.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>

#include <baremetal/archive.h>

// The fat header holds two 32-bit fields, and each arch entry after it holds
// five, all in big-endian order. The slice a load happens from is a little
// endian Mach-O image, because every Apple Silicon process is.
//
// Metal writes 0xcbfebabe where a fat file carries FAT_MAGIC, and lipo refuses
// that magic while otool reads the slice it holds without complaint. The
// entries after it are the standard ones, so both magics are read.
#define ARCHIVE_FAT_MAGIC 0xcbfebabeu
#define FAT_ENTRY_SIZE 20u
#define MACH_HEADER_64_SIZE 32u
#define SEGMENT_COMMAND_64_SIZE 72u
#define SECTION_64_SIZE 80u
#define NOTE_COMMAND_SIZE 40u
#define SYMTAB_COMMAND_SIZE 24u
#define UUID_COMMAND_SIZE 24u
#define NLIST_64_SIZE 16u
#define METALLIB_HEADER_SIZE 24u
#define SECTION_TYPE_MASK 0xffu
#define SECTION_TYPE_ZEROFILL 0x1u
#define SECTION_TYPE_GB_ZEROFILL 0xcu
#define SECTION_TYPE_THREAD_LOCAL_ZEROFILL 0x12u
#define MAX_ALIGNMENT_EXPONENT 30u
#define MAX_TEMP_ATTEMPTS 100u

static uint32_t read_be32(const unsigned char *at)
{
    return ((uint32_t)at[0] << 24) | ((uint32_t)at[1] << 16) |
           ((uint32_t)at[2] << 8) | (uint32_t)at[3];
}

static uint32_t read_le32(const unsigned char *at)
{
    return ((uint32_t)at[3] << 24) | ((uint32_t)at[2] << 16) |
           ((uint32_t)at[1] << 8) | (uint32_t)at[0];
}

static uint64_t read_le64(const unsigned char *at)
{
    return (uint64_t)read_le32(at + 4) << 32 | (uint64_t)read_le32(at);
}

// True when size bytes at offset stay inside limit. The subtraction form is
// safe when offset itself is past limit, which makes every read a check first.
static int range_fits(uint64_t offset, uint64_t size, uint64_t limit)
{
    return offset <= limit && size <= limit - offset;
}

static void copy_name(char *out, const unsigned char *in)
{
    memcpy(out, in, BM_ARCHIVE_NAME_BYTES);
    out[BM_ARCHIVE_NAME_BYTES] = '\0';
}

// A section whose type is a zero fill form has no bytes in the file, so its
// offset says nothing about where it lives.
static int section_has_bytes(uint32_t flags)
{
    uint32_t type = flags & SECTION_TYPE_MASK;

    return type != SECTION_TYPE_ZEROFILL && type != SECTION_TYPE_GB_ZEROFILL &&
           type != SECTION_TYPE_THREAD_LOCAL_ZEROFILL;
}

// A strict walk is the one every archive gets. The object image inside
// __compute names each section after a segment of its own while its one
// segment command is unnamed, and its later sections sit past that command's
// file range, so a walk of that image skips those two rules.
static bm_status parse_slice(bm_archive *archive, const bm_archive_slice *slice,
                             int strict)
{
    const unsigned char *mach = archive->bytes + slice->offset;
    uint64_t limit = slice->size;

    if (limit < MACH_HEADER_64_SIZE || read_le32(mach) != MH_MAGIC_64) {
        return BM_ERR_FORMAT;
    }
    if (read_le32(mach + 4) != slice->cputype) {
        return BM_ERR_FORMAT;
    }

    archive->header.filetype = read_le32(mach + 12);
    archive->header.command_count = read_le32(mach + 16);
    archive->header.commands_size = read_le32(mach + 20);
    archive->header.flags = read_le32(mach + 24);
    archive->header.file_offset = slice->offset;
    archive->header.commands_offset = MACH_HEADER_64_SIZE;

    if (!range_fits(MACH_HEADER_64_SIZE, archive->header.commands_size, limit)) {
        return BM_ERR_FORMAT;
    }

    uint64_t commands_end = MACH_HEADER_64_SIZE + archive->header.commands_size;
    uint64_t at = MACH_HEADER_64_SIZE;

    for (uint32_t i = 0; i < archive->header.command_count; i++) {
        if (!range_fits(at, 8, commands_end)) {
            return BM_ERR_FORMAT;
        }

        const unsigned char *command = mach + at;
        uint32_t kind = read_le32(command);
        uint32_t command_size = read_le32(command + 4);

        if (command_size < 8 || command_size % 8 != 0 ||
            !range_fits(at, command_size, commands_end)) {
            return BM_ERR_FORMAT;
        }

        if (kind == LC_SEGMENT_64) {
            if (command_size < SEGMENT_COMMAND_64_SIZE) {
                return BM_ERR_FORMAT;
            }
            if (archive->segment_count == BM_ARCHIVE_MAX_SEGMENTS) {
                return BM_ERR_UNSUPPORTED;
            }

            bm_archive_segment *segment =
                &archive->segments[archive->segment_count];
            memset(segment, 0, sizeof *segment);
            copy_name(segment->name, command + 8);
            // A lookup by name expects one segment per name, so a second
            // command carrying a name already read is a layout the walk cannot
            // report without dropping one of them.
            for (uint32_t p = 0; p < archive->segment_count; p++) {
                if (strcmp(archive->segments[p].name, segment->name) == 0) {
                    return BM_ERR_FORMAT;
                }
            }
            segment->vmaddr = read_le64(command + 24);
            segment->vmsize = read_le64(command + 32);
            segment->offset = read_le64(command + 40);
            segment->size = read_le64(command + 48);
            segment->maxprot = read_le32(command + 56);
            segment->initprot = read_le32(command + 60);
            segment->section_count = read_le32(command + 64);
            segment->flags = read_le32(command + 68);
            segment->command_offset = at;

            uint64_t sections_size =
                (uint64_t)segment->section_count * SECTION_64_SIZE;
            if (!range_fits(SEGMENT_COMMAND_64_SIZE, sections_size,
                            command_size)) {
                return BM_ERR_FORMAT;
            }
            if (!range_fits(segment->offset, segment->size, limit)) {
                return BM_ERR_FORMAT;
            }
            if (archive->section_count + segment->section_count >
                BM_ARCHIVE_MAX_SECTIONS) {
                return BM_ERR_UNSUPPORTED;
            }

            uint32_t segment_index = archive->segment_count++;
            for (uint32_t s = 0; s < segment->section_count; s++) {
                const unsigned char *header =
                    command + SEGMENT_COMMAND_64_SIZE + (uint64_t)s * SECTION_64_SIZE;
                bm_archive_section *section =
                    &archive->sections[archive->section_count];
                memset(section, 0, sizeof *section);

                copy_name(section->name, header);
                copy_name(section->segment, header + 16);
                // A section belongs to the segment whose command carries it,
                // and a lookup by name expects the two to agree.
                if (strict && strcmp(section->segment, segment->name) != 0) {
                    return BM_ERR_FORMAT;
                }
                for (uint32_t p = 0; p < archive->section_count; p++) {
                    const bm_archive_section *other = &archive->sections[p];
                    if (strcmp(other->name, section->name) == 0 &&
                        strcmp(other->segment, section->segment) == 0) {
                        return BM_ERR_FORMAT;
                    }
                }
                section->address = read_le64(header + 32);
                section->size = read_le64(header + 40);
                section->offset = read_le32(header + 48);
                section->align = read_le32(header + 52);
                section->reloff = read_le32(header + 56);
                section->nreloc = read_le32(header + 60);
                section->flags = read_le32(header + 64);
                section->reserved1 = read_le32(header + 68);
                section->reserved2 = read_le32(header + 72);
                section->reserved3 = read_le32(header + 76);
                section->segment_index = segment_index;
                section->header_offset = at + SEGMENT_COMMAND_64_SIZE +
                                         (uint64_t)s * SECTION_64_SIZE;

                if (section->align > MAX_ALIGNMENT_EXPONENT) {
                    return BM_ERR_FORMAT;
                }
                if (!range_fits(section->offset, section->size, limit)) {
                    return BM_ERR_FORMAT;
                }
                if (strict && section_has_bytes(section->flags) &&
                    segment->size > 0) {
                    if (section->offset < segment->offset ||
                        !range_fits(section->offset - segment->offset,
                                    section->size, segment->size)) {
                        return BM_ERR_FORMAT;
                    }
                }

                section->file_offset = slice->offset + section->offset;
                archive->section_count++;
            }
        } else if (kind == LC_NOTE) {
            if (command_size < NOTE_COMMAND_SIZE) {
                return BM_ERR_FORMAT;
            }
            if (archive->note_count == BM_ARCHIVE_MAX_NOTES) {
                return BM_ERR_UNSUPPORTED;
            }

            bm_archive_note *note = &archive->notes[archive->note_count];
            memset(note, 0, sizeof *note);
            copy_name(note->owner, command + 8);
            note->offset = read_le64(command + 24);
            note->size = read_le64(command + 32);
            note->command_offset = at;

            if (!range_fits(note->offset, note->size, limit)) {
                return BM_ERR_FORMAT;
            }

            note->file_offset = slice->offset + note->offset;
            archive->note_count++;
        } else if (kind == LC_SYMTAB) {
            if (command_size < SYMTAB_COMMAND_SIZE) {
                return BM_ERR_FORMAT;
            }

            bm_archive_symtab *symtab = &archive->symtab;
            memset(symtab, 0, sizeof *symtab);
            symtab->present = 1;
            symtab->offset = read_le32(command + 8);
            symtab->symbol_count = read_le32(command + 12);
            symtab->string_offset = read_le32(command + 16);
            symtab->string_size = read_le32(command + 20);
            symtab->command_offset = at;

            if (!range_fits(symtab->offset,
                            (uint64_t)symtab->symbol_count * NLIST_64_SIZE,
                            limit) ||
                !range_fits(symtab->string_offset, symtab->string_size,
                            limit)) {
                return BM_ERR_FORMAT;
            }
        } else if (kind == LC_UUID) {
            if (command_size < UUID_COMMAND_SIZE) {
                return BM_ERR_FORMAT;
            }
            // One UUID identifies the compile that produced the slice, and a
            // second leaves no answer to which value a rewrite should carry.
            if (archive->uuid.present) {
                return BM_ERR_FORMAT;
            }

            archive->uuid.present = 1;
            memcpy(archive->uuid.bytes, command + 8, sizeof archive->uuid.bytes);
            archive->uuid.command_offset = at;
        }

        at += command_size;
    }

    // sizeofcmds covers exactly the commands it declares, so a gap after the
    // last one is a length the walk cannot account for.
    if (at != commands_end) {
        return BM_ERR_FORMAT;
    }

    return BM_OK;
}

static bm_status parse_image(bm_archive *archive, unsigned char *bytes,
                             size_t size)
{
    archive->bytes = bytes;
    archive->size = size;
    archive->gpu_slice = -1;

    uint32_t magic = size < 8 ? 0 : read_be32(bytes);
    if (magic != FAT_MAGIC && magic != ARCHIVE_FAT_MAGIC) {
        return BM_ERR_FORMAT;
    }
    archive->magic = magic;
    archive->fat_entries_offset = 8;

    uint32_t count = read_be32(bytes + 4);
    if (count == 0 || !range_fits(8, (uint64_t)count * FAT_ENTRY_SIZE, size)) {
        return BM_ERR_FORMAT;
    }
    if (count > BM_ARCHIVE_MAX_SLICES) {
        return BM_ERR_UNSUPPORTED;
    }
    uint64_t slices_start = 8 + (uint64_t)count * FAT_ENTRY_SIZE;

    for (uint32_t i = 0; i < count; i++) {
        const unsigned char *entry = bytes + 8 + (uint64_t)i * FAT_ENTRY_SIZE;
        bm_archive_slice *slice = &archive->slices[i];

        slice->cputype = read_be32(entry);
        slice->cpusubtype = read_be32(entry + 4);
        slice->offset = read_be32(entry + 8);
        slice->size = read_be32(entry + 12);
        slice->align = read_be32(entry + 16);

        if (slice->align > MAX_ALIGNMENT_EXPONENT) {
            return BM_ERR_FORMAT;
        }
        // A slice starts after the entries that point at it, at the alignment
        // its record declares, because a loader maps it where that says.
        if (slice->offset < slices_start ||
            slice->offset % ((uint64_t)1 << slice->align) != 0) {
            return BM_ERR_FORMAT;
        }
        if (!range_fits(slice->offset, slice->size, size)) {
            return BM_ERR_FORMAT;
        }

        archive->slice_count++;
    }

    for (uint32_t i = 0; i < archive->slice_count; i++) {
        for (uint32_t j = i + 1; j < archive->slice_count; j++) {
            const bm_archive_slice *a = &archive->slices[i];
            const bm_archive_slice *b = &archive->slices[j];
            if (a->offset < b->offset + b->size &&
                b->offset < a->offset + a->size) {
                return BM_ERR_FORMAT;
            }
        }
    }

    for (uint32_t i = 0; i < archive->slice_count; i++) {
        if (archive->slices[i].cputype == BM_ARCHIVE_GPU_CPUTYPE) {
            // Two slices for one machine type leave no answer to which of them
            // runs, so the file is refused rather than decided by position.
            if (archive->gpu_slice >= 0) {
                return BM_ERR_FORMAT;
            }
            archive->gpu_slice = (int)i;
        }
    }

    if (archive->gpu_slice < 0) {
        return BM_OK;
    }

    return parse_slice(archive, &archive->slices[(uint32_t)archive->gpu_slice],
                       1);
}

bm_status bm_archive_parse(bm_archive *archive, unsigned char *bytes,
                           size_t size)
{
    if (archive == NULL) {
        return BM_ERR_ARG;
    }

    memset(archive, 0, sizeof *archive);
    archive->gpu_slice = -1;
    if (bytes == NULL) {
        return BM_ERR_ARG;
    }

    bm_status status = parse_image(archive, bytes, size);
    if (status != BM_OK) {
        memset(archive, 0, sizeof *archive);
        archive->gpu_slice = -1;
    }
    return status;
}

bm_status bm_archive_open(const char *path, bm_archive *archive)
{
    if (archive == NULL) {
        return BM_ERR_ARG;
    }
    // Every way out of here leaves a layout a caller may hand to close: nothing
    // it holds can be mistaken for bytes this call owns.
    memset(archive, 0, sizeof *archive);
    archive->gpu_slice = -1;
    if (path == NULL) {
        return BM_ERR_ARG;
    }

    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return BM_ERR_READ;
    }

    // Each way the read can fail leaves its own error number, and a caller that
    // prints it can say whether the path is missing, a directory, or refused.
    // The calls that release the file come after the number is copied out, so
    // none of them can overwrite it.
    int error = 0;
    unsigned char *bytes = NULL;
    size_t size = 0;
    long length = -1;
    if (fseek(file, 0, SEEK_END) == 0) {
        length = ftell(file);
    }
    if (length < 0 || fseek(file, 0, SEEK_SET) != 0) {
        error = errno;
    } else {
        size = (size_t)length;
        bytes = malloc(size > 0 ? size : 1);
        if (bytes == NULL) {
            error = ENOMEM;
        } else if (size > 0) {
            // A short read that sets no error number says nothing about why it
            // stopped, so a number left over from an earlier call cannot stand
            // in for one.
            errno = 0;
            if (fread(bytes, 1, size, file) != size) {
                error = errno != 0 ? errno : EIO;
                free(bytes);
                bytes = NULL;
            }
        }
    }
    fclose(file);

    if (bytes == NULL) {
        errno = error;
        return BM_ERR_READ;
    }

    bm_status status = bm_archive_parse(archive, bytes, size);
    if (status != BM_OK) {
        free(bytes);
        return status;
    }
    archive->owns_bytes = 1;
    return BM_OK;
}

void bm_archive_close(bm_archive *archive)
{
    if (archive == NULL) {
        return;
    }
    if (archive->owns_bytes) {
        free(archive->bytes);
    }
    memset(archive, 0, sizeof *archive);
    archive->gpu_slice = -1;
}

bm_archive_section *bm_archive_find_section(bm_archive *archive,
                                            const char *segment,
                                            const char *name)
{
    if (archive == NULL || segment == NULL || name == NULL) {
        return NULL;
    }

    for (uint32_t i = 0; i < archive->section_count; i++) {
        bm_archive_section *section = &archive->sections[i];
        if (strcmp(section->segment, segment) == 0 &&
            strcmp(section->name, name) == 0) {
            return section;
        }
    }
    return NULL;
}

bm_status bm_archive_patch(bm_archive *archive, const char *segment,
                           const char *name, uint64_t offset,
                           const void *bytes, size_t size)
{
    if (archive == NULL || segment == NULL || name == NULL || bytes == NULL) {
        return BM_ERR_ARG;
    }

    bm_archive_section *section = bm_archive_find_section(archive, segment, name);
    if (section == NULL) {
        return BM_ERR_ARG;
    }
    // A zero fill section has no bytes in the file, and its offset says nothing
    // about where they would be, so there is nothing to replace.
    if (!section_has_bytes(section->flags)) {
        return BM_ERR_ARG;
    }
    if (!range_fits(offset, size, section->size)) {
        return BM_ERR_RANGE;
    }
    if (!range_fits(section->file_offset + offset, size, archive->size)) {
        return BM_ERR_RANGE;
    }

    memcpy(archive->bytes + section->file_offset + offset, bytes, size);
    return BM_OK;
}

// A temporary name in the target's own directory, because a rename lands on the
// target only within one file system. A base name with no room left for a suffix
// falls back to a name of this process's own, still in that directory, so a long
// target name is no reason to refuse the write.
static int make_temp_name(const char *path, unsigned attempt, char *out,
                          size_t capacity)
{
    const char *base = strrchr(path, '/');
    base = base == NULL ? path : base + 1;
    size_t directory_length = (size_t)(base - path);

    char suffix[32];
    int suffix_length =
        snprintf(suffix, sizeof suffix, ".%d-%u", (int)getpid(), attempt);
    if (suffix_length < 0) {
        return 0;
    }

    int written;
    if (strlen(base) + (size_t)suffix_length <= NAME_MAX) {
        written = snprintf(out, capacity, "%s%s", path, suffix);
    } else {
        written = snprintf(out, capacity, "%.*s.bm-%d-%u", (int)directory_length,
                           path, (int)getpid(), attempt);
    }
    return written >= 0 && (size_t)written < capacity;
}

bm_status bm_archive_write(const bm_archive *archive, const char *path)
{
    if (archive == NULL || archive->bytes == NULL || path == NULL) {
        return BM_ERR_ARG;
    }

    // A serialized archive is a regular file, so a device such as /dev/stdout is
    // refused rather than replaced by something that reads back differently.
    struct stat existing;
    int target_exists = stat(path, &existing) == 0;
    if (target_exists && !S_ISREG(existing.st_mode)) {
        return BM_ERR_WRITE;
    }

    // The image lands beside the target and is renamed over it, so a write that
    // stops part way leaves the file that was there intact and no half image
    // behind: a rename is the one step that either happened or did not.
    size_t capacity = strlen(path) + sizeof ".4294967296-4294967295";
    char *temp = malloc(capacity);
    if (temp == NULL) {
        return BM_ERR_WRITE;
    }

    int descriptor = -1;
    for (unsigned attempt = 0; attempt < MAX_TEMP_ATTEMPTS; attempt++) {
        if (!make_temp_name(path, attempt, temp, capacity)) {
            break;
        }
        // The file is created with 0666 and the process umask decides the mode,
        // the way a plain create would. Reading the umask would mean setting it
        // for a moment, which any other thread that creates a file would see.
        descriptor = open(temp, O_WRONLY | O_CREAT | O_EXCL, 0666);
        if (descriptor >= 0 || errno != EEXIST) {
            break;
        }
    }
    if (descriptor < 0) {
        free(temp);
        return BM_ERR_WRITE;
    }

    // Replacing an archive keeps the permissions the file already had, so a
    // patched copy is no more readable than the one it came from.
    if (target_exists && fchmod(descriptor, existing.st_mode & 07777) != 0) {
        close(descriptor);
        unlink(temp);
        free(temp);
        return BM_ERR_WRITE;
    }

    FILE *file = fdopen(descriptor, "wb");
    int failed = file == NULL;
    if (file == NULL) {
        close(descriptor);
    } else {
        size_t written = fwrite(archive->bytes, 1, archive->size, file);
        if (written != archive->size || ferror(file) || fflush(file) != 0) {
            failed = 1;
        } else if (fsync(descriptor) != 0) {
            // The rename below is the moment the new image becomes the target,
            // so its bytes reach the medium before that moment.
            failed = 1;
        }
        if (fclose(file) != 0) {
            failed = 1;
        }
    }
    if (failed || rename(temp, path) != 0) {
        unlink(temp);
        free(temp);
        return BM_ERR_WRITE;
    }

    free(temp);
    return BM_OK;
}

static void write_le32(unsigned char *at, uint32_t value)
{
    at[0] = (unsigned char)value;
    at[1] = (unsigned char)(value >> 8);
    at[2] = (unsigned char)(value >> 16);
    at[3] = (unsigned char)(value >> 24);
}

static void write_le64(unsigned char *at, uint64_t value)
{
    write_le32(at, (uint32_t)value);
    write_le32(at + 4, (uint32_t)(value >> 32));
}

static void write_be32(unsigned char *at, uint32_t value)
{
    at[0] = (unsigned char)(value >> 24);
    at[1] = (unsigned char)(value >> 16);
    at[2] = (unsigned char)(value >> 8);
    at[3] = (unsigned char)value;
}

static uint64_t align_up(uint64_t value, uint32_t align)
{
    uint64_t step = (uint64_t)1 << align;
    return (value + step - 1) & ~(step - 1);
}

// The largest alignment, up to natural, that offset already has. A Mach-O
// image may place an item below its declared alignment, as the image inside
// __compute does with __text, and a rebuild keeps what the file has.
static uint32_t held_alignment(uint32_t natural, uint64_t offset)
{
    uint32_t align = natural;
    while (align > 0 && offset % ((uint64_t)1 << align) != 0) {
        align--;
    }
    return align;
}

static int all_zero(const unsigned char *bytes, uint64_t size)
{
    for (uint64_t i = 0; i < size; i++) {
        if (bytes[i] != 0) {
            return 0;
        }
    }
    return 1;
}

// Every load command Metal writes into a slice, either inside __compute or
// around it. A rebuild has to rewrite each file offset a command holds, so a
// command it does not know is refused rather than carried with a stale offset.
static bm_status check_commands(const unsigned char *mach,
                                const bm_archive_header *header)
{
    uint64_t at = MACH_HEADER_64_SIZE;

    for (uint32_t i = 0; i < header->command_count; i++) {
        uint32_t kind = read_le32(mach + at);
        uint32_t command_size = read_le32(mach + at + 4);

        switch (kind) {
        case LC_SEGMENT_64:
        case LC_NOTE:
        case LC_SYMTAB:
        case LC_UUID:
        case LC_BUILD_VERSION:
            break;
        case LC_DYSYMTAB:
            // The symbol ranges it holds are indices, which a rebuild keeps,
            // but its six tables are file offsets. Metal leaves them empty.
            if (command_size < sizeof(struct dysymtab_command)) {
                return BM_ERR_FORMAT;
            }
            for (uint32_t field = 32; field < 80; field += 8) {
                if (read_le32(mach + at + field) != 0 ||
                    read_le32(mach + at + field + 4) != 0) {
                    return BM_ERR_UNSUPPORTED;
                }
            }
            break;
        default:
            return BM_ERR_UNSUPPORTED;
        }
        at += command_size;
    }
    return BM_OK;
}

static bm_status add_item(bm_archive_items *items, bm_archive_item_kind kind,
                          uint32_t index, uint64_t offset, uint64_t size,
                          uint32_t natural_align)
{
    if (items->count == BM_ARCHIVE_MAX_ITEMS) {
        return BM_ERR_UNSUPPORTED;
    }
    bm_archive_item *item = &items->items[items->count++];
    item->kind = kind;
    item->index = index;
    item->offset = offset;
    item->size = size;
    item->align = held_alignment(natural_align, offset);
    return BM_OK;
}

static int item_before(const bm_archive_item *a, const bm_archive_item *b)
{
    if (a->offset != b->offset) {
        return a->offset < b->offset;
    }
    return a->size == 0 && b->size != 0;
}

// Lays out the items of one Mach-O image of size bytes at mach, described by
// view, which parse_slice filled.
static bm_status layout_image(const bm_archive *view, const unsigned char *mach,
                              uint64_t size, bm_archive_items *items)
{
    bm_status status = check_commands(mach, &view->header);
    if (status != BM_OK) {
        return status;
    }

    bm_archive_items named;
    named.count = 0;

    status = add_item(&named, BM_ARCHIVE_ITEM_COMMANDS, 0, 0,
                      MACH_HEADER_64_SIZE + view->header.commands_size, 0);
    for (uint32_t i = 0; status == BM_OK && i < view->section_count; i++) {
        const bm_archive_section *section = &view->sections[i];
        if (section->nreloc != 0) {
            return BM_ERR_UNSUPPORTED;
        }
        // A zero fill section has no bytes, and an empty one at offset zero
        // names no place in the file.
        if (!section_has_bytes(section->flags) ||
            (section->size == 0 && section->offset == 0)) {
            continue;
        }
        status = add_item(&named, BM_ARCHIVE_ITEM_SECTION, i, section->offset,
                          section->size, section->align);
    }
    for (uint32_t i = 0; status == BM_OK && i < view->note_count; i++) {
        const bm_archive_note *note = &view->notes[i];
        if (note->size > 0) {
            status = add_item(&named, BM_ARCHIVE_ITEM_NOTE, i, note->offset,
                              note->size, 3);
        }
    }
    if (status == BM_OK && view->symtab.present) {
        const bm_archive_symtab *symtab = &view->symtab;
        if (symtab->symbol_count > 0) {
            status = add_item(&named, BM_ARCHIVE_ITEM_SYMBOLS, 0, symtab->offset,
                              (uint64_t)symtab->symbol_count * NLIST_64_SIZE, 3);
        }
        if (status == BM_OK && symtab->string_size > 0) {
            status = add_item(&named, BM_ARCHIVE_ITEM_STRINGS, 0,
                              symtab->string_offset, symtab->string_size, 0);
        }
    }
    if (status != BM_OK) {
        return status;
    }

    for (uint32_t i = 1; i < named.count; i++) {
        bm_archive_item item = named.items[i];
        uint32_t j = i;
        while (j > 0 && item_before(&item, &named.items[j - 1])) {
            named.items[j] = named.items[j - 1];
            j--;
        }
        named.items[j] = item;
    }

    items->count = 0;
    uint64_t cursor = 0;
    for (uint32_t i = 0; i < named.count; i++) {
        const bm_archive_item *item = &named.items[i];
        if (item->offset < cursor) {
            return BM_ERR_UNSUPPORTED;
        }
        uint64_t gap = item->offset - cursor;
        uint64_t padding = align_up(cursor, item->align) - cursor;
        if (gap > 0 && !(gap == padding && all_zero(mach + cursor, gap))) {
            status = add_item(items, BM_ARCHIVE_ITEM_BYTES, 0, cursor, gap, 0);
            if (status != BM_OK) {
                return status;
            }
        }
        if (items->count == BM_ARCHIVE_MAX_ITEMS) {
            return BM_ERR_UNSUPPORTED;
        }
        items->items[items->count++] = *item;
        cursor = item->offset + item->size;
    }
    if (cursor < size) {
        return add_item(items, BM_ARCHIVE_ITEM_BYTES, 0, cursor, size - cursor,
                        0);
    }
    return BM_OK;
}

bm_status bm_archive_layout(const bm_archive *archive, bm_archive_items *items)
{
    if (archive == NULL || items == NULL || archive->bytes == NULL ||
        archive->gpu_slice < 0) {
        return BM_ERR_ARG;
    }
    const bm_archive_slice *slice =
        &archive->slices[(uint32_t)archive->gpu_slice];
    return layout_image(archive, archive->bytes + slice->offset, slice->size,
                        items);
}

// Where an item of the old image landed in the new one.
typedef struct placement {
    uint64_t old_offset;
    uint64_t old_size;
    uint64_t new_offset;
    uint64_t new_size;
} placement;

typedef struct rebuild_state {
    const bm_archive *old;
    const bm_archive_items *items;
    placement places[BM_ARCHIVE_MAX_ITEMS];
    unsigned char *file;
    // File offset of the new slice inside file.
    uint64_t slice_offset;
    bm_archive_rebuild *report;
} rebuild_state;

static void record(rebuild_state *state, const char *owner, const char *field,
                   uint64_t file_offset, uint32_t width, int big_endian,
                   int position, uint64_t old_value, uint64_t new_value)
{
    bm_archive_rebuild *report = state->report;
    if (report == NULL || old_value == new_value) {
        return;
    }
    if (report->change_count < BM_ARCHIVE_MAX_CHANGES) {
        bm_archive_change *change = &report->changes[report->change_count];
        snprintf(change->owner, sizeof change->owner, "%s", owner);
        change->field = field;
        change->file_offset = file_offset;
        change->width = width;
        change->big_endian = big_endian;
        change->position = position;
        change->old_value = old_value;
        change->new_value = new_value;
    }
    report->change_count++;
    if (position) {
        report->moved_count++;
    }
}

// Writes a little-endian field of the new slice and records the change.
static void set_field(rebuild_state *state, const char *owner,
                      const char *field, uint64_t slice_offset, uint32_t width,
                      int position, uint64_t new_value)
{
    unsigned char *at = state->file + state->slice_offset + slice_offset;
    uint64_t old_value = width == 8 ? read_le64(at) : read_le32(at);
    if (width == 8) {
        write_le64(at, new_value);
    } else {
        write_le32(at, (uint32_t)new_value);
    }
    record(state, owner, field, state->slice_offset + slice_offset, width, 0,
           position, old_value, new_value);
}

// The new place of an old slice offset. A start prefers the item that begins
// there and an end the item that finishes there, so a segment boundary that
// falls between an item and the padding after it follows the right one.
static uint64_t map_offset(const rebuild_state *state, uint64_t offset,
                           int is_end)
{
    const placement *places = state->places;
    uint32_t count = state->items->count;

    if (is_end) {
        for (uint32_t i = count; i-- > 0;) {
            if (places[i].old_offset + places[i].old_size == offset) {
                return places[i].new_offset + places[i].new_size;
            }
        }
    } else {
        for (uint32_t i = 0; i < count; i++) {
            if (places[i].old_offset == offset) {
                return places[i].new_offset;
            }
        }
    }
    for (uint32_t i = 0; i < count; i++) {
        if (offset > places[i].old_offset &&
            offset < places[i].old_offset + places[i].old_size) {
            uint64_t into = offset - places[i].old_offset;
            if (into > places[i].new_size) {
                into = places[i].new_size;
            }
            return places[i].new_offset + into;
        }
    }
    // Past every item, which only the end of the slice can be.
    const placement *last = &places[count - 1];
    return last->new_offset + last->new_size + (offset - last->old_offset -
                                                 last->old_size);
}

static const placement *section_place(const rebuild_state *state,
                                      uint32_t section)
{
    for (uint32_t i = 0; i < state->items->count; i++) {
        const bm_archive_item *item = &state->items->items[i];
        if (item->kind == BM_ARCHIVE_ITEM_SECTION && item->index == section) {
            return &state->places[i];
        }
    }
    return NULL;
}

static void update_load_commands(rebuild_state *state, uint32_t replaced)
{
    const bm_archive *old = state->old;
    char owner[BM_ARCHIVE_OWNER_BYTES];

    for (uint32_t i = 0; i < old->segment_count; i++) {
        const bm_archive_segment *segment = &old->segments[i];
        uint64_t at = segment->command_offset;
        if (segment->size == 0) {
            continue;
        }
        uint64_t start = map_offset(state, segment->offset, 0);
        uint64_t end = map_offset(state, segment->offset + segment->size, 1);
        uint64_t size = end - start;
        snprintf(owner, sizeof owner, "segment %s",
                 segment->name[0] != '\0' ? segment->name : "(unnamed)");
        set_field(state, owner, "vmaddr", at + 24, 8, 1,
                  segment->vmaddr + (start - segment->offset));
        set_field(state, owner, "vmsize", at + 32, 8, 0,
                  segment->vmsize + (size - segment->size));
        set_field(state, owner, "fileoff", at + 40, 8, 1, start);
        set_field(state, owner, "filesize", at + 48, 8, 0, size);
    }

    for (uint32_t i = 0; i < old->section_count; i++) {
        const bm_archive_section *section = &old->sections[i];
        const placement *place = section_place(state, i);
        if (place == NULL) {
            continue;
        }
        snprintf(owner, sizeof owner, "%s,%s", section->segment, section->name);
        set_field(state, owner, "address", section->header_offset + 32, 8, 1,
                  section->address + (place->new_offset - place->old_offset));
        if (i == replaced) {
            set_field(state, owner, "size", section->header_offset + 40, 8, 0,
                      place->new_size);
        }
        set_field(state, owner, "offset", section->header_offset + 48, 4, 1,
                  place->new_offset);
    }

    for (uint32_t i = 0; i < old->note_count; i++) {
        const bm_archive_note *note = &old->notes[i];
        snprintf(owner, sizeof owner, "note %s", note->owner);
        set_field(state, owner, "offset", note->command_offset + 24, 8, 1,
                  map_offset(state, note->offset, 0));
    }

    if (old->symtab.present) {
        const bm_archive_symtab *symtab = &old->symtab;
        uint64_t symbols = map_offset(state, symtab->offset, 0);
        set_field(state, "symtab", "symoff", symtab->command_offset + 8, 4, 1,
                  symbols);
        set_field(state, "symtab", "stroff", symtab->command_offset + 16, 4, 1,
                  map_offset(state, symtab->string_offset, 0));

        for (uint32_t s = 0; s < symtab->symbol_count; s++) {
            uint64_t entry = symbols + (uint64_t)s * NLIST_64_SIZE;
            const unsigned char *at = state->file + state->slice_offset + entry;
            uint8_t type = at[4];
            uint8_t sect = at[5];
            if ((type & N_STAB) != 0 || (type & N_TYPE) != N_SECT || sect == 0 ||
                sect > old->section_count) {
                continue;
            }
            const placement *place = section_place(state, sect - 1u);
            if (place == NULL || place->new_offset == place->old_offset) {
                continue;
            }
            snprintf(owner, sizeof owner, "symbol %u", s);
            set_field(state, owner, "value", entry + 8, 8, 1,
                      read_le64(at + 8) + (place->new_offset - place->old_offset));
        }
    }
}

// The bytes of a Mach-O image that its own commands account for: its header and
// load commands, every section and symbol table. Metal records this, not the
// section size, as the length of __compute, which is padded after it. The image
// inside __compute names its sections after segments its one unnamed segment
// command does not, which the slice parser refuses, so this walk reads only
// the extents. A body that is no Mach-O image, or whose commands run past it,
// counts in full.
static uint64_t image_extent(const unsigned char *body, uint64_t size)
{
    if (size < MACH_HEADER_64_SIZE || read_le32(body) != MH_MAGIC_64) {
        return size;
    }
    uint32_t count = read_le32(body + 16);
    uint64_t commands_end = MACH_HEADER_64_SIZE + (uint64_t)read_le32(body + 20);
    if (commands_end > size) {
        return size;
    }

    uint64_t extent = commands_end;
    uint64_t at = MACH_HEADER_64_SIZE;
    for (uint32_t i = 0; i < count; i++) {
        if (!range_fits(at, 8, commands_end)) {
            return size;
        }
        const unsigned char *command = body + at;
        uint32_t kind = read_le32(command);
        uint32_t command_size = read_le32(command + 4);
        if (command_size < 8 || !range_fits(at, command_size, commands_end)) {
            return size;
        }

        uint64_t ends[2] = {0, 0};
        if (kind == LC_SEGMENT_64 && command_size >= SEGMENT_COMMAND_64_SIZE) {
            uint32_t sections = read_le32(command + 64);
            if (!range_fits(SEGMENT_COMMAND_64_SIZE,
                            (uint64_t)sections * SECTION_64_SIZE, command_size)) {
                return size;
            }
            for (uint32_t s = 0; s < sections; s++) {
                const unsigned char *header = command + SEGMENT_COMMAND_64_SIZE +
                                              (uint64_t)s * SECTION_64_SIZE;
                if (section_has_bytes(read_le32(header + 64))) {
                    uint64_t end = read_le32(header + 48) + read_le64(header + 40);
                    if (end > extent) {
                        extent = end;
                    }
                }
            }
        } else if (kind == LC_SYMTAB && command_size >= SYMTAB_COMMAND_SIZE) {
            ends[0] = read_le32(command + 8) +
                      (uint64_t)read_le32(command + 12) * NLIST_64_SIZE;
            ends[1] = (uint64_t)read_le32(command + 16) + read_le32(command + 20);
        }
        for (int e = 0; e < 2; e++) {
            if (ends[e] > extent) {
                extent = ends[e];
            }
        }
        at += command_size;
    }
    return extent <= size ? extent : size;
}

// The length a section's bytes record for themselves: the extent of a Mach-O
// image, as __compute holds, or the file size in a metallib header, as
// __metallib holds. Zero for bytes that record none.
static uint64_t recorded_length(const unsigned char *bytes, uint64_t size)
{
    if (size >= MACH_HEADER_64_SIZE && read_le32(bytes) == MH_MAGIC_64) {
        return image_extent(bytes, size);
    }
    if (size >= METALLIB_HEADER_SIZE && memcmp(bytes, "MTLB", 4) == 0) {
        uint64_t length = read_le64(bytes + 16);
        return length <= size ? length : 0;
    }
    return 0;
}

// The new length of an AIR pair that names the replaced section. A length the
// old bytes record for themselves becomes what the body records, or the whole
// body when it records none. Any other length keeps its distance from the
// section's size, so a rebuild never guesses where content ends inside bytes
// it cannot read. Zero when the body is too short to keep that distance.
static uint64_t replaced_length(uint64_t old_length, uint64_t old_size,
                                uint64_t old_recorded,
                                const unsigned char *body, uint64_t size)
{
    if (old_recorded != 0 && old_length == old_recorded) {
        uint64_t recorded = recorded_length(body, size);
        return recorded != 0 ? recorded : size;
    }
    uint64_t gap = old_size - old_length;
    return size > gap ? size - gap : 0;
}

// Metal keeps tables in __AIR_DATA, reached through the AIR_* notes, that name
// sections by (offset, length): 64-bit pairs for __metallib and __descriptor,
// 32-bit pairs for __compute and __reflection. The length is the section's
// content before its alignment padding, so it is never zero and never past the
// section's size. A pair is taken for a reference when its offset is a
// section's and its length lies in that range; each one is moved with its
// section. Returns BM_ERR_ARG when the replaced section's length has no value
// that keeps its rule.
static bm_status update_air_tables(rebuild_state *state, uint32_t replaced,
                                   const unsigned char *body, uint64_t size)
{
    const bm_archive *old = state->old;
    const bm_archive_items *items = state->items;
    const bm_archive_section *target = &old->sections[replaced];
    uint64_t old_recorded =
        recorded_length(old->bytes + target->file_offset, target->size);

    for (uint32_t t = 0; t < items->count; t++) {
        const bm_archive_item *table = &items->items[t];
        const placement *table_place = &state->places[t];
        if (table->kind != BM_ARCHIVE_ITEM_BYTES) {
            continue;
        }
        uint64_t start = table_place->new_offset;
        uint64_t end = start + table_place->new_size;
        uint64_t claimed_until = start;

        for (uint64_t at = align_up(start, 2); at + 8 <= end; at += 4) {
            for (int wide = 1; wide >= 0; wide--) {
                uint32_t width = wide ? 8 : 4;
                if (at < claimed_until || at % width != 0 ||
                    at + 2 * width > end) {
                    continue;
                }
                const unsigned char *field = state->file + state->slice_offset + at;
                uint64_t offset = wide ? read_le64(field) : read_le32(field);
                uint64_t length =
                    wide ? read_le64(field + 8) : read_le32(field + 4);

                for (uint32_t s = 0; s < old->section_count; s++) {
                    const bm_archive_section *section = &old->sections[s];
                    const placement *place = section_place(state, s);
                    if (place == NULL || offset != section->offset ||
                        length == 0 || length > section->size) {
                        continue;
                    }
                    char owner[BM_ARCHIVE_OWNER_BYTES];
                    snprintf(owner, sizeof owner, "air %s,%s", section->segment,
                             section->name);
                    set_field(state, owner, "offset", at, width, 1,
                              place->new_offset);
                    if (s == replaced) {
                        uint64_t new_length = replaced_length(
                            length, section->size, old_recorded, body, size);
                        if (new_length == 0) {
                            return BM_ERR_ARG;
                        }
                        set_field(state, owner, "length", at + width, width, 0,
                                  new_length);
                    }
                    claimed_until = at + 2 * width;
                    break;
                }
            }
        }
    }
    return BM_OK;
}

static bm_status place_slices(const bm_archive *old, uint64_t new_gpu_size,
                              uint64_t *offsets, uint64_t *file_size)
{
    uint32_t order[BM_ARCHIVE_MAX_SLICES];
    uint32_t count = old->slice_count;

    for (uint32_t i = 0; i < count; i++) {
        uint32_t j = i;
        while (j > 0 && old->slices[order[j - 1]].offset > old->slices[i].offset) {
            order[j] = order[j - 1];
            j--;
        }
        order[j] = i;
    }

    uint64_t old_end = 0;
    uint64_t new_end = 0;
    for (uint32_t k = 0; k < count; k++) {
        const bm_archive_slice *slice = &old->slices[order[k]];
        uint64_t new_size =
            (int)order[k] == old->gpu_slice ? new_gpu_size : slice->size;
        if (k == 0) {
            offsets[order[k]] = slice->offset;
        } else {
            // Any room past the alignment the slice needs is kept as it was,
            // and the bytes there are zero, so the gap needs no copy.
            uint64_t aligned = align_up(old_end, slice->align);
            if (!all_zero(old->bytes + old_end, slice->offset - old_end)) {
                return BM_ERR_UNSUPPORTED;
            }
            offsets[order[k]] =
                align_up(new_end, slice->align) + (slice->offset - aligned);
        }
        old_end = slice->offset + slice->size;
        new_end = offsets[order[k]] + new_size;
        if (new_end > UINT32_MAX) {
            return BM_ERR_UNSUPPORTED;
        }
    }
    *file_size = new_end + (old->size - old_end);
    return BM_OK;
}

// Lays the items out again from the start: each one at the end of the one
// before it, rounded up to its alignment. Returns the end of the last one.
static uint64_t place_items(rebuild_state *state, const bm_archive *old,
                            const bm_archive_items *items, uint32_t replaced,
                            uint64_t size, bm_archive_rebuild *report)
{
    state->old = old;
    state->items = items;
    state->report = report;
    uint64_t end = 0;
    for (uint32_t i = 0; i < items->count; i++) {
        const bm_archive_item *item = &items->items[i];
        placement *place = &state->places[i];
        place->old_offset = item->offset;
        place->old_size = item->size;
        place->new_size =
            item->kind == BM_ARCHIVE_ITEM_SECTION && item->index == replaced
                ? size
                : item->size;
        place->new_offset = i == 0 ? 0 : align_up(end, item->align);
        end = place->new_offset + place->new_size;
    }
    return end;
}

static void copy_items(rebuild_state *state, const unsigned char *old_image,
                       uint32_t replaced, const unsigned char *body)
{
    for (uint32_t i = 0; i < state->items->count; i++) {
        const bm_archive_item *item = &state->items->items[i];
        const placement *place = &state->places[i];
        const unsigned char *from = old_image + place->old_offset;
        if (item->kind == BM_ARCHIVE_ITEM_SECTION && item->index == replaced) {
            from = body;
        }
        if (place->new_size > 0) {
            memcpy(state->file + state->slice_offset + place->new_offset, from,
                   place->new_size);
        }
    }
}

static void start_report(bm_archive_rebuild *report, uint64_t old_size,
                         uint64_t new_size, uint64_t old_file_size,
                         uint64_t new_file_size)
{
    if (report != NULL) {
        memset(report, 0, sizeof *report);
        report->old_size = old_size;
        report->new_size = new_size;
        report->old_file_size = old_file_size;
        report->new_file_size = new_file_size;
    }
}

bm_status bm_archive_replace_section(bm_archive *archive, const char *segment,
                                     const char *name, const void *body,
                                     size_t size, bm_archive_rebuild *report)
{
    if (archive == NULL || segment == NULL || name == NULL || body == NULL ||
        size == 0 || archive->bytes == NULL || archive->gpu_slice < 0) {
        return BM_ERR_ARG;
    }
    const bm_archive_section *section =
        bm_archive_find_section(archive, segment, name);
    if (section == NULL || !section_has_bytes(section->flags)) {
        return BM_ERR_ARG;
    }
    uint32_t replaced = (uint32_t)(section - archive->sections);

    rebuild_state *state = calloc(1, sizeof *state);
    bm_archive_items *items = calloc(1, sizeof *items);
    bm_archive *rebuilt = calloc(1, sizeof *rebuilt);
    unsigned char *file = NULL;
    bm_status status = BM_ERR_WRITE;
    if (state == NULL || items == NULL || rebuilt == NULL) {
        goto done;
    }

    status = bm_archive_layout(archive, items);
    if (status != BM_OK) {
        goto done;
    }

    uint64_t end = place_items(state, archive, items, replaced, size, report);
    const bm_archive_slice *gpu = &archive->slices[(uint32_t)archive->gpu_slice];
    uint64_t offsets[BM_ARCHIVE_MAX_SLICES];
    uint64_t file_size = 0;
    status = place_slices(archive, end, offsets, &file_size);
    if (status != BM_OK) {
        goto done;
    }

    file = calloc(1, file_size > 0 ? file_size : 1);
    if (file == NULL) {
        status = BM_ERR_WRITE;
        goto done;
    }
    state->file = file;
    state->slice_offset = offsets[(uint32_t)archive->gpu_slice];

    start_report(report, section->size, size, archive->size, file_size);

    // The fat header, its arch entries and any bytes up to the first slice,
    // which keeps its offset, then each other slice and the bytes after the
    // last one, all unchanged.
    uint64_t first = archive->size;
    for (uint32_t i = 0; i < archive->slice_count; i++) {
        if (archive->slices[i].offset < first) {
            first = archive->slices[i].offset;
        }
    }
    memcpy(file, archive->bytes, first);
    uint64_t old_end = 0;
    uint64_t new_end = 0;
    for (uint32_t i = 0; i < archive->slice_count; i++) {
        const bm_archive_slice *slice = &archive->slices[i];
        uint64_t new_size = (int)i == archive->gpu_slice ? end : slice->size;
        if ((int)i != archive->gpu_slice) {
            memcpy(file + offsets[i], archive->bytes + slice->offset, slice->size);
        }
        if (slice->offset + slice->size > old_end) {
            old_end = slice->offset + slice->size;
            new_end = offsets[i] + new_size;
        }
    }
    memcpy(file + new_end, archive->bytes + old_end, archive->size - old_end);

    copy_items(state, archive->bytes + gpu->offset, replaced, body);

    for (uint32_t i = 0; i < archive->slice_count; i++) {
        uint64_t entry = archive->fat_entries_offset + (uint64_t)i * FAT_ENTRY_SIZE;
        const bm_archive_slice *slice = &archive->slices[i];
        char owner[BM_ARCHIVE_OWNER_BYTES];
        snprintf(owner, sizeof owner, "slice %u", i);
        write_be32(file + entry + 8, (uint32_t)offsets[i]);
        record(state, owner, "offset", entry + 8, 4, 1, 1, slice->offset,
               offsets[i]);
        if ((int)i == archive->gpu_slice) {
            write_be32(file + entry + 12, (uint32_t)end);
            record(state, owner, "size", entry + 12, 4, 1, 0, slice->size, end);
        }
    }

    update_load_commands(state, replaced);
    status = update_air_tables(state, replaced, body, size);
    if (status != BM_OK) {
        goto done;
    }

    status = bm_archive_parse(rebuilt, file, file_size);
    if (status != BM_OK) {
        goto done;
    }

    if (archive->owns_bytes) {
        free(archive->bytes);
    }
    *archive = *rebuilt;
    archive->owns_bytes = 1;
    file = NULL;

done:
    free(file);
    free(rebuilt);
    free(items);
    free(state);
    return status;
}

bm_status bm_archive_replace_image_section(const void *image, size_t size,
                                           const char *segment,
                                           const char *name, const void *body,
                                           size_t body_size, unsigned char **out,
                                           size_t *out_size,
                                           bm_archive_rebuild *report)
{
    if (image == NULL || segment == NULL || name == NULL || out == NULL ||
        out_size == NULL || body == NULL || body_size == 0) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    *out_size = 0;
    const unsigned char *bytes = image;
    if (size < MACH_HEADER_64_SIZE || read_le32(bytes) != MH_MAGIC_64) {
        return BM_ERR_FORMAT;
    }

    rebuild_state *state = calloc(1, sizeof *state);
    bm_archive_items *items = calloc(1, sizeof *items);
    bm_archive *view = calloc(1, sizeof *view);
    bm_archive *check = calloc(1, sizeof *check);
    unsigned char *file = NULL;
    bm_status status = BM_ERR_WRITE;
    if (state == NULL || items == NULL || view == NULL || check == NULL) {
        goto done;
    }

    bm_archive_slice slice = {.cputype = read_le32(bytes + 4), .size = size};
    view->bytes = (unsigned char *)bytes;
    view->size = size;
    status = parse_slice(view, &slice, 0);
    if (status != BM_OK) {
        goto done;
    }
    const bm_archive_section *section =
        bm_archive_find_section(view, segment, name);
    if (section == NULL || !section_has_bytes(section->flags)) {
        status = BM_ERR_ARG;
        goto done;
    }
    uint32_t replaced = (uint32_t)(section - view->sections);

    status = layout_image(view, bytes, size, items);
    if (status != BM_OK) {
        goto done;
    }
    uint64_t end = place_items(state, view, items, replaced, body_size, report);
    file = calloc(1, end > 0 ? end : 1);
    if (file == NULL) {
        status = BM_ERR_WRITE;
        goto done;
    }
    state->file = file;
    start_report(report, section->size, body_size, size, end);
    copy_items(state, bytes, replaced, body);
    update_load_commands(state, replaced);

    bm_archive_slice rebuilt = {.cputype = slice.cputype, .size = end};
    check->bytes = file;
    check->size = end;
    status = parse_slice(check, &rebuilt, 0);
    if (status != BM_OK) {
        goto done;
    }
    *out = file;
    *out_size = (size_t)end;
    file = NULL;

done:
    free(file);
    free(check);
    free(view);
    free(items);
    free(state);
    return status;
}
