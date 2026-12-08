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

static bm_status parse_slice(bm_archive *archive, const bm_archive_slice *slice)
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
                if (strcmp(section->segment, segment->name) != 0) {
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
                if (section_has_bytes(section->flags) && segment->size > 0) {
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

    return parse_slice(archive,
                       &archive->slices[(uint32_t)archive->gpu_slice]);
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
