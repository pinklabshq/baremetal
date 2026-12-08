// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_ARCHIVE_H
#define BAREMETAL_ARCHIVE_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// The cputype Metal writes on the slice that holds GPU machine code. A
// serialized archive is a fat file whose other slices carry the same library
// for another target, so this value picks the one that runs on the GPU.
#define BM_ARCHIVE_GPU_CPUTYPE 0x01000013u

// Room for the lists a slice can hold. An archive bigger than these limits is
// rejected with BM_ERR_UNSUPPORTED rather than truncated into a wrong answer.
#define BM_ARCHIVE_MAX_SLICES 16
#define BM_ARCHIVE_MAX_SEGMENTS 32
#define BM_ARCHIVE_MAX_SECTIONS 64
#define BM_ARCHIVE_MAX_NOTES 32

// Names in a Mach-O header fill exactly 16 bytes and are not terminated when
// they use all of them, so each one here carries a terminator of its own.
#define BM_ARCHIVE_NAME_BYTES 16

typedef struct bm_archive_slice {
    uint32_t cputype;
    uint32_t cpusubtype;
    // Power of two the slice offset is a multiple of, as the fat header states
    // it, so a rewrite can keep every slice where a loader expects it.
    uint32_t align;
    uint64_t offset;
    uint64_t size;
} bm_archive_slice;

typedef struct bm_archive_segment {
    char name[BM_ARCHIVE_NAME_BYTES + 1];
    uint64_t vmaddr;
    uint64_t vmsize;
    uint64_t offset;
    uint64_t size;
    uint32_t maxprot;
    uint32_t initprot;
    uint32_t flags;
    uint32_t section_count;
    // Slice-relative offset of the LC_SEGMENT_64 that describes this segment.
    uint64_t command_offset;
} bm_archive_segment;

typedef struct bm_archive_section {
    char segment[BM_ARCHIVE_NAME_BYTES + 1];
    char name[BM_ARCHIVE_NAME_BYTES + 1];
    uint64_t address;
    // Offset from the start of the slice, the value otool prints.
    uint64_t offset;
    uint64_t size;
    // The same place counted from the start of the file.
    uint64_t file_offset;
    uint32_t align;
    uint32_t flags;
    uint32_t reloff;
    uint32_t nreloc;
    uint32_t reserved1;
    uint32_t reserved2;
    uint32_t reserved3;
    uint32_t segment_index;
    // Slice-relative offset of this section's 80-byte header.
    uint64_t header_offset;
} bm_archive_section;

typedef struct bm_archive_note {
    char owner[BM_ARCHIVE_NAME_BYTES + 1];
    uint64_t offset;
    uint64_t size;
    uint64_t file_offset;
    // Slice-relative offset of the LC_NOTE that carries it.
    uint64_t command_offset;
} bm_archive_note;

typedef struct bm_archive_symtab {
    int present;
    uint32_t offset;
    uint32_t symbol_count;
    uint32_t string_offset;
    uint32_t string_size;
    uint64_t command_offset;
} bm_archive_symtab;

typedef struct bm_archive_uuid {
    int present;
    // The 16 payload bytes. A compile writes a fresh value every time, so two
    // archives of one kernel differ here and a rewrite has to carry these bytes
    // across unchanged.
    unsigned char bytes[16];
    uint64_t command_offset;
} bm_archive_uuid;

typedef struct bm_archive_header {
    uint32_t filetype;
    uint32_t command_count;
    uint32_t commands_size;
    uint32_t flags;
    uint64_t file_offset;
    uint64_t commands_offset;
} bm_archive_header;

typedef struct bm_archive {
    // The file image. bm_archive_open owns it and bm_archive_close releases it;
    // bm_archive_parse borrows the buffer it is given. Patching writes here, so
    // a caller that wants the original keeps its own copy.
    unsigned char *bytes;
    size_t size;
    int owns_bytes;

    // The 32-bit magic the fat header carried, so a rewrite writes back the one
    // it read: Metal writes 0xcbfebabe where a standard fat file holds
    // FAT_MAGIC.
    uint32_t magic;

    uint32_t slice_count;
    bm_archive_slice slices[BM_ARCHIVE_MAX_SLICES];
    // Index into slices, or -1 when no slice has cputype BM_ARCHIVE_GPU_CPUTYPE.
    int gpu_slice;

    // Slice-relative offset of the fat header's arch entries.
    uint64_t fat_entries_offset;

    bm_archive_header header;
    uint32_t segment_count;
    bm_archive_segment segments[BM_ARCHIVE_MAX_SEGMENTS];
    uint32_t section_count;
    bm_archive_section sections[BM_ARCHIVE_MAX_SECTIONS];
    uint32_t note_count;
    bm_archive_note notes[BM_ARCHIVE_MAX_NOTES];
    bm_archive_symtab symtab;
    bm_archive_uuid uuid;
} bm_archive;

// Reads the fat header at bytes and, when a slice carries GPU machine code,
// walks that slice's load commands into archive. The buffer stays owned by the
// caller and must outlive archive, because patching writes into it.
//
// Every offset and size is checked against the file and against the slice
// before it is read, so a truncated or hostile file returns BM_ERR_FORMAT and
// nothing outside bytes is touched. A well-formed fat file with no GPU slice
// returns BM_OK and leaves gpu_slice at -1.
//
// A parse that returns anything but BM_OK leaves archive zeroed except
// gpu_slice, which is -1, so no caller can read a half-filled layout after a
// failure.
bm_status bm_archive_parse(bm_archive *archive, unsigned char *bytes,
                           size_t size);

// Reads path into memory and parses it. Release archive with bm_archive_close.
// BM_ERR_READ leaves errno set from the call that failed, so a caller can print
// why: a path that is not there, a directory, or one it may not read all read
// differently. Any failure leaves archive zeroed except gpu_slice, which is -1,
// the same as a failed parse, so close is safe after either.
bm_status bm_archive_open(const char *path, bm_archive *archive);

// Releases the bytes of an archive that bm_archive_open read, and clears
// archive. Closing an archive that was only parsed leaves the caller's buffer
// alone.
void bm_archive_close(bm_archive *archive);

// Finds a section of the GPU slice. Returns NULL when the slice has neither the
// segment nor the section, or when the archive holds no GPU slice.
bm_archive_section *bm_archive_find_section(bm_archive *archive,
                                            const char *segment,
                                            const char *name);

// Replaces size bytes at offset from the start of the named section, in place.
// A patch that would run past the end of the section changes nothing and
// returns BM_ERR_RANGE, so a caller can report the bound it hit. Returns
// BM_ERR_ARG for a missing argument, an unknown segment and section name, or a
// zero fill section, which holds no bytes in the file to replace.
bm_status bm_archive_patch(bm_archive *archive, const char *segment,
                           const char *name, uint64_t offset,
                           const void *bytes, size_t size);

// Writes the whole file image to path, replacing what is there. The image is
// written to a temporary file in the same directory and renamed into place, so
// a write that fails leaves path as it was and no partial file behind; the
// rename is also why a successful write gives path a new inode.
//
// Because the rename replaces the name rather than what it points at, a path
// that is a symbolic link becomes a regular file and the file it named is left
// alone, and a target with another hard link keeps its old inode under the other
// name. A target that exists and is not a regular file, such as /dev/stdout, is
// refused with BM_ERR_WRITE. An existing target keeps its permission bits; a new
// one gets the mode a plain create would, 0666 less the process umask.
bm_status bm_archive_write(const bm_archive *archive, const char *path);

// Compiles the Metal source in source_path and serializes the compute pipeline
// for function from it into a new binary archive at out_path, with the same
// layout Metal itself writes on this machine.
//
// message, when it is not NULL, receives a description of the first failure so
// a caller can print what Metal refused. Returns BM_ERR_ARG for a missing
// argument or a function the source does not define, BM_ERR_READ when the
// source cannot be read, BM_ERR_METAL when Metal is unavailable or refuses the
// source, and BM_ERR_WRITE when the archive cannot be serialized.
bm_status bm_archive_compile(const char *source_path, const char *function,
                             const char *out_path, char *message,
                             size_t message_size);

#ifdef __cplusplus
}
#endif

#endif
