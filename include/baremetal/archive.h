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

// What one span of the GPU slice holds. Every byte of the slice belongs to one
// item or to the zero padding that aligns the next one.
typedef enum bm_archive_item_kind {
    // The Mach-O header and every load command after it.
    BM_ARCHIVE_ITEM_COMMANDS = 0,
    BM_ARCHIVE_ITEM_SECTION,
    BM_ARCHIVE_ITEM_NOTE,
    BM_ARCHIVE_ITEM_SYMBOLS,
    BM_ARCHIVE_ITEM_STRINGS,
    // Bytes no load command names: the tables the AIR notes point into, and
    // whatever follows the last named item.
    BM_ARCHIVE_ITEM_BYTES,
} bm_archive_item_kind;

#define BM_ARCHIVE_MAX_ITEMS                                                   \
    (2 * (3 + BM_ARCHIVE_MAX_SECTIONS + BM_ARCHIVE_MAX_NOTES) + 1)

typedef struct bm_archive_item {
    bm_archive_item_kind kind;
    // Index into sections or notes for those two kinds, 0 otherwise.
    uint32_t index;
    // Slice-relative.
    uint64_t offset;
    uint64_t size;
    // Power of two the item's offset stays a multiple of when the slice is laid
    // out again: its own alignment, capped at what its original offset has, so
    // a slice laid out with no size change comes out the same.
    uint32_t align;
} bm_archive_item;

typedef struct bm_archive_items {
    uint32_t count;
    // Sorted by offset. A zero-size section sorts before an item that starts
    // at the same offset.
    bm_archive_item items[BM_ARCHIVE_MAX_ITEMS];
} bm_archive_items;

// Splits the GPU slice into the ordered item list a rebuild lays out again.
// A gap between two items is padding when it is exactly what aligns the second
// one and holds only zeros; any other gap becomes a BM_ARCHIVE_ITEM_BYTES item,
// so no byte is dropped.
//
// Returns BM_ERR_ARG for a missing argument or an archive with no GPU slice,
// and BM_ERR_UNSUPPORTED for a slice this layout cannot carry across a size
// change: a load command whose fields it does not know, relocation entries,
// LC_DYSYMTAB tables, or two items that overlap.
bm_status bm_archive_layout(const bm_archive *archive, bm_archive_items *items);

#define BM_ARCHIVE_MAX_CHANGES 256
#define BM_ARCHIVE_OWNER_BYTES 48

// One field a rebuild wrote with a new value.
typedef struct bm_archive_change {
    // What the field describes, such as "__TEXT,__descriptor",
    // "note AIR_OBJECT", "slice 1" or "air table".
    char owner[BM_ARCHIVE_OWNER_BYTES];
    // The field's name, such as "offset", "address", "size" or "vmsize".
    const char *field;
    // Where the field sits in the new file. A field before the replaced
    // section sits at the same place in the old file.
    uint64_t file_offset;
    // 4 or 8 bytes.
    uint32_t width;
    // Fat header fields are big-endian; every field inside the slice is
    // little-endian.
    int big_endian;
    // Nonzero for a field that holds a place in the file or in memory, zero for
    // one that holds a length.
    int position;
    uint64_t old_value;
    uint64_t new_value;
} bm_archive_change;

typedef struct bm_archive_rebuild {
    uint64_t old_size;
    uint64_t new_size;
    uint64_t old_file_size;
    uint64_t new_file_size;
    // Every field written with a new value, and how many of those hold a
    // position. changes keeps the first BM_ARCHIVE_MAX_CHANGES of them.
    uint32_t change_count;
    uint32_t moved_count;
    bm_archive_change changes[BM_ARCHIVE_MAX_CHANGES];
} bm_archive_rebuild;

// Replaces the bytes of one section of the GPU slice with size bytes of body,
// which may be longer or shorter than what the section holds, and lays the
// slice out again from its item list. Nothing is shifted in place: every item
// is copied to an offset computed from the end of the item before it and its
// alignment.
//
// The rebuild rewrites the section's size; the offset and address of every
// later section; the file range and vmsize of each segment that holds a moved
// item; every LC_NOTE offset; LC_SYMTAB symoff and stroff; the value of every
// symbol in a section that moved; and each (offset, length) pair in the AIR
// tables that names a section. The replaced section's length follows the rule
// its old one kept: a length the old bytes record for themselves (a Mach-O
// image's extent, a metallib header's file size) becomes what body records,
// or size when body records none, and any other length keeps its distance from
// the section's size. The fat header gives the GPU slice its new size and each
// later slice a new offset at its own alignment; the bytes of every other
// slice, and any bytes between the arch entries and the first slice, stay as
// they were.
//
// The new image must pass bm_archive_parse before it replaces the old one, so a
// failure of any kind leaves archive as it was. On success archive owns the new
// image and releases it on bm_archive_close, and a buffer the archive only
// borrowed is left untouched. report, when it is not NULL, receives the sizes
// and every changed field.
//
// Returns BM_ERR_ARG for a missing argument, an empty body, an archive with no
// GPU slice, a section the slice lacks, a zero fill section, or a body too
// short to keep its section's distance between length and size;
// BM_ERR_UNSUPPORTED for a slice bm_archive_layout refuses or a result that a
// 32-bit fat header cannot describe.
bm_status bm_archive_replace_section(bm_archive *archive, const char *segment,
                                     const char *name, const void *body,
                                     size_t size, bm_archive_rebuild *report);

// Does for a Mach-O image held in memory what bm_archive_replace_section does
// for the GPU slice, minus the AIR tables and the fat header, which an image on
// its own lacks. Made for the object image __TEXT,__compute holds: growing its
// __TEXT,__text moves __GPU_METADATA and every metadata section after it, the
// symbol and string tables, and the segment's filesize and vmsize. That image
// names sections after segments its one unnamed segment command does not, and
// places sections past that command's file range, so neither is refused here.
//
// On success *out holds a new image of *out_size bytes that the caller frees;
// image is not changed. Returns BM_ERR_ARG for a missing argument, an empty
// body, a section the image lacks or a zero fill section, BM_ERR_FORMAT for
// bytes that are not
// a 64-bit Mach-O image, and BM_ERR_UNSUPPORTED as bm_archive_layout does.
bm_status bm_archive_replace_image_section(const void *image, size_t size,
                                           const char *segment,
                                           const char *name, const void *body,
                                           size_t body_size, unsigned char **out,
                                           size_t *out_size,
                                           bm_archive_rebuild *report);

// The outcome of running an archive's pipeline next to a reference kernel.
typedef struct bm_archive_run_result {
    // Nonzero when Metal refused to build the pipeline from the archive alone:
    // it did not read the file as a binary archive, or the pipeline missed in
    // it under MTLPipelineOptionFailOnBinaryArchiveMiss.
    int rejected;
    char function[64];
    uint64_t n;
    // Words of the buffers the function may write that differ bit for bit
    // from the reference kernel's.
    uint64_t mismatches;
    // GPU time per timed dispatch, from GPUStartTime and GPUEndTime, when reps
    // was nonzero.
    uint32_t reps;
    double gpu_ms_median;
    double gpu_ms_min;
    double gpu_ms_max;
} bm_archive_run_result;

// Loads the compute pipeline that archive_path holds, using the library its
// __TEXT,__metallib section carries, with MTLPipelineOptionFailOnBinaryArchiveMiss
// so no source compile can stand in for the archived code, and only then
// compiles reference_path. Runs the archived pipeline over n threads, runs the
// function of the same name from reference_path the same way, and counts the
// words that differ between the two runs.
//
// Each buffer the function declares is bound at its index and holds n elements
// of a fixed sequence of floats in [-1, 1) that depends on the index. A buffer
// the function may write gets one copy per run, and those copies are compared;
// one it only reads is shared. A nonzero reps then times that many dispatches
// of the archived pipeline.
//
// A refused archive is a result, not a failure: the call returns BM_OK with
// rejected set and the reason in message. Returns BM_ERR_ARG for a missing
// argument, an n of zero, a library that does not hold exactly one function,
// or a reference that changes no word of any buffer, which would leave nothing
// to compare;
// BM_ERR_READ or BM_ERR_FORMAT when the archive cannot be read; BM_ERR_METAL
// when Metal is unavailable, refuses the reference source, or a command buffer
// fails.
bm_status bm_archive_run(const char *archive_path, const char *reference_path,
                         uint64_t n, uint32_t reps,
                         bm_archive_run_result *result, char *message,
                         size_t message_size);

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
