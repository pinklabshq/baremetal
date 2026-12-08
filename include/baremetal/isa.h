// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_ISA_H
#define BAREMETAL_ISA_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// The longest instruction an encoding row describes, in bytes.
#define BM_ISA_MAX_LENGTH 16

// The most named fields one row carries.
#define BM_ISA_MAX_FIELDS 16

// What a field holds. Values are part of the interface: append, never
// renumber. A field whose meaning is not known yet is BM_ISA_FIELD_UNKNOWN.
typedef enum bm_isa_field_kind {
    BM_ISA_FIELD_UNKNOWN = 0,
    BM_ISA_FIELD_REGISTER,
    BM_ISA_FIELD_UNIFORM,
    BM_ISA_FIELD_IMMEDIATE,
    BM_ISA_FIELD_FLOAT,
    BM_ISA_FIELD_SELECTOR,
} bm_isa_field_kind;

// A run of bits inside an instruction. Bit n is bit n % 8 of byte n / 8, so
// a field that crosses a byte boundary reads the bytes as one little-endian
// number.
typedef struct bm_isa_field {
    const char *name;
    uint16_t offset;
    uint8_t width;
    bm_isa_field_kind kind;
} bm_isa_field;

// One row of an encoding table. The bytes of an instruction of this row,
// masked with match_mask, equal match_bits; only the first length bytes of
// either array are read. confirm names the command whose output on this
// machine proved the row.
typedef struct bm_isa_encoding {
    const char *mnemonic;
    uint8_t length;
    uint8_t match_mask[BM_ISA_MAX_LENGTH];
    uint8_t match_bits[BM_ISA_MAX_LENGTH];
    const bm_isa_field *fields;
    size_t field_count;
    const char *confirm;
} bm_isa_encoding;

// One instruction found in a body: where it starts, how long it is, the row it
// matches (NULL when none does), and the value of each of that row's fields.
typedef struct bm_insn {
    size_t offset;
    uint8_t length;
    const bm_isa_encoding *encoding;
    uint64_t values[BM_ISA_MAX_FIELDS];
} bm_insn;

// The halfword the compiler writes after a stop up to the next program.
#define BM_ISA_G16_FILL 0x0006u

// The G16 table, in the order the rows are written.
extern const bm_isa_encoding bm_isa_g16[];
extern const size_t bm_isa_g16_count;

// The row of the instruction that ends a program.
const bm_isa_encoding *bm_isa_stop(void);

// The length in bytes of the instruction that starts at bytes, read from the
// bits the length rule names. It may exceed available, which a caller checks;
// 0 means available is too short to hold the bits the rule reads.
size_t bm_isa_length(const unsigned char *bytes, size_t available);

// The row that matches the length bytes at bytes, or NULL.
const bm_isa_encoding *bm_isa_match(const unsigned char *bytes, size_t length);

// Reads the value of field from an instruction of at least
// (field->offset + field->width + 7) / 8 bytes.
uint64_t bm_isa_field_value(const unsigned char *bytes,
                            const bm_isa_field *field);

// A run of machine code inside a body: a program starts at start, and its
// code ends with the stop instruction at end. Bytes from end to the next
// program's start, or to the end of the body, are padding.
typedef struct bm_isa_range {
    char name[48];
    size_t start;
    size_t end;
} bm_isa_range;

// The most programs one body holds.
#define BM_ISA_MAX_RANGES 4

// What segmenting one body found.
typedef struct bm_isa_body {
    size_t range_count;
    bm_isa_range ranges[BM_ISA_MAX_RANGES];
    // The bytes of every program from its start to its stop. When a program
    // runs out of bytes before its stop, every byte from its start to the end
    // of the body counts, since none of them is known to be padding.
    size_t code_bytes;
    // The code bytes of the programs that end with their stop; less than
    // code_bytes when a program runs out of bytes first.
    size_t segmented_bytes;
    size_t padding_bytes;
    // Instructions no row matches.
    size_t unknown;
    // When segmentation fails: the offset of the instruction that ran past
    // the end of its program, how many bytes it needs (0 when too few are
    // left to read its length) and how many are left.
    size_t fault_offset;
    size_t fault_needed;
    size_t fault_left;
} bm_isa_body;

// Segments every program of body. starts holds the offset of each program, in
// increasing order, as the nested object's symbol table places them; a program
// runs until the first stop instruction, and the bytes after the stop up to the
// next program are padding. Writes up to capacity instructions to insns (which
// may be NULL with capacity 0) and their total to count.
//
// BM_ERR_FORMAT when a program reaches its end before a stop, with the fault
// fields of result set; BM_ERR_ARG for starts that are not increasing or lie
// outside the body.
bm_status bm_isa_segment(const unsigned char *body, size_t size,
                         const size_t *starts, const char *const *names,
                         size_t start_count, bm_insn *insns, size_t capacity,
                         size_t *count, bm_isa_body *result);

// Finds the programs of a body that comes without a symbol table: the first
// starts at 0, each ends at its stop, and the next starts after the fill
// halfwords that follow that stop. Sets result's fault fields and returns
// BM_ERR_FORMAT when a program runs out of bytes before its stop.
bm_status bm_isa_program_starts(const unsigned char *body, size_t size,
                                size_t *starts, size_t capacity,
                                size_t *count, bm_isa_body *result);

// Writes one line per row: mnemonic, length, mask, bits and confirm.
bm_status bm_isa_write_rows(FILE *out);

// Writes the encoding table as the Markdown section docs/isa/g16.md holds.
bm_status bm_isa_write_markdown(FILE *out);

#ifdef __cplusplus
}
#endif

#endif
