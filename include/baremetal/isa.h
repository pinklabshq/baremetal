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
    // One bit that modifies the operation; it prints as .<name> after the
    // mnemonic when set.
    BM_ISA_FIELD_FLAG,
} bm_isa_field_kind;

// A run of bits inside an instruction. Bit n is bit n % 8 of byte n / 8, so
// a field that crosses a byte boundary reads the bytes as one little-endian
// number. confirm lists the ids of the rows of tests/isa/g16-confirm.tsv
// whose patch of this field ran as predicted on this machine, or is NULL when
// none has.
typedef struct bm_isa_field {
    const char *name;
    uint16_t offset;
    uint8_t width;
    bm_isa_field_kind kind;
    const char *confirm;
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

// Decodes the instruction at bytes, which has available bytes left: its length,
// the row it matches and the value of each field. offset is recorded as the
// instruction's offset. BM_ERR_FORMAT when the length cannot be read or runs
// past available; an instruction no row matches is BM_OK with encoding NULL.
bm_status bm_isa_decode(const unsigned char *bytes, size_t available,
                        size_t offset, bm_insn *insn);

// Packs values, one per field of row, into row->length bytes at out: the match
// bits, then each field. BM_ERR_RANGE when a value does not fit its field.
bm_status bm_isa_encode(const bm_isa_encoding *row, const uint64_t *values,
                        unsigned char *out);

// The value a compact float literal field holds, and the field value that
// holds value. bm_isa_float_encode returns BM_ERR_RANGE when value has no
// exact compact form.
float bm_isa_float_decode(uint64_t field);
bm_status bm_isa_float_encode(float value, uint64_t *field);

// Whether confirm rows cover value in field number field of row. A field
// proved by its confirm rows covers every value it holds, except where the
// rows proved only part of it: ld's idx is 8 bits wide, yet only its low 6
// bits, r0 to r63, behave as a register number the way every other register
// field does. A field no confirm row proved covers none.
int bm_isa_value_confirmed(const bm_isa_encoding *row, size_t field,
                           uint64_t value);

// Writes "<mnemonic> <operands>" for insn into out. A set flag field follows
// the mnemonic as .<name>. The operands are the other fields in row order,
// comma separated: registers as r<n>, uniform registers
// as u<n>, floats as a decimal with an f suffix, other values in decimal.
// Fields of kind BM_ISA_FIELD_UNKNOWN follow as unk<n>=0x<hex>, and only when
// nonzero; their name already says nothing is known of them. With mark set,
// any other field whose value bm_isa_value_confirmed does not cover ends
// with '?'.
// bytes, the instruction's own bytes, give the .raw line of an instruction
// no row matches. BM_ERR_RANGE when out is too small.
bm_status bm_isa_format(const bm_insn *insn, const unsigned char *bytes,
                        int mark, char *out, size_t size);

// Writes one line per instruction of body, from offset 0: each program to its
// stop, then the fill halfwords after it as ".pad <bytes>". Each line is
// "<offset> <bytes> <text>", or only the text when asm_syntax is set, where
// the text is what bm_isa_format writes with mark set. BM_ERR_FORMAT when an
// instruction runs past the end of body.
bm_status bm_isa_disassemble(FILE *out, const unsigned char *body, size_t size,
                             int asm_syntax);

// Where bm_isa_assemble stopped: the 1-based line and what is wrong with it.
typedef struct bm_isa_asm_error {
    size_t line;
    char message[160];
} bm_isa_asm_error;

// Assembles a listing in the syntax bm_isa_disassemble writes with asm_syntax
// set (docs/isa/g16.md, "Assembly syntax") into bytes, which the caller frees.
// Each instruction line is packed through the rows of its mnemonic whose
// operand kinds, flags and fields it names, with bm_isa_encode; without a .l
// suffix the shortest such row whose fields hold the values wins, with it the
// longest. A value bm_isa_value_confirmed does not cover assembles only when
// it ends with '?'. size receives the byte count and instructions the number of
// instruction and .raw lines. BM_ERR_FORMAT with error set when a line does not
// assemble.
bm_status bm_isa_assemble(const char *text, size_t length,
                          unsigned char **bytes, size_t *size,
                          size_t *instructions, bm_isa_asm_error *error);

// Writes one line per row: mnemonic, length, mask, bits and confirm.
bm_status bm_isa_write_rows(FILE *out);

// Writes the encoding table as the Markdown section docs/isa/g16.md holds.
bm_status bm_isa_write_markdown(FILE *out);

// The first output words a confirm run keeps for its report.
#define BM_ISA_CONFIRM_SAMPLES 4

// What one confirm run counted over its elements: those whose out or y word
// differs from the predicted reference, and from the unpatched one.
typedef struct bm_isa_confirm_result {
    uint32_t elements;
    uint32_t threads_per_group;
    uint32_t predicted;
    uint32_t first_predicted;
    uint32_t unpatched;
    uint32_t first_unpatched;
    uint32_t out[BM_ISA_CONFIRM_SAMPLES];
    uint32_t y[BM_ISA_CONFIRM_SAMPLES];
} bm_isa_confirm_result;

// Whether id names a reference bm_isa_confirm_run knows: a named one, a
// corpus row of a 4-byte type, or such a row followed by @<literal>, which
// replaces the literal the row's reference folds in.
int bm_isa_confirm_reference_known(const char *id);

// Writes the named references, one per line.
bm_status bm_isa_confirm_write_references(FILE *out);

// Compiles kernel the way bm_isa_confirm_run does and hands back its code,
// which the caller frees. kernel names a corpus row, a source path ending in
// .metal, or tests/kernels/<kernel>.metal under the working directory; a
// source defines base and reads float buffers 0 to 2 and float scalars at 3
// and 4.
bm_status bm_isa_confirm_body(const char *kernel, unsigned char **body,
                              size_t *size, char *message, size_t message_size);

// Compiles kernel, a corpus row or a source bm_isa_confirm_body accepts, into a
// binary archive, checks that its code is original, writes body over it, runs
// the patched pipeline over elements
// threads and counts mismatches against the predicted and unpatched
// references. Every buffer the kernel reads or writes is checked, y included.
// Run each patch in its own process: Metal hands a live function's first
// pipeline back for the same source.
bm_status bm_isa_confirm_run(const char *kernel, const unsigned char *original,
                             const unsigned char *body, size_t size,
                             uint32_t elements, const char *predicted,
                             const char *unpatched,
                             bm_isa_confirm_result *result, char *message,
                             size_t message_size);

#ifdef __cplusplus
}
#endif

#endif
