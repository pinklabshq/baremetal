// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CORPUS_H
#define BAREMETAL_CORPUS_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// The most rows the matrix holds. A build that needs more fails the
// generation rather than dropping a row, so the count a caller prints is the
// count the corpus holds.
#define BM_CORPUS_MAX_ROWS 192
#define BM_CORPUS_NAME_BYTES 48
#define BM_CORPUS_SOURCE_BYTES 4096

// The widest threadgroup the run path dispatches. A pipeline that allows fewer
// threads gets the largest multiple of the SIMD width it allows, and the
// reference is told which width ran.
#define BM_CORPUS_THREADS_PER_GROUP 256
#define BM_CORPUS_SIMD_WIDTH 32

// Elements the run path allocates past the ones it checks, so a row that reads
// at an offset still reads inside its buffer and both sides see the same bytes.
#define BM_CORPUS_HEADROOM 4096

// The function every row exports.
#define BM_CORPUS_FUNCTION "base"

// The most symbols a body's code section carries that the index records.
#define BM_CORPUS_MAX_PROGRAMS 4

// The axis a row varies. A row of one axis changes one token of the base
// kernel; a row that crosses an operation with another axis records the
// operation as its axis and both values in its name. The storage type is not
// an axis of its own: every row carries it in its type field.
typedef enum bm_corpus_axis {
    BM_CORPUS_AXIS_OPERATION = 0,
    BM_CORPUS_AXIS_CONSTANT,
    BM_CORPUS_AXIS_REGISTER,
    BM_CORPUS_AXIS_ADDRESS,
    BM_CORPUS_AXIS_THREAD,
    // A row written out in full rather than substituted into the base kernel.
    BM_CORPUS_AXIS_SPECIAL
} bm_corpus_axis;

// The short name an index entry carries for an axis.
const char *bm_corpus_axis_name(bm_corpus_axis axis);

// The element type a row stores. The name is the one the Metal source uses,
// so a reader can match an index entry to the declaration it came from.
typedef enum bm_corpus_type {
    BM_CORPUS_TYPE_F32 = 0,
    BM_CORPUS_TYPE_F16,
    BM_CORPUS_TYPE_I32,
    BM_CORPUS_TYPE_U32,
    BM_CORPUS_TYPE_I16
} bm_corpus_type;

const char *bm_corpus_type_name(bm_corpus_type type);
size_t bm_corpus_type_size(bm_corpus_type type);

// What a reference reads. x and y hold stride elements of the row's type, so a
// row that reads at an offset past the checked elements still reads inside the
// allocation, and a is the value bound at buffer 3.
typedef struct bm_corpus_inputs {
    const void *x;
    const void *y;
    uint32_t elements;
    uint32_t stride;
    // The threadgroup width the dispatch used.
    uint32_t threads_per_group;
    float a;
    // The literal a reference folds in. A run override replaces it so a patched
    // body can be compared against the value it was patched to.
    float constant;
} bm_corpus_inputs;

struct bm_corpus_entry;

// Writes the element at index that the row computes into out, in the row's own
// type, so a caller compares the two buffers byte for byte.
typedef void (*bm_corpus_reference)(const struct bm_corpus_entry *entry,
                                    const bm_corpus_inputs *inputs,
                                    uint32_t index, void *out);

// A symbol of the code section and where it starts inside the body.
typedef struct bm_corpus_program {
    char name[BM_CORPUS_NAME_BYTES];
    uint64_t offset;
} bm_corpus_program;

// The machine code inside __TEXT,__compute: the nested Mach-O's text section,
// where it starts inside __TEXT,__compute, and the programs its symbol table
// places in it, in order of offset.
typedef struct bm_corpus_code {
    uint64_t offset;
    size_t size;
    size_t program_count;
    bm_corpus_program programs[BM_CORPUS_MAX_PROGRAMS];
} bm_corpus_code;

typedef struct bm_corpus_entry {
    char name[BM_CORPUS_NAME_BYTES];
    bm_corpus_axis axis;
    char value[24];
    // The operation token the row substitutes.
    uint32_t op;
    bm_corpus_type type;
    // How many distinct elements the row loads and keeps live.
    uint32_t live;
    // The element offset the row reads at.
    uint32_t offset;
    // The buffer the row reads: 'x' or 'y'.
    char buffer;
    // 0 reads the grid position, 1 the threadgroup position, 2 the SIMD lane.
    uint32_t position;
    // The literal as the source spells it, and its value.
    char constant_text[24];
    float constant;
    // How many single-token changes of base this row makes: one per axis value
    // it sets away from the base kernel.
    uint8_t changes;
    // The full source of a special row, NULL for a row of the base kernel.
    const char *source;
    bm_corpus_reference reference;

    // Filled by bm_corpus_generate.
    unsigned char *body;
    bm_corpus_code code;
    // Where __TEXT,__compute sits in the slice, and how big it is, so a patch
    // can be described without reading the archive again.
    uint64_t compute_offset;
    uint64_t compute_size;
} bm_corpus_entry;

// The number of rows in the matrix.
size_t bm_corpus_count(void);

// The row at index, or NULL past the end. The pointer stays valid until the
// process exits.
bm_corpus_entry *bm_corpus_entry_at(size_t index);

// The row with this name, or NULL.
bm_corpus_entry *bm_corpus_find(const char *name);

// Whether the row's reference reads the literal, which is what --const
// replaces. A one-operand operation and a special row ignore it.
int bm_corpus_reads_constant(const bm_corpus_entry *entry);

// Whether two rows compute the same function of their inputs, either because
// their sources are identical or because their storage type makes two
// operations or two literals the same: on integer storage fadd and iadd both
// add, fmul and imul both multiply, a literal counts only as the integer it
// converts to, and adding -k times y is subtracting k times y.
int bm_corpus_same_function(const bm_corpus_entry *first,
                            const bm_corpus_entry *second);

// The SHA-256 of size bytes at bytes, as 64 lowercase hexadecimal digits and a
// terminator, which is the form an index entry carries.
void bm_corpus_sha256(const void *bytes, size_t size, char out[65]);

// The architecture name of the default Metal device and the macOS build, which
// an index entry records next to each body. Returns BM_ERR_METAL when this
// machine has no Metal device.
bm_status bm_corpus_environment(char *arch, size_t arch_size, char *build,
                               size_t build_size);

// Writes the Metal source of entry into out, terminated. Returns BM_ERR_ARG for
// a null argument or a buffer too small for the source.
bm_status bm_corpus_source(const bm_corpus_entry *entry, char *out, size_t size);

// Reads the code range out of the nested Mach-O that __TEXT,__compute holds.
// Returns BM_ERR_FORMAT when the bytes are not a Mach-O with a text section.
bm_status bm_corpus_code_range(const unsigned char *compute, size_t size,
                               bm_corpus_code *code);

// Compiles the row with MTLMathModeSafe and serializes its one pipeline into a
// binary archive at archive_path.
bm_status bm_corpus_compile(const bm_corpus_entry *entry,
                            const char *archive_path, char *message,
                            size_t message_size);

// Compiles every row at runtime, serializes its pipeline into a binary archive,
// and copies the machine code of __TEXT,__compute into the row's body. On
// failure message holds the first error and the rows keep whatever body they
// already had. The bodies are released by bm_corpus_release.
bm_status bm_corpus_generate(char *message, size_t message_size);

// Releases every generated body. Generating again after this starts fresh.
void bm_corpus_release(void);

// The number of distinct sources and distinct bodies among the generated rows.
void bm_corpus_distinct(size_t *sources, size_t *bodies);

// Writes index.json for the generated rows.
bm_status bm_corpus_write_index(FILE *out, const char *arch, const char *build);

// Writes <name>.metal, <name>.bin and index.json for every generated row into
// directory, creating it when needed.
bm_status bm_corpus_write(const char *directory, const char *arch,
                          const char *build, char *message,
                          size_t message_size);

// Compiles count kernels that are not rows of the matrix and writes their
// <name>.metal, <name>.bin and index.json into directory. Each sets two axes
// of the base kernel away from it, drawn from seed, mostly to values the
// matrix does not hold, and no two share a source with each other or with a
// row. The same seed writes the same kernels.
bm_status bm_corpus_write_random(const char *directory, size_t count,
                                 uint64_t seed, const char *arch,
                                 const char *build, char *message,
                                 size_t message_size);

// Compares the generated rows with the corpus in directory: every body, every
// source and the index. Writes one line per difference to report, naming the
// file and the first offset that differs, and sets differences to their count.
// Returns BM_OK when the comparison ran, whatever it found.
bm_status bm_corpus_check(const char *directory, const char *arch,
                          const char *build, FILE *report,
                          size_t *differences);

// What one dispatch of a row produced, with the inputs it read.
typedef struct bm_corpus_output {
    bm_corpus_type type;
    uint32_t elements;
    uint32_t stride;
    uint32_t threads_per_group;
    void *x;
    void *y;
    void *out;
} bm_corpus_output;

void bm_corpus_output_free(bm_corpus_output *output);

// Reloads the row's pipeline from the archive at archive_path with
// MTLPipelineOptionFailOnBinaryArchiveMiss and runs elements threads. An
// archive that does not hold the row's pipeline is BM_ERR_METAL, never a
// compile from source.
bm_status bm_corpus_execute(const bm_corpus_entry *entry,
                            const char *archive_path, uint32_t elements,
                            bm_corpus_output *output, char *message,
                            size_t message_size);

// Compiles the named row into a temporary archive, replaces its code with the
// file at body_path when that is not NULL, and executes it. A body of a
// different length than the row's code is BM_ERR_ARG, so a patch can never move
// the code that follows it.
bm_status bm_corpus_dispatch(const char *name, const char *body_path,
                             uint32_t elements, bm_corpus_output *output,
                             char *message, size_t message_size);

// What one comparison reported.
typedef struct bm_corpus_result {
    uint32_t elements;
    uint32_t mismatches;
    // The first index whose output differed from the reference, or elements
    // when none did.
    uint32_t first_mismatch;
} bm_corpus_result;

// Counts the elements of output that differ from the reference of entry.
// BM_ERR_ARG when entry stores another type than the output, or when
// have_constant is set and the reference does not read the literal.
bm_status bm_corpus_compare(const bm_corpus_entry *entry,
                            const bm_corpus_output *output, int have_constant,
                            float constant, bm_corpus_result *result,
                            char *message, size_t message_size);

// What a cross comparison counted over the ordered pairs of distinct rows of
// one type.
typedef struct bm_corpus_cross_result {
    size_t pairs;
    // Pairs whose output differs from the reference somewhere.
    size_t mismatched;
    // Pairs that bm_corpus_same_function calls one function.
    size_t equal;
    // Comparisons, a row against its own reference included, whose outcome
    // contradicts bm_corpus_same_function.
    size_t unexpected;
} bm_corpus_cross_result;

// Compares outputs[i], what row i produced, with the reference of every row of
// its type, for every one of the bm_corpus_count() rows. Two rows that compute
// different functions must disagree somewhere, or a row cannot fail its own
// reference when its operation is wrong; two that compute the same function,
// and a row and its own reference, must agree everywhere. Writes one line to
// report per comparison that breaks this. Returns BM_OK when every comparison
// ran, whatever it found.
bm_status bm_corpus_cross(const bm_corpus_output *outputs, FILE *report,
                          bm_corpus_cross_result *result, char *message,
                          size_t message_size);

// Dispatches the named row and compares it with the reference of ref_name,
// which defaults to the row itself.
//
// BM_ERR_METAL means Metal refused the pipeline; BM_ERR_ARG means the row, the
// reference, the literal or the patch does not fit; BM_ERR_READ is a body file
// that cannot be read.
bm_status bm_corpus_run(const char *name, const char *body_path,
                        const char *ref_name, int have_constant,
                        float constant, uint32_t elements,
                        bm_corpus_result *result, char *message,
                        size_t message_size);

#ifdef __cplusplus
}
#endif

#endif
