// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_PATCH_TEST_H
#define BAREMETAL_PATCH_TEST_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <baremetal/archive.h>
#include <baremetal/results.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// The entry point of the kernel the run compiles. The archive carries this
// pipeline; a caller may ask for the pipeline under another name, which no
// archive here holds.
#define BM_PATCH_KERNEL "scale"

// Elements the run dispatches over. Each one is set to its index before the
// dispatch, so output i is i * value + 2.71828f and a reader knows what every
// element should hold.
#define BM_PATCH_ELEMENTS 1048576u

// Matches of the literal's bytes a search lists. The count stays exact; the
// offsets past the sixteenth are not listed.
#define BM_PATCH_MAX_MATCHES 16

// Edited outputs a report echoes, so a reader sees element 4, where the
// kernel's own factor shows up.
#define BM_PATCH_ECHO 8

// Mismatching elements a report lists for each dispatch, so a run whose output
// matches no reference shows what it produced instead.
#define BM_PATCH_MAX_MISMATCHES 8

// A function name is at most this many bytes, terminator included, so the
// report holds the name Metal was asked for whole.
#define BM_PATCH_FUNCTION_BYTES 64
#define BM_PATCH_SECTION_BYTES 40
#define BM_PATCH_PATH_BYTES 512
#define BM_PATCH_SIP_BYTES 16
#define BM_PATCH_BUILD_BYTES 32
#define BM_PATCH_DOMAIN_BYTES 64
#define BM_PATCH_ERROR_BYTES 256

// What a run concluded. Everything but BM_PATCH_NO_VERDICT is a way a run can
// end, and the command prints the name of it.
typedef enum bm_patch_verdict {
    // The run stopped before it could decide, or its outputs fit no verdict
    // below: the edited output matched neither the new value nor the unedited
    // output, or the control did not produce the kernel's own output. No JSON
    // document gives this a name.
    BM_PATCH_NO_VERDICT,
    // macOS refused the archive or the pipeline, and the report carries the
    // error it gave.
    BM_PATCH_REJECTED,
    // Every edited output equals the value only the new constant produces, and
    // every control output the value the kernel's own constant produces.
    BM_PATCH_EDITED_CODE_RAN,
    // The archive loaded but the GPU still produced the unedited output: every
    // control output is the value the kernel's own constant produces, and every
    // edited output equals the control output at the same index, so the
    // pipeline did not carry the replaced bytes.
    BM_PATCH_ORIGINAL_CODE_RAN,
    // The literal was not found exactly once, so there was nothing to replace.
    BM_PATCH_LITERAL_NOT_UNIQUE,
} bm_patch_verdict;

// The CPU reference an output was checked against: fmaf(i, value, c) in one
// fused multiply-add, or i * value with the product rounded to float before the
// sum. The GPU may take either. A dispatch's outputs are counted against each
// reference over the whole array, and the report keeps the reference with the
// smaller count and that count, so a clean dispatch is one whose every output
// equals the same reference.
typedef enum bm_patch_reference {
    BM_PATCH_REFERENCE_FMA,
    BM_PATCH_REFERENCE_MUL_ADD,
} bm_patch_reference;

// Every offset a search found the literal's four bytes at, in file order.
typedef struct bm_patch_literal {
    uint64_t offsets[BM_PATCH_MAX_MATCHES];
    // How many offsets are listed, and how many matches there were. The two
    // differ only for a buffer holding more than BM_PATCH_MAX_MATCHES.
    size_t count;
    size_t total;
} bm_patch_literal;

// Finds the little-endian bytes of the kernel's 3.14159f constant in bytes.
// A null buffer finds nothing, whatever size says.
bm_patch_literal bm_patch_find_literal(const unsigned char *bytes, size_t size);

// The verdict a search of matches leaves a run with: a patch needs exactly one
// offset to aim at, so any other count ends the run as literal_not_unique.
// Exactly one leaves the run without a verdict, because the GPU work that
// decides it has not run yet.
bm_patch_verdict bm_patch_literal_verdict(size_t matches);

// One output that differed from the reference its dispatch was checked against.
typedef struct bm_patch_mismatch {
    uint32_t index;
    float expected;
    float actual;
} bm_patch_mismatch;

// One dispatch's outputs checked against a value: the reference fewer outputs
// differ from, how many differ from it, and the first of them.
typedef struct bm_patch_check {
    bm_patch_reference reference;
    uint64_t mismatches;
    bm_patch_mismatch first[BM_PATCH_MAX_MISMATCHES];
    size_t first_count;
} bm_patch_check;

// What the outputs of both dispatches decide.
typedef struct bm_patch_judgement {
    // The edited outputs against value, and the control outputs against the
    // kernel's own 3.14159f.
    bm_patch_check edited;
    bm_patch_check control;
    bm_patch_verdict verdict;
} bm_patch_judgement;

// Checks count outputs of each dispatch, where output i is the kernel run on
// the value i, and decides the verdict:
//   edited_code_ran    when both mismatch counts are 0;
//   original_code_ran  when the control count is 0 and every edited output
//                      equals the control output at the same index;
//   BM_PATCH_NO_VERDICT otherwise, which covers a control with mismatches
//                      whatever the edited outputs hold.
// An output that is NaN where its reference is NaN counts as equal, so a run
// asked for NaN stays checkable. The first rule wins when the value is
// 3.14159f, whose edited and control outputs cannot differ.
void bm_patch_judge(const float *edited, const float *control, uint32_t count,
                    float value, bm_patch_judgement *out);

// What one run records. The fields are copied into the report, so nothing it
// carries has to outlive the call.
typedef struct bm_patch_report {
    bm_patch_verdict verdict;
    // 1 when macOS refused the archive or the pipeline for it.
    int rejected;
    char sip[BM_PATCH_SIP_BYTES];
    char macos_build[BM_PATCH_BUILD_BYTES];
    char source[BM_PATCH_PATH_BYTES];
    char function[BM_PATCH_FUNCTION_BYTES];
    char archive[BM_PATCH_PATH_BYTES];
    uint64_t elements;
    // 1 when both dispatches ran. The mismatch counts, references, outputs and
    // mismatch lists below describe a run only then.
    int dispatched;
    // The value written over the constant, which the edited outputs are
    // checked against.
    float new_value;
    // 0 when the run loaded an archive a caller named instead of searching one
    // it built, because there was nothing to search.
    int literal_searched;
    // 1 when the search found the literal exactly once. The section, both
    // offsets and old_value were read only then.
    int literal_found;
    // Where the literal sits: the nested section of __compute that holds it,
    // the offset inside that object, and the offset from the start of the file.
    char literal_section[BM_PATCH_SECTION_BYTES];
    uint64_t literal_offset;
    uint64_t literal_file_offset;
    // The value the archive's bytes held before the patch.
    float old_value;
    bm_patch_literal matches;
    // Outputs of the edited archive against the new value, and of the unedited
    // archive against the kernel's own value.
    uint64_t mismatches;
    bm_patch_reference reference;
    uint64_t control_mismatches;
    bm_patch_reference control_reference;
    // The first BM_PATCH_ECHO outputs of each dispatch, so a reader sees the
    // edited value and the kernel's own side by side.
    float outputs[BM_PATCH_ECHO];
    float control_outputs[BM_PATCH_ECHO];
    // The first outputs of each dispatch that differed from its reference.
    bm_patch_mismatch first_mismatches[BM_PATCH_MAX_MISMATCHES];
    size_t first_mismatch_count;
    bm_patch_mismatch control_first_mismatches[BM_PATCH_MAX_MISMATCHES];
    size_t control_first_mismatch_count;
    // 1 when a call into Metal failed, with its domain, code and description.
    int error;
    char error_domain[BM_PATCH_DOMAIN_BYTES];
    long error_code;
    char error_description[BM_PATCH_ERROR_BYTES];
} bm_patch_report;

// Searches the archive's __TEXT,__compute section for the kernel's constant
// and, only when it is there exactly once, writes value over it in memory.
// report receives the search, and when it found one match also the offsets,
// the nested section that holds the constant and the value its bytes held.
// Any other count writes nothing and leaves literal_found 0, so the caller
// ends the run as literal_not_unique.
//
// Returns BM_OK whether or not it wrote, BM_ERR_ARG for a null argument,
// BM_ERR_FORMAT when the archive holds no __TEXT,__compute section, and the
// status of the write otherwise.
bm_status bm_patch_replace_literal(bm_archive *archive, float value,
                                   bm_patch_report *report);

// The inputs of one run.
typedef struct bm_patch_options {
    // The Metal source compiled into both archives.
    const char *source_path;
    // The name the pipeline is built under. It is BM_PATCH_KERNEL unless a
    // caller asks for another, which makes Metal look for a pipeline the
    // archive cannot hold.
    const char *function;
    // An archive to load as the edited one, instead of building and patching
    // one. The control is compiled from source_path either way.
    const char *archive_path;
    // The value written over the literal.
    float value;
    // Receives a description of the first failure when it is not null.
    char *message;
    size_t message_size;
} bm_patch_options;

// One run's result: its samples are the GPU time of each dispatch, and its
// details attachment is the report, written by bm_patch_report_write_json.
typedef struct bm_patch_test {
    bm_result result;
    // Owned by the details attachment, so it lives until bm_patch_test_free.
    bm_patch_report *report;
} bm_patch_test;

// 1 when name can stand as the kernel's entry point: a letter or an underscore,
// then letters, digits and underscores, shorter than BM_PATCH_FUNCTION_BYTES.
int bm_patch_function_name_valid(const char *name);

// Compiles the kernel into an archive, writes a copy with the bytes of its
// constant replaced, and runs the edited and the unedited archive over
// BM_PATCH_ELEMENTS elements, comparing every output with both CPU references a
// single element can take.
//
// Returns BM_OK with a verdict for every run that reached one, including a run
// macOS refused, and BM_ERR_MISMATCH when both dispatches ran but their outputs
// reached no verdict under bm_patch_judge; either way the result and the report
// are the caller's to read and to release with bm_patch_test_free. Otherwise it
// returns BM_ERR_ARG for a missing option, a function name that is not valid or
// does not compile, or a source that does not name its entry point,
// BM_ERR_MEMORY when a buffer cannot be allocated, BM_ERR_READ when the source
// cannot be read, BM_ERR_WRITE when a temporary file cannot be written, the
// status of the compile that failed, BM_ERR_FORMAT when the archive holds no
// section to search, or BM_ERR_METAL when a dispatch failed or the control
// archive was refused, and releases the report itself.
bm_status bm_patch_test_run(const bm_patch_options *options, bm_patch_test *out);

// Releases the result and the report. Accepts a null pointer.
void bm_patch_test_free(bm_patch_test *test);

// The name the document gives a verdict, or null for BM_PATCH_NO_VERDICT.
const char *bm_patch_verdict_name(bm_patch_verdict verdict);

// The name the document gives a reference: "fma" or "mul_add".
const char *bm_patch_reference_name(bm_patch_reference reference);

// Writes the report as one JSON object: the opening brace at the current
// position, each field on its own line indented past depth, and the closing
// brace at depth * indent spaces with no newline after it, so the object can
// stand in a larger document. It is the writer the details attachment uses, and
// a command prints the same object to standard output by calling it with a
// depth of 0.
//
// A value that is not finite, such as the one a run writes when it is asked for
// NaN, is written as the string "nan" or "inf", because JSON has no number for
// it. Every offset is a string of hexadecimal digits, as bm archive dump writes
// them. A field the run did not read or reach is null: the verdict of a run
// that reached none, the literal's section, offsets and old value unless the
// search found it once, and the counts, references, outputs and mismatch lists
// of a run that dispatched nothing.
bm_status bm_patch_report_write_json(FILE *out, const void *ctx, int indent,
                                     int depth);

#ifdef __cplusplus
}
#endif

#endif
