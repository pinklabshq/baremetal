// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GPU_SAXPY_H
#define BAREMETAL_GPU_SAXPY_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/archive.h>
#include <baremetal/results.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// The function both kernels define: the host whose archive carries a listing,
// and the compiled saxpy-f32 row of the corpus.
#define BM_SAXPY_FUNCTION "base"

// The program of __TEXT,__text a listing replaces. The constant program before
// it stays as the compiler wrote it.
#define BM_SAXPY_PROGRAM "_agc.main"

// Words after the last element of out that the run fills with
// BM_SAXPY_SENTINEL and checks afterwards, so a thread that writes past n
// counts as a mismatch.
#define BM_SAXPY_GUARD_WORDS 64u
#define BM_SAXPY_SENTINEL 0x7fa5a5a5u

// The xorshift state the inputs are drawn from.
#define BM_SAXPY_SEED 0x2545f491u

// What the output is compared with.
typedef enum bm_saxpy_reference {
    // fmaf(a, x[i], y[i]): one rounding.
    BM_SAXPY_REF_FUSED = 0,
    // a * x[i] rounded, then + y[i] rounded: two roundings.
    BM_SAXPY_REF_SEPARATE,
} bm_saxpy_reference;

// Input classes. The normal set draws every element from BM_SAXPY_NORMAL;
// the special set cycles through all of them by element index.
typedef enum bm_saxpy_class {
    // x and y of either sign with exponents from -4 to 3, so no product or
    // sum is subnormal.
    BM_SAXPY_NORMAL = 0,
    // x, y or both a signed zero.
    BM_SAXPY_ZERO,
    // x or y infinite, or both, of opposite signs.
    BM_SAXPY_INFINITY,
    // x or y a NaN, quiet or signaling, with a payload.
    BM_SAXPY_NAN,
    // x or y subnormal.
    BM_SAXPY_SUBNORMAL_INPUT,
    // x near 2^-120 and y = -(a * x) rounded, so the exact result is the
    // product's rounding error, which is subnormal.
    BM_SAXPY_SUBNORMAL_RESULT,
    // x or y is FLT_MAX of either sign.
    BM_SAXPY_FLT_MAX,
} bm_saxpy_class;

#define BM_SAXPY_CLASS_COUNT 7

// The name a report prints for class, or NULL.
const char *bm_saxpy_class_name(bm_saxpy_class class_id);

typedef struct bm_saxpy_options {
    // A listing in the assembly syntax to run as the code of _agc.main inside
    // the host kernel's archive, or NULL to run the compiled saxpy-f32.
    const char *listing_path;
    // The host kernel's source, read only with a listing.
    const char *host_path;
    uint32_t n;
    float a;
    int special;
    bm_saxpy_reference reference;
    // Timed dispatches after the check; 0 times none.
    uint32_t reps;
    // Where to write out[0..n) as it came back from the check, or NULL.
    const char *dump_path;
    // Where to keep a copy of the archive that ran, or NULL.
    const char *archive_path;
} bm_saxpy_options;

typedef struct bm_saxpy_class_count {
    uint64_t elements;
    // Words of out that differ from the reference, bit for bit.
    uint64_t differ;
} bm_saxpy_class_count;

typedef struct bm_saxpy_result {
    // Words of out that differ from the reference, plus guard words that no
    // longer hold the sentinel, over the check and, with reps, over the output
    // the last timed dispatch left.
    uint64_t mismatches;
    uint64_t guard_changed;
    bm_saxpy_class_count classes[BM_SAXPY_CLASS_COUNT];
    // GPU time of the check dispatch.
    double gpu_ms;
    uint32_t threads_per_group;
    uint64_t code_bytes;
} bm_saxpy_result;

// Finds the code of _agc.main in the archive's __TEXT,__compute: from the
// program's symbol to the end of the nested __TEXT,__text, where the program
// ends with its stop. file_offset counts from the start of the file.
// BM_ERR_FORMAT when the archive holds no such program.
bm_status bm_saxpy_find_program(const bm_archive *archive,
                                uint64_t *file_offset, size_t *size);

// Writes code in place of _agc.main and lays the nested object and then the
// slice out again with bm_archive_replace_image_section and
// bm_archive_replace_section, so code may be longer or shorter than what it
// replaces. The bytes before the program stay. report, when not NULL, receives
// the fields the outer rebuild changed. A failure leaves archive as it was.
bm_status bm_saxpy_splice(bm_archive *archive, const unsigned char *code,
                          size_t size, bm_archive_rebuild *report);

// Draws the inputs for element i of a run with options and computes what the
// reference predicts for it. Exposed so a test can check the classes and the
// references without a GPU.
void bm_saxpy_inputs(const bm_saxpy_options *options, uint32_t n, float *x,
                     float *y);
float bm_saxpy_reference_value(bm_saxpy_reference reference, float a, float x,
                               float y);
bm_saxpy_class bm_saxpy_class_of(const bm_saxpy_options *options, uint32_t i);

// Builds the kernel's archive, splicing the assembled listing into the host's
// when options name one, and runs it from the archive alone with
// MTLPipelineOptionFailOnBinaryArchiveMiss over n threads. Compares every word
// of out with the reference on the CPU, and the guard words after it with the
// sentinel. With reps, then times that many dispatches under the run policy
// into timed, which must hold nothing, as bm_result_init leaves it, and checks
// the output again.
//
// Returns BM_ERR_ARG for a bad option, BM_ERR_FORMAT with the line in message
// for a listing that does not assemble, BM_ERR_READ or BM_ERR_WRITE for a
// file, BM_ERR_METAL when Metal refuses the kernel or the archive holds no
// pipeline for it, and BM_ERR_GPU when a command buffer fails. Mismatches are
// a result, not a failure.
bm_status bm_gpu_saxpy_run(const bm_saxpy_options *options,
                           bm_saxpy_result *result, bm_result *timed,
                           char *message, size_t message_size);

#ifdef __cplusplus
}
#endif

#endif
