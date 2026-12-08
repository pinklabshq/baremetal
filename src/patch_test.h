// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_PATCH_TEST_H
#define BAREMETAL_PATCH_TEST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Matches of the literal's bytes a search lists. The count stays exact; the
// offsets past the sixteenth are not listed.
#define BM_PATCH_MAX_MATCHES 16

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

#ifdef __cplusplus
}
#endif

#endif
