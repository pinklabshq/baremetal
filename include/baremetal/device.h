// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_DEVICE_H
#define BAREMETAL_DEVICE_H

#include <stddef.h>
#include <stdio.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Sizes of one cache level, in bytes.
typedef struct bm_cache_sizes {
    size_t l1i_bytes;
    size_t l1d_bytes;
    size_t l2_bytes;
} bm_cache_sizes;

typedef struct bm_device_info {
    char chip[64];
    char model[32];
    int gpu_gen;
    char gpu_variant[16];
    int gpu_cores;
    int p_cores;
    int e_cores;
    bm_cache_sizes p_cache;
    bm_cache_sizes e_cache;
    size_t cache_line_bytes;
    size_t page_bytes;
    size_t memory_bytes;
    size_t gpu_working_set_bytes;
    char macos_product_version[16];
    char macos_build[32];
} bm_device_info;

// Fills out from sysctl, the AGXAccelerator registry entry and the default
// Metal device. Returns BM_OK, or the status of the first source that failed.
bm_status bm_device_info_read(bm_device_info *out);

// Writes info to out as one JSON object. The opening brace goes at the current
// position, a key at each level is indented by indent spaces past depth, and
// the closing brace sits at depth * indent spaces with no newline after it, so
// a caller can put the object inside a larger document.
//
// Returns BM_OK, BM_ERR_ARG for a null argument or a negative indent or depth,
// or BM_ERR_WRITE when a write to out fails. A buffered stream reports a failed
// write only at its next flush, so the caller checks fflush and fclose for
// errors as well as this result.
bm_status bm_device_info_write_json(FILE *out, const bm_device_info *info,
                                    int indent, int depth);

#ifdef __cplusplus
}
#endif

#endif
