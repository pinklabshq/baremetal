// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_STATUS_H
#define BAREMETAL_STATUS_H

#ifdef __cplusplus
extern "C" {
#endif

// One value per failure a call can report. Values are part of the interface:
// append new codes, never renumber an existing one.
typedef enum bm_status {
    BM_OK = 0,
    BM_ERR_ARG = -1,
    BM_ERR_SYSCTL = -2,
    BM_ERR_IOKIT = -3,
    BM_ERR_METAL = -4,
    BM_ERR_WRITE = -5,
    BM_ERR_UNSUPPORTED = -6,
    BM_ERR_FORMAT = -7,
    BM_ERR_RANGE = -8,
    BM_ERR_READ = -9,
    BM_ERR_EMPTY = -10,
    BM_ERR_NONFINITE = -11,
    BM_ERR_MEMORY = -12,
    BM_ERR_MISMATCH = -13,
    BM_ERR_CLOCK = -14,
    BM_ERR_GPU = -15,
    BM_ERR_PRIVILEGE = -16,
} bm_status;

// A short description of status for a message on stderr.
const char *bm_status_str(bm_status status);

#ifdef __cplusplus
}
#endif

#endif
