// SPDX-License-Identifier: Apache-2.0
#include <baremetal/status.h>

const char *bm_status_str(bm_status status)
{
    switch (status) {
    case BM_OK:
        return "ok";
    case BM_ERR_ARG:
        return "invalid argument";
    case BM_ERR_SYSCTL:
        return "sysctl read failed";
    case BM_ERR_IOKIT:
        return "I/O registry read failed";
    case BM_ERR_METAL:
        return "no Metal device";
    case BM_ERR_WRITE:
        return "write failed";
    case BM_ERR_UNSUPPORTED:
        return "unsupported machine layout";
    case BM_ERR_FORMAT:
        return "malformed binary layout";
    case BM_ERR_RANGE:
        return "offset or size outside its container";
    case BM_ERR_READ:
        return "read failed";
    case BM_ERR_EMPTY:
        return "no samples";
    case BM_ERR_NONFINITE:
        return "not a finite number";
    case BM_ERR_MEMORY:
        return "out of memory";
    case BM_ERR_MISMATCH:
        return "output matches no expected value";
    case BM_ERR_CLOCK:
        return "the clock does not advance";
    case BM_ERR_GPU:
        return "GPU command buffer failed";
    case BM_ERR_PRIVILEGE:
        return "needs privileges the process does not have";
    }
    return "unknown status";
}
