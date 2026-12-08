// SPDX-License-Identifier: Apache-2.0
#include <string.h>

#include "patch_test.h"

// The bytes of the kernel's 3.14159f constant in the order the file holds
// them, which are the bytes a run searches for.
static const unsigned char literal_bytes[4] = {0xd0, 0x0f, 0x49, 0x40};

bm_patch_literal bm_patch_find_literal(const unsigned char *bytes, size_t size)
{
    bm_patch_literal found;
    memset(&found, 0, sizeof found);

    if (bytes == NULL || size < sizeof literal_bytes) {
        return found;
    }
    for (size_t at = 0; at <= size - sizeof literal_bytes; at++) {
        if (memcmp(bytes + at, literal_bytes, sizeof literal_bytes) != 0) {
            continue;
        }
        found.total++;
        if (found.count < BM_PATCH_MAX_MATCHES) {
            found.offsets[found.count] = at;
            found.count++;
        }
    }
    return found;
}

bm_patch_verdict bm_patch_literal_verdict(size_t matches)
{
    return matches == 1 ? BM_PATCH_NO_VERDICT : BM_PATCH_LITERAL_NOT_UNIQUE;
}
