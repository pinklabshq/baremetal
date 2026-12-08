// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "patch_test.h"

#define LITERAL_3_14159 "\xd0\x0f\x49\x40"

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

// A buffer of size bytes with the literal copied into each offset listed, so a
// search meets exactly the number of matches the case is about.
static unsigned char *buffer_with(const size_t *offsets, size_t count,
                                  size_t size)
{
    unsigned char *bytes = calloc(size, 1);
    if (bytes == NULL) {
        fprintf(stderr, "cannot allocate %zu bytes\n", size);
        exit(EXIT_FAILURE);
    }
    for (size_t i = 0; i < count; i++) {
        memcpy(bytes + offsets[i], LITERAL_3_14159, 4);
    }
    return bytes;
}

static void check_no_match(void)
{
    unsigned char bytes[64];
    memset(bytes, 0, sizeof bytes);

    bm_patch_literal found = bm_patch_find_literal(bytes, sizeof bytes);
    CHECK(found.total == 0);
    CHECK(found.count == 0);
    CHECK(bm_patch_literal_verdict(found.total) == BM_PATCH_LITERAL_NOT_UNIQUE);

    // A buffer too short to hold the literal at all holds no match either.
    memcpy(bytes, LITERAL_3_14159, 3);
    found = bm_patch_find_literal(bytes, 3);
    CHECK(found.total == 0);
    CHECK(bm_patch_literal_verdict(found.total) == BM_PATCH_LITERAL_NOT_UNIQUE);

    found = bm_patch_find_literal(NULL, 64);
    CHECK(found.total == 0);
    CHECK(found.count == 0);
}

static void check_one_match(void)
{
    // The last four bytes are the last place a match can start, so an offset
    // near the end of the buffer is where an off-by-one shows.
    const size_t offsets[] = {60};
    unsigned char *bytes = buffer_with(offsets, 1, 64);

    bm_patch_literal found = bm_patch_find_literal(bytes, 64);
    CHECK(found.total == 1);
    CHECK(found.count == 1);
    CHECK(found.offsets[0] == 60);
    CHECK(bm_patch_literal_verdict(found.total) == BM_PATCH_NO_VERDICT);
    free(bytes);
}

static void check_two_matches(void)
{
    const size_t offsets[] = {8, 40};
    unsigned char *bytes = buffer_with(offsets, 2, 64);

    bm_patch_literal found = bm_patch_find_literal(bytes, 64);
    CHECK(found.total == 2);
    CHECK(found.count == 2);
    CHECK(found.offsets[0] == 8);
    CHECK(found.offsets[1] == 40);
    CHECK(bm_patch_literal_verdict(found.total) == BM_PATCH_LITERAL_NOT_UNIQUE);
    free(bytes);
}

// A buffer holding more matches than a report lists keeps the count exact and
// lists the first BM_PATCH_MAX_MATCHES of them.
static void check_many_matches(void)
{
    size_t offsets[BM_PATCH_MAX_MATCHES + 4];
    for (size_t i = 0; i < sizeof offsets / sizeof offsets[0]; i++) {
        offsets[i] = i * 8;
    }
    size_t size = offsets[sizeof offsets / sizeof offsets[0] - 1] + 4;
    unsigned char *bytes = buffer_with(offsets, sizeof offsets / sizeof offsets[0],
                                       size);

    bm_patch_literal found = bm_patch_find_literal(bytes, size);
    CHECK(found.total == sizeof offsets / sizeof offsets[0]);
    CHECK(found.count == BM_PATCH_MAX_MATCHES);
    CHECK(found.offsets[0] == 0);
    CHECK(found.offsets[BM_PATCH_MAX_MATCHES - 1] ==
          (BM_PATCH_MAX_MATCHES - 1) * 8);
    free(bytes);
}

int main(void)
{
    check_no_match();
    check_one_match();
    check_two_matches();
    check_many_matches();

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
