// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

#include "gemm_plan.h"

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

// The shapes bm apple times GEMMs at, and odd ones that leave a part block
// in every direction or a band of fewer block rows than the swizzle.
static const uint64_t shapes[][3] = {
    {64, 64, 64},     {128, 128, 128},   {256, 256, 256},  {512, 512, 512},
    {1024, 1024, 1024}, {2048, 2048, 2048}, {4096, 4096, 4096},
    {1, 4096, 4096},  {8, 4096, 4096},   {4096, 3, 4096},  {4096, 4096, 17},
    {1000, 1000, 1000}, {4097, 4097, 4097}, {1, 1, 1},     {33, 65, 17},
    {100, 7, 129},    {65, 4097, 3},     {520, 9, 1},      {1025, 1, 2049},
};

#define SHAPE_COUNT (sizeof shapes / sizeof shapes[0])

static void test_tile_check(void)
{
    bm_gemm_tile good = {64, 64, 16, 2, 2, 4, 8, 2};
    CHECK(bm_gemm_tile_check(&good, 4) == BM_OK);
    CHECK(bm_gemm_tile_check(&good, 2) == BM_OK);
    CHECK(bm_gemm_tile_threads(&good) == 128);
    // Two stages of 64 rows of 20 and 16 rows of 68.
    CHECK(bm_gemm_tile_memory(&good, 4) == (64 * 20 + 16 * 68) * 4 * 2);
    CHECK(bm_gemm_tile_memory(&good, 2) == (64 * 20 + 16 * 68) * 2 * 2);
    // One stage of 8 by 8 rows is smaller than 4 simdgroups' 8 by 8 floats.
    bm_gemm_tile small = {16, 16, 8, 2, 2, 0, 1, 1};
    CHECK(bm_gemm_tile_memory(&small, 2) == 4 * 64 * 4);
    bm_gemm_tile deep = {64, 64, 64, 2, 2, 4, 8, 1};
    CHECK(bm_gemm_tile_memory(&deep, 4) == (64 * 68 + 64 * 68) * 4);
    CHECK(bm_gemm_tile_check(&deep, 4) == BM_ERR_ARG);
    CHECK(bm_gemm_tile_check(&deep, 2) == BM_OK);
    deep.stages = 2;
    CHECK(bm_gemm_tile_check(&deep, 2) == BM_ERR_ARG);

    bm_gemm_tile bad[] = {
        {60, 64, 16, 2, 2, 4, 8, 2},   // 30 rows per simdgroup
        {64, 64, 12, 2, 2, 4, 8, 2},   // k step not a multiple of 8
        {64, 64, 16, 2, 2, 2, 8, 2},   // pad breaks 4-element rows
        {64, 64, 16, 2, 2, 4, 0, 2},   // no band
        {64, 64, 16, 2, 2, 4, 65, 2},  // band past 64
        {64, 64, 16, 2, 2, 4, 8, 0},   // no stage
        {64, 64, 16, 2, 2, 4, 8, 3},   // three stages
        {256, 256, 32, 8, 8, 0, 1, 1}, // 2048 threads
        {0, 64, 16, 2, 2, 4, 8, 2},
    };
    for (size_t b = 0; b < sizeof bad / sizeof bad[0]; b++) {
        CHECK(bm_gemm_tile_check(&bad[b], 4) == BM_ERR_ARG);
    }
    CHECK(bm_gemm_tile_check(NULL, 4) == BM_ERR_ARG);
    CHECK(bm_gemm_tile_check(&good, 3) == BM_ERR_ARG);
}

static void test_plan_limits(void)
{
    bm_gemm_tile tile = {64, 64, 16, 2, 2, 4, 8, 2};
    bm_gemm_plan plan;
    CHECK(bm_gemm_plan_make(0, 64, 64, &tile, 4, &plan) == BM_ERR_ARG);
    CHECK(bm_gemm_plan_make(64, 0, 64, &tile, 4, &plan) == BM_ERR_ARG);
    CHECK(bm_gemm_plan_make(64, 64, 0, &tile, 4, &plan) == BM_ERR_ARG);
    CHECK(bm_gemm_plan_make(64, 64, 64, NULL, 4, &plan) == BM_ERR_ARG);
    CHECK(bm_gemm_plan_make(64, 64, 64, &tile, 4, NULL) == BM_ERR_ARG);
    // A has 2^32 elements: past what 32-bit indices reach.
    CHECK(bm_gemm_plan_make(65536, 64, 65536, &tile, 4, &plan) ==
          BM_ERR_ARG);
    CHECK(bm_gemm_plan_make(65535, 65535, 65535, &tile, 4, &plan) == BM_OK);
    CHECK(plan.tiles_m == 1024 && plan.tiles_n == 1024 &&
          plan.groups == 1024 * 1024);
    CHECK(plan.edge_m && plan.edge_n && plan.edge_k);

    CHECK(bm_gemm_plan_make(4097, 4097, 4097, &tile, 4, &plan) == BM_OK);
    CHECK(plan.tiles_m == 65 && plan.tiles_n == 65 && plan.groups == 4225);
    CHECK(plan.threads == 128);
    CHECK(plan.edge_m && plan.edge_n && plan.edge_k);
    CHECK(bm_gemm_plan_make(4096, 4096, 4096, &tile, 4, &plan) == BM_OK);
    CHECK(plan.tiles_m == 64 && plan.groups == 4096);
    CHECK(!plan.edge_m && !plan.edge_n && !plan.edge_k);
    CHECK(bm_gemm_plan_make(1, 4096, 4096, &tile, 4, &plan) == BM_OK);
    CHECK(plan.tiles_m == 1 && plan.tiles_n == 64 && plan.edge_m &&
          !plan.edge_n && !plan.edge_k);
    CHECK(bm_gemm_plan_make(4096, 4096, 17, &tile, 4, &plan) == BM_OK);
    CHECK(!plan.edge_m && !plan.edge_n && plan.edge_k);
}

// Every block of C belongs to exactly one threadgroup, starts on the block
// grid inside C, and the blocks clipped to C cover it exactly once.
static void check_cover(const bm_gemm_plan *plan)
{
    uint32_t tiles = plan->tiles_m * plan->tiles_n;
    unsigned char *seen = calloc(tiles, 1);
    CHECK(seen != NULL);
    if (seen == NULL) {
        return;
    }
    uint64_t covered = 0;
    int bad = 0;
    for (uint32_t g = 0; g < plan->groups; g++) {
        uint32_t row = 0;
        uint32_t col = 0;
        bm_gemm_block_of(plan, g, &row, &col);
        if (row % plan->tile.bm != 0 || col % plan->tile.bn != 0 ||
            row >= plan->m || col >= plan->n) {
            bad++;
            continue;
        }
        uint32_t index = row / plan->tile.bm * plan->tiles_n +
                         col / plan->tile.bn;
        bad += seen[index]++ != 0;
        uint64_t rows = plan->m - row < plan->tile.bm ? plan->m - row
                                                      : plan->tile.bm;
        uint64_t cols = plan->n - col < plan->tile.bn ? plan->n - col
                                                      : plan->tile.bn;
        covered += rows * cols;
    }
    if (bad != 0 || covered != (uint64_t)plan->m * plan->n) {
        fprintf(stderr, "cover %ux%ux%u tile %ux%ux%u swizzle %u: %d bad, "
                        "%llu of %llu elements\n",
                plan->m, plan->n, plan->k, plan->tile.bm, plan->tile.bn,
                plan->tile.bk, plan->tile.swizzle, bad,
                (unsigned long long)covered,
                (unsigned long long)plan->m * plan->n);
    }
    CHECK(bad == 0);
    CHECK(covered == (uint64_t)plan->m * plan->n);
    free(seen);
}

static void test_cover(void)
{
    const bm_gemm_tile tiles[] = {
        {64, 64, 16, 2, 2, 4, 8, 2},
        {64, 64, 16, 2, 2, 4, 1, 1},
        {32, 64, 16, 1, 2, 0, 3, 2},
        {64, 32, 32, 2, 1, 8, 64, 1},
    };
    for (size_t t = 0; t < sizeof tiles / sizeof tiles[0]; t++) {
        for (size_t s = 0; s < SHAPE_COUNT; s++) {
            bm_gemm_plan plan;
            CHECK(bm_gemm_plan_make(shapes[s][0], shapes[s][1], shapes[s][2],
                                    &tiles[t], 4, &plan) == BM_OK);
            check_cover(&plan);
        }
    }
}

// The tile chosen for every shape and precision builds and plans.
static void test_choose(void)
{
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        for (size_t s = 0; s < SHAPE_COUNT; s++) {
            bm_gemm_tile tile =
                bm_gemm_choose(shapes[s][0], shapes[s][1], shapes[s][2], bytes);
            CHECK(bm_gemm_tile_check(&tile, bytes) == BM_OK);
            bm_gemm_plan plan;
            CHECK(bm_gemm_plan_make(shapes[s][0], shapes[s][1], shapes[s][2],
                                    &tile, bytes, &plan) == BM_OK);
            check_cover(&plan);
        }
    }
}

static int run_unit(void)
{
    test_tile_check();
    test_plan_limits();
    test_cover();
    test_choose();
    if (failures == 0) {
        printf("test_gemm: all checks passed\n");
    }
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

// Runs both kernels at three small and two odd shapes and expects every
// result to pass the summation bound and the exact-input check.
static int run_hardware(void)
{
    const char *command =
        BM_BINARY " apple gemm.ours.f32 gemm.ours.f16 --reps 3"
                  " --size 64x64x64 --size 128x128x128 --size 256x256x256"
                  " --size 33x65x17 --size 100x7x129";
    FILE *pipe = popen(command, "r");
    CHECK(pipe != NULL);
    if (pipe == NULL) {
        return EXIT_FAILURE;
    }
    char line[2048];
    int results = 0;
    while (fgets(line, sizeof line, pipe) != NULL) {
        printf("%s", line);
        if (strncmp(line, "apple.gemm.ours.", 16) != 0) {
            continue;
        }
        results++;
        CHECK(strstr(line, " check=pass ") != NULL);
        CHECK(strstr(line, "bound=acc_f32") != NULL);
        CHECK(strstr(line, " exact_mismatches=0]") != NULL);
    }
    int status = pclose(pipe);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(results == 10);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return run_hardware();
    }
    return run_unit();
}
