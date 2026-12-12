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
    // Half of the 64 by 64 block of C that a float16 threadgroup holds is
    // smaller than the staged blocks of this deep tile.
    CHECK(bm_gemm_tile_memory(&good, 2) == (64 * 20 + 16 * 68) * 2 * 2);
    // One stage of 8 by 8 rows is smaller than the 16 by 16 block of C a
    // float16 threadgroup holds.
    // With one simdgroup down the block, half the block is not whole rows of
    // simdgroups, so a float16 threadgroup holds all 64 rows of C at once.
    bm_gemm_tile tall = {64, 64, 16, 1, 2, 4, 8, 2};
    CHECK(bm_gemm_tile_memory(&tall, 2) == 64 * 68 * 4);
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
    // Every matrix fits, but a band of 64 block rows spans 64 * 2^26 blocks
    // of an 8-wide tile, past the 32-bit count the kernel places blocks with.
    bm_gemm_tile wide = {64, 8, 16, 2, 1, 4, 64, 2};
    CHECK(bm_gemm_plan_make(4, 1u << 29, 4, &wide, 4, &plan) == BM_ERR_ARG);
    CHECK(bm_gemm_plan_cover(4, 1u << 29, 4, &wide, 4, &plan) == BM_ERR_ARG);
    CHECK(bm_gemm_plan_make(4, 1u << 28, 4, &wide, 4, &plan) == BM_OK);
    CHECK(bm_gemm_plan_make(65535, 65535, 65535, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    CHECK(plan.passes[0].tiles_m == 1024 && plan.passes[0].tiles_n == 1024 &&
          plan.passes[0].groups == 1024 * 1024);
    CHECK(plan.edge_m && plan.edge_n && plan.edge_k);

    CHECK(bm_gemm_plan_make(4096, 4096, 4096, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    CHECK(plan.passes[0].tiles_m == 64 && plan.passes[0].groups == 4096);
    CHECK(!plan.edge_m && !plan.edge_n && !plan.edge_k);

    // One element past the block grid: the blocks tile divides evenly, then a
    // column of blocks one 8 by 8 matrix wide and a row of them one tall.
    CHECK(bm_gemm_plan_make(4097, 4097, 4097, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 3);
    CHECK(plan.passes[0].row0 == 0 && plan.passes[0].col0 == 0 &&
          plan.passes[0].rows == 4096 && plan.passes[0].cols == 4096);
    CHECK(plan.passes[0].tiles_m == 64 && plan.passes[0].tiles_n == 64);
    CHECK(plan.passes[1].row0 == 0 && plan.passes[1].col0 == 4096 &&
          plan.passes[1].rows == 4097 && plan.passes[1].cols == 1);
    CHECK(plan.passes[1].tile.bm == 64 && plan.passes[1].tile.bn == 8);
    CHECK(plan.passes[1].tile.sg_n == 1 && plan.passes[1].threads == 64);
    CHECK(plan.passes[1].tiles_m == 65 && plan.passes[1].groups == 65);
    CHECK(plan.passes[2].row0 == 4096 && plan.passes[2].col0 == 0 &&
          plan.passes[2].rows == 1 && plan.passes[2].cols == 4096);
    CHECK(plan.passes[2].tile.bm == 8 && plan.passes[2].tile.bn == 64);
    CHECK(plan.passes[2].tile.sg_m == 1 && plan.passes[2].threads == 64);
    CHECK(plan.passes[2].tiles_n == 64 && plan.passes[2].groups == 64);
    CHECK(plan.edge_m && plan.edge_n && plan.edge_k);

    // A part narrower than the tile's own blocks cost of rereading A and B:
    // one dispatch over all of C, whose blocks past the edge do the padding's
    // worth of arithmetic instead.
    CHECK(bm_gemm_plan_make(4096, 4104, 4096, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1 && plan.passes[0].tiles_n == 65);
    CHECK(bm_gemm_plan_make(4104, 4096, 4096, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1 && plan.passes[0].tiles_m == 65);
    // A part narrow enough to take a tile of its own, in a product large enough
    // that a dispatch is not most of its time: the part blocks read A and B
    // again for less than the padding costs, and their two passes run beside
    // the main one.
    CHECK(bm_gemm_plan_make(1100, 900, 700, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.concurrent == 1);
    CHECK(plan.passes[0].tiles_m == 17 && plan.passes[0].tiles_n == 14);
    CHECK(plan.passes[1].cols == 4 && plan.passes[1].tile.bn == 8);
    CHECK(plan.passes[2].rows == 12 && plan.passes[2].tile.bm == 16);
    CHECK(bm_gemm_plan_make(1100, 900, 700, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.concurrent == 1);
    // A part of one block row of a product that size: the part blocks read A
    // and B again for less than the padding would cost, so they take a
    // dispatch each.
    CHECK(bm_gemm_plan_make(4097, 4097, 4097, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 3);
    CHECK(bm_gemm_plan_make(4097, 4097, 4097, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 3);

    // Parts too wide to narrow either way run as one dispatch.
    CHECK(bm_gemm_plan_make(4096, 4136, 4096, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1 && plan.passes[0].tiles_n == 65);
    CHECK(bm_gemm_plan_make(1000, 1000, 1000, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    CHECK(plan.passes[0].rows == 1000 && plan.passes[0].tiles_m == 16);

    // In float32 the fold's padding costs more than the plan used to charge it,
    // so edges of 8 to 24 take the part passes where they used to fold, and an
    // edge of 32 folds: the sweep of edges in docs/gpu-gemm.md.
    CHECK(bm_gemm_plan_make(1040, 1040, 1040, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.concurrent == 1);
    CHECK(plan.passes[1].cols == 16 && plan.passes[1].tile.bn == 16);
    CHECK(bm_gemm_plan_make(1048, 1048, 1048, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 3);
    CHECK(bm_gemm_plan_make(600, 600, 600, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 3);
    CHECK(bm_gemm_plan_make(1056, 1056, 1056, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1 && plan.passes[0].tiles_n == 17);
    CHECK(bm_gemm_plan_make(800, 800, 800, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    // One narrow part beside a 33 to 48 part is still weighed, and wins: the
    // narrow pass fills the wave the main one leaves empty, and the 40-wide
    // edge narrows to a 48-wide part tile keeping both simdgroups.
    CHECK(bm_gemm_plan_make(776, 808, 776, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.passes[2].tile.bm == 8);
    CHECK(plan.passes[1].tile.bn == 48 && plan.passes[1].tile.sg_n == 2);

    CHECK(bm_gemm_plan_make(1, 4096, 4096, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    CHECK(plan.passes[0].rows == 1 && plan.passes[0].cols == 4096 &&
          plan.passes[0].tiles_n == 64);
    CHECK(plan.edge_m && !plan.edge_n && !plan.edge_k);
    CHECK(bm_gemm_plan_make(4096, 4096, 17, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1 && !plan.edge_m && !plan.edge_n && plan.edge_k);

    // Parts wider than half the 64-wide tile go either way by the share of C's
    // area the fold pads to: in float16 at 7 percent and above they split (with
    // edges of 33 to 48 narrowing to a 48-wide part tile), below it they fold,
    // and float32 folds unless a 2-block side carries a 33 to 48 edge.
    CHECK(bm_gemm_plan_make(552, 808, 552, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.concurrent == 1);
    CHECK(plan.passes[0].rows == 512 && plan.passes[0].cols == 768);
    CHECK(plan.passes[1].cols == 40 && plan.passes[1].tile.bn == 48);
    CHECK(plan.passes[2].rows == 40 && plan.passes[2].tile.bm == 48);
    CHECK(bm_gemm_plan_make(552, 680, 300, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.concurrent == 1);
    CHECK(bm_gemm_plan_make(552, 680, 300, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    CHECK(bm_gemm_plan_make(616, 1000, 300, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 1 && plan.passes[0].tiles_m == 10);
    CHECK(bm_gemm_plan_make(872, 872, 300, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    CHECK(bm_gemm_plan_make(876, 508, 64, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    CHECK(bm_gemm_plan_make(500, 756, 64, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);

    // A row range of a product, covered whole in one dispatch.
    CHECK(bm_gemm_plan_cover(300, 4096, 4096, &tile, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1 && plan.small == 0 && plan.splits == 1);
    CHECK(bm_gemm_scratch_bytes(&plan) == 0);
    CHECK(plan.passes[0].rows == 300 && plan.passes[0].cols == 4096);
    CHECK(plan.passes[0].tiles_m == 5 && plan.passes[0].groups == 5 * 64);
}

// Every block of C belongs to exactly one threadgroup of one pass and starts on
// that pass's block grid, the blocks clipped to the pass's rows and columns
// cover them exactly once, and the passes' regions cover C exactly once.
static void check_cover(const bm_gemm_plan *plan)
{
    if (plan->small) {
        // Every block of C is one simdgroup's work, in groups of
        // BM_GEMM_SMALL_SIMDGROUPS, so the last group is the only one that can
        // run past the last block.
        uint64_t blocks_of_c = (uint64_t)(plan->m / 8) * (plan->n / 8);
        const bm_gemm_pass *pass = &plan->passes[0];
        CHECK(plan->pass_count == 1);
        CHECK(pass->threads == BM_GEMM_SMALL_SIMDGROUPS * 32);
        CHECK((uint64_t)pass->groups * BM_GEMM_SMALL_SIMDGROUPS >= blocks_of_c);
        CHECK((uint64_t)(pass->groups - 1) * BM_GEMM_SMALL_SIMDGROUPS <
              blocks_of_c);
        return;
    }
    uint64_t covered_c = 0;
    for (uint32_t p = 0; p < plan->pass_count; p++) {
        const bm_gemm_pass *pass = &plan->passes[p];
        uint32_t tiles = pass->tiles_m * pass->tiles_n;
        CHECK(pass->rows != 0 && pass->cols != 0);
        CHECK((uint64_t)pass->row0 + pass->rows <= plan->m);
        CHECK((uint64_t)pass->col0 + pass->cols <= plan->n);
        CHECK(pass->groups == tiles);
        CHECK(pass->threads ==
              bm_gemm_tile_threads(&pass->tile));
        unsigned char *seen = calloc(tiles, 1);
        CHECK(seen != NULL);
        if (seen == NULL) {
            return;
        }
        uint64_t covered = 0;
        int bad = 0;
        for (uint32_t g = 0; g < pass->groups; g++) {
            uint32_t row = 0;
            uint32_t col = 0;
            bm_gemm_block_of(plan, p, g, &row, &col);
            if (row < pass->row0 || col < pass->col0 ||
                row >= pass->row0 + pass->rows ||
                col >= pass->col0 + pass->cols ||
                (row - pass->row0) % pass->tile.bm != 0 ||
                (col - pass->col0) % pass->tile.bn != 0) {
                bad++;
                continue;
            }
            uint32_t index = (row - pass->row0) / pass->tile.bm *
                                 pass->tiles_n +
                             (col - pass->col0) / pass->tile.bn;
            bad += seen[index]++ != 0;
            uint64_t rows = pass->rows - (row - pass->row0) < pass->tile.bm
                                ? pass->rows - (row - pass->row0)
                                : pass->tile.bm;
            uint64_t cols = pass->cols - (col - pass->col0) < pass->tile.bn
                                ? pass->cols - (col - pass->col0)
                                : pass->tile.bn;
            covered += rows * cols;
        }
        if (bad != 0 || covered != (uint64_t)pass->rows * pass->cols) {
            fprintf(stderr, "cover pass %u of %ux%ux%u tile %ux%ux%u "
                            "swizzle %u at %u,%u: %d bad, %llu of %llu "
                            "elements\n",
                    p, plan->m, plan->n, plan->k, pass->tile.bm,
                    pass->tile.bn, pass->tile.bk, pass->tile.swizzle,
                    pass->row0, pass->col0, bad,
                    (unsigned long long)covered,
                    (unsigned long long)pass->rows * pass->cols);
        }
        CHECK(bad == 0);
        CHECK(covered == (uint64_t)pass->rows * pass->cols);
        covered_c += covered;
        free(seen);
    }
    // The regions are rectangles inside C, so covering C's elements once each
    // means covering C once.
    if (covered_c != (uint64_t)plan->m * plan->n) {
        fprintf(stderr, "cover %ux%ux%u: %llu of %llu elements\n", plan->m,
                plan->n, plan->k, (unsigned long long)covered_c,
                (unsigned long long)plan->m * plan->n);
    }
    CHECK(covered_c == (uint64_t)plan->m * plan->n);
    for (uint32_t a = 0; a < plan->pass_count; a++) {
        for (uint32_t b = a + 1; b < plan->pass_count; b++) {
            const bm_gemm_pass *x = &plan->passes[a];
            const bm_gemm_pass *y = &plan->passes[b];
            int overlap = x->row0 < y->row0 + y->rows &&
                          y->row0 < x->row0 + x->rows &&
                          x->col0 < y->col0 + y->cols &&
                          y->col0 < x->col0 + x->cols;
            CHECK(!overlap);
        }
    }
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
    // A product of at most 512 cubed takes a 32 by 32 block of C, whose grid
    // reaches the GPU's cores; a larger one takes 64 by 64, whose blocks read A
    // and B half as often per element of C.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        bm_gemm_tile small = bm_gemm_choose(512, 512, 256, bytes);
        CHECK(small.bm == 32 && small.bn == 32 && small.bk == 16);
        // A float16 block with a long k steps twice as deep.
        CHECK(bm_gemm_choose(512, 512, 512, bytes).bk == (bytes == 2 ? 32 : 16));
        CHECK(bm_gemm_choose(512, 512, 257, bytes).bk == (bytes == 2 ? 32 : 16));
        CHECK(bm_gemm_choose(512, 512, 256, bytes).bk == 16);
        CHECK(small.sg_m == 2 && small.sg_n == 2 && small.stages == 2);
        bm_gemm_tile large = bm_gemm_choose(1024, 1024, 1024, bytes);
        CHECK(large.bm == 64 && large.bn == 64 && large.bk == 16);
        CHECK(bm_gemm_choose(512, 512, 512, bytes).bm == 32);
        CHECK(bm_gemm_choose(513, 512, 512, bytes).bm == 64);
    }
    // A product a little past 512 whose grid of 64 by 64 blocks is small takes
    // the 32 by 32 block instead, at the depth its precision wants.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        const uint32_t depth = bytes == 2 ? 32 : 16;
        bm_gemm_tile tile = bm_gemm_choose(560, 560, 560, bytes);
        CHECK(tile.bm == 32 && tile.bn == 32 && tile.bk == depth);
        CHECK(bm_gemm_choose(544, 544, 544, bytes).bm == 32);
        CHECK(bm_gemm_choose(576, 576, 576, bytes).bm == 32);
        CHECK(bm_gemm_choose(640, 640, 640, bytes).bm == 32);
        CHECK(bm_gemm_choose(736, 736, 736, bytes).bm == 32);
        CHECK(bm_gemm_choose(544, 736, 544, bytes).bm == 32);
        // A last block of 64 less than half used leaves the coarse block the
        // cheaper of the two in float16, and in float32 from the width a part
        // pass is worth its restream up.
        CHECK(bm_gemm_choose(600, 600, 600, 2).bm == 64);
        CHECK(bm_gemm_choose(600, 600, 600, 4).bm == 32);
        CHECK(bm_gemm_choose(720, 720, 720, bytes).bm == 64);
        CHECK(bm_gemm_choose(664, 664, 664, 4).bm == 64);
        // So does a grid past the last side the finer block wins on.
        CHECK(bm_gemm_choose(1000, 1000, 1000, bytes).bm == 64);
        CHECK(bm_gemm_choose(1024, 1024, 1024, bytes).bm == 64);
        // Mid-sized 40 to 79 block grids with whole or >= 25-wide 64-edges
        // halve to 32 by 32 while >= 80-block grids and narrow <= 24-wide
        // edges keep the coarse block.
        CHECK(bm_gemm_choose(512, 560, 560, bytes).bm == 32);
        CHECK(bm_gemm_choose(512, 648, 560, bytes).bm == 64);
        CHECK(bm_gemm_choose(512, 600, 560, bytes).bm == 64);
    }
    // A side whose last block of 64 is a sliver takes the 32 by 64 block, which
    // halves the work its edge leaves and costs little to restream.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        bm_gemm_tile tile = bm_gemm_choose(520, 520, 520, bytes);
        CHECK(tile.bm == 32 && tile.bn == 64 && tile.bk == 16);
        CHECK(tile.sg_m == 2 && tile.sg_n == 2 && tile.stages == 2);
        CHECK(bm_gemm_choose(516, 516, 400, bytes).bn == 64);
        CHECK(bm_gemm_choose(580, 580, 2000, bytes).bn == 64);
        CHECK(bm_gemm_choose(584, 584, 300, bytes).bn == 64);
        // A last block of 12 or 16 is wide enough for the part pass to pay and
        // too wide for the halved block to save, so both keep the coarse one.
        CHECK(bm_gemm_choose(524, 524, 524, bytes).bm == 64);
        CHECK(bm_gemm_choose(528, 528, 528, bytes).bm == 64);
        // So does a k of 64, where the halved block reads behind, a grid past 10
        // blocks a side, and one side of a sliver.
        CHECK(bm_gemm_choose(580, 580, 64, bytes).bm == 64);
        CHECK(bm_gemm_choose(644, 644, 644, bytes).bm == 64);
        CHECK(bm_gemm_choose(577, 577, 64, bytes).bm == 64);
        CHECK(bm_gemm_choose(520, 560, 520, bytes).bm == 64);
    }
    CHECK(bm_gemm_choose(832, 832, 832, 2).bm == 32);
    CHECK(bm_gemm_choose(832, 832, 832, 4).bm == 64);
    // A product spent in its dispatch takes the finest block its grid can use
    // instead.
    CHECK(bm_gemm_choose(560, 560, 17, 2).bk == 8);
    // A float16 k that leaves the finer block's last step of 32 part used keeps
    // the coarse block until k is long (except light <= 60 MFLOP short-k
    // products with k <= 45, which take single-stage 32 by 32 by 8).
    CHECK(bm_gemm_choose(832, 832, 40, 2).bm == 32);
    CHECK(bm_gemm_choose(832, 832, 40, 2).bk == 8);
    CHECK(bm_gemm_choose(832, 832, 40, 2).stages == 1);
    CHECK(bm_gemm_choose(832, 832, 46, 2).bm == 64);
    CHECK(bm_gemm_choose(672, 640, 100, 2).bm == 64);
    CHECK(bm_gemm_choose(640, 640, 64, 2).bm == 32);
    CHECK(bm_gemm_choose(640, 640, 300, 2).bm == 32);
    CHECK(bm_gemm_choose(672, 640, 100, 4).bm == 32);
    // A product past the arithmetic its dispatch explains whose grid of 64 by 64
    // blocks falls short of BM_GEMM_FEW_BLOCKS (40) takes the 32 by 32 block
    // (narrowed to 16 on a side of at most 16), and one whose grid the finer
    // block still leaves under 20 takes 16 by 16.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        const uint32_t depth = bytes == 2 ? 32 : 16;
        bm_gemm_tile thin = bm_gemm_choose(1086, 21, 2551, bytes);
        CHECK(thin.bm == 32 && thin.bn == 32 && thin.bk == depth);
        CHECK(bm_gemm_choose(88, 798, 539, bytes).bm == 32);
        CHECK(bm_gemm_choose(247, 548, 171, bytes).bm == 32);
        bm_gemm_tile thin16 = bm_gemm_choose(16, 2200, 1000, bytes);
        CHECK(thin16.bm == 16 && thin16.bn == 32 && thin16.sg_m == 1 &&
              thin16.sg_n == 2);
        bm_gemm_tile thin16n = bm_gemm_choose(2200, 16, 1000, bytes);
        CHECK(thin16n.bm == 32 && thin16n.bn == 16 && thin16n.sg_m == 2 &&
              thin16n.sg_n == 1);
        // With split-K active, a <20-block product past 40 MFLOP keeps a
        // 32-wide tile (narrowing a 33 to 48 side to 24 to trim padding while
        // keeping the same 2-block count); disabling split-K falls back to
        // 16 by 16.
        bm_gemm_tile corner = bm_gemm_choose(282, 45, 3926, bytes);
        CHECK(corner.bm == 32 && corner.bn == 24 && corner.sg_m == 2);
        CHECK(corner.sg_n == 1 && corner.stages == 2);
        bm_gemm_tile corner_m = bm_gemm_choose(45, 282, 3926, bytes);
        CHECK(corner_m.bm == 24 && corner_m.bn == 32 && corner_m.sg_m == 1);
        CHECK(corner_m.sg_n == 2 && corner_m.stages == 2);
        bm_gemm_tile corner_wide = bm_gemm_choose(282, 50, 3926, bytes);
        CHECK(corner_wide.bm == 32 && corner_wide.bn == 32 &&
              corner_wide.sg_m == 2 && corner_wide.sg_n == 2);
        CHECK(bm_gemm_splits_set(1) == 1);
        bm_gemm_tile nosplit = bm_gemm_choose(282, 45, 3926, bytes);
        CHECK(nosplit.bm == 16 && nosplit.bn == 16 && nosplit.sg_m == 2);
        CHECK(bm_gemm_splits_set(0) == 0);
        // A product inside BM_GEMM_TINY_FLOPS keeps the block its dispatch and
        // prologue are sized for, whatever the grid.
        CHECK(bm_gemm_choose(142, 35, 2506, bytes).bm == 32);
        // A product whose larger operand would be re-read from DRAM on the
        // finer grid keeps the coarse block in either orientation.
        CHECK(bm_gemm_choose(1152, 72, 3900, 4).bm == 64);
        CHECK(bm_gemm_choose(72, 1152, 3900, 4).bm == 64);
        CHECK(bm_gemm_choose(1152, 72, 3900, 2).bm == 32);
        CHECK(bm_gemm_choose(72, 1152, 3900, 2).bm == 32);
        // Thin-m products keep their 8 by 32 skinny block even past 40 MFLOP
        // with fewer than 20 threadgroups.
        bm_gemm_tile skinny = bm_gemm_choose(8, 512, 10000, bytes);
        CHECK(skinny.bm == 8 && skinny.bn == 32 && skinny.sg_m == 1 &&
              skinny.sg_n == 4);
        // Grids of 40 blocks or more keep the coarse block unless one side
        // fits in a single 32-wide block, where halving the wide side doubles
        // the grid without re-reading the large operand.
        CHECK(bm_gemm_choose(272, 600, 200, bytes).bm == 64);
        CHECK(bm_gemm_choose(400, 600, 200, bytes).bm == 64);
        CHECK(bm_gemm_choose(40, 3400, 662, bytes).bm == 64);
        bm_gemm_tile thin_wide = bm_gemm_choose(12, 3400, 662, bytes);
        CHECK(thin_wide.bm == 16 && thin_wide.bn == 32 &&
              thin_wide.sg_m == 1 && thin_wide.sg_n == 2);
        bm_gemm_tile thin_wide32 = bm_gemm_choose(28, 2576, 1193, bytes);
        CHECK(thin_wide32.bm == 32 && thin_wide32.bn == 32 &&
              thin_wide32.sg_m == 2 && thin_wide32.sg_n == 2);
        // A product whose grid fills the machine keeps the coarse block.
        CHECK(bm_gemm_choose(1024, 1024, 1024, bytes).bm == 64);
        CHECK(bm_gemm_choose(513, 1024, 512, bytes).bm == 64);
        // And so does one spent in its dispatch, whose block the finer choice
        // above already sizes.
        CHECK(bm_gemm_choose(560, 560, 17, 2).bk == 8);
    }
}

// The direct kernel takes a float32 product whose every side is at most
// BM_GEMM_SMALL_SIDE and a whole number of 8 by 8 matrices, and the plan gives
// it one block of C per simdgroup.
static void test_small(void)
{
    CHECK(bm_gemm_small_applies(64, 64, 64, 4));
    CHECK(bm_gemm_small_applies(8, 8, 8, 4));
    CHECK(bm_gemm_small_applies(128, 128, 128, 4));
    CHECK(!bm_gemm_small_applies(64, 64, 64, 2));
    CHECK(!bm_gemm_small_applies(60, 64, 64, 4));
    CHECK(!bm_gemm_small_applies(64, 64, 136, 4));
    CHECK(!bm_gemm_small_applies(0, 64, 64, 4));

    bm_gemm_plan plan;
    bm_gemm_tile tile = bm_gemm_choose(64, 64, 64, 4);
    CHECK(bm_gemm_plan_make(64, 64, 64, &tile, 4, &plan) == BM_OK);
    CHECK(plan.small == 1);
    CHECK(plan.passes[0].threads == BM_GEMM_SMALL_SIMDGROUPS * 32);
    // 64 blocks of C, four to a threadgroup.
    CHECK(plan.passes[0].groups == 64 / (uint32_t)BM_GEMM_SMALL_SIMDGROUPS);
    CHECK(bm_gemm_plan_make(64, 64, 64, &tile, 2, &plan) == BM_OK);
    CHECK(plan.small == 0);
    // A side past the bound keeps the staged tile.
    bm_gemm_tile wide = bm_gemm_choose(144, 144, 144, 4);
    CHECK(bm_gemm_plan_make(144, 144, 144, &wide, 4, &plan) == BM_OK);
    CHECK(plan.small == 0);
    CHECK(plan.passes[0].groups ==
          plan.passes[0].tiles_m * plan.passes[0].tiles_n);
}

// A product whose arithmetic is worth less than a few dispatches takes the
// finest block of C its grid can fill: the largest of 8, 16 and 32 with at
// least BM_GEMM_TINY_BLOCKS blocks, one simdgroup per 8 wide block and 8 by 8
// sums four at a time in the others, all stepping 16 deep, except a 32 by 32
// block, which takes two simdgroups and steps 8 deep in one buffer.
static void test_tiny(void)
{
    bm_gemm_tile tile = bm_gemm_choose(95, 95, 31, 2);
    CHECK(tile.bm == 8 && tile.bn == 8 && tile.bk == 16);
    CHECK(tile.sg_m == 1 && tile.sg_n == 1);
    tile = bm_gemm_choose(33, 65, 17, 4);
    CHECK(tile.bm == 8 && tile.bn == 8 && tile.stages == 2);
    // 950 blocks of 8 against 247 of 16: the coarser one still fills the grid.
    tile = bm_gemm_choose(300, 200, 9, 2);
    CHECK(tile.bm == 16 && tile.bn == 16 && tile.sg_m == 1);
    // A 32 by 32 block does not give way to 16 by 16.
    tile = bm_gemm_choose(300, 200, 9, 4);
    CHECK(tile.bm == 32 && tile.bn == 32);
    tile = bm_gemm_choose(160, 160, 48, 2);
    CHECK(tile.bm == 32 && tile.bn == 32);
    // A float16 block that steps 32 deep through a long k keeps it, and low
    // block grids inside 512 cubed halve along the larger side to double waves.
    tile = bm_gemm_choose(200, 200, 400, 2);
    CHECK(tile.bm == 16 && tile.bn == 32 && tile.bk == 32);
    tile = bm_gemm_choose(320, 320, 400, 2);
    CHECK(tile.bm == 32 && tile.bn == 32 && tile.bk == 32);
    // 289 blocks of 32 against 81 of 64, two simdgroups a threadgroup stepping
    // 8 deep in one buffer.
    tile = bm_gemm_choose(513, 513, 17, 4);
    CHECK(tile.bm == 32 && tile.bn == 32 && tile.bk == 8);
    CHECK(tile.sg_m == 2 && tile.sg_n == 1 && tile.stages == 1);
    CHECK(bm_gemm_tile_threads(&tile) == 64);
    tile = bm_gemm_choose(700, 500, 40, 2);
    CHECK(tile.bm == 32 && tile.bn == 32 && tile.bk == 8);
    CHECK(bm_gemm_tile_threads(&tile) == 64);
    // Past BM_GEMM_TINY_FLOPS the deeper block's reuse wins again: 512 cubed is
    // 268 million flops.
    CHECK(bm_gemm_choose(512, 512, 512, 4).bm == 32);
    CHECK(bm_gemm_choose(720, 720, 720, 4).bm == 64);
    // Light short-k float16 products with C <= 4 MiB take single-stage 32 by 32
    // by 8, while larger C matrices keep 64 by 64 by 8.
    tile = bm_gemm_choose(640, 640, 20, 2);
    CHECK(tile.bm == 32 && tile.bn == 32 && tile.bk == 8 && tile.stages == 1);
    tile = bm_gemm_choose(1472, 1472, 20, 2);
    CHECK(tile.bm == 64 && tile.bn == 64 && tile.bk == 8 && tile.stages == 2);
    // Float32 above 8 million flops keeps the 32 by 32 block at 64 blocks
    // (256 cubed, past BM_GEMM_HALF32_MAX_F32), while float16 halves to 16 by
    // 32 by 32 to double wave occupancy.
    tile = bm_gemm_choose(256, 256, 256, 4);
    CHECK(tile.bm == 32 && tile.bn == 32 && tile.bk == 16);
    tile = bm_gemm_choose(256, 256, 256, 2);
    CHECK(tile.bm == 16 && tile.bn == 32 && tile.bk == 32);
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        const uint64_t tiny[][3] = {
            {95, 95, 31}, {33, 65, 17}, {300, 200, 9}, {513, 513, 17},
            {64, 64, 64}, {128, 128, 128}, {256, 256, 256}, {600, 600, 17},
        };
        for (size_t s = 0; s < sizeof tiny / sizeof tiny[0]; s++) {
            bm_gemm_tile t = bm_gemm_choose(tiny[s][0], tiny[s][1], tiny[s][2],
                                            bytes);
            CHECK(bm_gemm_tile_check(&t, bytes) == BM_OK);
            bm_gemm_plan plan;
            CHECK(bm_gemm_plan_make(tiny[s][0], tiny[s][1], tiny[s][2], &t,
                                    bytes, &plan) == BM_OK);
            check_cover(&plan);
        }
    }
}

// An override makes every product take the tile it names, and clearing it hands
// the choice back: a sweep of alternatives then runs in one process.
static void test_tile_override(void)
{
    const bm_gemm_tile swept = {64, 64, 32, 2, 2, 8, 4, 2};
    const bm_gemm_tile before = bm_gemm_choose(1000, 1000, 1000, 2);
    bm_gemm_tile held;
    CHECK(bm_gemm_tile_override_get(&held) == 0);
    bm_gemm_tile_override_set(&swept);
    CHECK(bm_gemm_tile_override_get(&held) == 1);
    CHECK(memcmp(&held, &swept, sizeof swept) == 0);
    bm_gemm_tile taken = bm_gemm_choose(1000, 1000, 1000, 2);
    CHECK(memcmp(&taken, &swept, sizeof swept) == 0);
    CHECK(bm_gemm_choose(64, 64, 64, 4).bm == 64);
    bm_gemm_tile_override_set(NULL);
    CHECK(bm_gemm_tile_override_get(&held) == 0);
    taken = bm_gemm_choose(1000, 1000, 1000, 2);
    CHECK(memcmp(&taken, &before, sizeof before) == 0);
}

// The encode mode in force decides whether a plan's passes go into one
// concurrent set, and a plan of one pass gains nothing by it.
static void test_encode_mode(void)
{
    const bm_gemm_tile tile = {64, 64, 16, 2, 2, 4, 1, 2};
    bm_gemm_plan plan;
    CHECK(bm_gemm_encode_mode_get() == BM_GEMM_ENCODE_AUTO);
    // 4096 cubed is a whole number of blocks, so it takes one dispatch.
    CHECK(bm_gemm_plan_make(4096, 4096, 4096, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 1 && plan.concurrent == 0);
    // 4097 cubed takes the part passes, which auto encodes concurrently.
    CHECK(bm_gemm_plan_make(4097, 4097, 4097, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.concurrent == 1);
    CHECK(bm_gemm_encode_mode_set(BM_GEMM_ENCODE_SERIAL) ==
          BM_GEMM_ENCODE_SERIAL);
    CHECK(bm_gemm_encode_mode_get() == BM_GEMM_ENCODE_SERIAL);
    CHECK(bm_gemm_plan_make(4097, 4097, 4097, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.concurrent == 0);
    CHECK(bm_gemm_encode_mode_set(BM_GEMM_ENCODE_CONCURRENT) ==
          BM_GEMM_ENCODE_CONCURRENT);
    CHECK(bm_gemm_plan_make(4096, 4096, 4096, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 1 && plan.concurrent == 1);
    // A mode outside the three is refused and leaves the one in force.
    CHECK(bm_gemm_encode_mode_set(7) == BM_GEMM_ENCODE_CONCURRENT);
    CHECK(bm_gemm_encode_mode_set(-1) == BM_GEMM_ENCODE_CONCURRENT);
    CHECK(bm_gemm_encode_mode_set(BM_GEMM_ENCODE_AUTO) ==
          BM_GEMM_ENCODE_AUTO);
    CHECK(bm_gemm_encode_mode_get() == BM_GEMM_ENCODE_AUTO);
}

// The split mode in force overrides the plan's own fold-or-parts decision, and
// either plan covers C once.
static void test_split_mode(void)
{
    const bm_gemm_tile tile = {64, 64, 16, 2, 2, 4, 1, 2};
    bm_gemm_plan plan;
    CHECK(bm_gemm_split_get() == BM_GEMM_SPLIT_AUTO);
    // 1000 cubed leaves a 40-wide last block row and column, and auto folds
    // them in.
    CHECK(bm_gemm_plan_make(1000, 1000, 1000, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 1 && plan.concurrent == 0);
    CHECK(bm_gemm_split_set(BM_GEMM_SPLIT_PARTS) == BM_GEMM_SPLIT_PARTS);
    CHECK(bm_gemm_split_get() == BM_GEMM_SPLIT_PARTS);
    CHECK(bm_gemm_plan_make(1000, 1000, 1000, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.concurrent == 1);
    check_cover(&plan);
    CHECK(bm_gemm_split_set(BM_GEMM_SPLIT_FOLD) == BM_GEMM_SPLIT_FOLD);
    CHECK(bm_gemm_plan_make(4097, 4097, 4097, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 1 && plan.concurrent == 0);
    check_cover(&plan);
    // A product the tile divides evenly takes one dispatch whatever is asked.
    CHECK(bm_gemm_split_set(BM_GEMM_SPLIT_PARTS) == BM_GEMM_SPLIT_PARTS);
    CHECK(bm_gemm_plan_make(1024, 1024, 1024, &tile, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    CHECK(bm_gemm_split_set(9) == BM_GEMM_SPLIT_PARTS);
    CHECK(bm_gemm_split_set(BM_GEMM_SPLIT_AUTO) == BM_GEMM_SPLIT_AUTO);
    CHECK(bm_gemm_split_get() == BM_GEMM_SPLIT_AUTO);
}

// A plan of part passes, encoded as one concurrent set, still covers every
// element of C exactly once: the passes write disjoint rectangles of C, which
// is what lets them run beside each other without an order between them.
static void test_parts_cover(void)
{
    CHECK(bm_gemm_split_set(BM_GEMM_SPLIT_PARTS) == BM_GEMM_SPLIT_PARTS);
    CHECK(bm_gemm_encode_mode_set(BM_GEMM_ENCODE_CONCURRENT) ==
          BM_GEMM_ENCODE_CONCURRENT);
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        for (size_t s = 0; s < SHAPE_COUNT; s++) {
            bm_gemm_tile tile = bm_gemm_choose(shapes[s][0], shapes[s][1],
                                               shapes[s][2], bytes);
            bm_gemm_plan plan;
            CHECK(bm_gemm_plan_make(shapes[s][0], shapes[s][1], shapes[s][2],
                                    &tile, bytes, &plan) == BM_OK);
            CHECK(plan.concurrent == 1);
            check_cover(&plan);
        }
    }
    CHECK(bm_gemm_encode_mode_set(BM_GEMM_ENCODE_AUTO) ==
          BM_GEMM_ENCODE_AUTO);
    CHECK(bm_gemm_split_set(BM_GEMM_SPLIT_AUTO) == BM_GEMM_SPLIT_AUTO);
}

// A float16 product whose two parts are both wider than half the 64-wide tile
// takes the part passes while its grid is small enough and folds above that:
// the sweep in docs/gpu-gemm.md reads every cube of 552 to 824 faster split and
// every one from 872 up slower, grids whose sides hold different numbers of
// blocks either way, and a product spent in its dispatch slower split.
static void test_wide_parts(void)
{
    const bm_gemm_tile tile = {64, 64, 16, 2, 2, 4, 1, 2};
    // Products whose sides hold different numbers of blocks, both parts too
    // wide to narrow: the share of C's area the fold pads to decides in
    // float16, and float32 folds.
    static const uint64_t split[][3] = {
        {552, 552, 552}, {552, 680, 300}, {552, 808, 552}, {616, 616, 616},
    };
    // Squares at most 13 by 13 blocks, which float16 takes on the grid alone.
    static const uint64_t split_f16[][3] = {
        {744, 744, 744}, {808, 808, 808}, {824, 824, 824},
        {636, 612, 700}, {808, 808, 1000}, {820, 820, 64},
    };
    static const uint64_t fold[][3] = {
        {872, 872, 872}, {888, 888, 888}, {1000, 1000, 1000},
        {1016, 1016, 1016}, {1000, 680, 1000}, {744, 808, 744},
        {808, 744, 808}, {808, 808, 17}, {616, 1000, 300}, {680, 744, 680},
        {876, 508, 64}, {500, 756, 64},
    };
    bm_gemm_plan plan;
    CHECK(bm_gemm_split_get() == BM_GEMM_SPLIT_AUTO);
    for (size_t s = 0; s < sizeof split / sizeof split[0]; s++) {
        CHECK(bm_gemm_plan_make(split[s][0], split[s][1], split[s][2], &tile, 2,
                                &plan) == BM_OK);
        CHECK(plan.pass_count == 3 && plan.concurrent == 1);
        check_cover(&plan);
        CHECK(bm_gemm_plan_make(split[s][0], split[s][1], split[s][2], &tile, 4,
                                &plan) == BM_OK);
        CHECK(plan.pass_count == 1);
    }
    for (size_t s = 0; s < sizeof split_f16 / sizeof split_f16[0]; s++) {
        CHECK(bm_gemm_plan_make(split_f16[s][0], split_f16[s][1],
                                split_f16[s][2], &tile, 2, &plan) == BM_OK);
        CHECK(plan.pass_count == 3 && plan.concurrent == 1);
        check_cover(&plan);
    }
    for (size_t s = 0; s < sizeof fold / sizeof fold[0]; s++) {
        CHECK(bm_gemm_plan_make(fold[s][0], fold[s][1], fold[s][2], &tile, 2,
                                &plan) == BM_OK);
        CHECK(plan.pass_count == 1 && plan.concurrent == 0);
        check_cover(&plan);
    }
}

// Split-K override, scratch buffer sizing, serial encoding when splits > 1,
// and bm_gemm_plan_cover staying unsplit regardless of override.
static void test_splits(void)
{
    const bm_gemm_tile tile = {32, 32, 16, 2, 2, 4, 1, 2};
    bm_gemm_plan plan;
    CHECK(bm_gemm_splits_get() == 0);
    CHECK(bm_gemm_scratch_bytes(NULL) == 0);
    CHECK(bm_gemm_splits_set(8) == 8);
    CHECK(bm_gemm_splits_get() == 8);
    // Counts past BM_GEMM_SPLITS_MAX are refused and leave the override alone.
    CHECK(bm_gemm_splits_set(BM_GEMM_SPLITS_MAX + 1) == 8);
    CHECK(bm_gemm_plan_make(23, 32, 3815, &tile, 2, &plan) == BM_OK);
    CHECK(plan.splits == 8);
    CHECK(plan.concurrent == 0);
    CHECK(bm_gemm_scratch_bytes(&plan) == (size_t)8 * 23 * 32 * sizeof(float));
    // Even with concurrent encoding and part passes forced, splits > 1 stays
    // serial so the reduction follows all partial-sum dispatches.
    CHECK(bm_gemm_encode_mode_set(BM_GEMM_ENCODE_CONCURRENT) ==
          BM_GEMM_ENCODE_CONCURRENT);
    CHECK(bm_gemm_split_set(BM_GEMM_SPLIT_PARTS) == BM_GEMM_SPLIT_PARTS);
    CHECK(bm_gemm_plan_make(100, 77, 512, &tile, 4, &plan) == BM_OK);
    CHECK(plan.splits == 8 && plan.concurrent == 0);
    check_cover(&plan);
    // Forcing splits > 1 overrides the direct small-product kernel.
    CHECK(bm_gemm_plan_make(64, 64, 64, &tile, 4, &plan) == BM_OK);
    CHECK(plan.small == 0 && plan.splits == 8 && plan.concurrent == 0);
    // bm_gemm_plan_cover stays unsplit so row-range callers need no scratch.
    CHECK(bm_gemm_plan_cover(128, 128, 512, &tile, 4, &plan) == BM_OK);
    CHECK(plan.splits == 1 && bm_gemm_scratch_bytes(&plan) == 0);
    CHECK(bm_gemm_encode_mode_set(BM_GEMM_ENCODE_AUTO) ==
          BM_GEMM_ENCODE_AUTO);
    CHECK(bm_gemm_split_set(BM_GEMM_SPLIT_AUTO) == BM_GEMM_SPLIT_AUTO);
    CHECK(bm_gemm_splits_set(1) == 1);
    CHECK(bm_gemm_plan_make(23, 32, 3815, &tile, 2, &plan) == BM_OK);
    CHECK(plan.splits == 1 && bm_gemm_scratch_bytes(&plan) == 0);
    CHECK(bm_gemm_splits_set(0) == 0);
    CHECK(bm_gemm_splits_get() == 0);

    // Automatic split-K policy: idle-core (<20 blocks) shapes split from k=512,
    // busy-core (20..79 blocks) shapes split from k=2000 while capping scratch
    // at 2 MiB and keeping DRAM-bound or >=80-block products unsplit.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        bm_gemm_tile t = bm_gemm_choose(23, 32, 3815, bytes);
        CHECK(bm_gemm_plan_make(23, 32, 3815, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 32 && plan.pass_count == 1 &&
              plan.concurrent == 0);
        CHECK(bm_gemm_scratch_bytes(&plan) <= BM_GEMM_SPLITK_SCRATCH_MAX);

        t = bm_gemm_choose(142, 35, 2506, bytes);
        CHECK(bm_gemm_plan_make(142, 35, 2506, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 16 && plan.pass_count == 1 &&
              plan.concurrent == 0);

        t = bm_gemm_choose(479, 40, 3988, bytes);
        CHECK(bm_gemm_plan_make(479, 40, 3988, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 16 && plan.pass_count == 1);

        t = bm_gemm_choose(1086, 21, 2551, bytes);
        CHECK(bm_gemm_plan_make(1086, 21, 2551, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 8 && plan.pass_count == 1);

        // Short-k products stay unsplit even on a single block.
        t = bm_gemm_choose(23, 32, 256, bytes);
        CHECK(bm_gemm_plan_make(23, 32, 256, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1 && bm_gemm_scratch_bytes(&plan) == 0);

        // 20..79 block products stay unsplit below k=2000 and split at k=2000+.
        t = bm_gemm_choose(256, 256, 1024, bytes);
        CHECK(bm_gemm_plan_make(256, 256, 1024, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1);
        t = bm_gemm_choose(256, 256, 4096, bytes);
        CHECK(bm_gemm_plan_make(256, 256, 4096, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 4 &&
              bm_gemm_scratch_bytes(&plan) <= BM_GEMM_SPLITK_SCRATCH_MAX);

        // Narrow-edge shapes that auto-split fold into one Pass-1 dispatch.
        t = bm_gemm_choose(70, 70, 3988, bytes);
        CHECK(bm_gemm_plan_make(70, 70, 3988, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits > 1 && plan.pass_count == 1 && plan.concurrent == 0);

        // >=80 block products and fixed shapes stay unsplit.
        t = bm_gemm_choose(8, 4096, 4096, bytes);
        CHECK(bm_gemm_plan_make(8, 4096, 4096, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1);
        t = bm_gemm_choose(1024, 1024, 1024, bytes);
        CHECK(bm_gemm_plan_make(1024, 1024, 1024, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1);
    }
    // Tiny float16 long-k C (<=16x16) takes 16x16x32 instead of 32x32x32.
    bm_gemm_tile tiny16 = bm_gemm_choose(16, 16, 4096, 2);
    CHECK(tiny16.bm == 16 && tiny16.bn == 16 && tiny16.bk == 32);
    // DRAM-bound 64x64 narrow-edge multi-pass stays unsplit.
    bm_gemm_tile dram64 = bm_gemm_choose(1152, 72, 3900, 4);
    CHECK(bm_gemm_plan_make(1152, 72, 3900, &dram64, 4, &plan) == BM_OK);
    CHECK(plan.splits == 1 && plan.pass_count > 1 && plan.concurrent == 1);
    // Float32 skinny m <= 8 grids from 28 blocks up stay unsplit below k=3000
    // while <= 24 blocks, k >= 3000, and float16 split.
    bm_gemm_tile skin = bm_gemm_choose(8, 1024, 2048, 4);
    CHECK(bm_gemm_plan_make(8, 1024, 2048, &skin, 4, &plan) == BM_OK);
    CHECK(plan.splits == 1);
    skin = bm_gemm_choose(8, 1024, 2048, 2);
    CHECK(bm_gemm_plan_make(8, 1024, 2048, &skin, 2, &plan) == BM_OK);
    CHECK(plan.splits > 1);
    skin = bm_gemm_choose(8, 768, 2000, 4);
    CHECK(bm_gemm_plan_make(8, 768, 2000, &skin, 4, &plan) == BM_OK);
    CHECK(plan.splits > 1);
    skin = bm_gemm_choose(8, 1024, 3000, 4);
    CHECK(bm_gemm_plan_make(8, 1024, 3000, &skin, 4, &plan) == BM_OK);
    CHECK(plan.splits > 1);
}

// Short-k step sizing, tiny thin-side tiles, one-block-thin grids, 48-wide
// part tiles on rectangular grids, and 17 to 48 side narrowing.
static void test_short_k_and_rect(void)
{
    bm_gemm_plan plan;

    // Large-grid float16 short-k takes 64 by 64 by 8 up to k = 60 at >= 196
    // blocks, while float32, k > 60, m,n <= 512, and < 196-block grids stay
    // on their existing depths.
    bm_gemm_tile t = bm_gemm_choose(3809, 2012, 34, 2);
    CHECK(t.bm == 64 && t.bn == 64 && t.bk == 8 && t.pad == 4);
    t = bm_gemm_choose(2048, 2048, 40, 2);
    CHECK(t.bm == 64 && t.bn == 64 && t.bk == 8 && t.pad == 8);
    t = bm_gemm_choose(4096, 4096, 40, 2);
    CHECK(t.bm == 64 && t.bn == 64 && t.bk == 8 && t.pad == 8);
    t = bm_gemm_choose(1024, 1024, 37, 2);
    CHECK(t.bm == 64 && t.bn == 64 && t.bk == 8 && t.pad == 4);
    t = bm_gemm_choose(896, 896, 40, 2);
    CHECK(t.bm == 64 && t.bn == 64 && t.bk == 8);
    CHECK(bm_gemm_choose(832, 832, 40, 2).bm == 32);
    CHECK(bm_gemm_choose(832, 832, 46, 2).bm == 64);
    CHECK(bm_gemm_choose(832, 832, 46, 2).bk == 16);
    CHECK(bm_gemm_choose(896, 896, 48, 2).bk == 16);
    CHECK(bm_gemm_choose(2048, 2048, 48, 2).bk == 16);
    CHECK(bm_gemm_choose(2048, 2048, 49, 2).bk == 8);
    CHECK(bm_gemm_choose(2048, 2048, 64, 2).bk == 16);
    CHECK(bm_gemm_choose(2048, 2048, 40, 4).bk == 16);
    CHECK(bm_gemm_choose(512, 512, 40, 2).bm == 32);

    // Tiny-FLOP short-k takes 16 by 16 by 8 single-stage when 16 by 16 is the
    // grid's finest tile and k leaves an 8-slice tail (or <= 96 in float32).
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        t = bm_gemm_choose(64, 1462, 37, bytes);
        CHECK(t.bm == 16 && t.bn == 16 && t.bk == 8 && t.stages == 1);
        CHECK(bm_gemm_plan_make(64, 1462, 37, &t, bytes, &plan) == BM_OK);
        check_cover(&plan);
    }
    CHECK(bm_gemm_choose(64, 1462, 48, 2).bk == 16);
    CHECK(bm_gemm_choose(64, 1462, 48, 4).bk == 8);

    // Tiny-FLOP thin long-k keeps 4-simdgroup 32 by 16 or 16 by 32 blocks while
    // leaving 8 by 8 shapes and shorter 32 by 32 shapes alone.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        const uint32_t depth = bytes == 2 ? 32u : 16u;
        t = bm_gemm_choose(834, 18, 394, bytes);
        CHECK(t.bm == 32 && t.bn == 16 && t.bk == depth && t.sg_m == 2 &&
              t.sg_n == 2);
        CHECK(bm_gemm_plan_make(834, 18, 394, &t, bytes, &plan) == BM_OK);
        check_cover(&plan);
        t = bm_gemm_choose(18, 834, 394, bytes);
        CHECK(t.bm == 16 && t.bn == 32 && t.bk == depth && t.sg_m == 2 &&
              t.sg_n == 2);
        CHECK(bm_gemm_plan_make(18, 834, 394, &t, bytes, &plan) == BM_OK);
        check_cover(&plan);
        CHECK(bm_gemm_choose(19, 653, 141, bytes).bm == 8);
        CHECK(bm_gemm_choose(702, 22, 72, bytes).bm == 8);
        CHECK(bm_gemm_choose(3180, 22, 81, bytes).bm == 32);
        CHECK(bm_gemm_choose(3180, 22, 81, bytes).bn == 32);
    }

    // One-block-thin grids past 40 blocks split out a single narrow edge
    // threadgroup concurrently, while 8-tall skinny tiles stay single-pass.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        t = bm_gemm_choose(28, 2576, 1193, bytes);
        CHECK(bm_gemm_plan_make(28, 2576, 1193, &t, bytes, &plan) == BM_OK);
        CHECK(plan.pass_count == 2 && plan.concurrent == 1);
        CHECK(plan.passes[0].cols == 16 && plan.passes[0].tile.bn == 16);
        CHECK(plan.passes[1].cols == 2560 && plan.passes[1].tile.bn == 32);
        check_cover(&plan);

        t = bm_gemm_choose(12, 3976, 662, bytes);
        CHECK(bm_gemm_plan_make(12, 3976, 662, &t, bytes, &plan) == BM_OK);
        CHECK(plan.pass_count == 2 && plan.concurrent == 1);
        CHECK(plan.passes[0].cols == 8 && plan.passes[0].tile.bn == 8);
        CHECK(plan.passes[1].cols == 3968 && plan.passes[1].tile.bn == 32);
        check_cover(&plan);

        t = bm_gemm_choose(16, 3400, 400, bytes);
        CHECK(bm_gemm_plan_make(16, 3400, 400, &t, bytes, &plan) == BM_OK);
        CHECK(plan.pass_count == 2 && plan.concurrent == 1);
        CHECK(plan.passes[1].cols == 8 && plan.passes[1].tile.bn == 8);
        check_cover(&plan);

        t = bm_gemm_choose(5, 2254, 2512, bytes);
        CHECK(t.bm == 8 && t.bn == 32);
        CHECK(bm_gemm_plan_make(5, 2254, 2512, &t, bytes, &plan) == BM_OK);
        CHECK(plan.pass_count == 1);
    }

    // Rectangular 64 by 64 grids with a 33 to 48 edge take 48-wide part tiles
    // concurrently when the fold wave or padding cost justifies it, while small
    // grids and short-k float32 2-column grids keep folding.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        t = bm_gemm_choose(110, 3732, 1928, bytes);
        CHECK(bm_gemm_plan_make(110, 3732, 1928, &t, bytes, &plan) == BM_OK);
        CHECK(plan.pass_count == 3 && plan.concurrent == 1);
        CHECK(plan.passes[1].tile.bn == 24);
        CHECK(plan.passes[2].tile.bm == 48 && plan.passes[2].tile.sg_m == 2);
        check_cover(&plan);
    }
    t = bm_gemm_choose(2638, 417, 1667, 2);
    CHECK(bm_gemm_plan_make(2638, 417, 1667, &t, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.concurrent == 1);
    CHECK(plan.passes[1].tile.bn == 48 && plan.passes[2].tile.bm == 16);
    check_cover(&plan);
    t = bm_gemm_choose(2638, 417, 1667, 4);
    CHECK(bm_gemm_plan_make(2638, 417, 1667, &t, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    t = bm_gemm_choose(3131, 98, 145, 2);
    CHECK(bm_gemm_plan_make(3131, 98, 145, &t, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.passes[1].tile.bn == 48);
    t = bm_gemm_choose(3131, 98, 145, 4);
    CHECK(bm_gemm_plan_make(3131, 98, 145, &t, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    t = bm_gemm_choose(939, 302, 2662, 2);
    CHECK(bm_gemm_plan_make(939, 302, 2662, &t, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);

    // 32 by 32 thin-side narrowing: split-K narrows 33 to 48 to 24, unsplit
    // L2-resident folds narrow n in 33 to 48 to 32 by 16 (unless 32 by 32
    // already takes narrow part passes), and <= 48-block L2-resident 17 to 32
    // sides narrow to 32 by 16 or 16 by 32 with 2 by 2 simdgroups.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        t = bm_gemm_choose(479, 40, 3988, bytes);
        CHECK(t.bm == 32 && t.bn == 24 && t.sg_m == 2 && t.sg_n == 1);
        CHECK(bm_gemm_plan_make(479, 40, 3988, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits > 1);
        check_cover(&plan);

        t = bm_gemm_choose(1410, 46, 887, bytes);
        CHECK(t.bm == 32 && t.bn == 16 && t.sg_m == 2 && t.sg_n == 1);
        CHECK(bm_gemm_plan_make(1410, 46, 887, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1);
        check_cover(&plan);

        t = bm_gemm_choose(1392, 30, 957, bytes);
        CHECK(t.bm == 32 && t.bn == 16 && t.sg_m == 2 && t.sg_n == 2);
        CHECK(bm_gemm_plan_make(1392, 30, 957, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1);
        check_cover(&plan);

        t = bm_gemm_choose(30, 1392, 957, bytes);
        CHECK(t.bm == 16 && t.bn == 32 && t.sg_m == 2 && t.sg_n == 2);
        CHECK(bm_gemm_plan_make(30, 1392, 957, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1);
        check_cover(&plan);
    }
    // When 32 by 32 already splits its 4-wide n edge into a 32 by 8 pass,
    // keep 32 by 32 instead of narrowing to 32 by 16.
    t = bm_gemm_choose(674, 36, 1844, 2);
    CHECK(t.bm == 32 && t.bn == 32);
    CHECK(bm_gemm_plan_make(674, 36, 1844, &t, 2, &plan) == BM_OK);
    CHECK(plan.pass_count == 3 && plan.passes[1].tile.bn == 8);
    // Above BM_GEMM_L2_BYTES or above 48 blocks on 17 to 32 sides, unsplit
    // 32 by 32 does not narrow to 16.
    CHECK(bm_gemm_choose(1410, 46, 3000, 4).bn == 32);
    CHECK(bm_gemm_choose(1664, 32, 600, 4).bn == 32);
    CHECK(bm_gemm_choose(32, 1664, 600, 4).bm == 32);
    CHECK(bm_gemm_choose(1536, 32, 600, 4).bn == 16);
    CHECK(bm_gemm_choose(32, 1536, 600, 4).bm == 16);

    // Mid-sized 40 to 79 block coarse grids halve to 32 by 32 on 2-block-thin
    // shapes and >= 3 by 3 grids with whole or >= 25-wide edges (guarding
    // 60..79-block grids on L2 residency), and 32 by 32 tiles with >= 10%
    // padded area split narrow edges concurrently.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        t = bm_gemm_choose(106, 1310, 926, bytes);
        CHECK(t.bm == 32 && t.bn == 32);
        CHECK(bm_gemm_plan_make(106, 1310, 926, &t, bytes, &plan) == BM_OK);
        CHECK(plan.pass_count == 3 && plan.concurrent == 1);
        check_cover(&plan);

        t = bm_gemm_choose(346, 666, 1886, bytes);
        CHECK(t.bm == 32 && t.bn == 32);
        CHECK(bm_gemm_plan_make(346, 666, 1886, &t, bytes, &plan) == BM_OK);
        CHECK(plan.pass_count == 1);
        check_cover(&plan);

        t = bm_gemm_choose(208, 528, 200, bytes);
        CHECK(t.bm == 32 && t.bn == 32);
        CHECK(bm_gemm_plan_make(208, 528, 200, &t, bytes, &plan) == BM_OK);
        CHECK(plan.pass_count == 3 && plan.concurrent == 1);
        check_cover(&plan);
    }
    CHECK(bm_gemm_choose(112, 2194, 87, 2).bm == 64);
    CHECK(bm_gemm_choose(112, 2194, 87, 4).bm == 32);
    CHECK(bm_gemm_choose(939, 302, 2662, 2).bm == 32);
    CHECK(bm_gemm_choose(939, 302, 2662, 4).bm == 64);
    CHECK(bm_gemm_choose(128, 2400, 1600, 4).bm == 64);
    CHECK(bm_gemm_choose(128, 2400, 3000, 2).bm == 32);
    CHECK(bm_gemm_choose(100, 2200, 1500, 4).bm == 32);

    // Low-block float16 products inside 512 by 512 take 16 by 16 by 32 while
    // keeping all long-k split-K shapes (k >= 512 below 20 blocks of 32) on
    // 32 by 32 by 32; float32 lowers idle/low-busy and 1-simdgroup 8 by 8
    // split-K thresholds.
    t = bm_gemm_choose(26, 47, 356, 2);
    CHECK(t.bm == 16 && t.bn == 16 && t.bk == 32 && t.sg_m == 2 && t.sg_n == 2);
    CHECK(bm_gemm_plan_make(26, 47, 356, &t, 2, &plan) == BM_OK);
    CHECK(plan.splits == 1);
    t = bm_gemm_choose(123, 139, 825, 2);
    CHECK(t.bm == 16 && t.bn == 16 && t.bk == 32);
    CHECK(bm_gemm_plan_make(123, 139, 825, &t, 2, &plan) == BM_OK);
    CHECK(plan.splits == 1);
    CHECK(bm_gemm_choose(58, 13, 512, 2).bm == 32);
    t = bm_gemm_choose(110, 110, 1000, 2);
    CHECK(t.bm == 32 && t.bn == 32 && t.bk == 32);
    CHECK(bm_gemm_plan_make(110, 110, 1000, &t, 2, &plan) == BM_OK);
    CHECK(plan.splits == 8);
    t = bm_gemm_choose(100, 120, 1000, 2);
    CHECK(t.bm == 32 && t.bn == 32 && t.bk == 32);
    CHECK(bm_gemm_plan_make(100, 120, 1000, &t, 2, &plan) == BM_OK);
    CHECK(plan.splits == 8);
    t = bm_gemm_choose(26, 47, 356, 4);
    CHECK(bm_gemm_plan_make(26, 47, 356, &t, 4, &plan) == BM_OK);
    CHECK(plan.splits == 4);
    t = bm_gemm_choose(123, 139, 825, 4);
    CHECK(bm_gemm_plan_make(123, 139, 825, &t, 4, &plan) == BM_OK);
    CHECK(plan.splits == 8);
    t = bm_gemm_choose(192, 192, 512, 4);
    CHECK(bm_gemm_plan_make(192, 192, 512, &t, 4, &plan) == BM_OK);
    CHECK(plan.splits == 1);

    // Tiny-FLOP thin sides up to 80 take 16 by 32 / 32 by 16 (2 by 2
    // simdgroups) when bk = 16 has no wasted 8-slice tail, leaving shapes with
    // k % 16 in 1..8 on 16 by 16 by 8 single-stage.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        t = bm_gemm_choose(59, 652, 106, bytes);
        CHECK(t.bm == 16 && t.bn == 32 && t.sg_m == 2 && t.sg_n == 2);
        t = bm_gemm_choose(531, 48, 275, bytes);
        CHECK(t.bm == 32 && t.bn == 16 && t.sg_m == 2 && t.sg_n == 2);
        t = bm_gemm_choose(1065, 18, 45, bytes);
        CHECK(t.bm == 32 && t.bn == 16 && t.bk == 16 && t.sg_m == 2 &&
              t.sg_n == 2);
    }
    CHECK(bm_gemm_choose(22, 2279, 50, 4).bm == 16);
    CHECK(bm_gemm_choose(22, 2279, 50, 4).bn == 16);
    CHECK(bm_gemm_choose(22, 2279, 50, 4).bk == 8);

    // Light short-k float32 shapes up to 80 MFLOP and k <= 60 (excluding k = 48
    // where 64 by 64 by 16 has no k-tail) take single-stage 32 by 32 by 8
    // unless C exceeds BM_GEMM_FEW_BYTES.
    t = bm_gemm_choose(2420, 154, 56, 4);
    CHECK(t.bm == 32 && t.bn == 32 && t.bk == 8 && t.stages == 1);
    CHECK(bm_gemm_plan_make(2420, 154, 56, &t, 4, &plan) == BM_OK);
    CHECK(plan.pass_count == 1);
    t = bm_gemm_choose(1024, 1024, 37, 4);
    CHECK(t.bm == 32 && t.bn == 32 && t.bk == 8 && t.stages == 1);
    CHECK(bm_gemm_choose(900, 900, 48, 4).bm == 64);
    CHECK(bm_gemm_choose(1855, 3750, 2, 4).bm == 64);
    CHECK(bm_gemm_choose(2420, 154, 56, 2).bm == 64);

    // Low-block <= 512x512 products halve 32 by 32 along the larger side
    // (20..64 blocks in float16, 20..49 in float32, k >= 64, capping > 49-block
    // float16 at k <= 1024) without touching split-K or <= 128 cubed shapes.
    t = bm_gemm_choose(160, 287, 200, 2);
    CHECK(t.bm == 32 && t.bn == 16 && t.bk == 32 && t.sg_m == 2 && t.sg_n == 2);
    t = bm_gemm_choose(91, 287, 200, 4);
    CHECK(t.bm == 32 && t.bn == 16 && t.bk == 16 && t.sg_m == 2 && t.sg_n == 2);
    t = bm_gemm_choose(304, 114, 181, 2);
    CHECK(t.bm == 16 && t.bn == 32 && t.bk == 32);
    t = bm_gemm_choose(173, 125, 206, 4);
    CHECK(t.bm == 16 && t.bn == 32 && t.bk == 16);
    CHECK(bm_gemm_choose(168, 200, 115, 2).bk == 16);
    CHECK(bm_gemm_choose(320, 192, 512, 2).bm == 16);
    CHECK(bm_gemm_choose(320, 192, 512, 4).bm == 32);
    CHECK(bm_gemm_choose(224, 224, 1800, 4).bm == 16);
    CHECK(bm_gemm_choose(320, 160, 1800, 4).bm == 32);
    CHECK(bm_gemm_choose(160, 320, 1800, 4).bn == 32);
    CHECK(bm_gemm_choose(256, 224, 1024, 2).bm == 16);
    CHECK(bm_gemm_choose(256, 224, 1025, 2).bm == 32);
    CHECK(bm_gemm_choose(273, 194, 1812, 2).bm == 32);
    CHECK(bm_gemm_choose(128, 128, 128, 2).bm == 8);

    // Tiny-FLOP thin long-k (k >= 256, thin side in 9..32 opposite > 512)
    // escapes 1-simdgroup 8 by 8 onto 16 by 16 by 32 or 16 by 32 / 32 by 16,
    // keeping under-filled unsplit float32 grids (< 40 blocks, splits == 1) on
    // 8 by 8.
    t = bm_gemm_choose(19, 676, 904, 2);
    CHECK(t.bm == 16 && t.bn == 16 && t.bk == 32 && t.sg_m == 2 && t.sg_n == 2);
    t = bm_gemm_choose(19, 676, 904, 4);
    CHECK(t.bm == 16 && t.bn == 32 && t.bk == 16 && t.sg_m == 2 && t.sg_n == 2);
    t = bm_gemm_choose(542, 9, 1163, 4);
    CHECK(t.bm == 32 && t.bn == 16 && t.bk == 16);
    CHECK(bm_gemm_plan_make(542, 9, 1163, &t, 4, &plan) == BM_OK);
    CHECK(plan.splits > 1);
    CHECK(bm_gemm_choose(10, 677, 472, 2).bm == 16);
    CHECK(bm_gemm_choose(10, 677, 472, 4).bm == 8);
    CHECK(bm_gemm_choose(800, 11, 580, 4).bm == 8);
    CHECK(bm_gemm_choose(991, 11, 580, 4).bm == 8);
    CHECK(bm_gemm_choose(16, 991, 580, 4).bm == 8);
    t = bm_gemm_choose(991, 11, 1050, 4);
    CHECK(t.bm == 32 && t.bn == 16);
    CHECK(bm_gemm_plan_make(991, 11, 1050, &t, 4, &plan) == BM_OK);
    CHECK(plan.splits > 1);

    // Mid-grid (20..39 blocks) L2-resident products split K from k = 1000,
    // raising the threshold to k = 1500 where unsplit 16 by 32 / 32 by 16 or
    // concurrent narrow-edge part passes beat split-K overhead.
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        t = bm_gemm_choose(421, 42, 1276, bytes);
        CHECK(t.bm == 32 && t.bn == 24);
        CHECK(bm_gemm_plan_make(421, 42, 1276, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits > 1 && plan.pass_count == 1);
        check_cover(&plan);

        t = bm_gemm_choose(353, 72, 1076, bytes);
        CHECK(bm_gemm_plan_make(353, 72, 1076, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1 && plan.pass_count == 3 && plan.concurrent == 1);
        check_cover(&plan);

        t = bm_gemm_choose(192, 192, 1024, bytes);
        CHECK(t.bm == 16 && t.bn == 32);
        CHECK(bm_gemm_plan_make(192, 192, 1024, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1);

        t = bm_gemm_choose(192, 192, 1600, bytes);
        CHECK(t.bm == 16 && t.bn == 32);
        CHECK(bm_gemm_plan_make(192, 192, 1600, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1);

        t = bm_gemm_choose(256, 128, 1000, bytes);
        CHECK(t.bm == 16 && t.bn == 32);
        CHECK(bm_gemm_plan_make(256, 128, 1000, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1);

        t = bm_gemm_choose(30, 1116, 1201, bytes);
        CHECK(t.bm == 16 && t.bn == 32);
        CHECK(bm_gemm_plan_make(30, 1116, 1201, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits == 1);

        t = bm_gemm_choose(30, 900, 1600, bytes);
        CHECK(t.bm == 32 && t.bn == 32);
        CHECK(bm_gemm_plan_make(30, 900, 1600, &t, bytes, &plan) == BM_OK);
        CHECK(plan.splits > 1 && plan.pass_count == 1);
    }
    t = bm_gemm_choose(30, 1116, 1600, 2);
    CHECK(t.bm == 32 && t.bn == 32);
    CHECK(bm_gemm_plan_make(30, 1116, 1600, &t, 2, &plan) == BM_OK);
    CHECK(plan.splits > 1 && plan.pass_count == 1);
    t = bm_gemm_choose(353, 72, 1500, 2);
    CHECK(bm_gemm_plan_make(353, 72, 1500, &t, 2, &plan) == BM_OK);
    CHECK(plan.splits > 1 && plan.pass_count == 1);

    // Light short-k float16 products take single-stage 32 by 32 by 8 while
    // guarding k > 45 past 40 MFLOP and C > 4 MiB at k <= 32.
    t = bm_gemm_choose(104, 4083, 39, 2);
    CHECK(t.bm == 32 && t.bn == 32 && t.bk == 8 && t.stages == 1);
    t = bm_gemm_choose(3609, 428, 27, 2);
    CHECK(t.bm == 32 && t.bn == 32 && t.bk == 8 && t.stages == 1);
    t = bm_gemm_choose(1024, 1024, 32, 2);
    CHECK(t.bm == 32 && t.bn == 32 && t.bk == 8 && t.stages == 1);
    CHECK(bm_gemm_choose(196, 2454, 60, 2).bm == 64);
    CHECK(bm_gemm_choose(1440, 1440, 32, 2).bm == 64);
    CHECK(bm_gemm_choose(2048, 2048, 16, 2).bm == 64);

    // Two-block-thin grids with exact thin side split out a single narrow edge
    // pass concurrently, and 3-block-thin L2-resident float32 grids with
    // edge in 1..8 or 25..42 halve to 32 by 32 (keeping 9..24 on 64 by 64's
    // concurrent edge pass).
    for (uint32_t bytes = 2; bytes <= 4; bytes += 2) {
        t = bm_gemm_choose(32, 869, 565, bytes);
        CHECK(t.bm == 16 && t.bn == 32);
        CHECK(bm_gemm_plan_make(32, 869, 565, &t, bytes, &plan) == BM_OK);
        CHECK(plan.pass_count == 2 && plan.concurrent == 1);
        check_cover(&plan);

        t = bm_gemm_choose(64, 934, 473, bytes);
        CHECK(t.bm == 32 && t.bn == 32);
        CHECK(bm_gemm_plan_make(64, 934, 473, &t, bytes, &plan) == BM_OK);
        CHECK(plan.pass_count == 2 && plan.concurrent == 1);
        check_cover(&plan);
    }
    CHECK(bm_gemm_choose(136, 2048, 700, 4).bm == 32);
    CHECK(bm_gemm_choose(140, 2048, 700, 4).bm == 64);
    CHECK(bm_gemm_choose(152, 2048, 700, 4).bm == 64);
    CHECK(bm_gemm_choose(2048, 144, 700, 4).bn == 64);
    CHECK(bm_gemm_choose(156, 2791, 534, 4).bm == 32);
    CHECK(bm_gemm_choose(156, 2791, 534, 2).bm == 64);
    CHECK(bm_gemm_choose(170, 2048, 512, 4).bm == 32);
    CHECK(bm_gemm_choose(171, 2048, 512, 4).bm == 64);
}

static int run_unit(void)
{
    test_tile_check();
    test_plan_limits();
    test_small();
    test_tiny();
    test_cover();
    test_choose();
    test_tile_override();
    test_encode_mode();
    test_split_mode();
    test_wide_parts();
    test_parts_cover();
    test_splits();
    test_short_k_and_rect();
    if (failures == 0) {
        printf("test_gemm: all checks passed\n");
    }
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

// The shapes gemm_hw multiplies, in both precisions. 1000 cubed spreads the
// blocks over a grid far larger than a threadgroup's own block: a missing
// barrier between simdgroups survives every smaller grid and fails here.
// 5x300x77 takes the tile chosen for m at most 8, which no other shape does.
static const uint64_t hw_shapes[][3] = {
    {64, 64, 64},   {128, 128, 128}, {256, 256, 256}, {1000, 1000, 1000},
    {33, 65, 17},   {100, 7, 129},   {5, 300, 77},
};

#define HW_SHAPE_COUNT (sizeof hw_shapes / sizeof hw_shapes[0])

// The largest m * n * k the exact-input check recomputes on the CPU, and the
// largest k whose integer sums it holds in float16 (apple_ours.h).
#define HW_EXACT_LIMIT (1ull << 26)

// Reads the number that follows field in line, which must start with a space.
static int field_double(const char *line, const char *field, double *out)
{
    char key[32];
    snprintf(key, sizeof key, " %s", field);
    const char *at = strstr(line, key);
    return at != NULL && sscanf(at + strlen(key), "%lf", out) == 1;
}

// Reads the m, n and k of the size field of a result line.
static int field_shape(const char *line, uint64_t *m, uint64_t *n, uint64_t *k)
{
    const char *at = strstr(line, " size=");
    unsigned long long a = 0;
    unsigned long long b = 0;
    unsigned long long c = 0;
    if (at == NULL || sscanf(at + 6, "%llux%llux%llu", &a, &b, &c) != 3) {
        return 0;
    }
    *m = a;
    *n = b;
    *k = c;
    return 1;
}

// Runs both kernels at every shape in list under options, and expects each
// result to pass the summation bound, to carry the exact-input verdict when the
// shape fits that check, and to be timed from GPU timestamps rather than the
// wall clock, which would put a launch in every sample.
static int run_shapes(const char *options, const uint64_t (*list)[3],
                      size_t count)
{
    char command[1024];
    int used = snprintf(command, sizeof command,
                        BM_BINARY " apple gemm.ours.f32 gemm.ours.f16"
                                  " --reps 3 %s",
                        options);
    for (size_t s = 0; s < count && used > 0; s++) {
        used += snprintf(command + used, sizeof command - (size_t)used,
                         " --size %llux%llux%llu",
                         (unsigned long long)list[s][0],
                         (unsigned long long)list[s][1],
                         (unsigned long long)list[s][2]);
    }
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
        int half = strncmp(line + 16, "f16", 3) == 0;
        uint64_t m = 0;
        uint64_t n = 0;
        uint64_t k = 0;
        CHECK(field_shape(line, &m, &n, &k));
        CHECK(strstr(line, " check=pass ") != NULL);
        CHECK(strstr(line, "bound=acc_f32") != NULL);
        int exact = m * n * k <= HW_EXACT_LIMIT && (!half || k <= 2048);
        CHECK(exact ? strstr(line, " exact_mismatches=0]") != NULL
                    : strstr(line, " exact=skipped]") != NULL);
        double median = 0.0;
        double gpu_median = 0.0;
        CHECK(field_double(line, "median_ns=", &median));
        CHECK(field_double(line, "gpu_median_ns=", &gpu_median));
        CHECK(median == gpu_median);
    }
    int status = pclose(pipe);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(results == 2 * (int)count);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

// The shapes gemm_hw multiplies with the part passes forced on, which every one
// of them has: a product the tile divides evenly has none to force.
static const uint64_t hw_edge_shapes[][3] = {
    {1000, 1000, 1000},
    {33, 65, 17},
    {100, 7, 129},
    {5, 300, 77},
};

#define HW_EDGE_COUNT (sizeof hw_edge_shapes / sizeof hw_edge_shapes[0])

// Split-K shapes exercised on hardware: odd dimensions, non-multiple-of-bk k,
// empty slices (33x65x17 with 4 splits), short-k edge trimming under split-K
// (128x128x34), pad = 8 alignment (k % 8 == 0 and n % 8 == 0 above
// BM_GEMM_TINY_FLOPS, both multiple and non-multiple of bk), and skinny
// m <= 8 / n <= 8 tiles.
static const uint64_t hw_splitk_shapes[][3] = {
    {23, 32, 3815},  {142, 35, 2506}, {128, 128, 2048}, {128, 128, 34},
    {256, 48, 2048}, {64, 128, 3000}, {33, 65, 17},     {100, 7, 129},
    {5, 300, 77},
};

#define HW_SPLITK_COUNT (sizeof hw_splitk_shapes / sizeof hw_splitk_shapes[0])

// Short-k, vectorized edge-store, 48-wide part-tile, one-block-thin,
// narrowed 32 by 16 / 32 by 24 / 24 by 32, fast interior k-loop (2x unrolled
// aligned and cross-slice pipelined), and unaligned float16 wide-staging
// (A-only aligned, B-only aligned, neither aligned, ragged + k-tail) shapes
// exercised on hardware.
static const uint64_t hw_tuned_shapes[][3] = {
    {900, 900, 34},   {64, 1462, 37},   {834, 18, 394},   {110, 1252, 260},
    {12, 3400, 662},  {45, 282, 1600},  {282, 45, 1600},  {1392, 30, 957},
    {1410, 46, 887},  {1024, 1024, 128},{520, 517, 160},  {520, 520, 157},
    {645, 645, 261},  {106, 1310, 926}, {2420, 154, 56},  {26, 47, 356},
    {59, 652, 106},   {123, 139, 825},
};

#define HW_TUNED_COUNT (sizeof hw_tuned_shapes / sizeof hw_tuned_shapes[0])

// Staged float32 output stores (aligned and unaligned), widened 32-wide ragged
// fast-k, low-block 16 by 32 / 32 by 16 tiles, tiny thin-side long-k escape,
// mid-grid split-K, 2-block thin-edge splits, 3-block-thin float32 halving,
// light short-k float16, and single-stage fast-k exercised on hardware.
static const uint64_t hw_staged_and_ragged_shapes[][3] = {
    {256, 256, 16},  {257, 257, 17},  {512, 512, 16},  {257, 513, 34},
    {458, 138, 200}, {91, 287, 200},  {173, 125, 206}, {421, 42, 1276},
    {353, 72, 1076}, {19, 676, 904},  {32, 869, 565},  {156, 540, 200},
    {640, 640, 20},  {832, 832, 40},  {195, 1314, 47}, {700, 500, 40},
};

#define HW_STAGED_AND_RAGGED_COUNT                                             \
    (sizeof hw_staged_and_ragged_shapes /                                      \
     sizeof hw_staged_and_ragged_shapes[0])

// Auto split-K shapes exercised on hardware without --splits override
// (splits = 32, 16, and 4, including 16x16x32 in float16 and pad = 8).
static const uint64_t hw_auto_splitk_shapes[][3] = {
    {23, 32, 3815},
    {16, 16, 4096},
    {142, 35, 2506},
    {256, 256, 2048},
};

#define HW_AUTO_SPLITK_COUNT                                                   \
    (sizeof hw_auto_splitk_shapes / sizeof hw_auto_splitk_shapes[0])

// Extreme empty-slice shapes (31 empty slices out of 32 at k = 1).
static const uint64_t hw_empty_slice_shapes[][3] = {
    {16, 16, 1},
    {23, 32, 17},
};

#define HW_EMPTY_SLICE_COUNT                                                   \
    (sizeof hw_empty_slice_shapes / sizeof hw_empty_slice_shapes[0])

static int run_hardware(void)
{
    // The plan's own choices, then the same kernel with the last block row and
    // column of C in passes of their own, encoded as one concurrent set, then
    // auto and forced split-K across folded, empty-slice, and part-pass
    // dispatches.
    run_shapes("", hw_shapes, HW_SHAPE_COUNT);
    run_shapes("", hw_tuned_shapes, HW_TUNED_COUNT);
    run_shapes("", hw_staged_and_ragged_shapes, HW_STAGED_AND_RAGGED_COUNT);
    run_shapes("", hw_auto_splitk_shapes, HW_AUTO_SPLITK_COUNT);
    run_shapes("--split parts --encode concurrent", hw_edge_shapes,
               HW_EDGE_COUNT);
    run_shapes("--splits 4", hw_splitk_shapes, HW_SPLITK_COUNT);
    run_shapes("--splits 32", hw_empty_slice_shapes, HW_EMPTY_SLICE_COUNT);
    run_shapes("--splits 8 --split parts", hw_edge_shapes, HW_EDGE_COUNT);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return run_hardware();
    }
    return run_unit();
}
