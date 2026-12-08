// SPDX-License-Identifier: Apache-2.0
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <baremetal/baremetal.h>
#include <baremetal/cpu_cache.h>

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

// Walks the chain from slot 0 and marks every slot it lands on, so a slot
// visited twice or never is caught independently of bm_chase_cycle_length.
static int visits_every_slot_once(const void *buffer, size_t bytes)
{
    size_t slots = bytes / BM_CHASE_SLOT_BYTES;
    unsigned char *seen = calloc(slots, 1);
    if (seen == NULL) {
        return 0;
    }
    const char *base = buffer;
    const char *at = base;
    int whole = 1;
    for (size_t step = 0; step < slots; step++) {
        size_t index = (size_t)(at - base) / BM_CHASE_SLOT_BYTES;
        if (seen[index]) {
            whole = 0;
            break;
        }
        seen[index] = 1;
        at = *(const char *const *)at;
        if (at < base || at >= base + bytes ||
            (size_t)(at - base) % BM_CHASE_SLOT_BYTES != 0) {
            whole = 0;
            break;
        }
    }
    whole = whole && at == base;
    free(seen);
    return whole;
}

static void check_sizes(void)
{
    uint64_t sizes[80];
    size_t count = bm_chase_sizes(BM_CHASE_MIN_BYTES,
                                  BM_CHASE_DEFAULT_MAX_BYTES, sizes, 80);
    CHECK(count == 73);
    CHECK(sizes[0] == 4096);
    CHECK(sizes[4] == 8192);
    CHECK(sizes[20] == 131072);
    CHECK(sizes[72] == 1ull << 30);
    for (size_t i = 0; i < count; i++) {
        CHECK(sizes[i] % BM_CHASE_SLOT_BYTES == 0);
        if (i > 0) {
            CHECK(sizes[i] > sizes[i - 1]);
        }
    }
    CHECK(bm_chase_sizes(4096, 4096, sizes, 80) == 1);
    CHECK(bm_chase_sizes(4096, 8191, NULL, 0) == 4);
    CHECK(bm_chase_sizes(8192, 4096, sizes, 80) == 0);
    CHECK(bm_chase_sizes(64, 4096, sizes, 80) == 0);
    CHECK(bm_chase_sizes(4096, UINT64_MAX, NULL, 0) > 200);
}

// Ten sizes, small enough to walk quickly, every pattern and two seeds: each
// chain is one cycle through every slot, and the two seeds order a random one
// differently.
static void check_chains(void)
{
    uint64_t sizes[10];
    CHECK(bm_chase_sizes(4096, 4u << 20, NULL, 0) >= 10);
    size_t count = bm_chase_sizes(4096, 4u << 20, NULL, 0);
    uint64_t all[64];
    bm_chase_sizes(4096, 4u << 20, all, 64);
    for (size_t i = 0; i < 10; i++) {
        sizes[i] = all[i * (count - 1) / 9];
    }
    CHECK(sizes[0] == 4096 && sizes[9] == 4u << 20);

    void *buffer = malloc(4u << 20);
    void *other = malloc(4u << 20);
    if (buffer == NULL || other == NULL) {
        CHECK(!"allocation");
        free(buffer);
        free(other);
        return;
    }
    for (size_t i = 0; i < 10; i++) {
        size_t bytes = (size_t)sizes[i];
        uint64_t slots = bytes / BM_CHASE_SLOT_BYTES;
        for (int p = 0; p < BM_CHASE_PATTERN_COUNT; p++) {
            CHECK(bm_chase_build(buffer, bytes, (bm_chase_pattern)p, 7) ==
                  BM_OK);
            CHECK(bm_chase_cycle_length(buffer, bytes) == slots);
            CHECK(visits_every_slot_once(buffer, bytes));
        }
        CHECK(bm_chase_build(buffer, bytes, BM_CHASE_RANDOM, 1) == BM_OK);
        CHECK(bm_chase_build(other, bytes, BM_CHASE_RANDOM, 2) == BM_OK);
        uint64_t same = 0;
        for (uint64_t s = 0; s < slots; s++) {
            uintptr_t a = (uintptr_t)*(void **)((char *)buffer + s * 128) -
                          (uintptr_t)buffer;
            uintptr_t b = (uintptr_t)*(void **)((char *)other + s * 128) -
                          (uintptr_t)other;
            same += a == b;
        }
        CHECK(same < slots / 4);
    }

    // A page-local chain leaves a page only from its last slot to the next
    // page.
    size_t bytes = 4 * BM_CHASE_PAGE_BYTES + 4096;
    CHECK(bm_chase_build(buffer, bytes, BM_CHASE_PAGE_LOCAL, 3) == BM_OK);
    CHECK(bm_chase_cycle_length(buffer, bytes) == bytes / BM_CHASE_SLOT_BYTES);
    size_t crossings = 0;
    const char *at = buffer;
    do {
        const char *next = *(const char *const *)at;
        size_t from = (size_t)(at - (const char *)buffer) / BM_CHASE_PAGE_BYTES;
        size_t to = (size_t)(next - (const char *)buffer) / BM_CHASE_PAGE_BYTES;
        if (from != to) {
            crossings++;
            CHECK(to == (from + 1) % 5);
        }
        at = next;
    } while (at != buffer);
    CHECK(crossings == 5);

    // A sequential chain is the slots in order.
    CHECK(bm_chase_build(buffer, 4096, BM_CHASE_SEQUENTIAL, 0) == BM_OK);
    CHECK(*(void **)buffer == (char *)buffer + 128);
    CHECK(*(void **)((char *)buffer + 4096 - 128) == buffer);

    // Broken chains: a cycle that misses a slot, one that leaves the buffer,
    // and slot 0 leading into a cycle without it.
    CHECK(bm_chase_build(buffer, 4096, BM_CHASE_SEQUENTIAL, 0) == BM_OK);
    *(void **)((char *)buffer + 30 * 128) = buffer;
    CHECK(bm_chase_cycle_length(buffer, 4096) == 31);
    *(void **)((char *)buffer + 30 * 128) = (char *)buffer + 4096;
    CHECK(bm_chase_cycle_length(buffer, 4096) == 0);
    *(void **)((char *)buffer + 31 * 128) = (char *)buffer + 128;
    *(void **)((char *)buffer + 30 * 128) = (char *)buffer + 31 * 128;
    CHECK(bm_chase_cycle_length(buffer, 4096) == 0);
    *(void **)((char *)buffer + 30 * 128) = (char *)buffer + 31 * 128 + 8;
    CHECK(bm_chase_cycle_length(buffer, 4096) == 0);

    CHECK(bm_chase_build(NULL, 4096, BM_CHASE_RANDOM, 1) == BM_ERR_ARG);
    CHECK(bm_chase_build(buffer, 4000, BM_CHASE_RANDOM, 1) == BM_ERR_ARG);
    CHECK(bm_chase_build(buffer, 0, BM_CHASE_RANDOM, 1) == BM_ERR_ARG);
    CHECK(bm_chase_build(buffer, 4096, (bm_chase_pattern)9, 1) == BM_ERR_ARG);
    free(buffer);
    free(other);
}

// Four P sweeps on the M4 Pro this was written on, to 1 GiB on the default
// grid, in ns to two decimals: one at a load average near 7, whose 1.41 and
// 1.68 MiB sizes were preempted; one on a quieter machine; one whose climb
// from L2 to memory held 19 to 22 ns for three sizes; and one whose climb
// read 78 and 86 ns at 19 and 22.6 MiB, then 42 ns. All four climb from L2 to
// memory without a plateau between.
static const double loaded_p[73] = {
    0.69,   0.68,   0.68,   0.68,   0.68,   0.69,   0.68,   0.67,   0.66,
    0.66,   0.74,   0.72,   0.75,   0.68,   0.68,   0.66,   0.78,   0.71,
    0.66,   0.75,   0.68,   4.54,   7.73,   7.66,   7.91,   7.75,   7.29,
    8.60,   8.19,   8.84,   9.55,   10.06,  10.16,  9.16,   13.41,  18.97,
    11.51,  10.64,  8.39,   7.18,   9.17,   9.03,   10.37,  8.87,   9.55,
    11.00,  16.68,  23.97,  32.35,  45.89,  57.99,  51.85,  98.21,  107.49,
    110.37, 110.32, 172.36, 119.20, 121.08, 117.57, 119.60, 121.90, 121.87,
    126.01, 123.65, 127.55, 126.09, 123.32, 126.28, 126.20, 157.57, 129.85,
    127.15};
static const double quiet_p[73] = {
    0.72,   0.66,   0.66,   0.66,   0.67,   0.67,   0.79,   0.66,   0.66,
    0.68,   0.66,   0.66,   0.67,   0.67,   0.67,   0.67,   0.68,   0.67,
    0.67,   0.68,   0.68,   4.25,   5.11,   5.66,   5.99,   6.02,   6.00,
    6.08,   6.27,   6.23,   6.26,   6.22,   6.19,   6.17,   6.14,   6.13,
    6.14,   6.16,   6.36,   7.92,   8.42,   7.85,   7.71,   8.10,   8.71,
    10.40,  11.82,  16.77,  20.01,  27.24,  37.23,  47.60,  62.70,  98.77,
    108.85, 110.38, 113.25, 115.09, 116.16, 117.05, 118.02, 118.83, 119.32,
    119.61, 120.02, 120.48, 121.09, 121.28, 121.48, 121.95, 121.93, 122.13,
    122.67};
static const double flat_climb_p[73] = {
    0.72,   0.78,   0.70,   0.72,   0.71,   0.70,   0.70,   0.83,   0.85,
    0.87,   0.78,   0.75,   0.74,   0.74,   0.69,   0.71,   0.72,   0.84,
    0.78,   0.70,   0.73,   4.49,   5.42,   6.74,   7.25,   6.56,   6.67,
    6.93,   7.27,   7.73,   7.67,   7.76,   7.07,   7.04,   7.46,   7.45,
    6.99,   7.65,   7.87,   8.35,   9.96,   9.45,   9.87,   11.45,  11.74,
    18.65,  19.44,  22.47,  20.14,  27.24,  33.59,  45.19,  57.36,  73.30,
    113.26, 109.20, 114.95, 115.13, 116.66, 118.40, 119.90, 119.21, 119.63,
    120.32, 120.22, 121.61, 121.18, 122.87, 122.37, 121.91, 124.68, 123.47,
    122.44};
static const double bump_climb_p[73] = {
    0.67,   0.68,   0.70,   0.69,   0.73,   0.70,   0.68,   0.67,   0.67,
    0.66,   0.67,   0.69,   0.67,   0.67,   0.66,   0.66,   0.66,   0.66,
    0.67,   0.66,   0.69,   4.24,   5.06,   5.71,   5.92,   5.98,   6.02,
    6.02,   6.05,   6.05,   6.05,   6.07,   6.06,   6.06,   6.06,   6.06,
    6.02,   6.51,   6.43,   6.70,   7.21,   7.59,   7.65,   7.80,   7.92,
    8.15,   11.17,  15.31,  17.74,  77.71,  86.34,  42.07,  62.91,  72.07,
    110.17, 110.42, 113.31, 114.66, 117.62, 117.39, 121.20, 119.09, 119.70,
    119.94, 120.57, 121.74, 121.73, 122.90, 122.73, 124.72, 122.90, 122.39,
    124.83};

// Every measured P curve is l1, l2 and dram: no third level on the climb and
// no split of L2 at the preempted sizes.
static void check_measured(const uint64_t *sizes, const double *latency)
{
    bm_cache_level levels[BM_CACHE_MAX_LEVELS];
    size_t found = 0;
    CHECK(bm_cache_level_detect(sizes, latency, NULL, NULL, 73, levels, &found,
                                NULL) == BM_OK);
    CHECK(found == 3);
    if (found == 3) {
        CHECK(strcmp(levels[1].name, "l2") == 0);
        CHECK(strcmp(levels[2].name, "dram") == 0);
        CHECK(levels[0].step_bytes == 128u << 10);
        CHECK(levels[1].step_bytes >= 4u << 20 &&
              levels[1].step_bytes < 10u << 20);
        CHECK(levels[2].plateau_ns > 110.0 && levels[2].plateau_ns < 130.0);
    }
}

// The edges of the rule as cpu_cache.h states them.
static void check_rule_edges(const uint64_t *sizes)
{
    bm_cache_level levels[BM_CACHE_MAX_LEVELS];
    size_t found = 0;
    bm_cache_curve curve;

    // A step in the last two sizes is not seen: the level runs to the end.
    double late[10] = {1, 1, 1, 1, 1, 1, 1, 1, 9, 9};
    CHECK(bm_cache_level_detect(sizes, late, NULL, NULL, 10, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 1 && curve.tail == BM_CACHE_TAIL_LEVEL);
    CHECK(found == 1 && levels[0].step_bytes == 0 &&
          levels[0].last_bytes == sizes[9] && levels[0].plateau_ns == 1.0);

    // In the last three it is, and three sizes cannot open a level after it.
    double last3[11] = {1, 1, 1, 1, 1, 1, 1, 1, 9, 9, 9};
    CHECK(bm_cache_level_detect(sizes, last3, NULL, NULL, 11, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 1 && curve.tail == BM_CACHE_TAIL_CLIMBING);
    CHECK(found == 1 && levels[0].step_bytes == sizes[7] &&
          strcmp(levels[0].name, "l1") == 0);

    // The plateau leaves out the size being looked at, and an even count's
    // median is the mean of the middle two: sizes 0 to 7 give (0.5 + 0.84) / 2,
    // which 1.1 exceeds 1.5 times; with size 8 in, the median would be 0.84 and
    // 1.1 no step.
    double median[12] = {1.0, 0.84, 0.84, 0.84, 0.5, 0.5,
                         0.5, 0.5,  1.1,  1.1,  1.1, 1.1};
    CHECK(bm_cache_level_detect(sizes, median, NULL, NULL, 12, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 2 && levels[0].step_bytes == sizes[7] &&
          fabs(levels[0].plateau_ns - 0.67) < 1e-12);
    CHECK(found == 2 && fabs(levels[0].open_ratio - 1.0 / 0.84) < 1e-12);

    // Sizes past 1.2 times the median of all the level's sizes, either way,
    // stay out of its plateau: the climb out of a level before it steps, as
    // on a P core's L2, and the end of the climb into it and a preempted size,
    // as on an E core's.
    double climb[12] = {1, 1, 1, 1, 1, 1, 1.3, 1.45, 3, 3, 3, 3};
    CHECK(bm_cache_level_detect(sizes, climb, NULL, NULL, 12, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 2 && levels[0].plateau_ns == 1.0 &&
          levels[0].plateau_last_bytes == sizes[5] &&
          levels[0].last_bytes == sizes[7] &&
          levels[0].step_bytes == sizes[7]);
    double rising[13] = {0.85, 0.9, 1,   1, 1.1, 1.1, 0.5,
                         1.1,  1.1, 1.1, 3, 3,   3};
    CHECK(bm_cache_level_detect(sizes, rising, NULL, NULL, 13, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 1 && levels[0].first_bytes == sizes[0] &&
          levels[0].step_bytes == sizes[9] &&
          fabs(levels[0].plateau_ns - 1.1) < 1e-12 &&
          levels[0].plateau_last_bytes == sizes[9]);
    // The last level is trimmed the same way.
    double dips[8] = {1, 1, 9, 9, 9, 9, 5, 9};
    CHECK(bm_cache_level_detect(sizes, dips, NULL, NULL, 8, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 1 && levels[0].first_bytes == sizes[2] &&
          levels[0].plateau_ns == 9.0 &&
          levels[0].plateau_last_bytes == sizes[7]);
    // Two dips at its end move the median of all its sizes to 9 and leave
    // the trimmed one at 9.5, ending at the last size inside the band.
    double end_dips[8] = {1, 1, 9, 9, 10, 10, 5, 5};
    CHECK(bm_cache_level_detect(sizes, end_dips, NULL, NULL, 8, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 1 && levels[0].first_bytes == sizes[2] &&
          levels[0].last_bytes == sizes[7] && levels[0].plateau_ns == 9.5 &&
          levels[0].plateau_last_bytes == sizes[5]);

    // Both bounds of the opening band are included.
    double band[8] = {1.0, 1.2, 1.0, 1.0 / 1.2, 9, 9, 9, 9};
    CHECK(bm_cache_level_detect(sizes, band, NULL, NULL, 8, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 2 && levels[0].first_bytes == sizes[0] &&
          levels[0].open_ratio == 1.2);
}

// One E sweep on the M4 Pro, in ns to two decimals, and the mean clock of
// the E cluster over each size in GHz: the cluster ran at 2592 MHz from 11 to
// 32 KiB and near 1020 MHz from 38 KiB on.
static const double clock_drop_e_ns[73] = {
    2.03, 2.98, 2.97, 2.97, 1.42, 1.40, 1.23, 1.22, 1.26, 1.19, 1.22, 1.24,
    1.17, 2.96, 2.95, 2.89, 2.97, 7.63, 10.85, 12.65, 12.50, 13.29, 9.68, 11.48,
    13.35, 10.97, 10.31, 10.08, 13.78, 12.89, 13.87, 13.98, 10.54, 13.81, 13.89,
    13.89, 14.09, 14.66, 16.68, 31.42, 89.17, 69.29, 134.95, 90.16, 141.37,
    169.26, 216.33, 269.06, 329.88, 144.62, 334.97, 323.21, 149.68, 309.45,
    157.34, 308.32, 344.59, 345.11, 348.01, 348.97, 352.29, 347.51, 353.92,
    349.07, 354.31, 354.64, 352.19, 353.95, 351.00, 353.48, 355.36, 357.18,
    355.29};
static const double clock_drop_e_ghz[73] = {
    1.549, 1.308, 1.196, 1.186, 1.978, 2.236, 2.592, 2.592, 2.592, 2.592, 2.592,
    2.592, 2.592, 1.167, 1.081, 1.127, 1.143, 1.304, 1.295, 1.021, 1.196, 1.152,
    1.486, 1.307, 1.193, 1.547, 1.583, 1.500, 1.168, 1.178, 1.069, 1.125, 1.367,
    1.169, 1.208, 1.206, 1.058, 1.154, 1.094, 1.134, 1.196, 1.240, 1.228, 1.398,
    1.233, 1.161, 1.174, 1.202, 1.151, 1.739, 1.199, 1.182, 1.740, 1.169, 1.420,
    1.351, 1.136, 1.137, 1.092, 1.086, 1.104, 1.163, 1.103, 1.152, 1.093, 1.148,
    1.089, 1.117, 1.159, 1.140, 1.122, 1.137, 1.213};

// A clock change is not a cache level, in either direction.
static void check_clock(const uint64_t *sizes)
{
    bm_cache_level levels[BM_CACHE_MAX_LEVELS];
    size_t found = 0;
    bm_cache_curve curve;

    // 3 cycles to 128 KiB, 18 to 16 MiB, then 110 ns, at 4.5 GHz to 32 KiB
    // and 1.8 GHz past it, so 0.67 ns becomes 1.67 at 38 KiB. Then the clock
    // rises to 3.6 GHz at 256 MiB, which moves memory's cycles, not its ns.
    double ns[73];
    double ghz[73];
    for (size_t i = 0; i < 73; i++) {
        ghz[i] = sizes[i] <= (32u << 10)    ? 4.5
                 : sizes[i] < (256u << 20) ? 1.8
                                           : 3.6;
        double cycles = sizes[i] <= (128u << 10) ? 3.0 : 18.0;
        ns[i] = sizes[i] <= (16u << 20) ? cycles / ghz[i] : 110.0;
    }
    CHECK(bm_cache_level_detect(sizes, ns, ghz, NULL, 73, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 3 && curve.tail == BM_CACHE_TAIL_LEVEL);
    CHECK(found == 3 && levels[0].step_bytes == 128u << 10 &&
          levels[1].step_bytes == 16u << 20 &&
          strcmp(levels[2].name, "dram") == 0 &&
          levels[2].plateau_ns == 110.0);
    CHECK(curve.clock_refused > 0 && curve.clocked_steps > curve.clock_refused);
    // Without the clock the drop reads as a level.
    CHECK(bm_cache_level_detect(sizes, ns, NULL, NULL, 73, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 4 && levels[0].step_bytes == 32u << 10);
    CHECK(curve.clocked_steps == 0 && curve.clock_refused == 0);
    // A size whose clock is not known leaves the steps it takes part in to
    // nanoseconds.
    ghz[14] = 0.0;
    CHECK(bm_cache_level_detect(sizes, ns, ghz, NULL, 73, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 4 && levels[0].step_bytes == 32u << 10);
    ghz[14] = -1.0;
    CHECK(bm_cache_level_detect(sizes, ns, ghz, NULL, 73, levels, &found,
                                &curve) == BM_ERR_RANGE);
    // So does one inside the level, before the step: the clock must be known
    // at every size from the level's first.
    ghz[14] = 1.8;
    ghz[5] = 0.0;
    CHECK(bm_cache_level_detect(sizes, ns, ghz, NULL, 73, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 4 && levels[0].step_bytes == 32u << 10);
    ghz[5] = 4.5;

    // The measured sweep: its L1 steps at 64 KiB, not where the clock fell.
    CHECK(bm_cache_level_detect(sizes, clock_drop_e_ns, clock_drop_e_ghz, NULL,
                                73, levels, &found, &curve) == BM_OK);
    CHECK(found == 3 && levels[0].step_bytes == 64u << 10 &&
          strcmp(levels[2].name, "dram") == 0);
    CHECK(curve.clock_refused > 0);
    CHECK(bm_cache_level_detect(sizes, clock_drop_e_ns, NULL, NULL, 73, levels,
                                &found, &curve) == BM_OK);
    CHECK(found == 4 && levels[0].step_bytes == 32u << 10);
}

// Two sweeps cut at 4 MiB on the M4 Pro, in ns to two decimals. Each ends
// inside its L2.
static const double cut_p[41] = {
    0.66, 0.66, 0.66, 0.66, 0.66, 0.66, 0.66, 0.66, 0.66, 0.66, 0.66,
    0.66, 0.66, 0.66, 0.66, 0.66, 0.66, 0.66, 0.66, 0.66, 0.67, 4.12,
    4.97, 5.60, 5.92, 5.97, 6.00, 6.00, 6.02, 6.05, 6.05, 6.05, 5.97,
    6.05, 6.06, 6.06, 6.06, 5.98, 6.29, 6.78, 7.21};
static const double cut_e[41] = {
    2.79,  2.95,  2.95,  2.95,  2.95,  2.95,  2.95,  1.86,  2.94,  2.95, 2.22,
    2.95,  2.96,  2.95,  2.94,  2.95,  2.99,  10.67, 11.77, 12.52, 10.63, 13.36,
    13.03, 11.87, 13.75, 13.82, 13.82, 8.53,  11.09, 13.88, 12.91, 13.53, 12.78,
    13.84, 13.88, 13.87, 13.92, 15.78, 14.87, 18.22, 80.78};

// A sweep cut at 16 MiB, as --max-size 16MiB runs it, ends on the climb from
// L2 to memory: the sizes after the L2 step open nothing, and nothing is dram.
// One cut at 4 MiB ends inside L2, which is named last, not dram.
static void check_truncated(const uint64_t *sizes)
{
    bm_cache_level levels[BM_CACHE_MAX_LEVELS];
    size_t found = 0;
    bm_cache_curve curve;
    size_t count = bm_chase_sizes(4096, 16u << 20, NULL, 0);
    CHECK(count == 49);
    CHECK(bm_cache_level_detect(sizes, quiet_p, NULL, NULL, count, levels,
                                &found, &curve) == BM_OK);
    CHECK(found == 2 && curve.tail == BM_CACHE_TAIL_CLIMBING);
    CHECK(found == 2 && strcmp(levels[1].name, "l2") == 0 &&
          levels[1].step_bytes != 0);
    CHECK(strcmp(bm_cache_tail_name(curve.tail), "climbing") == 0);
    CHECK(strcmp(bm_cache_tail_name(BM_CACHE_TAIL_LEVEL), "level") == 0);

    count = bm_chase_sizes(4096, 4u << 20, NULL, 0);
    CHECK(count == 41);
    const double *cut[2] = {cut_p, cut_e};
    for (size_t c = 0; c < 2; c++) {
        CHECK(bm_cache_level_detect(sizes, cut[c], NULL, NULL, count, levels,
                                    &found, &curve) == BM_OK);
        CHECK(found == 2 && curve.tail == BM_CACHE_TAIL_LEVEL);
        CHECK(found == 2 && strcmp(levels[1].name, "last") == 0 &&
              levels[1].step_bytes == 0);
        for (size_t l = 0; l < found; l++) {
            CHECK(strcmp(levels[l].name, "dram") != 0);
        }
    }
    CHECK(found == 2 && levels[1].plateau_ns > 13.0 &&
          levels[1].plateau_ns < 14.0);
    CHECK(bm_cache_tail_name((bm_cache_tail)7) == NULL);
}

// Copies the curve without the sizes from..to and finds its levels.
static size_t detect_without(const uint64_t *sizes, const double *latency,
                             size_t count, size_t from, size_t to,
                             bm_cache_level *levels)
{
    uint64_t kept_sizes[73];
    double kept_ns[73];
    size_t kept = 0;
    for (size_t i = 0; i < count; i++) {
        if (i < from || i > to) {
            kept_sizes[kept] = sizes[i];
            kept_ns[kept++] = latency[i];
        }
    }
    size_t found = 0;
    CHECK(bm_cache_level_detect(kept_sizes, kept_ns, NULL, NULL, kept, levels,
                                &found, NULL) == BM_OK);
    return found;
}

// A latency curve over the 73 sizes of a default sweep: 0.8 ns to 128 KiB,
// 5 ns to 16 MiB with its last four sizes creeping up to 6.5 ns, 30 ns to
// 64 MiB and 110 ns past it, with two sizes climbing between each pair of
// levels and up to 4 percent of noise. The steps must land on 128 KiB, 16 MiB
// and 64 MiB, and each plateau on its level: the creep is more than 1.15
// times the plateau and less than 1.5 times it.
static void check_detect(void)
{
    uint64_t sizes[73];
    double latency[73];
    size_t count = bm_chase_sizes(4096, 1ull << 30, sizes, 73);
    CHECK(count == 73);
    static const double noise[] = {1.0, 1.02, 0.98, 1.04, 0.97, 1.01};
    static const struct {
        uint64_t last;
        double ns;
    } plateau[] = {{128u << 10, 0.8}, {16u << 20, 5.0}, {64u << 20, 30.0},
                   {UINT64_MAX, 110.0}};
    size_t level = 0;
    size_t since = 0;
    for (size_t i = 0; i < count; i++) {
        if (sizes[i] > plateau[level].last) {
            level++;
            since = 0;
        }
        double ns = plateau[level].ns;
        if (level > 0 && since < 2) {
            double low = plateau[level - 1].ns;
            ns = low + (ns - low) * (since == 0 ? 0.4 : 0.8);
        }
        if (level == 1 && sizes[i] > (8u << 20)) {
            ns *= 1.3;
        }
        latency[i] = ns * noise[i % 6];
        since++;
    }

    bm_cache_level levels[BM_CACHE_MAX_LEVELS];
    size_t found = 0;
    CHECK(bm_cache_level_detect(sizes, latency, NULL, NULL, count, levels,
                                &found, NULL) == BM_OK);
    CHECK(found == 4);
    if (found == 4) {
        CHECK(strcmp(levels[0].name, "l1") == 0);
        CHECK(strcmp(levels[1].name, "l2") == 0);
        CHECK(strcmp(levels[2].name, "slc") == 0);
        CHECK(strcmp(levels[3].name, "dram") == 0);
        CHECK(levels[0].step_bytes == 128u << 10);
        CHECK(levels[1].step_bytes == 16u << 20);
        CHECK(levels[2].step_bytes == 64u << 20);
        CHECK(levels[3].step_bytes == 0);
        CHECK(levels[0].first_bytes == 4096);
        CHECK(levels[3].last_bytes == 1ull << 30);
        CHECK(fabs(levels[0].plateau_ns - 0.8) < 0.04);
        CHECK(fabs(levels[1].plateau_ns - 5.0) < 0.2);
        CHECK(fabs(levels[2].plateau_ns - 30.0) < 1.2);
        CHECK(fabs(levels[3].plateau_ns - 110.0) < 4.4);
        // The climb to the second level is a transition, not part of it.
        CHECK(levels[1].first_bytes > (128u << 10) * 1.3);
    }

    // A flat curve is one level. Fewer than four sizes open none, and the
    // curve ends climbing.
    double flat[73];
    for (size_t i = 0; i < count; i++) {
        flat[i] = 2.0;
    }
    CHECK(bm_cache_level_detect(sizes, flat, NULL, NULL, count, levels, &found,
                                NULL) == BM_OK);
    CHECK(found == 1 && levels[0].step_bytes == 0 &&
          levels[0].plateau_ns == 2.0);
    bm_cache_curve curve;
    CHECK(bm_cache_level_detect(sizes, flat, NULL, NULL, 3, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 0 && curve.tail == BM_CACHE_TAIL_CLIMBING);
    CHECK(bm_cache_level_detect(sizes, flat, NULL, NULL, 4, levels, &found,
                                &curve) == BM_OK);
    CHECK(found == 1 && curve.tail == BM_CACHE_TAIL_LEVEL &&
          strcmp(levels[0].name, "l1") == 0 && levels[0].open_ratio == 1.0);

    // Every size twice the one before never settles. Levels of four sizes,
    // each four times the one before, stop at the most the array holds, the
    // last running to the end.
    double doubling[20];
    for (size_t i = 0; i < 20; i++) {
        doubling[i] = ldexp(1.0, (int)i);
    }
    CHECK(bm_cache_level_detect(sizes, doubling, NULL, NULL, 20, levels,
                                &found, &curve) == BM_OK);
    CHECK(found == 0 && curve.tail == BM_CACHE_TAIL_CLIMBING);
    double steps[34];
    for (size_t i = 0; i < 34; i++) {
        steps[i] = ldexp(1.0, 2 * (int)(i / BM_CACHE_SETTLE_SIZES));
    }
    CHECK(bm_cache_level_detect(sizes, steps, NULL, NULL, 34, levels, &found,
                                NULL) == BM_OK);
    CHECK(found == BM_CACHE_MAX_LEVELS);
    CHECK(strcmp(levels[4].name, "level5") == 0);
    CHECK(levels[BM_CACHE_MAX_LEVELS - 1].last_bytes == sizes[33]);
    CHECK(strcmp(levels[BM_CACHE_MAX_LEVELS - 1].name, "last") == 0);

    // Two and three levels: l1 and the last level, then l2 between them. A
    // curve that stops short of 1 GiB names its last level "last"; one that
    // reaches it, "dram".
    double two[8] = {1, 1, 1, 1, 9, 9, 9, 9};
    CHECK(bm_cache_level_detect(sizes, two, NULL, NULL, 8, levels, &found,
                                NULL) == BM_OK);
    CHECK(found == 2 && strcmp(levels[0].name, "l1") == 0 &&
          strcmp(levels[1].name, "last") == 0);
    uint64_t reach[9];
    memcpy(reach, sizes, sizeof reach);
    reach[8] = BM_CHASE_DEFAULT_MAX_BYTES;
    CHECK(bm_cache_level_detect(reach, two, NULL, NULL, 8, levels, &found,
                                NULL) == BM_OK);
    CHECK(found == 2 && strcmp(levels[1].name, "last") == 0);
    double two_more[9] = {1, 1, 1, 1, 9, 9, 9, 9, 9};
    bool last_paged[9] = {true, true, true, true, true,
                          true, true, true, false};
    CHECK(bm_cache_level_detect(reach, two_more, NULL, NULL, 9, levels, &found,
                                NULL) == BM_OK);
    CHECK(found == 2 && strcmp(levels[1].name, "dram") == 0);
    CHECK(bm_cache_level_detect(reach, two_more, NULL, last_paged, 9, levels,
                                &found, NULL) == BM_OK);
    CHECK(found == 2 && strcmp(levels[1].name, "dram") == 0);
    double three[12] = {1, 1, 1, 1, 9, 9, 9, 9, 90, 90, 90, 90};
    CHECK(bm_cache_level_detect(sizes, three, NULL, NULL, 12, levels, &found,
                                NULL) == BM_OK);
    CHECK(found == 3 && strcmp(levels[1].name, "l2") == 0 &&
          strcmp(levels[2].name, "last") == 0);
    CHECK(found == 3 && levels[0].step_bytes == sizes[3] &&
          levels[1].step_bytes == sizes[7] && levels[2].step_bytes == 0);

    // One or two sizes far above the L2 plateau, as preempted samples read,
    // stay inside L2: the levels are those of the curve without them.
    size_t spike = 0;
    while (sizes[spike] < (4u << 20)) {
        spike++;
    }
    double spiked[73];
    bm_cache_level clean[BM_CACHE_MAX_LEVELS];
    for (size_t width = 1; width <= 2; width++) {
        memcpy(spiked, latency, sizeof spiked);
        for (size_t k = spike; k < spike + width; k++) {
            spiked[k] = 2500.0;
        }
        CHECK(bm_cache_level_detect(sizes, spiked, NULL, NULL, count, levels,
                                    &found, NULL) == BM_OK);
        CHECK(found == 4);
        for (size_t l = 0; l < found && l < 4; l++) {
            CHECK(levels[l].step_bytes == (l == 0   ? 128u << 10
                                           : l == 1 ? 16u << 20
                                           : l == 2 ? 64u << 20
                                                    : 0));
        }
        CHECK(found == 4 && levels[1].first_bytes < sizes[spike] &&
              levels[1].last_bytes > sizes[spike + width - 1]);
    }

    // Three such sizes in a row are a step: counted, they close L2 at the size
    // before them. Left out as paged, the levels are those of the curve
    // without them, and their latency need not be above 0.
    for (size_t k = spike; k < spike + 3; k++) {
        spiked[k] = 2500.0;
    }
    CHECK(bm_cache_level_detect(sizes, spiked, NULL, NULL, count, levels,
                                &found, NULL) == BM_OK);
    CHECK(found >= 2 && levels[1].step_bytes == sizes[spike - 1]);
    bool valid[73];
    for (size_t i = 0; i < count; i++) {
        valid[i] = i < spike || i >= spike + 3;
    }
    size_t clean_found =
        detect_without(sizes, latency, count, spike, spike + 2, clean);
    CHECK(clean_found == 4);
    bm_cache_level masked[BM_CACHE_MAX_LEVELS];
    size_t masked_found = 0;
    CHECK(bm_cache_level_detect(sizes, spiked, NULL, valid, count, masked,
                                &masked_found, NULL) == BM_OK);
    CHECK(masked_found == clean_found);
    for (size_t l = 0; l < clean_found && masked_found == clean_found; l++) {
        CHECK(masked[l].step_bytes == clean[l].step_bytes);
        CHECK(masked[l].plateau_ns == clean[l].plateau_ns);
    }
    spiked[spike] = 0.0;
    CHECK(bm_cache_level_detect(sizes, spiked, NULL, valid, count, masked,
                                &masked_found, NULL) == BM_OK);
    for (size_t i = 0; i < count; i++) {
        valid[i] = false;
    }
    CHECK(bm_cache_level_detect(sizes, spiked, NULL, valid, count, masked,
                                &masked_found, NULL) == BM_OK);
    CHECK(masked_found == 0);

    // Two neighbours within the settle ratio on the climb from L2 to memory
    // are a bump, not a level: the climb stays a transition up to memory.
    double bump[24] = {1, 1, 1, 1, 1, 1, 5,  5,  5,   5,   5,   5,
                       5, 5, 10, 20, 40, 44, 70, 100, 100, 100, 100, 100};
    CHECK(bm_cache_level_detect(sizes, bump, NULL, NULL, 24, levels, &found,
                                NULL) == BM_OK);
    CHECK(found == 3);
    CHECK(found == 3 && strcmp(levels[2].name, "last") == 0 &&
          levels[1].step_bytes == sizes[13] &&
          levels[2].first_bytes == sizes[19] && levels[2].plateau_ns == 100.0);

    check_rule_edges(sizes);
    check_clock(sizes);
    check_truncated(sizes);

    check_measured(sizes, loaded_p);
    check_measured(sizes, quiet_p);
    check_measured(sizes, flat_climb_p);
    check_measured(sizes, bump_climb_p);

    double bad[3] = {1.0, 0.0, 1.0};
    CHECK(bm_cache_level_detect(sizes, bad, NULL, NULL, 3, levels, &found,
                                NULL) == BM_ERR_RANGE);
    uint64_t backwards[2] = {8192, 4096};
    CHECK(bm_cache_level_detect(backwards, flat, NULL, NULL, 2, levels, &found,
                                NULL) == BM_ERR_RANGE);
    CHECK(bm_cache_level_detect(sizes, flat, NULL, NULL, 0, levels, &found,
                                NULL) == BM_ERR_ARG);
    CHECK(bm_cache_level_detect(NULL, flat, NULL, NULL, 3, levels, &found,
                                NULL) == BM_ERR_ARG);
}

// A snapshot of three clusters whose busy time is busy_ms and whose states
// add up to total_ms, the rest of it IDLE.
static void fill_cluster(bm_clock_snapshot *snapshot, const char *name,
                         uint64_t busy_ms, uint64_t total_ms)
{
    bm_cpu_cluster *cluster =
        &snapshot->cpu_clusters[snapshot->cpu_cluster_count++];
    snprintf(cluster->name, sizeof cluster->name, "%s", name);
    cluster->state_count = 3;
    snprintf(cluster->states[0].name, sizeof cluster->states[0].name, "DOWN");
    snprintf(cluster->states[1].name, sizeof cluster->states[1].name, "IDLE");
    snprintf(cluster->states[2].name, sizeof cluster->states[2].name, "V18P0");
    cluster->states[0].residency_ns = 0;
    cluster->states[1].residency_ns = (total_ms - busy_ms) * 1000000;
    cluster->states[2].residency_ns = busy_ms * 1000000;
}

static bm_chase_placement place_with(bm_chase_core core, uint64_t e_busy,
                                     uint64_t e_total, uint64_t p_busy,
                                     uint64_t p_total, uint64_t p1_busy,
                                     uint64_t p1_total, bm_chase_sweep *sweep)
{
    static bm_clock_snapshot snapshot;
    memset(&snapshot, 0, sizeof snapshot);
    snapshot.has_cpu_residency = 1;
    fill_cluster(&snapshot, "ECPU", e_busy, e_total);
    fill_cluster(&snapshot, "PCPU", p_busy, p_total);
    fill_cluster(&snapshot, "PCPU1", p1_busy, p1_total);
    memset(sweep, 0, sizeof *sweep);
    bm_chase_place(&snapshot, core, sweep);
    return sweep->placement;
}

static void check_placement(void)
{
    bm_chase_sweep sweep;

    // A P sweep with the E cluster busy a quarter of the time: ok, though the
    // P clusters split the thread between them.
    CHECK(place_with(BM_CHASE_CORE_P, 250, 1000, 600, 1000, 400, 1000,
                     &sweep) == BM_CHASE_PLACEMENT_OK);
    CHECK(sweep.cluster_count == 3);
    CHECK(fabs(sweep.requested_busy - 1.0) < 1e-12);
    CHECK(fabs(sweep.other_busy - 0.25) < 1e-12);
    CHECK(strcmp(sweep.clusters[2].name, "PCPU1") == 0);

    // The same residency asked of the E cores: the P clusters were busy far
    // more than half of it and the E cluster a quarter, so it ran elsewhere.
    CHECK(place_with(BM_CHASE_CORE_E, 250, 1000, 600, 1000, 400, 1000,
                     &sweep) == BM_CHASE_PLACEMENT_WRONG);
    CHECK(fabs(sweep.requested_busy_max - 0.25) < 1e-12);

    // An E sweep whose E cluster was busy throughout, with P clusters whose
    // states account for little of the time: the missing time might have
    // been busy, so nothing is known.
    CHECK(place_with(BM_CHASE_CORE_E, 1000, 1000, 100, 300, 0, 400, &sweep) ==
          BM_CHASE_PLACEMENT_UNKNOWN);
    CHECK(fabs(sweep.clusters[1].missing - 0.7) < 1e-12);
    CHECK(fabs(sweep.other_busy_max - 1.4) < 1e-12);

    // The same with the P clusters accounted for and quiet: ok.
    CHECK(place_with(BM_CHASE_CORE_E, 1000, 1000, 100, 1000, 0, 1000,
                     &sweep) == BM_CHASE_PLACEMENT_OK);

    // A requested kind whose missing time could make up half: not wrong.
    CHECK(place_with(BM_CHASE_CORE_P, 900, 1000, 0, 400, 0, 1000, &sweep) ==
          BM_CHASE_PLACEMENT_UNKNOWN);

    // No residency leaves the sweep as it was.
    bm_clock_snapshot empty;
    memset(&empty, 0, sizeof empty);
    memset(&sweep, 0, sizeof sweep);
    bm_chase_place(&empty, BM_CHASE_CORE_P, &sweep);
    CHECK(sweep.cluster_count == 0 &&
          sweep.placement == BM_CHASE_PLACEMENT_UNKNOWN);
    CHECK(strcmp(bm_chase_placement_name(BM_CHASE_PLACEMENT_WRONG), "wrong") ==
          0);
}

static void check_options(void)
{
    bm_chase_options options = bm_chase_options_default();
    CHECK(options.core == BM_CHASE_CORE_P);
    CHECK(options.pattern == BM_CHASE_RANDOM);
    CHECK(options.min_bytes == 4096);
    CHECK(options.max_bytes == 1ull << 30);
    CHECK(options.loads == 1u << 20);
    CHECK(options.samples == 21);
    CHECK(strcmp(bm_chase_pattern_name(BM_CHASE_PAGE_LOCAL), "page-local") ==
          0);
    CHECK(bm_chase_pattern_name((bm_chase_pattern)3) == NULL);
    CHECK(strcmp(bm_chase_core_name(BM_CHASE_CORE_E), "e") == 0);

    bm_chase_sweep sweep;
    CHECK(bm_cpu_chase_measure(NULL, &sweep) == BM_ERR_ARG);
    bm_chase_options bad = options;
    bad.loads = 100;
    CHECK(bm_cpu_chase_measure(&bad, &sweep) == BM_ERR_ARG);
    bad = options;
    bad.samples = 4;
    CHECK(bm_cpu_chase_measure(&bad, &sweep) == BM_ERR_ARG);
    bad = options;
    bad.core = (bm_chase_core)2;
    CHECK(bm_cpu_chase_measure(&bad, &sweep) == BM_ERR_ARG);
    bad = options;
    bad.max_bytes = 2048;
    CHECK(bm_cpu_chase_measure(&bad, &sweep) == BM_ERR_ARG);
    bad = options;
    bad.max_bytes = 1ull << 40;
    CHECK(bm_cpu_chase_measure(&bad, &sweep) == BM_ERR_RANGE);

    // The memory bound allows exactly the machine's memory and nothing past
    // it, checked without allocating either.
    uint64_t memory = 0;
    size_t length = sizeof memory;
    CHECK(sysctlbyname("hw.memsize", &memory, &length, NULL, 0) == 0);
    CHECK(bm_chase_options_check(&options) == BM_OK);
    CHECK(bm_chase_options_check(NULL) == BM_ERR_ARG);
    bad = options;
    bad.max_bytes = memory;
    CHECK(bm_chase_options_check(&bad) == BM_OK);
    bad.max_bytes = memory + 1;
    CHECK(bm_chase_options_check(&bad) == BM_ERR_RANGE);
    bad.loads = 100;
    CHECK(bm_chase_options_check(&bad) == BM_ERR_ARG);
}

// Each paging bound fails a size alone, at its edge, while the other holds.
static void check_paging_bounds(void)
{
    const uint64_t events = 10;
    const uint64_t edge_ns = events * BM_CHASE_FAULT_NS * 100;
    const uint64_t edge_loads = events * BM_CHASE_LOADS_PER_FAULT;
    double share = 0.0;
    CHECK(bm_chase_paging_valid(events, edge_ns, edge_loads, &share));
    CHECK(fabs(share - BM_CHASE_FAULT_SHARE) < 1e-12);
    CHECK(!bm_chase_paging_valid(events, edge_ns - 1, UINT64_MAX / 2, &share));
    CHECK(share > BM_CHASE_FAULT_SHARE);
    CHECK(!bm_chase_paging_valid(events, UINT64_MAX / 2, edge_loads - 1, NULL));
    CHECK(bm_chase_paging_valid(0, 1, 0, &share) && share == 0.0);
    CHECK(!bm_chase_paging_valid(0, 0, 1u << 20, &share) && isinf(share));
}

static const char *param(const bm_result *result, const char *key)
{
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            return result->params[i].value;
        }
    }
    return "";
}

// A size's clock is "none", or the sweep's value to three decimals within
// what the cluster's states allow.
static void check_clock_param(const bm_result *result, double ghz, double low,
                              double high)
{
    const char *text = param(result, "ghz");
    if (strcmp(text, "none") == 0) {
        CHECK(ghz == 0.0);
        return;
    }
    CHECK(ghz >= low && ghz <= high);
    CHECK(fabs(strtod(text, NULL) - ghz) < 0.0005);
}

// Clock readings and a time for bm_chase_warm_up: each reading takes the
// next value, the last one again once they run out, and advances the time by
// step_ns.
typedef struct warm_script {
    const double *ghz;
    size_t count;
    size_t reads;
    uint64_t now;
    uint64_t step_ns;
} warm_script;

static double script_read(void *ctx)
{
    warm_script *script = ctx;
    size_t at = script->reads < script->count ? script->reads : script->count - 1;
    script->reads++;
    script->now += script->step_ns;
    return script->ghz[at];
}

static uint64_t script_now(void *ctx)
{
    return ((warm_script *)ctx)->now;
}

static double warm_run(bm_chase_core core, uint64_t limit_ns, double floor_ghz,
                       double top_ghz, const double *ghz, size_t count,
                       size_t *reads)
{
    warm_script script = {ghz, count, 0, 0, 1000000};
    bm_chase_warm_source source = {script_read, script_now, &script};
    double got = bm_chase_warm_up(core, limit_ns, floor_ghz, top_ghz, &source);
    *reads = script.reads;
    return got;
}

// The warm-up rule as cpu_cache.h states it, with the M4 Pro's P cluster
// (1.26 to 4.512 GHz) and E cluster (1.02 to 2.592 GHz), one reading a
// millisecond.
static void check_warm_up(void)
{
    size_t reads = 0;
    const uint64_t limit = 100000000;

    // A P core spins past readings below 97% of its fastest state, 4.377 GHz,
    // and stops at the first one above it.
    const double rising[] = {3.0, 4.0, 4.4, 4.5};
    CHECK(warm_run(BM_CHASE_CORE_P, limit, 1.26, 4.512, rising, 4, &reads) ==
          4.4);
    CHECK(reads == 3);

    // For at most limit_ns, then it keeps the last reading.
    const double stuck[] = {4.0};
    CHECK(warm_run(BM_CHASE_CORE_P, 10000000, 1.26, 4.512, stuck, 1, &reads) ==
          4.0);
    CHECK(reads >= 10 && reads <= 12);

    // An E core takes one reading, however slow.
    CHECK(warm_run(BM_CHASE_CORE_E, limit, 1.02, 2.592, rising, 4, &reads) ==
          3.0);
    CHECK(reads == 1);

    // A reading below the cluster's lowest state is taken again.
    const double preempted[] = {0.5, 0.6, 1.2, 2.0};
    CHECK(warm_run(BM_CHASE_CORE_E, limit, 1.02, 2.592, preempted, 4, &reads) ==
          1.2);
    CHECK(reads == 3);

    // Up to three times, then it is unknown.
    const double low[] = {0.5, 0.5, 0.5, 0.5, 2.0};
    CHECK(warm_run(BM_CHASE_CORE_E, limit, 1.02, 2.592, low, 5, &reads) == 0.0);
    CHECK(reads == 1 + BM_CHASE_WARM_RETAKES);
    const double last[] = {0.5, 0.5, 0.5, 1.02};
    CHECK(warm_run(BM_CHASE_CORE_E, limit, 1.02, 2.592, last, 4, &reads) ==
          1.02);

    // A P core spins on past an unknown reading.
    const double lost[] = {0.4, 0.4, 0.4, 0.4, 4.5};
    CHECK(warm_run(BM_CHASE_CORE_P, limit, 1.26, 4.512, lost, 5, &reads) ==
          4.5);
    CHECK(reads == 5);

    // Without the tables neither part applies.
    const double slow[] = {0.3, 4.5};
    CHECK(warm_run(BM_CHASE_CORE_P, limit, 0.0, 0.0, slow, 2, &reads) == 0.3);
    CHECK(reads == 1);
    CHECK(bm_chase_warm_up(BM_CHASE_CORE_P, limit, 1.26, 4.512, NULL) == 0.0);
}

// A size's warm_ghz: unknown, or a clock from low to high GHz. Only a reading
// that was not preempted is judged.
static void check_warm_param(const bm_result *result, double low, double high)
{
    const char *text = param(result, "warm_ghz");
    if (strcmp(text, "none") == 0) {
        return;
    }
    double warm = strtod(text, NULL);
    CHECK(warm >= low && warm <= high);
}

// One size on a P core, timed for real.
static int chase_one(uint64_t bytes, double *latency, bm_chase_sweep *sweep)
{
    bm_chase_options options = bm_chase_options_default();
    options.min_bytes = bytes;
    options.max_bytes = bytes;
    bm_status status = bm_cpu_chase_measure(&options, sweep);
    CHECK(status == BM_OK);
    if (status != BM_OK) {
        return 0;
    }
    CHECK(sweep->count == 1);
    const bm_result *result = &sweep->results[0];
    CHECK(result->samples.count == BM_CHASE_SAMPLES);
    CHECK(strcmp(param(result, "cycle_len"), param(result, "slots")) == 0);
    CHECK(result->attachment_count == 3);
    CHECK(sweep->locked_bytes == bytes);
    CHECK(strcmp(param(result, "locked"), "true") == 0);
    check_clock_param(result, sweep->ghz[0], 1.0, 5.0);
    check_warm_param(result, 1.0, 5.0);
    *latency = sweep->latency_ns[0];
    printf("%s latency_ns=%.3f ghz=%s warm_ghz=%s cycle_len=%s "
           "locked_bytes=%" PRIu64 " placement=%s\n",
           result->name, *latency, param(result, "ghz"),
           param(result, "warm_ghz"),
           param(result, "cycle_len"), sweep->locked_bytes,
           bm_chase_placement_name(sweep->placement));
    return 1;
}

// A buffer mapped from a file: msync with MS_SYNC and MS_INVALIDATE writes
// its pages back and unmaps them, and the next load of each faults it back in
// with its contents, which is what a page the system reclaims costs.
typedef struct pager {
    void *buffer;
    size_t bytes;
    atomic_int stop;
    _Atomic uint64_t passes;
} pager;

static void *invalidate(void *ctx)
{
    pager *job = ctx;
    while (!atomic_load(&job->stop)) {
        msync(job->buffer, job->bytes, MS_SYNC | MS_INVALIDATE);
        atomic_fetch_add(&job->passes, 1);
        usleep(1000);
    }
    return NULL;
}

static void check_paging(void)
{
    const size_t bytes = 4u << 20;
    char path[] = "/tmp/test_cpu_chase.XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) {
        return;
    }
    unlink(path);
    void *buffer = MAP_FAILED;
    if (ftruncate(fd, (off_t)bytes) == 0) {
        buffer = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    }
    close(fd);
    CHECK(buffer != MAP_FAILED);
    if (buffer == MAP_FAILED) {
        return;
    }

    // The clean run is long enough that the process's own faults, such as a
    // sanitizer's, stay under both bounds; the paged run is short because
    // every load in it may fault.
    bm_chase_options options = bm_chase_options_default();
    options.samples = 9;
    bm_timer_test test;
    CHECK(bm_timer_measure(&test, NULL) == BM_OK);

    bm_result clean;
    bm_result paged;
    bm_result_init(&clean);
    CHECK(bm_chase_time_size(&options, buffer, bytes, &test, &clean) == BM_OK);
    bm_result_free(&clean);
    bm_result_init(&clean);
    bm_result_init(&paged);
    CHECK(bm_chase_time_size(&options, buffer, bytes, &test, &clean) == BM_OK);
    options.loads = 1u << 16;

    pager job = {buffer, bytes, 0, 0};
    pthread_t thread;
    int started = pthread_create(&thread, NULL, invalidate, &job) == 0;
    CHECK(started);
    if (started) {
        while (atomic_load(&job.passes) == 0) {
            usleep(100);
        }
        CHECK(bm_chase_time_size(&options, buffer, bytes, &test, &paged) ==
              BM_OK);
        atomic_store(&job.stop, 1);
        pthread_join(thread, NULL);
    }
    printf("clean: latency_ns=%s page_reclaims=%s page_faults=%s "
           "fault_share=%s valid=%s\n",
           param(&clean, "latency_ns"), param(&clean, "page_reclaims"),
           param(&clean, "page_faults"), param(&clean, "fault_share"),
           param(&clean, "valid"));
    printf("paged: latency_ns=%s page_reclaims=%s page_faults=%s "
           "fault_share=%s valid=%s passes=%" PRIu64 "\n",
           param(&paged, "latency_ns"), param(&paged, "page_reclaims"),
           param(&paged, "page_faults"), param(&paged, "fault_share"),
           param(&paged, "valid"), atomic_load(&job.passes));
    CHECK(strcmp(param(&clean, "valid"), "true") == 0);
    CHECK(strcmp(param(&clean, "cycle_len"), param(&clean, "slots")) == 0);
    double ticks = strtod(param(&clean, "min_region_ticks"), NULL);
    double tick_ns = test.clocks[BM_CLOCK_ABSOLUTE].tick_ns;
    CHECK(fabs(ticks * tick_ns - (double)clean.summary.min) <
          1e-6 * (double)clean.summary.min);
    CHECK(strcmp(param(&paged, "valid"), "false") == 0);
    CHECK(strcmp(param(&paged, "cycle_len"), param(&paged, "slots")) == 0);
    bm_result_free(&clean);
    bm_result_free(&paged);
    munmap(buffer, bytes);
}

// A short E sweep. Its residency is too short to tell the clusters apart
// reliably, so placement must only not read wrong; what shows where it ran is
// the L1 latency, three cycles at the E cluster's lower clock: at least 1.3
// times p_l1_ns, the P sweep's at 4 KiB. Without the process mark the thread
// runs on a P core and reads the P latency.
static void check_e_placement(double p_l1_ns)
{
    bm_chase_options options = bm_chase_options_default();
    options.core = BM_CHASE_CORE_E;
    options.max_bytes = 64u << 10;
    bm_chase_sweep sweep;
    CHECK(bm_cpu_chase_measure(&options, &sweep) == BM_OK);
    CHECK(sweep.count > 0);
    double e_l1_ns = sweep.count > 0 ? sweep.latency_ns[0] : 0.0;
    for (size_t k = 0; k < sweep.count; k++) {
        check_clock_param(&sweep.results[k], sweep.ghz[k], 1.0, 2.6);
        check_warm_param(&sweep.results[k], 1.0, 2.7);
    }
    printf("e: l1_ns=%.3f ghz=%s p_l1_ns=%.3f requested_busy=%.3f..%.3f "
           "other_busy=%.3f..%.3f placement=%s wall_s=%.2f\n",
           e_l1_ns, sweep.count > 0 ? param(&sweep.results[0], "ghz") : "none",
           p_l1_ns, sweep.requested_busy, sweep.requested_busy_max,
           sweep.other_busy, sweep.other_busy_max,
           bm_chase_placement_name(sweep.placement),
           (double)sweep.wall_ns / 1e9);
    CHECK(sweep.cluster_count > 0);
    CHECK(sweep.placement != BM_CHASE_PLACEMENT_WRONG);
    CHECK(e_l1_ns >= 1.3 * p_l1_ns);
    bm_chase_sweep_free(&sweep);
}

// A cluster with the states IOReport names on the M4 Pro: DOWN, IDLE, then
// count performance states named V0P<count - 1> up to V<count - 1>P0, each with
// the milliseconds in ms at its index, DOWN and IDLE first.
static void fill_states(bm_clock_snapshot *snapshot, const char *name,
                        size_t count, const double *ms)
{
    bm_cpu_cluster *cluster =
        &snapshot->cpu_clusters[snapshot->cpu_cluster_count++];
    snprintf(cluster->name, sizeof cluster->name, "%s", name);
    cluster->state_count = count == 0 ? 0 : count + 2;
    for (size_t s = 0; s < cluster->state_count; s++) {
        char *state = cluster->states[s].name;
        size_t size = sizeof cluster->states[s].name;
        if (s < 2) {
            snprintf(state, size, "%s", s == 0 ? "DOWN" : "IDLE");
        } else {
            snprintf(state, size, "V%zuP%zu", s - 2, count - 1 - (s - 2));
        }
        cluster->states[s].residency_ns = (uint64_t)(ms[s] * 1e6);
    }
}

// The clock of a size from residencies two P sweeps recorded on the M4 Pro,
// with the frequencies this machine's I/O registry gives.
static void check_size_ghz(void)
{
    double e_at_14m[9] = {0, 322.32, 57.52, 4.45, 4.33, 6.19, 4.44, 0, 4.52};
    double down[21] = {296.08, 0.02, 0.26};
    double busy[21] = {0, 106.97, 0.23, 0, 0, 0, 0, 0.04};
    busy[20] = 296.53;
    bm_clock_snapshot snapshot;
    memset(&snapshot, 0, sizeof snapshot);
    snapshot.has_cpu_residency = 1;
    fill_states(&snapshot, "ECPU", 7, e_at_14m);
    fill_states(&snapshot, "PCPU", 19, down);
    fill_states(&snapshot, "PCPU1", 19, busy);
    double p_ghz = bm_chase_size_ghz(&snapshot, BM_CHASE_CORE_P);
    double e_ghz = bm_chase_size_ghz(&snapshot, BM_CHASE_CORE_E);
    printf("size_ghz: p=%.4f e=%.4f\n", p_ghz, e_ghz);
    CHECK(p_ghz > 4.50 && p_ghz <= 4.512);
    // The E cluster's performance states hold a fifth of the span.
    CHECK(e_ghz == 0.0);

    // The cluster that ran the thread reports no states, and the other a
    // fraction of a millisecond at its lowest clock: no clock, not 1.26 GHz.
    double e_at_16m[9] = {0, 409.85, 55.4, 1.15, 0, 0.88, 0, 0, 0.48};
    double idle[21] = {287.9, 179.26, 0.49};
    memset(&snapshot, 0, sizeof snapshot);
    snapshot.has_cpu_residency = 1;
    fill_states(&snapshot, "ECPU", 7, e_at_16m);
    fill_states(&snapshot, "PCPU", 0, idle);
    fill_states(&snapshot, "PCPU1", 19, idle);
    CHECK(bm_chase_size_ghz(&snapshot, BM_CHASE_CORE_P) == 0.0);

    // The cluster that ran the thread reports no time, and the other P
    // cluster is busy at its lowest clock with other work: the first could
    // have held the thread, so no clock.
    double none[21] = {0};
    double ms_e[9] = {0, 64, 1};
    double other_low[21] = {0, 25, 40};
    memset(&snapshot, 0, sizeof snapshot);
    snapshot.has_cpu_residency = 1;
    fill_states(&snapshot, "ECPU", 7, ms_e);
    fill_states(&snapshot, "PCPU", 19, none);
    fill_states(&snapshot, "PCPU1", 19, other_low);
    CHECK(bm_chase_size_ghz(&snapshot, BM_CHASE_CORE_P) == 0.0);

    // Both P clusters read busy, at 4512 MHz and at 1260: no clock.
    double top[21] = {0, 5};
    top[20] = 60;
    double idle_low[21] = {0, 3, 62};
    memset(&snapshot, 0, sizeof snapshot);
    snapshot.has_cpu_residency = 1;
    fill_states(&snapshot, "ECPU", 7, ms_e);
    fill_states(&snapshot, "PCPU", 19, top);
    fill_states(&snapshot, "PCPU1", 19, idle_low);
    CHECK(bm_chase_size_ghz(&snapshot, BM_CHASE_CORE_P) == 0.0);

    // The other P cluster's states add up to twice the interval, so the
    // thread's cluster falls under half of that span: it could still have
    // held the thread, so no clock.
    double doubled[21] = {0, 0, 130};
    memset(&snapshot, 0, sizeof snapshot);
    snapshot.has_cpu_residency = 1;
    fill_states(&snapshot, "ECPU", 7, ms_e);
    fill_states(&snapshot, "PCPU", 19, top);
    fill_states(&snapshot, "PCPU1", 19, doubled);
    CHECK(bm_chase_size_ghz(&snapshot, BM_CHASE_CORE_P) == 0.0);

    // An E sweep whose thread ran on a P core while the E cluster was busy
    // with other work reads the E cluster's clock: the residency cannot tell.
    double e_busy[9] = {0, 1, 64};
    double p_busy[21] = {0, 1};
    p_busy[20] = 64;
    memset(&snapshot, 0, sizeof snapshot);
    snapshot.has_cpu_residency = 1;
    fill_states(&snapshot, "ECPU", 7, e_busy);
    fill_states(&snapshot, "PCPU", 19, p_busy);
    CHECK(fabs(bm_chase_size_ghz(&snapshot, BM_CHASE_CORE_E) - 1.020) < 1e-9);

    // An E cluster busy at its lowest state reads that state's 1020 MHz.
    double low[9] = {0, 1.0, 60.0};
    memset(&snapshot, 0, sizeof snapshot);
    snapshot.has_cpu_residency = 1;
    fill_states(&snapshot, "ECPU", 7, low);
    CHECK(fabs(bm_chase_size_ghz(&snapshot, BM_CHASE_CORE_E) - 1.020) < 1e-9);
    snapshot.has_cpu_residency = 0;
    CHECK(bm_chase_size_ghz(&snapshot, BM_CHASE_CORE_E) == 0.0);
    CHECK(bm_chase_size_ghz(NULL, BM_CHASE_CORE_E) == 0.0);
}

static void check_hw(void)
{
    check_size_ghz();
    bm_chase_sweep small = {0};
    bm_chase_sweep large = {0};
    double near = 0.0;
    double far = 0.0;
    if (chase_one(4096, &near, &small) && chase_one(256u << 20, &far, &large)) {
        CHECK(near > 0.0);
        CHECK(far >= 10.0 * near);
        printf("ratio=%.1f\n", far / near);
    }
    bm_chase_sweep_free(&small);
    bm_chase_sweep_free(&large);
    check_paging();
    check_e_placement(near);
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        check_hw();
    } else {
        check_sizes();
        check_chains();
        check_detect();
        check_placement();
        check_options();
        check_paging_bounds();
        check_warm_up();
    }
    if (failures != 0) {
        fprintf(stderr, "%d checks failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
