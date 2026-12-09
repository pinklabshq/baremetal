// SPDX-License-Identifier: Apache-2.0
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>
#include <baremetal/gpu_cache.h>

#ifndef BM_KERNEL_PATH
#define BM_KERNEL_PATH "tests/kernels/chase.metal"
#endif

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

// Walks of 400 ns a step over a 20 us fixed cost, with noise that leaves each
// median on the line, give back exactly that latency and that fixed cost.
static void check_slope(void)
{
    static const int64_t noise[] = {-900, 350, 0, 1200, -350};
    bm_samples short_ns = {NULL, 0, 0};
    bm_samples long_ns = {NULL, 0, 0};
    for (size_t i = 0; i < 5; i++) {
        CHECK(bm_samples_push(&short_ns, (uint64_t)(20000 + 400 * 65536 +
                                                    noise[i])) == BM_OK);
        CHECK(bm_samples_push(&long_ns, (uint64_t)(20000 + 400 * 262144 +
                                                   noise[4 - i])) == BM_OK);
    }
    double latency = 0.0;
    double fixed = 0.0;
    CHECK(bm_gpu_chase_slope(&short_ns, &long_ns, 65536, 262144, &latency,
                             &fixed) == BM_OK);
    CHECK(latency == 400.0);
    CHECK(fixed == 20000.0);

    CHECK(bm_gpu_chase_slope(&short_ns, &long_ns, 262144, 65536, &latency,
                             &fixed) == BM_ERR_ARG);
    CHECK(bm_gpu_chase_slope(&short_ns, &long_ns, 65536, 65536, &latency,
                             &fixed) == BM_ERR_ARG);
    CHECK(bm_gpu_chase_slope(NULL, &long_ns, 1, 2, &latency, &fixed) ==
          BM_ERR_ARG);
    bm_samples empty = {NULL, 0, 0};
    CHECK(bm_gpu_chase_slope(&empty, &long_ns, 1, 2, &latency, &fixed) ==
          BM_ERR_EMPTY);
    bm_samples_free(&short_ns);
    bm_samples_free(&long_ns);
}

static void check_sizes(void)
{
    uint64_t sizes[BM_GPU_CHASE_MAX_SIZES];
    size_t count = bm_gpu_chase_sizes(BM_GPU_CHASE_MIN_BYTES,
                                      BM_GPU_CHASE_DEFAULT_MAX_BYTES, sizes,
                                      BM_GPU_CHASE_MAX_SIZES);
    CHECK(count == 81);
    CHECK(sizes[0] == 1024);
    CHECK(sizes[1] == 1280);
    CHECK(sizes[4] == 2048);
    CHECK(sizes[count - 1] == 1ull << 30);
    for (size_t i = 0; i < count; i++) {
        CHECK(sizes[i] % BM_GPU_CHASE_SLOT_BYTES == 0);
        CHECK(i == 0 || sizes[i] > sizes[i - 1]);
    }
    CHECK(bm_gpu_chase_sizes(4096, 4096, sizes, 4) == 1 && sizes[0] == 4096);
    CHECK(bm_gpu_chase_sizes(5000, 5100, sizes, 4) == 0);
    CHECK(bm_gpu_chase_sizes(1024, 1ull << 30, sizes, 80) == 0);
    CHECK(bm_gpu_chase_sizes(1024, BM_GPU_CHASE_LIMIT_BYTES, sizes,
                             BM_GPU_CHASE_MAX_SIZES) ==
          BM_GPU_CHASE_MAX_SIZES);
    CHECK(sizes[BM_GPU_CHASE_MAX_SIZES - 1] == BM_GPU_CHASE_LIMIT_BYTES);
    CHECK(bm_gpu_chase_sizes(UINT64_MAX, UINT64_MAX, sizes, 4) == 0);
    CHECK(bm_gpu_chase_sizes(1024, UINT64_MAX, sizes,
                             BM_GPU_CHASE_MAX_SIZES) ==
          BM_GPU_CHASE_MAX_SIZES);
}

// Following the chain from slot 0 comes back to slot 0 after exactly slots
// steps and visits every slot once on the way.
static void check_cycle(bm_gpu_chase_pattern pattern, uint64_t slots)
{
    uint32_t *words = calloc(slots * BM_GPU_CHASE_SLOT_WORDS, sizeof *words);
    unsigned char *seen = calloc(slots, 1);
    CHECK(words != NULL && seen != NULL);
    if (words == NULL || seen == NULL) {
        free(words);
        free(seen);
        return;
    }
    CHECK(bm_gpu_chase_build(pattern, 7, slots, words) == BM_OK);
    uint32_t i = 0;
    uint64_t steps = 0;
    size_t bad = 0;
    do {
        bad += i % BM_GPU_CHASE_SLOT_WORDS != 0 ||
               i / BM_GPU_CHASE_SLOT_WORDS >= slots ||
               seen[i / BM_GPU_CHASE_SLOT_WORDS];
        if (bad != 0) {
            break;
        }
        seen[i / BM_GPU_CHASE_SLOT_WORDS] = 1;
        i = words[i];
        steps++;
    } while (i != 0 && steps <= slots);
    CHECK(bad == 0);
    CHECK(i == 0 && steps == slots);
    free(words);
    free(seen);
}

static void check_build(void)
{
    static const uint64_t slots[] = {2, 3, 8, 10, 13, 64, 100, 1000, 4096,
                                     65537};
    for (size_t i = 0; i < sizeof slots / sizeof slots[0]; i++) {
        check_cycle(BM_GPU_CHASE_RANDOM, slots[i]);
        check_cycle(BM_GPU_CHASE_SEQUENTIAL, slots[i]);
    }

    // One seed gives one chain; another seed gives another.
    uint32_t a[64 * BM_GPU_CHASE_SLOT_WORDS];
    uint32_t b[64 * BM_GPU_CHASE_SLOT_WORDS];
    uint32_t c[64 * BM_GPU_CHASE_SLOT_WORDS];
    memset(a, 0, sizeof a);
    memset(b, 0, sizeof b);
    memset(c, 0, sizeof c);
    CHECK(bm_gpu_chase_build(BM_GPU_CHASE_RANDOM, 1, 64, a) == BM_OK);
    CHECK(bm_gpu_chase_build(BM_GPU_CHASE_RANDOM, 1, 64, b) == BM_OK);
    CHECK(bm_gpu_chase_build(BM_GPU_CHASE_RANDOM, 2, 64, c) == BM_OK);
    CHECK(memcmp(a, b, sizeof a) == 0);
    CHECK(memcmp(a, c, sizeof a) != 0);

    CHECK(bm_gpu_chase_build(BM_GPU_CHASE_RANDOM, 1, 1, a) == BM_ERR_ARG);
    CHECK(bm_gpu_chase_build((bm_gpu_chase_pattern)2, 1, 64, a) == BM_ERR_ARG);
    CHECK(bm_gpu_chase_build(BM_GPU_CHASE_RANDOM, 1, 64, NULL) == BM_ERR_ARG);
}

// A walk of steps loads ends steps slots along the cycle from its start.
static void check_walk(void)
{
    uint32_t words[8 * BM_GPU_CHASE_SLOT_WORDS];
    CHECK(bm_gpu_chase_build(BM_GPU_CHASE_SEQUENTIAL, 1, 8, words) == BM_OK);
    CHECK(bm_gpu_chase_walk(words, 0, 0) == 0);
    CHECK(bm_gpu_chase_walk(words, 0, 3) == 3 * BM_GPU_CHASE_SLOT_WORDS);
    CHECK(bm_gpu_chase_walk(words, 0, 65536) == 0);
    CHECK(bm_gpu_chase_walk(words, 3 * BM_GPU_CHASE_SLOT_WORDS, 7) ==
          2 * BM_GPU_CHASE_SLOT_WORDS);

    uint32_t random[13 * BM_GPU_CHASE_SLOT_WORDS];
    CHECK(bm_gpu_chase_build(BM_GPU_CHASE_RANDOM, 1, 13, random) == BM_OK);
    uint32_t i = 0;
    for (int n = 0; n < 5; n++) {
        i = random[i];
    }
    CHECK(bm_gpu_chase_walk(random, 0, 5) == i);
    CHECK(bm_gpu_chase_walk(random, 0, 13) == 0);
}

// The chain in walk order from slot 0, and how far that walk goes before it
// is back: every slot for one cycle, the first cycle's slots for two, and a
// refusal for a chain whose walk from slot 0 never returns.
static void check_unroll(void)
{
    enum { slots = 13 };
    uint32_t words[slots * BM_GPU_CHASE_SLOT_WORDS];
    uint32_t order[slots];
    uint64_t cycle = 0;
    CHECK(bm_gpu_chase_build(BM_GPU_CHASE_RANDOM, 1, slots, words) == BM_OK);
    CHECK(bm_gpu_chase_unroll(words, slots, order, &cycle) == BM_OK);
    CHECK(cycle == slots);
    for (uint32_t k = 0; k < slots; k++) {
        CHECK(order[k] == bm_gpu_chase_walk(words, 0, k));
    }

    uint32_t two[4 * BM_GPU_CHASE_SLOT_WORDS] = {0};
    two[0] = BM_GPU_CHASE_SLOT_WORDS;
    two[BM_GPU_CHASE_SLOT_WORDS] = 0;
    two[2 * BM_GPU_CHASE_SLOT_WORDS] = 3 * BM_GPU_CHASE_SLOT_WORDS;
    two[3 * BM_GPU_CHASE_SLOT_WORDS] = 2 * BM_GPU_CHASE_SLOT_WORDS;
    CHECK(bm_gpu_chase_unroll(two, 4, order, &cycle) == BM_OK);
    CHECK(cycle == 2 && order[0] == 0 &&
          order[1] == BM_GPU_CHASE_SLOT_WORDS);

    two[BM_GPU_CHASE_SLOT_WORDS] = BM_GPU_CHASE_SLOT_WORDS;
    CHECK(bm_gpu_chase_unroll(two, 4, order, &cycle) == BM_ERR_MISMATCH);
    CHECK(bm_gpu_chase_unroll(NULL, 4, order, &cycle) == BM_ERR_ARG);
    CHECK(bm_gpu_chase_unroll(two, 1, order, &cycle) == BM_ERR_ARG);
}

// A GPU walk done on the host. At the first walk of each pair it records the
// ends the pair already expects, then poisons the host's copy of the chain
// until the second walk is done, so a lookup between the two walks reads
// the poison instead of an index.
typedef struct fake_gpu {
    const uint32_t *words;
    uint64_t word_count;
    uint32_t *order;
    const uint32_t *truth;
    uint64_t cycle;
    const bm_gpu_chase_pair *pair;
    size_t calls;
    uint32_t seen[2];
    uint32_t starts[2];
    uint32_t steps[2];
} fake_gpu;

static bm_status fake_walk(void *ctx, uint32_t start, uint32_t steps,
                           uint64_t *ns, uint32_t *end)
{
    fake_gpu *gpu = ctx;
    size_t call = gpu->calls++ % 2;
    if (call == 0) {
        gpu->seen[0] = gpu->pair->expected[0];
        gpu->seen[1] = gpu->pair->expected[1];
        memset(gpu->order, 0xff, gpu->cycle * sizeof *gpu->order);
    }
    gpu->starts[call] = start;
    gpu->steps[call] = steps;
    if (start >= gpu->word_count) {
        return BM_ERR_RANGE;
    }
    *end = bm_gpu_chase_walk(gpu->words, start, steps);
    *ns = steps;
    if (call == 1) {
        memcpy(gpu->order, gpu->truth, gpu->cycle * sizeof *gpu->order);
    }
    return BM_OK;
}

// A pair knows both ends before its first walk and runs the two walks back to
// back, the second from where the first ended, and the next pair carries on
// from there.
static void check_pair(void)
{
    enum { slots = 1000 };
    static uint32_t words[slots * BM_GPU_CHASE_SLOT_WORDS];
    static uint32_t order[slots];
    static uint32_t truth[slots];
    uint64_t cycle = 0;
    CHECK(bm_gpu_chase_build(BM_GPU_CHASE_RANDOM, 7, slots, words) == BM_OK);
    CHECK(bm_gpu_chase_unroll(words, slots, order, &cycle) == BM_OK);
    memcpy(truth, order, sizeof truth);

    bm_gpu_chase_pair pair = {
        .order = order,
        .cycle = cycle,
        .steps = {640, 2563},
        .walk = fake_walk,
    };
    fake_gpu gpu = {
        .words = words,
        .word_count = slots * BM_GPU_CHASE_SLOT_WORDS,
        .order = order,
        .truth = truth,
        .cycle = cycle,
        .pair = &pair,
    };
    pair.ctx = &gpu;
    uint32_t position = 0;
    for (int n = 0; n < 3; n++) {
        uint64_t ns[2] = {0, 0};
        CHECK(bm_gpu_chase_pair_run(&pair, ns) == BM_OK);
        uint32_t middle = bm_gpu_chase_walk(words, position, 640);
        uint32_t last = bm_gpu_chase_walk(words, middle, 2563);
        CHECK(gpu.seen[0] == middle && gpu.seen[1] == last);
        CHECK(gpu.starts[0] == position && gpu.steps[0] == 640);
        CHECK(gpu.starts[1] == middle && gpu.steps[1] == 2563);
        CHECK(pair.starts[0] == position && pair.starts[1] == middle);
        CHECK(pair.ends[0] == middle && pair.expected[0] == middle);
        CHECK(pair.ends[1] == last && pair.expected[1] == last);
        CHECK(ns[0] == 640 && ns[1] == 2563);
        position = last;
    }
    CHECK(gpu.calls == 6);
    CHECK(bm_gpu_chase_pair_run(NULL, NULL) == BM_ERR_ARG);
    pair.cycle = 0;
    uint64_t ns[2];
    CHECK(bm_gpu_chase_pair_run(&pair, ns) == BM_ERR_ARG);
}

// Walk lengths that stop with the short walk short of the chain and the long
// one wrapped around it, or that let a walk end on its start.
static size_t bad_steps(uint32_t short_steps, uint32_t long_steps,
                        size_t *wrapped, size_t *on_start)
{
    uint64_t sizes[BM_GPU_CHASE_MAX_SIZES];
    size_t count = bm_gpu_chase_sizes(BM_GPU_CHASE_MIN_BYTES,
                                      BM_GPU_CHASE_DEFAULT_MAX_BYTES, sizes,
                                      BM_GPU_CHASE_MAX_SIZES);
    size_t refused = 0;
    *wrapped = 0;
    *on_start = 0;
    for (size_t i = 0; i < count; i++) {
        uint64_t slots = sizes[i] / BM_GPU_CHASE_SLOT_BYTES;
        uint32_t steps[2];
        if (bm_gpu_chase_steps(short_steps, long_steps, slots, steps) !=
            BM_OK) {
            refused++;
            continue;
        }
        *wrapped += steps[0] < slots && steps[1] >= slots;
        *on_start += steps[1] % slots == 0;
    }
    return refused;
}

// Both lengths double until the short walk reaches every slot, while the long
// one stays within BM_GPU_CHASE_MAX_SCALED_STEPS; where it cannot, they are
// halved together until the long walk is shorter than the chain.
static void check_steps(void)
{
    uint32_t steps[2];
    CHECK(bm_gpu_chase_steps(65536, 262139, 8, steps) == BM_OK);
    CHECK(steps[0] == 65536 && steps[1] == 262139);
    CHECK(bm_gpu_chase_steps(65536, 262139, 65536, steps) == BM_OK);
    CHECK(steps[0] == 65536 && steps[1] == 262139);
    CHECK(bm_gpu_chase_steps(65536, 262139, 65537, steps) == BM_OK);
    CHECK(steps[0] == 131072 && steps[1] == 524278);
    CHECK(bm_gpu_chase_steps(65536, 262139, 262144, steps) == BM_OK);
    CHECK(steps[0] == 262144 && steps[1] == 1048556);
    CHECK(bm_gpu_chase_steps(65536, 262139, 262145, steps) == BM_OK);
    CHECK(steps[0] == 65536 && steps[1] == 262139);
    CHECK(bm_gpu_chase_steps(131072, 524288, 262144, steps) == BM_OK);
    CHECK(steps[0] == 262144 && steps[1] == 1048576);
    // 38.1 MiB: the cap stops the doubling with the short walk at 262,144 of
    // 311,744 slots, so both halve until the long walk fits the chain.
    CHECK(bm_gpu_chase_steps(131072, 524288, 311744, steps) == BM_OK);
    CHECK(steps[0] == 65536 && steps[1] == 262144);
    CHECK(bm_gpu_chase_steps(131072, 524288, 8388608, steps) == BM_OK);
    CHECK(steps[0] == 131072 && steps[1] == 524288);

    CHECK(bm_gpu_chase_steps(1, 4000000, 1000, steps) == BM_ERR_RANGE);
    CHECK(bm_gpu_chase_steps(0, 4, 8, steps) == BM_ERR_ARG);
    CHECK(bm_gpu_chase_steps(4, 4, 8, steps) == BM_ERR_ARG);
    CHECK(bm_gpu_chase_steps(4, 8, 1, steps) == BM_ERR_ARG);
    CHECK(bm_gpu_chase_steps(4, 8, 8, NULL) == BM_ERR_ARG);

    size_t wrapped;
    size_t on_start;
    CHECK(bad_steps(BM_GPU_CHASE_SHORT_STEPS, BM_GPU_CHASE_LONG_STEPS,
                    &wrapped, &on_start) == 0);
    CHECK(wrapped == 0 && on_start == 0);
    CHECK(bad_steps(131072, 524288, &wrapped, &on_start) == 0);
    CHECK(wrapped == 0);
    CHECK(bad_steps(32768, 196608, &wrapped, &on_start) == 0);
    CHECK(wrapped == 0);
    // Power-of-two lengths end on their start at every power-of-two size the
    // short walk covers, 1 KiB to 32 MiB.
    CHECK(bad_steps(65536, 262144, &wrapped, &on_start) == 0);
    CHECK(on_start == 16);
}

// At every power-of-two size whose chain the long walk laps, the GPU's end
// index is checked against a walk that ends off its start, so a kernel that
// made no loads, one fewer or one more, or half of them, ends elsewhere.
static void check_end_proof(void)
{
    for (uint64_t size = BM_GPU_CHASE_MIN_BYTES; size <= (32ull << 20);
         size *= 2) {
        uint64_t slots = size / BM_GPU_CHASE_SLOT_BYTES;
        uint32_t *words = calloc(slots * BM_GPU_CHASE_SLOT_WORDS, sizeof *words);
        CHECK(words != NULL);
        if (words == NULL) {
            return;
        }
        uint32_t steps[2];
        CHECK(bm_gpu_chase_steps(BM_GPU_CHASE_SHORT_STEPS,
                                 BM_GPU_CHASE_LONG_STEPS, slots, steps) == BM_OK);
        CHECK(steps[1] > slots);
        CHECK(bm_gpu_chase_build(BM_GPU_CHASE_RANDOM, 1, slots, words) == BM_OK);
        uint32_t end = bm_gpu_chase_walk(words, 0, steps[1]);
        CHECK(end != 0);
        CHECK(bm_gpu_chase_walk(words, 0, steps[1] - 1) != end);
        CHECK(bm_gpu_chase_walk(words, 0, steps[1] + 1) != end);
        CHECK(bm_gpu_chase_walk(words, 0, steps[1] / 2) != end);
        CHECK(bm_gpu_chase_walk(words, 0, 4 * steps[0]) == 0);
        free(words);
    }
}

static size_t index_of(const uint64_t *sizes, size_t count, uint64_t size)
{
    for (size_t i = 0; i < count; i++) {
        if (sizes[i] == size) {
            return i;
        }
    }
    return count;
}

// A curve shaped like the M4 Pro's: an L1 to 215 KiB, a climb of two sizes,
// an L2 to 6.73 MiB, one size between, then memory, which rises once more at
// 38 MiB, too little for a step.
static void fill_curve(const uint64_t *sizes, size_t count, double *latency)
{
    for (size_t i = 0; i < count; i++) {
        double wobble = (i % 3 == 0) ? 1.03 : (i % 3 == 1) ? 0.98 : 1.0;
        if (sizes[i] <= 220416) {
            latency[i] = 43.0 * wobble;
        } else if (sizes[i] <= 311680) {
            latency[i] = 70.0;
        } else if (sizes[i] < (7ull << 20)) {
            latency[i] = 93.0 * wobble;
        } else if (sizes[i] < (9ull << 20)) {
            latency[i] = 210.0;
        } else if (sizes[i] < (36ull << 20)) {
            latency[i] = 300.0;
        } else {
            latency[i] = 340.0;
        }
    }
}

static void check_levels(void)
{
    uint64_t sizes[BM_GPU_CHASE_MAX_SIZES];
    size_t count = bm_gpu_chase_sizes(BM_GPU_CHASE_MIN_BYTES,
                                      BM_GPU_CHASE_DEFAULT_MAX_BYTES, sizes,
                                      BM_GPU_CHASE_MAX_SIZES);
    double latency[BM_GPU_CHASE_MAX_SIZES];
    double mhz[BM_GPU_CHASE_MAX_SIZES];
    int level_of[BM_GPU_CHASE_MAX_SIZES];
    fill_curve(sizes, count, latency);
    for (size_t i = 0; i < count; i++) {
        mhz[i] = 1578.0;
    }
    size_t at256k = index_of(sizes, count, 262144);
    size_t at362k = index_of(sizes, count, 370688);
    size_t at8m = index_of(sizes, count, 8ull << 20);
    CHECK(at256k < count && at8m + 1 < count);

    bm_gpu_cache_levels levels;
    CHECK(bm_gpu_cache_find_levels(sizes, latency, mhz, count, &levels,
                                   level_of) == BM_OK);
    CHECK(levels.count == 3 && levels.curve.tail == BM_CACHE_TAIL_LEVEL);
    CHECK(levels.clocked == count && levels.curve.clock_refused == 0);
    static const char *const names[] = {"l1", "l2", "dram"};
    for (size_t l = 0; l < 3; l++) {
        CHECK(strcmp(levels.levels[l].name, names[l]) == 0);
        CHECK(bm_gpu_cache_level_named(&levels, names[l]) == &levels.levels[l]);
    }
    CHECK(bm_gpu_cache_level_named(&levels, "slc") == NULL);
    CHECK(bm_gpu_cache_level_named(&levels, "last") == NULL);
    const bm_cache_level *l1 = &levels.levels[0];
    const bm_cache_level *l2 = &levels.levels[1];
    const bm_cache_level *dram = &levels.levels[2];
    CHECK(l1->plateau_ns == 43.0 && l1->first_bytes == 1024);
    CHECK(l1->step_bytes == 220416 && l1->last_bytes == 220416);
    CHECK(level_of[at256k] == -1 && level_of[at256k + 1] == -1);
    CHECK(l2->first_bytes == 370688 && level_of[at362k] == 1);
    CHECK(l2->plateau_ns == 93.0);
    CHECK(l2->step_bytes == sizes[at8m - 1]);
    CHECK(level_of[at8m] == -1);
    CHECK(dram->first_bytes == sizes[at8m + 1] && dram->plateau_ns == 340.0);
    CHECK(dram->step_bytes == 0 && dram->last_bytes == 1ull << 30);
    CHECK(level_of[0] == 0 && level_of[count - 1] == 2);

    // Without a clock the steps are read in nanoseconds alone, and these
    // hold there too.
    CHECK(bm_gpu_cache_find_levels(sizes, latency, NULL, count, &levels,
                                   NULL) == BM_OK);
    CHECK(levels.count == 3 && levels.clocked == 0);

    // A sweep cut short ends in a level that may be a cache: last, not dram.
    size_t short_count = bm_gpu_chase_sizes(BM_GPU_CHASE_MIN_BYTES,
                                            64ull << 20, sizes,
                                            BM_GPU_CHASE_MAX_SIZES);
    fill_curve(sizes, short_count, latency);
    CHECK(bm_gpu_cache_find_levels(sizes, latency, mhz, short_count, &levels,
                                   NULL) == BM_OK);
    CHECK(levels.count == 3 && strcmp(levels.levels[2].name, "last") == 0);
    CHECK(bm_gpu_cache_level_named(&levels, "dram") == NULL);

    // The latency doubles in nanoseconds where the GPU's clock halves, so in
    // cycles it is flat: no step, unless a size in the step has no clock.
    count = bm_gpu_chase_sizes(BM_GPU_CHASE_MIN_BYTES,
                               BM_GPU_CHASE_DEFAULT_MAX_BYTES, sizes,
                               BM_GPU_CHASE_MAX_SIZES);
    size_t at1m = index_of(sizes, count, 1ull << 20);
    CHECK(at1m < count);
    for (size_t i = 0; i < count; i++) {
        latency[i] = i < at1m ? 40.0 : 80.0;
        mhz[i] = i < at1m ? 1578.0 : 789.0;
    }
    CHECK(bm_gpu_cache_find_levels(sizes, latency, mhz, count, &levels,
                                   level_of) == BM_OK);
    CHECK(levels.count == 1 && strcmp(levels.levels[0].name, "l1") == 0);
    CHECK(levels.curve.clock_refused > 0 && level_of[count - 1] == 0);
    mhz[at1m + 1] = 0.0;
    CHECK(bm_gpu_cache_find_levels(sizes, latency, mhz, count, &levels,
                                   NULL) == BM_OK);
    CHECK(levels.count == 2 && levels.clocked == count - 1);
    CHECK(levels.levels[0].step_bytes == sizes[at1m - 1]);
    CHECK(bm_gpu_cache_find_levels(sizes, latency, NULL, count, &levels,
                                   NULL) == BM_OK);
    CHECK(levels.count == 2 && levels.curve.clock_refused == 0);

    // One size opens no level.
    level_of[0] = 7;
    CHECK(bm_gpu_cache_find_levels(sizes, latency, mhz, 1, &levels,
                                   level_of) == BM_OK);
    CHECK(levels.count == 0 && levels.curve.tail == BM_CACHE_TAIL_CLIMBING);
    CHECK(level_of[0] == -1);

    latency[3] = NAN;
    CHECK(bm_gpu_cache_find_levels(sizes, latency, NULL, count, &levels,
                                   NULL) == BM_ERR_RANGE);
    latency[3] = 40.0;
    mhz[3] = -1.0;
    CHECK(bm_gpu_cache_find_levels(sizes, latency, mhz, count, &levels,
                                   NULL) == BM_ERR_RANGE);
    uint64_t held = sizes[5];
    sizes[5] = sizes[4];
    CHECK(bm_gpu_cache_find_levels(sizes, latency, NULL, count, &levels,
                                   NULL) == BM_ERR_RANGE);
    sizes[5] = held;
    CHECK(bm_gpu_cache_find_levels(sizes, latency, NULL, 0, &levels, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_gpu_cache_find_levels(NULL, latency, NULL, count, &levels,
                                   NULL) == BM_ERR_ARG);
}

// Bad options are refused before anything runs, so this needs no GPU.
static void check_options(void)
{
    static bm_result results[BM_GPU_CHASE_MAX_SIZES];
    size_t count = 99;
    bm_gpu_chase_options options = bm_gpu_chase_options_default();
    CHECK(options.pattern == BM_GPU_CHASE_RANDOM);
    CHECK(options.warmup_ms == 200);
    CHECK(options.short_steps == 1u << 16 &&
          options.long_steps == (1u << 18) - 5);
    CHECK(options.min_bytes == 1024 && options.max_bytes == 1ull << 30);

    options.samples = BM_GPU_CHASE_MIN_SAMPLES - 1;
    CHECK(bm_gpu_chase_measure(&options, results, &count, NULL, NULL, 0) ==
          BM_ERR_ARG);
    options = bm_gpu_chase_options_default();
    options.long_steps = options.short_steps;
    CHECK(bm_gpu_chase_measure(&options, results, &count, NULL, NULL, 0) ==
          BM_ERR_ARG);
    options = bm_gpu_chase_options_default();
    options.pattern = (bm_gpu_chase_pattern)2;
    CHECK(bm_gpu_chase_measure(&options, results, &count, NULL, NULL, 0) ==
          BM_ERR_ARG);
    options = bm_gpu_chase_options_default();
    options.min_bytes = 5000;
    options.max_bytes = 5100;
    CHECK(bm_gpu_chase_measure(&options, results, &count, NULL, NULL, 0) ==
          BM_ERR_ARG);
    CHECK(bm_gpu_chase_measure(NULL, results, &count, NULL, NULL, 0) ==
          BM_ERR_ARG);
    char message[256];
    options = bm_gpu_chase_options_default();
    options.min_bytes = 1024;
    options.max_bytes = 1024;
    options.warmup_ms = 0;
    options.short_steps = 1;
    options.long_steps = 4000000;
    CHECK(bm_gpu_chase_measure(&options, results, &count, NULL, message,
                               sizeof message) == BM_ERR_ARG);
    CHECK(strstr(message, "size 1024:") == message);
}

static const char *param(const bm_result *result, const char *key)
{
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            return result->params[i].value;
        }
    }
    return NULL;
}

static double param_double(const bm_result *result, const char *key)
{
    const char *value = param(result, key);
    CHECK(value != NULL);
    return value != NULL ? strtod(value, NULL) : NAN;
}

// The kernel file the tests ship is the source the library compiles.
static void check_source(void)
{
    FILE *file = fopen(BM_KERNEL_PATH, "rb");
    CHECK(file != NULL);
    if (file == NULL) {
        return;
    }
    char text[4096];
    size_t length = fread(text, 1, sizeof text - 1, file);
    fclose(file);
    text[length] = '\0';
    CHECK(strcmp(text, bm_gpu_chase_kernel_source()) == 0);
}

// Reads both walks' durations and lengths back from the details a result
// carries, through the same writer the results document uses.
typedef struct series {
    uint32_t steps[2];
    int64_t values[2][64];
    size_t count[2];
} series;

static int read_details(const bm_result *result, series *out)
{
    const bm_attachment *details = NULL;
    for (size_t a = 0; a < result->attachment_count; a++) {
        if (strcmp(result->attachments[a].key, "details") == 0) {
            details = &result->attachments[a];
        }
    }
    if (details == NULL) {
        return 0;
    }
    char *text = NULL;
    size_t length = 0;
    FILE *stream = open_memstream(&text, &length);
    if (stream == NULL) {
        return 0;
    }
    bm_status status = details->write(stream, details->ctx, 2, 0);
    fclose(stream);
    const char *p = status == BM_OK ? strstr(text, "\"gpu_ns\"") : NULL;
    int ok = p != NULL;
    for (size_t s = 0; ok && s < 2; s++) {
        p = strchr(p + (s == 0 ? 8 : 0), '"');
        ok = p != NULL;
        if (ok) {
            out->steps[s] = (uint32_t)strtoul(p + 1, NULL, 10);
            p = strchr(p, '[');
            ok = p != NULL;
        }
        out->count[s] = 0;
        while (ok) {
            p += 1 + strspn(p + 1, " \n,");
            if (*p == ']' || out->count[s] == 64) {
                break;
            }
            char *end = NULL;
            out->values[s][out->count[s]++] = strtoll(p, &end, 10);
            ok = end != p;
            p = end - 1;
        }
        ok = ok && *p == ']';
    }
    free(text);
    return ok;
}

static double series_median(const int64_t *values, size_t count)
{
    bm_samples samples = {NULL, 0, 0};
    for (size_t i = 0; i < count; i++) {
        bm_samples_push(&samples, (uint64_t)values[i]);
    }
    bm_summary summary;
    double median = bm_summary_compute(&samples, &summary) == BM_OK
                        ? summary.median
                        : NAN;
    bm_samples_free(&samples);
    return median;
}

static int close_to(double a, double b)
{
    return fabs(a - b) <= 1e-9 * fmax(fabs(a), fabs(b)) + 1e-6;
}

// Runs one size and checks what proves the walk ran and what the result
// reports about it: the GPU's end index is the host's, every attempt passed,
// every timed region is above 0, and the slope, the intercept, the samples,
// the tick count and the warmup agree with the durations in the details.
// Without the warmup the walks' count is known, so the end index must also
// be where one walk through all of them from slot 0 ends.
static double chase_at(uint64_t size, uint32_t warmup_ms)
{
    static bm_result results[BM_GPU_CHASE_MAX_SIZES];
    bm_gpu_chase_options options = bm_gpu_chase_options_default();
    options.min_bytes = size;
    options.max_bytes = size;
    options.samples = BM_GPU_CHASE_MIN_SAMPLES;
    options.warmup_ms = warmup_ms;
    size_t count = 0;
    bm_gpu_cache_levels levels;
    char message[512];
    bm_status status = bm_gpu_chase_measure(&options, results, &count, &levels,
                                            message, sizeof message);
    CHECK(status == BM_OK);
    if (status != BM_OK) {
        fprintf(stderr, "chase: %s: %s\n", message, bm_status_str(status));
        return NAN;
    }
    CHECK(count == 1);
    const bm_result *result = &results[0];
    // One size opens no level, and the level rule is given the GPU's clock
    // whenever the size's clocks read one.
    CHECK(levels.count == 0 && param(result, "level") != NULL &&
          strcmp(param(result, "level"), "transition") == 0);
    const bm_clock_snapshot *clocks = NULL;
    for (size_t a = 0; a < result->attachment_count; a++) {
        if (strcmp(result->attachments[a].key, "clocks") == 0) {
            clocks = result->attachments[a].ctx;
        }
    }
    CHECK(levels.clocked ==
          (clocks != NULL && clocks->has_gpu_mhz_mean &&
           clocks->gpu_mhz_mean > 0.0));
    char name[64];
    snprintf(name, sizeof name, "gpu.chase.random.%" PRIu64, size);
    CHECK(strcmp(result->name, name) == 0);
    CHECK(result->samples.count == BM_GPU_CHASE_MIN_SAMPLES);
    CHECK(param(result, "warmup") != NULL &&
          strcmp(param(result, "warmup"), "1") == 0);
    CHECK(param(result, "end_index") != NULL &&
          param(result, "expected_end_index") != NULL &&
          strcmp(param(result, "end_index"),
                 param(result, "expected_end_index")) == 0);
    CHECK(param(result, "errors") != NULL &&
          strcmp(param(result, "errors"), "0") == 0);
    CHECK(param_double(result, "min_region_ticks") >= 1000.0);
    for (size_t i = 0; i < result->samples.count; i++) {
        CHECK(result->samples.values[i] != 0);
    }
    CHECK(result->attachment_count == 3);
    CHECK(strcmp(result->attachments[0].key, "timer") == 0);
    CHECK(strcmp(result->attachments[1].key, "clocks") == 0);
    CHECK(strcmp(result->attachments[2].key, "details") == 0);
    double settle = param_double(result, "settle_ns");
    CHECK(warmup_ms == 0 ? settle == 0.0 : settle >= warmup_ms * 1e6);

    uint64_t slots = size / BM_GPU_CHASE_SLOT_BYTES;
    uint32_t steps[2];
    CHECK(bm_gpu_chase_steps(options.short_steps, options.long_steps, slots,
                             steps) == BM_OK);
    char text[32];
    snprintf(text, sizeof text, "%" PRIu32 ",%" PRIu32, steps[0], steps[1]);
    CHECK(param(result, "steps") != NULL &&
          strcmp(param(result, "steps"), text) == 0);

    double latency = param_double(result, "latency_ns");
    double fixed = param_double(result, "fixed_ns");
    series durations;
    int read = read_details(result, &durations);
    CHECK(read);
    if (read) {
        CHECK(durations.steps[0] == steps[0] && durations.steps[1] == steps[1]);
        CHECK(durations.count[0] == BM_GPU_CHASE_MIN_SAMPLES &&
              durations.count[1] == BM_GPU_CHASE_MIN_SAMPLES);
        int64_t shortest = durations.values[0][0];
        for (size_t i = 0; i < durations.count[1]; i++) {
            CHECK((int64_t)result->samples.values[i] == durations.values[1][i]);
            for (size_t s = 0; s < 2; s++) {
                if (durations.values[s][i] < shortest) {
                    shortest = durations.values[s][i];
                }
            }
        }
        double short_median = series_median(durations.values[0],
                                            durations.count[0]);
        double long_median = series_median(durations.values[1],
                                           durations.count[1]);
        CHECK(close_to(latency, (long_median - short_median) /
                                    (double)(steps[1] - steps[0])));
        CHECK(close_to(fixed, short_median - latency * (double)steps[0]));
        CHECK(close_to(param_double(result, "min_region_ticks"),
                       (double)shortest / bm_clock_tick_ns(BM_CLOCK_ABSOLUTE)));
    }

    if (warmup_ms == 0) {
        uint32_t *words = calloc(slots * BM_GPU_CHASE_SLOT_WORDS, sizeof *words);
        CHECK(words != NULL);
        if (words != NULL &&
            bm_gpu_chase_build(BM_GPU_CHASE_RANDOM, options.seed, slots,
                               words) == BM_OK) {
            uint64_t walks = BM_GPU_CHASE_MIN_SAMPLES + 1;
            uint32_t end = 0;
            for (uint64_t w = 0; w < walks; w++) {
                end = bm_gpu_chase_walk(words, end, steps[0]);
                end = bm_gpu_chase_walk(words, end, steps[1]);
            }
            snprintf(text, sizeof text, "%" PRIu32, end);
            CHECK(param(result, "end_index") != NULL &&
                  strcmp(param(result, "end_index"), text) == 0);
        }
        free(words);
    }
    printf("size=%" PRIu64 " warmup_ms=%" PRIu32
           " latency_ns=%.2f fixed_ns=%.1f end_index=%s\n",
           size, warmup_ms, latency, fixed, param(result, "end_index"));
    bm_result_free(&results[0]);
    return latency;
}

// A largest size past the recommended working set is refused before anything
// runs, and the message names that limit.
static void check_working_set(void)
{
    static bm_result results[BM_GPU_CHASE_MAX_SIZES];
    bm_device_info info;
    CHECK(bm_device_info_read(&info) == BM_OK);
    CHECK(info.gpu_working_set_bytes > 0);
    bm_gpu_chase_options options = bm_gpu_chase_options_default();
    options.max_bytes = (uint64_t)info.gpu_working_set_bytes + 1;
    size_t count = 99;
    char message[512] = "";
    CHECK(bm_gpu_chase_measure(&options, results, &count, NULL, message,
                               sizeof message) == BM_ERR_RANGE);
    CHECK(count == 0);
    CHECK(strstr(message, "recommended working set") != NULL);
}

static double pair_latency(uint64_t size, uint32_t short_steps,
                           uint32_t long_steps)
{
    static bm_result results[BM_GPU_CHASE_MAX_SIZES];
    bm_gpu_chase_options options = bm_gpu_chase_options_default();
    options.min_bytes = size;
    options.max_bytes = size;
    options.short_steps = short_steps;
    options.long_steps = long_steps;
    size_t count = 0;
    char message[512];
    bm_status status = bm_gpu_chase_measure(&options, results, &count, NULL,
                                            message, sizeof message);
    CHECK(status == BM_OK && count == 1);
    if (status != BM_OK || count != 1) {
        fprintf(stderr, "chase: %s: %s\n", message, bm_status_str(status));
        return NAN;
    }
    double latency = param_double(&results[0], "latency_ns");
    bm_result_free(&results[0]);
    return latency;
}

// At 128 MiB two pairs of walk lengths give the same latency within 5%. A
// burst of another process's GPU work can move one run, so the pairs get
// three tries.
static void check_pairs_agree(void)
{
    const uint64_t size = 128ull << 20;
    double gap = NAN;
    for (int tries = 0; tries < 3 && !(fabs(gap) <= 0.05); tries++) {
        double base = pair_latency(size, BM_GPU_CHASE_SHORT_STEPS,
                                   BM_GPU_CHASE_LONG_STEPS);
        double other = pair_latency(size, 1u << 17, 1u << 19);
        gap = other / base - 1.0;
        printf("size=%" PRIu64 " steps=%u,%u latency_ns=%.2f steps=%u,%u "
               "latency_ns=%.2f gap=%+.2f%%\n",
               size, BM_GPU_CHASE_SHORT_STEPS, BM_GPU_CHASE_LONG_STEPS, base,
               1u << 17, 1u << 19, other, gap * 100.0);
    }
    CHECK(fabs(gap) <= 0.05);
}

static void check_hw(void)
{
    check_working_set();
    double small = chase_at(4096, 0);
    double large = chase_at(256ull << 20, 200);
    CHECK(large > small);
    check_pairs_agree();
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        check_hw();
    } else {
        check_source();
        check_slope();
        check_sizes();
        check_build();
        check_walk();
        check_unroll();
        check_pair();
        check_steps();
        check_end_proof();
        check_levels();
        check_options();
    }
    if (failures != 0) {
        fprintf(stderr, "%d checks failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
