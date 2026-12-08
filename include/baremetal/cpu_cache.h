// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CPU_CACHE_H
#define BAREMETAL_CPU_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// A pointer chase: a buffer cut into slots of one cache line each, every slot
// holding the address of the next, walked with one dependent load at a time.
// Each load waits for the one before it, so the time per load is the latency
// of whichever level of the memory hierarchy holds the buffer. Sweeping the
// buffer's size finds the levels: the latency steps up where the buffer
// outgrows one.

// One slot: the 128-byte line of the M4 Pro this was written on
// (hw.cachelinesize). The next pointer sits at the start of the slot and the
// rest of it is never read, so every load touches a line of its own.
#define BM_CHASE_SLOT_BYTES 128u

// The page a page-local chain stays inside: the 16 KiB page of macOS on Apple
// Silicon (hw.pagesize).
#define BM_CHASE_PAGE_BYTES 16384u

// The smallest and the default largest buffer of a sweep, and the sizes per
// doubling between them.
#define BM_CHASE_MIN_BYTES 4096u
#define BM_CHASE_DEFAULT_MAX_BYTES (1ull << 30)
#define BM_CHASE_POINTS_PER_OCTAVE 4u

// The order a chain visits its slots.
typedef enum bm_chase_pattern {
    // One cycle through every slot in a random order, from Sattolo's
    // algorithm: no prefetcher can guess the next line, so each load pays the
    // full latency, translation misses included.
    BM_CHASE_RANDOM = 0,
    // Slot 0, 1, 2 and so on, then back to 0. A prefetcher sees the stride and
    // fetches ahead, so this is the latency a prefetcher hides.
    BM_CHASE_SEQUENTIAL = 1,
    // The pages in order, the slots of each page in a random order. Each page
    // costs one translation, and its lines arrive no faster than a random
    // chain's, so the gap between this and a random chain at a size past every
    // translation cache is what the translation misses cost.
    BM_CHASE_PAGE_LOCAL = 2,
} bm_chase_pattern;

#define BM_CHASE_PATTERN_COUNT 3

// "random", "sequential" or "page-local", or null.
const char *bm_chase_pattern_name(bm_chase_pattern pattern);

// The buffer sizes of a sweep from min_bytes to max_bytes: min_bytes times
// 2^(k / BM_CHASE_POINTS_PER_OCTAVE) for k = 0, 1, 2 and so on, each rounded to
// the nearest whole slot, while the size does not exceed max_bytes. So 4096 to
// 1 GiB is 73 sizes, every power of two among them exact. Writes at most
// capacity sizes to sizes, which may be null when capacity is 0, and returns
// how many the range holds, or 0 when min_bytes is below one slot or above
// max_bytes.
size_t bm_chase_sizes(uint64_t min_bytes, uint64_t max_bytes, uint64_t *sizes,
                      size_t capacity);

// Links the first bytes of buffer into one chain that visits every slot once
// and comes back to slot 0, in the order pattern names. A random chain, and the
// order inside each page of a page-local one, come from a generator seeded
// with seed, so one seed always builds the same chain. bytes is a whole number
// of slots; a page-local chain's last page may be a partial one.
//
// Returns BM_OK, or BM_ERR_ARG for a null buffer, a size that is not a
// positive whole number of slots, or a pattern that is not one of
// bm_chase_pattern.
bm_status bm_chase_build(void *buffer, size_t bytes, bm_chase_pattern pattern,
                         uint64_t seed);

// Follows the chain in buffer from slot 0 until it comes back to slot 0 and
// returns how many slots it visited: the slot count for a whole chain, fewer
// for a cycle that misses slots. Returns 0 when a pointer leaves the buffer or
// does not point at the start of a slot, or when the walk takes more steps than
// the buffer has slots without coming back, as it does when slot 0 leads into
// a cycle that does not hold it.
uint64_t bm_chase_cycle_length(const void *buffer, size_t bytes);

// The most levels bm_cache_level_detect reports.
#define BM_CACHE_MAX_LEVELS 8

// One level the latency curve shows: a run of sizes whose latencies sit
// together, ended by a step to the next level.
typedef struct bm_cache_level {
    // A label by position, not a fact the chase can see: the first level is
    // "l1" and, when there are two or more and the curve ends inside the last,
    // that one is "dram" if the curve's largest size, valid or not, is at
    // least BM_CHASE_DEFAULT_MAX_BYTES, because a sweep starts in the first
    // cache and that size is 64 times the largest cache sysctl reports, and
    // "last" if it is smaller, because a sweep cut short can end inside a
    // cache. The levels between are "l2", "slc", then "level4" and on. A
    // curve that ends climbing has neither "dram" nor "last".
    char name[16];
    // The level's latency in nanoseconds, a median that leaves out sizes far
    // from the rest: see bm_cache_level_detect.
    double plateau_ns;
    // The largest size before the step out of this level, the level's
    // capacity as the chase saw it, or 0 for a level the curve ends inside.
    uint64_t step_bytes;
    // The first and last size of the level, which leaves out the sizes still
    // climbing from the level before, and the last size its plateau kept.
    uint64_t first_bytes;
    uint64_t last_bytes;
    uint64_t plateau_last_bytes;
    // How close the opening came to the band: the largest of the three
    // ratios that opened the level, each taken as at least 1 either way, so
    // between 1 and BM_CACHE_SETTLE_RATIO.
    double open_ratio;
} bm_cache_level;

// The ratio a size's latency must exceed over the current plateau to count
// as a step, and the sizes in a row, the size itself included, that must all
// exceed it; the most the latency may differ, up or down, across the sizes
// that open a level, and how many sizes that takes.
#define BM_CACHE_STEP_RATIO 1.5
#define BM_CACHE_PERSIST 3
#define BM_CACHE_SETTLE_RATIO 1.2
#define BM_CACHE_SETTLE_SIZES 4

// How a curve ends: inside its last level, or in sizes after the last step
// that never opened a level, as a sweep cut short on a climb does.
typedef enum bm_cache_tail {
    BM_CACHE_TAIL_LEVEL = 0,
    BM_CACHE_TAIL_CLIMBING = 1,
} bm_cache_tail;

// "level" or "climbing", or null.
const char *bm_cache_tail_name(bm_cache_tail tail);

// What the level rule saw besides the levels.
typedef struct bm_cache_curve {
    bm_cache_tail tail;
    // Steps that held in nanoseconds and were also checked in cycles, and
    // how many of those the cycles refused.
    size_t clocked_steps;
    size_t clock_refused;
} bm_cache_curve;

// Finds the levels in a latency curve of count sizes, smallest first. Each
// size has latency_ns, the median latency of one load in nanoseconds, and,
// when ghz is not null, ghz, the mean clock in GHz of the core that ran it,
// or 0 where that is not known. A size whose valid entry is false is left out
// as if the curve did not hold it; valid may be null, which counts every size.
//
// Below, the n valid sizes are numbered 0 to n - 1, L[i] is size i's latency
// in nanoseconds and C[i] = L[i] * ghz[i] its latency in core cycles, unknown
// where ghz is null or ghz[i] is 0. S is BM_CACHE_SETTLE_RATIO (1.2), R is
// BM_CACHE_STEP_RATIO (1.5), W is BM_CACHE_SETTLE_SIZES (4) and Q is
// BM_CACHE_PERSIST (3). The median of an even count is the mean of its two
// middle values.
//
// One pass over i = 0, 1, ... n - 1 in order, in one of two states.
//
// No level open: size i opens a level when i + W - 1 <= n - 1 and, for each k
// from i + 1 to i + W - 1, L[k] / L[i] lies between 1 / S and S, both bounds
// included. Each of those sizes is compared with size i, never with its
// neighbour. The level's open_ratio is the largest of those three ratios,
// each taken as at least 1 either way. Otherwise size i belongs to no level,
// a transition. So none of the last W - 1 sizes of a curve opens a level.
//
// A level open since size f, looking at size i > f: P is the median of L[f]
// to L[i - 1], so it never holds size i. Size i is a step when
// i + Q - 1 <= n - 1 and each of L[i] to L[i + Q - 1] exceeds R * P, strictly.
// When C is known at every size from f to i + Q - 1, the step must also hold
// in cycles: each of C[i] to C[i + Q - 1] must exceed R times the median of
// C[f] to C[i - 1], strictly; if it does not, the step is refused, counted in
// clock_refused, and the pass goes on to size i + 1 with the level still
// open. A step closes the level: size i - 1 is its last_bytes and its
// step_bytes. Size i then goes through the no-level-open state as the next
// size to look at. After BM_CACHE_MAX_LEVELS - 1 levels have closed, no size
// is a step.
//
// At the end: a level still open is the last level, with step_bytes 0 and
// last size n - 1; the tail is BM_CACHE_TAIL_LEVEL. Otherwise the curve ends
// climbing: the last level found has a step, the sizes after it are a
// transition, and no level is named "dram" or "last". A curve in which no
// level opens also ends climbing.
//
// Every level's plateau_ns, from its first size f to its last size e: M is the
// median of L[f] to L[e]; the sizes k from f to e with L[k] <= S * M and
// L[k] * S >= M are its plateau sizes, plateau_ns is their median, and the
// last of them is its plateau_last_bytes. When no size qualifies, which an
// even count with two far-apart middle values allows, plateau_ns is M and
// plateau_last_bytes the level's last size.
//
// Why these counts. One or two sizes whose samples another process preempted
// can sit far above their neighbours. On the M4 Pro this was written on,
// under a load average near 7, two adjacent sizes inside the P cores' L2 read
// 1.6 and 2.3 times its plateau and the sizes after them fell back, so a step
// takes three. The climb from L2 to memory there has no plateau, yet in P
// sweeps it held two or three sizes within 1.2 times of each other, or a pair
// far above the sizes on both sides of it; when three sizes, or a size and
// the ones below it, could open a level, the level count and the third
// level's latency changed from one sweep to the next. Opening one takes four
// sizes, an octave on the default grid, within the ratio both ways of the
// first. Every level these sweeps found is wider: L1 and L2 span four or more
// octaves and memory four. The cost is that a level narrower than four sizes
// is not found, and a step in the last two sizes of a curve is not seen.
//
// The band sits at the edge of the data. Over the 69 curves recorded on that
// machine, the largest open_ratio a level opened with is 1.1999, at the start
// of a P L2, and the nearest four sizes that missed it read 1.2029, at 4 MiB
// in an E sweep: where an L2 opens can move by a size from one sweep to the
// next, and on E an extra level between L2 and memory comes and goes with it.
//
// Why the plateau leaves sizes out: a level's sizes can include the end of
// the climb into it and the start of the climb out of it. The three sizes a
// step needs let the climb out of a P core's L2 join it, a third of its sizes
// at up to 1.5 times its latency, so a median over every size moved with how
// far that went. An E core's L2 opens on the last sizes of the climb from L1,
// at 0.85 times its latency, and preempted sizes inside it read as low as 0.5
// times. Both ends and the outliers lie past S of the level's median, which
// the level's flat middle sets, so cutting there keeps the flat part whichever
// end climbs. Over 15 P and 10 E sweeps recorded on that machine, the L2
// plateaus span 2.7% and 1.3% of their median this way, against 7.6% and
// 3.4% for the median of every size and 2.7% and 13.3% for the median of the
// sizes up to the first past S times the level's first. The step test keeps
// the median of every size so far, which rises with a level's climb.
//
// Why cycles, and only as a second test: a core's clock can change inside a
// sweep. In one E sweep the cluster ran at its top state, 2592 MHz, from 8 to
// 32 KiB and read 1.2 ns, then at its lowest, 1020 MHz, from 38 to 64 KiB and
// read 2.95 ns: a step of 2.4 times in nanoseconds with no cache edge, and
// about 3 cycles throughout. The latency of memory, though, is set in
// nanoseconds, so a clock change at memory sizes is a step in cycles with no
// cache edge either. A step must hold in both.
//
// Writes up to BM_CACHE_MAX_LEVELS levels and their count, 0 when no size is
// valid, and, when curve is not null, the tail and step counts. Returns BM_OK,
// BM_ERR_ARG for a null pointer other than ghz, valid and curve or a count of
// 0, or BM_ERR_RANGE when the sizes are not strictly increasing, a valid
// size's latency is not above 0, or its ghz is negative or not finite.
bm_status bm_cache_level_detect(const uint64_t *sizes, const double *latency_ns,
                                const double *ghz, const bool *valid,
                                size_t count,
                                bm_cache_level levels[BM_CACHE_MAX_LEVELS],
                                size_t *level_count, bm_cache_curve *curve);

#ifdef __cplusplus
}
#endif

#endif
