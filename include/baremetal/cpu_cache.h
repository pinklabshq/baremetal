// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CPU_CACHE_H
#define BAREMETAL_CPU_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <baremetal/clocks.h>
#include <baremetal/results.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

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

// Dependent loads one sample times, and samples per size.
#define BM_CHASE_LOADS (1u << 20)
#define BM_CHASE_SAMPLES 21u

// How long the sweep's thread spins before the first size, so its core has
// left its idle clock by the time anything is timed.
#define BM_CHASE_SPIN_NS 200000000u

// Before each size, not during it, a sweep reads its core's clock from the
// time BM_CHASE_WARM_ADDS dependent adds take, one cycle each, in one loop of
// assembly that keeps the chain in a register at any optimization level. A P
// sweep then keeps spinning until that reads at least BM_CHASE_WARM_SHARE of
// the fastest state in the frequency tables, for at most
// BM_CHASE_WARM_FIRST_NS before the first size and BM_CHASE_WARM_NS before
// each later one. On the M4 Pro this was written on, the fixed spin alone left
// one P sweep in five at 3.2 to 3.9 GHz over its first twelve sizes, and its
// L1 read 0.78 ns instead of 0.66. A reading below the lowest state of the
// core's cluster is not a clock: the thread lost the core during the chain, as
// a background E thread there did at one to twelve sizes a sweep, down to
// 0.35 GHz against a lowest state of 1.02. Such a reading is taken again, up
// to BM_CHASE_WARM_RETAKES times, and is unknown when every one reads low. A
// clock change between the reading and the size's samples is not seen: with
// a second P core busy, the P cluster there ran near 4.0 GHz while readings
// alternated between 4.0 and 4.4 from size to size.
#define BM_CHASE_WARM_ADDS (1u << 20)
#define BM_CHASE_WARM_SHARE 0.97
#define BM_CHASE_WARM_FIRST_NS 1000000000ull
#define BM_CHASE_WARM_NS 100000000ull
#define BM_CHASE_WARM_RETAKES 3u

// The fewest samples a size takes: the drift rule compares fifths of them.
#define BM_CHASE_MIN_SAMPLES 5u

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

// The cores a sweep asks for. macOS places threads by quality of service and
// lets nothing pin one to a core, so the request steers and a clocks snapshot
// around the sweep says where the work ran: see bm_chase_sweep.
typedef enum bm_chase_core {
    // A thread of QOS_CLASS_USER_INTERACTIVE, which the scheduler puts on a
    // performance core.
    BM_CHASE_CORE_P = 0,
    // A thread of QOS_CLASS_BACKGROUND in a process marked darwin background
    // (setpriority PRIO_DARWIN_PROCESS, as `taskpolicy -b` does) for the
    // length of the sweep. On the M4 Pro this was written on, a background
    // thread in a process started at USER_INTERACTIVE ran on a P core in each
    // of four runs, two of them with the thread itself marked darwin
    // background, as if the cluster were chosen for the process rather than
    // the thread; the process mark moved it to the E cluster. The mark
    // also keeps that cluster near its lowest clock and lets other work
    // preempt the thread inside a timed region, so an E sweep is slower and
    // noisier than the cores can be.
    BM_CHASE_CORE_E = 1,
} bm_chase_core;

// "random", "sequential" or "page-local", or null.
const char *bm_chase_pattern_name(bm_chase_pattern pattern);

// "p" or "e", or null.
const char *bm_chase_core_name(bm_chase_core core);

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

typedef struct bm_chase_options {
    bm_chase_core core;
    bm_chase_pattern pattern;
    uint64_t seed;
    uint64_t min_bytes;
    uint64_t max_bytes;
    uint32_t loads;   // dependent loads per sample, a multiple of 16
    uint32_t samples; // samples per size, at least BM_CHASE_MIN_SAMPLES
    // Called on the sweep's thread with each size's result as soon as it is
    // filled, so a caller can show progress. May be null.
    void (*progress)(const bm_result *result, void *ctx);
    void *progress_ctx;
} bm_chase_options;

// A P-core random chase, seed 1, from BM_CHASE_MIN_BYTES to
// BM_CHASE_DEFAULT_MAX_BYTES, BM_CHASE_LOADS loads and BM_CHASE_SAMPLES samples
// per size, no progress.
bm_chase_options bm_chase_options_default(void);

// Checks options the way bm_cpu_chase_measure does before it allocates
// anything. Returns BM_OK; BM_ERR_ARG for a null pointer, a core or pattern
// outside its enum, a size range bm_chase_sizes refuses, loads of 0 or not a
// multiple of 16, or fewer than BM_CHASE_MIN_SAMPLES samples; BM_ERR_RANGE when
// max_bytes exceeds the machine's physical memory (hw.memsize), equal to it
// being allowed; or BM_ERR_SYSCTL when the memory size cannot be read.
bm_status bm_chase_options_check(const bm_chase_options *options);

// One CPU cluster over a sweep, from a clocks snapshot begun after the spin
// and ended after the last size, as shares of the longest time any cluster's
// states add up to. busy is the time in a state other than DOWN and IDLE.
// missing is the time the cluster's states do not account for: on the M4 Pro
// this was written on, the cluster that ran a busy thread sometimes reported
// between none and half of an interval longer than about a second.
typedef struct bm_chase_cluster {
    char name[32];
    double busy;
    double missing;
} bm_chase_cluster;

// Where a sweep ran, as far as the residency can tell. The sweep's thread is
// runnable for the whole sweep, so a kind of core it ran on for most of the
// sweep was busy for more than half of it, and time a cluster does not account
// for may have been busy.
typedef enum bm_chase_placement {
    // No snapshot, or neither rule below applies.
    BM_CHASE_PLACEMENT_UNKNOWN = 0,
    // The other kind of core was busy for less than half the sweep even with
    // its missing time counted as busy, so the thread ran mostly on the kind
    // it asked for.
    BM_CHASE_PLACEMENT_OK = 1,
    // The kind asked for was busy for less than half the sweep even with its
    // missing time counted as busy, so the thread ran mostly elsewhere.
    BM_CHASE_PLACEMENT_WRONG = 2,
} bm_chase_placement;

// "ok", "wrong" or "unknown", or null.
const char *bm_chase_placement_name(bm_chase_placement placement);

// The most two clusters' clocks may differ, as a share of the higher, for
// bm_chase_size_ghz to take one.
#define BM_CHASE_CLOCK_SPREAD 0.05

// The mean clock in GHz of the core that ran a size, from the size's clocks
// snapshot. span is the longest time any cluster's states add up to. Of the
// clusters of the kind core names, a cluster passes when its performance
// states, every state but DOWN and IDLE, hold at least half of span, and
// could have passed when they hold less but would reach half with the time
// its states do not account for. Its clock is those states weighted by their
// time, each state's frequency from the pmgr node of the I/O registry's
// device tree. Returns the clock of the passing cluster with the most busy
// time when at least one passes, none could have passed without passing, a
// table of frequencies matches every passing cluster's states, and the
// passing clusters' clocks differ by at most BM_CHASE_CLOCK_SPREAD of the
// highest; otherwise 0, as for a null snapshot or one without CPU residency.
// The thread is runnable for the whole size, so the cluster that ran it was
// busy for most of it, but on the M4 Pro this was written on, the P cluster
// that ran it sometimes reported no time at all, and an idle cluster
// sometimes read busy at its lowest clock. When an E sweep's thread ran on a
// P core while the E cluster was busy with other work, this still returns the
// E cluster's clock: the residency cannot tell the two apart.
double bm_chase_size_ghz(const bm_clock_snapshot *snapshot, bm_chase_core core);

// Where bm_chase_warm_up takes its clock readings and its time from: read_ghz
// returns one reading in GHz and now_ns the time in ns, each given ctx.
typedef struct bm_chase_warm_source {
    double (*read_ghz)(void *ctx);
    uint64_t (*now_ns)(void *ctx);
    void *ctx;
} bm_chase_warm_source;

// The warm-up BM_CHASE_WARM_ADDS describes, for a core whose cluster's lowest
// state is floor_ghz and whose fastest state is top_ghz. A reading is one
// value of source->read_ghz, taken again up to BM_CHASE_WARM_RETAKES times
// while it is below floor_ghz, and 0 when every one is. For a P core, while a
// reading is below BM_CHASE_WARM_SHARE of top_ghz and less than limit_ns has
// passed since the first, it takes another. Returns the last reading, 0 when
// it is unknown or source is null. A floor_ghz or top_ghz of 0 turns that
// part off.
double bm_chase_warm_up(bm_chase_core core, uint64_t limit_ns, double floor_ghz,
                        double top_ghz, const bm_chase_warm_source *source);

// What a sweep measured.
typedef struct bm_chase_sweep {
    // "cpu.chase.<core>" for a random chain, "cpu.chase.<core>.<pattern>"
    // otherwise.
    char name[48];
    // One result per size, smallest first, named "<name>.<bytes>".
    bm_result *results;
    size_t count;
    // The latency of one load at each size: its median sample over loads.
    double *latency_ns;
    uint64_t *sizes;
    // Whether each size's samples ran without paging: its "valid" parameter.
    // The levels come from the valid sizes only.
    bool *valid;
    // The mean clock in GHz of the core that ran each size, as
    // bm_chase_size_ghz reads it from the size's clocks snapshot, 0 where it
    // is not known: its "ghz" parameter. The level rule checks a step in
    // cycles with it.
    double *ghz;
    // The bytes from the start of the buffer that mlock wired for the sweep.
    uint64_t locked_bytes;
    bm_cache_level levels[BM_CACHE_MAX_LEVELS];
    size_t level_count;
    bm_cache_curve curve;
    // The clusters the snapshot named; the busy shares of the kind of core
    // asked for and of the other kind, summed over that kind's clusters (P
    // clusters are named PCPU and PCPU1, the E cluster ECPU), each without and
    // with the missing time; and the verdict. All zero without a snapshot.
    size_t cluster_count;
    bm_chase_cluster clusters[BM_CLOCKS_MAX_CLUSTERS];
    double requested_busy;
    double requested_busy_max;
    double other_busy;
    double other_busy_max;
    bm_chase_placement placement;
    // Nanoseconds from the start of the spin to the end of the last size.
    uint64_t wall_ns;
} bm_chase_sweep;

// Fills sweep's clusters, busy shares and placement from snapshot, the
// residency over a sweep that asked for core, by the rules above, in place of
// any it held. Leaves them as they were for a null argument or a snapshot whose
// clusters hold no time.
void bm_chase_place(const bm_clock_snapshot *snapshot, bm_chase_core core,
                    bm_chase_sweep *sweep);

// How a size's page faults and reclaims, counted over its warmup and samples,
// decide whether its samples timed the memory. The size is valid only when
// both bounds hold: the faults and reclaims, each charged BM_CHASE_FAULT_NS,
// the low end of what a refault costs, add up to at most BM_CHASE_FAULT_SHARE
// of the sum of its samples; and there is at most one of them per
// BM_CHASE_LOADS_PER_FAULT loads of the warmup and samples, which catches
// refaults that cost far more than the charge. The counts are the whole
// process's: on the M4 Pro under memory pressure, a P sweep whose buffer was
// wired still took 1 to 224 reclaims per size from other pages, a few
// hundredths of a percent of its time and one per 100,000 loads or fewer,
// while an E sweep whose buffer was not wired took about 186 reclaims per
// page of a 1 GiB buffer and read 0.9 to 2.8 us per load.
#define BM_CHASE_FAULT_NS 1000u
#define BM_CHASE_FAULT_SHARE 0.01
#define BM_CHASE_LOADS_PER_FAULT 4096u

// Whether a size whose warmup and samples took events page faults and
// reclaims, timed_ns nanoseconds summed over its samples and loads loads over
// its warmup and samples passes both bounds above. Writes the first bound's
// share, events times BM_CHASE_FAULT_NS over timed_ns, to share when it is not
// null: infinity when timed_ns is 0, which fails.
bool bm_chase_paging_valid(uint64_t events, uint64_t timed_ns, uint64_t loads,
                           double *share);

// Times one size the way a sweep does, on the calling thread: builds the chain
// in the first size bytes of buffer, walks it once to count its cycle, and
// times options->samples samples of options->loads loads through bm_run after
// one untimed warmup sample. The process's page faults and reclaims
// (getrusage's ru_majflt and ru_minflt) are read just before the warmup and
// just after the last sample. out, initialized with bm_result_init, receives
// the result named "<sweep name>.<size>", where the sweep name is the one
// bm_chase_sweep describes, with the parameters bm_cpu_chase_measure lists
// except locked, ghz and level.
//
// Returns BM_OK; BM_ERR_ARG for a null argument, options bm_cpu_chase_measure
// refuses, or a size that is not a positive whole number of slots;
// BM_ERR_CLOCK when the self-test holds no tick; or what bm_run reports.
bm_status bm_chase_time_size(const bm_chase_options *options, void *buffer,
                             uint64_t size, const bm_timer_test *test,
                             bm_result *out);

// Runs one sweep on a thread of its own, created with the quality of service
// options->core asks for: spins it for BM_CHASE_SPIN_NS, then for each size
// from bm_chase_sizes warms the core up as BM_CHASE_WARM_ADDS describes, builds
// the chain in one buffer allocated for the largest
// size, walks it once to count its cycle, and times options->samples samples of
// options->loads dependent loads through bm_run, with one untimed warmup
// sample before them, as bm_chase_time_size does. Before the thread starts,
// mlock wires the buffer, or when it refuses, the largest of its halves,
// quarters and so on that it accepts, so the system cannot take the pages of
// the sizes inside that part away while the sweep runs; sizes past it still
// run, and their fault counts say whether they paged. Each load is p = *(void **)p, unrolled 16 times, and the
// last pointer goes to a volatile sink, so the compiler keeps every load.
//
// Every result carries the run policy, the clock, the timer self-test measured
// once for the sweep, the clocks snapshot of its size, a "details" object with
// the sweep's levels, its tail, how many valid sizes had a clock
// (clocked_sizes), the step counts of bm_cache_curve, the cluster shares and
// the placement, and these parameters as strings:
//
//   core, pattern, seed, size_bytes, slots, loads   what ran
//   cycle_len         slots the chain visits before it comes back to slot 0,
//                     equal to slots for a whole chain
//   sink              the slot the chase stopped at, which follows from the
//                     chain and the number of loads, so it changes with the
//                     seed and repeats with it; it is 0 for every seed when
//                     the warmup and samples make a whole number of trips
//                     around the chain, as at every power-of-two size up to
//                     256 MiB with the default loads and samples
//   latency_ns        the median sample over loads
//   min_region_ticks  the smallest sample in ticks of the mach clock
//   drift, first_fifth_median_ns, last_fifth_median_ns   as
//                     bm_dispatch_drift_compute reports them
//   page_faults       page faults that read from disk, over the warmup
//                     and the samples
//   page_reclaims     page faults that did not, over the same
//   fault_share       page_faults and page_reclaims times
//                     BM_CHASE_FAULT_NS, over the sum of the samples
//   valid             "false" when either bound above fails, so the
//                     samples may have timed the system paging rather than
//                     the memory; "true" otherwise
//   locked            "true" when the size lies inside the wired part of the
//                     buffer
//   ghz               the clock bm_chase_sweep's ghz describes, to three
//                     decimals, or "none"
//   warm_ghz          the clock the chain of adds read just before the
//                     size, after any warm-up spin, to three decimals, or
//                     "none" when every reading was preempted
//   level             the level whose plateau holds the size, "transition"
//                     for a valid size between plateaus, or "paged" for a
//                     size that is not valid
//
// out starts empty and is released with bm_chase_sweep_free. Returns BM_OK;
// BM_ERR_ARG for a null out or what bm_chase_options_check reports;
// BM_ERR_MEMORY when the buffer or the results cannot be allocated;
// BM_ERR_UNSUPPORTED when the thread or the process mark of an E sweep cannot
// be set up; or what bm_run or the timer self-test reports. Any error leaves
// out empty.
bm_status bm_cpu_chase_measure(const bm_chase_options *options,
                               bm_chase_sweep *out);

// Releases what a sweep holds and leaves it empty. Accepts a null sweep.
void bm_chase_sweep_free(bm_chase_sweep *sweep);

#ifdef __cplusplus
}
#endif

#endif
