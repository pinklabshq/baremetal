// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GPU_CACHE_H
#define BAREMETAL_GPU_CACHE_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/cpu_cache.h>
#include <baremetal/results.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// One GPU thread walks a chain of indices, i = chain[i], so each load waits for
// the one before it and a walk's time is the latency of the level that holds
// the chain. A chain of size bytes has one slot per BM_GPU_CHASE_SLOT_BYTES,
// and each slot's first 32-bit word holds the index of the next slot's first
// word, so a walk touches one cache line per step.
#define BM_GPU_CHASE_SLOT_BYTES 128u
#define BM_GPU_CHASE_SLOT_WORDS (BM_GPU_CHASE_SLOT_BYTES / 4u)

// The sweep runs from 1 KiB to 1 GiB at four sizes per octave, each rounded to
// a whole number of slots.
#define BM_GPU_CHASE_MIN_BYTES 1024ull
#define BM_GPU_CHASE_DEFAULT_MAX_BYTES (1ull << 30)
#define BM_GPU_CHASE_POINTS_PER_OCTAVE 4

// A word index is 32 bits, so a chain holds at most 2^32 words.
#define BM_GPU_CHASE_LIMIT_BYTES (1ull << 34)

// Most sizes one sweep measures: 1 KiB to 16 GiB.
#define BM_GPU_CHASE_MAX_SIZES 97

// The fewest samples a size takes: the drift rule compares fifths of them.
#define BM_GPU_CHASE_MIN_SAMPLES 5

// The default walk lengths. The long one is 2^18 - 5, the largest prime below
// 2^18, so no chain shorter than it has a length that divides it, nor that
// length times a power of two below the chain's: with these lengths the long
// walk ends off its start at every size, so its end index tells a walk that
// made no loads, or fewer or more by less than the chain's length, from one
// that made them all.
#define BM_GPU_CHASE_SHORT_STEPS (1u << 16)
#define BM_GPU_CHASE_LONG_STEPS ((1u << 18) - 5u)

// The longest walk a size's lengths are scaled to: see bm_gpu_chase_steps.
#define BM_GPU_CHASE_MAX_SCALED_STEPS (1u << 20)

// Attempts one sample may take. An attempt whose command buffer fails or whose
// end index differs from the host's walk is counted in errors and run again;
// it never becomes a sample.
#define BM_GPU_CHASE_ATTEMPTS 3

typedef enum bm_gpu_chase_pattern {
    // Sattolo's algorithm over the slots: one cycle through every slot in a
    // random order, so no prefetcher can guess the next line.
    BM_GPU_CHASE_RANDOM = 0,
    // Each slot points at the next and the last at the first, so a prefetcher
    // can hide the latency.
    BM_GPU_CHASE_SEQUENTIAL = 1,
} bm_gpu_chase_pattern;

typedef struct bm_gpu_chase_options {
    bm_gpu_chase_pattern pattern;
    uint64_t seed;
    // Time the chase runs at the first size before the sweep, outside every
    // timed region and snapshot, so the GPU has left its idle state. 0 skips
    // it.
    uint32_t warmup_ms;
    uint64_t min_bytes;
    uint64_t max_bytes;
    // The two walk lengths each sample times, short first. The per-load
    // latency is the difference of their durations over the difference of
    // their steps, so the cost of a dispatch, the same in both, cancels.
    uint32_t short_steps;
    uint32_t long_steps;
    uint32_t samples; // per size, after one untimed warmup sample
} bm_gpu_chase_options;

// Random pattern, seed 1, 200 ms warmup, 1 KiB to 1 GiB,
// BM_GPU_CHASE_SHORT_STEPS and BM_GPU_CHASE_LONG_STEPS, 10 samples per size.
bm_gpu_chase_options bm_gpu_chase_options_default(void);

// "random" or "sequential", or null for a value that is not one of
// bm_gpu_chase_pattern.
const char *bm_gpu_chase_pattern_name(bm_gpu_chase_pattern pattern);

// The Metal source the measurement compiles at runtime. tests/kernels/
// chase.metal holds the same bytes.
const char *bm_gpu_chase_kernel_source(void);

// Fills sizes with the sweep from min_bytes to max_bytes: 1 KiB times
// 2^(k / BM_GPU_CHASE_POINTS_PER_OCTAVE) for every k that lands in the range,
// rounded to the nearest whole slot. Returns how many it wrote, or 0 when
// none lands in the range or capacity is too small.
size_t bm_gpu_chase_sizes(uint64_t min_bytes, uint64_t max_bytes,
                          uint64_t *sizes, size_t capacity);

// Writes the chain over slots slots into words, which holds slots *
// BM_GPU_CHASE_SLOT_WORDS words; only the first word of each slot is written.
// The random pattern draws from a generator seeded with seed, so one seed
// gives one chain. Returns BM_OK, BM_ERR_ARG for a null words, fewer than two
// slots, more than 2^32 words, or a pattern that is not one of
// bm_gpu_chase_pattern, or BM_ERR_MEMORY.
bm_status bm_gpu_chase_build(bm_gpu_chase_pattern pattern, uint64_t seed,
                             uint64_t slots, uint32_t *words);

// The index a walk of steps loads from start ends on, as the kernel computes
// it. On a chain of one cycle, two walks from one start end on the same index
// only when their numbers of loads differ by a multiple of the cycle's length.
// So a walk whose loads differ in number from steps by more than none and less
// than the cycle's length ends elsewhere, and one that made no loads ends on
// start, which differs from this walk's end only when the cycle's length does
// not divide steps.
uint32_t bm_gpu_chase_walk(const uint32_t *words, uint32_t start,
                           uint32_t steps);

// Copies the chain in words into order in the order a walk from slot 0
// visits it, and sets *cycle to the number of slots that walk passes before it
// is back at slot 0. order holds slots entries. Returns BM_OK, BM_ERR_ARG for
// a null pointer or fewer than two slots, or BM_ERR_MISMATCH when the walk is
// not back at slot 0 within slots steps.
bm_status bm_gpu_chase_unroll(const uint32_t *words, uint64_t slots,
                              uint32_t *order, uint64_t *cycle);

// A GPU walk of steps loads from start: reports the time it took and the
// index it ended on.
typedef bm_status (*bm_gpu_chase_walker)(void *ctx, uint32_t start,
                                         uint32_t steps, uint64_t *ns,
                                         uint32_t *end);

// One sample's two walks over a chain that bm_gpu_chase_unroll copied into
// order.
typedef struct bm_gpu_chase_pair {
    const uint32_t *order;
    uint64_t cycle;
    // Where the next walk starts, as an index into order.
    uint64_t rank;
    uint32_t steps[2];
    bm_gpu_chase_walker walk;
    void *ctx;
    // Filled by bm_gpu_chase_pair_run: each walk's start, the index the GPU
    // ended on, and the index order says it should end on.
    uint32_t starts[2];
    uint32_t ends[2];
    uint32_t expected[2];
} bm_gpu_chase_pair;

// Runs steps[0], then steps[1] from where the first should end. Both expected
// ends are read from order before the first walk, and the two walks run back
// to back, so the host does no work between them and never reads the GPU's
// copy of the chain. rank moves past both walks whatever happens. Returns
// BM_OK with ends and expected filled for the caller to compare, BM_ERR_ARG
// for a null pointer or a cycle of 0, or the walker's status when it fails.
bm_status bm_gpu_chase_pair_run(bm_gpu_chase_pair *pair, uint64_t ns[2]);

// The two walk lengths for a chain of slots slots. Each command buffer starts
// with the GPU's caches cold, and a walk pays that once for every slot it
// reaches, so the cost cancels between the two walks only when both pay it for
// the same slots: when the short walk already reaches every slot, or when the
// long one reaches none twice. When slots exceeds short_steps, both lengths
// are doubled until it does, as long as the long walk stays within
// BM_GPU_CHASE_MAX_SCALED_STEPS. When that cap stops the doubling first, the
// lengths are those given, halved together until the long walk is shorter
// than the chain, so neither walk reuses a line within its command buffer and
// both pay the cold cost at every step.
//
// Returns BM_OK; BM_ERR_ARG for a null steps, a short_steps of 0, a long_steps
// not above short_steps, or fewer than two slots; or BM_ERR_RANGE when halving
// leaves the long walk no longer than the short one.
bm_status bm_gpu_chase_steps(uint32_t short_steps, uint32_t long_steps,
                             uint64_t slots, uint32_t steps[2]);

// The per-load latency and the fixed cost from the medians of the two walk
// lengths: latency is (long median - short median) / (long_steps -
// short_steps), and fixed is the short median less short_steps loads, the
// time a walk of no steps would take. Returns BM_OK, BM_ERR_ARG for a null
// argument or long_steps not above short_steps, BM_ERR_EMPTY for an empty
// sample set, or BM_ERR_MEMORY.
bm_status bm_gpu_chase_slope(const bm_samples *short_ns,
                             const bm_samples *long_ns, uint32_t short_steps,
                             uint32_t long_steps, double *latency_ns,
                             double *fixed_ns);

// The levels of a sweep's latency curve, as bm_cache_level_detect finds them:
// the rule bm cpu cache uses, with the GPU's clock in place of a core's.
typedef struct bm_gpu_cache_levels {
    bm_cache_level levels[BM_CACHE_MAX_LEVELS];
    size_t count;
    bm_cache_curve curve;
    // Sizes whose clock was known, so their latency was also read in cycles.
    size_t clocked;
} bm_gpu_cache_levels;

// Finds the levels in a latency curve of count sizes, smallest first, with
// bm_cache_level_detect. gpu_mhz, when not null, holds each size's mean GPU
// clock in MHz over its samples, the clocks snapshot's gpu_mhz_mean, or 0
// where that is not known; a step is then also checked in GPU cycles wherever
// every size it spans has a clock. That mean counts the time the GPU was off
// as 0 MHz, so it is the clock averaged over the whole interval, not the one
// the walks ran at. The level names follow bm_cache_level: "dram" for the
// last only when the curve reaches BM_CHASE_DEFAULT_MAX_BYTES, "last" when a
// shorter one ends inside a level, and neither when it ends climbing; a curve
// shorter than BM_CACHE_SETTLE_SIZES sizes opens no level.
//
// level_of, when not null, receives count entries: the index into out->levels
// of the level each size belongs to, or -1 for a size in a transition. Returns
// what bm_cache_level_detect returns.
bm_status bm_gpu_cache_find_levels(const uint64_t *sizes,
                                   const double *latency_ns,
                                   const double *gpu_mhz, size_t count,
                                   bm_gpu_cache_levels *out, int *level_of);

// The level named name, or null when levels holds none of that name.
const bm_cache_level *bm_gpu_cache_level_named(
    const bm_gpu_cache_levels *levels, const char *name);

// Runs the sweep: the warmup, then each size in turn through bm_run_samples,
// so each result carries the run policy, the timer self-test with the GPU half
// measured, the clocks around its samples, and a details object holding every
// sample's duration at both walk lengths. A sample is the long walk's
// GPUEndTime minus GPUStartTime on the mach_absolute_time clock; the short
// walk runs just before it in its own command buffer. Each walk starts where
// the previous one ended, so a chain larger than the caches is never walked
// over the same lines twice in a row.
//
// results[i] is named gpu.chase.<pattern>.<size in bytes> and holds these
// parameters as strings:
//
//   clock, pattern, seed, size_bytes, slots, slot_bytes, steps  what ran
//   warmup_ms, settle_ns     the warmup before the sweep
//   latency_ns, fixed_ns     the slope and intercept of bm_gpu_chase_slope
//   end_index, expected_end_index  the last long walk's end on the GPU and on
//                           the host
//   errors                  attempts that failed and were run again
//   min_region_ticks        the shortest walk of either length over the mach
//                           tick
//   drift, first_fifth_median_ns, last_fifth_median_ns  as bm_gpu_dispatch
//                           defines them, over the samples
//   level                   the level the size falls in, or "transition"
//
// levels, when not null, receives the levels of the sweep, which
// bm_gpu_cache_find_levels finds with each size's gpu_mhz_mean, or none where
// its clocks lack one. results must hold
// BM_GPU_CHASE_MAX_SIZES; *count receives the sizes measured, and the caller
// releases each with bm_result_free. message, when not null, receives the
// reason a call failed.
//
// Returns BM_OK; BM_ERR_ARG for a null argument, a pattern that is not one of
// bm_gpu_chase_pattern, fewer than BM_GPU_CHASE_MIN_SAMPLES samples, a long
// walk not longer than the short one, no size in the range, or a size
// bm_gpu_chase_steps refuses, before anything runs; BM_ERR_RANGE when
// max_bytes exceeds the GPU's recommended
// working set, the largest buffer Metal allows or BM_GPU_CHASE_LIMIT_BYTES;
// BM_ERR_METAL when Metal refuses the kernel, the pipeline, the queue or a
// buffer; BM_ERR_GPU when a sample's command buffers failed
// BM_GPU_CHASE_ATTEMPTS times; BM_ERR_MISMATCH when its end index differed
// from the host's walk that often; BM_ERR_NONFINITE when a size's long walk
// took no longer than its short one; BM_ERR_CLOCK; or BM_ERR_MEMORY. Any error
// leaves every result empty and *count 0.
bm_status bm_gpu_chase_measure(const bm_gpu_chase_options *options,
                               bm_result *results, size_t *count,
                               bm_gpu_cache_levels *levels, char *message,
                               size_t message_size);

// The GPU's power state over one result's samples, from its clocks object:
// the mean power and the P-state it spent the most time in, with that state's
// share of the interval. Returns BM_OK, BM_ERR_ARG for a null argument, or
// BM_ERR_EMPTY when the result carries no clocks or they lack the GPU's
// residency or energy.
typedef struct bm_gpu_power_state {
    double gpu_w;
    char state[32];
    double state_share;
} bm_gpu_power_state;

bm_status bm_gpu_chase_power_state(const bm_result *result,
                                   bm_gpu_power_state *out);

#ifdef __cplusplus
}
#endif

#endif
