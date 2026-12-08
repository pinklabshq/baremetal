// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/cpu_cache.h>

const char *bm_chase_pattern_name(bm_chase_pattern pattern)
{
    switch (pattern) {
    case BM_CHASE_RANDOM:
        return "random";
    case BM_CHASE_SEQUENTIAL:
        return "sequential";
    case BM_CHASE_PAGE_LOCAL:
        return "page-local";
    }
    return NULL;
}

size_t bm_chase_sizes(uint64_t min_bytes, uint64_t max_bytes, uint64_t *sizes,
                      size_t capacity)
{
    if (min_bytes < BM_CHASE_SLOT_BYTES || min_bytes > max_bytes) {
        return 0;
    }
    size_t count = 0;
    for (unsigned k = 0;; k++) {
        double slots = (double)min_bytes / BM_CHASE_SLOT_BYTES *
                       exp2((double)k / BM_CHASE_POINTS_PER_OCTAVE);
        if (slots > (double)(max_bytes / BM_CHASE_SLOT_BYTES) + 1.0) {
            break;
        }
        uint64_t size = (uint64_t)llround(slots) * BM_CHASE_SLOT_BYTES;
        if (size > max_bytes) {
            break;
        }
        if (count < capacity) {
            sizes[count] = size;
        }
        count++;
    }
    return count;
}

// SplitMix64: a 64-bit state stepped by a constant and mixed, so every seed,
// 0 included, starts its own stream.
static uint64_t next_random(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}

// A value below bound, which is above 0, from the high half of a 128-bit
// product.
static uint64_t random_below(uint64_t *state, uint64_t bound)
{
    return (uint64_t)(((unsigned __int128)next_random(state) * bound) >> 64);
}

static void **slot_at(void *buffer, uint64_t index)
{
    return (void **)((char *)buffer + index * BM_CHASE_SLOT_BYTES);
}

// Sattolo's algorithm, in place: every slot first holds its own index, and
// swapping slot i with a slot j strictly below it, for i from the last slot
// down to 1, leaves slot i holding the index of the slot after it in one cycle
// through all of them.
static void build_random(void *buffer, uint64_t slots, uint64_t *state)
{
    for (uint64_t i = 0; i < slots; i++) {
        *slot_at(buffer, i) = (void *)(uintptr_t)i;
    }
    for (uint64_t i = slots - 1; i > 0; i--) {
        uint64_t j = random_below(state, i);
        void *held = *slot_at(buffer, i);
        *slot_at(buffer, i) = *slot_at(buffer, j);
        *slot_at(buffer, j) = held;
    }
    for (uint64_t i = 0; i < slots; i++) {
        *slot_at(buffer, i) = slot_at(buffer, (uintptr_t)*slot_at(buffer, i));
    }
}

// Each page's slots in a Fisher-Yates order, the pages in order, and the last
// slot of the last page back to the first slot of the first.
static void build_page_local(void *buffer, uint64_t slots, uint64_t *state)
{
    enum { PAGE_SLOTS = BM_CHASE_PAGE_BYTES / BM_CHASE_SLOT_BYTES };
    uint64_t order[PAGE_SLOTS];
    void **first = NULL;
    void **previous = NULL;

    for (uint64_t page = 0; page < slots; page += PAGE_SLOTS) {
        uint64_t count = slots - page < PAGE_SLOTS ? slots - page : PAGE_SLOTS;
        for (uint64_t i = 0; i < count; i++) {
            order[i] = page + i;
        }
        for (uint64_t i = count - 1; i > 0; i--) {
            uint64_t j = random_below(state, i + 1);
            uint64_t held = order[i];
            order[i] = order[j];
            order[j] = held;
        }
        for (uint64_t i = 0; i < count; i++) {
            void **slot = slot_at(buffer, order[i]);
            if (previous == NULL) {
                first = slot;
            } else {
                *previous = slot;
            }
            previous = slot;
        }
    }
    *previous = first;
}

bm_status bm_chase_build(void *buffer, size_t bytes, bm_chase_pattern pattern,
                         uint64_t seed)
{
    if (buffer == NULL || bytes == 0 || bytes % BM_CHASE_SLOT_BYTES != 0) {
        return BM_ERR_ARG;
    }
    uint64_t slots = bytes / BM_CHASE_SLOT_BYTES;
    uint64_t state = seed;

    switch (pattern) {
    case BM_CHASE_RANDOM:
        build_random(buffer, slots, &state);
        return BM_OK;
    case BM_CHASE_SEQUENTIAL:
        for (uint64_t i = 0; i < slots; i++) {
            *slot_at(buffer, i) = slot_at(buffer, (i + 1) % slots);
        }
        return BM_OK;
    case BM_CHASE_PAGE_LOCAL:
        build_page_local(buffer, slots, &state);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

uint64_t bm_chase_cycle_length(const void *buffer, size_t bytes)
{
    if (buffer == NULL || bytes < BM_CHASE_SLOT_BYTES) {
        return 0;
    }
    uint64_t slots = bytes / BM_CHASE_SLOT_BYTES;
    uintptr_t base = (uintptr_t)buffer;
    uintptr_t at = base;
    for (uint64_t steps = 1; steps <= slots; steps++) {
        uintptr_t next = (uintptr_t)*(void *const *)at;
        if (next < base || next - base >= slots * BM_CHASE_SLOT_BYTES ||
            (next - base) % BM_CHASE_SLOT_BYTES != 0) {
            return 0;
        }
        if (next == base) {
            return steps;
        }
        at = next;
    }
    return 0;
}

static int compare_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

// The median of count values, which scratch receives sorted.
static double median_of(const double *values, size_t count, double *scratch)
{
    memcpy(scratch, values, count * sizeof *scratch);
    qsort(scratch, count, sizeof *scratch, compare_double);
    return count % 2 == 1 ? scratch[count / 2]
                          : (scratch[count / 2 - 1] + scratch[count / 2]) / 2.0;
}

// Names count levels from both ends: l1 first; the last level, when the curve
// ends inside it, dram, or last when the curve stops short of
// BM_CHASE_DEFAULT_MAX_BYTES; l2 and slc after l1; level<n> for any more.
static void name_levels(bm_cache_level *levels, size_t count, int last_open,
                        int full)
{
    static const char *const low[] = {"l1", "l2", "slc"};
    for (size_t i = 0; i < count; i++) {
        if (last_open && i > 0 && i + 1 == count) {
            snprintf(levels[i].name, sizeof levels[i].name, "%s",
                     full ? "dram" : "last");
        } else if (i < 3) {
            snprintf(levels[i].name, sizeof levels[i].name, "%s", low[i]);
        } else {
            snprintf(levels[i].name, sizeof levels[i].name, "level%zu", i + 1);
        }
    }
}

// Whether size i and the BM_CACHE_PERSIST - 1 sizes after it all exceed
// BM_CACHE_STEP_RATIO times plateau. A size without that many after it is not
// a step.
static int steps_out(const double *latency, size_t count, size_t i,
                     double plateau)
{
    if (count - i < BM_CACHE_PERSIST) {
        return 0;
    }
    for (size_t k = i; k < i + BM_CACHE_PERSIST; k++) {
        if (!(latency[k] > BM_CACHE_STEP_RATIO * plateau)) {
            return 0;
        }
    }
    return 1;
}

// The largest ratio, taken as at least 1 either way, between size i's latency
// and each of the BM_CACHE_SETTLE_SIZES - 1 sizes after it, or 0 when the
// curve holds fewer sizes after i or one of them lies outside
// BM_CACHE_SETTLE_RATIO of it.
static double settle_ratio(const double *latency_ns, size_t count, size_t i)
{
    if (count - i < BM_CACHE_SETTLE_SIZES) {
        return 0.0;
    }
    double worst = 1.0;
    for (size_t k = i + 1; k < i + BM_CACHE_SETTLE_SIZES; k++) {
        double ratio = latency_ns[k] / latency_ns[i];
        if (ratio > BM_CACHE_SETTLE_RATIO ||
            ratio * BM_CACHE_SETTLE_RATIO < 1.0) {
            return 0.0;
        }
        double spread = ratio >= 1.0 ? ratio : 1.0 / ratio;
        if (spread > worst) {
            worst = spread;
        }
    }
    return worst;
}

// Whether every size from begin to end has a known clock.
static int clocked(const double *cycles, size_t begin, size_t end)
{
    for (size_t k = begin; k < end; k++) {
        if (!(cycles[k] > 0.0)) {
            return 0;
        }
    }
    return 1;
}

// Fills a level of sizes first to last. Its plateau is the median of the
// sizes whose latency lies within BM_CACHE_SETTLE_RATIO of the median of all
// of them, either way, bounds included, or of all of them when none does.
static void close_level(bm_cache_level *level, const uint64_t *sizes,
                        const double *latency_ns, size_t first, size_t last,
                        double open_ratio, double *scratch, double *inside)
{
    double all = median_of(latency_ns + first, last + 1 - first, scratch);
    size_t count = 0;
    size_t plateau_last = last;
    for (size_t k = first; k <= last; k++) {
        if (latency_ns[k] <= BM_CACHE_SETTLE_RATIO * all &&
            latency_ns[k] * BM_CACHE_SETTLE_RATIO >= all) {
            inside[count++] = latency_ns[k];
            plateau_last = k;
        }
    }
    level->plateau_ns = count > 0 ? median_of(inside, count, scratch) : all;
    level->first_bytes = sizes[first];
    level->plateau_last_bytes = sizes[plateau_last];
    level->last_bytes = sizes[last];
    level->open_ratio = open_ratio;
}

// The levels of a curve whose every size counts. cycles holds each size's
// latency in core cycles, or 0 where its clock is not known.
static void detect(const uint64_t *sizes, const double *latency_ns,
                   const double *cycles, size_t count, int full,
                   double *scratch, double *inside,
                   bm_cache_level levels[BM_CACHE_MAX_LEVELS],
                   size_t *level_count, bm_cache_curve *curve)
{
    size_t found = 0;
    size_t first = 0; // index the open level starts at
    double open_ratio = 0.0;
    int open = 0;
    for (size_t i = 0; i < count;) {
        if (!open) {
            double ratio = settle_ratio(latency_ns, count, i);
            if (ratio > 0.0) {
                open = 1;
                first = i;
                open_ratio = ratio;
            }
            i++;
            continue;
        }
        double plateau = median_of(latency_ns + first, i - first, scratch);
        if (found + 1 < BM_CACHE_MAX_LEVELS &&
            steps_out(latency_ns, count, i, plateau)) {
            int stepped = 1;
            if (clocked(cycles, first, i + BM_CACHE_PERSIST)) {
                curve->clocked_steps++;
                double plateau_cycles =
                    median_of(cycles + first, i - first, scratch);
                stepped = steps_out(cycles, count, i, plateau_cycles);
                curve->clock_refused += !stepped;
            }
            if (stepped) {
                bm_cache_level *level = &levels[found++];
                close_level(level, sizes, latency_ns, first, i - 1, open_ratio,
                            scratch, inside);
                level->step_bytes = sizes[i - 1];
                open = 0;
                continue;
            }
        }
        i++;
    }
    curve->tail = open ? BM_CACHE_TAIL_LEVEL : BM_CACHE_TAIL_CLIMBING;
    if (open) {
        bm_cache_level *level = &levels[found++];
        close_level(level, sizes, latency_ns, first, count - 1, open_ratio,
                    scratch, inside);
        level->step_bytes = 0;
    }
    name_levels(levels, found, curve->tail == BM_CACHE_TAIL_LEVEL, full);
    *level_count = found;
}

bm_status bm_cache_level_detect(const uint64_t *sizes, const double *latency_ns,
                                const double *ghz, const bool *valid,
                                size_t count,
                                bm_cache_level levels[BM_CACHE_MAX_LEVELS],
                                size_t *level_count, bm_cache_curve *curve)
{
    if (sizes == NULL || latency_ns == NULL || levels == NULL ||
        level_count == NULL || count == 0) {
        return BM_ERR_ARG;
    }
    for (size_t i = 0; i < count; i++) {
        int counted = valid == NULL || valid[i];
        if ((counted &&
             (!(latency_ns[i] > 0.0) || !isfinite(latency_ns[i]) ||
              (ghz != NULL && (ghz[i] < 0.0 || !isfinite(ghz[i]))))) ||
            (i > 0 && sizes[i] <= sizes[i - 1])) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t *kept_sizes = malloc(count * sizeof *kept_sizes);
    double *kept_ns = malloc(count * sizeof *kept_ns);
    double *kept_cycles = malloc(count * sizeof *kept_cycles);
    double *scratch = malloc(count * sizeof *scratch);
    double *trimmed = malloc(count * sizeof *trimmed);
    if (kept_sizes == NULL || kept_ns == NULL || kept_cycles == NULL ||
        scratch == NULL || trimmed == NULL) {
        free(kept_sizes);
        free(kept_ns);
        free(kept_cycles);
        free(scratch);
        free(trimmed);
        return BM_ERR_MEMORY;
    }
    size_t kept = 0;
    for (size_t i = 0; i < count; i++) {
        if (valid == NULL || valid[i]) {
            kept_sizes[kept] = sizes[i];
            kept_ns[kept] = latency_ns[i];
            kept_cycles[kept] = ghz != NULL ? latency_ns[i] * ghz[i] : 0.0;
            kept++;
        }
    }
    bm_cache_curve found = {BM_CACHE_TAIL_CLIMBING, 0, 0};
    *level_count = 0;
    if (kept > 0) {
        detect(kept_sizes, kept_ns, kept_cycles, kept,
               sizes[count - 1] >= BM_CHASE_DEFAULT_MAX_BYTES, scratch,
               trimmed, levels, level_count, &found);
    }
    if (curve != NULL) {
        *curve = found;
    }
    free(kept_sizes);
    free(kept_ns);
    free(kept_cycles);
    free(scratch);
    free(trimmed);
    return BM_OK;
}

const char *bm_cache_tail_name(bm_cache_tail tail)
{
    switch (tail) {
    case BM_CACHE_TAIL_LEVEL:
        return "level";
    case BM_CACHE_TAIL_CLIMBING:
        return "climbing";
    }
    return NULL;
}
