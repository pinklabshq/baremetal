// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <xlocale.h>

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

#include <baremetal/clocks.h>
#include <baremetal/cpu_cache.h>
#include <baremetal/dispatch.h>
#include <baremetal/timing.h>

#include "json_write.h"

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

const char *bm_chase_core_name(bm_chase_core core)
{
    switch (core) {
    case BM_CHASE_CORE_P:
        return "p";
    case BM_CHASE_CORE_E:
        return "e";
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

bm_chase_options bm_chase_options_default(void)
{
    bm_chase_options options = {
        .core = BM_CHASE_CORE_P,
        .pattern = BM_CHASE_RANDOM,
        .seed = 1,
        .min_bytes = BM_CHASE_MIN_BYTES,
        .max_bytes = BM_CHASE_DEFAULT_MAX_BYTES,
        .loads = BM_CHASE_LOADS,
        .samples = BM_CHASE_SAMPLES,
        .progress = NULL,
        .progress_ctx = NULL,
    };
    return options;
}

// One size's workload: the pointer the chase has reached, carried from one
// sample to the next, and the sink every sample's last pointer goes to.
typedef struct chase_run {
    void *at;
    uint32_t loads;
    void *volatile sink;
} chase_run;

#define LOAD p = *(void **)p
#define LOAD4 LOAD; LOAD; LOAD; LOAD
#define LOAD16 LOAD4; LOAD4; LOAD4; LOAD4

static void chase(void *ctx)
{
    chase_run *run = ctx;
    void *p = run->at;
    for (uint32_t i = 0; i < run->loads; i += 16) {
        LOAD16;
    }
    run->at = p;
    run->sink = p;
}

const char *bm_chase_placement_name(bm_chase_placement placement)
{
    switch (placement) {
    case BM_CHASE_PLACEMENT_UNKNOWN:
        return "unknown";
    case BM_CHASE_PLACEMENT_OK:
        return "ok";
    case BM_CHASE_PLACEMENT_WRONG:
        return "wrong";
    }
    return NULL;
}

// What every result of a sweep carries as its "details" object: a copy of the
// sweep without its arrays.
typedef struct sweep_details {
    bm_cache_level levels[BM_CACHE_MAX_LEVELS];
    size_t level_count;
    bm_cache_curve curve;
    size_t clocked_sizes;
    bm_chase_cluster clusters[BM_CLOCKS_MAX_CLUSTERS];
    size_t cluster_count;
    double requested_busy;
    double requested_busy_max;
    double other_busy;
    double other_busy_max;
    bm_chase_placement placement;
    uint64_t locked_bytes;
} sweep_details;

static bm_status write_u64_field(FILE *out, int indent, int level,
                                 const char *name, uint64_t value, int last)
{
    bm_status status = bm_json_write_name(out, indent, level, name);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "%" PRIu64, value));
    return bm_json_write_end(out, last);
}

static bm_status write_double_field(FILE *out, int indent, int level,
                                    const char *name, double value, int last)
{
    bm_status status = bm_json_write_name(out, indent, level, name);
    if (status == BM_OK) {
        status = bm_json_write_double(out, value);
    }
    return status == BM_OK ? bm_json_write_end(out, last) : status;
}

static bm_status write_string_field(FILE *out, int indent, int level,
                                    const char *name, const char *value,
                                    int last)
{
    bm_status status = bm_json_write_name(out, indent, level, name);
    if (status == BM_OK) {
        status = bm_json_write_string(out, value);
    }
    return status == BM_OK ? bm_json_write_end(out, last) : status;
}

static bm_status write_level(FILE *out, const bm_cache_level *level,
                             int indent, int depth)
{
    int in = depth + 1;
    BM_WRITE(fputs("{\n", out));
    bm_status status = write_string_field(out, indent, in, "name", level->name,
                                          0);
    if (status == BM_OK) {
        status = write_double_field(out, indent, in, "plateau_ns",
                                    level->plateau_ns, 0);
    }
    if (status == BM_OK) {
        status = write_u64_field(out, indent, in, "step_bytes",
                                 level->step_bytes, 0);
    }
    if (status == BM_OK) {
        status = write_u64_field(out, indent, in, "first_bytes",
                                 level->first_bytes, 0);
    }
    if (status == BM_OK) {
        status = write_u64_field(out, indent, in, "last_bytes",
                                 level->last_bytes, 0);
    }
    if (status == BM_OK) {
        status = write_u64_field(out, indent, in, "plateau_last_bytes",
                                 level->plateau_last_bytes, 0);
    }
    if (status == BM_OK) {
        status = write_double_field(out, indent, in, "open_ratio",
                                    level->open_ratio, 1);
    }
    if (status == BM_OK) {
        status = bm_json_write_indent(out, indent, depth);
    }
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return BM_OK;
}

static bm_status write_cluster(FILE *out, const bm_chase_cluster *cluster,
                               int indent, int depth)
{
    int in = depth + 1;
    BM_WRITE(fputs("{\n", out));
    bm_status status = write_string_field(out, indent, in, "name",
                                          cluster->name, 0);
    if (status == BM_OK) {
        status = write_double_field(out, indent, in, "busy", cluster->busy, 0);
    }
    if (status == BM_OK) {
        status = write_double_field(out, indent, in, "missing",
                                    cluster->missing, 1);
    }
    if (status == BM_OK) {
        status = bm_json_write_indent(out, indent, depth);
    }
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return BM_OK;
}

// Writes count objects as an array value at level, each written by write.
static bm_status write_array(FILE *out, int indent, int level, const char *name,
                             const void *items, size_t size, size_t count,
                             bm_status (*write)(FILE *, const void *, int, int))
{
    bm_status status = bm_json_write_name(out, indent, level, name);
    if (status != BM_OK) {
        return status;
    }
    if (count == 0) {
        BM_WRITE(fputs("[]", out));
        return bm_json_write_end(out, 0);
    }
    BM_WRITE(fputs("[\n", out));
    for (size_t i = 0; i < count; i++) {
        status = bm_json_write_indent(out, indent, level + 1);
        if (status == BM_OK) {
            status = write(out, (const char *)items + i * size, indent,
                           level + 1);
        }
        if (status == BM_OK) {
            status = bm_json_write_end(out, i + 1 == count);
        }
        if (status != BM_OK) {
            return status;
        }
    }
    status = bm_json_write_indent(out, indent, level);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("]", out));
    return bm_json_write_end(out, 0);
}

static bm_status write_level_item(FILE *out, const void *item, int indent,
                                  int depth)
{
    return write_level(out, item, indent, depth);
}

static bm_status write_cluster_item(FILE *out, const void *item, int indent,
                                    int depth)
{
    return write_cluster(out, item, indent, depth);
}

static bm_status write_details(FILE *out, const void *ctx, int indent,
                               int depth)
{
    const sweep_details *details = ctx;
    int level = depth + 1;

    BM_WRITE(fputs("{\n", out));
    bm_status status = write_array(out, indent, level, "levels",
                                   details->levels, sizeof details->levels[0],
                                   details->level_count, write_level_item);
    if (status == BM_OK) {
        status = write_string_field(out, indent, level, "tail",
                                    bm_cache_tail_name(details->curve.tail), 0);
    }
    if (status == BM_OK) {
        status = write_u64_field(out, indent, level, "clocked_sizes",
                                 details->clocked_sizes, 0);
    }
    if (status == BM_OK) {
        status = write_u64_field(out, indent, level, "clocked_steps",
                                 details->curve.clocked_steps, 0);
    }
    if (status == BM_OK) {
        status = write_u64_field(out, indent, level, "clock_refused",
                                 details->curve.clock_refused, 0);
    }
    if (status == BM_OK) {
        status = write_array(out, indent, level, "clusters", details->clusters,
                             sizeof details->clusters[0],
                             details->cluster_count, write_cluster_item);
    }
    if (status == BM_OK) {
        status = write_double_field(out, indent, level, "requested_busy",
                                    details->requested_busy, 0);
    }
    if (status == BM_OK) {
        status = write_double_field(out, indent, level, "requested_busy_max",
                                    details->requested_busy_max, 0);
    }
    if (status == BM_OK) {
        status = write_double_field(out, indent, level, "other_busy",
                                    details->other_busy, 0);
    }
    if (status == BM_OK) {
        status = write_double_field(out, indent, level, "other_busy_max",
                                    details->other_busy_max, 0);
    }
    if (status == BM_OK) {
        status = write_string_field(
            out, indent, level, "placement",
            bm_chase_placement_name(details->placement), 0);
    }
    if (status == BM_OK) {
        status = write_u64_field(out, indent, level, "locked_bytes",
                                 details->locked_bytes, 1);
    }
    if (status == BM_OK) {
        status = bm_json_write_indent(out, indent, depth);
    }
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return BM_OK;
}

static bm_status add_u64(bm_result *result, const char *key, uint64_t value)
{
    char text[24];
    snprintf(text, sizeof text, "%" PRIu64, value);
    return bm_result_add_param(result, key, text);
}

static bm_status add_double(bm_result *result, const char *key, double value)
{
    char text[32];
    snprintf_l(text, sizeof text, NULL, "%.17g", value);
    return bm_result_add_param(result, key, text);
}

// The parameters a size records once its samples are in.
static bm_status describe(bm_result *result, const bm_chase_options *options,
                          uint64_t size, uint64_t cycle_len, uint64_t sink,
                          double tick_ns, uint64_t faults, uint64_t reclaims)
{
    bm_dispatch_drift drift;
    bm_status status = bm_dispatch_drift_compute(&result->samples, &drift);
    if (status == BM_OK) {
        status = bm_result_add_param(result, "core",
                                     bm_chase_core_name(options->core));
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "pattern",
                                     bm_chase_pattern_name(options->pattern));
    }
    if (status == BM_OK) {
        status = add_u64(result, "seed", options->seed);
    }
    if (status == BM_OK) {
        status = add_u64(result, "size_bytes", size);
    }
    if (status == BM_OK) {
        status = add_u64(result, "slots", size / BM_CHASE_SLOT_BYTES);
    }
    if (status == BM_OK) {
        status = add_u64(result, "loads", options->loads);
    }
    if (status == BM_OK) {
        status = add_u64(result, "cycle_len", cycle_len);
    }
    if (status == BM_OK) {
        status = add_u64(result, "sink", sink);
    }
    if (status == BM_OK) {
        status = add_double(result, "latency_ns",
                            result->summary.median / options->loads);
    }
    if (status == BM_OK) {
        status = add_double(result, "min_region_ticks",
                            (double)result->summary.min / tick_ns);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "drift",
                                     drift.drift ? "true" : "false");
    }
    if (status == BM_OK) {
        status = add_double(result, "first_fifth_median_ns",
                            drift.first_fifth_median_ns);
    }
    if (status == BM_OK) {
        status = add_double(result, "last_fifth_median_ns",
                            drift.last_fifth_median_ns);
    }
    if (status == BM_OK) {
        status = add_u64(result, "page_faults", faults);
    }
    if (status == BM_OK) {
        status = add_u64(result, "page_reclaims", reclaims);
    }
    uint64_t timed_ns = 0;
    for (size_t i = 0; i < result->samples.count; i++) {
        timed_ns += result->samples.values[i];
    }
    uint64_t loads = (uint64_t)(result->samples.count + 1) * options->loads;
    double share = 0.0;
    bool valid =
        bm_chase_paging_valid(faults + reclaims, timed_ns, loads, &share);
    if (status == BM_OK) {
        status = add_double(result, "fault_share", share);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "valid", valid ? "true" : "false");
    }
    return status;
}

bool bm_chase_paging_valid(uint64_t events, uint64_t timed_ns, uint64_t loads,
                           double *share)
{
    double fraction = timed_ns == 0 ? INFINITY
                                    : (double)events * BM_CHASE_FAULT_NS /
                                          (double)timed_ns;
    if (share != NULL) {
        *share = fraction;
    }
    return fraction <= BM_CHASE_FAULT_SHARE &&
           events <= loads / BM_CHASE_LOADS_PER_FAULT;
}

static uint64_t physical_memory(void)
{
    uint64_t bytes = 0;
    size_t length = sizeof bytes;
    if (sysctlbyname("hw.memsize", &bytes, &length, NULL, 0) != 0) {
        return 0;
    }
    return bytes;
}

static int is_idle_state(const char *name)
{
    return strcmp(name, "DOWN") == 0 || strcmp(name, "IDLE") == 0;
}

// The frequency of each performance state of the CPU clusters, from the
// "voltage-states<n>-sram" properties of the pmgr node: entries of 8 bytes, a
// frequency in kHz and then a voltage, both 32-bit little-endian. On the M4
// Pro this was written on, voltage-states1-sram holds the E cluster's seven
// states, 1020 to 2592 MHz, and voltage-states5-sram and 13-sram the same 19
// states of the two P clusters, 1260 to 4512 MHz, in the order IOReport lists
// V0P6 to V6P0 and V0P18 to V18P0; a three-cycle L1 load read 0.665 ns at
// 4512 MHz and 2.95 and 1.17 ns at 1020 and 2592 MHz. The GPU's tables there
// hold Hz, so a table counts only when every entry reads 0.1 to 10 GHz in kHz
// and rises.
#define STATE_TABLES 8

typedef struct state_table {
    size_t count;
    double mhz[BM_CLOCKS_MAX_STATES];
} state_table;

static state_table state_tables[STATE_TABLES];
static size_t state_table_count;
static pthread_once_t state_tables_once = PTHREAD_ONCE_INIT;

static void read_state_table(io_service_t pmgr, unsigned index)
{
    char key[40];
    snprintf(key, sizeof key, "voltage-states%u-sram", index);
    CFStringRef name = CFStringCreateWithCString(kCFAllocatorDefault, key,
                                                 kCFStringEncodingASCII);
    if (name == NULL) {
        return;
    }
    CFTypeRef data =
        IORegistryEntryCreateCFProperty(pmgr, name, kCFAllocatorDefault, 0);
    CFRelease(name);
    if (data == NULL) {
        return;
    }
    if (CFGetTypeID(data) == CFDataGetTypeID()) {
        const UInt8 *bytes = CFDataGetBytePtr(data);
        size_t count = (size_t)CFDataGetLength(data) / 8;
        state_table table = {count, {0}};
        int usable = count > 0 && count <= BM_CLOCKS_MAX_STATES;
        for (size_t i = 0; usable && i < count; i++) {
            const UInt8 *at = bytes + 8 * i;
            uint32_t khz = (uint32_t)at[0] | (uint32_t)at[1] << 8 |
                           (uint32_t)at[2] << 16 | (uint32_t)at[3] << 24;
            table.mhz[i] = khz / 1000.0;
            usable = khz >= 100000 && khz <= 10000000 &&
                     (i == 0 || table.mhz[i] > table.mhz[i - 1]);
        }
        if (usable) {
            state_tables[state_table_count++] = table;
        }
    }
    CFRelease(data);
}

static void read_state_tables(void)
{
    io_service_t pmgr = IOServiceGetMatchingService(
        kIOMainPortDefault, IOServiceNameMatching("pmgr"));
    if (pmgr == IO_OBJECT_NULL) {
        return;
    }
    for (unsigned n = 0; n < 64 && state_table_count < STATE_TABLES; n++) {
        read_state_table(pmgr, n);
    }
    IOObjectRelease(pmgr);
}

// The frequencies of a cluster with count performance states: the table of
// that many entries, or null when there is none or two that differ.
static const double *state_mhz(size_t count)
{
    pthread_once(&state_tables_once, read_state_tables);
    const double *found = NULL;
    for (size_t t = 0; t < state_table_count; t++) {
        const state_table *table = &state_tables[t];
        if (table->count != count) {
            continue;
        }
        if (found != NULL &&
            memcmp(found, table->mhz, count * sizeof *found) != 0) {
            return NULL;
        }
        found = table->mhz;
    }
    return found;
}

double bm_chase_size_ghz(const bm_clock_snapshot *snapshot, bm_chase_core core)
{
    if (snapshot == NULL || !snapshot->has_cpu_residency) {
        return 0.0;
    }
    char asked = core == BM_CHASE_CORE_P ? 'P' : 'E';
    uint64_t span = 0;
    for (size_t c = 0; c < snapshot->cpu_cluster_count; c++) {
        const bm_cpu_cluster *cluster = &snapshot->cpu_clusters[c];
        uint64_t total = 0;
        for (size_t s = 0; s < cluster->state_count; s++) {
            total += cluster->states[s].residency_ns;
        }
        span = total > span ? total : span;
    }
    if (span == 0) {
        return 0.0;
    }
    size_t passed = 0;
    uint64_t best_busy = 0;
    double ghz = 0.0;
    double low = 0.0;
    double high = 0.0;
    for (size_t c = 0; c < snapshot->cpu_cluster_count; c++) {
        const bm_cpu_cluster *cluster = &snapshot->cpu_clusters[c];
        if (cluster->name[0] != asked) {
            continue;
        }
        const bm_clock_state *states[BM_CLOCKS_MAX_STATES];
        size_t count = 0;
        uint64_t busy = 0;
        uint64_t total = 0;
        for (size_t s = 0; s < cluster->state_count; s++) {
            total += cluster->states[s].residency_ns;
            if (!is_idle_state(cluster->states[s].name)) {
                states[count++] = &cluster->states[s];
                busy += cluster->states[s].residency_ns;
            }
        }
        if (2 * busy < span) {
            if (2 * (busy + span - total) >= span) {
                return 0.0;
            }
            continue;
        }
        const double *mhz = state_mhz(count);
        if (mhz == NULL) {
            return 0.0;
        }
        double sum = 0.0;
        for (size_t s = 0; s < count; s++) {
            sum += (double)states[s]->residency_ns * mhz[s];
        }
        double clock = sum / (double)busy / 1000.0;
        low = passed == 0 || clock < low ? clock : low;
        high = passed == 0 || clock > high ? clock : high;
        passed++;
        if (busy > best_busy) {
            best_busy = busy;
            ghz = clock;
        }
    }
    if (passed == 0 || high - low > BM_CHASE_CLOCK_SPREAD * high) {
        return 0.0;
    }
    return ghz;
}

// The snapshot bm_run attached to result as its "clocks", or null.
static const bm_clock_snapshot *attached_clocks(const bm_result *result)
{
    for (size_t a = 0; a < result->attachment_count; a++) {
        if (strcmp(result->attachments[a].key, "clocks") == 0) {
            return result->attachments[a].ctx;
        }
    }
    return NULL;
}

void bm_chase_place(const bm_clock_snapshot *snapshot, bm_chase_core core,
                    bm_chase_sweep *sweep)
{
    if (snapshot == NULL || sweep == NULL || !snapshot->has_cpu_residency ||
        snapshot->cpu_cluster_count == 0) {
        return;
    }
    size_t count = snapshot->cpu_cluster_count;
    uint64_t busy[BM_CLOCKS_MAX_CLUSTERS] = {0};
    uint64_t total[BM_CLOCKS_MAX_CLUSTERS] = {0};
    uint64_t span = 0;
    for (size_t c = 0; c < count; c++) {
        const bm_cpu_cluster *cluster = &snapshot->cpu_clusters[c];
        for (size_t s = 0; s < cluster->state_count; s++) {
            total[c] += cluster->states[s].residency_ns;
            if (!is_idle_state(cluster->states[s].name)) {
                busy[c] += cluster->states[s].residency_ns;
            }
        }
        span = total[c] > span ? total[c] : span;
    }
    if (span == 0) {
        return;
    }

    char asked = core == BM_CHASE_CORE_P ? 'P' : 'E';
    sweep->requested_busy = 0.0;
    sweep->requested_busy_max = 0.0;
    sweep->other_busy = 0.0;
    sweep->other_busy_max = 0.0;
    for (size_t c = 0; c < count; c++) {
        bm_chase_cluster *out = &sweep->clusters[c];
        snprintf(out->name, sizeof out->name, "%s",
                 snapshot->cpu_clusters[c].name);
        out->busy = (double)busy[c] / (double)span;
        out->missing = (double)(span - total[c]) / (double)span;
        if (out->name[0] == asked) {
            sweep->requested_busy += out->busy;
            sweep->requested_busy_max += out->busy + out->missing;
        } else {
            sweep->other_busy += out->busy;
            sweep->other_busy_max += out->busy + out->missing;
        }
    }
    sweep->cluster_count = count;
    if (sweep->requested_busy_max < 0.5) {
        sweep->placement = BM_CHASE_PLACEMENT_WRONG;
    } else if (sweep->other_busy_max < 0.5) {
        sweep->placement = BM_CHASE_PLACEMENT_OK;
    } else {
        sweep->placement = BM_CHASE_PLACEMENT_UNKNOWN;
    }
}

static bm_status attach_details(bm_chase_sweep *sweep)
{
    sweep_details shared;
    memset(&shared, 0, sizeof shared);
    memcpy(shared.levels, sweep->levels, sizeof shared.levels);
    shared.level_count = sweep->level_count;
    shared.curve = sweep->curve;
    for (size_t k = 0; k < sweep->count; k++) {
        shared.clocked_sizes += sweep->valid[k] && sweep->ghz[k] > 0.0;
    }
    memcpy(shared.clusters, sweep->clusters, sizeof shared.clusters);
    shared.cluster_count = sweep->cluster_count;
    shared.requested_busy = sweep->requested_busy;
    shared.requested_busy_max = sweep->requested_busy_max;
    shared.other_busy = sweep->other_busy;
    shared.other_busy_max = sweep->other_busy_max;
    shared.placement = sweep->placement;
    shared.locked_bytes = sweep->locked_bytes;

    for (size_t i = 0; i < sweep->count; i++) {
        sweep_details *copy = malloc(sizeof *copy);
        if (copy == NULL) {
            return BM_ERR_MEMORY;
        }
        *copy = shared;
        bm_attachment attachment = {"details", write_details, copy, free};
        bm_status status = bm_result_attach(&sweep->results[i], &attachment);
        if (status != BM_OK) {
            free(copy);
            return status;
        }
    }
    return BM_OK;
}

// The level a size's latency belongs to, by the plateau that spans it.
static const char *level_of(const bm_chase_sweep *sweep, size_t k)
{
    if (!sweep->valid[k]) {
        return "paged";
    }
    uint64_t size = sweep->sizes[k];
    for (size_t l = 0; l < sweep->level_count; l++) {
        if (size >= sweep->levels[l].first_bytes &&
            size <= sweep->levels[l].last_bytes) {
            return sweep->levels[l].name;
        }
    }
    return "transition";
}

typedef struct sweep_job {
    const bm_chase_options *options;
    bm_chase_sweep *sweep;
    void *buffer;
    bm_status status;
} sweep_job;

static void spin(uint64_t ns)
{
    uint64_t start = bm_cpu_now_ns();
    while (bm_cpu_now_ns() - start < ns) {
    }
}

#define ADD "add %x0, %x0, #1\n\t"
#define ADD4 ADD ADD ADD ADD
#define ADD16 ADD4 ADD4 ADD4 ADD4

// The clock of the calling core in GHz, from the time BM_CHASE_WARM_ADDS
// dependent adds take at one cycle each. The loop is one block of assembly so
// the chain stays in a register: at -O0 separate blocks put a store and a load
// between every sixteen adds, and an E core read 23% slow.
static double add_chain_ghz(void *ctx)
{
    (void)ctx;
    uint64_t x = 0;
    uint64_t left = BM_CHASE_WARM_ADDS / 16;
    uint64_t start = bm_cpu_now_ns();
    __asm__ volatile("1:\n\t" ADD16 "subs %x1, %x1, #1\n\t"
                     "b.ne 1b"
                     : "+r"(x), "+r"(left)
                     :
                     : "cc");
    uint64_t ns = bm_cpu_now_ns() - start;
    return ns > 0 ? (double)x / (double)ns : 0.0;
}

static uint64_t now_ns(void *ctx)
{
    (void)ctx;
    return bm_cpu_now_ns();
}

// The table of the core's cluster: the one whose fastest state is the
// fastest of all for P and the slowest for E. Null when there is none or
// every table tops out at the same state, so the two cannot be told apart.
static const state_table *core_table(bm_chase_core core)
{
    pthread_once(&state_tables_once, read_state_tables);
    const state_table *fast = NULL;
    const state_table *slow = NULL;
    for (size_t t = 0; t < state_table_count; t++) {
        const state_table *table = &state_tables[t];
        double top = table->mhz[table->count - 1];
        if (fast == NULL || top > fast->mhz[fast->count - 1]) {
            fast = table;
        }
        if (slow == NULL || top < slow->mhz[slow->count - 1]) {
            slow = table;
        }
    }
    if (fast == NULL ||
        fast->mhz[fast->count - 1] == slow->mhz[slow->count - 1]) {
        return NULL;
    }
    return core == BM_CHASE_CORE_P ? fast : slow;
}

// The lowest state of the core's cluster in GHz, or 0 without its table.
static double cluster_floor_ghz(bm_chase_core core)
{
    const state_table *table = core_table(core);
    return table != NULL ? table->mhz[0] / 1000.0 : 0.0;
}

// The fastest state of the core's cluster in GHz, or 0 without its table.
static double cluster_top_ghz(bm_chase_core core)
{
    const state_table *table = core_table(core);
    return table != NULL ? table->mhz[table->count - 1] / 1000.0 : 0.0;
}

static double warm_reading(double floor_ghz, const bm_chase_warm_source *source)
{
    for (unsigned take = 0; take <= BM_CHASE_WARM_RETAKES; take++) {
        double ghz = source->read_ghz(source->ctx);
        if (ghz >= floor_ghz) {
            return ghz;
        }
    }
    return 0.0;
}

double bm_chase_warm_up(bm_chase_core core, uint64_t limit_ns, double floor_ghz,
                        double top_ghz, const bm_chase_warm_source *source)
{
    if (source == NULL) {
        return 0.0;
    }
    double ghz = warm_reading(floor_ghz, source);
    if (core != BM_CHASE_CORE_P) {
        return ghz;
    }
    double target = BM_CHASE_WARM_SHARE * top_ghz;
    uint64_t start = source->now_ns(source->ctx);
    while (ghz < target && source->now_ns(source->ctx) - start < limit_ns) {
        ghz = warm_reading(floor_ghz, source);
    }
    return ghz;
}

static void sweep_name(const bm_chase_options *options, char *name,
                       size_t size)
{
    if (options->pattern == BM_CHASE_RANDOM) {
        snprintf(name, size, "cpu.chase.%s", bm_chase_core_name(options->core));
    } else {
        snprintf(name, size, "cpu.chase.%s.%s",
                 bm_chase_core_name(options->core),
                 bm_chase_pattern_name(options->pattern));
    }
}

static bm_status check_options(const bm_chase_options *options)
{
    if (bm_chase_core_name(options->core) == NULL ||
        bm_chase_pattern_name(options->pattern) == NULL ||
        options->loads == 0 || options->loads % 16 != 0 ||
        options->samples < BM_CHASE_MIN_SAMPLES ||
        bm_chase_sizes(options->min_bytes, options->max_bytes, NULL, 0) == 0) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// The process's page faults that read from disk and those that did not.
static void page_faults(uint64_t *faults, uint64_t *reclaims)
{
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        memset(&usage, 0, sizeof usage);
    }
    *faults = (uint64_t)usage.ru_majflt;
    *reclaims = (uint64_t)usage.ru_minflt;
}

bm_status bm_chase_time_size(const bm_chase_options *options, void *buffer,
                             uint64_t size, const bm_timer_test *test,
                             bm_result *out)
{
    if (options == NULL || buffer == NULL || test == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status status = check_options(options);
    if (status != BM_OK) {
        return status;
    }
    double tick_ns = test->clocks[BM_CLOCK_ABSOLUTE].tick_ns;
    if (!(tick_ns > 0.0)) {
        return BM_ERR_CLOCK;
    }
    status = bm_chase_build(buffer, (size_t)size, options->pattern,
                            options->seed);
    if (status != BM_OK) {
        return status;
    }
    uint64_t cycle_len = bm_chase_cycle_length(buffer, (size_t)size);

    bm_run_policy policy = {
        .warmup = 1,
        .min_samples = options->samples,
        .min_duration_ns = 0,
        .max_samples = options->samples,
    };
    char base[48];
    sweep_name(options, base, sizeof base);
    char name[80];
    snprintf(name, sizeof name, "%s.%" PRIu64, base, size);
    chase_run run = {buffer, options->loads, NULL};
    uint64_t faults_before;
    uint64_t reclaims_before;
    page_faults(&faults_before, &reclaims_before);
    status = bm_run(name, &policy, chase, &run, test, out);
    uint64_t faults_after;
    uint64_t reclaims_after;
    page_faults(&faults_after, &reclaims_after);
    if (status != BM_OK) {
        return status;
    }
    uint64_t sink =
        ((uintptr_t)run.sink - (uintptr_t)buffer) / BM_CHASE_SLOT_BYTES;
    return describe(out, options, size, cycle_len, sink, tick_ns,
                    faults_after - faults_before,
                    reclaims_after - reclaims_before);
}

static const char *param_value(const bm_result *result, const char *key)
{
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            return result->params[i].value;
        }
    }
    return "";
}

static bm_status run_sizes(const bm_chase_options *options,
                           bm_chase_sweep *sweep, void *buffer)
{
    bm_timer_test test;
    bm_status status = bm_timer_measure(&test, NULL);
    if (status != BM_OK) {
        return status;
    }
    const bm_chase_warm_source source = {add_chain_ghz, now_ns, NULL};
    for (size_t k = 0; k < sweep->count; k++) {
        uint64_t size = sweep->sizes[k];
        bm_result *result = &sweep->results[k];
        double warm_ghz = bm_chase_warm_up(
            options->core, k == 0 ? BM_CHASE_WARM_FIRST_NS : BM_CHASE_WARM_NS,
            cluster_floor_ghz(options->core), cluster_top_ghz(options->core),
            &source);
        status = bm_chase_time_size(options, buffer, size, &test, result);
        if (status == BM_OK) {
            status = bm_result_add_param(
                result, "locked", size <= sweep->locked_bytes ? "true" : "false");
        }
        char warm[32] = "none";
        if (warm_ghz > 0.0) {
            snprintf_l(warm, sizeof warm, NULL, "%.3f", warm_ghz);
        }
        if (status == BM_OK) {
            status = bm_result_add_param(result, "warm_ghz", warm);
        }
        sweep->ghz[k] =
            bm_chase_size_ghz(attached_clocks(result), options->core);
        char ghz[32] = "none";
        if (sweep->ghz[k] > 0.0) {
            snprintf_l(ghz, sizeof ghz, NULL, "%.3f", sweep->ghz[k]);
        }
        if (status == BM_OK) {
            status = bm_result_add_param(result, "ghz", ghz);
        }
        if (status != BM_OK) {
            return status;
        }
        sweep->latency_ns[k] = result->summary.median / options->loads;
        sweep->valid[k] = strcmp(param_value(result, "valid"), "true") == 0;
        if (options->progress != NULL) {
            options->progress(result, options->progress_ctx);
        }
    }
    return BM_OK;
}

static void *run_sweep(void *ctx)
{
    sweep_job *job = ctx;
    const bm_chase_options *options = job->options;
    bm_chase_sweep *sweep = job->sweep;
    uint64_t start = bm_cpu_now_ns();

    spin(BM_CHASE_SPIN_NS);

    // The snapshot brackets every size, so the residency covers the whole
    // time the thread was busy with the chase, chain building included.
    bm_clocks_mark mark;
    int marked = bm_clocks_begin(&mark) == BM_OK;
    job->status = run_sizes(options, sweep, job->buffer);
    if (marked) {
        bm_clock_snapshot snapshot;
        if (bm_clocks_end(&mark, &snapshot) == BM_OK && job->status == BM_OK) {
            bm_chase_place(&snapshot, options->core, sweep);
        }
    }
    sweep->wall_ns = bm_cpu_now_ns() - start;
    return NULL;
}

static bm_status allocate(bm_chase_sweep *sweep, const bm_chase_options *options)
{
    size_t count =
        bm_chase_sizes(options->min_bytes, options->max_bytes, NULL, 0);
    sweep->sizes = calloc(count, sizeof *sweep->sizes);
    sweep->latency_ns = calloc(count, sizeof *sweep->latency_ns);
    sweep->results = calloc(count, sizeof *sweep->results);
    sweep->valid = calloc(count, sizeof *sweep->valid);
    sweep->ghz = calloc(count, sizeof *sweep->ghz);
    if (sweep->sizes == NULL || sweep->latency_ns == NULL ||
        sweep->results == NULL || sweep->valid == NULL || sweep->ghz == NULL) {
        return BM_ERR_MEMORY;
    }
    for (size_t k = 0; k < count; k++) {
        bm_result_init(&sweep->results[k]);
    }
    sweep->count = count;
    bm_chase_sizes(options->min_bytes, options->max_bytes, sweep->sizes, count);
    sweep_name(options, sweep->name, sizeof sweep->name);
    return BM_OK;
}

// Runs the sweep on a thread of quality of service qos and waits for it.
static bm_status run_thread(const bm_chase_options *options,
                            bm_chase_sweep *sweep, void *buffer,
                            qos_class_t qos)
{
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        return BM_ERR_UNSUPPORTED;
    }
    sweep_job job = {options, sweep, buffer, BM_OK};
    pthread_t thread;
    int failed = pthread_attr_set_qos_class_np(&attr, qos, 0) != 0 ||
                 pthread_create(&thread, &attr, run_sweep, &job) != 0;
    pthread_attr_destroy(&attr);
    if (failed) {
        return BM_ERR_UNSUPPORTED;
    }
    pthread_join(thread, NULL);
    return job.status;
}

// The P sweep's thread asks for the performance cores; the E sweep's also
// marks the process darwin background until it ends, and puts the mark back
// as it found it.
static bm_status run_on_core(const bm_chase_options *options,
                             bm_chase_sweep *sweep, void *buffer)
{
    if (options->core == BM_CHASE_CORE_P) {
        return run_thread(options, sweep, buffer, QOS_CLASS_USER_INTERACTIVE);
    }
    errno = 0;
    int before = getpriority(PRIO_DARWIN_PROCESS, 0);
    if ((before == -1 && errno != 0) ||
        setpriority(PRIO_DARWIN_PROCESS, 0, PRIO_DARWIN_BG) != 0) {
        return BM_ERR_UNSUPPORTED;
    }
    bm_status status = run_thread(options, sweep, buffer, QOS_CLASS_BACKGROUND);
    setpriority(PRIO_DARWIN_PROCESS, 0, before > 0 ? PRIO_DARWIN_BG : 0);
    return status;
}

// Wires the first bytes of buffer, or when mlock refuses, the largest of
// their halves, quarters and so on that it accepts, and returns what it wired.
static uint64_t wire(void *buffer, uint64_t bytes)
{
    uint64_t span = bytes;
    while (span > 0) {
        if (mlock(buffer, (size_t)span) == 0) {
            return span;
        }
        span = span > BM_CHASE_PAGE_BYTES ? span / 2 : 0;
    }
    return 0;
}

bm_status bm_chase_options_check(const bm_chase_options *options)
{
    if (options == NULL) {
        return BM_ERR_ARG;
    }
    bm_status status = check_options(options);
    if (status != BM_OK) {
        return status;
    }
    uint64_t memory = physical_memory();
    if (memory == 0) {
        return BM_ERR_SYSCTL;
    }
    return options->max_bytes > memory ? BM_ERR_RANGE : BM_OK;
}

bm_status bm_cpu_chase_measure(const bm_chase_options *options,
                               bm_chase_sweep *out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    memset(out, 0, sizeof *out);
    bm_status status = bm_chase_options_check(options);
    if (status != BM_OK) {
        return status;
    }

    bm_chase_sweep sweep;
    memset(&sweep, 0, sizeof sweep);
    status = allocate(&sweep, options);
    if (status != BM_OK) {
        bm_chase_sweep_free(&sweep);
        return status;
    }
    size_t bytes = (size_t)sweep.sizes[sweep.count - 1];
    void *buffer = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANON, -1, 0);
    if (buffer == MAP_FAILED) {
        bm_chase_sweep_free(&sweep);
        return BM_ERR_MEMORY;
    }

    sweep.locked_bytes = wire(buffer, bytes);
    status = run_on_core(options, &sweep, buffer);
    if (sweep.locked_bytes > 0) {
        munlock(buffer, (size_t)sweep.locked_bytes);
    }
    munmap(buffer, bytes);
    if (status == BM_OK) {
        status = bm_cache_level_detect(sweep.sizes, sweep.latency_ns,
                                       sweep.ghz, sweep.valid, sweep.count,
                                       sweep.levels, &sweep.level_count,
                                       &sweep.curve);
    }
    for (size_t k = 0; k < sweep.count && status == BM_OK; k++) {
        status = bm_result_add_param(&sweep.results[k], "level",
                                     level_of(&sweep, k));
    }
    if (status == BM_OK) {
        status = attach_details(&sweep);
    }
    if (status != BM_OK) {
        bm_chase_sweep_free(&sweep);
        return status;
    }
    *out = sweep;
    return BM_OK;
}

void bm_chase_sweep_free(bm_chase_sweep *sweep)
{
    if (sweep == NULL) {
        return;
    }
    for (size_t k = 0; k < sweep->count; k++) {
        bm_result_free(&sweep->results[k]);
    }
    free(sweep->results);
    free(sweep->latency_ns);
    free(sweep->sizes);
    free(sweep->valid);
    free(sweep->ghz);
    memset(sweep, 0, sizeof *sweep);
}
