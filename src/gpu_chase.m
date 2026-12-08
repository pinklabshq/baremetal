// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xlocale.h>

#include <baremetal/clocks.h>
#include <baremetal/dispatch.h>
#include <baremetal/gpu_cache.h>
#include <baremetal/timing.h>

#include "json_write.h"

static const char chase_source[] =
    "// SPDX-License-Identifier: Apache-2.0\n"
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct bm_chase_args {\n"
    "    uint start;\n"
    "    uint iters;\n"
    "};\n"
    "\n"
    "kernel void bm_chase(device const uint *chain [[buffer(0)]],\n"
    "                     constant bm_chase_args &args [[buffer(1)]],\n"
    "                     device uint *out [[buffer(2)]])\n"
    "{\n"
    "    uint i = args.start;\n"
    "    for (uint n = 0; n < args.iters; n++) {\n"
    "        i = chain[i];\n"
    "    }\n"
    "    out[0] = i;\n"
    "}\n";

// The kernel's argument block, laid out as bm_chase_args.
typedef struct chase_args {
    uint32_t start;
    uint32_t iters;
} chase_args;

// What the kernel's output holds before each walk: odd, so never the first
// word of a slot, and so never an index a walk can end on.
#define POISON UINT32_MAX

bm_gpu_chase_options bm_gpu_chase_options_default(void)
{
    bm_gpu_chase_options options = {
        .pattern = BM_GPU_CHASE_RANDOM,
        .seed = 1,
        .warmup_ms = 200,
        .min_bytes = BM_GPU_CHASE_MIN_BYTES,
        .max_bytes = BM_GPU_CHASE_DEFAULT_MAX_BYTES,
        .short_steps = BM_GPU_CHASE_SHORT_STEPS,
        .long_steps = BM_GPU_CHASE_LONG_STEPS,
        .samples = 10,
    };
    return options;
}

const char *bm_gpu_chase_pattern_name(bm_gpu_chase_pattern pattern)
{
    switch (pattern) {
    case BM_GPU_CHASE_RANDOM:
        return "random";
    case BM_GPU_CHASE_SEQUENTIAL:
        return "sequential";
    }
    return NULL;
}

const char *bm_gpu_chase_kernel_source(void)
{
    return chase_source;
}

size_t bm_gpu_chase_sizes(uint64_t min_bytes, uint64_t max_bytes,
                          uint64_t *sizes, size_t capacity)
{
    if (sizes == NULL) {
        return 0;
    }
    size_t count = 0;
    for (int k = 0;; k++) {
        double exact = (double)BM_GPU_CHASE_MIN_BYTES *
                       exp2((double)k / BM_GPU_CHASE_POINTS_PER_OCTAVE);
        if (exact > (double)BM_GPU_CHASE_LIMIT_BYTES) {
            break;
        }
        uint64_t size = (uint64_t)llround(exact / BM_GPU_CHASE_SLOT_BYTES) *
                        BM_GPU_CHASE_SLOT_BYTES;
        if (size > max_bytes) {
            break;
        }
        if (size < min_bytes) {
            continue;
        }
        if (count == capacity) {
            return 0;
        }
        sizes[count++] = size;
    }
    return count;
}

// splitmix64: one 64-bit state, every seed a full-period sequence.
static uint64_t next_random(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// A uniform value below bound, rejecting the draws that would favour the low
// values when bound does not divide 2^64.
static uint64_t random_below(uint64_t *state, uint64_t bound)
{
    uint64_t limit = UINT64_MAX - UINT64_MAX % bound;
    uint64_t value;
    do {
        value = next_random(state);
    } while (value >= limit);
    return value % bound;
}

bm_status bm_gpu_chase_build(bm_gpu_chase_pattern pattern, uint64_t seed,
                             uint64_t slots, uint32_t *words)
{
    if (words == NULL || slots < 2 ||
        slots > (1ull << 32) / BM_GPU_CHASE_SLOT_WORDS ||
        bm_gpu_chase_pattern_name(pattern) == NULL) {
        return BM_ERR_ARG;
    }
    if (pattern == BM_GPU_CHASE_SEQUENTIAL) {
        for (uint64_t s = 0; s < slots; s++) {
            words[s * BM_GPU_CHASE_SLOT_WORDS] =
                (uint32_t)(((s + 1) % slots) * BM_GPU_CHASE_SLOT_WORDS);
        }
        return BM_OK;
    }

    // Sattolo's algorithm: swapping each slot only with one below it leaves a
    // single cycle through every slot, where Fisher-Yates would leave several.
    uint32_t *next = malloc(slots * sizeof *next);
    if (next == NULL) {
        return BM_ERR_MEMORY;
    }
    for (uint64_t s = 0; s < slots; s++) {
        next[s] = (uint32_t)s;
    }
    uint64_t state = seed;
    for (uint64_t i = slots - 1; i > 0; i--) {
        uint64_t j = random_below(&state, i);
        uint32_t held = next[i];
        next[i] = next[j];
        next[j] = held;
    }
    for (uint64_t s = 0; s < slots; s++) {
        words[s * BM_GPU_CHASE_SLOT_WORDS] = next[s] * BM_GPU_CHASE_SLOT_WORDS;
    }
    free(next);
    return BM_OK;
}

uint32_t bm_gpu_chase_walk(const uint32_t *words, uint32_t start,
                           uint32_t steps)
{
    uint32_t i = start;
    for (uint32_t n = 0; n < steps; n++) {
        i = words[i];
    }
    return i;
}

bm_status bm_gpu_chase_unroll(const uint32_t *words, uint64_t slots,
                              uint32_t *order, uint64_t *cycle)
{
    if (words == NULL || order == NULL || cycle == NULL || slots < 2) {
        return BM_ERR_ARG;
    }
    uint32_t index = 0;
    uint64_t k = 0;
    do {
        order[k++] = index;
        index = words[index];
    } while (index != 0 && k < slots);
    if (index != 0) {
        return BM_ERR_MISMATCH;
    }
    *cycle = k;
    return BM_OK;
}

bm_status bm_gpu_chase_pair_run(bm_gpu_chase_pair *pair, uint64_t ns[2])
{
    if (pair == NULL || ns == NULL || pair->order == NULL ||
        pair->walk == NULL || pair->cycle == 0) {
        return BM_ERR_ARG;
    }
    uint64_t rank = pair->rank;
    for (size_t s = 0; s < 2; s++) {
        pair->starts[s] = pair->order[rank];
        rank = (rank + pair->steps[s]) % pair->cycle;
        pair->expected[s] = pair->order[rank];
        pair->ends[s] = POISON;
    }
    pair->rank = rank;
    bm_status status = BM_OK;
    for (size_t s = 0; s < 2 && status == BM_OK; s++) {
        status = pair->walk(pair->ctx, pair->starts[s], pair->steps[s], &ns[s],
                            &pair->ends[s]);
    }
    return status;
}

bm_status bm_gpu_chase_steps(uint32_t short_steps, uint32_t long_steps,
                             uint64_t slots, uint32_t steps[2])
{
    if (steps == NULL || short_steps == 0 || long_steps <= short_steps ||
        slots < 2) {
        return BM_ERR_ARG;
    }
    uint64_t s = short_steps;
    uint64_t l = long_steps;
    while (s < slots && 2 * l <= BM_GPU_CHASE_MAX_SCALED_STEPS) {
        s *= 2;
        l *= 2;
    }
    if (s < slots) {
        s = short_steps;
        l = long_steps;
        while (l >= slots) {
            s /= 2;
            l /= 2;
        }
        if (s == 0 || l <= s) {
            return BM_ERR_RANGE;
        }
    }
    steps[0] = (uint32_t)s;
    steps[1] = (uint32_t)l;
    return BM_OK;
}

static bm_status median_of(const bm_samples *samples, double *median)
{
    bm_summary summary;
    bm_status status = bm_summary_compute(samples, &summary);
    if (status == BM_OK) {
        *median = summary.median;
    }
    return status;
}

bm_status bm_gpu_chase_slope(const bm_samples *short_ns,
                             const bm_samples *long_ns, uint32_t short_steps,
                             uint32_t long_steps, double *latency_ns,
                             double *fixed_ns)
{
    if (short_ns == NULL || long_ns == NULL || latency_ns == NULL ||
        fixed_ns == NULL || long_steps <= short_steps) {
        return BM_ERR_ARG;
    }
    double short_median;
    double long_median;
    bm_status status = median_of(short_ns, &short_median);
    if (status == BM_OK) {
        status = median_of(long_ns, &long_median);
    }
    if (status != BM_OK) {
        return status;
    }
    double latency =
        (long_median - short_median) / (double)(long_steps - short_steps);
    *latency_ns = latency;
    *fixed_ns = short_median - latency * (double)short_steps;
    return BM_OK;
}

static int compare_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

// The median of count values, which scratch receives sorted.
static double median_of_values(const double *values, size_t count,
                               double *scratch)
{
    memcpy(scratch, values, count * sizeof *scratch);
    qsort(scratch, count, sizeof *scratch, compare_double);
    return count % 2 == 1 ? scratch[count / 2]
                          : (scratch[count / 2 - 1] + scratch[count / 2]) / 2.0;
}

// Names count levels from both ends: l1 first, dram last, l2 and slc after
// l1, and level<n> for any between slc and dram.
static void name_levels(bm_gpu_cache_level *levels, size_t count)
{
    static const char *const low[] = {"l1", "l2", "slc"};
    for (size_t i = 0; i < count; i++) {
        if (i > 0 && i + 1 == count) {
            snprintf(levels[i].name, sizeof levels[i].name, "dram");
        } else if (i < 3) {
            snprintf(levels[i].name, sizeof levels[i].name, "%s", low[i]);
        } else {
            snprintf(levels[i].name, sizeof levels[i].name, "level%zu", i + 1);
        }
    }
}

bm_status bm_gpu_cache_find_levels(const uint64_t *sizes,
                                   const double *latency_ns, size_t count,
                                   bm_gpu_cache_levels *out, int *level_of)
{
    if (sizes == NULL || latency_ns == NULL || out == NULL || count == 0) {
        return BM_ERR_ARG;
    }
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(latency_ns[i]) || latency_ns[i] <= 0.0) {
            return BM_ERR_NONFINITE;
        }
        if (i > 0 && sizes[i] <= sizes[i - 1]) {
            return BM_ERR_ARG;
        }
    }
    double *scratch = malloc(count * sizeof *scratch);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }

    memset(out, 0, sizeof *out);
    bm_gpu_cache_level *levels = out->levels;
    size_t found = 0;
    size_t first = 0;
    int open = 0;
    for (size_t i = 0; i < count;) {
        if (!open) {
            int settled = i + 1 == count ||
                          latency_ns[i + 1] <=
                              BM_GPU_CACHE_SETTLE_RATIO * latency_ns[i];
            if (settled) {
                open = 1;
                first = i;
            }
            i++;
            continue;
        }
        double plateau = median_of_values(latency_ns + first, i - first,
                                          scratch);
        if (found + 1 < BM_GPU_CACHE_MAX_LEVELS &&
            latency_ns[i] > BM_GPU_CACHE_STEP_RATIO * plateau) {
            bm_gpu_cache_level *level = &levels[found++];
            level->plateau_ns = plateau;
            level->step_bytes = sizes[i - 1];
            level->first_bytes = sizes[first];
            level->last_bytes = sizes[i - 1];
            open = 0;
            continue;
        }
        i++;
    }
    if (open) {
        bm_gpu_cache_level *level = &levels[found++];
        level->plateau_ns =
            median_of_values(latency_ns + first, count - first, scratch);
        level->step_bytes = 0;
        level->first_bytes = sizes[first];
        level->last_bytes = sizes[count - 1];
    }
    free(scratch);
    name_levels(levels, found);
    out->count = found;

    for (size_t i = 0; level_of != NULL && i < count; i++) {
        level_of[i] = -1;
        for (size_t l = 0; l < found; l++) {
            if (sizes[i] >= levels[l].first_bytes &&
                sizes[i] <= levels[l].last_bytes) {
                level_of[i] = (int)l;
            }
        }
    }
    return BM_OK;
}

const bm_gpu_cache_level *bm_gpu_cache_level_named(
    const bm_gpu_cache_levels *levels, const char *name)
{
    for (size_t l = 0; levels != NULL && name != NULL && l < levels->count;
         l++) {
        if (strcmp(levels->levels[l].name, name) == 0) {
            return &levels->levels[l];
        }
    }
    return NULL;
}

// The durations of both walk lengths for every sample of one size, written as
// the result's details.
typedef struct chase_details {
    uint32_t steps[2];
    int64_t *values[2];
    size_t count;
    size_t capacity;
    double tick_ns;
} chase_details;

static void chase_details_free(void *ctx)
{
    chase_details *details = ctx;
    if (details != NULL) {
        free(details->values[0]);
        free(details->values[1]);
        free(details);
    }
}

static chase_details *chase_details_new(const uint32_t steps[2],
                                        size_t capacity, double tick_ns)
{
    chase_details *details = calloc(1, sizeof *details);
    if (details == NULL) {
        return NULL;
    }
    details->capacity = capacity;
    details->tick_ns = tick_ns;
    for (size_t s = 0; s < 2; s++) {
        details->steps[s] = steps[s];
        details->values[s] = calloc(capacity, sizeof *details->values[s]);
        if (details->values[s] == NULL) {
            chase_details_free(details);
            return NULL;
        }
    }
    return details;
}

static int64_t series_min(const chase_details *details, size_t s)
{
    int64_t smallest = details->count > 0 ? details->values[s][0] : 0;
    for (size_t i = 1; i < details->count; i++) {
        if (details->values[s][i] < smallest) {
            smallest = details->values[s][i];
        }
    }
    return smallest;
}

static bm_status write_step_key(FILE *out, const chase_details *details,
                                size_t s, int indent, int level)
{
    char key[16];
    snprintf(key, sizeof key, "%" PRIu32, details->steps[s]);
    return bm_json_write_name(out, indent, level, key);
}

static bm_status chase_details_write(FILE *out, const void *ctx, int indent,
                                     int depth)
{
    const chase_details *details = ctx;
    int level = depth + 1;

    BM_WRITE(fputs("{\n", out));
    bm_status status = bm_json_write_name(out, indent, level, "gpu_ns");
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("{\n", out));
    for (size_t s = 0; s < 2; s++) {
        status = write_step_key(out, details, s, indent, level + 1);
        if (status != BM_OK) {
            return status;
        }
        BM_WRITE(fputs("[\n", out));
        for (size_t i = 0; i < details->count; i++) {
            status = bm_json_write_indent(out, indent, level + 2);
            if (status != BM_OK) {
                return status;
            }
            BM_WRITE(fprintf(out, "%" PRId64 "%s", details->values[s][i],
                             i + 1 == details->count ? "\n" : ",\n"));
        }
        status = bm_json_write_indent(out, indent, level + 1);
        if (status != BM_OK) {
            return status;
        }
        BM_WRITE(fputs("]", out));
        status = bm_json_write_end(out, s == 1);
        if (status != BM_OK) {
            return status;
        }
    }
    status = bm_json_write_indent(out, indent, level);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("},\n", out));

    status = bm_json_write_name(out, indent, level, "min_region_ticks");
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("{\n", out));
    for (size_t s = 0; s < 2; s++) {
        status = write_step_key(out, details, s, indent, level + 1);
        if (status == BM_OK) {
            status = bm_json_write_double(
                out, (double)series_min(details, s) / details->tick_ns);
        }
        if (status == BM_OK) {
            status = bm_json_write_end(out, s == 1);
        }
        if (status != BM_OK) {
            return status;
        }
    }
    status = bm_json_write_indent(out, indent, level);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}\n", out));
    status = bm_json_write_indent(out, indent, depth);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return BM_OK;
}

// Everything one size's workload needs, and what it keeps beside the samples.
typedef struct chase_run {
    __unsafe_unretained id<MTLCommandQueue> queue;
    __unsafe_unretained id<MTLComputePipelineState> pipeline;
    __unsafe_unretained id<MTLBuffer> chain;
    __unsafe_unretained id<MTLBuffer> out;
    bm_gpu_chase_pair pair;
    uint32_t end_index;
    uint32_t expected_end_index;
    uint32_t warmup;
    uint64_t calls;
    uint64_t errors;
    uint64_t size;
    bm_status failure;
    char *message;
    size_t message_size;
    chase_details *details;
} chase_run;

// Walks steps from start in a command buffer of its own and reports the GPU's
// duration and the index it ended on.
static bm_status walk(void *ctx, uint32_t start, uint32_t steps, uint64_t *ns,
                      uint32_t *end)
{
    chase_run *run = ctx;
    @autoreleasepool {
        id<MTLCommandBuffer> buffer = [run->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
        if (buffer == nil || encoder == nil) {
            return BM_ERR_METAL;
        }
        chase_args args = {start, steps};
        uint32_t *out = run->out.contents;
        out[0] = POISON;
        [encoder setComputePipelineState:run->pipeline];
        [encoder setBuffer:run->chain offset:0 atIndex:0];
        [encoder setBytes:&args length:sizeof args atIndex:1];
        [encoder setBuffer:run->out offset:0 atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [encoder endEncoding];

        bm_gpu_timing timing;
        bm_status status = bm_gpu_time(buffer, &timing);
        *ns = timing.gpu_ns;
        *end = out[0];
        return status;
    }
}

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message != NULL && message_size > 0) {
        snprintf(message, message_size, "%s", text);
    }
}

// One attempt at a sample: bm_gpu_chase_pair_run's two walks on the GPU, and
// their ends checked against the host's copy of the chain once both are done.
static bm_status attempt(chase_run *run, uint64_t ns[2])
{
    bm_gpu_chase_pair *pair = &run->pair;
    bm_status status = bm_gpu_chase_pair_run(pair, ns);
    if (status == BM_ERR_METAL) {
        return status;
    }
    if (status != BM_OK) {
        snprintf(run->message, run->message_size,
                 "size %" PRIu64 ": a command buffer failed", run->size);
        return BM_ERR_GPU;
    }
    run->end_index = pair->ends[1];
    run->expected_end_index = pair->expected[1];
    for (size_t s = 0; s < 2; s++) {
        if (pair->ends[s] != pair->expected[s]) {
            snprintf(run->message, run->message_size,
                     "size %" PRIu64 ": a walk of %" PRIu32
                     " steps from %" PRIu32 " ended at %" PRIu32
                     " on the GPU and at %" PRIu32 " on the host",
                     run->size, pair->steps[s], pair->starts[s],
                     pair->ends[s], pair->expected[s]);
            return BM_ERR_MISMATCH;
        }
    }
    return BM_OK;
}

static bm_status chase_sample(void *ctx, uint64_t *ns)
{
    chase_run *run = ctx;
    uint64_t durations[2] = {0, 0};
    bm_status status = BM_OK;
    for (int tries = 0; tries < BM_GPU_CHASE_ATTEMPTS; tries++) {
        status = attempt(run, durations);
        if (status == BM_OK || status == BM_ERR_METAL) {
            break;
        }
        run->errors++;
    }
    if (status != BM_OK) {
        run->failure = status;
        return status;
    }

    uint64_t call = run->calls++;
    if (call >= run->warmup) {
        size_t index = (size_t)(call - run->warmup);
        if (index >= run->details->capacity) {
            return BM_ERR_RANGE;
        }
        run->details->values[0][index] = (int64_t)durations[0];
        run->details->values[1][index] = (int64_t)durations[1];
        run->details->count = index + 1;
    }
    *ns = durations[1];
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

static bm_status series_samples(const chase_details *details, size_t s,
                                bm_samples *out)
{
    for (size_t i = 0; i < details->count; i++) {
        int64_t v = details->values[s][i];
        bm_status status = bm_samples_push(out, v > 0 ? (uint64_t)v : 0);
        if (status != BM_OK) {
            return status;
        }
    }
    return BM_OK;
}

// The slope through the two series' medians.
static bm_status details_slope(const chase_details *details, double *latency,
                               double *fixed)
{
    bm_samples short_ns = {NULL, 0, 0};
    bm_samples long_ns = {NULL, 0, 0};
    bm_status status = series_samples(details, 0, &short_ns);
    if (status == BM_OK) {
        status = series_samples(details, 1, &long_ns);
    }
    if (status == BM_OK) {
        status = bm_gpu_chase_slope(&short_ns, &long_ns, details->steps[0],
                                    details->steps[1], latency, fixed);
    }
    bm_samples_free(&short_ns);
    bm_samples_free(&long_ns);
    return status;
}

static bm_status describe(bm_result *result, const bm_gpu_chase_options *options,
                          const chase_run *run, uint64_t settle_ns,
                          double *latency)
{
    const chase_details *details = run->details;
    double fixed = 0.0;
    bm_dispatch_drift drift;
    bm_status status = details_slope(details, latency, &fixed);
    if (status == BM_OK) {
        status = bm_dispatch_drift_compute(&result->samples, &drift);
    }
    char steps[32];
    snprintf(steps, sizeof steps, "%" PRIu32 ",%" PRIu32, run->pair.steps[0],
             run->pair.steps[1]);
    int64_t shortest = series_min(details, 0);
    int64_t other = series_min(details, 1);
    if (other < shortest) {
        shortest = other;
    }

    if (status == BM_OK) {
        status = bm_result_add_param(result, "clock", "mach_absolute_time");
    }
    if (status == BM_OK) {
        status = bm_result_add_param(
            result, "pattern", bm_gpu_chase_pattern_name(options->pattern));
    }
    if (status == BM_OK) {
        status = add_u64(result, "seed", options->seed);
    }
    if (status == BM_OK) {
        status = add_u64(result, "size_bytes", run->size);
    }
    if (status == BM_OK) {
        status = add_u64(result, "slots", run->size / BM_GPU_CHASE_SLOT_BYTES);
    }
    if (status == BM_OK) {
        status = add_u64(result, "slot_bytes", BM_GPU_CHASE_SLOT_BYTES);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "steps", steps);
    }
    if (status == BM_OK) {
        status = add_u64(result, "warmup_ms", options->warmup_ms);
    }
    if (status == BM_OK) {
        status = add_u64(result, "settle_ns", settle_ns);
    }
    if (status == BM_OK) {
        status = add_double(result, "latency_ns", *latency);
    }
    if (status == BM_OK) {
        status = add_double(result, "fixed_ns", fixed);
    }
    if (status == BM_OK) {
        status = add_u64(result, "end_index", run->end_index);
    }
    if (status == BM_OK) {
        status = add_u64(result, "expected_end_index", run->expected_end_index);
    }
    if (status == BM_OK) {
        status = add_u64(result, "errors", run->errors);
    }
    if (status == BM_OK) {
        status = add_double(result, "min_region_ticks",
                            (double)shortest / details->tick_ns);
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
    return status;
}

// Runs the chase at the run's current chain until warmup_ms has passed, so the
// GPU's clock has risen before the first timed walk.
static bm_status settle(chase_run *run, uint32_t warmup_ms, uint64_t *elapsed)
{
    uint64_t start = bm_cpu_now_ns();
    uint64_t limit = (uint64_t)warmup_ms * 1000000u;
    *elapsed = 0;
    while (*elapsed < limit) {
        uint64_t ns[2];
        bm_status status = attempt(run, ns);
        if (status != BM_OK) {
            return status;
        }
        *elapsed = bm_cpu_now_ns() - start;
    }
    return BM_OK;
}

static bm_status measure_size(chase_run *run,
                              const bm_gpu_chase_options *options,
                              const bm_timer_test *test, uint64_t settle_ns,
                              bm_result *result, double *latency)
{
    double tick_ns = test->clocks[BM_CLOCK_ABSOLUTE].tick_ns;
    run->calls = 0;
    run->errors = 0;
    run->warmup = 1;
    run->failure = BM_OK;
    run->details = chase_details_new(run->pair.steps, options->samples, tick_ns);
    if (run->details == NULL) {
        return BM_ERR_MEMORY;
    }

    char name[64];
    snprintf(name, sizeof name, "gpu.chase.%s.%" PRIu64,
             bm_gpu_chase_pattern_name(options->pattern), run->size);
    bm_run_policy policy = {
        .warmup = run->warmup,
        .min_samples = options->samples,
        .min_duration_ns = 0,
        .max_samples = options->samples,
    };
    bm_status status =
        bm_run_samples(name, &policy, chase_sample, run, test, result);
    if (status == BM_OK) {
        status = describe(result, options, run, settle_ns, latency);
        if (status == BM_OK) {
            bm_attachment details = {"details", chase_details_write,
                                     run->details, chase_details_free};
            status = bm_result_attach(result, &details);
        }
        if (status != BM_OK) {
            bm_result_free(result);
        }
    }
    if (status != BM_OK) {
        chase_details_free(run->details);
    }
    run->details = NULL;
    return status;
}

// Checks the range against what Metal and the index width allow.
static bm_status check_range(id<MTLDevice> device, uint64_t max_bytes,
                             char *message, size_t message_size)
{
    char text[160];
    uint64_t working_set = device.recommendedMaxWorkingSetSize;
    if (max_bytes > working_set) {
        snprintf(text, sizeof text,
                 "%" PRIu64 " bytes exceeds the recommended working set of %"
                 PRIu64 " bytes",
                 max_bytes, working_set);
    } else if (max_bytes > device.maxBufferLength) {
        snprintf(text, sizeof text,
                 "%" PRIu64 " bytes exceeds the largest buffer, %" PRIu64
                 " bytes",
                 max_bytes, (uint64_t)device.maxBufferLength);
    } else if (max_bytes > BM_GPU_CHASE_LIMIT_BYTES) {
        snprintf(text, sizeof text,
                 "%" PRIu64 " bytes exceeds the %llu bytes 32-bit indices reach",
                 max_bytes, BM_GPU_CHASE_LIMIT_BYTES);
    } else {
        return BM_OK;
    }
    set_message(message, message_size, text);
    return BM_ERR_RANGE;
}

static bm_status sweep(id<MTLDevice> device,
                       const bm_gpu_chase_options *options,
                       const uint64_t *sizes, size_t size_count,
                       const bm_timer_test *test, bm_result *results,
                       double *latencies, char *message, size_t message_size)
{
    NSError *error = nil;
    NSString *source = [NSString stringWithUTF8String:chase_source];
    id<MTLLibrary> library = [device newLibraryWithSource:source
                                                  options:nil
                                                    error:&error];
    id<MTLFunction> function = [library newFunctionWithName:@"bm_chase"];
    id<MTLComputePipelineState> pipeline =
        function == nil ? nil
                        : [device newComputePipelineStateWithFunction:function
                                                                error:&error];
    if (pipeline == nil) {
        const char *text = error != nil ? error.localizedDescription.UTF8String
                                        : NULL;
        set_message(message, message_size,
                    text != NULL ? text : "Metal refused the chase kernel");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLBuffer> chain =
        [device newBufferWithLength:(NSUInteger)sizes[size_count - 1]
                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [device newBufferWithLength:sizeof(uint32_t)
                                            options:MTLResourceStorageModeShared];
    if (queue == nil || chain == nil || out == nil) {
        set_message(message, message_size,
                    "Metal refused a queue or a buffer");
        return BM_ERR_METAL;
    }
    uint32_t *order =
        malloc(sizes[size_count - 1] / BM_GPU_CHASE_SLOT_BYTES * sizeof *order);
    if (order == NULL) {
        return BM_ERR_MEMORY;
    }

    chase_run run = {
        .queue = queue,
        .pipeline = pipeline,
        .chain = chain,
        .out = out,
        .pair = {.order = order, .walk = walk},
        .message = message,
        .message_size = message_size,
    };
    run.pair.ctx = &run;
    uint64_t settle_ns = 0;
    for (size_t i = 0; i < size_count; i++) {
        run.size = sizes[i];
        bm_status status =
            bm_gpu_chase_steps(options->short_steps, options->long_steps,
                               sizes[i] / BM_GPU_CHASE_SLOT_BYTES, run.pair.steps);
        if (status == BM_OK) {
            status = bm_gpu_chase_build(options->pattern, options->seed,
                                        sizes[i] / BM_GPU_CHASE_SLOT_BYTES,
                                        chain.contents);
        }
        if (status == BM_OK) {
            status = bm_gpu_chase_unroll(chain.contents,
                                         sizes[i] / BM_GPU_CHASE_SLOT_BYTES,
                                         order, &run.pair.cycle);
            run.pair.rank = 0;
            if (status != BM_OK) {
                char text[160];
                snprintf(text, sizeof text,
                         "size %" PRIu64 ": the chain does not return to its "
                         "start",
                         sizes[i]);
                set_message(message, message_size, text);
            }
        }
        if (status == BM_OK && i == 0 && options->warmup_ms > 0) {
            status = settle(&run, options->warmup_ms, &settle_ns);
        }
        if (status == BM_OK) {
            status = measure_size(&run, options, test, settle_ns, &results[i],
                                  &latencies[i]);
            if (status == BM_OK &&
                !(isfinite(latencies[i]) && latencies[i] > 0.0)) {
                char text[160];
                snprintf(text, sizeof text,
                         "size %" PRIu64 ": the long walk took no longer than "
                         "the short one (latency_ns=%g)",
                         sizes[i], latencies[i]);
                set_message(message, message_size, text);
                bm_result_free(&results[i]);
                status = BM_ERR_NONFINITE;
            }
        }
        if (status != BM_OK) {
            for (size_t r = 0; r < i; r++) {
                bm_result_free(&results[r]);
            }
            free(order);
            return status;
        }
    }
    free(order);
    return BM_OK;
}

static bm_status add_levels(bm_result *results, const uint64_t *sizes,
                            const double *latencies, size_t count,
                            bm_gpu_cache_levels *levels)
{
    int *level_of = calloc(count, sizeof *level_of);
    if (level_of == NULL) {
        return BM_ERR_MEMORY;
    }
    bm_status status =
        bm_gpu_cache_find_levels(sizes, latencies, count, levels, level_of);
    for (size_t i = 0; status == BM_OK && i < count; i++) {
        const char *name =
            level_of[i] < 0 ? "transition" : levels->levels[level_of[i]].name;
        status = bm_result_add_param(&results[i], "level", name);
    }
    free(level_of);
    return status;
}

bm_status bm_gpu_chase_measure(const bm_gpu_chase_options *options,
                               bm_result *results, size_t *count,
                               bm_gpu_cache_levels *levels, char *message,
                               size_t message_size)
{
    if (options == NULL || results == NULL || count == NULL ||
        bm_gpu_chase_pattern_name(options->pattern) == NULL ||
        options->samples < BM_GPU_CHASE_MIN_SAMPLES || options->short_steps == 0 ||
        options->long_steps <= options->short_steps) {
        return BM_ERR_ARG;
    }
    *count = 0;
    set_message(message, message_size, "");

    // Sizes past BM_GPU_CHASE_LIMIT_BYTES are refused below, once the device
    // says how much it can hold, so they are not counted here.
    uint64_t sizes[BM_GPU_CHASE_MAX_SIZES];
    uint64_t top = options->max_bytes < BM_GPU_CHASE_LIMIT_BYTES
                       ? options->max_bytes
                       : BM_GPU_CHASE_LIMIT_BYTES;
    size_t size_count = bm_gpu_chase_sizes(options->min_bytes, top, sizes,
                                           BM_GPU_CHASE_MAX_SIZES);
    if (size_count == 0) {
        set_message(message, message_size, "no size lies in the range");
        return BM_ERR_ARG;
    }
    for (size_t i = 0; i < size_count; i++) {
        uint32_t steps[2];
        if (bm_gpu_chase_steps(options->short_steps, options->long_steps,
                               sizes[i] / BM_GPU_CHASE_SLOT_BYTES,
                               steps) != BM_OK) {
            char text[160];
            snprintf(text, sizeof text,
                     "size %" PRIu64 ": no walk lengths from %" PRIu32
                     ",%" PRIu32 " keep the long walk within the chain",
                     sizes[i], options->short_steps, options->long_steps);
            set_message(message, message_size, text);
            return BM_ERR_ARG;
        }
    }

    bm_gpu_cache_levels found;
    double latencies[BM_GPU_CHASE_MAX_SIZES];
    bm_status status;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_message(message, message_size,
                        "this machine has no Metal device");
            return BM_ERR_METAL;
        }
        status = check_range(device, options->max_bytes, message,
                             message_size);
        if (status != BM_OK) {
            return status;
        }
        for (size_t i = 0; i < size_count; i++) {
            bm_result_init(&results[i]);
        }

        bm_timer_test test;
        status = bm_timer_measure(&test, NULL);
        if (status == BM_OK) {
            status = bm_timer_measure_gpu(&test, message, message_size);
        }
        if (status == BM_OK) {
            status = sweep(device, options, sizes, size_count, &test, results,
                           latencies, message, message_size);
        }
    }
    if (status != BM_OK) {
        return status;
    }
    status = add_levels(results, sizes, latencies, size_count, &found);
    if (status != BM_OK) {
        for (size_t i = 0; i < size_count; i++) {
            bm_result_free(&results[i]);
        }
        return status;
    }
    if (levels != NULL) {
        *levels = found;
    }
    *count = size_count;
    return BM_OK;
}

bm_status bm_gpu_chase_power_state(const bm_result *result,
                                   bm_gpu_power_state *out)
{
    if (result == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    // bm_clocks_attach stores a copy of the snapshot as the attachment's
    // context, so a result the run filled carries one here.
    const bm_clock_snapshot *snapshot = NULL;
    for (size_t a = 0; a < result->attachment_count; a++) {
        if (strcmp(result->attachments[a].key, "clocks") == 0) {
            snapshot = result->attachments[a].ctx;
        }
    }
    if (snapshot == NULL || !snapshot->has_gpu_residency ||
        !snapshot->has_gpu_energy || snapshot->gpu_state_count == 0) {
        return BM_ERR_EMPTY;
    }
    uint64_t total = 0;
    size_t busiest = 0;
    for (size_t s = 0; s < snapshot->gpu_state_count; s++) {
        total += snapshot->gpu_states[s].residency_ns;
        if (snapshot->gpu_states[s].residency_ns >
            snapshot->gpu_states[busiest].residency_ns) {
            busiest = s;
        }
    }
    if (total == 0) {
        return BM_ERR_EMPTY;
    }
    out->gpu_w = snapshot->gpu_w;
    snprintf(out->state, sizeof out->state, "%s",
             snapshot->gpu_states[busiest].name);
    out->state_share =
        (double)snapshot->gpu_states[busiest].residency_ns / (double)total;
    return BM_OK;
}
