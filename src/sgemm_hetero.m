// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gemm_plan.h"
#include "gpu_gemm.h"
#include "sgemm_hetero.h"

#include <baremetal/sme.h>
#include <baremetal/timing.h>

// How much of a fresh measurement a rate keeps against the one before it. The
// halves interfere with each other and with whatever else the machine runs, so
// one call's times are noisy; a half of the new reading settles in about three
// calls.
#define BM_HETERO_RATE_WEIGHT 0.5

// Jump factor at which a faster rate or shorter dispatch latency replaces a
// stale smoothed estimate directly, so recovery from a cold GPU P-state takes
// one call rather than five.
#define BM_HETERO_SNAP_RATIO 1.35

// Upper bound on per-call dispatch launch or wake latency samples folded into
// the split-balance overhead estimate, filtering OS preemption spikes.
#define BM_HETERO_OVERHEAD_CAP_NS 2000000ull

// Flops below which the CPU half alone finishes the whole product before the
// GPU half's command buffer is dispatched and joined, for the shapes whose seed
// leaves it no rows. Measured at 2*m*n*k of 1.05e6, where the CPU half is 30x to
// 1 900x faster than the GPU half, and 33.6e6, where a float CPU half is 14%
// slower and an int8 one 2.8x faster: so the float cut sits under that product
// and the int8 cut above it.
#define BM_HETERO_CPU_ONLY_FLOPS 1.0e7
#define BM_HETERO_CPU_ONLY_FLOPS_I8 3.5e7

// How long a call waits for the GPU half to finish before it reports a
// failure: a matrix product of this size finishes in milliseconds.
#define BM_HETERO_JOIN_TIMEOUT_MS 60000

// Pipelines cached per engine, keyed by tile and kernel variant.
#define BM_HETERO_PIPELINE_CACHE 32

typedef struct hetero_pipeline_entry {
    bm_gemm_tile tile;
    unsigned variant;
    id<MTLComputePipelineState> pipeline;
} hetero_pipeline_entry;

struct bm_hetero {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    hetero_pipeline_entry pipelines[BM_HETERO_PIPELINE_CACHE];
    size_t pipeline_count;
    id<MTLComputePipelineState> small_pipeline;
    int small_built;
    id<MTLComputePipelineState> reduce_pipeline;
    int reduce_built;
    id<MTLBuffer> scratch;
    size_t scratch_bytes;
    bm_gemm_tile tile;
    bm_gemm_dtype dtype;
    uint32_t element_bytes;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    // The event value of the call in flight, which rises by one per call that
    // dispatches.
    uint64_t signal;
    bm_hetero_cpu_gemm cpu;
    bm_hetero_cpu_hgemm cpu_f16;
    bm_hetero_cpu_bfgemm cpu_bf16;
    bm_hetero_cpu_igemm cpu_i8_i32;
    bm_hetero_cpu_igemm_f32 cpu_i8_f32;
    void *cpu_ctx;
    // Nanoseconds of one system counter tick.
    double tick_ns;
    // Flops per nanosecond each half measured with the other one running.
    double gpu_rate;
    double cpu_rate;
    // Smoothed GPU commit-to-start and completion-to-wake overhead, in ns, so
    // the balance equates host completion times rather than bare kernel times.
    double gpu_launch_ns;
    double gpu_wake_ns;
    // Balanced GPU calls measured so far, gating zero-GPU fallback until the
    // GPU has warmed past its cold P-state launch latency.
    uint32_t gpu_calls;
    // Rows the next balanced call gives the GPU.
    uint32_t split;
};

// GPUStartTime and GPUEndTime are seconds of the mach_absolute_time clock, so
// rounding them to the nearest nanosecond lands them on the same scale as
// bm_cpu_now_ns, which rounds the same way.
static uint64_t host_seconds_ns(CFTimeInterval seconds)
{
    return seconds > 0.0 ? (uint64_t)llround(seconds * 1e9) : 0;
}

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message != NULL && message_size > 0) {
        snprintf(message, message_size, "%s", text);
    }
}

bm_status bm_hetero_cpu_sme(void *ctx, uint32_t rows, uint32_t n, uint32_t k,
                            const float *a, const float *b, float *c)
{
    if (!bm_sme_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    uint32_t threads = ctx != NULL ? *(const uint32_t *)ctx : 0u;
    return bm_sme_sgemm(rows, n, k, a, b, c, threads);
}

bm_status bm_hetero_cpu_sme_f16(void *ctx, uint32_t rows, uint32_t n,
                                uint32_t k, const uint16_t *a,
                                const uint16_t *b, uint16_t *c)
{
    if (!bm_sme_f16_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    uint32_t threads = ctx != NULL ? *(const uint32_t *)ctx : 0u;
    return bm_sme_hgemm(rows, n, k, a, b, c, threads);
}

bm_status bm_hetero_cpu_sme_bf16(void *ctx, uint32_t rows, uint32_t n,
                                 uint32_t k, const uint16_t *a,
                                 const uint16_t *b, uint16_t *c)
{
    if (!bm_sme_bf16_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    uint32_t threads = ctx != NULL ? *(const uint32_t *)ctx : 0u;
    return bm_sme_bfgemm(rows, n, k, a, b, c, threads);
}

bm_status bm_hetero_cpu_sme_i8_i32(void *ctx, uint32_t rows, uint32_t n,
                                   uint32_t k, const int8_t *a, const int8_t *b,
                                   int32_t *c)
{
    if (!bm_sme_i8_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    uint32_t threads = ctx != NULL ? *(const uint32_t *)ctx : 0u;
    return bm_sme_igemm(rows, n, k, a, b, c, threads);
}

bm_status bm_hetero_cpu_sme_i8_f32(void *ctx, uint32_t rows, uint32_t n,
                                   uint32_t k, const int8_t *a, const int8_t *b,
                                   float *c)
{
    if (!bm_sme_i8_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    uint32_t threads = ctx != NULL ? *(const uint32_t *)ctx : 0u;
    return bm_sme_igemm_f32(rows, n, k, a, b, c, threads);
}

// The band of block rows the engine walks before it moves to the next band of
// rows. A wider band lets the threadgroups in flight share more of A and B
// through the caches, which cuts the DRAM traffic the GPU half asks for and
// leaves bandwidth for the half the CPU is computing at the same time: at
// 4096^3 a band of four holds ~10.06 TFLOPS and 140 GB/s of triad headroom
// against 9.51 TFLOPS / 89 GB/s at a band of one, and beats bands of 8 and 16
// at 8192^3 by 2.5 to 18.4 percent.
#define BM_HETERO_BAND 4u

// The tile the engine runs when its caller names none.
static bm_gemm_tile default_tile(uint32_t m, uint32_t n, uint32_t k,
                                 uint32_t element_bytes)
{
    bm_gemm_tile tile = bm_gemm_choose(m, n, k, element_bytes);
    uint32_t rows = (m + tile.bm - 1) / tile.bm;
    if (tile.swizzle < BM_HETERO_BAND && rows >= BM_HETERO_BAND) {
        tile.swizzle = BM_HETERO_BAND;
    }
    return tile;
}

// The rows of the shape that a whole number of GPU block rows covers.
static uint32_t whole_blocks(const bm_hetero *hetero)
{
    return (hetero->m / hetero->tile.bm) * hetero->tile.bm;
}

// The CPU half the engine was given, if it has one.
static int cpu_half_present(const bm_hetero *hetero)
{
    switch (hetero->dtype) {
    case BM_GEMM_F32:
        return hetero->cpu != NULL;
    case BM_GEMM_F16:
        return hetero->cpu_f16 != NULL;
    case BM_GEMM_BF16:
        return hetero->cpu_bf16 != NULL;
    case BM_GEMM_I8_I32:
        return hetero->cpu_i8_i32 != NULL;
    case BM_GEMM_I8_F32:
        return hetero->cpu_i8_f32 != NULL;
    }
    return 0;
}

// The rows the seed gives the GPU for a shape of m rows on a bm-row tile.
static uint32_t seed_rows(uint32_t m, uint32_t bm, double frac)
{
    uint32_t whole = (m / bm) * bm;
    if (whole == 0) {
        return m;
    }
    uint32_t rows = (uint32_t)((double)m * frac / bm + 0.5) * bm;
    if (rows < bm) {
        rows = bm;
    }
    return rows < whole ? rows : whole;
}

// The share of the rows the seed gives the GPU: half for int8 (where CPU SMOPA
// and GPU half MMA run at nearly equal rates) and two rows in three for float
// precisions.
static double seed_frac(bm_gemm_dtype dtype)
{
    return (dtype == BM_GEMM_I8_I32 || dtype == BM_GEMM_I8_F32) ? 0.5
                                                               : (2.0 / 3.0);
}

// The rate the CPU half has to beat to earn rows: flops below which it finishes
// the whole product before the GPU half's command buffer is dispatched and
// joined. Measured on this machine at 2*m*n*k of 1.05e6 (CPU half 30x-1 900x
// faster) and 33.6e6 (float CPU half 14% slower, int8 CPU half 2.8x faster), so
// the float cut sits under that product and the int8 one above it.
static double cpu_only_flops(bm_gemm_dtype dtype)
{
    return (dtype == BM_GEMM_I8_I32 || dtype == BM_GEMM_I8_F32)
               ? BM_HETERO_CPU_ONLY_FLOPS_I8
               : BM_HETERO_CPU_ONLY_FLOPS;
}

// True for a product the engine can never balance: the seed rounds the split up
// to whole block rows and that is every row when the shape is one block row or
// fewer, so no call ever measures the CPU half, rebalance never runs, and the
// rows stay on the GPU for good. Also asks that the product be small enough for
// the CPU half to beat the dispatch, which is what makes the CPU-only route the
// faster one and not merely the unmeasured one.
static int cpu_only_shape(const bm_hetero *hetero)
{
    double flops = 2.0 * (double)hetero->m * (double)hetero->n *
                   (double)hetero->k;
    if (flops >= cpu_only_flops(hetero->dtype)) {
        return 0;
    }
    return seed_rows(hetero->m, hetero->tile.bm, seed_frac(hetero->dtype)) ==
           hetero->m;
}

// The rows a balanced call gives the GPU: none when the CPU half alone finishes
// the product before the GPU half can be dispatched for it.
static uint32_t balanced_split(const bm_hetero *hetero)
{
    if (cpu_half_present(hetero) && cpu_only_shape(hetero)) {
        return 0;
    }
    return hetero->split;
}

// The split a first call takes, so one call measures both halves and the ones
// after it can balance.
static uint32_t seed_split(const bm_hetero *hetero)
{
    if (cpu_half_present(hetero) && cpu_only_shape(hetero)) {
        return 0;
    }
    return seed_rows(hetero->m, hetero->tile.bm,
                     seed_frac(hetero->dtype));
}

static void update_rate(double *rate, uint64_t flops, uint64_t ns)
{
    if (ns == 0 || flops == 0) {
        return;
    }
    double measured = (double)flops / (double)ns;
    if (*rate <= 0.0 || measured > BM_HETERO_SNAP_RATIO * *rate) {
        *rate = measured;
    } else {
        *rate = (1.0 - BM_HETERO_RATE_WEIGHT) * *rate +
                BM_HETERO_RATE_WEIGHT * measured;
    }
}

static void update_latency(double *latency, uint64_t ns)
{
    if (ns == 0 || ns >= BM_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    double measured = (double)ns;
    if (*latency <= 0.0 || measured * BM_HETERO_SNAP_RATIO < *latency) {
        *latency = measured;
    } else {
        *latency = (1.0 - BM_HETERO_RATE_WEIGHT) * *latency +
                   BM_HETERO_RATE_WEIGHT * measured;
    }
}

// Moves the split to where the two halves finish on the host together.
static void rebalance(bm_hetero *hetero)
{
    if (hetero->gpu_rate <= 0.0 || hetero->cpu_rate <= 0.0) {
        return;
    }
    uint32_t whole = whole_blocks(hetero);
    if (whole == 0) {
        return;
    }
    double share = hetero->gpu_rate / (hetero->gpu_rate + hetero->cpu_rate);
    double target_rows = (double)hetero->m * share;
    double overhead = hetero->gpu_launch_ns + hetero->gpu_wake_ns;
    if (overhead > 0.0) {
        double flops_per_row = 2.0 * (double)hetero->n * (double)hetero->k;
        double eff_rate =
            (hetero->gpu_rate * hetero->cpu_rate) /
            (hetero->gpu_rate + hetero->cpu_rate);
        double shift = overhead * eff_rate / flops_per_row;
        target_rows = target_rows > shift ? target_rows - shift : 0.0;
    }
    double blocks = floor(target_rows / (double)hetero->tile.bm + 0.5);
    uint32_t rows = (uint32_t)blocks * hetero->tile.bm;
    if (rows < hetero->tile.bm && hetero->gpu_calls < 2) {
        rows = hetero->tile.bm;
    }
    hetero->split = rows < whole ? rows : whole;
}

static id<MTLComputePipelineState>
pipeline_for(bm_hetero *hetero, const bm_gemm_tile *tile, unsigned variant,
             char *message, size_t message_size)
{
    for (size_t i = 0; i < hetero->pipeline_count; i++) {
        if (hetero->pipelines[i].variant == variant &&
            memcmp(&hetero->pipelines[i].tile, tile, sizeof *tile) == 0) {
            return hetero->pipelines[i].pipeline;
        }
    }
    id<MTLComputePipelineState> pipeline =
        bm_gemm_pipeline_dtype(hetero->device, tile, hetero->dtype, variant,
                               message, message_size);
    if (pipeline != nil && hetero->pipeline_count < BM_HETERO_PIPELINE_CACHE) {
        hetero->pipelines[hetero->pipeline_count].tile = *tile;
        hetero->pipelines[hetero->pipeline_count].variant = variant;
        hetero->pipelines[hetero->pipeline_count].pipeline = pipeline;
        hetero->pipeline_count++;
    }
    return pipeline;
}

static bm_status
prepare_gpu_plan(bm_hetero *hetero, uint32_t gpu_rows, bm_gemm_plan *plan,
                 id<MTLComputePipelineState> __strong pipelines[BM_GEMM_PASS_MAX],
                 char *message, size_t message_size)
{
    bm_status status =
        bm_gemm_plan_make(gpu_rows, hetero->n, hetero->k, &hetero->tile,
                          hetero->element_bytes, plan);
    if (status != BM_OK) {
        set_message(message, message_size,
                    "the matrix product is not one the tile kernel can index");
        return status;
    }
    for (uint32_t p = 0; p < plan->pass_count; p++) {
        if (plan->small) {
            if (!hetero->small_built) {
                hetero->small_pipeline = bm_gemm_small_pipeline(
                    hetero->device, message, message_size);
                if (hetero->small_pipeline != nil) {
                    hetero->small_built = 1;
                }
            }
            pipelines[p] = hetero->small_pipeline;
        } else {
            const bm_gemm_pass *pass = &plan->passes[p];
            unsigned variant =
                bm_gemm_pass_variant_dtype(plan, pass, hetero->dtype);
            pipelines[p] = pipeline_for(hetero, &pass->tile, variant, message,
                                        message_size);
        }
        if (pipelines[p] == nil) {
            return BM_ERR_METAL;
        }
    }
    size_t scratch_bytes = bm_gemm_scratch_bytes(plan);
    if (scratch_bytes > 0) {
        if (!hetero->reduce_built) {
            hetero->reduce_pipeline = bm_gemm_reduce_pipeline_dtype(
                hetero->device, hetero->dtype, message, message_size);
            if (hetero->reduce_pipeline != nil) {
                hetero->reduce_built = 1;
            }
        }
        if (hetero->reduce_pipeline == nil) {
            return BM_ERR_METAL;
        }
        if (scratch_bytes > hetero->scratch_bytes) {
            id<MTLBuffer> scratch = [hetero->device
                newBufferWithLength:scratch_bytes
                            options:MTLResourceStorageModePrivate];
            if (scratch == nil) {
                set_message(message, message_size,
                            "cannot allocate split-K scratch");
                return BM_ERR_MEMORY;
            }
            hetero->scratch = scratch;
            hetero->scratch_bytes = scratch_bytes;
        }
    }
    return BM_OK;
}

static bm_status hetero_create_common(id<MTLDevice> device,
                                      id<MTLCommandQueue> queue, uint32_t m,
                                      uint32_t n, uint32_t k,
                                      bm_gemm_dtype dtype,
                                      const bm_gemm_tile *tile,
                                      bm_hetero_cpu_gemm cpu,
                                      bm_hetero_cpu_hgemm cpu_f16,
                                      bm_hetero_cpu_bfgemm cpu_bf16,
                                      bm_hetero_cpu_igemm cpu_i8_i32,
                                      bm_hetero_cpu_igemm_f32 cpu_i8_f32,
                                      void *ctx, bm_hetero **out, char *message,
                                      size_t message_size)
{
    uint32_t element_bytes = bm_gemm_dtype_bytes(dtype);
    if (out == NULL || device == nil || queue == nil || m == 0 || n == 0 ||
        k == 0 || element_bytes == 0) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_gemm_tile chosen =
        tile != NULL ? *tile : default_tile(m, n, k, element_bytes);
    if (element_bytes <= 2 && chosen.pad == 8 && (k % 8 != 0 || n % 8 != 0)) {
        set_message(message, message_size,
                    "a tile staged in rows of 8 elements needs k and n "
                    "multiples of 8");
        return BM_ERR_ARG;
    }
    bm_gemm_plan plan;
    bm_status status =
        bm_gemm_plan_make(m, n, k, &chosen, element_bytes, &plan);
    if (status != BM_OK) {
        set_message(message, message_size,
                    "the matrix product is not one the tile kernel can index");
        return status;
    }
    bm_hetero *hetero = calloc(1, sizeof *hetero);
    if (hetero == NULL) {
        set_message(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    hetero->device = device;
    hetero->queue = queue;
    hetero->tile = chosen;
    hetero->dtype = dtype;
    hetero->element_bytes = element_bytes;
    hetero->m = m;
    hetero->n = n;
    hetero->k = k;
    hetero->cpu = cpu;
    hetero->cpu_f16 = cpu_f16;
    hetero->cpu_bf16 = cpu_bf16;
    hetero->cpu_i8_i32 = cpu_i8_i32;
    hetero->cpu_i8_f32 = cpu_i8_f32;
    hetero->cpu_ctx = ctx;
    hetero->tick_ns = 1e9 / (double)bm_cpu_counter_hz();
    hetero->split = seed_split(hetero);

    hetero->event = [device newSharedEvent];
    if (hetero->event == nil) {
        set_message(message, message_size, "no shared event for the join");
        bm_hetero_free(hetero);
        return BM_ERR_METAL;
    }

    // Pre-warm both the seeded balanced split and the full GPU-only split so
    // timed calls never trigger shader compilation.
    id<MTLComputePipelineState> pipelines[BM_GEMM_PASS_MAX] = {nil};
    if (hetero->split > 0) {
        status = prepare_gpu_plan(hetero, hetero->split, &plan, pipelines,
                                  message, message_size);
        if (status != BM_OK) {
            bm_hetero_free(hetero);
            return status;
        }
    }
    if (m != hetero->split) {
        status = prepare_gpu_plan(hetero, m, &plan, pipelines, message,
                                  message_size);
        if (status != BM_OK) {
            bm_hetero_free(hetero);
            return status;
        }
    }
    *out = hetero;
    return BM_OK;
}

bm_status bm_hetero_create(id<MTLDevice> device, id<MTLCommandQueue> queue,
                           uint32_t m, uint32_t n, uint32_t k,
                           const bm_gemm_tile *tile, bm_hetero_cpu_gemm cpu,
                           void *ctx, bm_hetero **out, char *message,
                           size_t message_size)
{
    return hetero_create_common(device, queue, m, n, k, BM_GEMM_F32, tile, cpu,
                                NULL, NULL, NULL, NULL, ctx, out, message,
                                message_size);
}

bm_status bm_hetero_create_f16(id<MTLDevice> device, id<MTLCommandQueue> queue,
                               uint32_t m, uint32_t n, uint32_t k,
                               const bm_gemm_tile *tile,
                               bm_hetero_cpu_hgemm cpu, void *ctx,
                               bm_hetero **out, char *message,
                               size_t message_size)
{
    return hetero_create_common(device, queue, m, n, k, BM_GEMM_F16, tile, NULL,
                                cpu, NULL, NULL, NULL, ctx, out, message,
                                message_size);
}

bm_status bm_hetero_create_bf16(id<MTLDevice> device, id<MTLCommandQueue> queue,
                                uint32_t m, uint32_t n, uint32_t k,
                                const bm_gemm_tile *tile,
                                bm_hetero_cpu_bfgemm cpu, void *ctx,
                                bm_hetero **out, char *message,
                                size_t message_size)
{
    return hetero_create_common(device, queue, m, n, k, BM_GEMM_BF16, tile,
                                NULL, NULL, cpu, NULL, NULL, ctx, out, message,
                                message_size);
}

bm_status bm_hetero_create_i8_i32(id<MTLDevice> device,
                                  id<MTLCommandQueue> queue, uint32_t m,
                                  uint32_t n, uint32_t k,
                                  const bm_gemm_tile *tile,
                                  bm_hetero_cpu_igemm cpu, void *ctx,
                                  bm_hetero **out, char *message,
                                  size_t message_size)
{
    return hetero_create_common(device, queue, m, n, k, BM_GEMM_I8_I32, tile,
                                NULL, NULL, NULL, cpu, NULL, ctx, out, message,
                                message_size);
}

bm_status bm_hetero_create_i8_f32(id<MTLDevice> device,
                                  id<MTLCommandQueue> queue, uint32_t m,
                                  uint32_t n, uint32_t k,
                                  const bm_gemm_tile *tile,
                                  bm_hetero_cpu_igemm_f32 cpu, void *ctx,
                                  bm_hetero **out, char *message,
                                  size_t message_size)
{
    return hetero_create_common(device, queue, m, n, k, BM_GEMM_I8_F32, tile,
                                NULL, NULL, NULL, NULL, cpu, ctx, out, message,
                                message_size);
}

void bm_hetero_set_cpu(bm_hetero *hetero, bm_hetero_cpu_gemm cpu, void *ctx)
{
    if (hetero == NULL || hetero->dtype != BM_GEMM_F32) {
        return;
    }
    hetero->cpu = cpu;
    hetero->cpu_ctx = ctx;
    hetero->cpu_rate = 0.0;
    hetero->gpu_wake_ns = 0.0;
    hetero->gpu_calls = 0;
    hetero->split = seed_split(hetero);
}

void bm_hetero_set_cpu_f16(bm_hetero *hetero, bm_hetero_cpu_hgemm cpu,
                           void *ctx)
{
    if (hetero == NULL || hetero->dtype != BM_GEMM_F16) {
        return;
    }
    hetero->cpu_f16 = cpu;
    hetero->cpu_ctx = ctx;
    hetero->cpu_rate = 0.0;
    hetero->gpu_wake_ns = 0.0;
    hetero->gpu_calls = 0;
    hetero->split = seed_split(hetero);
}

void bm_hetero_set_cpu_bf16(bm_hetero *hetero, bm_hetero_cpu_bfgemm cpu,
                            void *ctx)
{
    if (hetero == NULL || hetero->dtype != BM_GEMM_BF16) {
        return;
    }
    hetero->cpu_bf16 = cpu;
    hetero->cpu_ctx = ctx;
    hetero->cpu_rate = 0.0;
    hetero->gpu_wake_ns = 0.0;
    hetero->gpu_calls = 0;
    hetero->split = seed_split(hetero);
}

void bm_hetero_set_cpu_i8_i32(bm_hetero *hetero, bm_hetero_cpu_igemm cpu,
                              void *ctx)
{
    if (hetero == NULL || hetero->dtype != BM_GEMM_I8_I32) {
        return;
    }
    hetero->cpu_i8_i32 = cpu;
    hetero->cpu_ctx = ctx;
    hetero->cpu_rate = 0.0;
    hetero->gpu_wake_ns = 0.0;
    hetero->gpu_calls = 0;
    hetero->split = seed_split(hetero);
}

void bm_hetero_set_cpu_i8_f32(bm_hetero *hetero, bm_hetero_cpu_igemm_f32 cpu,
                              void *ctx)
{
    if (hetero == NULL || hetero->dtype != BM_GEMM_I8_F32) {
        return;
    }
    hetero->cpu_i8_f32 = cpu;
    hetero->cpu_ctx = ctx;
    hetero->cpu_rate = 0.0;
    hetero->gpu_wake_ns = 0.0;
    hetero->gpu_calls = 0;
    hetero->split = seed_split(hetero);
}

void bm_hetero_free(bm_hetero *hetero)
{
    if (hetero == NULL) {
        return;
    }
    hetero->device = nil;
    hetero->queue = nil;
    hetero->event = nil;
    hetero->small_pipeline = nil;
    hetero->reduce_pipeline = nil;
    hetero->scratch = nil;
    for (size_t i = 0; i < hetero->pipeline_count; i++) {
        hetero->pipelines[i].pipeline = nil;
    }
    free(hetero);
}

static bm_status hetero_run_common(bm_hetero *hetero, bm_gemm_dtype dtype,
                                   id<MTLBuffer> a, id<MTLBuffer> b,
                                   id<MTLBuffer> c, uint32_t gpu_rows,
                                   bm_hetero_call *out)
{
    if (hetero == NULL || hetero->dtype != dtype || a == nil || b == nil ||
        c == nil) {
        return BM_ERR_ARG;
    }
    if (gpu_rows == BM_HETERO_BALANCE) {
        gpu_rows = balanced_split(hetero);
    }
    if (gpu_rows > hetero->m) {
        return BM_ERR_ARG;
    }
    uint32_t cpu_rows = hetero->m - gpu_rows;
    int has_cpu = 0;
    switch (dtype) {
    case BM_GEMM_F32:
        has_cpu = hetero->cpu != NULL;
        break;
    case BM_GEMM_F16:
        has_cpu = hetero->cpu_f16 != NULL;
        break;
    case BM_GEMM_BF16:
        has_cpu = hetero->cpu_bf16 != NULL;
        break;
    case BM_GEMM_I8_I32:
        has_cpu = hetero->cpu_i8_i32 != NULL;
        break;
    case BM_GEMM_I8_F32:
        has_cpu = hetero->cpu_i8_f32 != NULL;
        break;
    }
    const size_t need_a =
        (size_t)hetero->m * (size_t)hetero->k * hetero->element_bytes;
    const size_t need_b =
        (size_t)hetero->k * (size_t)hetero->n * hetero->element_bytes;
    const size_t need_c =
        (size_t)hetero->m * (size_t)hetero->n * bm_gemm_dtype_out_bytes(dtype);
    if ((cpu_rows > 0 && !has_cpu) ||
        a.storageMode == MTLStorageModePrivate ||
        b.storageMode == MTLStorageModePrivate ||
        c.storageMode == MTLStorageModePrivate || a.contents == NULL ||
        b.contents == NULL || c.contents == NULL || a.length < need_a ||
        b.length < need_b || c.length < need_c) {
        return BM_ERR_ARG;
    }
    const uint32_t n = hetero->n;
    const uint32_t k = hetero->k;
    const uint64_t sides = (uint64_t)n * (uint64_t)k;
    bm_hetero_call call = {0};
    bm_status status = BM_OK;
    bm_status cpu_status = BM_OK;
    uint64_t launch_ns = 0;
    uint64_t wake_ns = 0;

    @autoreleasepool {
        uint64_t start = bm_cpu_now_ns();
        uint64_t commit_ns = start;
        id<MTLCommandBuffer> buffer = nil;
        if (gpu_rows > 0) {
            bm_gemm_plan plan;
            id<MTLComputePipelineState> pipelines[BM_GEMM_PASS_MAX] = {nil};
            status = prepare_gpu_plan(hetero, gpu_rows, &plan, pipelines, NULL,
                                      0);
            if (status != BM_OK) {
                return status;
            }
            buffer = [hetero->queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = nil;
            if (buffer != nil) {
                encoder = plan.concurrent
                              ? [buffer computeCommandEncoderWithDispatchType:
                                            MTLDispatchTypeConcurrent]
                              : [buffer computeCommandEncoder];
            }
            if (encoder == nil) {
                return BM_ERR_METAL;
            }
            bm_gemm_encode_split(encoder, pipelines, hetero->reduce_pipeline,
                                 &plan, a, b, c, hetero->scratch);
            [encoder endEncoding];
            uint64_t signal = ++hetero->signal;
            [buffer encodeSignalEvent:hetero->event value:signal];
            [buffer commit];
            commit_ns = bm_cpu_now_ns();
        }

        uint64_t cpu_done_ns = commit_ns;
        if (cpu_rows > 0) {
            uint64_t begin = bm_cpu_ticks();
            if (dtype == BM_GEMM_I8_I32) {
                const int8_t *a_cpu =
                    (const int8_t *)a.contents + (size_t)gpu_rows * k;
                int32_t *c_cpu = (int32_t *)c.contents + (size_t)gpu_rows * n;
                cpu_status = hetero->cpu_i8_i32(hetero->cpu_ctx, cpu_rows, n, k,
                                                a_cpu,
                                                (const int8_t *)b.contents,
                                                c_cpu);
            } else if (dtype == BM_GEMM_I8_F32) {
                const int8_t *a_cpu =
                    (const int8_t *)a.contents + (size_t)gpu_rows * k;
                float *c_cpu = (float *)c.contents + (size_t)gpu_rows * n;
                cpu_status = hetero->cpu_i8_f32(hetero->cpu_ctx, cpu_rows, n, k,
                                                a_cpu,
                                                (const int8_t *)b.contents,
                                                c_cpu);
            } else if (dtype == BM_GEMM_BF16) {
                const uint16_t *a_cpu =
                    (const uint16_t *)a.contents + (size_t)gpu_rows * k;
                uint16_t *c_cpu =
                    (uint16_t *)c.contents + (size_t)gpu_rows * n;
                cpu_status = hetero->cpu_bf16(hetero->cpu_ctx, cpu_rows, n, k,
                                              a_cpu,
                                              (const uint16_t *)b.contents,
                                              c_cpu);
            } else if (dtype == BM_GEMM_F16) {
                const uint16_t *a_cpu =
                    (const uint16_t *)a.contents + (size_t)gpu_rows * k;
                uint16_t *c_cpu =
                    (uint16_t *)c.contents + (size_t)gpu_rows * n;
                cpu_status = hetero->cpu_f16(hetero->cpu_ctx, cpu_rows, n, k,
                                             a_cpu,
                                             (const uint16_t *)b.contents,
                                             c_cpu);
            } else {
                const float *a_cpu =
                    (const float *)a.contents + (size_t)gpu_rows * k;
                float *c_cpu = (float *)c.contents + (size_t)gpu_rows * n;
                cpu_status = hetero->cpu(hetero->cpu_ctx, cpu_rows, n, k, a_cpu,
                                         (const float *)b.contents, c_cpu);
            }
            uint64_t end = bm_cpu_ticks();
            call.cpu_ns = (uint64_t)llround((double)(end - begin) *
                                            hetero->tick_ns);
            cpu_done_ns = bm_cpu_now_ns();
        }

        if (buffer != nil) {
            // The CPU half runs while the GPU half works; whichever finishes
            // first waits for the other here, on the event the buffer signals
            // when its dispatch is done.
            BOOL signalled = [hetero->event
                waitUntilSignaledValue:hetero->signal
                             timeoutMS:BM_HETERO_JOIN_TIMEOUT_MS];
            // Metal fills the GPU's timestamps in only once the buffer is
            // completed, which the event alone does not wait for.
            if (signalled) {
                [buffer waitUntilCompleted];
            }
            uint64_t joined_ns = bm_cpu_now_ns();
            if (!signalled || buffer.status != MTLCommandBufferStatusCompleted) {
                status = BM_ERR_GPU;
            } else {
                uint64_t gpu_start = host_seconds_ns(buffer.GPUStartTime);
                uint64_t gpu_end = host_seconds_ns(buffer.GPUEndTime);
                call.gpu_ns = gpu_end > gpu_start ? gpu_end - gpu_start : 0;
                if (gpu_start > commit_ns) {
                    launch_ns = gpu_start - commit_ns;
                }
                if (cpu_rows > 0 && cpu_done_ns < gpu_end &&
                    joined_ns > gpu_end) {
                    wake_ns = joined_ns - gpu_end;
                }
            }
        }
        call.wall_ns = bm_cpu_now_ns() - start;
    }

    call.gpu_rows = gpu_rows;
    call.cpu_rows = cpu_rows;
    if (status == BM_OK && cpu_status != BM_OK) {
        status = cpu_status;
    }
    if (status == BM_OK && gpu_rows > 0) {
        update_rate(&hetero->gpu_rate, 2ull * gpu_rows * sides, call.gpu_ns);
        update_latency(&hetero->gpu_launch_ns, launch_ns);
        update_latency(&hetero->gpu_wake_ns, wake_ns);
        if (cpu_rows > 0 && hetero->gpu_calls < UINT32_MAX) {
            hetero->gpu_calls++;
        }
    }
    if (status == BM_OK && cpu_rows > 0) {
        update_rate(&hetero->cpu_rate, 2ull * cpu_rows * sides, call.cpu_ns);
    }
    if (status == BM_OK && gpu_rows > 0 && cpu_rows > 0) {
        rebalance(hetero);
    }
    if (out != NULL) {
        *out = call;
    }
    return status;
}

bm_status bm_sgemm_hetero(bm_hetero *hetero, id<MTLBuffer> a, id<MTLBuffer> b,
                          id<MTLBuffer> c, uint32_t gpu_rows,
                          bm_hetero_call *out)
{
    return hetero_run_common(hetero, BM_GEMM_F32, a, b, c, gpu_rows, out);
}

bm_status bm_hgemm_hetero(bm_hetero *hetero, id<MTLBuffer> a, id<MTLBuffer> b,
                          id<MTLBuffer> c, uint32_t gpu_rows,
                          bm_hetero_call *out)
{
    return hetero_run_common(hetero, BM_GEMM_F16, a, b, c, gpu_rows, out);
}

bm_status bm_bfgemm_hetero(bm_hetero *hetero, id<MTLBuffer> a, id<MTLBuffer> b,
                           id<MTLBuffer> c, uint32_t gpu_rows,
                           bm_hetero_call *out)
{
    return hetero_run_common(hetero, BM_GEMM_BF16, a, b, c, gpu_rows, out);
}

bm_status bm_igemm_hetero(bm_hetero *hetero, id<MTLBuffer> a, id<MTLBuffer> b,
                          id<MTLBuffer> c, uint32_t gpu_rows,
                          bm_hetero_call *out)
{
    return hetero_run_common(hetero, BM_GEMM_I8_I32, a, b, c, gpu_rows, out);
}

bm_status bm_igemm_f32_hetero(bm_hetero *hetero, id<MTLBuffer> a,
                              id<MTLBuffer> b, id<MTLBuffer> c,
                              uint32_t gpu_rows, bm_hetero_call *out)
{
    return hetero_run_common(hetero, BM_GEMM_I8_F32, a, b, c, gpu_rows, out);
}

uint32_t bm_hetero_split(const bm_hetero *hetero)
{
    return hetero != NULL ? balanced_split(hetero) : 0;
}

double bm_hetero_gpu_rate(const bm_hetero *hetero)
{
    return hetero != NULL ? hetero->gpu_rate : 0.0;
}

double bm_hetero_cpu_rate(const bm_hetero *hetero)
{
    return hetero != NULL ? hetero->cpu_rate : 0.0;
}

bm_gemm_tile bm_hetero_tile(const bm_hetero *hetero)
{
    bm_gemm_tile none = {0};
    return hetero != NULL ? hetero->tile : none;
}
