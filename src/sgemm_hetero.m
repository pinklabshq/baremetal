// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "gemm_plan.h"
#include "gpu_gemm.h"
#include "sgemm_hetero.h"

#include <baremetal/timing.h>

// How much of a fresh measurement a rate keeps against the one before it. The
// halves interfere with each other and with whatever else the machine runs, so
// one call's times are noisy; a half of the new reading settles in about three
// calls.
#define BM_HETERO_RATE_WEIGHT 0.5

// How long a call waits for the GPU half to finish before it reports a
// failure: a matrix product of this size finishes in milliseconds.
#define BM_HETERO_JOIN_TIMEOUT_MS 60000

struct bm_hetero {
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    id<MTLComputePipelineState> pipeline;
    bm_gemm_tile tile;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    // The event value of the call in flight, which rises by one per call that
    // dispatches.
    uint64_t signal;
    bm_hetero_cpu_gemm cpu;
    void *cpu_ctx;
    // Nanoseconds of one system counter tick.
    double tick_ns;
    // Flops per nanosecond each half measured with the other one running.
    double gpu_rate;
    double cpu_rate;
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

// The band of block rows the engine walks before it moves to the next band of
// rows. A wider band lets the threadgroups in flight share more of A and B
// through the caches, which cuts the DRAM traffic the GPU half asks for and
// leaves bandwidth for the half the CPU is computing at the same time: at
// 4096^3 a band of one block row left a four-thread stream 117 GB/s of the
// 223 GB/s it reached alone, and a band of four left it 155.
#define BM_HETERO_BAND 4u

// The tile the engine runs when its caller names none.
static bm_gemm_tile default_tile(uint32_t m, uint32_t n, uint32_t k)
{
    bm_gemm_tile tile = bm_gemm_choose(m, n, k, 4);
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

// The split a first call takes: two rows in three for the GPU, so one call
// measures both halves and the ones after it can balance.
static uint32_t seed_split(const bm_hetero *hetero)
{
    uint32_t whole = whole_blocks(hetero);
    if (whole == 0) {
        return hetero->m;
    }
    uint32_t rows = (uint32_t)((double)hetero->m * (2.0 / 3.0) / hetero->tile.bm +
                               0.5) *
                    hetero->tile.bm;
    if (rows < hetero->tile.bm) {
        rows = hetero->tile.bm;
    }
    return rows < whole ? rows : whole;
}

static void update_rate(double *rate, uint64_t flops, uint64_t ns)
{
    if (ns == 0 || flops == 0) {
        return;
    }
    double measured = (double)flops / (double)ns;
    *rate = *rate > 0.0
                ? (1.0 - BM_HETERO_RATE_WEIGHT) * *rate +
                      BM_HETERO_RATE_WEIGHT * measured
                : measured;
}

// Moves the split to where the measured rates finish together.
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
    double blocks = floor((double)hetero->m * share / (double)hetero->tile.bm +
                          0.5);
    uint32_t rows = (uint32_t)blocks * hetero->tile.bm;
    hetero->split = rows < whole ? rows : whole;
}

bm_status bm_hetero_create(id<MTLDevice> device, id<MTLCommandQueue> queue,
                           uint32_t m, uint32_t n, uint32_t k,
                           const bm_gemm_tile *tile, bm_hetero_cpu_gemm cpu,
                           void *ctx, bm_hetero **out, char *message,
                           size_t message_size)
{
    if (out == NULL || device == nil || queue == nil || m == 0 || n == 0 ||
        k == 0) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_gemm_tile chosen = tile != NULL ? *tile : default_tile(m, n, k);
    bm_gemm_plan plan;
    bm_status status = bm_gemm_plan_make(m, n, k, &chosen, 4, &plan);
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
    hetero->pipeline = bm_gemm_pipeline(device, &chosen, 4, 0, message,
                                        message_size);
    if (hetero->pipeline == nil) {
        free(hetero);
        return BM_ERR_METAL;
    }
    hetero->event = [device newSharedEvent];
    if (hetero->event == nil) {
        set_message(message, message_size, "no shared event for the join");
        hetero->pipeline = nil;
        free(hetero);
        return BM_ERR_METAL;
    }
    hetero->queue = queue;
    hetero->tile = chosen;
    hetero->m = m;
    hetero->n = n;
    hetero->k = k;
    hetero->cpu = cpu;
    hetero->cpu_ctx = ctx;
    hetero->tick_ns = 1e9 / (double)bm_cpu_counter_hz();
    hetero->split = seed_split(hetero);
    *out = hetero;
    return BM_OK;
}

void bm_hetero_set_cpu(bm_hetero *hetero, bm_hetero_cpu_gemm cpu, void *ctx)
{
    if (hetero == NULL) {
        return;
    }
    hetero->cpu = cpu;
    hetero->cpu_ctx = ctx;
    hetero->cpu_rate = 0.0;
}

void bm_hetero_free(bm_hetero *hetero)
{
    if (hetero == NULL) {
        return;
    }
    hetero->queue = nil;
    hetero->event = nil;
    hetero->pipeline = nil;
    free(hetero);
}

bm_status bm_sgemm_hetero(bm_hetero *hetero, id<MTLBuffer> a, id<MTLBuffer> b,
                          id<MTLBuffer> c, uint32_t gpu_rows,
                          bm_hetero_call *out)
{
    if (hetero == NULL || a == nil || b == nil || c == nil) {
        return BM_ERR_ARG;
    }
    if (gpu_rows == BM_HETERO_BALANCE) {
        gpu_rows = hetero->split;
    }
    if (gpu_rows > hetero->m) {
        return BM_ERR_ARG;
    }
    uint32_t cpu_rows = hetero->m - gpu_rows;
    if ((cpu_rows > 0 && hetero->cpu == NULL) || a.contents == NULL ||
        b.contents == NULL || c.contents == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = hetero->n;
    const uint32_t k = hetero->k;
    const uint64_t sides = (uint64_t)n * (uint64_t)k;
    bm_hetero_call call = {0};
    bm_status status = BM_OK;
    bm_status cpu_status = BM_OK;

    @autoreleasepool {
        uint64_t start = bm_cpu_now_ns();
        id<MTLCommandBuffer> buffer = nil;
        if (gpu_rows > 0) {
            bm_gemm_plan plan;
            status = bm_gemm_plan_cover(gpu_rows, n, k, &hetero->tile, 4,
                                        &plan);
            if (status != BM_OK) {
                return status;
            }
            // The GPU half is a row range whose size the split sets, not the
            // whole product, so it keeps the staged tile this engine measured
            // its balance with, in one dispatch.
            buffer = [hetero->queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder =
                buffer == nil ? nil : [buffer computeCommandEncoder];
            if (encoder == nil) {
                return BM_ERR_METAL;
            }
            id<MTLComputePipelineState> pipeline = hetero->pipeline;
            bm_gemm_encode(encoder, &pipeline, &plan, a, b, c);
            [encoder endEncoding];
            uint64_t signal = ++hetero->signal;
            [buffer encodeSignalEvent:hetero->event value:signal];
            [buffer commit];
        }

        if (cpu_rows > 0) {
            const float *a_cpu =
                (const float *)a.contents + (size_t)gpu_rows * k;
            float *c_cpu = (float *)c.contents + (size_t)gpu_rows * n;
            uint64_t begin = bm_cpu_ticks();
            cpu_status = hetero->cpu(hetero->cpu_ctx, cpu_rows, n, k, a_cpu,
                                     (const float *)b.contents, c_cpu);
            uint64_t end = bm_cpu_ticks();
            call.cpu_ns = (uint64_t)llround((double)(end - begin) *
                                           hetero->tick_ns);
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
            if (!signalled || buffer.status != MTLCommandBufferStatusCompleted) {
                status = BM_ERR_GPU;
            } else {
                uint64_t gpu_start = host_seconds_ns(buffer.GPUStartTime);
                uint64_t gpu_end = host_seconds_ns(buffer.GPUEndTime);
                call.gpu_ns = gpu_end > gpu_start ? gpu_end - gpu_start : 0;
            }
        }
        call.wall_ns = bm_cpu_now_ns() - start;
    }

    call.gpu_rows = gpu_rows;
    call.cpu_rows = cpu_rows;
    if (status == BM_OK && cpu_status != BM_OK) {
        status = cpu_status;
    }
    if (gpu_rows > 0) {
        update_rate(&hetero->gpu_rate,
                    2ull * gpu_rows * sides, call.gpu_ns);
    }
    if (cpu_rows > 0) {
        update_rate(&hetero->cpu_rate,
                    2ull * cpu_rows * sides, call.cpu_ns);
    }
    if (gpu_rows > 0 && cpu_rows > 0) {
        rebalance(hetero);
    }
    if (out != NULL) {
        *out = call;
    }
    return status;
}

uint32_t bm_hetero_split(const bm_hetero *hetero)
{
    return hetero != NULL ? hetero->split : 0;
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
