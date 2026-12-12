// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <baremetal/qgemm.h>
#include <baremetal/timing.h>

#define BM_QGEMM_HETERO_RATE_WEIGHT 0.5
#define BM_QGEMM_HETERO_SNAP_RATIO 1.35
#define BM_QGEMM_HETERO_OVERHEAD_CAP_NS 2000000ull
#define BM_QGEMM_HETERO_JOIN_TIMEOUT_MS 60000

struct bm_qgemm_hetero {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    bm_gpu_qgemm *gpu;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t group_size;
    int has_zeros;
    uint32_t align_m;
    uint64_t signal;
    double tick_ns;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
    uint32_t gpu_calls;
    uint32_t split;
};

static uint64_t host_seconds_ns(CFTimeInterval seconds)
{
    return seconds > 0.0 ? (uint64_t)llround(seconds * 1e9) : 0u;
}

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message != NULL && message_size > 0) {
        snprintf(message, message_size, "%s", text);
    }
}

static uint32_t whole_blocks(const bm_qgemm_hetero *h)
{
    return (h->m / h->align_m) * h->align_m;
}

static uint32_t seed_split(const bm_qgemm_hetero *h)
{
    const double flops = 2.0 * (double)h->m * (double)h->n * (double)h->k;
    const double ng = (double)(h->k / h->group_size);
    const double bytes =
        (double)h->m * (double)h->k * 2.0 +
        (double)h->n * ((double)h->k * 0.5) +
        (double)h->n * ng * (h->has_zeros ? 2.5 : 2.0) +
        (double)h->m * (double)h->n * 2.0;

    // Tiny shapes finish on CPU faster than the ~52 us GPU submission floor.
    if (flops < 2.0e7 && bytes < 2.0e6) {
        return 0u;
    }
    // Decode / skinny shapes below one GPU tile run solo on the GPU.
    uint32_t whole = whole_blocks(h);
    if (whole == 0 || h->m < 64u) {
        return h->m;
    }
    // Prefill: ~7.4 TF GPU vs ~3.8 TF CPU -> 66% GPU initial split.
    uint32_t rows =
        (uint32_t)((double)h->m * (2.0 / 3.0) / (double)h->align_m + 0.5) *
        h->align_m;
    if (rows < h->align_m) {
        rows = h->align_m;
    }
    return rows < whole ? rows : whole;
}

static void update_rate(double *rate, uint64_t flops, uint64_t ns)
{
    if (ns == 0 || flops == 0) {
        return;
    }
    double measured = (double)flops / (double)ns;
    if (*rate <= 0.0 || measured > BM_QGEMM_HETERO_SNAP_RATIO * *rate) {
        *rate = measured;
    } else {
        *rate = (1.0 - BM_QGEMM_HETERO_RATE_WEIGHT) * *rate +
                BM_QGEMM_HETERO_RATE_WEIGHT * measured;
    }
}

static void update_latency(double *latency, uint64_t ns)
{
    if (ns == 0 || ns >= BM_QGEMM_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    double measured = (double)ns;
    if (*latency <= 0.0 || measured * BM_QGEMM_HETERO_SNAP_RATIO < *latency) {
        *latency = measured;
    } else {
        *latency = (1.0 - BM_QGEMM_HETERO_RATE_WEIGHT) * *latency +
                   BM_QGEMM_HETERO_RATE_WEIGHT * measured;
    }
}

static void rebalance(bm_qgemm_hetero *h)
{
    if (h->gpu_rate <= 0.0 || h->cpu_rate <= 0.0) {
        return;
    }
    uint32_t whole = whole_blocks(h);
    if (whole == 0) {
        return;
    }
    double share = h->gpu_rate / (h->gpu_rate + h->cpu_rate);
    double target_rows = (double)h->m * share;
    double overhead = h->gpu_launch_ns + h->gpu_wake_ns;
    if (overhead > 0.0) {
        double flops_per_row = 2.0 * (double)h->n * (double)h->k;
        double eff_rate =
            (h->gpu_rate * h->cpu_rate) / (h->gpu_rate + h->cpu_rate);
        double shift = overhead * eff_rate / flops_per_row;
        target_rows = target_rows > shift ? target_rows - shift : 0.0;
    }
    double blocks = floor(target_rows / (double)h->align_m + 0.5);
    uint32_t rows = (uint32_t)blocks * h->align_m;
    if (rows < h->align_m && h->gpu_calls < 2u) {
        rows = h->align_m;
    }
    if (rows >= h->m && h->gpu_calls < 2u && whole > h->align_m) {
        rows = whole - h->align_m;
    }
    h->split = rows < whole ? rows : whole;
}

bm_status bm_qgemm_hetero_create(id<MTLDevice> device,
                                 id<MTLCommandQueue> queue, uint32_t m,
                                 uint32_t n, uint32_t k, uint32_t group_size,
                                 int has_zeros, bm_qgemm_hetero **out,
                                 char *message, size_t message_size)
{
    if (device == nil || queue == nil || out == NULL || m == 0 || n == 0 ||
        k == 0 || !bm_qgemm_group_size_valid(group_size) ||
        (k % group_size) != 0) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_qgemm_hetero *h = calloc(1, sizeof *h);
    if (h == NULL) {
        set_message(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    bm_status status =
        bm_gpu_qgemm_create(device, queue, &h->gpu, message, message_size);
    if (status != BM_OK) {
        free(h);
        return status;
    }
    status = bm_gpu_qgemm_prepare(h->gpu, m, n, k, group_size, has_zeros,
                                  message, message_size);
    if (status != BM_OK) {
        bm_gpu_qgemm_free(h->gpu);
        free(h);
        return status;
    }
    h->event = [device newSharedEvent];
    if (h->event == nil) {
        set_message(message, message_size, "no shared event for hetero join");
        bm_gpu_qgemm_free(h->gpu);
        free(h);
        return BM_ERR_METAL;
    }
    h->device = device;
    h->queue = queue;
    h->m = m;
    h->n = n;
    h->k = k;
    h->group_size = group_size;
    h->has_zeros = has_zeros ? 1 : 0;
    h->align_m = m >= 256u ? 64u : 32u;
    h->tick_ns = 1e9 / (double)bm_cpu_counter_hz();
    h->split = seed_split(h);
    *out = h;
    return BM_OK;
}

void bm_qgemm_hetero_free(bm_qgemm_hetero *hetero)
{
    if (hetero == NULL) {
        return;
    }
    bm_gpu_qgemm_free(hetero->gpu);
    hetero->event = nil;
    hetero->queue = nil;
    hetero->device = nil;
    free(hetero);
}

static int buffer_not_shared(id<MTLBuffer> buf, size_t need_bytes)
{
    return buf == nil || buf.storageMode == MTLStorageModePrivate ||
           buf.contents == NULL || buf.length < need_bytes;
}

bm_status bm_qgemm_hetero_run(bm_qgemm_hetero *hetero, id<MTLBuffer> a_f16,
                              id<MTLBuffer> w_u4, id<MTLBuffer> scales_f16,
                              id<MTLBuffer> zeros_u4, id<MTLBuffer> c_f16,
                              uint32_t gpu_rows, bm_qgemm_hetero_call *out)
{
    if (hetero == NULL) {
        return BM_ERR_ARG;
    }
    if (gpu_rows == BM_QGEMM_HETERO_BALANCE) {
        gpu_rows = hetero->split;
    }
    if (gpu_rows > hetero->m) {
        return BM_ERR_ARG;
    }
    const uint32_t m = hetero->m;
    const uint32_t n = hetero->n;
    const uint32_t k = hetero->k;
    const uint32_t gs = hetero->group_size;
    const size_t need_a = (size_t)m * (size_t)k * 2u;
    const size_t need_w = bm_qgemm_w_bytes(n, k);
    const size_t need_s = bm_qgemm_scales_count(n, k, gs) * 2u;
    const size_t need_z = bm_qgemm_zeros_bytes(n, k, gs);
    const size_t need_c = (size_t)m * (size_t)n * 2u;

    // Enforce unified shared-memory contract on EVERY operand and EVERY split
    // (including CPU-only, GPU-only, and < 16 KiB buffers).
    if (buffer_not_shared(a_f16, need_a) || buffer_not_shared(w_u4, need_w) ||
        buffer_not_shared(scales_f16, need_s) ||
        buffer_not_shared(c_f16, need_c)) {
        return BM_ERR_ARG;
    }
    if (hetero->has_zeros) {
        if (buffer_not_shared(zeros_u4, need_z)) {
            return BM_ERR_ARG;
        }
    } else if (zeros_u4 != nil) {
        if (zeros_u4.storageMode == MTLStorageModePrivate ||
            zeros_u4.contents == NULL) {
            return BM_ERR_ARG;
        }
    }

    const uint32_t cpu_rows = m - gpu_rows;
    const uint64_t sides = (uint64_t)n * (uint64_t)k;
    bm_qgemm_hetero_call call = {0};
    bm_status status = BM_OK;
    bm_status cpu_status = BM_OK;
    uint64_t launch_ns = 0;
    uint64_t wake_ns = 0;

    @autoreleasepool {
        uint64_t start = bm_cpu_now_ns();
        uint64_t commit_ns = start;
        id<MTLCommandBuffer> cb = nil;
        uint64_t sig = 0;

        if (gpu_rows > 0) {
            cb = [hetero->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            status = bm_gpu_qgemm_encode(
                hetero->gpu, enc, gpu_rows, n, k, gs, a_f16, w_u4, scales_f16,
                hetero->has_zeros ? zeros_u4 : nil, c_f16);
            [enc endEncoding];
            if (status != BM_OK) {
                return status;
            }
            sig = ++hetero->signal;
            [cb encodeSignalEvent:hetero->event value:sig];
            [cb commit];
            commit_ns = bm_cpu_now_ns();
        }

        uint64_t cpu_done_ns = commit_ns;
        if (cpu_rows > 0) {
            uint64_t begin = bm_cpu_ticks();
            const uint16_t *a_cpu =
                (const uint16_t *)a_f16.contents + (size_t)gpu_rows * k;
            uint16_t *c_cpu =
                (uint16_t *)c_f16.contents + (size_t)gpu_rows * n;
            const uint8_t *z_cpu =
                hetero->has_zeros ? (const uint8_t *)zeros_u4.contents : NULL;
            cpu_status = bm_sme_qgemm_w4a16(
                cpu_rows, n, k, gs, a_cpu, (const uint8_t *)w_u4.contents,
                (const uint16_t *)scales_f16.contents, z_cpu, c_cpu, 0u);
            uint64_t end = bm_cpu_ticks();
            call.cpu_ns =
                (uint64_t)llround((double)(end - begin) * hetero->tick_ns);
            cpu_done_ns = bm_cpu_now_ns();
        }

        if (cb != nil) {
            BOOL signalled = YES;
            if (cpu_rows == 0 && out == NULL) {
                uint64_t spin_until = bm_cpu_now_ns() + 2000000ull;
                while (hetero->event.signaledValue < sig) {
                    if (bm_cpu_now_ns() > spin_until) {
                        signalled = [hetero->event
                            waitUntilSignaledValue:sig
                                         timeoutMS:
                                             BM_QGEMM_HETERO_JOIN_TIMEOUT_MS];
                        break;
                    }
                    __asm__ volatile("yield");
                }
                if (!signalled || cb.status == MTLCommandBufferStatusError) {
                    status = BM_ERR_GPU;
                }
            } else {
                signalled = [hetero->event
                    waitUntilSignaledValue:sig
                                 timeoutMS:BM_QGEMM_HETERO_JOIN_TIMEOUT_MS];
                if (signalled) {
                    [cb waitUntilCompleted];
                }
                uint64_t joined_ns = bm_cpu_now_ns();
                if (!signalled ||
                    cb.status != MTLCommandBufferStatusCompleted) {
                    status = BM_ERR_GPU;
                } else {
                    uint64_t gpu_start = host_seconds_ns(cb.GPUStartTime);
                    uint64_t gpu_end = host_seconds_ns(cb.GPUEndTime);
                    call.gpu_ns =
                        gpu_end > gpu_start ? gpu_end - gpu_start : 0u;
                    if (gpu_start > commit_ns) {
                        launch_ns = gpu_start - commit_ns;
                    }
                    if (cpu_rows > 0 && cpu_done_ns < gpu_end &&
                        joined_ns > gpu_end) {
                        wake_ns = joined_ns - gpu_end;
                    }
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

uint32_t bm_qgemm_hetero_split(const bm_qgemm_hetero *hetero)
{
    return hetero != NULL ? hetero->split : 0u;
}

double bm_qgemm_hetero_gpu_rate(const bm_qgemm_hetero *hetero)
{
    return hetero != NULL ? hetero->gpu_rate : 0.0;
}

double bm_qgemm_hetero_cpu_rate(const bm_qgemm_hetero *hetero)
{
    return hetero != NULL ? hetero->cpu_rate : 0.0;
}
