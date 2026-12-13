// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/bitnet.h>
#include <baremetal/timing.h>

#define BITNET_HETERO_RATE_WEIGHT 0.5
#define BITNET_HETERO_SNAP_RATIO 1.35
#define BITNET_HETERO_OVERHEAD_CAP_NS 2000000ull
#define BITNET_HETERO_JOIN_TIMEOUT_MS 60000

typedef struct bitnet_mode_state {
    uint32_t m, n, k;
    uint32_t align_m;
    uint32_t split;
    uint32_t gpu_calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
} bitnet_mode_state;

struct bm_bitnet_hetero {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    bm_gpu_bitnet *gpu;
    double tick_ns;
    _Atomic uint64_t signal;
    pthread_mutex_t lock;
    uint32_t override_split;
    uint32_t last_split;
    bitnet_mode_state modes[2];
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

static uint32_t align_for_m(uint32_t m)
{
    if (m >= 256u) {
        return 64u;
    }
    if (m >= 64u) {
        return 32u;
    }
    return 16u;
}

static uint32_t seed_split_for(uint32_t m, uint32_t n, uint32_t k,
                               bm_bitnet_act_mode mode, uint32_t align_m)
{
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    const double kw = (double)bm_bitnet_k_words(k);
    const double w_bytes = (double)n * kw * 8.0;
    const double total_bytes =
        (double)m * (double)k + w_bytes + (double)m * (double)n * 4.0;

    // Tiny shapes finish on CPU faster than the ~52 us GPU submission floor.
    if (flops < 2.0e7 && total_bytes < 1.5e6) {
        return 0u;
    }

    // Decode (M <= 8): pick single fastest device to avoid split overhead.
    if (m <= 8u) {
        if (mode == BM_BITNET_A4) {
            // CPU 10-core NEON pop4 (M<=4, ~165-170 GB/s, zero launch floor)
            // and 2-engine SME2 BMOPA (M=5..8) beat single-CB Metal wall time
            // across all standard LLM weight matrices.
            return w_bytes > 32.0e6 ? m : 0u;
        }
        // W1.58A8: CPU NEON sdot (M<=4) and SME2 SMOPA (M=5..8) beat single-CB
        // GPU wall time unless weights are huge (> 24 MiB) or GPU is saturated.
        return w_bytes > 24.0e6 ? m : 0u;
    }

    // Small prefill below 64 rows: CPU SME2 avoids GPU launch floor unless huge.
    const uint32_t whole = (m / align_m) * align_m;
    if (whole == 0u || m < 64u) {
        return 0u;
    }
    if (flops < 2.0e9) {
        return 0u;
    }

    // Prefill: W1.58A8 ~7.3 TOPS GPU vs ~7.3 TOPS CPU (50% GPU);
    //          W1.58A4 ~7.3 TOPS GPU vs ~13.8 TOPS CPU (35% GPU).
    const double frac = (mode == BM_BITNET_A4) ? 0.35 : 0.50;
    uint32_t rows =
        (uint32_t)floor((double)m * frac / (double)align_m + 0.5) * align_m;
    if (rows < align_m) {
        rows = align_m;
    }
    if (rows >= m && whole > align_m) {
        rows = whole - align_m;
    }
    return rows < whole ? rows : whole;
}

static void update_rate(double *rate, uint64_t flops, uint64_t ns)
{
    if (ns == 0u || flops == 0u) {
        return;
    }
    const double measured = (double)flops / (double)ns;
    if (*rate <= 0.0 || measured > BITNET_HETERO_SNAP_RATIO * *rate) {
        *rate = measured;
    } else {
        *rate = (1.0 - BITNET_HETERO_RATE_WEIGHT) * *rate +
                BITNET_HETERO_RATE_WEIGHT * measured;
    }
}

static void update_latency(double *latency, uint64_t ns)
{
    if (ns == 0u || ns >= BITNET_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    const double measured = (double)ns;
    if (*latency <= 0.0 || measured * BITNET_HETERO_SNAP_RATIO < *latency) {
        *latency = measured;
    } else {
        *latency = (1.0 - BITNET_HETERO_RATE_WEIGHT) * *latency +
                   BITNET_HETERO_RATE_WEIGHT * measured;
    }
}

static void rebalance_mode(bitnet_mode_state *ms)
{
    if (ms->gpu_rate <= 0.0 || ms->cpu_rate <= 0.0) {
        return;
    }
    const uint32_t whole = (ms->m / ms->align_m) * ms->align_m;
    if (whole == 0u) {
        return;
    }
    const double share = ms->gpu_rate / (ms->gpu_rate + ms->cpu_rate);
    double target = (double)ms->m * share;
    const double overhead = ms->gpu_launch_ns + ms->gpu_wake_ns;
    if (overhead > 0.0) {
        const double flops_per_row = 2.0 * (double)ms->n * (double)ms->k;
        const double eff_rate =
            (ms->gpu_rate * ms->cpu_rate) / (ms->gpu_rate + ms->cpu_rate);
        const double shift = overhead * eff_rate / flops_per_row;
        target = target > shift ? target - shift : 0.0;
    }
    uint32_t rows =
        (uint32_t)floor(target / (double)ms->align_m + 0.5) * ms->align_m;
    if (rows < ms->align_m && ms->gpu_calls < 2u) {
        rows = ms->align_m;
    }
    if (rows >= ms->m && ms->gpu_calls < 2u && whole > ms->align_m) {
        rows = whole - ms->align_m;
    }
    ms->split = rows < whole ? rows : whole;
}

static void ensure_shape_locked(bitnet_mode_state *ms, uint32_t m, uint32_t n,
                                uint32_t k, bm_bitnet_act_mode mode)
{
    if (ms->m == m && ms->n == n && ms->k == k) {
        return;
    }
    memset(ms, 0, sizeof *ms);
    ms->m = m;
    ms->n = n;
    ms->k = k;
    ms->align_m = align_for_m(m);
    ms->split = seed_split_for(m, n, k, mode, ms->align_m);
}

bm_status bm_bitnet_hetero_create(void *device, void *queue,
                                  bm_bitnet_hetero **out, char *message,
                                  size_t message_size)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev == nil && q != nil) {
        dev = q.device;
    }
    if (dev == nil) {
        dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_message(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
    }
    if (q == nil) {
        q = [dev newCommandQueue];
        if (q == nil) {
            set_message(message, message_size,
                        "Metal refused to create command queue");
            return BM_ERR_METAL;
        }
    } else if (q.device != dev) {
        set_message(message, message_size, "command queue device mismatch");
        return BM_ERR_ARG;
    }

    bm_bitnet_hetero *h = calloc(1, sizeof *h);
    if (h == NULL) {
        set_message(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    bm_status status = bm_gpu_bitnet_create(
        (__bridge void *)dev, (__bridge void *)q, &h->gpu, message,
        message_size);
    if (status != BM_OK) {
        free(h);
        return status;
    }
    h->event = [dev newSharedEvent];
    if (h->event == nil) {
        set_message(message, message_size,
                    "failed to create shared event for hetero join");
        bm_gpu_bitnet_free(h->gpu);
        free(h);
        return BM_ERR_METAL;
    }
    h->device = dev;
    h->queue = q;
    h->tick_ns = 1e9 / (double)bm_cpu_counter_hz();
    h->override_split = BM_BITNET_HETERO_AUTO;
    atomic_init(&h->signal, 0ull);
    pthread_mutex_init(&h->lock, NULL);
    *out = h;
    return BM_OK;
}

void bm_bitnet_hetero_free(bm_bitnet_hetero *h)
{
    if (h == NULL) {
        return;
    }
    bm_gpu_bitnet_free(h->gpu);
    h->event = nil;
    h->queue = nil;
    h->device = nil;
    pthread_mutex_destroy(&h->lock);
    free(h);
}

bm_status bm_bitnet_hetero_prepare(bm_bitnet_hetero *h, uint32_t m, uint32_t n,
                                   uint32_t k, bm_bitnet_act_mode act_mode,
                                   int output_f32, char *message,
                                   size_t message_size)
{
    if (h == NULL ||
        (act_mode != BM_BITNET_A8 && act_mode != BM_BITNET_A4)) {
        return BM_ERR_ARG;
    }
    bm_status status =
        bm_gpu_bitnet_prepare(h->gpu, m, n, k, output_f32, message,
                              message_size);
    if (status != BM_OK) {
        return status;
    }
    pthread_mutex_lock(&h->lock);
    ensure_shape_locked(&h->modes[act_mode], m, n, k, act_mode);
    h->last_split = h->override_split != BM_BITNET_HETERO_AUTO
                        ? h->override_split
                        : h->modes[act_mode].split;
    pthread_mutex_unlock(&h->lock);
    return BM_OK;
}

uint32_t bm_bitnet_hetero_last_split(const bm_bitnet_hetero *h)
{
    if (h == NULL) {
        return 0u;
    }
    bm_bitnet_hetero *hm = (bm_bitnet_hetero *)h;
    pthread_mutex_lock(&hm->lock);
    const uint32_t v = hm->last_split;
    pthread_mutex_unlock(&hm->lock);
    return v;
}

void bm_bitnet_hetero_set_split(bm_bitnet_hetero *h, uint32_t gpu_rows)
{
    if (h == NULL) {
        return;
    }
    pthread_mutex_lock(&h->lock);
    h->override_split = gpu_rows;
    if (gpu_rows != BM_BITNET_HETERO_AUTO) {
        h->last_split = gpu_rows;
    }
    pthread_mutex_unlock(&h->lock);
}

static int shared_buf_invalid(id<MTLBuffer> buf, size_t off, uint64_t need,
                              size_t align_mask)
{
    if (buf == nil || buf.storageMode == MTLStorageModePrivate ||
        buf.contents == NULL) {
        return 1;
    }
    if ((off & align_mask) != 0u) {
        return 1;
    }
    const uint64_t len = (uint64_t)buf.length;
    if ((uint64_t)off > len || need > len - (uint64_t)off) {
        return 1;
    }
    return 0;
}

bm_status bm_bitnet_hetero_run(bm_bitnet_hetero *h, uint32_t m, uint32_t n,
                               uint32_t k, bm_bitnet_act_mode act_mode,
                               void *a_buf, size_t a_off, void *w_pos_buf,
                               size_t w_pos_off, void *w_neg_buf,
                               size_t w_neg_off, const int32_t *w_sum,
                               void *row_scales_buf, size_t row_scales_off,
                               float w_scale, void *c_buf, size_t c_off,
                               int output_f32, bm_bitnet_hetero_call *call_out)
{
    if (h == NULL ||
        (act_mode != BM_BITNET_A8 && act_mode != BM_BITNET_A4)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bwp = (__bridge id<MTLBuffer>)w_pos_buf;
    id<MTLBuffer> bwn = (__bridge id<MTLBuffer>)w_neg_buf;
    id<MTLBuffer> brs = (__bridge id<MTLBuffer>)row_scales_buf;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)c_buf;

    const uint64_t mn = (uint64_t)m * (uint64_t)n;
    if (mn > UINT64_MAX / 4ull) {
        return BM_ERR_RANGE;
    }
    const uint64_t kw = (uint64_t)bm_bitnet_k_words(k);
    const uint64_t a_bytes = (uint64_t)m * (uint64_t)k;
    const uint64_t w_bytes = (uint64_t)n * kw * 4ull;
    const uint64_t c_bytes = mn * 4ull;
    const uint64_t rs_bytes = (uint64_t)m * 4ull;

    // Enforce unified MTLStorageModeShared contract on EVERY operand and EVERY
    // split (including CPU-only m_gpu == 0, GPU-only m_gpu == m, and < 16 KiB).
    if (m == 0u || n == 0u) {
        if (call_out != NULL) {
            memset(call_out, 0, sizeof *call_out);
        }
        return BM_OK;
    }
    if (shared_buf_invalid(bc, c_off, c_bytes, 3u)) {
        return BM_ERR_ARG;
    }
    if (k == 0u) {
        if ((ba != nil &&
             (ba.storageMode == MTLStorageModePrivate || ba.contents == NULL)) ||
            (bwp != nil && (bwp.storageMode == MTLStorageModePrivate ||
                            bwp.contents == NULL)) ||
            (bwn != nil && (bwn.storageMode == MTLStorageModePrivate ||
                            bwn.contents == NULL)) ||
            (brs != nil && (brs.storageMode == MTLStorageModePrivate ||
                            brs.contents == NULL))) {
            return BM_ERR_ARG;
        }
        memset((uint8_t *)bc.contents + c_off, 0, (size_t)c_bytes);
        if (call_out != NULL) {
            *call_out = (bm_bitnet_hetero_call){0};
        }
        return BM_OK;
    }
    if (shared_buf_invalid(ba, a_off, a_bytes, 0u) ||
        shared_buf_invalid(bwp, w_pos_off, w_bytes, 3u) ||
        shared_buf_invalid(bwn, w_neg_off, w_bytes, 3u)) {
        return BM_ERR_ARG;
    }
    if (brs != nil) {
        if (shared_buf_invalid(brs, row_scales_off, output_f32 ? rs_bytes : 0u,
                               3u)) {
            return BM_ERR_ARG;
        }
    }

    uint32_t gpu_rows = 0u;
    uint32_t prev_gpu_calls = 0u;
    int is_auto = 1;
    pthread_mutex_lock(&h->lock);
    ensure_shape_locked(&h->modes[act_mode], m, n, k, act_mode);
    prev_gpu_calls = h->modes[act_mode].gpu_calls;
    if (h->override_split != BM_BITNET_HETERO_AUTO) {
        gpu_rows = h->override_split;
        is_auto = 0;
    } else {
        gpu_rows = h->modes[act_mode].split;
    }
    pthread_mutex_unlock(&h->lock);

    if (gpu_rows > m) {
        return BM_ERR_ARG;
    }
    const uint32_t cpu_rows = m - gpu_rows;
    const uint64_t sides = (uint64_t)n * (uint64_t)k;
    bm_bitnet_hetero_call call = {0};
    bm_status status = BM_OK;
    bm_status cpu_status = BM_OK;
    uint64_t launch_ns = 0u;
    uint64_t wake_ns = 0u;

    @autoreleasepool {
        const uint64_t start = bm_cpu_now_ns();
        uint64_t commit_ns = start;
        id<MTLCommandBuffer> cb = nil;
        uint64_t sig = 0u;

        if (gpu_rows > 0u) {
            cb = [h->queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            status = bm_gpu_bitnet_encode(
                h->gpu, (__bridge void *)cb, gpu_rows, n, k, a_buf, a_off,
                w_pos_buf, w_pos_off, w_neg_buf, w_neg_off, row_scales_buf,
                row_scales_off, w_scale, c_buf, c_off, output_f32);
            if (status != BM_OK) {
                return status;
            }
            // Serialize event value assignment and command-buffer commit so
            // monotonic signal values match FIFO execution order on h->queue
            // even under concurrent callers sharing one handle.
            pthread_mutex_lock(&h->lock);
            sig = atomic_fetch_add_explicit(&h->signal, 1ull,
                                            memory_order_relaxed) +
                  1ull;
            [cb encodeSignalEvent:h->event value:sig];
            [cb commit];
            pthread_mutex_unlock(&h->lock);
            commit_ns = bm_cpu_now_ns();
        }

        uint64_t cpu_done_ns = commit_ns;
        if (cpu_rows > 0u) {
            const uint64_t begin = bm_cpu_ticks();
            const int8_t *a_cpu =
                (const int8_t *)((const uint8_t *)ba.contents + a_off) +
                (size_t)gpu_rows * k;
            const uint32_t *wp_cpu =
                (const uint32_t *)((const uint8_t *)bwp.contents + w_pos_off);
            const uint32_t *wn_cpu =
                (const uint32_t *)((const uint8_t *)bwn.contents + w_neg_off);
            const float *rs_cpu =
                (output_f32 && brs != nil)
                    ? ((const float *)((const uint8_t *)brs.contents +
                                       row_scales_off) +
                       gpu_rows)
                    : NULL;
            uint8_t *c_base = (uint8_t *)bc.contents + c_off;
            if (act_mode == BM_BITNET_A4) {
                if (output_f32) {
                    cpu_status = bm_sme_bitnet_w158a4_f32(
                        cpu_rows, n, k, a_cpu, k, wp_cpu, wn_cpu, (uint32_t)kw,
                        w_sum, rs_cpu, w_scale,
                        (float *)c_base + (size_t)gpu_rows * n, n, 0u);
                } else {
                    cpu_status = bm_sme_bitnet_w158a4_i32(
                        cpu_rows, n, k, a_cpu, k, wp_cpu, wn_cpu, (uint32_t)kw,
                        w_sum, (int32_t *)c_base + (size_t)gpu_rows * n, n, 0u);
                }
            } else {
                if (output_f32) {
                    cpu_status = bm_sme_bitnet_w158a8_f32(
                        cpu_rows, n, k, a_cpu, k, wp_cpu, wn_cpu, (uint32_t)kw,
                        rs_cpu, w_scale,
                        (float *)c_base + (size_t)gpu_rows * n, n, 0u);
                } else {
                    cpu_status = bm_sme_bitnet_w158a8_i32(
                        cpu_rows, n, k, a_cpu, k, wp_cpu, wn_cpu, (uint32_t)kw,
                        (int32_t *)c_base + (size_t)gpu_rows * n, n, 0u);
                }
            }
            const uint64_t end = bm_cpu_ticks();
            call.cpu_ns =
                (uint64_t)llround((double)(end - begin) * h->tick_ns);
            cpu_done_ns = bm_cpu_now_ns();
        }

        if (cb != nil) {
            BOOL signalled = YES;
            const int fast_spin =
                (call_out == NULL) &&
                (cpu_rows == 0u || !is_auto ||
                 (m <= 256u && prev_gpu_calls >= 6u &&
                  (prev_gpu_calls & 15u) != 0u));
            if (fast_spin) {
                const uint64_t spin_until = bm_cpu_now_ns() + 2000000ull;
                while (h->event.signaledValue < sig) {
                    if (bm_cpu_now_ns() > spin_until) {
                        signalled = [h->event
                            waitUntilSignaledValue:sig
                                         timeoutMS:
                                             BITNET_HETERO_JOIN_TIMEOUT_MS];
                        break;
                    }
                    __asm__ volatile("yield");
                }
                if (!signalled || cb.status == MTLCommandBufferStatusError) {
                    status = BM_ERR_GPU;
                }
            } else {
                signalled = [h->event
                    waitUntilSignaledValue:sig
                                 timeoutMS:BITNET_HETERO_JOIN_TIMEOUT_MS];
                if (signalled) {
                    [cb waitUntilCompleted];
                }
                const uint64_t joined_ns = bm_cpu_now_ns();
                if (!signalled ||
                    cb.status != MTLCommandBufferStatusCompleted) {
                    status = BM_ERR_GPU;
                } else {
                    const uint64_t gpu_start = host_seconds_ns(cb.GPUStartTime);
                    const uint64_t gpu_end = host_seconds_ns(cb.GPUEndTime);
                    call.gpu_ns =
                        gpu_end > gpu_start ? gpu_end - gpu_start : 0u;
                    if (gpu_start > commit_ns) {
                        launch_ns = gpu_start - commit_ns;
                    }
                    if (cpu_rows > 0u && cpu_done_ns < gpu_end &&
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
    if (status == BM_OK) {
        pthread_mutex_lock(&h->lock);
        h->last_split = gpu_rows;
        bitnet_mode_state *ms = &h->modes[act_mode];
        if (ms->m == m && ms->n == n && ms->k == k) {
            if (gpu_rows > 0u) {
                update_rate(&ms->gpu_rate, 2ull * gpu_rows * sides,
                            call.gpu_ns);
                update_latency(&ms->gpu_launch_ns, launch_ns);
                update_latency(&ms->gpu_wake_ns, wake_ns);
                if (cpu_rows > 0u && ms->gpu_calls < UINT32_MAX) {
                    ms->gpu_calls++;
                }
            }
            if (cpu_rows > 0u) {
                update_rate(&ms->cpu_rate, 2ull * cpu_rows * sides,
                            call.cpu_ns);
            }
            if (is_auto && gpu_rows > 0u && cpu_rows > 0u &&
                call.gpu_ns > 0u) {
                rebalance_mode(ms);
            }
        }
        pthread_mutex_unlock(&h->lock);
    }
    if (call_out != NULL) {
        *call_out = call;
    }
    return status;
}
