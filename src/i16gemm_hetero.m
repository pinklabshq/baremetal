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

#include <baremetal/i16gemm.h>
#include <baremetal/sme.h>
#include <baremetal/timing.h>

#define I16_HETERO_RATE_WEIGHT 0.5
#define I16_HETERO_SNAP_RATIO 1.35
#define I16_HETERO_OVERHEAD_CAP_NS 2000000ull
#define I16_HETERO_JOIN_TIMEOUT_MS 60000

typedef struct i16_mode_state {
    uint32_t m, n, k;
    uint32_t align_m;
    uint32_t split;
    uint32_t gpu_calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
} i16_mode_state;

struct bm_i16gemm_hetero {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    bm_gpu_i16gemm *gpu;
    double tick_ns;
    _Atomic uint64_t signal;
    pthread_mutex_t lock;
    uint32_t override_split;
    uint32_t last_split;
    i16_mode_state modes[2];
};

static int valid_out_mode(bm_i16gemm_out_mode mode)
{
    return mode == BM_I16GEMM_OUT_I32 || mode == BM_I16GEMM_OUT_I64;
}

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
                               bm_i16gemm_out_mode out_mode, uint32_t align_m)
{
    // 1-wide and thin shapes finish on CPU SME2/NEON faster than GPU launch.
    if (m <= 16u || n == 1u || k == 1u) {
        return 0u;
    }
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    if (flops < 1.0e9) {
        return 0u;
    }
    if (m < 64u && flops < 1.5e9) {
        return 0u;
    }
    const uint32_t whole = (m / align_m) * align_m;
    if (whole == 0u) {
        return 0u;
    }
    // Seed for the typical regime of each output mode:
    //   I32 bounded GPU (~7.4 TOPS) vs SME2 SMOPA.S (~3.9 TOPS) -> 64% GPU.
    //   I64 full-range GPU (~2.34 TOPS) vs SME2 SMOPA.D (~3.88 TOPS) -> 38% GPU.
    // Bidirectional 1.35x snap on gpu_rate adapts in 1 call if inputs are in
    // the opposite regime (full-range I32 or bounded I64).
    const double frac = (out_mode == BM_I16GEMM_OUT_I64) ? 0.38 : 0.64;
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

static void update_gpu_rate(double *rate, uint64_t flops, uint64_t ns)
{
    if (ns == 0u || flops == 0u) {
        return;
    }
    const double measured = (double)flops / (double)ns;
    if (*rate <= 0.0 || measured > I16_HETERO_SNAP_RATIO * *rate ||
        measured * I16_HETERO_SNAP_RATIO < *rate) {
        *rate = measured;
    } else {
        *rate = (1.0 - I16_HETERO_RATE_WEIGHT) * *rate +
                I16_HETERO_RATE_WEIGHT * measured;
    }
}

static void update_cpu_rate(double *rate, uint64_t flops, uint64_t ns)
{
    if (ns == 0u || flops == 0u) {
        return;
    }
    const double measured = (double)flops / (double)ns;
    if (*rate <= 0.0 || measured > I16_HETERO_SNAP_RATIO * *rate) {
        *rate = measured;
    } else {
        *rate = (1.0 - I16_HETERO_RATE_WEIGHT) * *rate +
                I16_HETERO_RATE_WEIGHT * measured;
    }
}

static void update_latency(double *latency, uint64_t ns)
{
    if (ns == 0u || ns >= I16_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    const double measured = (double)ns;
    if (*latency <= 0.0 || measured * I16_HETERO_SNAP_RATIO < *latency) {
        *latency = measured;
    } else {
        *latency = (1.0 - I16_HETERO_RATE_WEIGHT) * *latency +
                   I16_HETERO_RATE_WEIGHT * measured;
    }
}

static void rebalance_mode(i16_mode_state *ms)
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

static void ensure_shape_locked(i16_mode_state *ms, uint32_t m, uint32_t n,
                                uint32_t k, bm_i16gemm_out_mode out_mode)
{
    if (ms->m == m && ms->n == n && ms->k == k) {
        return;
    }
    memset(ms, 0, sizeof *ms);
    ms->m = m;
    ms->n = n;
    ms->k = k;
    ms->align_m = align_for_m(m);
    ms->split = seed_split_for(m, n, k, out_mode, ms->align_m);
}

bm_status bm_i16gemm_hetero_create(void *device, void *queue,
                                   bm_i16gemm_hetero **out, char *message,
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

    bm_i16gemm_hetero *h = calloc(1, sizeof *h);
    if (h == NULL) {
        set_message(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    bm_status st = bm_gpu_i16gemm_create(
        (__bridge void *)dev, (__bridge void *)q, &h->gpu, message,
        message_size);
    if (st != BM_OK) {
        free(h);
        return st;
    }
    h->event = [dev newSharedEvent];
    if (h->event == nil) {
        set_message(message, message_size,
                    "failed to create shared event for hetero join");
        bm_gpu_i16gemm_free(h->gpu);
        free(h);
        return BM_ERR_METAL;
    }
    h->device = dev;
    h->queue = q;
    h->tick_ns = 1e9 / (double)bm_cpu_counter_hz();
    h->override_split = BM_I16GEMM_HETERO_AUTO;
    atomic_init(&h->signal, 0ull);
    pthread_mutex_init(&h->lock, NULL);
    *out = h;
    return BM_OK;
}

void bm_i16gemm_hetero_free(bm_i16gemm_hetero *h)
{
    if (h == NULL) {
        return;
    }
    bm_gpu_i16gemm_free(h->gpu);
    h->event = nil;
    h->queue = nil;
    h->device = nil;
    pthread_mutex_destroy(&h->lock);
    free(h);
}

bm_status bm_i16gemm_hetero_prepare(bm_i16gemm_hetero *h, uint32_t m,
                                    uint32_t n, uint32_t k,
                                    bm_i16gemm_out_mode out_mode,
                                    char *message, size_t message_size)
{
    if (h == NULL || !valid_out_mode(out_mode)) {
        return BM_ERR_ARG;
    }
    bm_status st =
        bm_gpu_i16gemm_prepare(h->gpu, m, n, k, out_mode, message, message_size);
    if (st != BM_OK) {
        return st;
    }
    const int idx = (out_mode == BM_I16GEMM_OUT_I64) ? 1 : 0;
    pthread_mutex_lock(&h->lock);
    ensure_shape_locked(&h->modes[idx], m, n, k, out_mode);
    h->last_split = h->override_split != BM_I16GEMM_HETERO_AUTO
                        ? h->override_split
                        : h->modes[idx].split;
    pthread_mutex_unlock(&h->lock);
    return BM_OK;
}

uint32_t bm_i16gemm_hetero_last_split(const bm_i16gemm_hetero *h)
{
    if (h == NULL) {
        return 0u;
    }
    bm_i16gemm_hetero *hm = (bm_i16gemm_hetero *)h;
    pthread_mutex_lock(&hm->lock);
    const uint32_t v = hm->last_split;
    pthread_mutex_unlock(&hm->lock);
    return v;
}

void bm_i16gemm_hetero_set_split(bm_i16gemm_hetero *h, uint32_t gpu_rows)
{
    if (h == NULL) {
        return;
    }
    pthread_mutex_lock(&h->lock);
    h->override_split = gpu_rows;
    if (gpu_rows != BM_I16GEMM_HETERO_AUTO) {
        h->last_split = gpu_rows;
    }
    pthread_mutex_unlock(&h->lock);
}

static int buf_is_private(id<MTLBuffer> buf)
{
    return buf != nil &&
           (buf.storageMode == MTLStorageModePrivate || buf.contents == NULL);
}

static void *shared_buf_ptr(id<MTLBuffer> buf, size_t off, uint64_t need,
                            size_t align_mask)
{
    if (buf == nil || buf.storageMode == MTLStorageModePrivate) {
        return NULL;
    }
    void *ptr = buf.contents;
    if (ptr == NULL || (off & align_mask) != 0u) {
        return NULL;
    }
    const uint64_t len = (uint64_t)buf.length;
    if ((uint64_t)off > len || need > len - (uint64_t)off) {
        return NULL;
    }
    return (uint8_t *)ptr + off;
}

bm_status bm_i16gemm_hetero_run(bm_i16gemm_hetero *h, uint32_t m, uint32_t n,
                                uint32_t k, void *a_buf, size_t a_off,
                                void *b_buf, size_t b_off, void *c_buf,
                                size_t c_off, bm_i16gemm_out_mode out_mode,
                                bm_i16gemm_hetero_call *call_out)
{
    if (h == NULL || !valid_out_mode(out_mode)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)c_buf;

    if (m == 0u || n == 0u) {
        if (buf_is_private(ba) || buf_is_private(bb) || buf_is_private(bc)) {
            return BM_ERR_ARG;
        }
        if (call_out != NULL) {
            memset(call_out, 0, sizeof *call_out);
        }
        return BM_OK;
    }
    if (m > UINT32_MAX - 64u || n > UINT32_MAX - 64u || k > UINT32_MAX - 64u) {
        return BM_ERR_RANGE;
    }

    const int is_i64 = (out_mode == BM_I16GEMM_OUT_I64) ? 1 : 0;
    const uint64_t out_elem = is_i64 ? 8ull : 4ull;
    const size_t c_align_mask = is_i64 ? 7u : 3u;
    const uint64_t mn = (uint64_t)m * (uint64_t)n;
    const uint64_t mk = (uint64_t)m * (uint64_t)k;
    const uint64_t kn = (uint64_t)k * (uint64_t)n;
    if (mn > UINT64_MAX / out_elem || mk > UINT64_MAX / 2ull ||
        kn > UINT64_MAX / 2ull) {
        return BM_ERR_RANGE;
    }
    const uint64_t c_bytes = mn * out_elem;
    const uint64_t a_bytes = mk * 2ull;
    const uint64_t b_bytes = kn * 2ull;

    uint8_t *c_base = shared_buf_ptr(bc, c_off, c_bytes, c_align_mask);
    if (c_base == NULL) {
        return BM_ERR_ARG;
    }
    if (k == 0u) {
        if (buf_is_private(ba) || buf_is_private(bb)) {
            return BM_ERR_ARG;
        }
        memset(c_base, 0, (size_t)c_bytes);
        if (call_out != NULL) {
            memset(call_out, 0, sizeof *call_out);
        }
        return BM_OK;
    }
    const int16_t *a_base = shared_buf_ptr(ba, a_off, a_bytes, 1u);
    const int16_t *b_base = shared_buf_ptr(bb, b_off, b_bytes, 1u);
    if (a_base == NULL || b_base == NULL) {
        return BM_ERR_ARG;
    }

    uint32_t gpu_rows = 0u;
    uint32_t prev_gpu_calls = 0u;
    int is_auto = 1;
    pthread_mutex_lock(&h->lock);
    ensure_shape_locked(&h->modes[is_i64], m, n, k, out_mode);
    prev_gpu_calls = h->modes[is_i64].gpu_calls;
    if (h->override_split != BM_I16GEMM_HETERO_AUTO) {
        gpu_rows = h->override_split;
        is_auto = 0;
    } else {
        gpu_rows = h->modes[is_i64].split;
    }
    pthread_mutex_unlock(&h->lock);

    if (gpu_rows > m) {
        return BM_ERR_ARG;
    }
    const uint32_t cpu_rows = m - gpu_rows;
    if (cpu_rows > 0u) {
        const int sme_ok =
            is_i64 ? bm_sme_i16i64_present() : bm_sme_i16i32_present();
        if (!sme_ok) {
            return BM_ERR_UNSUPPORTED;
        }
    }

    const uint64_t sides = (uint64_t)n * (uint64_t)k;
    const double total_flops = 2.0 * (double)m * (double)sides;
    bm_i16gemm_hetero_call call = {0};
    bm_status status = BM_OK;
    bm_status cpu_status = BM_OK;
    uint64_t launch_ns = 0u;
    uint64_t wake_ns = 0u;

    if (gpu_rows == 0u) {
        const uint64_t begin = call_out != NULL ? bm_cpu_ticks() : 0u;
        if (is_i64) {
            cpu_status = bm_sme_i16gemm_i64(cpu_rows, n, k, a_base, b_base,
                                            (int64_t *)c_base, 0u);
        } else {
            cpu_status = bm_sme_i16gemm_i32(cpu_rows, n, k, a_base, b_base,
                                            (int32_t *)c_base, 0u);
        }
        if (call_out != NULL) {
            const uint64_t end = bm_cpu_ticks();
            call.cpu_ns =
                (uint64_t)llround((double)(end - begin) * h->tick_ns);
            call.wall_ns = call.cpu_ns;
        }
    } else {
        @autoreleasepool {
            const uint64_t start = bm_cpu_now_ns();
            uint64_t commit_ns = start;
            id<MTLCommandBuffer> cb = [h->queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            status = bm_gpu_i16gemm_encode(
                h->gpu, (__bridge void *)cb, gpu_rows, n, k, a_buf, a_off,
                b_buf, b_off, c_buf, c_off, out_mode);
            if (status != BM_OK) {
                return status;
            }
            // Serialize monotonic signal assignment + encodeSignalEvent +
            // commit so FIFO queue execution order matches signal values under
            // concurrent callers sharing one handle.
            pthread_mutex_lock(&h->lock);
            const uint64_t sig =
                atomic_fetch_add_explicit(&h->signal, 1ull,
                                          memory_order_relaxed) +
                1ull;
            [cb encodeSignalEvent:h->event value:sig];
            [cb commit];
            pthread_mutex_unlock(&h->lock);
            commit_ns = bm_cpu_now_ns();

            uint64_t cpu_done_ns = commit_ns;
            if (cpu_rows > 0u) {
                const uint64_t begin = bm_cpu_ticks();
                const int16_t *a_cpu = a_base + (size_t)gpu_rows * k;
                if (is_i64) {
                    cpu_status = bm_sme_i16gemm_i64(
                        cpu_rows, n, k, a_cpu, b_base,
                        (int64_t *)c_base + (size_t)gpu_rows * n, 0u);
                } else {
                    cpu_status = bm_sme_i16gemm_i32(
                        cpu_rows, n, k, a_cpu, b_base,
                        (int32_t *)c_base + (size_t)gpu_rows * n, 0u);
                }
                const uint64_t end = bm_cpu_ticks();
                call.cpu_ns =
                    (uint64_t)llround((double)(end - begin) * h->tick_ns);
                cpu_done_ns = bm_cpu_now_ns();
            }

            BOOL signalled = YES;
            const int fast_spin =
                (call_out == NULL) &&
                (cpu_rows == 0u || !is_auto ||
                 (total_flops < 10.0e9 && prev_gpu_calls >= 6u &&
                  (prev_gpu_calls & 7u) != 0u));
            const uint64_t spin_until = bm_cpu_now_ns() + 2000000ull;
            while (h->event.signaledValue < sig) {
                if (bm_cpu_now_ns() > spin_until) {
                    signalled = [h->event
                        waitUntilSignaledValue:sig
                                     timeoutMS:I16_HETERO_JOIN_TIMEOUT_MS];
                    break;
                }
                __asm__ volatile("yield");
            }
            if (fast_spin) {
                if (!signalled || cb.status == MTLCommandBufferStatusError) {
                    status = BM_ERR_GPU;
                }
            } else {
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
            call.wall_ns = bm_cpu_now_ns() - start;
        }
    }

    call.gpu_rows = gpu_rows;
    call.cpu_rows = cpu_rows;
    if (status == BM_OK && cpu_status != BM_OK) {
        status = cpu_status;
    }
    if (status == BM_OK) {
        pthread_mutex_lock(&h->lock);
        h->last_split = gpu_rows;
        i16_mode_state *ms = &h->modes[is_i64];
        if (ms->m == m && ms->n == n && ms->k == k) {
            if (gpu_rows > 0u && call.gpu_ns > 0u) {
                update_gpu_rate(&ms->gpu_rate, 2ull * gpu_rows * sides,
                                call.gpu_ns);
                update_latency(&ms->gpu_launch_ns, launch_ns);
                update_latency(&ms->gpu_wake_ns, wake_ns);
                if (cpu_rows > 0u && ms->gpu_calls < UINT32_MAX) {
                    ms->gpu_calls++;
                }
            }
            if (cpu_rows > 0u && call.cpu_ns > 0u) {
                update_cpu_rate(&ms->cpu_rate, 2ull * cpu_rows * sides,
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
