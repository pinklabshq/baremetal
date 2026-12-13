// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <arm_neon.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include "apple_gap.h"
#include "vs.h"

#include <baremetal/i16gemm.h>
#include <baremetal/sme.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define I16_CHECKS 256
#define I16_EXACT_SIDE 2048u
#define I16_TRIAL_SAMPLES 5
#define I16_TRIAL_WARM_NS 15000000ull
#define I16_SPIN_TIMEOUT_NS 10000000000ull
#define I16_MAX_APPLE_BYTES (2ull << 30)
#define I16_NEON_POOL_MAX 16u
#define I16_NEON_SPIN_NS 50000ull

typedef enum i16_ours_kind {
    I16_OURS_SME = 0,
    I16_OURS_GPU = 1,
    I16_OURS_HETERO = 2,
} i16_ours_kind;

typedef enum i16_base_kind {
    I16_BASE_SGEMM_E2E = 0,
    I16_BASE_SGEMM_PURE = 1,
    I16_BASE_SBLAS2_PURE = 2,
    I16_BASE_MPS_WAIT = 3,
    I16_BASE_MPS_EV = 4,
    I16_BASE_GRAPH_L1_WAIT = 5,
    I16_BASE_GRAPH_L1_EV = 6,
    I16_BASE_GRAPH_L0_WAIT = 7,
    I16_BASE_GRAPH_L0_EV = 8,
    I16_BASE_DGEMM_E2E = 9,
    I16_BASE_DGEMM_PURE = 10,
    I16_BASE_DBLAS2_PURE = 11,
    I16_BASE_COUNT = 12,
} i16_base_kind;

static id<MTLDevice> g_i16_device;
static id<MTLCommandQueue> g_i16_queue;
static id<MTLSharedEvent> g_i16_event;
static uint64_t g_i16_signals;

// ============================================================================
// Persistent 10-core P-core pool for the honest NEON exact baselines
// ============================================================================

typedef void (*i16_neon_fn)(void *ctx, uint32_t idx);

static struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t tids[I16_NEON_POOL_MAX];
    uint32_t workers;
    int initialized;
    int stop;
    _Atomic uint64_t gen;
    _Atomic uint32_t done;
    i16_neon_fn fn;
    void *ctx;
    uint32_t parts;
} g_i16_neon_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
};

static uint32_t i16_pcore_count(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        return 2;
    }
    return (uint32_t)raw < I16_NEON_POOL_MAX ? (uint32_t)raw
                                             : I16_NEON_POOL_MAX;
}

static void *i16_neon_worker_main(void *arg)
{
    const uint32_t id = (uint32_t)(uintptr_t)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t seen = 0;
    for (;;) {
        uint64_t g =
            atomic_load_explicit(&g_i16_neon_pool.gen, memory_order_acquire);
        if (g == seen) {
            const uint64_t until = bm_cpu_now_ns() + I16_NEON_SPIN_NS;
            while ((g = atomic_load_explicit(&g_i16_neon_pool.gen,
                                             memory_order_acquire)) == seen &&
                   bm_cpu_now_ns() < until) {
                __asm__ volatile("yield");
            }
        }
        if (g == seen) {
            pthread_mutex_lock(&g_i16_neon_pool.mu);
            while ((g = atomic_load_explicit(&g_i16_neon_pool.gen,
                                             memory_order_acquire)) == seen &&
                   !g_i16_neon_pool.stop) {
                pthread_cond_wait(&g_i16_neon_pool.cv, &g_i16_neon_pool.mu);
            }
            const int stopping = g_i16_neon_pool.stop;
            pthread_mutex_unlock(&g_i16_neon_pool.mu);
            if (stopping && g == seen) {
                return NULL;
            }
        }
        seen = g;
        if (id < g_i16_neon_pool.parts) {
            g_i16_neon_pool.fn(g_i16_neon_pool.ctx, id);
            atomic_fetch_add_explicit(&g_i16_neon_pool.done, 1,
                                      memory_order_release);
        }
    }
}

static void i16_neon_pool_ensure(uint32_t want)
{
    if (g_i16_neon_pool.initialized) {
        return;
    }
    const uint32_t total = want > 1 ? want : 1;
    g_i16_neon_pool.workers = total - 1u;
    for (uint32_t i = 0; i < g_i16_neon_pool.workers; i++) {
        pthread_create(&g_i16_neon_pool.tids[i], NULL, i16_neon_worker_main,
                       (void *)(uintptr_t)(i + 1u));
    }
    g_i16_neon_pool.initialized = 1;
}

__attribute__((destructor)) static void i16_neon_pool_shutdown(void)
{
    if (!g_i16_neon_pool.initialized) {
        return;
    }
    pthread_mutex_lock(&g_i16_neon_pool.mu);
    g_i16_neon_pool.stop = 1;
    pthread_cond_broadcast(&g_i16_neon_pool.cv);
    pthread_mutex_unlock(&g_i16_neon_pool.mu);
    for (uint32_t i = 0; i < g_i16_neon_pool.workers; i++) {
        pthread_join(g_i16_neon_pool.tids[i], NULL);
    }
    g_i16_neon_pool.initialized = 0;
}

static void i16_neon_pool_run(i16_neon_fn fn, void *ctx, uint32_t parts)
{
    if (parts <= 1u) {
        fn(ctx, 0);
        return;
    }
    i16_neon_pool_ensure(i16_pcore_count());
    if (parts > g_i16_neon_pool.workers + 1u) {
        parts = g_i16_neon_pool.workers + 1u;
    }
    g_i16_neon_pool.fn = fn;
    g_i16_neon_pool.ctx = ctx;
    g_i16_neon_pool.parts = parts;
    atomic_store_explicit(&g_i16_neon_pool.done, 0, memory_order_relaxed);
    pthread_mutex_lock(&g_i16_neon_pool.mu);
    atomic_fetch_add_explicit(&g_i16_neon_pool.gen, 1, memory_order_release);
    pthread_cond_broadcast(&g_i16_neon_pool.cv);
    pthread_mutex_unlock(&g_i16_neon_pool.mu);
    fn(ctx, 0);
    while (atomic_load_explicit(&g_i16_neon_pool.done, memory_order_acquire) <
           parts - 1u) {
        __asm__ volatile("yield");
    }
}

// ============================================================================
// Fast 10-core tiled ARM64 NEON exact int16 -> int32 and int16 -> int64 GEMM
// ============================================================================

typedef struct i16_neon_job {
    const int16_t *a;
    const int16_t *b;
    int32_t *c32;
    int64_t *c64;
    size_t m, n, k;
    int is_i64;
    int split_cols;
    uint32_t parts;
} i16_neon_job;

static void neon_i32_tile_worker(void *ctx, uint32_t tid)
{
    const i16_neon_job *job = ctx;
    const size_t m = job->m, n = job->n, k = job->k;
    const int16_t *a = job->a, *b = job->b;
    int32_t *c = job->c32;

    size_t r0 = 0, r1 = m, c0 = 0, c1 = n;
    if (job->split_cols) {
        const size_t cblks = (n + 7u) / 8u;
        c0 = ((size_t)tid * cblks / job->parts) * 8u;
        c1 = ((size_t)(tid + 1u) * cblks / job->parts) * 8u;
        if (c1 > n) {
            c1 = n;
        }
    } else {
        const size_t rblks = (m + 3u) / 4u;
        r0 = ((size_t)tid * rblks / job->parts) * 4u;
        r1 = ((size_t)(tid + 1u) * rblks / job->parts) * 4u;
        if (r1 > m) {
            r1 = m;
        }
    }
    if (r0 >= r1 || c0 >= c1) {
        return;
    }

    if (n == 1u) {
        for (size_t i = r0; i < r1; i++) {
            const int16_t *ar = a + i * k;
            int32x4_t sl = vdupq_n_s32(0), sh = vdupq_n_s32(0);
            size_t p = 0;
            for (; p + 8u <= k; p += 8u) {
                const int16x8_t av = vld1q_s16(ar + p);
                const int16x8_t bv = vld1q_s16(b + p);
                sl = vmlal_s16(sl, vget_low_s16(av), vget_low_s16(bv));
                sh = vmlal_high_s16(sh, av, bv);
            }
            uint32_t acc = vaddvq_u32(vaddq_u32(vreinterpretq_u32_s32(sl),
                                                vreinterpretq_u32_s32(sh)));
            for (; p < k; p++) {
                acc += (uint32_t)((int32_t)ar[p] * (int32_t)b[p]);
            }
            c[i] = (int32_t)acc;
        }
        return;
    }

    const size_t jblk = 64u;
    for (size_t jb = c0; jb < c1; jb += jblk) {
        const size_t je = jb + jblk < c1 ? jb + jblk : c1;
        size_t i = r0;
        for (; i + 4u <= r1; i += 4u) {
            const int16_t *a0 = a + (i + 0u) * k;
            const int16_t *a1 = a + (i + 1u) * k;
            const int16_t *a2 = a + (i + 2u) * k;
            const int16_t *a3 = a + (i + 3u) * k;
            size_t j = jb;
            for (; j + 8u <= je; j += 8u) {
                int32x4_t s00 = vdupq_n_s32(0), s01 = vdupq_n_s32(0);
                int32x4_t s10 = vdupq_n_s32(0), s11 = vdupq_n_s32(0);
                int32x4_t s20 = vdupq_n_s32(0), s21 = vdupq_n_s32(0);
                int32x4_t s30 = vdupq_n_s32(0), s31 = vdupq_n_s32(0);
                for (size_t p = 0; p < k; p++) {
                    const int16x8_t bv = vld1q_s16(b + p * n + j);
                    const int16x4_t bl = vget_low_s16(bv);
                    const int16x4_t bh = vget_high_s16(bv);
                    const int16x4_t v0 = vdup_n_s16(a0[p]);
                    const int16x4_t v1 = vdup_n_s16(a1[p]);
                    const int16x4_t v2 = vdup_n_s16(a2[p]);
                    const int16x4_t v3 = vdup_n_s16(a3[p]);
                    s00 = vmlal_s16(s00, bl, v0);
                    s01 = vmlal_s16(s01, bh, v0);
                    s10 = vmlal_s16(s10, bl, v1);
                    s11 = vmlal_s16(s11, bh, v1);
                    s20 = vmlal_s16(s20, bl, v2);
                    s21 = vmlal_s16(s21, bh, v2);
                    s30 = vmlal_s16(s30, bl, v3);
                    s31 = vmlal_s16(s31, bh, v3);
                }
                vst1q_s32(c + (i + 0u) * n + j + 0u, s00);
                vst1q_s32(c + (i + 0u) * n + j + 4u, s01);
                vst1q_s32(c + (i + 1u) * n + j + 0u, s10);
                vst1q_s32(c + (i + 1u) * n + j + 4u, s11);
                vst1q_s32(c + (i + 2u) * n + j + 0u, s20);
                vst1q_s32(c + (i + 2u) * n + j + 4u, s21);
                vst1q_s32(c + (i + 3u) * n + j + 0u, s30);
                vst1q_s32(c + (i + 3u) * n + j + 4u, s31);
            }
            for (; j < je; j++) {
                uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                for (size_t p = 0; p < k; p++) {
                    const int32_t bv = b[p * n + j];
                    t0 += (uint32_t)((int32_t)a0[p] * bv);
                    t1 += (uint32_t)((int32_t)a1[p] * bv);
                    t2 += (uint32_t)((int32_t)a2[p] * bv);
                    t3 += (uint32_t)((int32_t)a3[p] * bv);
                }
                c[(i + 0u) * n + j] = (int32_t)t0;
                c[(i + 1u) * n + j] = (int32_t)t1;
                c[(i + 2u) * n + j] = (int32_t)t2;
                c[(i + 3u) * n + j] = (int32_t)t3;
            }
        }
        for (; i < r1; i++) {
            const int16_t *ar = a + i * k;
            size_t j = jb;
            for (; j + 8u <= je; j += 8u) {
                int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
                for (size_t p = 0; p < k; p++) {
                    const int16x8_t bv = vld1q_s16(b + p * n + j);
                    const int16x4_t av = vdup_n_s16(ar[p]);
                    s0 = vmlal_s16(s0, vget_low_s16(bv), av);
                    s1 = vmlal_s16(s1, vget_high_s16(bv), av);
                }
                vst1q_s32(c + i * n + j + 0u, s0);
                vst1q_s32(c + i * n + j + 4u, s1);
            }
            for (; j < je; j++) {
                uint32_t acc = 0;
                for (size_t p = 0; p < k; p++) {
                    acc += (uint32_t)((int32_t)ar[p] * (int32_t)b[p * n + j]);
                }
                c[i * n + j] = (int32_t)acc;
            }
        }
    }
}

static void neon_i64_tile_worker(void *ctx, uint32_t tid)
{
    const i16_neon_job *job = ctx;
    const size_t m = job->m, n = job->n, k = job->k;
    const int16_t *a = job->a, *b = job->b;
    int64_t *c = job->c64;

    size_t r0 = 0, r1 = m, c0 = 0, c1 = n;
    if (job->split_cols) {
        const size_t cblks = (n + 7u) / 8u;
        c0 = ((size_t)tid * cblks / job->parts) * 8u;
        c1 = ((size_t)(tid + 1u) * cblks / job->parts) * 8u;
        if (c1 > n) {
            c1 = n;
        }
    } else {
        const size_t rblks = (m + 3u) / 4u;
        r0 = ((size_t)tid * rblks / job->parts) * 4u;
        r1 = ((size_t)(tid + 1u) * rblks / job->parts) * 4u;
        if (r1 > m) {
            r1 = m;
        }
    }
    if (r0 >= r1 || c0 >= c1) {
        return;
    }

    if (n == 1u) {
        for (size_t i = r0; i < r1; i++) {
            const int16_t *ar = a + i * k;
            int64x2_t sl = vdupq_n_s64(0), sh = vdupq_n_s64(0);
            size_t p = 0;
            for (; p + 8u <= k; p += 8u) {
                const int16x8_t av = vld1q_s16(ar + p);
                const int16x8_t bv = vld1q_s16(b + p);
                sl = vpadalq_s32(sl, vmull_s16(vget_low_s16(av), vget_low_s16(bv)));
                sh = vpadalq_s32(sh, vmull_high_s16(av, bv));
            }
            int64_t acc = vaddvq_s64(vaddq_s64(sl, sh));
            for (; p < k; p++) {
                acc += (int64_t)ar[p] * (int64_t)b[p];
            }
            c[i] = acc;
        }
        return;
    }

    const size_t jblk = 64u;
    for (size_t jb = c0; jb < c1; jb += jblk) {
        const size_t je = jb + jblk < c1 ? jb + jblk : c1;
        size_t i = r0;
        for (; i + 4u <= r1; i += 4u) {
            const int16_t *a0 = a + (i + 0u) * k;
            const int16_t *a1 = a + (i + 1u) * k;
            const int16_t *a2 = a + (i + 2u) * k;
            const int16_t *a3 = a + (i + 3u) * k;
            size_t j = jb;
            for (; j + 8u <= je; j += 8u) {
                int64x2_t d00 = vdupq_n_s64(0), d01 = vdupq_n_s64(0),
                          d02 = vdupq_n_s64(0), d03 = vdupq_n_s64(0);
                int64x2_t d10 = vdupq_n_s64(0), d11 = vdupq_n_s64(0),
                          d12 = vdupq_n_s64(0), d13 = vdupq_n_s64(0);
                int64x2_t d20 = vdupq_n_s64(0), d21 = vdupq_n_s64(0),
                          d22 = vdupq_n_s64(0), d23 = vdupq_n_s64(0);
                int64x2_t d30 = vdupq_n_s64(0), d31 = vdupq_n_s64(0),
                          d32 = vdupq_n_s64(0), d33 = vdupq_n_s64(0);
                for (size_t p = 0; p < k; p++) {
                    const int16x8_t bv = vld1q_s16(b + p * n + j);
                    const int16x4_t bl = vget_low_s16(bv);
                    const int16x4_t bh = vget_high_s16(bv);
                    const int16x4_t v0 = vdup_n_s16(a0[p]);
                    const int16x4_t v1 = vdup_n_s16(a1[p]);
                    const int16x4_t v2 = vdup_n_s16(a2[p]);
                    const int16x4_t v3 = vdup_n_s16(a3[p]);
                    int32x4_t pl = vmull_s16(bl, v0), ph = vmull_s16(bh, v0);
                    d00 = vaddw_s32(d00, vget_low_s32(pl));
                    d01 = vaddw_high_s32(d01, pl);
                    d02 = vaddw_s32(d02, vget_low_s32(ph));
                    d03 = vaddw_high_s32(d03, ph);
                    pl = vmull_s16(bl, v1);
                    ph = vmull_s16(bh, v1);
                    d10 = vaddw_s32(d10, vget_low_s32(pl));
                    d11 = vaddw_high_s32(d11, pl);
                    d12 = vaddw_s32(d12, vget_low_s32(ph));
                    d13 = vaddw_high_s32(d13, ph);
                    pl = vmull_s16(bl, v2);
                    ph = vmull_s16(bh, v2);
                    d20 = vaddw_s32(d20, vget_low_s32(pl));
                    d21 = vaddw_high_s32(d21, pl);
                    d22 = vaddw_s32(d22, vget_low_s32(ph));
                    d23 = vaddw_high_s32(d23, ph);
                    pl = vmull_s16(bl, v3);
                    ph = vmull_s16(bh, v3);
                    d30 = vaddw_s32(d30, vget_low_s32(pl));
                    d31 = vaddw_high_s32(d31, pl);
                    d32 = vaddw_s32(d32, vget_low_s32(ph));
                    d33 = vaddw_high_s32(d33, ph);
                }
                vst1q_s64(c + (i + 0u) * n + j + 0u, d00);
                vst1q_s64(c + (i + 0u) * n + j + 2u, d01);
                vst1q_s64(c + (i + 0u) * n + j + 4u, d02);
                vst1q_s64(c + (i + 0u) * n + j + 6u, d03);
                vst1q_s64(c + (i + 1u) * n + j + 0u, d10);
                vst1q_s64(c + (i + 1u) * n + j + 2u, d11);
                vst1q_s64(c + (i + 1u) * n + j + 4u, d12);
                vst1q_s64(c + (i + 1u) * n + j + 6u, d13);
                vst1q_s64(c + (i + 2u) * n + j + 0u, d20);
                vst1q_s64(c + (i + 2u) * n + j + 2u, d21);
                vst1q_s64(c + (i + 2u) * n + j + 4u, d22);
                vst1q_s64(c + (i + 2u) * n + j + 6u, d23);
                vst1q_s64(c + (i + 3u) * n + j + 0u, d30);
                vst1q_s64(c + (i + 3u) * n + j + 2u, d31);
                vst1q_s64(c + (i + 3u) * n + j + 4u, d32);
                vst1q_s64(c + (i + 3u) * n + j + 6u, d33);
            }
            for (; j < je; j++) {
                int64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                for (size_t p = 0; p < k; p++) {
                    const int64_t bv = b[p * n + j];
                    t0 += (int64_t)a0[p] * bv;
                    t1 += (int64_t)a1[p] * bv;
                    t2 += (int64_t)a2[p] * bv;
                    t3 += (int64_t)a3[p] * bv;
                }
                c[(i + 0u) * n + j] = t0;
                c[(i + 1u) * n + j] = t1;
                c[(i + 2u) * n + j] = t2;
                c[(i + 3u) * n + j] = t3;
            }
        }
        for (; i < r1; i++) {
            const int16_t *ar = a + i * k;
            size_t j = jb;
            for (; j + 8u <= je; j += 8u) {
                int64x2_t d0 = vdupq_n_s64(0), d1 = vdupq_n_s64(0),
                          d2 = vdupq_n_s64(0), d3 = vdupq_n_s64(0);
                for (size_t p = 0; p < k; p++) {
                    const int16x8_t bv = vld1q_s16(b + p * n + j);
                    const int16x4_t av = vdup_n_s16(ar[p]);
                    const int32x4_t pl = vmull_s16(vget_low_s16(bv), av);
                    const int32x4_t ph = vmull_s16(vget_high_s16(bv), av);
                    d0 = vaddw_s32(d0, vget_low_s32(pl));
                    d1 = vaddw_high_s32(d1, pl);
                    d2 = vaddw_s32(d2, vget_low_s32(ph));
                    d3 = vaddw_high_s32(d3, ph);
                }
                vst1q_s64(c + i * n + j + 0u, d0);
                vst1q_s64(c + i * n + j + 2u, d1);
                vst1q_s64(c + i * n + j + 4u, d2);
                vst1q_s64(c + i * n + j + 6u, d3);
            }
            for (; j < je; j++) {
                int64_t acc = 0;
                for (size_t p = 0; p < k; p++) {
                    acc += (int64_t)ar[p] * (int64_t)b[p * n + j];
                }
                c[i * n + j] = acc;
            }
        }
    }
}

static void run_neon_exact(const int16_t *a, const int16_t *b, int32_t *c32,
                           int64_t *c64, size_t m, size_t n, size_t k,
                           int is_i64)
{
    const uint32_t pcores = i16_pcore_count();
    const double ops = 2.0 * (double)m * (double)n * (double)k;
    int split_cols = 0;
    size_t work = (m + 3u) / 4u;
    if (m < 4u * pcores && n > m) {
        split_cols = 1;
        work = (n + 7u) / 8u;
    }
    uint32_t parts = ops < 2.0e5 ? 1u : pcores;
    if (parts > work) {
        parts = work > 0 ? (uint32_t)work : 1u;
    }
    i16_neon_job job = {
        .a = a,
        .b = b,
        .c32 = c32,
        .c64 = c64,
        .m = m,
        .n = n,
        .k = k,
        .is_i64 = is_i64,
        .split_cols = split_cols,
        .parts = parts,
    };
    i16_neon_pool_run(is_i64 ? neon_i64_tile_worker : neon_i32_tile_worker,
                      &job, parts);
}

// ============================================================================
// Benchmark state and helpers
// ============================================================================

@interface BMVsI16State : NSObject
@property(nonatomic) i16_ours_kind oursKind;
@property(nonatomic) int isI64;
@property(nonatomic) uint32_t m;
@property(nonatomic) uint32_t n;
@property(nonatomic) uint32_t k;
@property(nonatomic) int corrupt;
@property(nonatomic) i16_base_kind base;
@property(nonatomic) int oursUseEvent;
@property(nonatomic) double oursGpuMedianNs;
@property(nonatomic) double gpuMedianNs;

@property(nonatomic) bm_gpu_i16gemm *gpuEng;
@property(nonatomic) bm_i16gemm_hetero *hetEng;
@property(nonatomic, strong) id<MTLBuffer> oursBufA;
@property(nonatomic, strong) id<MTLBuffer> oursBufB;
@property(nonatomic, strong) id<MTLBuffer> oursBufC;

@property(nonatomic) int16_t *oursA;
@property(nonatomic) int16_t *oursB;
@property(nonatomic) int32_t *oursC32;
@property(nonatomic) int64_t *oursC64;

@property(nonatomic) int16_t *baseA16;
@property(nonatomic) int16_t *baseB16;
@property(nonatomic) int32_t *baseC32;
@property(nonatomic) int64_t *baseC64;

@property(nonatomic) float *af;
@property(nonatomic) float *bf;
@property(nonatomic) float *cf;
@property(nonatomic) double *ad;
@property(nonatomic) double *bd;
@property(nonatomic) double *cd;

@property(nonatomic, strong) id<MTLBuffer> mpsA;
@property(nonatomic, strong) id<MTLBuffer> mpsB;
@property(nonatomic, strong) id<MTLBuffer> mpsC;
@property(nonatomic) NSUInteger rowA;
@property(nonatomic) NSUInteger rowB;
@property(nonatomic) NSUInteger rowC;
@property(nonatomic, strong) MPSMatrix *left;
@property(nonatomic, strong) MPSMatrix *right;
@property(nonatomic, strong) MPSMatrix *result;
@property(nonatomic, strong) MPSMatrixMultiplication *mps;

@property(nonatomic, strong) id<MTLBuffer> graphA;
@property(nonatomic, strong) id<MTLBuffer> graphB;
@property(nonatomic, strong) id<MTLBuffer> graphC;
@property(nonatomic, strong) MPSGraphExecutable *execL1;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *inputsL1;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *resultsL1;
@property(nonatomic, strong) MPSGraphExecutable *execL0;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *inputsL0;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *resultsL0;
@end

@implementation BMVsI16State
- (void)dealloc
{
    bm_gpu_i16gemm_free(_gpuEng);
    bm_i16gemm_hetero_free(_hetEng);
    if (_oursKind == I16_OURS_SME) {
        free(_oursA);
        free(_oursB);
        free(_oursC32);
        free(_oursC64);
    }
    free(_baseA16);
    free(_baseB16);
    free(_baseC32);
    free(_baseC64);
    free(_af);
    free(_bf);
    free(_cf);
    free(_ad);
    free(_bd);
    free(_cd);
}
@end

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static void *alloc_aligned(size_t bytes)
{
    void *ptr = NULL;
    const size_t sz = bytes > 0 ? bytes : 64u;
    if (posix_memalign(&ptr, 4096u, sz) != 0) {
        return NULL;
    }
    return ptr;
}

static bm_status open_metal(char *message, size_t message_size)
{
    if (g_i16_device != nil) {
        return BM_OK;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size,
                 "Metal refused the command queue or shared event");
        return BM_ERR_METAL;
    }
    g_i16_device = dev;
    g_i16_queue = q;
    g_i16_event = ev;
    return BM_OK;
}

static int max_abs_for_f32_exact(uint32_t k)
{
    if (k == 0) {
        return 127;
    }
    const double lim = floor(sqrt(16777215.0 / (double)k));
    int v = (int)lim;
    if (v < 1) {
        v = 1;
    }
    if (v > 127) {
        v = 127;
    }
    return v;
}

static void fill_i16_inputs(int16_t *dst, size_t count, uint32_t seed,
                            int full_range, int max_abs)
{
    uint32_t s = seed != 0 ? seed : 1u;
    if (full_range) {
        for (size_t i = 0; i < count; i++) {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            dst[i] = (int16_t)(s & 0xffffu);
        }
        return;
    }
    const uint32_t span = (uint32_t)(2 * max_abs + 1);
    for (size_t i = 0; i < count; i++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        dst[i] = (int16_t)((int)(s % span) - max_abs);
    }
}

static void convert_f64_to_i64(const double *src, int64_t *dst, size_t count)
{
    size_t i = 0;
    for (; i + 4u <= count; i += 4u) {
        vst1q_s64(dst + i + 0u, vcvtq_s64_f64(vld1q_f64(src + i + 0u)));
        vst1q_s64(dst + i + 2u, vcvtq_s64_f64(vld1q_f64(src + i + 2u)));
    }
    for (; i < count; i++) {
        dst[i] = (int64_t)src[i];
    }
}

static bm_status wait_event_spin(id<MTLCommandBuffer> cb, uint64_t val)
{
    const uint64_t deadline = bm_cpu_now_ns() + I16_SPIN_TIMEOUT_NS;
    while (g_i16_event.signaledValue < val) {
        if (bm_cpu_now_ns() > deadline) {
            [g_i16_event waitUntilSignaledValue:val timeoutMS:1000];
            if (g_i16_event.signaledValue < val) {
                return BM_ERR_GPU;
            }
            break;
        }
        __asm__ volatile("yield");
    }
    if (cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return BM_OK;
}

static bm_status run_base_candidate(BMVsI16State *st, i16_base_kind kind,
                                    double *gpu_ns_out)
{
    const int m = (int)st.m;
    const int n = (int)st.n;
    const int k = (int)st.k;
    const size_t mk = (size_t)st.m * st.k;
    const size_t kn = (size_t)st.k * st.n;
    const size_t mn = (size_t)st.m * st.n;

    switch (kind) {
    case I16_BASE_SGEMM_E2E:
        vDSP_vflt16(st.baseA16, 1, st.af, 1, (vDSP_Length)mk);
        vDSP_vflt16(st.baseB16, 1, st.bf, 1, (vDSP_Length)kn);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f,
                    st.af, k, st.bf, n, 0.0f, st.cf, n);
        vDSP_vfix32(st.cf, 1, st.baseC32, 1, (vDSP_Length)mn);
        return BM_OK;
    case I16_BASE_SGEMM_PURE:
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f,
                    st.af, k, st.bf, n, 0.0f, st.cf, n);
        return BM_OK;
    case I16_BASE_SBLAS2_PURE:
        if (st.n == 1u) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, m, k, 1.0f, st.af, k,
                        st.bf, 1, 0.0f, st.cf, 1);
        } else if (st.m == 1u) {
            cblas_sgemv(CblasRowMajor, CblasTrans, k, n, 1.0f, st.bf, n, st.af,
                        1, 0.0f, st.cf, 1);
        } else if (st.k == 1u) {
            vDSP_vclr(st.cf, 1, (vDSP_Length)mn);
            cblas_sger(CblasRowMajor, m, n, 1.0f, st.af, 1, st.bf, 1, st.cf, n);
        }
        return BM_OK;
    case I16_BASE_DGEMM_E2E:
        vDSP_vflt16D(st.baseA16, 1, st.ad, 1, (vDSP_Length)mk);
        vDSP_vflt16D(st.baseB16, 1, st.bd, 1, (vDSP_Length)kn);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0,
                    st.ad, k, st.bd, n, 0.0, st.cd, n);
        convert_f64_to_i64(st.cd, st.baseC64, mn);
        return BM_OK;
    case I16_BASE_DGEMM_PURE:
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0,
                    st.ad, k, st.bd, n, 0.0, st.cd, n);
        return BM_OK;
    case I16_BASE_DBLAS2_PURE:
        if (st.n == 1u) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, m, k, 1.0, st.ad, k, st.bd,
                        1, 0.0, st.cd, 1);
        } else if (st.m == 1u) {
            cblas_dgemv(CblasRowMajor, CblasTrans, k, n, 1.0, st.bd, n, st.ad,
                        1, 0.0, st.cd, 1);
        } else if (st.k == 1u) {
            vDSP_vclrD(st.cd, 1, (vDSP_Length)mn);
            cblas_dger(CblasRowMajor, m, n, 1.0, st.ad, 1, st.bd, 1, st.cd, n);
        }
        return BM_OK;
    case I16_BASE_MPS_WAIT:
    case I16_BASE_MPS_EV:
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_i16_queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            [st.mps encodeToCommandBuffer:cb
                               leftMatrix:st.left
                              rightMatrix:st.right
                             resultMatrix:st.result];
            if (kind == I16_BASE_MPS_EV && gpu_ns_out == NULL) {
                const uint64_t val = ++g_i16_signals;
                [cb encodeSignalEvent:g_i16_event value:val];
                [cb commit];
                return wait_event_spin(cb, val);
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                return BM_ERR_GPU;
            }
            if (gpu_ns_out != NULL) {
                const CFTimeInterval s = cb.GPUStartTime;
                const CFTimeInterval e = cb.GPUEndTime;
                *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
            }
            return BM_OK;
        }
    case I16_BASE_GRAPH_L1_WAIT:
    case I16_BASE_GRAPH_L1_EV:
    case I16_BASE_GRAPH_L0_WAIT:
    case I16_BASE_GRAPH_L0_EV:
        @autoreleasepool {
            const int is_l1 = (kind == I16_BASE_GRAPH_L1_WAIT ||
                               kind == I16_BASE_GRAPH_L1_EV);
            const int use_ev = (kind == I16_BASE_GRAPH_L1_EV ||
                                kind == I16_BASE_GRAPH_L0_EV);
            MPSGraphExecutable *exec = is_l1 ? st.execL1 : st.execL0;
            NSArray<MPSGraphTensorData *> *ins =
                is_l1 ? st.inputsL1 : st.inputsL0;
            NSArray<MPSGraphTensorData *> *outs =
                is_l1 ? st.resultsL1 : st.resultsL0;
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_i16_queue];
            if (mcb == nil || exec == nil) {
                return BM_ERR_METAL;
            }
            [exec encodeToCommandBuffer:mcb
                            inputsArray:ins
                           resultsArray:outs
                    executionDescriptor:nil];
            if (use_ev && gpu_ns_out == NULL) {
                const uint64_t val = ++g_i16_signals;
                [mcb encodeSignalEvent:g_i16_event value:val];
                [mcb commit];
                return wait_event_spin(mcb, val);
            }
            [mcb commit];
            [mcb waitUntilCompleted];
            if (mcb.status == MTLCommandBufferStatusError) {
                return BM_ERR_GPU;
            }
            if (gpu_ns_out != NULL) {
                const CFTimeInterval s = mcb.GPUStartTime;
                const CFTimeInterval e = mcb.GPUEndTime;
                *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
            }
            return BM_OK;
        }
    case I16_BASE_COUNT:
        break;
    }
    return BM_ERR_ARG;
}

static int64_t base_val_at(BMVsI16State *st, i16_base_kind kind, uint64_t row,
                           uint64_t col)
{
    const size_t idx = (size_t)row * st.n + col;
    switch (kind) {
    case I16_BASE_SGEMM_E2E:
        return (int64_t)st.baseC32[idx];
    case I16_BASE_SGEMM_PURE:
    case I16_BASE_SBLAS2_PURE:
        return (int64_t)st.cf[idx];
    case I16_BASE_DGEMM_E2E:
        return st.baseC64[idx];
    case I16_BASE_DGEMM_PURE:
    case I16_BASE_DBLAS2_PURE:
        return (int64_t)st.cd[idx];
    case I16_BASE_MPS_WAIT:
    case I16_BASE_MPS_EV: {
        const uint8_t *base = st.mpsC.contents;
        const float v = ((const float *)(base + row * st.rowC))[col];
        return (int64_t)v;
    }
    case I16_BASE_GRAPH_L1_WAIT:
    case I16_BASE_GRAPH_L1_EV:
    case I16_BASE_GRAPH_L0_WAIT:
    case I16_BASE_GRAPH_L0_EV: {
        const int32_t *base = st.graphC.contents;
        return (int64_t)base[idx];
    }
    case I16_BASE_COUNT:
        break;
    }
    return 0;
}

static int base_is_finite_at(BMVsI16State *st, i16_base_kind kind, uint64_t row,
                             uint64_t col)
{
    const size_t idx = (size_t)row * st.n + col;
    switch (kind) {
    case I16_BASE_SGEMM_PURE:
    case I16_BASE_SBLAS2_PURE:
        return isfinite(st.cf[idx]);
    case I16_BASE_DGEMM_PURE:
    case I16_BASE_DBLAS2_PURE:
        return isfinite(st.cd[idx]);
    case I16_BASE_MPS_WAIT:
    case I16_BASE_MPS_EV: {
        const uint8_t *base = st.mpsC.contents;
        return isfinite(((const float *)(base + row * st.rowC))[col]);
    }
    default:
        return 1;
    }
}

static void corrupt_entry(BMVsI16State *st, int side, int restore,
                          int64_t *saved_i, double *saved_d)
{
    if (side == VS_OURS) {
        if (st.isI64) {
            if (!restore) {
                *saved_i = st.oursC64[0];
                st.oursC64[0] = *saved_i ^ 1LL;
            } else {
                st.oursC64[0] = *saved_i;
            }
        } else {
            if (!restore) {
                *saved_i = st.oursC32[0];
                st.oursC32[0] = (int32_t)((uint32_t)st.oursC32[0] ^ 1u);
            } else {
                st.oursC32[0] = (int32_t)*saved_i;
            }
        }
        return;
    }
    switch (st.base) {
    case I16_BASE_SGEMM_E2E:
        if (!restore) {
            *saved_i = st.baseC32[0];
            st.baseC32[0] = (int32_t)((uint32_t)st.baseC32[0] ^ 1u);
        } else {
            st.baseC32[0] = (int32_t)*saved_i;
        }
        break;
    case I16_BASE_SGEMM_PURE:
    case I16_BASE_SBLAS2_PURE:
        if (!restore) {
            *saved_d = (double)st.cf[0];
            st.cf[0] = NAN;
        } else {
            st.cf[0] = (float)*saved_d;
        }
        break;
    case I16_BASE_DGEMM_E2E:
        if (!restore) {
            *saved_i = st.baseC64[0];
            st.baseC64[0] = *saved_i ^ 1LL;
        } else {
            st.baseC64[0] = *saved_i;
        }
        break;
    case I16_BASE_DGEMM_PURE:
    case I16_BASE_DBLAS2_PURE:
        if (!restore) {
            *saved_d = st.cd[0];
            st.cd[0] = NAN;
        } else {
            st.cd[0] = *saved_d;
        }
        break;
    case I16_BASE_MPS_WAIT:
    case I16_BASE_MPS_EV: {
        float *p = st.mpsC.contents;
        if (!restore) {
            *saved_d = (double)p[0];
            p[0] = NAN;
        } else {
            p[0] = (float)*saved_d;
        }
        break;
    }
    case I16_BASE_GRAPH_L1_WAIT:
    case I16_BASE_GRAPH_L1_EV:
    case I16_BASE_GRAPH_L0_WAIT:
    case I16_BASE_GRAPH_L0_EV: {
        int32_t *p = st.graphC.contents;
        if (!restore) {
            *saved_i = p[0];
            p[0] = (int32_t)((uint32_t)p[0] ^ 1u);
        } else {
            p[0] = (int32_t)*saved_i;
        }
        break;
    }
    case I16_BASE_COUNT:
        break;
    }
}

static int64_t ref_dot_i64(const int16_t *a, const int16_t *b, uint32_t n,
                           uint32_t k, uint64_t row, uint64_t col)
{
    const int16_t *ar = a + row * k;
    const int16_t *bc = b + col;
    int64_t sum = 0;
    for (uint32_t p = 0; p < k; p++) {
        sum += (int64_t)ar[p] * (int64_t)bc[(size_t)p * n];
    }
    return sum;
}

static uint64_t count_sampled_mismatches_base(BMVsI16State *st,
                                              i16_base_kind kind)
{
    uint64_t index[I16_CHECKS];
    bm_apple_sample_indices(st.m, st.n, 0x74u, index, I16_CHECKS);
    uint64_t failed = 0;
    for (size_t e = 0; e < I16_CHECKS; e++) {
        const uint64_t row = index[e] / st.n;
        const uint64_t col = index[e] % st.n;
        const int64_t want64 =
            ref_dot_i64(st.baseA16, st.baseB16, st.n, st.k, row, col);
        if (!base_is_finite_at(st, kind, row, col)) {
            failed++;
            continue;
        }
        const int64_t got = base_val_at(st, kind, row, col);
        if (st.isI64) {
            failed += got != want64;
        } else {
            const int32_t want32 = (int32_t)(uint32_t)(uint64_t)want64;
            failed += got != (int64_t)want32;
        }
    }
    return failed;
}

static void check_entries(BMVsI16State *st, int side, int *pass, char *text,
                          size_t size)
{
    uint64_t index[I16_CHECKS];
    bm_apple_sample_indices(st.m, st.n, 0x74u, index, I16_CHECKS);
    uint64_t failed = 0;
    if (side == VS_OURS) {
        for (size_t e = 0; e < I16_CHECKS; e++) {
            const uint64_t row = index[e] / st.n;
            const uint64_t col = index[e] % st.n;
            const int64_t want64 =
                ref_dot_i64(st.oursA, st.oursB, st.n, st.k, row, col);
            if (st.isI64) {
                failed += st.oursC64[row * st.n + col] != want64;
            } else {
                const int32_t want32 = (int32_t)(uint32_t)(uint64_t)want64;
                failed += st.oursC32[row * st.n + col] != want32;
            }
        }
    } else {
        failed = count_sampled_mismatches_base(st, st.base);
    }
    *pass = failed == 0;
    const double gns = side == VS_BASE ? st.gpuMedianNs : st.oursGpuMedianNs;
    if (gns > 0.0) {
        snprintf(text, size,
                 "exact sampled=%d exact_mismatches=%llu tol=0 gpu_ns=%.1f",
                 I16_CHECKS, (unsigned long long)failed, gns);
    } else {
        snprintf(text, size, "exact sampled=%d exact_mismatches=%llu tol=0",
                 I16_CHECKS, (unsigned long long)failed);
    }
}

static void prove_check_fails(BMVsI16State *st, int side, int *pass, char *text,
                              size_t size)
{
    int64_t si = 0;
    double sd = 0.0;
    corrupt_entry(st, side, 0, &si, &sd);
    int corrupted_pass = 0;
    char corrupted[160];
    check_entries(st, side, &corrupted_pass, corrupted, sizeof corrupted);
    corrupt_entry(st, side, 1, &si, &sd);
    if (corrupted_pass) {
        *pass = 0;
        snprintf(text, size, "check accepted corrupted entry (0, 0)");
    }
}

static bm_status trial_base_candidate(BMVsI16State *st, i16_base_kind kind,
                                      double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 3 || warmed < I16_TRIAL_WARM_NS; w++) {
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status rc = run_base_candidate(st, kind, NULL);
        if (rc != BM_OK) {
            return rc;
        }
        const uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
        if (w >= 31 || (w >= 0 && dt >= 50000000ull)) {
            break;
        }
    }
    double walls[I16_TRIAL_SAMPLES];
    double gpus[I16_TRIAL_SAMPLES];
    for (int i = 0; i < I16_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status rc =
            run_base_candidate(st, kind, gpu_ns_out != NULL ? &gns : NULL);
        if (rc != BM_OK) {
            return rc;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, I16_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[I16_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, I16_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[I16_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static int build_graph_exec(BMVsI16State *st, MPSGraphOptimization level,
                            MPSGraphExecutable **exec_out,
                            NSArray<MPSGraphTensorData *> **ins_out,
                            NSArray<MPSGraphTensorData *> **outs_out)
{
    @try {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sa = @[ @(st.m), @(st.k) ];
        NSArray<NSNumber *> *sb = @[ @(st.k), @(st.n) ];
        NSArray<NSNumber *> *sc = @[ @(st.m), @(st.n) ];
        MPSGraphTensor *ta = [g placeholderWithShape:sa
                                            dataType:MPSDataTypeInt16
                                                name:@"A"];
        MPSGraphTensor *tb = [g placeholderWithShape:sb
                                            dataType:MPSDataTypeInt16
                                                name:@"B"];
        MPSGraphTensor *taf = [g castTensor:ta
                                     toType:MPSDataTypeFloat32
                                       name:@"Af"];
        MPSGraphTensor *tbf = [g castTensor:tb
                                     toType:MPSDataTypeFloat32
                                       name:@"Bf"];
        MPSGraphTensor *tcf =
            [g matrixMultiplicationWithPrimaryTensor:taf
                                     secondaryTensor:tbf
                                                name:@"C"];
        MPSGraphTensor *tci = [g castTensor:tcf
                                     toType:MPSDataTypeInt32
                                       name:@"Ci"];
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_i16_device];
        MPSGraphCompilationDescriptor *cdesc =
            [[MPSGraphCompilationDescriptor alloc] init];
        cdesc.optimizationLevel = level;
        MPSGraphShapedType *sta =
            [[MPSGraphShapedType alloc] initWithShape:sa
                                             dataType:MPSDataTypeInt16];
        MPSGraphShapedType *stb =
            [[MPSGraphShapedType alloc] initWithShape:sb
                                             dataType:MPSDataTypeInt16];
        MPSGraphExecutable *exec =
            [g compileWithDevice:gdev
                           feeds:@{ta : sta, tb : stb}
                   targetTensors:@[ tci ]
                targetOperations:nil
           compilationDescriptor:cdesc];
        if (exec == nil) {
            return 0;
        }
        MPSGraphTensorData *tda =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st.graphA
                                                    shape:sa
                                                 dataType:MPSDataTypeInt16];
        MPSGraphTensorData *tdb =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st.graphB
                                                    shape:sb
                                                 dataType:MPSDataTypeInt16];
        MPSGraphTensorData *tdc =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st.graphC
                                                    shape:sc
                                                 dataType:MPSDataTypeInt32];
        NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fmap =
            @{ta : tda, tb : tdb};
        NSMutableArray<MPSGraphTensorData *> *ins =
            [NSMutableArray arrayWithCapacity:exec.feedTensors.count];
        for (MPSGraphTensor *ft in exec.feedTensors) {
            MPSGraphTensorData *td = fmap[ft];
            if (td == nil) {
                return 0;
            }
            [ins addObject:td];
        }
        NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *tmap =
            @{tci : tdc};
        NSMutableArray<MPSGraphTensorData *> *outs =
            [NSMutableArray arrayWithCapacity:exec.targetTensors.count];
        for (MPSGraphTensor *tt in exec.targetTensors) {
            MPSGraphTensorData *td = tmap[tt];
            if (td == nil) {
                return 0;
            }
            [outs addObject:td];
        }
        *exec_out = exec;
        *ins_out = ins;
        *outs_out = outs;
        return 1;
    } @catch (NSException *ex) {
        (void)ex;
        return 0;
    }
}

static const char *base_call_name(BMVsI16State *st, i16_base_kind kind)
{
    switch (kind) {
    case I16_BASE_SGEMM_E2E:
        return "sgemm.e2e";
    case I16_BASE_SGEMM_PURE:
        return "sgemm.pure";
    case I16_BASE_SBLAS2_PURE:
        if (st.n == 1u) {
            return "sgemv.pure";
        }
        if (st.m == 1u) {
            return "sgemv.t.pure";
        }
        return "sger.pure";
    case I16_BASE_MPS_WAIT:
        return "mps.i16";
    case I16_BASE_MPS_EV:
        return "mps.i16.ev";
    case I16_BASE_GRAPH_L1_WAIT:
        return "mpsg.l1";
    case I16_BASE_GRAPH_L1_EV:
        return "mpsg.l1.ev";
    case I16_BASE_GRAPH_L0_WAIT:
        return "mpsg.l0";
    case I16_BASE_GRAPH_L0_EV:
        return "mpsg.l0.ev";
    case I16_BASE_DGEMM_E2E:
        return "dgemm.e2e";
    case I16_BASE_DGEMM_PURE:
        return "dgemm.pure";
    case I16_BASE_DBLAS2_PURE:
        if (st.n == 1u) {
            return "dgemv.pure";
        }
        if (st.m == 1u) {
            return "dgemv.t.pure";
        }
        return "dger.pure";
    case I16_BASE_COUNT:
        break;
    }
    return "unknown";
}

static int is_gpu_base(i16_base_kind kind)
{
    return kind == I16_BASE_MPS_WAIT || kind == I16_BASE_MPS_EV ||
           kind == I16_BASE_GRAPH_L1_WAIT || kind == I16_BASE_GRAPH_L1_EV ||
           kind == I16_BASE_GRAPH_L0_WAIT || kind == I16_BASE_GRAPH_L0_EV;
}

static bm_status run_ours_gpu_once(BMVsI16State *st, int use_event,
                                   double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_i16_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        const bm_i16gemm_out_mode om =
            st.isI64 ? BM_I16GEMM_OUT_I64 : BM_I16GEMM_OUT_I32;
        bm_status status = bm_gpu_i16gemm_encode(
            st.gpuEng, (__bridge void *)cb, st.m, st.n, st.k,
            (__bridge void *)st.oursBufA, 0u, (__bridge void *)st.oursBufB, 0u,
            (__bridge void *)st.oursBufC, 0u, om);
        if (status != BM_OK) {
            return status;
        }
        if (use_event && gpu_ns_out == NULL) {
            const uint64_t val = ++g_i16_signals;
            [cb encodeSignalEvent:g_i16_event value:val];
            [cb commit];
            return wait_event_spin(cb, val);
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            const CFTimeInterval s = cb.GPUStartTime;
            const CFTimeInterval e = cb.GPUEndTime;
            *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
        }
        return BM_OK;
    }
}

static bm_status trial_ours_gpu(BMVsI16State *st, int use_event,
                                double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 3 || warmed < I16_TRIAL_WARM_NS; w++) {
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status rc = run_ours_gpu_once(st, use_event, NULL);
        if (rc != BM_OK) {
            return rc;
        }
        const uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
        if (w >= 31 || (w >= 0 && dt >= 50000000ull)) {
            break;
        }
    }
    double walls[I16_TRIAL_SAMPLES];
    double gpus[I16_TRIAL_SAMPLES];
    for (int i = 0; i < I16_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status rc =
            run_ours_gpu_once(st, use_event, gpu_ns_out != NULL ? &gns : NULL);
        if (rc != BM_OK) {
            return rc;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, I16_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[I16_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, I16_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[I16_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status run_ours_once(BMVsI16State *st)
{
    if (st.oursKind == I16_OURS_GPU) {
        return run_ours_gpu_once(st, st.oursUseEvent, NULL);
    }
    if (st.oursKind == I16_OURS_HETERO) {
        const bm_i16gemm_out_mode om =
            st.isI64 ? BM_I16GEMM_OUT_I64 : BM_I16GEMM_OUT_I32;
        return bm_i16gemm_hetero_run(st.hetEng, st.m, st.n, st.k,
                                     (__bridge void *)st.oursBufA, 0u,
                                     (__bridge void *)st.oursBufB, 0u,
                                     (__bridge void *)st.oursBufC, 0u, om,
                                     NULL);
    }
    if (st.isI64) {
        return bm_sme_i16gemm_i64(st.m, st.n, st.k, st.oursA, st.oursB,
                                  st.oursC64, 0);
    }
    return bm_sme_i16gemm_i32(st.m, st.n, st.k, st.oursA, st.oursB, st.oursC32,
                              0);
}

static bm_status i16_vs_sample(void *ctx, int side, uint32_t calls,
                               uint64_t *ns)
{
    BMVsI16State *st = (__bridge BMVsI16State *)ctx;
    @autoreleasepool {
        const uint64_t begin = bm_cpu_now_ns();
        for (uint32_t i = 0; i < calls; i++) {
            const bm_status status = side == VS_OURS
                                         ? run_ours_once(st)
                                         : run_base_candidate(st, st.base, NULL);
            if (status != BM_OK) {
                return status;
            }
        }
        *ns = bm_cpu_now_ns() - begin;
    }
    return BM_OK;
}

static void i16_vs_release(void *ctx)
{
    if (ctx != NULL) {
        (void)CFBridgingRelease(ctx);
    }
}

static double trial_neon_and_verify(BMVsI16State *st, int32_t *out32,
                                    int64_t *out64, int *exact_ok)
{
    const uint64_t v0 = bm_cpu_now_ns();
    run_neon_exact(st.oursA, st.oursB, out32, out64, st.m, st.n, st.k,
                   st.isI64);
    const uint64_t first_dt = bm_cpu_now_ns() - v0;
    uint64_t index[I16_CHECKS];
    bm_apple_sample_indices(st.m, st.n, 0x74u, index, I16_CHECKS);
    uint64_t bad = 0;
    for (size_t e = 0; e < I16_CHECKS; e++) {
        const uint64_t row = index[e] / st.n;
        const uint64_t col = index[e] % st.n;
        const int64_t want64 =
            ref_dot_i64(st.oursA, st.oursB, st.n, st.k, row, col);
        if (st.isI64) {
            bad += out64[row * st.n + col] != want64;
        } else {
            const int32_t want32 = (int32_t)(uint32_t)(uint64_t)want64;
            bad += out32[row * st.n + col] != want32;
        }
    }
    *exact_ok = bad == 0;
    if (bad != 0) {
        return INFINITY;
    }
    if (first_dt >= 500000000ull) {
        return (double)first_dt;
    }
    uint64_t warmed = 0;
    int slow = 0;
    for (int w = 0; w < 2 || warmed < I16_TRIAL_WARM_NS; w++) {
        const uint64_t t0 = bm_cpu_now_ns();
        run_neon_exact(st.oursA, st.oursB, out32, out64, st.m, st.n, st.k,
                       st.isI64);
        const uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
        if (dt >= 50000000ull) {
            slow = 1;
            break;
        }
        if (w >= 15) {
            break;
        }
    }
    const int nsamples = slow ? 3 : I16_TRIAL_SAMPLES;
    double times[I16_TRIAL_SAMPLES];
    for (int i = 0; i < nsamples; i++) {
        const uint64_t t0 = bm_cpu_now_ns();
        run_neon_exact(st.oursA, st.oursB, out32, out64, st.m, st.n, st.k,
                       st.isI64);
        times[i] = (double)(bm_cpu_now_ns() - t0);
    }
    qsort(times, (size_t)nsamples, sizeof times[0], cmp_double);
    return times[nsamples / 2];
}

// Full-matrix 2048^3 exact verification across all 4,194,304 elements against
// the independent pure-integer NEON reference (whose 256 sampled elements were
// already cross-checked against scalar int64 dot products).
static void check_exact_2048(BMVsI16State *st, const int32_t *ref32,
                             const int64_t *ref64, char *ours_text,
                             size_t ours_size, char *base_text,
                             size_t base_size, int *ours_pass, int *base_pass)
{
    const size_t elems = (size_t)I16_EXACT_SIDE * I16_EXACT_SIDE;
    uint64_t ours_diff = 0;
    uint64_t base_diff = 0;
    const int is_hetero = (st.oursKind == I16_OURS_HETERO);
    if (is_hetero) {
        const uint32_t splits[3] = {BM_I16GEMM_HETERO_AUTO, 1024u, 777u};
        const bm_i16gemm_out_mode om =
            st.isI64 ? BM_I16GEMM_OUT_I64 : BM_I16GEMM_OUT_I32;
        for (int sp = 0; sp < 3; sp++) {
            bm_i16gemm_hetero_set_split(st.hetEng, splits[sp]);
            memset(st.oursBufC.contents, 0,
                   elems * (st.isI64 ? sizeof(int64_t) : sizeof(int32_t)));
            if (bm_i16gemm_hetero_run(st.hetEng, I16_EXACT_SIDE, I16_EXACT_SIDE,
                                      I16_EXACT_SIDE,
                                      (__bridge void *)st.oursBufA, 0u,
                                      (__bridge void *)st.oursBufB, 0u,
                                      (__bridge void *)st.oursBufC, 0u, om,
                                      NULL) != BM_OK) {
                ours_diff += elems;
                continue;
            }
            if (st.isI64) {
                if (memcmp(st.oursC64, ref64, elems * sizeof(int64_t)) != 0) {
                    for (size_t i = 0; i < elems; i++) {
                        ours_diff += st.oursC64[i] != ref64[i];
                    }
                }
            } else {
                if (memcmp(st.oursC32, ref32, elems * sizeof(int32_t)) != 0) {
                    for (size_t i = 0; i < elems; i++) {
                        ours_diff += st.oursC32[i] != ref32[i];
                    }
                }
            }
        }
        bm_i16gemm_hetero_set_split(st.hetEng, BM_I16GEMM_HETERO_AUTO);
        (void)run_ours_once(st);
    } else if (st.isI64) {
        if (memcmp(st.oursC64, ref64, elems * sizeof(int64_t)) != 0) {
            for (size_t i = 0; i < elems; i++) {
                ours_diff += st.oursC64[i] != ref64[i];
            }
        }
    } else {
        if (memcmp(st.oursC32, ref32, elems * sizeof(int32_t)) != 0) {
            for (size_t i = 0; i < elems; i++) {
                ours_diff += st.oursC32[i] != ref32[i];
            }
        }
    }
    if (st.isI64) {
        for (size_t i = 0; i < elems; i++) {
            const uint64_t row = i / I16_EXACT_SIDE;
            const uint64_t col = i % I16_EXACT_SIDE;
            if (!base_is_finite_at(st, st.base, row, col) ||
                base_val_at(st, st.base, row, col) != ref64[i]) {
                base_diff++;
            }
        }
    } else {
        for (size_t i = 0; i < elems; i++) {
            const uint64_t row = i / I16_EXACT_SIDE;
            const uint64_t col = i % I16_EXACT_SIDE;
            if (!base_is_finite_at(st, st.base, row, col) ||
                base_val_at(st, st.base, row, col) != (int64_t)ref32[i]) {
                base_diff++;
            }
        }
    }
    *ours_pass = ours_diff == 0;
    *base_pass = base_diff == 0;
    if (is_hetero) {
        snprintf(ours_text, ours_size,
                 "exact=%zu splits=3 exact_mismatches=%llu tol=0", elems,
                 (unsigned long long)ours_diff);
    } else if (st.oursGpuMedianNs > 0.0) {
        snprintf(ours_text, ours_size,
                 "exact=%zu exact_mismatches=%llu tol=0 gpu_ns=%.1f", elems,
                 (unsigned long long)ours_diff, st.oursGpuMedianNs);
    } else {
        snprintf(ours_text, ours_size, "exact=%zu exact_mismatches=%llu tol=0",
                 elems, (unsigned long long)ours_diff);
    }
    if (st.gpuMedianNs > 0.0) {
        snprintf(base_text, base_size,
                 "exact=%zu exact_mismatches=%llu tol=0 gpu_ns=%.1f", elems,
                 (unsigned long long)base_diff, st.gpuMedianNs);
    } else {
        snprintf(base_text, base_size,
                 "exact=%zu exact_mismatches=%llu tol=0", elems,
                 (unsigned long long)base_diff);
    }
}

bm_status vs_i16gemm_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    if (request == NULL || request->name == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    i16_ours_kind ours_kind = I16_OURS_SME;
    int is_i64 = 0;
    if (strcmp(request->name, "sme.i16gemm.i32") == 0) {
        ours_kind = I16_OURS_SME;
        is_i64 = 0;
    } else if (strcmp(request->name, "sme.i16gemm.i64") == 0) {
        ours_kind = I16_OURS_SME;
        is_i64 = 1;
    } else if (strcmp(request->name, "gpu.i16gemm.i32") == 0) {
        ours_kind = I16_OURS_GPU;
        is_i64 = 0;
    } else if (strcmp(request->name, "gpu.i16gemm.i64") == 0) {
        ours_kind = I16_OURS_GPU;
        is_i64 = 1;
    } else if (strcmp(request->name, "gemm.hetero.i16.i32") == 0) {
        ours_kind = I16_OURS_HETERO;
        is_i64 = 0;
    } else if (strcmp(request->name, "gemm.hetero.i16.i64") == 0) {
        ours_kind = I16_OURS_HETERO;
        is_i64 = 1;
    } else {
        snprintf(message, message_size, "unknown int16 GEMM case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }

    if (ours_kind != I16_OURS_GPU) {
        if (!is_i64 && !bm_sme_i16i32_present()) {
            snprintf(message, message_size,
                     "CPU lacks FEAT_SME_I16I32 required for %s",
                     request->name);
            return BM_ERR_UNSUPPORTED;
        }
        if (is_i64 && !bm_sme_i16i64_present()) {
            snprintf(message, message_size,
                     "CPU lacks FEAT_SME_I16I64 required for %s",
                     request->name);
            return BM_ERR_UNSUPPORTED;
        }
    }

    if (request->dim_count != 3 || request->dims[0] == 0 ||
        request->dims[1] == 0 || request->dims[2] == 0 ||
        request->dims[0] > (uint64_t)INT_MAX ||
        request->dims[1] > (uint64_t)INT_MAX ||
        request->dims[2] > (uint64_t)INT_MAX) {
        snprintf(message, message_size,
                 "%s expects three positive dimensions MxNxK", request->name);
        return BM_ERR_ARG;
    }
    const uint64_t m64 = request->dims[0];
    const uint64_t n64 = request->dims[1];
    const uint64_t k64 = request->dims[2];
    if (is_i64 && k64 > (1ull << 23)) {
        snprintf(message, message_size,
                 "%s requires k <= 8388608 so double reference stays exact",
                 request->name);
        return BM_ERR_RANGE;
    }
    if (m64 > SIZE_MAX / 8u / k64 || k64 > SIZE_MAX / 8u / n64 ||
        m64 > SIZE_MAX / 8u / n64) {
        snprintf(message, message_size, "%s dimensions overflow buffer size",
                 request->name);
        return BM_ERR_RANGE;
    }
    const size_t mk = (size_t)(m64 * k64);
    const size_t kn = (size_t)(k64 * n64);
    const size_t mn = (size_t)(m64 * n64);

    if (ours_kind != I16_OURS_SME) {
        bm_status mst = open_metal(message, message_size);
        if (mst != BM_OK) {
            return mst;
        }
    }

    @autoreleasepool {
        BMVsI16State *st = [[BMVsI16State alloc] init];
        st.oursKind = ours_kind;
        st.isI64 = is_i64;
        st.m = (uint32_t)m64;
        st.n = (uint32_t)n64;
        st.k = (uint32_t)k64;
        st.corrupt = request->corrupt;

        if (ours_kind == I16_OURS_SME) {
            st.oursA = alloc_aligned(mk * sizeof(int16_t));
            st.oursB = alloc_aligned(kn * sizeof(int16_t));
            if (is_i64) {
                st.oursC64 = alloc_aligned(mn * sizeof(int64_t));
            } else {
                st.oursC32 = alloc_aligned(mn * sizeof(int32_t));
            }
        } else {
            st.oursBufA = [g_i16_device
                newBufferWithLength:mk * sizeof(int16_t)
                            options:MTLResourceStorageModeShared];
            st.oursBufB = [g_i16_device
                newBufferWithLength:kn * sizeof(int16_t)
                            options:MTLResourceStorageModeShared];
            st.oursBufC = [g_i16_device
                newBufferWithLength:mn * (is_i64 ? sizeof(int64_t)
                                                 : sizeof(int32_t))
                            options:MTLResourceStorageModeShared];
            if (st.oursBufA != nil && st.oursBufB != nil &&
                st.oursBufC != nil) {
                st.oursA = st.oursBufA.contents;
                st.oursB = st.oursBufB.contents;
                if (is_i64) {
                    st.oursC64 = st.oursBufC.contents;
                } else {
                    st.oursC32 = st.oursBufC.contents;
                }
            }
        }

        st.baseA16 = alloc_aligned(mk * sizeof(int16_t));
        st.baseB16 = alloc_aligned(kn * sizeof(int16_t));
        if (is_i64) {
            st.baseC64 = alloc_aligned(mn * sizeof(int64_t));
        } else {
            st.baseC32 = alloc_aligned(mn * sizeof(int32_t));
        }
        if (st.oursA == NULL || st.oursB == NULL || st.baseA16 == NULL ||
            st.baseB16 == NULL ||
            (is_i64 ? (st.oursC64 == NULL || st.baseC64 == NULL)
                    : (st.oursC32 == NULL || st.baseC32 == NULL))) {
            snprintf(message, message_size,
                     "%s %llux%llux%llu: cannot allocate matrices",
                     request->name, (unsigned long long)m64,
                     (unsigned long long)n64, (unsigned long long)k64);
            return BM_ERR_MEMORY;
        }

        const int max_abs = max_abs_for_f32_exact(st.k);
        fill_i16_inputs(st.oursA, mk, 0x74a1u, is_i64, max_abs);
        fill_i16_inputs(st.oursB, kn, 0x74b2u, is_i64, max_abs);
        memcpy(st.baseA16, st.oursA, mk * sizeof(int16_t));
        memcpy(st.baseB16, st.oursB, kn * sizeof(int16_t));

        bm_status status = BM_OK;
        const bm_i16gemm_out_mode om =
            is_i64 ? BM_I16GEMM_OUT_I64 : BM_I16GEMM_OUT_I32;
        if (ours_kind == I16_OURS_GPU) {
            bm_gpu_i16gemm *geng = NULL;
            status = bm_gpu_i16gemm_create((__bridge void *)g_i16_device,
                                           (__bridge void *)g_i16_queue, &geng,
                                           message, message_size);
            if (status != BM_OK) {
                return status;
            }
            st.gpuEng = geng;
            status = bm_gpu_i16gemm_prepare(st.gpuEng, st.m, st.n, st.k, om,
                                            message, message_size);
            if (status != BM_OK) {
                return status;
            }
            double w_wait = INFINITY, w_ev = INFINITY, g_ns = 0.0;
            if (trial_ours_gpu(st, 0, &w_wait, &g_ns) == BM_OK) {
                (void)trial_ours_gpu(st, 1, &w_ev, NULL);
                st.oursUseEvent = (w_ev < w_wait) ? 1 : 0;
                st.oursGpuMedianNs = g_ns;
            }
        } else if (ours_kind == I16_OURS_HETERO) {
            bm_i16gemm_hetero *heng = NULL;
            status = bm_i16gemm_hetero_create((__bridge void *)g_i16_device,
                                              (__bridge void *)g_i16_queue,
                                              &heng, message, message_size);
            if (status != BM_OK) {
                return status;
            }
            st.hetEng = heng;
            status = bm_i16gemm_hetero_prepare(st.hetEng, st.m, st.n, st.k, om,
                                               message, message_size);
            if (status != BM_OK) {
                return status;
            }
            uint64_t warmed = 0;
            for (int w = 0; w < 3 && warmed < I16_TRIAL_WARM_NS; w++) {
                const uint64_t t0 = bm_cpu_now_ns();
                status = run_ours_once(st);
                if (status != BM_OK) {
                    snprintf(message, message_size, "%s ours failed: %s",
                             request->name, bm_status_str(status));
                    return status;
                }
                const uint64_t dt = bm_cpu_now_ns() - t0;
                warmed += dt > 0 ? dt : 1;
                if (dt >= 50000000ull) {
                    break;
                }
            }
        }

        status = run_ours_once(st);
        if (status != BM_OK) {
            snprintf(message, message_size, "%s ours failed: %s", request->name,
                     bm_status_str(status));
            return status;
        }
        check_entries(st, VS_OURS, &pair->check_pass[VS_OURS],
                      pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        prove_check_fails(st, VS_OURS, &pair->check_pass[VS_OURS],
                          pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial 10-core NEON exact baseline (and retain full output when 2048^3
        // for 4,194,304-element independent pure-integer exact verification).
        const int do_exact_2048 =
            (st.m == I16_EXACT_SIDE && st.n == I16_EXACT_SIDE &&
             st.k == I16_EXACT_SIDE);
        int32_t *neon32 = NULL;
        int64_t *neon64 = NULL;
        double neon_ns = INFINITY;
        int neon_ok = 0;
        if (is_i64) {
            neon64 = alloc_aligned(mn * sizeof(int64_t));
            if (neon64 != NULL) {
                neon_ns = trial_neon_and_verify(st, NULL, neon64, &neon_ok);
                if (!do_exact_2048) {
                    free(neon64);
                    neon64 = NULL;
                }
            }
        } else {
            neon32 = alloc_aligned(mn * sizeof(int32_t));
            if (neon32 != NULL) {
                neon_ns = trial_neon_and_verify(st, neon32, NULL, &neon_ok);
                if (!do_exact_2048) {
                    free(neon32);
                    neon32 = NULL;
                }
            }
        }
        if (do_exact_2048 && !neon_ok) {
            free(neon32);
            free(neon64);
            snprintf(message, message_size,
                     "%s 2048^3: independent integer NEON reference failed",
                     request->name);
            return BM_ERR_MEMORY;
        }

        double wall_ns[I16_BASE_COUNT];
        double gpu_ns[I16_BASE_COUNT];
        int active[I16_BASE_COUNT];
        for (int i = 0; i < I16_BASE_COUNT; i++) {
            wall_ns[i] = INFINITY;
            gpu_ns[i] = 0.0;
            active[i] = 0;
        }
        const int is_one_wide = (st.m == 1u || st.n == 1u || st.k == 1u);

        if (is_i64) {
            active[I16_BASE_DGEMM_E2E] = 1;
            active[I16_BASE_DGEMM_PURE] = 1;
            if (is_one_wide) {
                active[I16_BASE_DBLAS2_PURE] = 1;
            }
            const uint64_t dbytes = ((uint64_t)mk + kn + mn) * sizeof(double);
            if (dbytes <= I16_MAX_APPLE_BYTES) {
                st.ad = alloc_aligned(mk * sizeof(double));
                st.bd = alloc_aligned(kn * sizeof(double));
                st.cd = alloc_aligned(mn * sizeof(double));
            }
            if (st.ad != NULL && st.bd != NULL && st.cd != NULL) {
                vDSP_vflt16D(st.baseA16, 1, st.ad, 1, (vDSP_Length)mk);
                vDSP_vflt16D(st.baseB16, 1, st.bd, 1, (vDSP_Length)kn);
                if (trial_base_candidate(st, I16_BASE_DGEMM_E2E,
                                         &wall_ns[I16_BASE_DGEMM_E2E],
                                         NULL) != BM_OK ||
                    count_sampled_mismatches_base(st, I16_BASE_DGEMM_E2E) !=
                        0) {
                    wall_ns[I16_BASE_DGEMM_E2E] = INFINITY;
                }
                if (trial_base_candidate(st, I16_BASE_DGEMM_PURE,
                                         &wall_ns[I16_BASE_DGEMM_PURE],
                                         NULL) != BM_OK ||
                    count_sampled_mismatches_base(st, I16_BASE_DGEMM_PURE) !=
                        0) {
                    wall_ns[I16_BASE_DGEMM_PURE] = INFINITY;
                }
                if (is_one_wide) {
                    if (trial_base_candidate(st, I16_BASE_DBLAS2_PURE,
                                             &wall_ns[I16_BASE_DBLAS2_PURE],
                                             NULL) != BM_OK ||
                        count_sampled_mismatches_base(
                            st, I16_BASE_DBLAS2_PURE) != 0) {
                        wall_ns[I16_BASE_DBLAS2_PURE] = INFINITY;
                    }
                }
            }
        } else {
            active[I16_BASE_SGEMM_E2E] = 1;
            active[I16_BASE_SGEMM_PURE] = 1;
            if (is_one_wide) {
                active[I16_BASE_SBLAS2_PURE] = 1;
            }
            active[I16_BASE_MPS_WAIT] = 1;
            active[I16_BASE_MPS_EV] = 1;
            active[I16_BASE_GRAPH_L1_WAIT] = 1;
            active[I16_BASE_GRAPH_L1_EV] = 1;
            active[I16_BASE_GRAPH_L0_WAIT] = 1;
            active[I16_BASE_GRAPH_L0_EV] = 1;

            // 1. Accelerate float32 baselines (end-to-end and pre-converted).
            const uint64_t fbytes = ((uint64_t)mk + kn + mn) * sizeof(float);
            if (fbytes <= I16_MAX_APPLE_BYTES) {
                st.af = alloc_aligned(mk * sizeof(float));
                st.bf = alloc_aligned(kn * sizeof(float));
                st.cf = alloc_aligned(mn * sizeof(float));
            }
            if (st.af != NULL && st.bf != NULL && st.cf != NULL) {
                vDSP_vflt16(st.baseA16, 1, st.af, 1, (vDSP_Length)mk);
                vDSP_vflt16(st.baseB16, 1, st.bf, 1, (vDSP_Length)kn);
                if (trial_base_candidate(st, I16_BASE_SGEMM_E2E,
                                         &wall_ns[I16_BASE_SGEMM_E2E],
                                         NULL) != BM_OK ||
                    count_sampled_mismatches_base(st, I16_BASE_SGEMM_E2E) !=
                        0) {
                    wall_ns[I16_BASE_SGEMM_E2E] = INFINITY;
                }
                if (trial_base_candidate(st, I16_BASE_SGEMM_PURE,
                                         &wall_ns[I16_BASE_SGEMM_PURE],
                                         NULL) != BM_OK ||
                    count_sampled_mismatches_base(st, I16_BASE_SGEMM_PURE) !=
                        0) {
                    wall_ns[I16_BASE_SGEMM_PURE] = INFINITY;
                }
                if (is_one_wide) {
                    if (trial_base_candidate(st, I16_BASE_SBLAS2_PURE,
                                             &wall_ns[I16_BASE_SBLAS2_PURE],
                                             NULL) != BM_OK ||
                        count_sampled_mismatches_base(
                            st, I16_BASE_SBLAS2_PURE) != 0) {
                        wall_ns[I16_BASE_SBLAS2_PURE] = INFINITY;
                    }
                }
            }

            // 2. Metal GPU MPSMatrixMultiplication (Int16 -> Float32) and
            // MPSGraph (cast(Int16->Float32) -> matmul -> cast(Int32)).
            char metal_msg[128] = "";
            if (open_metal(metal_msg, sizeof metal_msg) == BM_OK) {
                const NSUInteger ra = [MPSMatrixDescriptor
                    rowBytesForColumns:st.k
                              dataType:MPSDataTypeInt16];
                const NSUInteger rb = [MPSMatrixDescriptor
                    rowBytesForColumns:st.n
                              dataType:MPSDataTypeInt16];
                const NSUInteger rc = [MPSMatrixDescriptor
                    rowBytesForColumns:st.n
                              dataType:MPSDataTypeFloat32];
                const uint64_t mps_bytes = (uint64_t)st.m * ra +
                                           (uint64_t)st.k * rb +
                                           (uint64_t)st.m * rc;
                if (mps_bytes <= I16_MAX_APPLE_BYTES) {
                    st.rowA = ra;
                    st.rowB = rb;
                    st.rowC = rc;
                    st.mpsA =
                        [g_i16_device newBufferWithLength:(size_t)st.m * ra
                                                  options:MTLResourceStorageModeShared];
                    st.mpsB =
                        [g_i16_device newBufferWithLength:(size_t)st.k * rb
                                                  options:MTLResourceStorageModeShared];
                    st.mpsC =
                        [g_i16_device newBufferWithLength:(size_t)st.m * rc
                                                  options:MTLResourceStorageModeShared];
                    if (st.mpsA != nil && st.mpsB != nil && st.mpsC != nil) {
                        memset(st.mpsA.contents, 0, (size_t)st.m * ra);
                        memset(st.mpsB.contents, 0, (size_t)st.k * rb);
                        memset(st.mpsC.contents, 0, (size_t)st.m * rc);
                        for (uint32_t r = 0; r < st.m; r++) {
                            memcpy((uint8_t *)st.mpsA.contents + (size_t)r * ra,
                                   st.baseA16 + (size_t)r * st.k,
                                   (size_t)st.k * sizeof(int16_t));
                        }
                        for (uint32_t r = 0; r < st.k; r++) {
                            memcpy((uint8_t *)st.mpsB.contents + (size_t)r * rb,
                                   st.baseB16 + (size_t)r * st.n,
                                   (size_t)st.n * sizeof(int16_t));
                        }
                        MPSMatrixDescriptor *da = [MPSMatrixDescriptor
                            matrixDescriptorWithRows:st.m
                                             columns:st.k
                                            rowBytes:ra
                                            dataType:MPSDataTypeInt16];
                        MPSMatrixDescriptor *db = [MPSMatrixDescriptor
                            matrixDescriptorWithRows:st.k
                                             columns:st.n
                                            rowBytes:rb
                                            dataType:MPSDataTypeInt16];
                        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor
                            matrixDescriptorWithRows:st.m
                                             columns:st.n
                                            rowBytes:rc
                                            dataType:MPSDataTypeFloat32];
                        st.left = [[MPSMatrix alloc] initWithBuffer:st.mpsA
                                                         descriptor:da];
                        st.right = [[MPSMatrix alloc] initWithBuffer:st.mpsB
                                                          descriptor:db];
                        st.result = [[MPSMatrix alloc] initWithBuffer:st.mpsC
                                                           descriptor:dc];
                        st.mps = [[MPSMatrixMultiplication alloc]
                             initWithDevice:g_i16_device
                              transposeLeft:NO
                             transposeRight:NO
                                 resultRows:st.m
                              resultColumns:st.n
                            interiorColumns:st.k
                                      alpha:1.0
                                       beta:0.0];
                        if (st.left != nil && st.right != nil &&
                            st.result != nil && st.mps != nil) {
                            if (trial_base_candidate(
                                    st, I16_BASE_MPS_WAIT,
                                    &wall_ns[I16_BASE_MPS_WAIT],
                                    &gpu_ns[I16_BASE_MPS_WAIT]) == BM_OK &&
                                count_sampled_mismatches_base(
                                    st, I16_BASE_MPS_WAIT) == 0) {
                                (void)trial_base_candidate(
                                    st, I16_BASE_MPS_EV,
                                    &wall_ns[I16_BASE_MPS_EV], NULL);
                                if (count_sampled_mismatches_base(
                                        st, I16_BASE_MPS_EV) != 0) {
                                    wall_ns[I16_BASE_MPS_EV] = INFINITY;
                                } else {
                                    gpu_ns[I16_BASE_MPS_EV] =
                                        gpu_ns[I16_BASE_MPS_WAIT];
                                }
                            } else {
                                wall_ns[I16_BASE_MPS_WAIT] = INFINITY;
                            }
                        }
                    }
                }

                const uint64_t gbytes = (uint64_t)mk * sizeof(int16_t) +
                                        (uint64_t)kn * sizeof(int16_t) +
                                        (uint64_t)mn * sizeof(int32_t);
                if (gbytes <= I16_MAX_APPLE_BYTES) {
                    st.graphA = [g_i16_device
                        newBufferWithLength:mk * sizeof(int16_t)
                                    options:MTLResourceStorageModeShared];
                    st.graphB = [g_i16_device
                        newBufferWithLength:kn * sizeof(int16_t)
                                    options:MTLResourceStorageModeShared];
                    st.graphC = [g_i16_device
                        newBufferWithLength:mn * sizeof(int32_t)
                                    options:MTLResourceStorageModeShared];
                    if (st.graphA != nil && st.graphB != nil &&
                        st.graphC != nil) {
                        memcpy(st.graphA.contents, st.baseA16,
                               mk * sizeof(int16_t));
                        memcpy(st.graphB.contents, st.baseB16,
                               kn * sizeof(int16_t));
                        memset(st.graphC.contents, 0, mn * sizeof(int32_t));

                        MPSGraphExecutable *el1 = nil;
                        NSArray<MPSGraphTensorData *> *il1 = nil, *ol1 = nil;
                        if (build_graph_exec(st, MPSGraphOptimizationLevel1,
                                             &el1, &il1, &ol1)) {
                            st.execL1 = el1;
                            st.inputsL1 = il1;
                            st.resultsL1 = ol1;
                            if (trial_base_candidate(
                                    st, I16_BASE_GRAPH_L1_WAIT,
                                    &wall_ns[I16_BASE_GRAPH_L1_WAIT],
                                    &gpu_ns[I16_BASE_GRAPH_L1_WAIT]) == BM_OK &&
                                count_sampled_mismatches_base(
                                    st, I16_BASE_GRAPH_L1_WAIT) == 0) {
                                (void)trial_base_candidate(
                                    st, I16_BASE_GRAPH_L1_EV,
                                    &wall_ns[I16_BASE_GRAPH_L1_EV], NULL);
                                if (count_sampled_mismatches_base(
                                        st, I16_BASE_GRAPH_L1_EV) != 0) {
                                    wall_ns[I16_BASE_GRAPH_L1_EV] = INFINITY;
                                } else {
                                    gpu_ns[I16_BASE_GRAPH_L1_EV] =
                                        gpu_ns[I16_BASE_GRAPH_L1_WAIT];
                                }
                            } else {
                                wall_ns[I16_BASE_GRAPH_L1_WAIT] = INFINITY;
                            }
                        }

                        MPSGraphExecutable *el0 = nil;
                        NSArray<MPSGraphTensorData *> *il0 = nil, *ol0 = nil;
                        if (build_graph_exec(st, MPSGraphOptimizationLevel0,
                                             &el0, &il0, &ol0)) {
                            st.execL0 = el0;
                            st.inputsL0 = il0;
                            st.resultsL0 = ol0;
                            if (trial_base_candidate(
                                    st, I16_BASE_GRAPH_L0_WAIT,
                                    &wall_ns[I16_BASE_GRAPH_L0_WAIT],
                                    &gpu_ns[I16_BASE_GRAPH_L0_WAIT]) == BM_OK &&
                                count_sampled_mismatches_base(
                                    st, I16_BASE_GRAPH_L0_WAIT) == 0) {
                                (void)trial_base_candidate(
                                    st, I16_BASE_GRAPH_L0_EV,
                                    &wall_ns[I16_BASE_GRAPH_L0_EV], NULL);
                                if (count_sampled_mismatches_base(
                                        st, I16_BASE_GRAPH_L0_EV) != 0) {
                                    wall_ns[I16_BASE_GRAPH_L0_EV] = INFINITY;
                                } else {
                                    gpu_ns[I16_BASE_GRAPH_L0_EV] =
                                        gpu_ns[I16_BASE_GRAPH_L0_WAIT];
                                }
                            } else {
                                wall_ns[I16_BASE_GRAPH_L0_WAIT] = INFINITY;
                            }
                        }
                    }
                }
            }
        }

        // Pick fastest verified Apple baseline and drop losing buffers.
        int best = -1;
        double best_ns = INFINITY;
        for (int i = 0; i < I16_BASE_COUNT; i++) {
            if (active[i] && wall_ns[i] < best_ns) {
                best_ns = wall_ns[i];
                best = i;
            }
        }
        if (best < 0) {
            free(neon32);
            free(neon64);
            snprintf(message, message_size,
                     "%s %llux%llux%llu: no verified exact Apple baseline",
                     request->name, (unsigned long long)m64,
                     (unsigned long long)n64, (unsigned long long)k64);
            return BM_ERR_MEMORY;
        }
        st.base = (i16_base_kind)best;
        st.gpuMedianNs = gpu_ns[best];

        if (best != I16_BASE_SGEMM_E2E && best != I16_BASE_SGEMM_PURE &&
            best != I16_BASE_SBLAS2_PURE) {
            free(st.af);
            free(st.bf);
            free(st.cf);
            st.af = NULL;
            st.bf = NULL;
            st.cf = NULL;
        }
        if (best != I16_BASE_MPS_WAIT && best != I16_BASE_MPS_EV) {
            st.mpsA = nil;
            st.mpsB = nil;
            st.mpsC = nil;
            st.left = nil;
            st.right = nil;
            st.result = nil;
            st.mps = nil;
        }
        if (best != I16_BASE_GRAPH_L1_WAIT && best != I16_BASE_GRAPH_L1_EV &&
            best != I16_BASE_GRAPH_L0_WAIT && best != I16_BASE_GRAPH_L0_EV) {
            st.graphA = nil;
            st.graphB = nil;
            st.graphC = nil;
            st.execL1 = nil;
            st.inputsL1 = nil;
            st.resultsL1 = nil;
            st.execL0 = nil;
            st.inputsL0 = nil;
            st.resultsL0 = nil;
        }

        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 base_call_name(st, st.base));
        size_t pos = 0;
        pair->trials[0] = '\0';
        for (int i = 0; i < I16_BASE_COUNT; i++) {
            if (!active[i] || pos + 2 >= sizeof pair->trials) {
                continue;
            }
            const char *cname = base_call_name(st, (i16_base_kind)i);
            int n_wr = 0;
            if (isfinite(wall_ns[i])) {
                n_wr = snprintf(pair->trials + pos, sizeof pair->trials - pos,
                                "%s%s=%.0f", pos == 0 ? "" : " ", cname,
                                wall_ns[i]);
            } else {
                n_wr = snprintf(pair->trials + pos, sizeof pair->trials - pos,
                                "%s%s=inf", pos == 0 ? "" : " ", cname);
            }
            if (n_wr < 0 || (size_t)n_wr >= sizeof pair->trials - pos) {
                pair->trials[pos] = '\0';
                break;
            }
            pos += (size_t)n_wr;
        }
        if (pos + 2 < sizeof pair->trials) {
            const char *nkey = is_i64 ? "neon.i64" : "neon.i32";
            int n_wr = 0;
            if (isfinite(neon_ns)) {
                n_wr = snprintf(pair->trials + pos, sizeof pair->trials - pos,
                                "%s%s:%.0f", pos == 0 ? "" : " ", nkey,
                                neon_ns);
            } else {
                n_wr = snprintf(pair->trials + pos, sizeof pair->trials - pos,
                                "%s%s:inf", pos == 0 ? "" : " ", nkey);
            }
            if (n_wr < 0 || (size_t)n_wr >= sizeof pair->trials - pos) {
                pair->trials[pos] = '\0';
            }
        }

        status = run_base_candidate(st, st.base, NULL);
        if (status != BM_OK) {
            free(neon32);
            free(neon64);
            snprintf(message, message_size, "%s base failed: %s", request->name,
                     bm_status_str(status));
            return status;
        }
        check_entries(st, VS_BASE, &pair->check_pass[VS_BASE],
                      pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
        prove_check_fails(st, VS_BASE, &pair->check_pass[VS_BASE],
                          pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        if (do_exact_2048) {
            check_exact_2048(st, neon32, neon64, pair->check[VS_OURS],
                             sizeof pair->check[VS_OURS], pair->check[VS_BASE],
                             sizeof pair->check[VS_BASE],
                             &pair->check_pass[VS_OURS],
                             &pair->check_pass[VS_BASE]);
        }
        free(neon32);
        free(neon64);

        if (st.corrupt >= 0) {
            int64_t si = 0;
            double sd = 0.0;
            corrupt_entry(st, st.corrupt, 0, &si, &sd);
            check_entries(st, st.corrupt, &pair->check_pass[st.corrupt],
                          pair->check[st.corrupt],
                          sizeof pair->check[st.corrupt]);
        }

        pair->state = (void *)CFBridgingRetain(st);
        pair->sample = i16_vs_sample;
        pair->release = i16_vs_release;
        pair->bytes = (double)(mk + kn) * (double)sizeof(int16_t) +
                      (double)mn * (double)(is_i64 ? sizeof(int64_t)
                                                   : sizeof(int32_t));
        pair->flops = 2.0 * (double)m64 * (double)n64 * (double)k64;
        if (ours_kind == I16_OURS_SME && !is_gpu_base(st.base)) {
            pair->calls = pair->flops < 1.0e6 ? 32u
                          : (pair->flops < 32.0e6 ? 8u : 1u);
        } else {
            pair->calls = 1u;
        }
        return BM_OK;
    }
}
