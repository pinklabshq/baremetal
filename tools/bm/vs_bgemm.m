// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <arm_neon.h>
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

#include <baremetal/sme.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define BGEMM_CHECKS 256
#define BGEMM_EXACT_SIDE 2048u
#define BGEMM_TRIAL_SAMPLES 5
#define BGEMM_TRIAL_WARM_NS 15000000ull
#define BGEMM_SPIN_TIMEOUT_NS 10000000000ull
#define BGEMM_MAX_APPLE_BYTES (2ull << 30)
#define NEON_POOL_MAX 16u
#define NEON_POOL_SPIN_NS 50000ull

typedef enum bgemm_apple_base {
    BGEMM_BASE_CBLAS = 0,
    BGEMM_BASE_MPS_F16_WAIT = 1,
    BGEMM_BASE_MPS_F16_EVENT = 2,
    BGEMM_BASE_MPS_I8_WAIT = 3,
    BGEMM_BASE_MPS_I8_EVENT = 4,
    BGEMM_BASE_COUNT = 5,
} bgemm_apple_base;

static const char *const bgemm_base_names[BGEMM_BASE_COUNT] = {
    "cblas_sgemm",
    "mps.f16.wait",
    "mps.f16.event",
    "mps.i8.wait",
    "mps.i8.event",
};

static id<MTLDevice> bgemm_device;
static id<MTLCommandQueue> bgemm_queue;
static id<MTLSharedEvent> bgemm_event;
static uint64_t bgemm_signals;

// ============================================================================
// Persistent 10-core NEON thread pool for the honest neon.vcnt.10t baseline
// ============================================================================

typedef void (*neon_fn)(void *ctx, uint32_t idx);

static struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t tids[NEON_POOL_MAX];
    uint32_t workers;
    int initialized;
    int stop;
    _Atomic uint64_t gen;
    _Atomic uint32_t done;
    neon_fn fn;
    void *ctx;
    uint32_t parts;
} g_neon_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
};

static uint32_t pcore_count(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        return 2;
    }
    return (uint32_t)raw < NEON_POOL_MAX ? (uint32_t)raw : NEON_POOL_MAX;
}

static void *neon_worker_main(void *arg)
{
    const uint32_t id = (uint32_t)(uintptr_t)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t seen = 0;
    for (;;) {
        uint64_t g = atomic_load_explicit(&g_neon_pool.gen, memory_order_acquire);
        if (g == seen) {
            const uint64_t until = bm_cpu_now_ns() + NEON_POOL_SPIN_NS;
            while ((g = atomic_load_explicit(&g_neon_pool.gen,
                                             memory_order_acquire)) == seen &&
                   bm_cpu_now_ns() < until) {
                __asm__ volatile("yield");
            }
        }
        if (g == seen) {
            pthread_mutex_lock(&g_neon_pool.mu);
            while ((g = atomic_load_explicit(&g_neon_pool.gen,
                                             memory_order_acquire)) == seen &&
                   !g_neon_pool.stop) {
                pthread_cond_wait(&g_neon_pool.cv, &g_neon_pool.mu);
            }
            const int stopping = g_neon_pool.stop;
            pthread_mutex_unlock(&g_neon_pool.mu);
            if (stopping && g == seen) {
                return NULL;
            }
        }
        seen = g;
        if (id < g_neon_pool.parts) {
            g_neon_pool.fn(g_neon_pool.ctx, id);
            atomic_fetch_add_explicit(&g_neon_pool.done, 1,
                                      memory_order_release);
        }
    }
}

static void neon_pool_ensure(uint32_t want)
{
    if (g_neon_pool.initialized) {
        return;
    }
    const uint32_t total = want > 1 ? want : 1;
    g_neon_pool.workers = total - 1u;
    for (uint32_t i = 0; i < g_neon_pool.workers; i++) {
        pthread_create(&g_neon_pool.tids[i], NULL, neon_worker_main,
                       (void *)(uintptr_t)(i + 1u));
    }
    g_neon_pool.initialized = 1;
}

__attribute__((destructor))
static void neon_pool_shutdown(void)
{
    if (!g_neon_pool.initialized) {
        return;
    }
    pthread_mutex_lock(&g_neon_pool.mu);
    g_neon_pool.stop = 1;
    pthread_cond_broadcast(&g_neon_pool.cv);
    pthread_mutex_unlock(&g_neon_pool.mu);
    for (uint32_t i = 0; i < g_neon_pool.workers; i++) {
        pthread_join(g_neon_pool.tids[i], NULL);
    }
    g_neon_pool.initialized = 0;
}

static void neon_pool_run(neon_fn fn, void *ctx, uint32_t parts)
{
    if (parts <= 1u) {
        fn(ctx, 0);
        return;
    }
    neon_pool_ensure(pcore_count());
    if (parts > g_neon_pool.workers + 1u) {
        parts = g_neon_pool.workers + 1u;
    }
    g_neon_pool.fn = fn;
    g_neon_pool.ctx = ctx;
    g_neon_pool.parts = parts;
    atomic_store_explicit(&g_neon_pool.done, 0, memory_order_relaxed);
    pthread_mutex_lock(&g_neon_pool.mu);
    atomic_fetch_add_explicit(&g_neon_pool.gen, 1, memory_order_release);
    pthread_cond_broadcast(&g_neon_pool.cv);
    pthread_mutex_unlock(&g_neon_pool.mu);
    fn(ctx, 0);
    while (atomic_load_explicit(&g_neon_pool.done, memory_order_acquire) <
           parts - 1u) {
        __asm__ volatile("yield");
    }
}

// ============================================================================
// 10-core 4x2 register-tiled NEON vcntq_u8 Hamming baseline
// ============================================================================

typedef struct neon_hamming_job {
    const uint32_t *a;
    const uint32_t *b;
    uint32_t *out;
    size_t m, n, k_words, full_words;
    uint32_t last_mask;
    int has_rem;
    uint32_t parts;
    int split_rows;
} neon_hamming_job;

static inline uint32_t neon_ham_single(const uint32_t *a, const uint32_t *b,
                                       size_t full_words, int has_rem,
                                       uint32_t mask)
{
    const uint8_t *ab = (const uint8_t *)a;
    const uint8_t *bb = (const uint8_t *)b;
    const size_t full_bytes = full_words * 4u;
    uint32x4_t total32 = vdupq_n_u32(0);
    size_t off = 0;
    while (off + 64u <= full_bytes) {
        const size_t end =
            off + 2048u <= full_bytes ? off + 2048u : full_bytes;
        uint16x8_t acc = vdupq_n_u16(0);
        for (; off + 64u <= end; off += 64u) {
            const uint8x16_t s0 = vcntq_u8(
                veorq_u8(vld1q_u8(ab + off + 0), vld1q_u8(bb + off + 0)));
            const uint8x16_t s1 = vcntq_u8(
                veorq_u8(vld1q_u8(ab + off + 16), vld1q_u8(bb + off + 16)));
            const uint8x16_t s2 = vcntq_u8(
                veorq_u8(vld1q_u8(ab + off + 32), vld1q_u8(bb + off + 32)));
            const uint8x16_t s3 = vcntq_u8(
                veorq_u8(vld1q_u8(ab + off + 48), vld1q_u8(bb + off + 48)));
            acc = vpadalq_u8(acc,
                             vaddq_u8(vaddq_u8(s0, s1), vaddq_u8(s2, s3)));
        }
        total32 = vpadalq_u16(total32, acc);
    }
    if (off + 16u <= full_bytes) {
        uint16x8_t acc = vdupq_n_u16(0);
        for (; off + 16u <= full_bytes; off += 16u) {
            acc = vpadalq_u8(
                acc, vcntq_u8(veorq_u8(vld1q_u8(ab + off),
                                       vld1q_u8(bb + off))));
        }
        total32 = vpadalq_u16(total32, acc);
    }
    uint32_t dist = vaddvq_u32(total32);
    for (size_t w = off / 4u; w < full_words; w++) {
        dist += (uint32_t)__builtin_popcount(a[w] ^ b[w]);
    }
    if (has_rem) {
        dist += (uint32_t)__builtin_popcount((a[full_words] ^ b[full_words]) &
                                             mask);
    }
    return dist;
}

static void neon_hamming_range(const neon_hamming_job *job, size_t r0,
                               size_t r1, size_t c0, size_t c1)
{
    const size_t kw = job->k_words;
    const size_t full_words = job->full_words;
    const size_t full_bytes = full_words * 4u;
    const int has_rem = job->has_rem;
    const uint32_t mask = job->last_mask;

    size_t i = r0;
    if (full_bytes >= 32u) {
        for (; i + 4u <= r1; i += 4u) {
            const uint32_t *aw0 = job->a + (i + 0) * kw;
            const uint32_t *aw1 = job->a + (i + 1) * kw;
            const uint32_t *aw2 = job->a + (i + 2) * kw;
            const uint32_t *aw3 = job->a + (i + 3) * kw;
            const uint8_t *a0 = (const uint8_t *)aw0;
            const uint8_t *a1 = (const uint8_t *)aw1;
            const uint8_t *a2 = (const uint8_t *)aw2;
            const uint8_t *a3 = (const uint8_t *)aw3;
            uint32_t *o0 = job->out + (i + 0) * job->n;
            uint32_t *o1 = job->out + (i + 1) * job->n;
            uint32_t *o2 = job->out + (i + 2) * job->n;
            uint32_t *o3 = job->out + (i + 3) * job->n;
            size_t j = c0;
            for (; j + 2u <= c1; j += 2u) {
                const uint32_t *bw0 = job->b + (j + 0) * kw;
                const uint32_t *bw1 = job->b + (j + 1) * kw;
                const uint8_t *b0 = (const uint8_t *)bw0;
                const uint8_t *b1 = (const uint8_t *)bw1;
                uint32x4_t t00 = vdupq_n_u32(0), t01 = vdupq_n_u32(0);
                uint32x4_t t10 = vdupq_n_u32(0), t11 = vdupq_n_u32(0);
                uint32x4_t t20 = vdupq_n_u32(0), t21 = vdupq_n_u32(0);
                uint32x4_t t30 = vdupq_n_u32(0), t31 = vdupq_n_u32(0);
                size_t off = 0;
                while (off + 32u <= full_bytes) {
                    const size_t end =
                        off + 2048u <= full_bytes ? off + 2048u : full_bytes;
                    uint16x8_t c00 = vdupq_n_u16(0), c01 = vdupq_n_u16(0);
                    uint16x8_t c10 = vdupq_n_u16(0), c11 = vdupq_n_u16(0);
                    uint16x8_t c20 = vdupq_n_u16(0), c21 = vdupq_n_u16(0);
                    uint16x8_t c30 = vdupq_n_u16(0), c31 = vdupq_n_u16(0);
                    for (; off + 32u <= end; off += 32u) {
                        const uint8x16_t va0l = vld1q_u8(a0 + off);
                        const uint8x16_t va0h = vld1q_u8(a0 + off + 16);
                        const uint8x16_t va1l = vld1q_u8(a1 + off);
                        const uint8x16_t va1h = vld1q_u8(a1 + off + 16);
                        const uint8x16_t va2l = vld1q_u8(a2 + off);
                        const uint8x16_t va2h = vld1q_u8(a2 + off + 16);
                        const uint8x16_t va3l = vld1q_u8(a3 + off);
                        const uint8x16_t va3h = vld1q_u8(a3 + off + 16);
                        const uint8x16_t vb0l = vld1q_u8(b0 + off);
                        const uint8x16_t vb0h = vld1q_u8(b0 + off + 16);
                        const uint8x16_t vb1l = vld1q_u8(b1 + off);
                        const uint8x16_t vb1h = vld1q_u8(b1 + off + 16);
                        c00 = vpadalq_u8(
                            c00, vaddq_u8(vcntq_u8(veorq_u8(va0l, vb0l)),
                                          vcntq_u8(veorq_u8(va0h, vb0h))));
                        c01 = vpadalq_u8(
                            c01, vaddq_u8(vcntq_u8(veorq_u8(va0l, vb1l)),
                                          vcntq_u8(veorq_u8(va0h, vb1h))));
                        c10 = vpadalq_u8(
                            c10, vaddq_u8(vcntq_u8(veorq_u8(va1l, vb0l)),
                                          vcntq_u8(veorq_u8(va1h, vb0h))));
                        c11 = vpadalq_u8(
                            c11, vaddq_u8(vcntq_u8(veorq_u8(va1l, vb1l)),
                                          vcntq_u8(veorq_u8(va1h, vb1h))));
                        c20 = vpadalq_u8(
                            c20, vaddq_u8(vcntq_u8(veorq_u8(va2l, vb0l)),
                                          vcntq_u8(veorq_u8(va2h, vb0h))));
                        c21 = vpadalq_u8(
                            c21, vaddq_u8(vcntq_u8(veorq_u8(va2l, vb1l)),
                                          vcntq_u8(veorq_u8(va2h, vb1h))));
                        c30 = vpadalq_u8(
                            c30, vaddq_u8(vcntq_u8(veorq_u8(va3l, vb0l)),
                                          vcntq_u8(veorq_u8(va3h, vb0h))));
                        c31 = vpadalq_u8(
                            c31, vaddq_u8(vcntq_u8(veorq_u8(va3l, vb1l)),
                                          vcntq_u8(veorq_u8(va3h, vb1h))));
                    }
                    t00 = vpadalq_u16(t00, c00);
                    t01 = vpadalq_u16(t01, c01);
                    t10 = vpadalq_u16(t10, c10);
                    t11 = vpadalq_u16(t11, c11);
                    t20 = vpadalq_u16(t20, c20);
                    t21 = vpadalq_u16(t21, c21);
                    t30 = vpadalq_u16(t30, c30);
                    t31 = vpadalq_u16(t31, c31);
                }
                uint32_t d00 = vaddvq_u32(t00), d01 = vaddvq_u32(t01);
                uint32_t d10 = vaddvq_u32(t10), d11 = vaddvq_u32(t11);
                uint32_t d20 = vaddvq_u32(t20), d21 = vaddvq_u32(t21);
                uint32_t d30 = vaddvq_u32(t30), d31 = vaddvq_u32(t31);
                for (size_t w = off / 4u; w < full_words; w++) {
                    d00 += (uint32_t)__builtin_popcount(aw0[w] ^ bw0[w]);
                    d01 += (uint32_t)__builtin_popcount(aw0[w] ^ bw1[w]);
                    d10 += (uint32_t)__builtin_popcount(aw1[w] ^ bw0[w]);
                    d11 += (uint32_t)__builtin_popcount(aw1[w] ^ bw1[w]);
                    d20 += (uint32_t)__builtin_popcount(aw2[w] ^ bw0[w]);
                    d21 += (uint32_t)__builtin_popcount(aw2[w] ^ bw1[w]);
                    d30 += (uint32_t)__builtin_popcount(aw3[w] ^ bw0[w]);
                    d31 += (uint32_t)__builtin_popcount(aw3[w] ^ bw1[w]);
                }
                if (has_rem) {
                    const uint32_t b0r = bw0[full_words];
                    const uint32_t b1r = bw1[full_words];
                    d00 += (uint32_t)__builtin_popcount((aw0[full_words] ^ b0r) & mask);
                    d01 += (uint32_t)__builtin_popcount((aw0[full_words] ^ b1r) & mask);
                    d10 += (uint32_t)__builtin_popcount((aw1[full_words] ^ b0r) & mask);
                    d11 += (uint32_t)__builtin_popcount((aw1[full_words] ^ b1r) & mask);
                    d20 += (uint32_t)__builtin_popcount((aw2[full_words] ^ b0r) & mask);
                    d21 += (uint32_t)__builtin_popcount((aw2[full_words] ^ b1r) & mask);
                    d30 += (uint32_t)__builtin_popcount((aw3[full_words] ^ b0r) & mask);
                    d31 += (uint32_t)__builtin_popcount((aw3[full_words] ^ b1r) & mask);
                }
                o0[j + 0] = d00;
                o0[j + 1] = d01;
                o1[j + 0] = d10;
                o1[j + 1] = d11;
                o2[j + 0] = d20;
                o2[j + 1] = d21;
                o3[j + 0] = d30;
                o3[j + 1] = d31;
            }
            for (; j < c1; j++) {
                const uint32_t *bw = job->b + j * kw;
                o0[j] = neon_ham_single(aw0, bw, full_words, has_rem, mask);
                o1[j] = neon_ham_single(aw1, bw, full_words, has_rem, mask);
                o2[j] = neon_ham_single(aw2, bw, full_words, has_rem, mask);
                o3[j] = neon_ham_single(aw3, bw, full_words, has_rem, mask);
            }
        }
    }
    for (; i < r1; i++) {
        const uint32_t *aw = job->a + i * kw;
        uint32_t *orow = job->out + i * job->n;
        for (size_t j = c0; j < c1; j++) {
            orow[j] = neon_ham_single(aw, job->b + j * kw, full_words, has_rem,
                                      mask);
        }
    }
}

static void neon_hamming_part(void *ctx, uint32_t idx)
{
    const neon_hamming_job *job = ctx;
    if (job->split_rows) {
        const size_t blks = (job->m + 3u) / 4u;
        const size_t r0 = ((size_t)idx * blks / job->parts) * 4u;
        size_t r1 = ((size_t)(idx + 1u) * blks / job->parts) * 4u;
        if (r1 > job->m) {
            r1 = job->m;
        }
        if (r0 < r1) {
            neon_hamming_range(job, r0, r1, 0, job->n);
        }
        return;
    }
    const size_t blks = (job->n + 31u) / 32u;
    const size_t c0 = ((size_t)idx * blks / job->parts) * 32u;
    size_t c1 = ((size_t)(idx + 1u) * blks / job->parts) * 32u;
    if (c1 > job->n) {
        c1 = job->n;
    }
    if (c0 < c1) {
        neon_hamming_range(job, 0, job->m, c0, c1);
    }
}

static void run_neon_hamming(const uint32_t *a, const uint32_t *b,
                             uint32_t *out, size_t m, size_t n, size_t k_bits)
{
    const uint32_t pcores = pcore_count();
    const int split_rows = m >= (size_t)pcores * 4u;
    const size_t blocks = split_rows ? (m + 3u) / 4u : (n + 31u) / 32u;
    uint32_t parts = pcores < blocks ? pcores : (uint32_t)blocks;
    if (parts < 1u) {
        parts = 1u;
    }
    const uint32_t rem = (uint32_t)(k_bits & 31u);
    neon_hamming_job job = {
        .a = a,
        .b = b,
        .out = out,
        .m = m,
        .n = n,
        .k_words = (k_bits + 31u) / 32u,
        .full_words = k_bits / 32u,
        .last_mask = rem == 0 ? 0xffffffffu : ((1u << rem) - 1u),
        .has_rem = rem != 0,
        .parts = parts,
        .split_rows = split_rows,
    };
    neon_pool_run(neon_hamming_part, &job, parts);
}

// ============================================================================
// Shared state for sme.bgemm and sme.hamming
// ============================================================================

typedef struct bgemm_vs_state {
    int is_hamming;
    uint32_t m, n, k_bits;
    size_t k_words;
    int corrupt;
    bgemm_apple_base base;
    double gpu_median_ns;

    // Packed bit buffers for ours (and separate copy for base in sme.hamming).
    uint32_t *ours_a;
    uint32_t *ours_b;
    float *ours_f32;
    uint32_t *ours_u32;

    uint32_t *base_a_bits;
    uint32_t *base_b_bits;
    uint32_t *base_u32;

    // Accelerate cblas_sgemm buffers (sme.bgemm)
    float *cblas_a;
    float *cblas_b;
    float *cblas_c;

    // MPS FP16 buffers & objects (sme.bgemm)
    id<MTLBuffer> f16_a;
    id<MTLBuffer> f16_b;
    id<MTLBuffer> f16_c;
    NSUInteger f16_ra, f16_rb, f16_rc;
    MPSMatrix *f16_ma, *f16_mb, *f16_mc;
    MPSMatrixMultiplication *f16_mm;

    // MPS Int8 -> Float32 buffers & objects (sme.bgemm)
    id<MTLBuffer> i8_a;
    id<MTLBuffer> i8_b;
    id<MTLBuffer> i8_c;
    NSUInteger i8_ra, i8_rb, i8_rc;
    MPSMatrix *i8_ma, *i8_mb, *i8_mc;
    MPSMatrixMultiplication *i8_mm;
} bgemm_vs_state;

static bm_status open_metal(char *message, size_t message_size)
{
    if (bgemm_device != nil) {
        return BM_OK;
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLSharedEvent> event = [device newSharedEvent];
    if (queue == nil || event == nil) {
        snprintf(message, message_size,
                 "Metal refused the command queue or shared event");
        return BM_ERR_METAL;
    }
    bgemm_device = device;
    bgemm_queue = queue;
    bgemm_event = event;
    return BM_OK;
}

static void *alloc_page_aligned(size_t bytes)
{
    void *ptr = NULL;
    const size_t sz = bytes > 0 ? bytes : 64u;
    if (posix_memalign(&ptr, 4096, sz) != 0) {
        return NULL;
    }
    return ptr;
}

static void fill_bits(uint32_t *dst, size_t count, uint32_t seed)
{
    uint32_t st = seed != 0 ? seed : 1u;
    for (size_t i = 0; i < count; i++) {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        dst[i] = st;
    }
}

static void unpack_f32(const uint32_t *bits, size_t rows, size_t k_bits,
                       float *dst)
{
    const size_t kw = (k_bits + 31u) / 32u;
    for (size_t r = 0; r < rows; r++) {
        const uint32_t *src = bits + r * kw;
        float *out = dst + r * k_bits;
        for (size_t t = 0; t < k_bits; t++) {
            out[t] = ((src[t >> 5] >> (t & 31u)) & 1u) ? 1.0f : -1.0f;
        }
    }
}

static void unpack_f16(const uint32_t *bits, size_t rows, size_t k_bits,
                       __fp16 *dst, size_t stride_elems)
{
    const size_t kw = (k_bits + 31u) / 32u;
    for (size_t r = 0; r < rows; r++) {
        const uint32_t *src = bits + r * kw;
        __fp16 *out = dst + r * stride_elems;
        for (size_t t = 0; t < k_bits; t++) {
            out[t] = ((src[t >> 5] >> (t & 31u)) & 1u) ? (__fp16)1.0f
                                                       : (__fp16)(-1.0f);
        }
    }
}

static void unpack_i8(const uint32_t *bits, size_t rows, size_t k_bits,
                      int8_t *dst, size_t stride_elems)
{
    const size_t kw = (k_bits + 31u) / 32u;
    for (size_t r = 0; r < rows; r++) {
        const uint32_t *src = bits + r * kw;
        int8_t *out = dst + r * stride_elems;
        for (size_t t = 0; t < k_bits; t++) {
            out[t] = ((src[t >> 5] >> (t & 31u)) & 1u) ? (int8_t)1
                                                       : (int8_t)(-1);
        }
    }
}

static uint32_t exact_hamming_at(const uint32_t *a, const uint32_t *b,
                                 size_t k_bits, uint64_t row, uint64_t col)
{
    const size_t kw = (k_bits + 31u) / 32u;
    const size_t full = k_bits / 32u;
    const uint32_t rem = (uint32_t)(k_bits & 31u);
    const uint32_t *ar = a + row * kw;
    const uint32_t *br = b + col * kw;
    uint32_t dist = 0;
    for (size_t w = 0; w < full; w++) {
        dist += (uint32_t)__builtin_popcount(ar[w] ^ br[w]);
    }
    if (rem != 0) {
        const uint32_t mask = (1u << rem) - 1u;
        dist += (uint32_t)__builtin_popcount((ar[full] ^ br[full]) & mask);
    }
    return dist;
}

static bm_status run_mps_candidate(MPSMatrixMultiplication *mm, MPSMatrix *ma,
                                   MPSMatrix *mb, MPSMatrix *mc, int use_event,
                                   double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [bgemm_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
        if (use_event) {
            const uint64_t val = ++bgemm_signals;
            [cb encodeSignalEvent:bgemm_event value:val];
            [cb commit];
            const uint64_t deadline = bm_cpu_now_ns() + BGEMM_SPIN_TIMEOUT_NS;
            while (bgemm_event.signaledValue < val) {
                if (bm_cpu_now_ns() > deadline) {
                    [bgemm_event waitUntilSignaledValue:val timeoutMS:1000];
                    if (bgemm_event.signaledValue < val) {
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
}

static bm_status run_apple_base(const bgemm_vs_state *st, bgemm_apple_base cand,
                                double *gpu_ns_out)
{
    switch (cand) {
    case BGEMM_BASE_CBLAS:
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)st->m,
                    (int)st->n, (int)st->k_bits, 1.0f, st->cblas_a,
                    (int)st->k_bits, st->cblas_b, (int)st->k_bits, 0.0f,
                    st->cblas_c, (int)st->n);
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = 0.0;
        }
        return BM_OK;
    case BGEMM_BASE_MPS_F16_WAIT:
        return run_mps_candidate(st->f16_mm, st->f16_ma, st->f16_mb, st->f16_mc,
                                 0, gpu_ns_out);
    case BGEMM_BASE_MPS_F16_EVENT:
        return run_mps_candidate(st->f16_mm, st->f16_ma, st->f16_mb, st->f16_mc,
                                 1, gpu_ns_out);
    case BGEMM_BASE_MPS_I8_WAIT:
        return run_mps_candidate(st->i8_mm, st->i8_ma, st->i8_mb, st->i8_mc, 0,
                                 gpu_ns_out);
    case BGEMM_BASE_MPS_I8_EVENT:
        return run_mps_candidate(st->i8_mm, st->i8_ma, st->i8_mb, st->i8_mc, 1,
                                 gpu_ns_out);
    case BGEMM_BASE_COUNT:
        break;
    }
    return BM_ERR_ARG;
}

static void free_cblas(bgemm_vs_state *st)
{
    free(st->cblas_a);
    free(st->cblas_b);
    free(st->cblas_c);
    st->cblas_a = st->cblas_b = st->cblas_c = NULL;
}

static void free_mps_f16(bgemm_vs_state *st)
{
    st->f16_a = st->f16_b = st->f16_c = nil;
    st->f16_ma = st->f16_mb = st->f16_mc = nil;
    st->f16_mm = nil;
}

static void free_mps_i8(bgemm_vs_state *st)
{
    st->i8_a = st->i8_b = st->i8_c = nil;
    st->i8_ma = st->i8_mb = st->i8_mc = nil;
    st->i8_mm = nil;
}

static void bgemm_vs_release(void *ctx)
{
    bgemm_vs_state *st = ctx;
    if (st == NULL) {
        return;
    }
    free(st->ours_a);
    free(st->ours_b);
    free(st->ours_f32);
    free(st->ours_u32);
    free(st->base_a_bits);
    free(st->base_b_bits);
    free(st->base_u32);
    free_cblas(st);
    free_mps_f16(st);
    free_mps_i8(st);
    free(st);
}

static bm_status bgemm_vs_sample(void *ctx, int side, uint32_t calls,
                                 uint64_t *ns)
{
    bgemm_vs_state *st = ctx;
    @autoreleasepool {
        const uint64_t begin = bm_cpu_now_ns();
        for (uint32_t c = 0; c < calls; c++) {
            bm_status status = BM_OK;
            if (st->is_hamming) {
                if (side == VS_OURS) {
                    status = bm_sme_hamming(st->ours_a, st->ours_b,
                                            st->ours_u32, st->m, st->n,
                                            st->k_bits, 0);
                } else {
                    run_neon_hamming(st->base_a_bits, st->base_b_bits,
                                     st->base_u32, st->m, st->n, st->k_bits);
                }
            } else {
                if (side == VS_OURS) {
                    status = bm_sme_bgemm_f32(st->ours_a, st->ours_b,
                                              st->ours_f32, st->m, st->n,
                                              st->k_bits, 0);
                } else {
                    status = run_apple_base(st, st->base, NULL);
                }
            }
            if (status != BM_OK) {
                return status;
            }
        }
        *ns = bm_cpu_now_ns() - begin;
    }
    return BM_OK;
}

static float bgemm_base_f32_at(const bgemm_vs_state *st, bgemm_apple_base cand,
                               uint64_t row, uint64_t col)
{
    if (cand == BGEMM_BASE_CBLAS) {
        return st->cblas_c[row * st->n + col];
    }
    if (cand == BGEMM_BASE_MPS_F16_WAIT || cand == BGEMM_BASE_MPS_F16_EVENT) {
        const uint8_t *base = st->f16_c.contents;
        return (float)((const __fp16 *)(base + row * st->f16_rc))[col];
    }
    const uint8_t *base = st->i8_c.contents;
    return ((const float *)(base + row * st->i8_rc))[col];
}

static void bgemm_set_corrupt(const bgemm_vs_state *st, int side, int restore,
                              uint32_t *saved_u32, float *saved_f32)
{
    if (st->is_hamming) {
        uint32_t *ptr = side == VS_OURS ? st->ours_u32 : st->base_u32;
        if (!restore) {
            *saved_u32 = ptr[0];
            ptr[0] ^= 1u;
        } else {
            ptr[0] = *saved_u32;
        }
        return;
    }
    if (side == VS_OURS) {
        if (!restore) {
            *saved_f32 = st->ours_f32[0];
            st->ours_f32[0] = NAN;
        } else {
            st->ours_f32[0] = *saved_f32;
        }
        return;
    }
    if (st->base == BGEMM_BASE_CBLAS) {
        if (!restore) {
            *saved_f32 = st->cblas_c[0];
            st->cblas_c[0] = NAN;
        } else {
            st->cblas_c[0] = *saved_f32;
        }
    } else if (st->base == BGEMM_BASE_MPS_F16_WAIT ||
               st->base == BGEMM_BASE_MPS_F16_EVENT) {
        __fp16 *ptr = (__fp16 *)st->f16_c.contents;
        if (!restore) {
            *saved_f32 = (float)ptr[0];
            ptr[0] = (__fp16)NAN;
        } else {
            ptr[0] = (__fp16)*saved_f32;
        }
    } else {
        float *ptr = (float *)st->i8_c.contents;
        if (!restore) {
            *saved_f32 = ptr[0];
            ptr[0] = NAN;
        } else {
            ptr[0] = *saved_f32;
        }
    }
}

static uint64_t check_apple_candidate_entries(const bgemm_vs_state *st,
                                              bgemm_apple_base cand)
{
    uint64_t index[BGEMM_CHECKS];
    bm_apple_sample_indices(st->m, st->n, 0x69u, index, BGEMM_CHECKS);
    uint64_t failed = 0;
    for (size_t e = 0; e < BGEMM_CHECKS; e++) {
        const uint64_t row = index[e] / st->n;
        const uint64_t col = index[e] % st->n;
        const uint32_t dist =
            exact_hamming_at(st->ours_a, st->ours_b, st->k_bits, row, col);
        const float want = (float)((int64_t)st->k_bits - 2 * (int64_t)dist);
        const float got = bgemm_base_f32_at(st, cand, row, col);
        if (memcmp(&got, &want, sizeof(float)) != 0) {
            failed++;
        }
    }
    return failed;
}

static void check_entries(const bgemm_vs_state *st, int side, int *pass,
                          char *text, size_t size)
{
    uint64_t index[BGEMM_CHECKS];
    bm_apple_sample_indices(st->m, st->n, 0x69u, index, BGEMM_CHECKS);
    uint64_t failed = 0;
    if (st->is_hamming) {
        const uint32_t *a = side == VS_OURS ? st->ours_a : st->base_a_bits;
        const uint32_t *b = side == VS_OURS ? st->ours_b : st->base_b_bits;
        const uint32_t *out = side == VS_OURS ? st->ours_u32 : st->base_u32;
        for (size_t e = 0; e < BGEMM_CHECKS; e++) {
            const uint64_t row = index[e] / st->n;
            const uint64_t col = index[e] % st->n;
            const uint32_t want = exact_hamming_at(a, b, st->k_bits, row, col);
            if (out[row * st->n + col] != want) {
                failed++;
            }
        }
        *pass = failed == 0;
        snprintf(text, size, "exact sampled=%d max_err=%u failed=%llu",
                 BGEMM_CHECKS, failed == 0 ? 0u : 1u,
                 (unsigned long long)failed);
        return;
    }

    if (side == VS_OURS) {
        for (size_t e = 0; e < BGEMM_CHECKS; e++) {
            const uint64_t row = index[e] / st->n;
            const uint64_t col = index[e] % st->n;
            const uint32_t dist =
                exact_hamming_at(st->ours_a, st->ours_b, st->k_bits, row, col);
            const float want = (float)((int64_t)st->k_bits - 2 * (int64_t)dist);
            const float got = st->ours_f32[row * st->n + col];
            if (memcmp(&got, &want, sizeof(float)) != 0) {
                failed++;
            }
        }
    } else {
        failed = check_apple_candidate_entries(st, st->base);
    }
    *pass = failed == 0;
    if (side == VS_BASE && st->gpu_median_ns > 0.0) {
        snprintf(text, size, "exact sampled=%d failed=%llu gpu_ns=%.1f",
                 BGEMM_CHECKS, (unsigned long long)failed, st->gpu_median_ns);
    } else {
        snprintf(text, size, "exact sampled=%d failed=%llu", BGEMM_CHECKS,
                 (unsigned long long)failed);
    }
}

static void prove_check_fails(const bgemm_vs_state *st, int side, int *pass,
                              char *text, size_t size)
{
    uint32_t su = 0;
    float sf = 0.0f;
    bgemm_set_corrupt(st, side, 0, &su, &sf);
    int corrupted_pass = 0;
    char corrupted[160];
    check_entries(st, side, &corrupted_pass, corrupted, sizeof corrupted);
    bgemm_set_corrupt(st, side, 1, &su, &sf);
    if (corrupted_pass) {
        *pass = 0;
        snprintf(text, size, "check accepted corrupted entry (0, 0)");
    }
}

// Full-matrix 2048^3 exact verification across all 4,194,304 elements.
static bm_status check_exact_2048(const bgemm_vs_state *st, char *ours_text,
                                  size_t ours_size, char *base_text,
                                  size_t base_size, int *ours_pass,
                                  int *base_pass, char *message,
                                  size_t message_size)
{
    const uint32_t s = BGEMM_EXACT_SIDE;
    const size_t elems = (size_t)s * s;
    float *fa = malloc(elems * sizeof(float));
    float *fb = malloc(elems * sizeof(float));
    float *want = malloc(elems * sizeof(float));
    if (fa == NULL || fb == NULL || want == NULL) {
        free(fa);
        free(fb);
        free(want);
        snprintf(message, message_size,
                 "cannot allocate buffers for 2048^3 exact probe");
        return BM_ERR_MEMORY;
    }
    unpack_f32(st->ours_a, s, s, fa);
    unpack_f32(st->ours_b, s, s, fb);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)s, (int)s, (int)s,
                1.0f, fa, (int)s, fb, (int)s, 0.0f, want, (int)s);
    free(fa);
    free(fb);

    uint64_t ours_diff = 0;
    uint64_t base_diff = 0;
    if (st->is_hamming) {
        for (size_t i = 0; i < elems; i++) {
            const uint32_t wh = (uint32_t)(((int64_t)s - (int64_t)want[i]) / 2);
            ours_diff += st->ours_u32[i] != wh;
            base_diff += st->base_u32[i] != wh;
        }
    } else {
        for (uint32_t r = 0; r < s; r++) {
            for (uint32_t j = 0; j < s; j++) {
                const float w = want[(size_t)r * s + j];
                const float ov = st->ours_f32[(size_t)r * s + j];
                const float bv = bgemm_base_f32_at(st, st->base, r, j);
                ours_diff += memcmp(&ov, &w, sizeof(float)) != 0;
                base_diff += memcmp(&bv, &w, sizeof(float)) != 0;
            }
        }
    }
    free(want);

    size_t u = strlen(ours_text);
    if (u < ours_size) {
        snprintf(ours_text + u, ours_size - u,
                 "; exact %u^3 elements=%zu exact_mismatches=%llu", s, elems,
                 (unsigned long long)ours_diff);
    }
    u = strlen(base_text);
    if (u < base_size) {
        snprintf(base_text + u, base_size - u,
                 "; exact %u^3 exact_mismatches=%llu", s,
                 (unsigned long long)base_diff);
    }
    if (ours_diff != 0) {
        *ours_pass = 0;
    }
    if (base_diff != 0) {
        *base_pass = 0;
    }
    return BM_OK;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static bm_status trial_apple_candidate(const bgemm_vs_state *st,
                                       bgemm_apple_base cand,
                                       double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 3 || warmed < BGEMM_TRIAL_WARM_NS; w++) {
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status status = run_apple_base(st, cand, NULL);
        if (status != BM_OK) {
            return status;
        }
        const uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
        if (w >= 128) {
            break;
        }
    }
    double walls[BGEMM_TRIAL_SAMPLES];
    double gpus[BGEMM_TRIAL_SAMPLES];
    for (int i = 0; i < BGEMM_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status status =
            run_apple_base(st, cand, gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, BGEMM_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[BGEMM_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, BGEMM_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[BGEMM_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

bm_status vs_bgemm_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    const int is_bgemm = strcmp(request->name, "sme.bgemm") == 0;
    const int is_hamming = strcmp(request->name, "sme.hamming") == 0;
    if (!is_bgemm && !is_hamming) {
        snprintf(message, message_size, "unknown binary GEMM case '%s'",
                 request->name != NULL ? request->name : "");
        return BM_ERR_ARG;
    }
    if (request->dim_count != 3) {
        snprintf(message, message_size, "%s takes a size of MxNxK",
                 request->name);
        return BM_ERR_ARG;
    }
    const uint64_t m = request->dims[0];
    const uint64_t n = request->dims[1];
    const uint64_t k_bits = request->dims[2];
    if (m == 0 || n == 0 || k_bits == 0 || m > (1u << 24) || n > (1u << 24) ||
        k_bits > (1u << 24)) {
        snprintf(message, message_size, "%s: dimension out of range",
                 request->name);
        return BM_ERR_ARG;
    }
    if (!bm_sme_bi32_present()) {
        snprintf(message, message_size,
                 "%s: CPU lacks SME2 1-bit binary outer products",
                 request->name);
        return BM_ERR_UNSUPPORTED;
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    bgemm_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->is_hamming = is_hamming;
    st->m = (uint32_t)m;
    st->n = (uint32_t)n;
    st->k_bits = (uint32_t)k_bits;
    st->k_words = (size_t)((k_bits + 31u) / 32u);
    st->corrupt = request->corrupt;

    st->ours_a = alloc_page_aligned((size_t)m * st->k_words * sizeof(uint32_t));
    st->ours_b = alloc_page_aligned((size_t)n * st->k_words * sizeof(uint32_t));
    if (is_hamming) {
        st->ours_u32 = alloc_page_aligned((size_t)m * n * sizeof(uint32_t));
        st->base_a_bits =
            alloc_page_aligned((size_t)m * st->k_words * sizeof(uint32_t));
        st->base_b_bits =
            alloc_page_aligned((size_t)n * st->k_words * sizeof(uint32_t));
        st->base_u32 = alloc_page_aligned((size_t)m * n * sizeof(uint32_t));
    } else {
        st->ours_f32 = alloc_page_aligned((size_t)m * n * sizeof(float));
    }
    if (st->ours_a == NULL || st->ours_b == NULL ||
        (is_hamming && (st->ours_u32 == NULL || st->base_a_bits == NULL ||
                        st->base_b_bits == NULL || st->base_u32 == NULL)) ||
        (!is_hamming && st->ours_f32 == NULL)) {
        bgemm_vs_release(st);
        snprintf(message, message_size, "%s: cannot allocate packed buffers",
                 request->name);
        return BM_ERR_MEMORY;
    }

    fill_bits(st->ours_a, (size_t)m * st->k_words, 0x9e3779b9u);
    fill_bits(st->ours_b, (size_t)n * st->k_words, 0x2545f491u);

    bm_status status = BM_OK;
    if (is_hamming) {
        memcpy(st->base_a_bits, st->ours_a,
               (size_t)m * st->k_words * sizeof(uint32_t));
        memcpy(st->base_b_bits, st->ours_b,
               (size_t)n * st->k_words * sizeof(uint32_t));
        memset(st->ours_u32, 0, (size_t)m * n * sizeof(uint32_t));
        memset(st->base_u32, 0, (size_t)m * n * sizeof(uint32_t));

        status = bm_sme_hamming(st->ours_a, st->ours_b, st->ours_u32, st->m,
                                st->n, st->k_bits, 0);
        if (status == BM_OK) {
            run_neon_hamming(st->base_a_bits, st->base_b_bits, st->base_u32,
                             st->m, st->n, st->k_bits);
            snprintf(pair->base_call, sizeof pair->base_call, "neon.vcnt.%ut",
                     pcore_count());
            pair->trials[0] = '\0';
            check_entries(st, VS_OURS, &pair->check_pass[VS_OURS],
                          pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
            prove_check_fails(st, VS_OURS, &pair->check_pass[VS_OURS],
                              pair->check[VS_OURS],
                              sizeof pair->check[VS_OURS]);
            check_entries(st, VS_BASE, &pair->check_pass[VS_BASE],
                          pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
            prove_check_fails(st, VS_BASE, &pair->check_pass[VS_BASE],
                              pair->check[VS_BASE],
                              sizeof pair->check[VS_BASE]);
        }
    } else {
        memset(st->ours_f32, 0, (size_t)m * n * sizeof(float));
        status = bm_sme_bgemm_f32(st->ours_a, st->ours_b, st->ours_f32, st->m,
                                  st->n, st->k_bits, 0);
        if (status == BM_OK) {
            check_entries(st, VS_OURS, &pair->check_pass[VS_OURS],
                          pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
            prove_check_fails(st, VS_OURS, &pair->check_pass[VS_OURS],
                              pair->check[VS_OURS],
                              sizeof pair->check[VS_OURS]);
        }

        const int has_metal = (open_metal(message, message_size) == BM_OK);
        double wall_ns[BGEMM_BASE_COUNT];
        double gpu_ns[BGEMM_BASE_COUNT];
        for (int i = 0; i < BGEMM_BASE_COUNT; i++) {
            wall_ns[i] = INFINITY;
            gpu_ns[i] = 0.0;
        }

        // Candidate 1: Accelerate cblas_sgemm (float32 {-1, +1})
        const uint64_t f32_bytes =
            (m * k_bits + n * k_bits + m * n) * sizeof(float);
        if (status == BM_OK && f32_bytes <= BGEMM_MAX_APPLE_BYTES) {
            st->cblas_a = alloc_page_aligned((size_t)m * k_bits * sizeof(float));
            st->cblas_b = alloc_page_aligned((size_t)n * k_bits * sizeof(float));
            st->cblas_c = alloc_page_aligned((size_t)m * n * sizeof(float));
            if (st->cblas_a && st->cblas_b && st->cblas_c) {
                unpack_f32(st->ours_a, m, k_bits, st->cblas_a);
                unpack_f32(st->ours_b, n, k_bits, st->cblas_b);
                memset(st->cblas_c, 0, (size_t)m * n * sizeof(float));
                if (trial_apple_candidate(st, BGEMM_BASE_CBLAS,
                                          &wall_ns[BGEMM_BASE_CBLAS],
                                          NULL) == BM_OK &&
                    check_apple_candidate_entries(st, BGEMM_BASE_CBLAS) == 0) {
                    // Valid
                } else {
                    wall_ns[BGEMM_BASE_CBLAS] = INFINITY;
                }
            } else {
                free_cblas(st);
            }
        }

        // Candidate 2: MPSMatrixMultiplication FP16 (transposeRight = YES)
        if (status == BM_OK && has_metal) {
            st->f16_ra = [MPSMatrixDescriptor
                rowBytesForColumns:k_bits
                          dataType:MPSDataTypeFloat16];
            st->f16_rb = [MPSMatrixDescriptor
                rowBytesForColumns:k_bits
                          dataType:MPSDataTypeFloat16];
            st->f16_rc = [MPSMatrixDescriptor
                rowBytesForColumns:n
                          dataType:MPSDataTypeFloat16];
            const uint64_t f16_bytes =
                m * st->f16_ra + n * st->f16_rb + m * st->f16_rc;
            if (f16_bytes <= BGEMM_MAX_APPLE_BYTES) {
                st->f16_a = [bgemm_device
                    newBufferWithLength:(size_t)m * st->f16_ra
                                options:MTLResourceStorageModeShared];
                st->f16_b = [bgemm_device
                    newBufferWithLength:(size_t)n * st->f16_rb
                                options:MTLResourceStorageModeShared];
                st->f16_c = [bgemm_device
                    newBufferWithLength:(size_t)m * st->f16_rc
                                options:MTLResourceStorageModeShared];
                if (st->f16_a && st->f16_b && st->f16_c) {
                    memset(st->f16_a.contents, 0, (size_t)m * st->f16_ra);
                    memset(st->f16_b.contents, 0, (size_t)n * st->f16_rb);
                    memset(st->f16_c.contents, 0, (size_t)m * st->f16_rc);
                    unpack_f16(st->ours_a, m, k_bits,
                               (__fp16 *)st->f16_a.contents,
                               st->f16_ra / sizeof(__fp16));
                    unpack_f16(st->ours_b, n, k_bits,
                               (__fp16 *)st->f16_b.contents,
                               st->f16_rb / sizeof(__fp16));
                    st->f16_ma = [[MPSMatrix alloc]
                        initWithBuffer:st->f16_a
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:m
                                                            columns:k_bits
                                                           rowBytes:st->f16_ra
                                                           dataType:
                                                               MPSDataTypeFloat16]];
                    st->f16_mb = [[MPSMatrix alloc]
                        initWithBuffer:st->f16_b
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:n
                                                            columns:k_bits
                                                           rowBytes:st->f16_rb
                                                           dataType:
                                                               MPSDataTypeFloat16]];
                    st->f16_mc = [[MPSMatrix alloc]
                        initWithBuffer:st->f16_c
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:m
                                                            columns:n
                                                           rowBytes:st->f16_rc
                                                           dataType:
                                                               MPSDataTypeFloat16]];
                    st->f16_mm = [[MPSMatrixMultiplication alloc]
                        initWithDevice:bgemm_device
                         transposeLeft:NO
                        transposeRight:YES
                            resultRows:m
                         resultColumns:n
                       interiorColumns:k_bits
                                 alpha:1.0
                                  beta:0.0];
                    if (st->f16_ma && st->f16_mb && st->f16_mc && st->f16_mm) {
                        if (trial_apple_candidate(
                                st, BGEMM_BASE_MPS_F16_WAIT,
                                &wall_ns[BGEMM_BASE_MPS_F16_WAIT],
                                &gpu_ns[BGEMM_BASE_MPS_F16_WAIT]) == BM_OK &&
                            check_apple_candidate_entries(
                                st, BGEMM_BASE_MPS_F16_WAIT) == 0) {
                            (void)trial_apple_candidate(
                                st, BGEMM_BASE_MPS_F16_EVENT,
                                &wall_ns[BGEMM_BASE_MPS_F16_EVENT], NULL);
                            gpu_ns[BGEMM_BASE_MPS_F16_EVENT] =
                                gpu_ns[BGEMM_BASE_MPS_F16_WAIT];
                        } else {
                            wall_ns[BGEMM_BASE_MPS_F16_WAIT] = INFINITY;
                        }
                    }
                }
            }
        }

        // Candidate 3: MPSMatrixMultiplication Int8 -> Float32
        if (status == BM_OK && has_metal) {
            st->i8_ra = [MPSMatrixDescriptor rowBytesForColumns:k_bits
                                                       dataType:MPSDataTypeInt8];
            st->i8_rb = [MPSMatrixDescriptor rowBytesForColumns:k_bits
                                                       dataType:MPSDataTypeInt8];
            st->i8_rc = [MPSMatrixDescriptor
                rowBytesForColumns:n
                          dataType:MPSDataTypeFloat32];
            const uint64_t i8_bytes =
                m * st->i8_ra + n * st->i8_rb + m * st->i8_rc;
            if (i8_bytes <= BGEMM_MAX_APPLE_BYTES) {
                st->i8_a = [bgemm_device
                    newBufferWithLength:(size_t)m * st->i8_ra
                                options:MTLResourceStorageModeShared];
                st->i8_b = [bgemm_device
                    newBufferWithLength:(size_t)n * st->i8_rb
                                options:MTLResourceStorageModeShared];
                st->i8_c = [bgemm_device
                    newBufferWithLength:(size_t)m * st->i8_rc
                                options:MTLResourceStorageModeShared];
                if (st->i8_a && st->i8_b && st->i8_c) {
                    memset(st->i8_a.contents, 0, (size_t)m * st->i8_ra);
                    memset(st->i8_b.contents, 0, (size_t)n * st->i8_rb);
                    memset(st->i8_c.contents, 0, (size_t)m * st->i8_rc);
                    unpack_i8(st->ours_a, m, k_bits, (int8_t *)st->i8_a.contents,
                              st->i8_ra);
                    unpack_i8(st->ours_b, n, k_bits, (int8_t *)st->i8_b.contents,
                              st->i8_rb);
                    st->i8_ma = [[MPSMatrix alloc]
                        initWithBuffer:st->i8_a
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:m
                                                            columns:k_bits
                                                           rowBytes:st->i8_ra
                                                           dataType:
                                                               MPSDataTypeInt8]];
                    st->i8_mb = [[MPSMatrix alloc]
                        initWithBuffer:st->i8_b
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:n
                                                            columns:k_bits
                                                           rowBytes:st->i8_rb
                                                           dataType:
                                                               MPSDataTypeInt8]];
                    st->i8_mc = [[MPSMatrix alloc]
                        initWithBuffer:st->i8_c
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:m
                                                            columns:n
                                                           rowBytes:st->i8_rc
                                                           dataType:
                                                               MPSDataTypeFloat32]];
                    st->i8_mm = [[MPSMatrixMultiplication alloc]
                        initWithDevice:bgemm_device
                         transposeLeft:NO
                        transposeRight:YES
                            resultRows:m
                         resultColumns:n
                       interiorColumns:k_bits
                                 alpha:1.0
                                  beta:0.0];
                    if (st->i8_ma && st->i8_mb && st->i8_mc && st->i8_mm) {
                        if (trial_apple_candidate(
                                st, BGEMM_BASE_MPS_I8_WAIT,
                                &wall_ns[BGEMM_BASE_MPS_I8_WAIT],
                                &gpu_ns[BGEMM_BASE_MPS_I8_WAIT]) == BM_OK &&
                            check_apple_candidate_entries(
                                st, BGEMM_BASE_MPS_I8_WAIT) == 0) {
                            (void)trial_apple_candidate(
                                st, BGEMM_BASE_MPS_I8_EVENT,
                                &wall_ns[BGEMM_BASE_MPS_I8_EVENT], NULL);
                            gpu_ns[BGEMM_BASE_MPS_I8_EVENT] =
                                gpu_ns[BGEMM_BASE_MPS_I8_WAIT];
                        } else {
                            wall_ns[BGEMM_BASE_MPS_I8_WAIT] = INFINITY;
                        }
                    }
                }
            }
        }

        // Pick fastest verified Apple baseline and free the losing buffers.
        int best = -1;
        double best_ns = INFINITY;
        for (int i = 0; i < BGEMM_BASE_COUNT; i++) {
            if (wall_ns[i] < best_ns) {
                best_ns = wall_ns[i];
                best = i;
            }
        }
        if (best < 0) {
            bgemm_vs_release(st);
            snprintf(message, message_size,
                     "%s: no Apple baseline fits in memory (< 2 GiB)",
                     request->name);
            return BM_ERR_MEMORY;
        }
        st->base = (bgemm_apple_base)best;
        st->gpu_median_ns = gpu_ns[best];
        if (best != BGEMM_BASE_CBLAS) {
            free_cblas(st);
        }
        if (best != BGEMM_BASE_MPS_F16_WAIT &&
            best != BGEMM_BASE_MPS_F16_EVENT) {
            free_mps_f16(st);
        }
        if (best != BGEMM_BASE_MPS_I8_WAIT && best != BGEMM_BASE_MPS_I8_EVENT) {
            free_mps_i8(st);
        }

        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 bgemm_base_names[best]);
        size_t pos = 0;
        pair->trials[0] = '\0';
        for (int i = 0; i < BGEMM_BASE_COUNT; i++) {
            if (pos + 2 >= sizeof pair->trials) {
                break;
            }
            if (isfinite(wall_ns[i])) {
                pos += (size_t)snprintf(pair->trials + pos,
                                        sizeof pair->trials - pos, "%s%s=%.1f",
                                        pos == 0 ? "" : " ",
                                        bgemm_base_names[i], wall_ns[i]);
            } else {
                pos += (size_t)snprintf(pair->trials + pos,
                                        sizeof pair->trials - pos, "%s%s=inf",
                                        pos == 0 ? "" : " ",
                                        bgemm_base_names[i]);
            }
        }

        status = run_apple_base(st, st->base, NULL);
        if (status == BM_OK) {
            check_entries(st, VS_BASE, &pair->check_pass[VS_BASE],
                          pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
            prove_check_fails(st, VS_BASE, &pair->check_pass[VS_BASE],
                              pair->check[VS_BASE],
                              sizeof pair->check[VS_BASE]);
        }
    }

    if (status == BM_OK && m == BGEMM_EXACT_SIDE && n == BGEMM_EXACT_SIDE &&
        k_bits == BGEMM_EXACT_SIDE) {
        status = check_exact_2048(
            st, pair->check[VS_OURS], sizeof pair->check[VS_OURS],
            pair->check[VS_BASE], sizeof pair->check[VS_BASE],
            &pair->check_pass[VS_OURS], &pair->check_pass[VS_BASE], message,
            message_size);
    }

    if (status == BM_OK && st->corrupt >= 0) {
        uint32_t su = 0;
        float sf = 0.0f;
        bgemm_set_corrupt(st, st->corrupt, 0, &su, &sf);
        check_entries(st, st->corrupt, &pair->check_pass[st->corrupt],
                      pair->check[st->corrupt],
                      sizeof pair->check[st->corrupt]);
    }

    if (status != BM_OK) {
        bgemm_vs_release(st);
        if (message[0] == '\0') {
            snprintf(message, message_size, "%s %llux%llux%llu: %s",
                     request->name, (unsigned long long)m,
                     (unsigned long long)n, (unsigned long long)k_bits,
                     bm_status_str(status));
        }
        return status;
    }

    pair->state = st;
    pair->sample = bgemm_vs_sample;
    pair->release = bgemm_vs_release;
    pair->bytes = ((double)m * (double)st->k_words +
                   (double)n * (double)st->k_words + (double)m * (double)n) *
                  4.0;
    pair->flops = 2.0 * (double)m * (double)n * (double)k_bits;
    if (is_hamming || st->base == BGEMM_BASE_CBLAS) {
        pair->calls = pair->flops < 1.0e6 ? 64u
                      : (pair->flops < 50.0e6 ? 8u : 1u);
    } else {
        pair->calls = 1u;
    }
    return BM_OK;
}
