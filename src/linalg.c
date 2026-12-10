// SPDX-License-Identifier: Apache-2.0
#include <baremetal/linalg.h>
#include <baremetal/sme.h>

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/sysctl.h>

#include "linalg_pool.h"

// Part bounds fall on 128-byte cache lines, so no line of an output is
// written by two threads.
#define LINE_FLOATS 32

static _Atomic uint32_t configured_threads;
static _Atomic size_t configured_bytes = BM_LINALG_PARALLEL_BYTES;
static uint32_t core_threads;
static pthread_once_t cores_read = PTHREAD_ONCE_INIT;

static void read_cores(void)
{
    uint32_t cores = 0;
    size_t size = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &size, NULL, 0) != 0 ||
        cores == 0) {
        cores = 1;
    }
    core_threads = cores < BM_LINALG_MAX_THREADS ? cores : BM_LINALG_MAX_THREADS;
}

void bm_linalg_config_get(bm_linalg_config *out)
{
    pthread_once(&cores_read, read_cores);
    uint32_t threads =
        atomic_load_explicit(&configured_threads, memory_order_relaxed);
    out->threads = threads != 0 ? threads : core_threads;
    out->parallel_bytes =
        atomic_load_explicit(&configured_bytes, memory_order_relaxed);
}

bm_status bm_linalg_configure(const bm_linalg_config *config)
{
    if (config != NULL && config->threads > BM_LINALG_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    atomic_store_explicit(&configured_threads,
                          config != NULL ? config->threads : 0,
                          memory_order_relaxed);
    atomic_store_explicit(&configured_bytes,
                          config != NULL ? config->parallel_bytes
                                         : BM_LINALG_PARALLEL_BYTES,
                          memory_order_relaxed);
    return BM_OK;
}

uint32_t bm_linalg_parts(size_t bytes, uint32_t threads, size_t parallel_bytes)
{
    return threads > 1 && bytes >= parallel_bytes ? threads : 1;
}

static size_t bound(size_t n, uint32_t parts, uint32_t index, size_t align)
{
    if (index >= parts) {
        return n;
    }
    size_t at = n / parts * index + n % parts * index / parts;
    return at - at % align;
}

void bm_linalg_range(size_t n, uint32_t parts, uint32_t index, size_t align,
                     size_t *lo, size_t *hi)
{
    if (parts == 0) {
        *lo = 0;
        *hi = n;
        return;
    }
    if (align == 0) {
        align = 1;
    }
    *lo = bound(n, parts, index, align);
    *hi = bound(n, parts, index + 1, align);
}

// A stream call past this many bytes per thread is cut into more chunks than
// threads, up to four each, so a thread that wakes late or runs slow costs a
// chunk rather than a whole share.
#define CHUNK_BYTES (4u << 20)

static uint32_t parts_for(size_t bytes)
{
    if (bytes < atomic_load_explicit(&configured_bytes, memory_order_relaxed)) {
        return 1;
    }
    bm_linalg_config config;
    bm_linalg_config_get(&config);
    return bm_linalg_parts(bytes, config.threads, config.parallel_bytes);
}

uint32_t bm_linalg_chunks_for(size_t bytes, uint32_t threads)
{
    size_t each = bytes / threads / CHUNK_BYTES;
    return threads * (each < 1 ? 1 : each > 4 ? 4 : (uint32_t)each);
}

static void vadd_kernel(const float *a, const float *b, float *c, size_t n)
{
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t s[4];
        for (int j = 0; j < 4; j++) {
            s[j] = vaddq_f32(vld1q_f32(a + i + 4 * j), vld1q_f32(b + i + 4 * j));
        }
        for (int j = 0; j < 4; j++) {
            vst1q_f32(c + i + 4 * j, s[j]);
        }
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(c + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

static void saxpy_kernel(float a, const float *x, float *y, size_t n)
{
    size_t i = 0;
    float32x4_t va = vdupq_n_f32(a);
    for (; i + 16 <= n; i += 16) {
        float32x4_t s[4];
        for (int j = 0; j < 4; j++) {
            s[j] = vfmaq_f32(vld1q_f32(y + i + 4 * j), vld1q_f32(x + i + 4 * j),
                             va);
        }
        for (int j = 0; j < 4; j++) {
            vst1q_f32(y + i + 4 * j, s[j]);
        }
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vld1q_f32(x + i), va));
    }
    for (; i < n; i++) {
        y[i] = fmaf(a, x[i], y[i]);
    }
}

static float sdot_kernel(const float *x, const float *y, size_t n)
{
    // A call shorter than one step never reaches the accumulators above index
    // zero, so it takes the one it uses and clears no others.
    if (n < 32) {
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(x + i), vld1q_f32(y + i));
        }
        float sum = vaddvq_f32(acc0);
        for (; i < n; i++) {
            sum = fmaf(x[i], y[i], sum);
        }
        return sum;
    }
    float32x4_t acc[8];
    for (int j = 0; j < 8; j++) {
        acc[j] = vdupq_n_f32(0.0f);
    }
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        for (int j = 0; j < 8; j++) {
            acc[j] = vfmaq_f32(acc[j], vld1q_f32(x + i + 4 * j),
                               vld1q_f32(y + i + 4 * j));
        }
    }
    for (; i + 4 <= n; i += 4) {
        acc[0] = vfmaq_f32(acc[0], vld1q_f32(x + i), vld1q_f32(y + i));
    }
    for (int j = 0; j < 4; j++) {
        acc[j] = vaddq_f32(acc[j], acc[j + 4]);
    }
    acc[0] = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
    float sum = vaddvq_f32(acc[0]);
    for (; i < n; i++) {
        sum = fmaf(x[i], y[i], sum);
    }
    return sum;
}

typedef struct stream_job {
    const float *a;
    const float *b;
    float *c;
    float scalar;
    size_t n;
    // One partial dot product per chunk, each on a cache line of its own.
    struct {
        float value;
        char pad[128 - sizeof(float)];
    } partial[BM_POOL_MAX_CHUNKS];
} stream_job;

static void vadd_part(void *ctx, uint32_t index, uint32_t parts)
{
    stream_job *job = ctx;
    size_t lo, hi;
    bm_linalg_range(job->n, parts, index, LINE_FLOATS, &lo, &hi);
    vadd_kernel(job->a + lo, job->b + lo, job->c + lo, hi - lo);
}

static void saxpy_part(void *ctx, uint32_t index, uint32_t parts)
{
    stream_job *job = ctx;
    size_t lo, hi;
    bm_linalg_range(job->n, parts, index, LINE_FLOATS, &lo, &hi);
    saxpy_kernel(job->scalar, job->a + lo, job->c + lo, hi - lo);
}

static void sdot_part(void *ctx, uint32_t index, uint32_t parts)
{
    stream_job *job = ctx;
    size_t lo, hi;
    bm_linalg_range(job->n, parts, index, LINE_FLOATS, &lo, &hi);
    job->partial[index].value = sdot_kernel(job->a + lo, job->b + lo, hi - lo);
}

void bm_neon_vadd(const float *a, const float *b, float *c, size_t n)
{
    uint32_t parts = parts_for(12 * n);
    if (parts == 1) {
        vadd_kernel(a, b, c, n);
        return;
    }
    stream_job job = {.a = a, .b = b, .c = c, .n = n};
    bm_pool_run(vadd_part, &job, parts, bm_linalg_chunks_for(12 * n, parts));
}

void bm_neon_saxpy(size_t n, float a, const float *x, float *y)
{
    uint32_t parts = parts_for(12 * n);
    if (parts == 1) {
        saxpy_kernel(a, x, y, n);
        return;
    }
    stream_job job = {.a = x, .c = y, .scalar = a, .n = n};
    bm_pool_run(saxpy_part, &job, parts, bm_linalg_chunks_for(12 * n, parts));
}

float bm_neon_sdot(const float *x, const float *y, size_t n)
{
    uint32_t parts = parts_for(8 * n);
    if (parts == 1) {
        return sdot_kernel(x, y, n);
    }
    stream_job job = {.a = x, .b = y, .n = n};
    uint32_t chunks = bm_linalg_chunks_for(8 * n, parts);
    bm_pool_run(sdot_part, &job, parts, chunks);
    float sum = 0.0f;
    for (uint32_t i = 0; i < chunks; i++) {
        sum += job.partial[i].value;
    }
    return sum;
}

// 1 when n sits in the window where a stream routine's streaming-mode kernel
// is the faster of ours and this CPU has FEAT_SME2.
static int sme_stream_window(size_t n, size_t first, size_t last)
{
    return n >= first && n <= last && bm_sme_present();
}

void bm_vadd(const float *a, const float *b, float *c, size_t n)
{
    if (sme_stream_window(n, BM_VADD_SME_FIRST, BM_VADD_SME_LAST)) {
        bm_sme_vadd(a, b, c, n);
        return;
    }
    bm_neon_vadd(a, b, c, n);
}

void bm_saxpy(size_t n, float a, const float *x, float *y)
{
    if (sme_stream_window(n, BM_SAXPY_SME_FIRST, BM_SAXPY_SME_LAST)) {
        bm_sme_saxpy(n, a, x, y);
        return;
    }
    bm_neon_saxpy(n, a, x, y);
}

float bm_sdot(const float *x, const float *y, size_t n)
{
    if (sme_stream_window(n, BM_SDOT_SME_FIRST, BM_SDOT_SME_LAST)) {
        return bm_sme_sdot(x, y, n);
    }
    return bm_neon_sdot(x, y, n);
}

uint32_t bm_linalg_parts_for(size_t bytes)
{
    return parts_for(bytes);
}
