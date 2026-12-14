// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/lapack.h>
#include <baremetal/qr.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// SME2 tile geometry:
//   FP64: 8 ZA64 tiles (8x8 each) in a 2x4 grid -> MR64 = 16, NR64 = 32
//   FP32: 4 ZA32 tiles (16x16 each) in a 2x2 grid -> MR32 = 32, NR32 = 32
#define T64 8u
#define MR64 16u
#define NR64 32u

#define T32 16u
#define MR32 32u
#define NR32 32u

#define KC64_MAX 1024u
#define KC32_MAX 1024u
#define NC64_STRIP 256u
#define NC32_STRIP 256u

// Maximum retained scratch bytes per slot in the 2-slot cache (64 MiB).
#define QR_SCRATCH_MAX_BYTES (64u << 20)

static uint32_t perf_core_count(void)
{
    static _Atomic uint32_t cached;
    uint32_t cores = atomic_load_explicit(&cached, memory_order_relaxed);
    if (cores != 0u) {
        return cores;
    }
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        cores = 2u;
    } else {
        cores = raw < BM_SME_MAX_THREADS ? (uint32_t)raw : BM_SME_MAX_THREADS;
    }
    atomic_store_explicit(&cached, cores, memory_order_relaxed);
    return cores;
}

static uint32_t clamp_threads(uint32_t req, uint32_t max_use)
{
    uint32_t pcores = perf_core_count();
    uint32_t cap = max_use < pcores ? max_use : pcores;
    if (cap < 1u) {
        cap = 1u;
    }
    if (req == 0u || req > cap) {
        return cap;
    }
    return req;
}

// Minimum thread count guaranteed to span both P-core clusters (and thus both
// SME2 engines) on a dual-cluster M4 Pro (pcores / 2 + 1 = 6).
static uint32_t sme_span_threads(uint32_t req)
{
    uint32_t pcores = perf_core_count();
    uint32_t span = pcores >= 4u ? (pcores / 2u + 1u) : pcores;
    return clamp_threads(req, span);
}

// ---------------------------------------------------------------------------
// 2-slot 128-byte-aligned thread-safe scratch cache
// ---------------------------------------------------------------------------

typedef struct {
    void *ptr;
    size_t bytes;
} qr_scratch_slot;

static pthread_mutex_t g_qr_scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static qr_scratch_slot g_qr_scratch[2];

static void *qr_scratch_acquire(size_t need_bytes, size_t *out_bytes)
{
    if (need_bytes == 0u) {
        *out_bytes = 0u;
        return NULL;
    }
    if (need_bytes > SIZE_MAX - 4096u) {
        return NULL;
    }
    size_t cap = (need_bytes + 4095u) & ~(size_t)4095u;
    void *ptr = NULL;
    size_t got = 0u;
    if (pthread_mutex_trylock(&g_qr_scratch_mu) == 0) {
        int pick = -1;
        if (g_qr_scratch[0].ptr != NULL && g_qr_scratch[0].bytes >= cap) {
            pick = 0;
        }
        if (g_qr_scratch[1].ptr != NULL && g_qr_scratch[1].bytes >= cap &&
            (pick < 0 || g_qr_scratch[1].bytes < g_qr_scratch[0].bytes)) {
            pick = 1;
        }
        if (pick < 0 && cap <= QR_SCRATCH_MAX_BYTES) {
            if (g_qr_scratch[0].ptr != NULL && g_qr_scratch[1].ptr != NULL) {
                pick = g_qr_scratch[0].bytes <= g_qr_scratch[1].bytes ? 0 : 1;
            } else if (g_qr_scratch[0].ptr != NULL) {
                pick = 0;
            } else if (g_qr_scratch[1].ptr != NULL) {
                pick = 1;
            }
        }
        if (pick >= 0) {
            ptr = g_qr_scratch[pick].ptr;
            got = g_qr_scratch[pick].bytes;
            g_qr_scratch[pick].ptr = NULL;
            g_qr_scratch[pick].bytes = 0u;
        }
        pthread_mutex_unlock(&g_qr_scratch_mu);
    }
    if (ptr != NULL) {
        if (got >= cap) {
            *out_bytes = got;
            return ptr;
        }
        free(ptr);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 128u, cap) != 0) {
        return NULL;
    }
    *out_bytes = cap;
    return raw;
}

static void qr_scratch_release(void *ptr, size_t bytes)
{
    if (ptr == NULL) {
        return;
    }
    void *evict = ptr;
    if (bytes <= QR_SCRATCH_MAX_BYTES &&
        pthread_mutex_trylock(&g_qr_scratch_mu) == 0) {
        if (g_qr_scratch[0].ptr == NULL) {
            g_qr_scratch[0].ptr = ptr;
            g_qr_scratch[0].bytes = bytes;
            evict = NULL;
        } else if (g_qr_scratch[1].ptr == NULL) {
            g_qr_scratch[1].ptr = ptr;
            g_qr_scratch[1].bytes = bytes;
            evict = NULL;
        } else {
            int sm = g_qr_scratch[0].bytes <= g_qr_scratch[1].bytes ? 0 : 1;
            if (bytes > g_qr_scratch[sm].bytes) {
                evict = g_qr_scratch[sm].ptr;
                g_qr_scratch[sm].ptr = ptr;
                g_qr_scratch[sm].bytes = bytes;
            }
        }
        pthread_mutex_unlock(&g_qr_scratch_mu);
    }
    free(evict);
}

__attribute__((destructor)) static void qr_scratch_fini(void)
{
    pthread_mutex_lock(&g_qr_scratch_mu);
    for (int i = 0; i < 2; i++) {
        free(g_qr_scratch[i].ptr);
        g_qr_scratch[i].ptr = NULL;
        g_qr_scratch[i].bytes = 0u;
    }
    pthread_mutex_unlock(&g_qr_scratch_mu);
}

// ---------------------------------------------------------------------------
// Bounds Validation & Sizing Helpers
// ---------------------------------------------------------------------------

static inline size_t round_up_sz(size_t x, size_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static int check_mat_overflow(size_t rows, size_t cols, size_t ld, size_t elem)
{
    if (rows == 0u || cols == 0u) {
        return 1;
    }
    if (ld > SIZE_MAX / elem) {
        return 0;
    }
    if (rows - 1u > (SIZE_MAX / elem - cols) / (ld > 0u ? ld : 1u)) {
        return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Normal-Mode NEON Packing Helpers (FP64 & FP32)
// ---------------------------------------------------------------------------

static inline void copy_32d(double *dst, const double *src)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    for (size_t i = 0u; i < 32u; i += 2u) {
        vst1q_f64(dst + i, vld1q_f64(src + i));
    }
    return;
#endif
#endif
    __asm__ volatile("ldp q0, q1, [%1]\n\t"
                     "ldp q2, q3, [%1, #32]\n\t"
                     "ldp q4, q5, [%1, #64]\n\t"
                     "ldp q6, q7, [%1, #96]\n\t"
                     "stp q0, q1, [%0]\n\t"
                     "stp q2, q3, [%0, #32]\n\t"
                     "stp q4, q5, [%0, #64]\n\t"
                     "stp q6, q7, [%0, #96]\n\t"
                     "ldp q0, q1, [%1, #128]\n\t"
                     "ldp q2, q3, [%1, #160]\n\t"
                     "ldp q4, q5, [%1, #192]\n\t"
                     "ldp q6, q7, [%1, #224]\n\t"
                     "stp q0, q1, [%0, #128]\n\t"
                     "stp q2, q3, [%0, #160]\n\t"
                     "stp q4, q5, [%0, #192]\n\t"
                     "stp q6, q7, [%0, #224]"
                     :
                     : "r"(dst), "r"(src)
                     : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                       "memory");
}

static inline void copy_16d(double *dst, const double *src)
{
    for (size_t i = 0u; i < 16u; i += 2u) {
        vst1q_f64(dst + i, vld1q_f64(src + i));
    }
}

static inline void copy_32f(float *dst, const float *src)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    for (size_t i = 0u; i < 32u; i += 4u) {
        vst1q_f32(dst + i, vld1q_f32(src + i));
    }
    return;
#endif
#endif
    __asm__ volatile("ldp q0, q1, [%1]\n\t"
                     "ldp q2, q3, [%1, #32]\n\t"
                     "ldp q4, q5, [%1, #64]\n\t"
                     "ldp q6, q7, [%1, #96]\n\t"
                     "stp q0, q1, [%0]\n\t"
                     "stp q2, q3, [%0, #32]\n\t"
                     "stp q4, q5, [%0, #64]\n\t"
                     "stp q6, q7, [%0, #96]"
                     :
                     : "r"(dst), "r"(src)
                     : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                       "memory");
}

static inline void trn2x2_f64(float64x2_t r0, float64x2_t r1, double *dst,
                              size_t stride, size_t g)
{
    vst1q_f64(dst + g, vtrn1q_f64(r0, r1));
    vst1q_f64(dst + stride + g, vtrn2q_f64(r0, r1));
}

static inline void trn4x4_f32(float32x4_t r0, float32x4_t r1, float32x4_t r2,
                              float32x4_t r3, float *dst, size_t g)
{
    float32x4_t t0 = vtrn1q_f32(r0, r1);
    float32x4_t t1 = vtrn2q_f32(r0, r1);
    float32x4_t t2 = vtrn1q_f32(r2, r3);
    float32x4_t t3 = vtrn2q_f32(r2, r3);
    vst1q_f32(dst + 0u * 32u + g,
              vreinterpretq_f32_f64(
                  vtrn1q_f64(vreinterpretq_f64_f32(t0),
                             vreinterpretq_f64_f32(t2))));
    vst1q_f32(dst + 1u * 32u + g,
              vreinterpretq_f32_f64(
                  vtrn1q_f64(vreinterpretq_f64_f32(t1),
                             vreinterpretq_f64_f32(t3))));
    vst1q_f32(dst + 2u * 32u + g,
              vreinterpretq_f32_f64(
                  vtrn2q_f64(vreinterpretq_f64_f32(t0),
                             vreinterpretq_f64_f32(t2))));
    vst1q_f32(dst + 3u * 32u + g,
              vreinterpretq_f32_f64(
                  vtrn2q_f64(vreinterpretq_f64_f32(t1),
                             vreinterpretq_f64_f32(t3))));
}

static void pack_copy_block_f64(const double *src, size_t ld, size_t kc,
                                size_t width, size_t wpad, double *dst)
{
    if (width == 32u && wpad == 32u) {
        for (size_t p = 0u; p < kc; p++) {
            copy_32d(dst + p * 32u, src + p * ld);
        }
        return;
    }
    if (width == 16u && wpad == 16u) {
        for (size_t p = 0u; p < kc; p++) {
            copy_16d(dst + p * 16u, src + p * ld);
        }
        return;
    }
    for (size_t p = 0u; p < kc; p++) {
        double *d = dst + p * wpad;
        memcpy(d, src + p * ld, width * sizeof(double));
        for (size_t j = width; j < wpad; j++) {
            d[j] = 0.0;
        }
    }
}

static void pack_trans_block_f64(const double *src, size_t ld, size_t rows,
                                 size_t kc, size_t wpad, double *dst)
{
    size_t g = 0u;
    for (; g + 2u <= rows; g += 2u) {
        const double *src0 = src + g * ld;
        const double *src1 = src + (g + 1u) * ld;
        size_t q = 0u;
        for (; q + 8u <= kc; q += 8u) {
            if (q + 32u < kc) {
                __builtin_prefetch(src0 + q + 24u);
                __builtin_prefetch(src1 + q + 24u);
            }
            double *d = dst + q * wpad;
            trn2x2_f64(vld1q_f64(src0 + q + 0u), vld1q_f64(src1 + q + 0u),
                       d + 0u * wpad, wpad, g);
            trn2x2_f64(vld1q_f64(src0 + q + 2u), vld1q_f64(src1 + q + 2u),
                       d + 2u * wpad, wpad, g);
            trn2x2_f64(vld1q_f64(src0 + q + 4u), vld1q_f64(src1 + q + 4u),
                       d + 4u * wpad, wpad, g);
            trn2x2_f64(vld1q_f64(src0 + q + 6u), vld1q_f64(src1 + q + 6u),
                       d + 6u * wpad, wpad, g);
        }
        for (; q + 2u <= kc; q += 2u) {
            trn2x2_f64(vld1q_f64(src0 + q), vld1q_f64(src1 + q), dst + q * wpad,
                       wpad, g);
        }
        for (; q < kc; q++) {
            dst[q * wpad + g] = src0[q];
            dst[q * wpad + g + 1u] = src1[q];
        }
    }
    if (g < rows) {
        const double *src0 = src + g * ld;
        for (size_t q = 0u; q < kc; q++) {
            dst[q * wpad + g] = src0[q];
        }
    }
    if (rows < wpad) {
        for (size_t q = 0u; q < kc; q++) {
            double *d = dst + q * wpad;
            for (size_t r = rows; r < wpad; r++) {
                d[r] = 0.0;
            }
        }
    }
}

static void pack_copy_block_f32(const float *src, size_t ld, size_t kc,
                                size_t width, float *dst)
{
    if (width == 32u) {
        for (size_t p = 0u; p < kc; p++) {
            copy_32f(dst + p * 32u, src + p * ld);
        }
        return;
    }
    for (size_t p = 0u; p < kc; p++) {
        float *d = dst + p * 32u;
        memcpy(d, src + p * ld, width * sizeof(float));
        for (size_t j = width; j < 32u; j++) {
            d[j] = 0.0f;
        }
    }
}

static void pack_trans_block_f32(const float *src, size_t ld, size_t rows,
                                 size_t kc, float *dst)
{
    size_t g = 0u;
    for (; g + 4u <= rows; g += 4u) {
        const float *src0 = src + (g + 0u) * ld;
        const float *src1 = src + (g + 1u) * ld;
        const float *src2 = src + (g + 2u) * ld;
        const float *src3 = src + (g + 3u) * ld;
        size_t q = 0u;
        for (; q + 16u <= kc; q += 16u) {
            if (q + 64u < kc) {
                __builtin_prefetch(src0 + q + 48u);
                __builtin_prefetch(src1 + q + 48u);
                __builtin_prefetch(src2 + q + 48u);
                __builtin_prefetch(src3 + q + 48u);
            }
            trn4x4_f32(vld1q_f32(src0 + q + 0u), vld1q_f32(src1 + q + 0u),
                       vld1q_f32(src2 + q + 0u), vld1q_f32(src3 + q + 0u),
                       dst + (q + 0u) * 32u, g);
            trn4x4_f32(vld1q_f32(src0 + q + 4u), vld1q_f32(src1 + q + 4u),
                       vld1q_f32(src2 + q + 4u), vld1q_f32(src3 + q + 4u),
                       dst + (q + 4u) * 32u, g);
            trn4x4_f32(vld1q_f32(src0 + q + 8u), vld1q_f32(src1 + q + 8u),
                       vld1q_f32(src2 + q + 8u), vld1q_f32(src3 + q + 8u),
                       dst + (q + 8u) * 32u, g);
            trn4x4_f32(vld1q_f32(src0 + q + 12u), vld1q_f32(src1 + q + 12u),
                       vld1q_f32(src2 + q + 12u), vld1q_f32(src3 + q + 12u),
                       dst + (q + 12u) * 32u, g);
        }
        for (; q + 4u <= kc; q += 4u) {
            trn4x4_f32(vld1q_f32(src0 + q), vld1q_f32(src1 + q),
                       vld1q_f32(src2 + q), vld1q_f32(src3 + q),
                       dst + q * 32u, g);
        }
        for (; q < kc; q++) {
            float *d = dst + q * 32u;
            d[g + 0u] = src0[q];
            d[g + 1u] = src1[q];
            d[g + 2u] = src2[q];
            d[g + 3u] = src3[q];
        }
    }
    for (; g < rows; g++) {
        const float *sg = src + g * ld;
        for (size_t q = 0u; q < kc; q++) {
            dst[q * 32u + g] = sg[q];
        }
    }
    if (rows < 32u) {
        for (size_t q = 0u; q < kc; q++) {
            float *d = dst + q * 32u;
            for (size_t r = rows; r < 32u; r++) {
                d[r] = 0.0f;
            }
        }
    }
}

// Packs a vertical slice of 1-diagonal lower-trapezoidal V (global rows [p0..p0+kc),
// global cols [c0..c0+width)) from row-major A into dst[kc][MR64] for V^T * C.
static void pack_v_copy_f64(const double *v_src, size_t ldv, size_t p0,
                            size_t kc, size_t c0, size_t width, double *dst)
{
    if (p0 >= c0 + width) {
        pack_copy_block_f64(v_src + p0 * ldv + c0, ldv, kc, width, MR64, dst);
        return;
    }
    for (size_t p = 0u; p < kc; p++) {
        const size_t gr = p0 + p;
        const double *sr = v_src + gr * ldv + c0;
        double *d = dst + p * MR64;
        for (size_t j = 0u; j < width; j++) {
            const size_t gc = c0 + j;
            d[j] = (gr > gc) ? sr[j] : (gr == gc ? 1.0 : 0.0);
        }
        for (size_t j = width; j < MR64; j++) {
            d[j] = 0.0;
        }
    }
}

// Packs a horizontal block of 1-diagonal lower-trapezoidal V (global rows
// [r0..r0+rows), global cols [p0..p0+kc)) into dst[kc][MR64] for C -= V * W.
static void pack_v_trans_f64(const double *v_src, size_t ldv, size_t r0,
                             size_t rows, size_t p0, size_t kc, double *dst)
{
    if (r0 >= p0 + kc) {
        pack_trans_block_f64(v_src + r0 * ldv + p0, ldv, rows, kc, MR64, dst);
        return;
    }
    for (size_t q = 0u; q < kc; q++) {
        const size_t gc = p0 + q;
        double *d = dst + q * MR64;
        for (size_t g = 0u; g < rows; g++) {
            const size_t gr = r0 + g;
            d[g] = (gr > gc) ? v_src[gr * ldv + gc] : (gr == gc ? 1.0 : 0.0);
        }
        for (size_t g = rows; g < MR64; g++) {
            d[g] = 0.0;
        }
    }
}

static void pack_v_copy_f32(const float *v_src, size_t ldv, size_t p0,
                            size_t kc, size_t c0, size_t width, float *dst)
{
    if (p0 >= c0 + width) {
        pack_copy_block_f32(v_src + p0 * ldv + c0, ldv, kc, width, dst);
        return;
    }
    for (size_t p = 0u; p < kc; p++) {
        const size_t gr = p0 + p;
        const float *sr = v_src + gr * ldv + c0;
        float *d = dst + p * MR32;
        for (size_t j = 0u; j < width; j++) {
            const size_t gc = c0 + j;
            d[j] = (gr > gc) ? sr[j] : (gr == gc ? 1.0f : 0.0f);
        }
        for (size_t j = width; j < MR32; j++) {
            d[j] = 0.0f;
        }
    }
}

static void pack_v_trans_f32(const float *v_src, size_t ldv, size_t r0,
                             size_t rows, size_t p0, size_t kc, float *dst)
{
    if (r0 >= p0 + kc) {
        pack_trans_block_f32(v_src + r0 * ldv + p0, ldv, rows, kc, dst);
        return;
    }
    for (size_t q = 0u; q < kc; q++) {
        const size_t gc = p0 + q;
        float *d = dst + q * MR32;
        for (size_t g = 0u; g < rows; g++) {
            const size_t gr = r0 + g;
            d[g] = (gr > gc) ? v_src[gr * ldv + gc] : (gr == gc ? 1.0f : 0.0f);
        }
        for (size_t g = rows; g < MR32; g++) {
            d[g] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// SME2 FP64 FMOPA.D / FMOPS.D Micro-Kernels (2x4 ZA64 = 16x32)
//   mode == 0: C =  A * B (zero-init)
//   mode == 1: C += A * B (add)
//   mode == 2: C -= A * B (sub)
// ---------------------------------------------------------------------------

#define QR64_ADD_STEP(a0, a1, bm)                                              \
    do {                                                                       \
        svmopa_za64_f64_m(0, all, all, a0, svget4(bm, 0));                     \
        svmopa_za64_f64_m(1, all, all, a0, svget4(bm, 1));                     \
        svmopa_za64_f64_m(2, all, all, a0, svget4(bm, 2));                     \
        svmopa_za64_f64_m(3, all, all, a0, svget4(bm, 3));                     \
        svmopa_za64_f64_m(4, all, all, a1, svget4(bm, 0));                     \
        svmopa_za64_f64_m(5, all, all, a1, svget4(bm, 1));                     \
        svmopa_za64_f64_m(6, all, all, a1, svget4(bm, 2));                     \
        svmopa_za64_f64_m(7, all, all, a1, svget4(bm, 3));                     \
    } while (0)

#define QR64_SUB_STEP(a0, a1, bm)                                              \
    do {                                                                       \
        svmops_za64_f64_m(0, all, all, a0, svget4(bm, 0));                     \
        svmops_za64_f64_m(1, all, all, a0, svget4(bm, 1));                     \
        svmops_za64_f64_m(2, all, all, a0, svget4(bm, 2));                     \
        svmops_za64_f64_m(3, all, all, a0, svget4(bm, 3));                     \
        svmops_za64_f64_m(4, all, all, a1, svget4(bm, 0));                     \
        svmops_za64_f64_m(5, all, all, a1, svget4(bm, 1));                     \
        svmops_za64_f64_m(6, all, all, a1, svget4(bm, 2));                     \
        svmops_za64_f64_m(7, all, all, a1, svget4(bm, 3));                     \
    } while (0)

static inline __attribute__((always_inline)) void
qr_rect_f64_inner(const double *ap, const double *bp, double *c, size_t ldc,
                  uint32_t rows, size_t cols, size_t kc, int mode, int pf_next)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svbool_t c0 = svwhilelt_b64_u64(0u, cols);
    const svbool_t c1 = svwhilelt_b64_u64(T64, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2u * T64, cols);
    const svbool_t c3 = svwhilelt_b64_u64(3u * T64, cols);
    const size_t o1 = cols > T64 ? T64 : 0u;
    const size_t o2 = cols > 2u * T64 ? 2u * T64 : 0u;
    const size_t o3 = cols > 3u * T64 ? 3u * T64 : 0u;
    const uint32_t top = rows < T64 ? rows : T64;

    if (mode == 0) {
        svzero_za();
    } else {
        if (rows < MR64) {
            svzero_za();
        }
        const double *rp = c;
        for (uint32_t r = 0u; r < top; r++) {
            svld1_hor_za64(0, r, c0, rp);
            svld1_hor_za64(1, r, c1, rp + o1);
            svld1_hor_za64(2, r, c2, rp + o2);
            svld1_hor_za64(3, r, c3, rp + o3);
            if (pf_next) {
                __builtin_prefetch(rp + NR64, 1, 3);
                __builtin_prefetch(rp + NR64 + 16u, 1, 3);
            }
            rp += ldc;
        }
        for (uint32_t r = 0u; r + T64 < rows; r++) {
            svld1_hor_za64(4, r, c0, rp);
            svld1_hor_za64(5, r, c1, rp + o1);
            svld1_hor_za64(6, r, c2, rp + o2);
            svld1_hor_za64(7, r, c3, rp + o3);
            if (pf_next) {
                __builtin_prefetch(rp + NR64, 1, 3);
                __builtin_prefetch(rp + NR64 + 16u, 1, 3);
            }
            rp += ldc;
        }
    }

    const svcount_t full = svptrue_c64();
    size_t p = 0u;
    if (mode == 2) {
        if (kc >= 4u) {
            svfloat64x4_t zn0 = svld1_f64_x4(full, ap);
            svfloat64x4_t zm00 = svld1_f64_x4(full, bp);
            svfloat64x4_t zm01 = svld1_f64_x4(full, bp + NR64);
            for (; p + 6u <= kc; p += 4u) {
                const svfloat64x4_t zn1 =
                    svld1_f64_x4(full, ap + (p + 2u) * MR64);
                const svfloat64x4_t zm10 =
                    svld1_f64_x4(full, bp + (p + 2u) * NR64);
                QR64_SUB_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
                const svfloat64x4_t zm11 =
                    svld1_f64_x4(full, bp + (p + 3u) * NR64);
                QR64_SUB_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
                zn0 = svld1_f64_x4(full, ap + (p + 4u) * MR64);
                zm00 = svld1_f64_x4(full, bp + (p + 4u) * NR64);
                QR64_SUB_STEP(svget4(zn1, 0), svget4(zn1, 1), zm10);
                zm01 = svld1_f64_x4(full, bp + (p + 5u) * NR64);
                QR64_SUB_STEP(svget4(zn1, 2), svget4(zn1, 3), zm11);
            }
            QR64_SUB_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
            QR64_SUB_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
            p += 2u;
        }
        for (; p < kc; p++) {
            const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * MR64);
            const svfloat64x4_t zm = svld1_f64_x4(full, bp + p * NR64);
            QR64_SUB_STEP(svget2(zn, 0), svget2(zn, 1), zm);
        }
    } else {
        if (kc >= 4u) {
            svfloat64x4_t zn0 = svld1_f64_x4(full, ap);
            svfloat64x4_t zm00 = svld1_f64_x4(full, bp);
            svfloat64x4_t zm01 = svld1_f64_x4(full, bp + NR64);
            for (; p + 6u <= kc; p += 4u) {
                const svfloat64x4_t zn1 =
                    svld1_f64_x4(full, ap + (p + 2u) * MR64);
                const svfloat64x4_t zm10 =
                    svld1_f64_x4(full, bp + (p + 2u) * NR64);
                QR64_ADD_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
                const svfloat64x4_t zm11 =
                    svld1_f64_x4(full, bp + (p + 3u) * NR64);
                QR64_ADD_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
                zn0 = svld1_f64_x4(full, ap + (p + 4u) * MR64);
                zm00 = svld1_f64_x4(full, bp + (p + 4u) * NR64);
                QR64_ADD_STEP(svget4(zn1, 0), svget4(zn1, 1), zm10);
                zm01 = svld1_f64_x4(full, bp + (p + 5u) * NR64);
                QR64_ADD_STEP(svget4(zn1, 2), svget4(zn1, 3), zm11);
            }
            QR64_ADD_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
            QR64_ADD_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
            p += 2u;
        }
        for (; p < kc; p++) {
            const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * MR64);
            const svfloat64x4_t zm = svld1_f64_x4(full, bp + p * NR64);
            QR64_ADD_STEP(svget2(zn, 0), svget2(zn, 1), zm);
        }
    }

    double *wp = c;
    for (uint32_t r = 0u; r < top; r++) {
        svst1_hor_za64(0, r, c0, wp);
        svst1_hor_za64(1, r, c1, wp + o1);
        svst1_hor_za64(2, r, c2, wp + o2);
        svst1_hor_za64(3, r, c3, wp + o3);
        wp += ldc;
    }
    for (uint32_t r = 0u; r + T64 < rows; r++) {
        svst1_hor_za64(4, r, c0, wp);
        svst1_hor_za64(5, r, c1, wp + o1);
        svst1_hor_za64(6, r, c2, wp + o2);
        svst1_hor_za64(7, r, c3, wp + o3);
        wp += ldc;
    }
}

__arm_locally_streaming __arm_new("za")
static void qr_gemm_strip_f64(const double *ap_base, const double *bp_strip,
                              double *c_base, size_t ldc, size_t r_start,
                              size_t r_end, size_t c_cols, size_t kc, int mode)
{
    for (size_t i = r_start; i < r_end; i += MR64) {
        const uint32_t rows = (uint32_t)(r_end - i < MR64 ? r_end - i : MR64);
        const double *ap = ap_base + (i / MR64) * kc * MR64;
        double *cr = c_base + i * ldc;
        for (size_t j = 0u; j < c_cols; j += NR64) {
            qr_rect_f64_inner(ap, bp_strip + j * kc, cr + j, ldc, rows,
                              c_cols - j, kc, mode, j + NR64 < c_cols);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void qr_gemm_dyn_f64(const double *ap_base, const double *bp_base,
                            double *c_base, size_t ldc, size_t m, size_t nc,
                            size_t kc, size_t strip_cols, size_t row_chunk,
                            size_t n_rchunks, size_t total_tasks, int mode,
                            _Atomic size_t *next_task)
{
    for (;;) {
        const size_t t =
            atomic_fetch_add_explicit(next_task, 1u, memory_order_relaxed);
        if (t >= total_tasks) {
            break;
        }
        const size_t s = t / n_rchunks;
        const size_t rc = t % n_rchunks;
        const size_t j0 = s * strip_cols;
        const size_t sc = nc - j0 < strip_cols ? nc - j0 : strip_cols;
        const size_t r0 = rc * row_chunk * MR64;
        size_t r1 = r0 + row_chunk * MR64;
        if (r1 > m) {
            r1 = m;
        }
        const double *bp_strip = bp_base + j0 * kc;
        for (size_t i = r0; i < r1; i += MR64) {
            const uint32_t rows = (uint32_t)(r1 - i < MR64 ? r1 - i : MR64);
            const double *ap = ap_base + (i / MR64) * kc * MR64;
            double *cr = c_base + i * ldc + j0;
            for (size_t j = 0u; j < sc; j += NR64) {
                qr_rect_f64_inner(ap, bp_strip + j * kc, cr + j, ldc, rows,
                                  sc - j, kc, mode, j + NR64 < sc);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SME2 FP32 FMOPA / FMOPS Micro-Kernels (2x2 ZA32 = 32x32)
// ---------------------------------------------------------------------------

#define QR32_ADD_STEP(a0, a1, b0, b1)                                          \
    do {                                                                       \
        svmopa_za32_f32_m(0, all, all, a0, b0);                                \
        svmopa_za32_f32_m(1, all, all, a0, b1);                                \
        svmopa_za32_f32_m(2, all, all, a1, b0);                                \
        svmopa_za32_f32_m(3, all, all, a1, b1);                                \
    } while (0)

#define QR32_ADD_PAIR(zn, zm)                                                  \
    do {                                                                       \
        QR32_ADD_STEP(svget4(zn, 0), svget4(zn, 1), svget4(zm, 0),             \
                      svget4(zm, 1));                                          \
        QR32_ADD_STEP(svget4(zn, 2), svget4(zn, 3), svget4(zm, 2),             \
                      svget4(zm, 3));                                          \
    } while (0)

#define QR32_SUB_STEP(a0, a1, b0, b1)                                          \
    do {                                                                       \
        svmops_za32_f32_m(0, all, all, a0, b0);                                \
        svmops_za32_f32_m(1, all, all, a0, b1);                                \
        svmops_za32_f32_m(2, all, all, a1, b0);                                \
        svmops_za32_f32_m(3, all, all, a1, b1);                                \
    } while (0)

#define QR32_SUB_PAIR(zn, zm)                                                  \
    do {                                                                       \
        QR32_SUB_STEP(svget4(zn, 0), svget4(zn, 1), svget4(zm, 0),             \
                      svget4(zm, 1));                                          \
        QR32_SUB_STEP(svget4(zn, 2), svget4(zn, 3), svget4(zm, 2),             \
                      svget4(zm, 3));                                          \
    } while (0)

static inline __attribute__((always_inline)) void
qr_sq_f32_inner(const float *ap, const float *bp, float *c, size_t ldc,
                uint32_t rows, size_t cols, size_t kc, int mode, int pf_next)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svbool_t left = svwhilelt_b32_u64(0u, cols);
    const svbool_t right = svwhilelt_b32_u64(T32, cols);
    const size_t o1 = cols > T32 ? T32 : 0u;
    const uint32_t top = rows < T32 ? rows : T32;

    if (mode == 0) {
        svzero_za();
    } else {
        if (rows < MR32) {
            svzero_za();
        }
        const float *rp = c;
        for (uint32_t r = 0u; r < top; r++) {
            svld1_hor_za32(0, r, left, rp);
            svld1_hor_za32(1, r, right, rp + o1);
            if (pf_next) {
                __builtin_prefetch(rp + NR32, 1, 3);
            }
            rp += ldc;
        }
        for (uint32_t r = 0u; r + T32 < rows; r++) {
            svld1_hor_za32(2, r, left, rp);
            svld1_hor_za32(3, r, right, rp + o1);
            if (pf_next) {
                __builtin_prefetch(rp + NR32, 1, 3);
            }
            rp += ldc;
        }
    }

    const svcount_t full = svptrue_c32();
    size_t p = 0u;
    if (mode == 2) {
        if (kc >= 4u) {
            svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
            svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
            for (; p + 6u <= kc; p += 4u) {
                const svfloat32x4_t zn1 =
                    svld1_f32_x4(full, ap + (p + 2u) * MR32);
                const svfloat32x4_t zm1 =
                    svld1_f32_x4(full, bp + (p + 2u) * NR32);
                QR32_SUB_PAIR(zn0, zm0);
                zn0 = svld1_f32_x4(full, ap + (p + 4u) * MR32);
                zm0 = svld1_f32_x4(full, bp + (p + 4u) * NR32);
                QR32_SUB_PAIR(zn1, zm1);
            }
            QR32_SUB_PAIR(zn0, zm0);
            p += 2u;
        }
        for (; p < kc; p++) {
            const svfloat32x2_t zn = svld1_f32_x2(full, ap + p * MR32);
            const svfloat32x2_t zm = svld1_f32_x2(full, bp + p * NR32);
            QR32_SUB_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
                          svget2(zm, 1));
        }
    } else {
        if (kc >= 4u) {
            svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
            svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
            for (; p + 6u <= kc; p += 4u) {
                const svfloat32x4_t zn1 =
                    svld1_f32_x4(full, ap + (p + 2u) * MR32);
                const svfloat32x4_t zm1 =
                    svld1_f32_x4(full, bp + (p + 2u) * NR32);
                QR32_ADD_PAIR(zn0, zm0);
                zn0 = svld1_f32_x4(full, ap + (p + 4u) * MR32);
                zm0 = svld1_f32_x4(full, bp + (p + 4u) * NR32);
                QR32_ADD_PAIR(zn1, zm1);
            }
            QR32_ADD_PAIR(zn0, zm0);
            p += 2u;
        }
        for (; p < kc; p++) {
            const svfloat32x2_t zn = svld1_f32_x2(full, ap + p * MR32);
            const svfloat32x2_t zm = svld1_f32_x2(full, bp + p * NR32);
            QR32_ADD_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
                          svget2(zm, 1));
        }
    }

    float *wp = c;
    for (uint32_t r = 0u; r < top; r++) {
        svst1_hor_za32(0, r, left, wp);
        svst1_hor_za32(1, r, right, wp + o1);
        wp += ldc;
    }
    for (uint32_t r = 0u; r + T32 < rows; r++) {
        svst1_hor_za32(2, r, left, wp);
        svst1_hor_za32(3, r, right, wp + o1);
        wp += ldc;
    }
}

__arm_locally_streaming __arm_new("za")
static void qr_gemm_strip_f32(const float *ap_base, const float *bp_strip,
                              float *c_base, size_t ldc, size_t r_start,
                              size_t r_end, size_t c_cols, size_t kc, int mode)
{
    for (size_t i = r_start; i < r_end; i += MR32) {
        const uint32_t rows = (uint32_t)(r_end - i < MR32 ? r_end - i : MR32);
        const float *ap = ap_base + (i / MR32) * kc * MR32;
        float *cr = c_base + i * ldc;
        for (size_t j = 0u; j < c_cols; j += NR32) {
            qr_sq_f32_inner(ap, bp_strip + j * kc, cr + j, ldc, rows,
                            c_cols - j, kc, mode, j + NR32 < c_cols);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void qr_gemm_dyn_f32(const float *ap_base, const float *bp_base,
                            float *c_base, size_t ldc, size_t m, size_t nc,
                            size_t kc, size_t strip_cols, size_t row_chunk,
                            size_t n_rchunks, size_t total_tasks, int mode,
                            _Atomic size_t *next_task)
{
    for (;;) {
        const size_t t =
            atomic_fetch_add_explicit(next_task, 1u, memory_order_relaxed);
        if (t >= total_tasks) {
            break;
        }
        const size_t s = t / n_rchunks;
        const size_t rc = t % n_rchunks;
        const size_t j0 = s * strip_cols;
        const size_t sc = nc - j0 < strip_cols ? nc - j0 : strip_cols;
        const size_t r0 = rc * row_chunk * MR32;
        size_t r1 = r0 + row_chunk * MR32;
        if (r1 > m) {
            r1 = m;
        }
        const float *bp_strip = bp_base + j0 * kc;
        for (size_t i = r0; i < r1; i += MR32) {
            const uint32_t rows = (uint32_t)(r1 - i < MR32 ? r1 - i : MR32);
            const float *ap = ap_base + (i / MR32) * kc * MR32;
            float *cr = c_base + i * ldc + j0;
            for (size_t j = 0u; j < sc; j += NR32) {
                qr_sq_f32_inner(ap, bp_strip + j * kc, cr + j, ldc, rows,
                                sc - j, kc, mode, j + NR32 < sc);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-Threaded Strided SME2 GEMM (General & 1-Diagonal Lower-Trapezoidal V)
//   v_mode == 0: normal A
//   v_mode == 1: A is 1-diagonal lower-trapezoidal V (row-major k x m, ta == 1)
//   v_mode == 2: A is 1-diagonal lower-trapezoidal V (row-major m x k, ta == 0)
//   mode   == 0: C =  opA(A) * opB(B)
//   mode   == 1: C += opA(A) * opB(B)
//   mode   == 2: C -= opA(A) * opB(B)
// ---------------------------------------------------------------------------

static void qr_gemm_fallback_f64(size_t m, size_t n, size_t k, const double *a,
                                 size_t lda, int ta, int v_mode,
                                 const double *b, size_t ldb, int tb, double *c,
                                 size_t ldc, int mode)
{
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            double s = 0.0;
            for (size_t p = 0u; p < k; p++) {
                double av;
                if (v_mode == 1) {
                    av = (p > i) ? a[p * lda + i] : (p == i ? 1.0 : 0.0);
                } else if (v_mode == 2) {
                    av = (i > p) ? a[i * lda + p] : (i == p ? 1.0 : 0.0);
                } else {
                    av = ta ? a[p * lda + i] : a[i * lda + p];
                }
                const double bv = tb ? b[j * ldb + p] : b[p * ldb + j];
                s += av * bv;
            }
            if (mode == 0) {
                c[i * ldc + j] = s;
            } else if (mode == 1) {
                c[i * ldc + j] += s;
            } else {
                c[i * ldc + j] -= s;
            }
        }
    }
}

static void qr_gemm_fallback_f32(size_t m, size_t n, size_t k, const float *a,
                                 size_t lda, int ta, int v_mode, const float *b,
                                 size_t ldb, int tb, float *c, size_t ldc,
                                 int mode)
{
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            float s = 0.0f;
            for (size_t p = 0u; p < k; p++) {
                float av;
                if (v_mode == 1) {
                    av = (p > i) ? a[p * lda + i] : (p == i ? 1.0f : 0.0f);
                } else if (v_mode == 2) {
                    av = (i > p) ? a[i * lda + p] : (i == p ? 1.0f : 0.0f);
                } else {
                    av = ta ? a[p * lda + i] : a[i * lda + p];
                }
                const float bv = tb ? b[j * ldb + p] : b[p * ldb + j];
                s += av * bv;
            }
            if (mode == 0) {
                c[i * ldc + j] = s;
            } else if (mode == 1) {
                c[i * ldc + j] += s;
            } else {
                c[i * ldc + j] -= s;
            }
        }
    }
}

typedef struct {
    const double *a, *b;
    size_t lda, ldb;
    int ta, tb, v_mode;
    size_t m, n, p0, kc, j0, nc;
    size_t ba, bb;
    double *ap, *bp;
    uint32_t parts;
} qr_pack_f64_ctx;

static void qr_pack_f64_worker(void *vctx, uint32_t idx)
{
    qr_pack_f64_ctx *ctx = (qr_pack_f64_ctx *)vctx;
    const size_t tot = ctx->ba + ctx->bb;
    const size_t beg = (tot * idx) / ctx->parts;
    const size_t end = (tot * (idx + 1u)) / ctx->parts;
    for (size_t t = beg; t < end; t++) {
        if (t < ctx->ba) {
            const size_t i = t * MR64;
            const size_t rows = ctx->m - i < MR64 ? ctx->m - i : MR64;
            double *dst = ctx->ap + t * ctx->kc * MR64;
            if (ctx->v_mode == 1) {
                pack_v_copy_f64(ctx->a, ctx->lda, ctx->p0, ctx->kc, i, rows,
                                dst);
            } else if (ctx->v_mode == 2) {
                pack_v_trans_f64(ctx->a, ctx->lda, i, rows, ctx->p0, ctx->kc,
                                 dst);
            } else if (!ctx->ta) {
                pack_trans_block_f64(ctx->a + i * ctx->lda + ctx->p0, ctx->lda,
                                     rows, ctx->kc, MR64, dst);
            } else {
                pack_copy_block_f64(ctx->a + ctx->p0 * ctx->lda + i, ctx->lda,
                                    ctx->kc, rows, MR64, dst);
            }
        } else {
            const size_t bj = t - ctx->ba;
            const size_t j = ctx->j0 + bj * NR64;
            const size_t cols =
                (ctx->j0 + ctx->nc) - j < NR64 ? (ctx->j0 + ctx->nc) - j : NR64;
            double *dst = ctx->bp + bj * ctx->kc * NR64;
            if (!ctx->tb) {
                pack_copy_block_f64(ctx->b + ctx->p0 * ctx->ldb + j, ctx->ldb,
                                    ctx->kc, cols, NR64, dst);
            } else {
                pack_trans_block_f64(ctx->b + j * ctx->ldb + ctx->p0, ctx->ldb,
                                     cols, ctx->kc, NR64, dst);
            }
        }
    }
}

typedef struct {
    const double *ap, *bp;
    double *c;
    size_t ldc, m, nc, kc;
    size_t strip_cols, row_chunk, n_rchunks, total_tasks;
    int mode;
    uint32_t parts;
    _Atomic size_t next_task;
} qr_exec_f64_ctx;

static void qr_exec_f64_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    qr_exec_f64_ctx *ctx = (qr_exec_f64_ctx *)vctx;
    if (ctx->parts == 1u) {
        for (size_t j = 0u; j < ctx->nc; j += NC64_STRIP) {
            const size_t sc =
                ctx->nc - j < NC64_STRIP ? ctx->nc - j : NC64_STRIP;
            qr_gemm_strip_f64(ctx->ap, ctx->bp + j * ctx->kc, ctx->c + j,
                              ctx->ldc, 0u, ctx->m, sc, ctx->kc, ctx->mode);
        }
        return;
    }
    qr_gemm_dyn_f64(ctx->ap, ctx->bp, ctx->c, ctx->ldc, ctx->m, ctx->nc,
                    ctx->kc, ctx->strip_cols, ctx->row_chunk, ctx->n_rchunks,
                    ctx->total_tasks, ctx->mode, &ctx->next_task);
}

static bm_status qr_gemm_f64(size_t m, size_t n, size_t k, const double *a,
                             size_t lda, int ta, int v_mode, const double *b,
                             size_t ldb, int tb, double *c, size_t ldc,
                             int mode, uint32_t threads, void *scratch,
                             size_t scratch_bytes)
{
    if (m == 0u || n == 0u) {
        return BM_OK;
    }
    if (k == 0u) {
        if (mode == 0) {
            for (size_t i = 0u; i < m; i++) {
                memset(c + i * ldc, 0, n * sizeof(double));
            }
        }
        return BM_OK;
    }
    if (!bm_sme_f64_present()) {
        qr_gemm_fallback_f64(m, n, k, a, lda, ta, v_mode, b, ldb, tb, c, ldc,
                             mode);
        return BM_OK;
    }

    const size_t kc_step = k < KC64_MAX ? k : KC64_MAX;
    const size_t m_pad = round_up_sz(m, MR64);
    size_t nc_step = (2097152u / kc_step) & ~(size_t)(NR64 - 1u);
    if (nc_step < NR64) {
        nc_step = NR64;
    }
    if (nc_step > round_up_sz(n, NR64)) {
        nc_step = round_up_sz(n, NR64);
    }
    const size_t need_bytes =
        (m_pad * kc_step + nc_step * kc_step) * sizeof(double);
    void *owned = NULL;
    size_t owned_bytes = 0u;
    void *buf = scratch;
    if (buf == NULL || scratch_bytes < need_bytes) {
        owned = qr_scratch_acquire(need_bytes, &owned_bytes);
        if (owned == NULL) {
            return BM_ERR_MEMORY;
        }
        buf = owned;
    }
    double *ap = (double *)buf;
    double *bp = ap + m_pad * kc_step;

    const double flops = 2.0 * (double)m * (double)n * (double)k;
    const uint32_t want_eng =
        (flops >= 2.0e7) ? sme_span_threads(threads) : clamp_threads(threads, 2u);
    const uint32_t base_eng =
        (threads == 1u || flops < 1.5e6 || (m <= MR64 && n <= NR64))
            ? 1u
            : want_eng;
    const uint32_t pack_max =
        threads == 1u ? 1u : clamp_threads(threads, perf_core_count());

    for (size_t p0 = 0u; p0 < k; p0 += kc_step) {
        const size_t kc = k - p0 < kc_step ? k - p0 : kc_step;
        const int cur_mode = (p0 == 0u) ? mode : (mode == 2 ? 2 : 1);
        const size_t ba = m_pad / MR64;
        for (size_t j0 = 0u; j0 < n; j0 += nc_step) {
            const size_t nc = n - j0 < nc_step ? n - j0 : nc_step;
            const size_t bb = round_up_sz(nc, NR64) / NR64;
            const size_t cur_ba = (j0 == 0u) ? ba : 0u;
            const size_t tot_pack = cur_ba + bb;
            const size_t pack_bytes =
                (cur_ba * MR64 + bb * NR64) * kc * sizeof(double);
            uint32_t p_parts = 1u;
            if (pack_max > 1u && pack_bytes >= (256u << 10) && tot_pack >= 4u) {
                p_parts = tot_pack < pack_max ? (uint32_t)tot_pack : pack_max;
            }
            qr_pack_f64_ctx pctx = {
                .a = a,
                .b = b,
                .lda = lda,
                .ldb = ldb,
                .ta = ta,
                .tb = tb,
                .v_mode = v_mode,
                .m = m,
                .n = n,
                .p0 = p0,
                .kc = kc,
                .j0 = j0,
                .nc = nc,
                .ba = cur_ba,
                .bb = bb,
                .ap = ap,
                .bp = bp,
                .parts = p_parts,
            };
            if (p_parts == 1u) {
                qr_pack_f64_worker(&pctx, 0u);
            } else {
                bm_sme_pool_run(qr_pack_f64_worker, &pctx, p_parts);
            }

            const size_t strip_cols =
                (ba < base_eng) ? (2u * NR64) : (size_t)NC64_STRIP;
            const size_t row_chunk =
                (ba >= 32u) ? 4u : ((ba >= 12u) ? 2u : 1u);
            const size_t n_rchunks = (ba + row_chunk - 1u) / row_chunk;
            const size_t n_strips = (nc + strip_cols - 1u) / strip_cols;
            const size_t total_tasks = n_strips * n_rchunks;
            uint32_t eng_parts = base_eng;
            if (eng_parts > total_tasks) {
                eng_parts = (uint32_t)total_tasks;
            }
            qr_exec_f64_ctx ectx = {
                .ap = ap,
                .bp = bp,
                .c = c + j0,
                .ldc = ldc,
                .m = m,
                .nc = nc,
                .kc = kc,
                .strip_cols = strip_cols,
                .row_chunk = row_chunk,
                .n_rchunks = n_rchunks,
                .total_tasks = total_tasks,
                .mode = cur_mode,
                .parts = eng_parts,
            };
            atomic_init(&ectx.next_task, 0u);
            if (eng_parts == 1u) {
                qr_exec_f64_worker(&ectx, 0u);
            } else {
                bm_sme_pool_run(qr_exec_f64_worker, &ectx, eng_parts);
            }
        }
    }

    if (owned != NULL) {
        qr_scratch_release(owned, owned_bytes);
    }
    return BM_OK;
}

typedef struct {
    const float *a, *b;
    size_t lda, ldb;
    int ta, tb, v_mode;
    size_t m, n, p0, kc, j0, nc;
    size_t ba, bb;
    float *ap, *bp;
    uint32_t parts;
} qr_pack_f32_ctx;

static void qr_pack_f32_worker(void *vctx, uint32_t idx)
{
    qr_pack_f32_ctx *ctx = (qr_pack_f32_ctx *)vctx;
    const size_t tot = ctx->ba + ctx->bb;
    const size_t beg = (tot * idx) / ctx->parts;
    const size_t end = (tot * (idx + 1u)) / ctx->parts;
    for (size_t t = beg; t < end; t++) {
        if (t < ctx->ba) {
            const size_t i = t * MR32;
            const size_t rows = ctx->m - i < MR32 ? ctx->m - i : MR32;
            float *dst = ctx->ap + t * ctx->kc * MR32;
            if (ctx->v_mode == 1) {
                pack_v_copy_f32(ctx->a, ctx->lda, ctx->p0, ctx->kc, i, rows,
                                dst);
            } else if (ctx->v_mode == 2) {
                pack_v_trans_f32(ctx->a, ctx->lda, i, rows, ctx->p0, ctx->kc,
                                 dst);
            } else if (!ctx->ta) {
                pack_trans_block_f32(ctx->a + i * ctx->lda + ctx->p0, ctx->lda,
                                     rows, ctx->kc, dst);
            } else {
                pack_copy_block_f32(ctx->a + ctx->p0 * ctx->lda + i, ctx->lda,
                                    ctx->kc, rows, dst);
            }
        } else {
            const size_t bj = t - ctx->ba;
            const size_t j = ctx->j0 + bj * NR32;
            const size_t cols =
                (ctx->j0 + ctx->nc) - j < NR32 ? (ctx->j0 + ctx->nc) - j : NR32;
            float *dst = ctx->bp + bj * ctx->kc * NR32;
            if (!ctx->tb) {
                pack_copy_block_f32(ctx->b + ctx->p0 * ctx->ldb + j, ctx->ldb,
                                    ctx->kc, cols, dst);
            } else {
                pack_trans_block_f32(ctx->b + j * ctx->ldb + ctx->p0, ctx->ldb,
                                     cols, ctx->kc, dst);
            }
        }
    }
}

typedef struct {
    const float *ap, *bp;
    float *c;
    size_t ldc, m, nc, kc;
    size_t strip_cols, row_chunk, n_rchunks, total_tasks;
    int mode;
    uint32_t parts;
    _Atomic size_t next_task;
} qr_exec_f32_ctx;

static void qr_exec_f32_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    qr_exec_f32_ctx *ctx = (qr_exec_f32_ctx *)vctx;
    if (ctx->parts == 1u) {
        for (size_t j = 0u; j < ctx->nc; j += NC32_STRIP) {
            const size_t sc =
                ctx->nc - j < NC32_STRIP ? ctx->nc - j : NC32_STRIP;
            qr_gemm_strip_f32(ctx->ap, ctx->bp + j * ctx->kc, ctx->c + j,
                              ctx->ldc, 0u, ctx->m, sc, ctx->kc, ctx->mode);
        }
        return;
    }
    qr_gemm_dyn_f32(ctx->ap, ctx->bp, ctx->c, ctx->ldc, ctx->m, ctx->nc,
                    ctx->kc, ctx->strip_cols, ctx->row_chunk, ctx->n_rchunks,
                    ctx->total_tasks, ctx->mode, &ctx->next_task);
}

static bm_status qr_gemm_f32(size_t m, size_t n, size_t k, const float *a,
                             size_t lda, int ta, int v_mode, const float *b,
                             size_t ldb, int tb, float *c, size_t ldc, int mode,
                             uint32_t threads, void *scratch,
                             size_t scratch_bytes)
{
    if (m == 0u || n == 0u) {
        return BM_OK;
    }
    if (k == 0u) {
        if (mode == 0) {
            for (size_t i = 0u; i < m; i++) {
                memset(c + i * ldc, 0, n * sizeof(float));
            }
        }
        return BM_OK;
    }
    if (!bm_sme_present()) {
        qr_gemm_fallback_f32(m, n, k, a, lda, ta, v_mode, b, ldb, tb, c, ldc,
                             mode);
        return BM_OK;
    }

    const size_t kc_step = k < KC32_MAX ? k : KC32_MAX;
    const size_t m_pad = round_up_sz(m, MR32);
    size_t nc_step = (4194304u / kc_step) & ~(size_t)(NR32 - 1u);
    if (nc_step < NR32) {
        nc_step = NR32;
    }
    if (nc_step > round_up_sz(n, NR32)) {
        nc_step = round_up_sz(n, NR32);
    }
    const size_t need_bytes =
        (m_pad * kc_step + nc_step * kc_step) * sizeof(float);
    void *owned = NULL;
    size_t owned_bytes = 0u;
    void *buf = scratch;
    if (buf == NULL || scratch_bytes < need_bytes) {
        owned = qr_scratch_acquire(need_bytes, &owned_bytes);
        if (owned == NULL) {
            return BM_ERR_MEMORY;
        }
        buf = owned;
    }
    float *ap = (float *)buf;
    float *bp = ap + m_pad * kc_step;

    const double flops = 2.0 * (double)m * (double)n * (double)k;
    const uint32_t want_eng =
        (flops >= 2.0e7) ? sme_span_threads(threads) : clamp_threads(threads, 2u);
    const uint32_t base_eng =
        (threads == 1u || flops < 6.0e6 || (m <= MR32 && n <= NR32))
            ? 1u
            : want_eng;
    const uint32_t pack_max =
        threads == 1u ? 1u : clamp_threads(threads, perf_core_count());

    for (size_t p0 = 0u; p0 < k; p0 += kc_step) {
        const size_t kc = k - p0 < kc_step ? k - p0 : kc_step;
        const int cur_mode = (p0 == 0u) ? mode : (mode == 2 ? 2 : 1);
        const size_t ba = m_pad / MR32;
        for (size_t j0 = 0u; j0 < n; j0 += nc_step) {
            const size_t nc = n - j0 < nc_step ? n - j0 : nc_step;
            const size_t bb = round_up_sz(nc, NR32) / NR32;
            const size_t cur_ba = (j0 == 0u) ? ba : 0u;
            const size_t tot_pack = cur_ba + bb;
            const size_t pack_bytes =
                (cur_ba * MR32 + bb * NR32) * kc * sizeof(float);
            uint32_t p_parts = 1u;
            if (pack_max > 1u && pack_bytes >= (256u << 10) && tot_pack >= 4u) {
                p_parts = tot_pack < pack_max ? (uint32_t)tot_pack : pack_max;
            }
            qr_pack_f32_ctx pctx = {
                .a = a,
                .b = b,
                .lda = lda,
                .ldb = ldb,
                .ta = ta,
                .tb = tb,
                .v_mode = v_mode,
                .m = m,
                .n = n,
                .p0 = p0,
                .kc = kc,
                .j0 = j0,
                .nc = nc,
                .ba = cur_ba,
                .bb = bb,
                .ap = ap,
                .bp = bp,
                .parts = p_parts,
            };
            if (p_parts == 1u) {
                qr_pack_f32_worker(&pctx, 0u);
            } else {
                bm_sme_pool_run(qr_pack_f32_worker, &pctx, p_parts);
            }

            const size_t strip_cols =
                (ba < base_eng) ? (2u * NR32) : (size_t)NC32_STRIP;
            const size_t row_chunk =
                (ba >= 32u) ? 4u : ((ba >= 12u) ? 2u : 1u);
            const size_t n_rchunks = (ba + row_chunk - 1u) / row_chunk;
            const size_t n_strips = (nc + strip_cols - 1u) / strip_cols;
            const size_t total_tasks = n_strips * n_rchunks;
            uint32_t eng_parts = base_eng;
            if (eng_parts > total_tasks) {
                eng_parts = (uint32_t)total_tasks;
            }
            qr_exec_f32_ctx ectx = {
                .ap = ap,
                .bp = bp,
                .c = c + j0,
                .ldc = ldc,
                .m = m,
                .nc = nc,
                .kc = kc,
                .strip_cols = strip_cols,
                .row_chunk = row_chunk,
                .n_rchunks = n_rchunks,
                .total_tasks = total_tasks,
                .mode = cur_mode,
                .parts = eng_parts,
            };
            atomic_init(&ectx.next_task, 0u);
            if (eng_parts == 1u) {
                qr_exec_f32_worker(&ectx, 0u);
            } else {
                bm_sme_pool_run(qr_exec_f32_worker, &ectx, eng_parts);
            }
        }
    }

    if (owned != NULL) {
        qr_scratch_release(owned, owned_bytes);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Householder Reflector Generation (Overflow/Underflow-Safe NEON larfg)
// ---------------------------------------------------------------------------

static double neon_dot_f64(const double *x, const double *y, size_t n)
{
    float64x2_t s0 = vdupq_n_f64(0.0);
    float64x2_t s1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0);
    float64x2_t s3 = vdupq_n_f64(0.0);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        s0 = vfmaq_f64(s0, vld1q_f64(x + i + 0u), vld1q_f64(y + i + 0u));
        s1 = vfmaq_f64(s1, vld1q_f64(x + i + 2u), vld1q_f64(y + i + 2u));
        s2 = vfmaq_f64(s2, vld1q_f64(x + i + 4u), vld1q_f64(y + i + 4u));
        s3 = vfmaq_f64(s3, vld1q_f64(x + i + 6u), vld1q_f64(y + i + 6u));
    }
    s0 = vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3));
    double sum = vaddvq_f64(s0);
    for (; i < n; i++) {
        sum += x[i] * y[i];
    }
    return sum;
}

static float neon_dot_f32(const float *x, const float *y, size_t n)
{
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        s0 = vfmaq_f32(s0, vld1q_f32(x + i + 0u), vld1q_f32(y + i + 0u));
        s1 = vfmaq_f32(s1, vld1q_f32(x + i + 4u), vld1q_f32(y + i + 4u));
        s2 = vfmaq_f32(s2, vld1q_f32(x + i + 8u), vld1q_f32(y + i + 8u));
        s3 = vfmaq_f32(s3, vld1q_f32(x + i + 12u), vld1q_f32(y + i + 12u));
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    float sum = vaddvq_f32(s0);
    for (; i < n; i++) {
        sum += x[i] * y[i];
    }
    return sum;
}

static void neon_scal_f64(double *x, size_t n, double a)
{
    const float64x2_t va = vdupq_n_f64(a);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        vst1q_f64(x + i + 0u, vmulq_f64(vld1q_f64(x + i + 0u), va));
        vst1q_f64(x + i + 2u, vmulq_f64(vld1q_f64(x + i + 2u), va));
        vst1q_f64(x + i + 4u, vmulq_f64(vld1q_f64(x + i + 4u), va));
        vst1q_f64(x + i + 6u, vmulq_f64(vld1q_f64(x + i + 6u), va));
    }
    for (; i + 2u <= n; i += 2u) {
        vst1q_f64(x + i, vmulq_f64(vld1q_f64(x + i), va));
    }
    for (; i < n; i++) {
        x[i] *= a;
    }
}

static void neon_scal_f32(float *x, size_t n, float a)
{
    const float32x4_t va = vdupq_n_f32(a);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(x + i + 0u, vmulq_f32(vld1q_f32(x + i + 0u), va));
        vst1q_f32(x + i + 4u, vmulq_f32(vld1q_f32(x + i + 4u), va));
        vst1q_f32(x + i + 8u, vmulq_f32(vld1q_f32(x + i + 8u), va));
        vst1q_f32(x + i + 12u, vmulq_f32(vld1q_f32(x + i + 12u), va));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), va));
    }
    for (; i < n; i++) {
        x[i] *= a;
    }
}

static void neon_axpy_f64(double *y, const double *x, size_t n, double a)
{
    const float64x2_t va = vdupq_n_f64(a);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        vst1q_f64(y + i + 0u,
                  vfmaq_f64(vld1q_f64(y + i + 0u), vld1q_f64(x + i + 0u), va));
        vst1q_f64(y + i + 2u,
                  vfmaq_f64(vld1q_f64(y + i + 2u), vld1q_f64(x + i + 2u), va));
        vst1q_f64(y + i + 4u,
                  vfmaq_f64(vld1q_f64(y + i + 4u), vld1q_f64(x + i + 4u), va));
        vst1q_f64(y + i + 6u,
                  vfmaq_f64(vld1q_f64(y + i + 6u), vld1q_f64(x + i + 6u), va));
    }
    for (; i + 2u <= n; i += 2u) {
        vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), vld1q_f64(x + i), va));
    }
    for (; i < n; i++) {
        y[i] += a * x[i];
    }
}

static void neon_axpy_f32(float *y, const float *x, size_t n, float a)
{
    const float32x4_t va = vdupq_n_f32(a);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(y + i + 0u,
                  vfmaq_f32(vld1q_f32(y + i + 0u), vld1q_f32(x + i + 0u), va));
        vst1q_f32(y + i + 4u,
                  vfmaq_f32(vld1q_f32(y + i + 4u), vld1q_f32(x + i + 4u), va));
        vst1q_f32(y + i + 8u,
                  vfmaq_f32(vld1q_f32(y + i + 8u), vld1q_f32(x + i + 8u), va));
        vst1q_f32(y + i + 12u,
                  vfmaq_f32(vld1q_f32(y + i + 12u), vld1q_f32(x + i + 12u), va));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vld1q_f32(x + i), va));
    }
    for (; i < n; i++) {
        y[i] += a * x[i];
    }
}

static double safe_nrm2_f64(const double *x, size_t n)
{
    if (n == 0u) {
        return 0.0;
    }
    double ss = neon_dot_f64(x, x, n);
    if (ss == 0.0) {
        return 0.0;
    }
    if (isfinite(ss) && ss >= 1e-290 && ss <= 1e290) {
        return sqrt(ss);
    }
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = fabs(x[i]);
        if (v > mx) {
            mx = v;
        }
    }
    if (mx == 0.0 || !isfinite(mx)) {
        return mx;
    }
    double inv = 1.0 / mx;
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double t = x[i] * inv;
        s += t * t;
    }
    return mx * sqrt(s);
}

static float safe_nrm2_f32(const float *x, size_t n)
{
    if (n == 0u) {
        return 0.0f;
    }
    float ss = neon_dot_f32(x, x, n);
    if (ss == 0.0f) {
        return 0.0f;
    }
    if (isfinite(ss) && ss >= 1e-34f && ss <= 1e34f) {
        return sqrtf(ss);
    }
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = fabs((double)x[i]);
        if (v > mx) {
            mx = v;
        }
    }
    if (mx == 0.0 || !isfinite(mx)) {
        return (float)mx;
    }
    double inv = 1.0 / mx;
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double t = (double)x[i] * inv;
        s += t * t;
    }
    return (float)(mx * sqrt(s));
}

// Generates an elementary Householder reflector H = I - tau * v * v^T on a
// contiguous column [alpha, x_tail[0..tail_len-1]], storing beta into *alpha
// and v[1..tail_len] into x_tail.
static void larfg_f64(size_t tail_len, double *alpha_ptr, double *x_tail,
                      double *tau_out)
{
    if (tail_len == 0u) {
        *tau_out = 0.0;
        return;
    }
    double xnorm = safe_nrm2_f64(x_tail, tail_len);
    if (xnorm == 0.0) {
        *tau_out = 0.0;
        return;
    }
    double alpha = *alpha_ptr;
    double beta = -copysign(hypot(alpha, xnorm), alpha);
    const double safmin = DBL_MIN / DBL_EPSILON;
    int knt = 0;
    if (fabs(beta) < safmin) {
        const double rsafmn = 1.0 / safmin;
        do {
            knt++;
            neon_scal_f64(x_tail, tail_len, rsafmn);
            beta *= rsafmn;
            alpha *= rsafmn;
        } while (fabs(beta) < safmin && knt < 20);
        xnorm = safe_nrm2_f64(x_tail, tail_len);
        beta = -copysign(hypot(alpha, xnorm), alpha);
    }
    *tau_out = (beta - alpha) / beta;
    neon_scal_f64(x_tail, tail_len, 1.0 / (alpha - beta));
    for (int i = 0; i < knt; i++) {
        beta *= safmin;
    }
    *alpha_ptr = beta;
}

static void larfg_f32(size_t tail_len, float *alpha_ptr, float *x_tail,
                      float *tau_out)
{
    if (tail_len == 0u) {
        *tau_out = 0.0f;
        return;
    }
    float xnorm = safe_nrm2_f32(x_tail, tail_len);
    if (xnorm == 0.0f) {
        *tau_out = 0.0f;
        return;
    }
    float alpha = *alpha_ptr;
    float beta =
        (float)(-copysign(hypot((double)alpha, (double)xnorm), (double)alpha));
    const float safmin = FLT_MIN / FLT_EPSILON;
    int knt = 0;
    if (fabsf(beta) < safmin) {
        const float rsafmn = 1.0f / safmin;
        do {
            knt++;
            neon_scal_f32(x_tail, tail_len, rsafmn);
            beta *= rsafmn;
            alpha *= rsafmn;
        } while (fabsf(beta) < safmin && knt < 20);
        xnorm = safe_nrm2_f32(x_tail, tail_len);
        beta = (float)(-copysign(hypot((double)alpha, (double)xnorm),
                                 (double)alpha));
    }
    *tau_out = (beta - alpha) / beta;
    neon_scal_f32(x_tail, tail_len, 1.0f / (alpha - beta));
    for (int i = 0; i < knt; i++) {
        beta *= safmin;
    }
    *alpha_ptr = beta;
}

// ---------------------------------------------------------------------------
// 10-Core NEON Row-Major <-> Column-Major Panel Transpose
// ---------------------------------------------------------------------------

typedef struct {
    double *a;
    size_t lda;
    double *p;
    size_t ldp;
    size_t rows, cols;
    int to_col;
    uint32_t parts;
} panel_xpose_f64_ctx;

static void panel_xpose_f64_worker(void *vctx, uint32_t idx)
{
    panel_xpose_f64_ctx *ctx = (panel_xpose_f64_ctx *)vctx;
    const size_t r0 = (ctx->rows * idx) / ctx->parts;
    const size_t r1 = (ctx->rows * (idx + 1u)) / ctx->parts;
    const size_t cols = ctx->cols;
    const size_t lda = ctx->lda;
    const size_t ldp = ctx->ldp;
    double *a = ctx->a;
    double *p = ctx->p;
    if (ctx->to_col) {
        for (size_t i = r0; i < r1; i += 2u) {
            if (i + 2u <= r1) {
                const double *a0 = a + i * lda;
                const double *a1 = a + (i + 1u) * lda;
                size_t j = 0u;
                for (; j + 2u <= cols; j += 2u) {
                    float64x2_t v0 = vld1q_f64(a0 + j);
                    float64x2_t v1 = vld1q_f64(a1 + j);
                    vst1q_f64(p + j * ldp + i, vtrn1q_f64(v0, v1));
                    vst1q_f64(p + (j + 1u) * ldp + i, vtrn2q_f64(v0, v1));
                }
                for (; j < cols; j++) {
                    p[j * ldp + i] = a0[j];
                    p[j * ldp + i + 1u] = a1[j];
                }
            } else {
                const double *a0 = a + i * lda;
                for (size_t j = 0u; j < cols; j++) {
                    p[j * ldp + i] = a0[j];
                }
            }
        }
    } else {
        for (size_t i = r0; i < r1; i += 2u) {
            if (i + 2u <= r1) {
                double *a0 = a + i * lda;
                double *a1 = a + (i + 1u) * lda;
                size_t j = 0u;
                for (; j + 2u <= cols; j += 2u) {
                    float64x2_t v0 = vld1q_f64(p + j * ldp + i);
                    float64x2_t v1 = vld1q_f64(p + (j + 1u) * ldp + i);
                    vst1q_f64(a0 + j, vtrn1q_f64(v0, v1));
                    vst1q_f64(a1 + j, vtrn2q_f64(v0, v1));
                }
                for (; j < cols; j++) {
                    a0[j] = p[j * ldp + i];
                    a1[j] = p[j * ldp + i + 1u];
                }
            } else {
                double *a0 = a + i * lda;
                for (size_t j = 0u; j < cols; j++) {
                    a0[j] = p[j * ldp + i];
                }
            }
        }
    }
}

static void panel_xpose_f64(double *a, size_t lda, double *p, size_t ldp,
                            size_t rows, size_t cols, int to_col,
                            uint32_t threads)
{
    uint32_t parts = (threads == 1u || rows * cols < 16384u || rows < 32u)
                         ? 1u
                         : clamp_threads(threads, perf_core_count());
    if (parts > rows / 16u) {
        parts = (uint32_t)(rows / 16u);
        if (parts < 1u) {
            parts = 1u;
        }
    }
    panel_xpose_f64_ctx ctx = {a, lda, p, ldp, rows, cols, to_col, parts};
    if (parts == 1u) {
        panel_xpose_f64_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(panel_xpose_f64_worker, &ctx, parts);
    }
}

typedef struct {
    float *a;
    size_t lda;
    float *p;
    size_t ldp;
    size_t rows, cols;
    int to_col;
    uint32_t parts;
} panel_xpose_f32_ctx;

static void panel_xpose_f32_worker(void *vctx, uint32_t idx)
{
    panel_xpose_f32_ctx *ctx = (panel_xpose_f32_ctx *)vctx;
    const size_t r0 = (ctx->rows * idx) / ctx->parts;
    const size_t r1 = (ctx->rows * (idx + 1u)) / ctx->parts;
    const size_t cols = ctx->cols;
    const size_t lda = ctx->lda;
    const size_t ldp = ctx->ldp;
    float *a = ctx->a;
    float *p = ctx->p;
    if (ctx->to_col) {
        size_t i = r0;
        for (; i + 4u <= r1; i += 4u) {
            const float *a0 = a + (i + 0u) * lda;
            const float *a1 = a + (i + 1u) * lda;
            const float *a2 = a + (i + 2u) * lda;
            const float *a3 = a + (i + 3u) * lda;
            size_t j = 0u;
            for (; j + 4u <= cols; j += 4u) {
                float32x4_t t0 = vtrn1q_f32(vld1q_f32(a0 + j), vld1q_f32(a1 + j));
                float32x4_t t1 = vtrn2q_f32(vld1q_f32(a0 + j), vld1q_f32(a1 + j));
                float32x4_t t2 = vtrn1q_f32(vld1q_f32(a2 + j), vld1q_f32(a3 + j));
                float32x4_t t3 = vtrn2q_f32(vld1q_f32(a2 + j), vld1q_f32(a3 + j));
                vst1q_f32(p + (j + 0u) * ldp + i,
                          vreinterpretq_f32_f64(
                              vtrn1q_f64(vreinterpretq_f64_f32(t0),
                                         vreinterpretq_f64_f32(t2))));
                vst1q_f32(p + (j + 1u) * ldp + i,
                          vreinterpretq_f32_f64(
                              vtrn1q_f64(vreinterpretq_f64_f32(t1),
                                         vreinterpretq_f64_f32(t3))));
                vst1q_f32(p + (j + 2u) * ldp + i,
                          vreinterpretq_f32_f64(
                              vtrn2q_f64(vreinterpretq_f64_f32(t0),
                                         vreinterpretq_f64_f32(t2))));
                vst1q_f32(p + (j + 3u) * ldp + i,
                          vreinterpretq_f32_f64(
                              vtrn2q_f64(vreinterpretq_f64_f32(t1),
                                         vreinterpretq_f64_f32(t3))));
            }
            for (; j < cols; j++) {
                p[j * ldp + i + 0u] = a0[j];
                p[j * ldp + i + 1u] = a1[j];
                p[j * ldp + i + 2u] = a2[j];
                p[j * ldp + i + 3u] = a3[j];
            }
        }
        for (; i < r1; i++) {
            const float *a0 = a + i * lda;
            for (size_t j = 0u; j < cols; j++) {
                p[j * ldp + i] = a0[j];
            }
        }
    } else {
        size_t i = r0;
        for (; i + 4u <= r1; i += 4u) {
            float *a0 = a + (i + 0u) * lda;
            float *a1 = a + (i + 1u) * lda;
            float *a2 = a + (i + 2u) * lda;
            float *a3 = a + (i + 3u) * lda;
            size_t j = 0u;
            for (; j + 4u <= cols; j += 4u) {
                float32x4_t c0 = vld1q_f32(p + (j + 0u) * ldp + i);
                float32x4_t c1 = vld1q_f32(p + (j + 1u) * ldp + i);
                float32x4_t c2 = vld1q_f32(p + (j + 2u) * ldp + i);
                float32x4_t c3 = vld1q_f32(p + (j + 3u) * ldp + i);
                float32x4_t t0 = vtrn1q_f32(c0, c1);
                float32x4_t t1 = vtrn2q_f32(c0, c1);
                float32x4_t t2 = vtrn1q_f32(c2, c3);
                float32x4_t t3 = vtrn2q_f32(c2, c3);
                vst1q_f32(a0 + j,
                          vreinterpretq_f32_f64(
                              vtrn1q_f64(vreinterpretq_f64_f32(t0),
                                         vreinterpretq_f64_f32(t2))));
                vst1q_f32(a1 + j,
                          vreinterpretq_f32_f64(
                              vtrn1q_f64(vreinterpretq_f64_f32(t1),
                                         vreinterpretq_f64_f32(t3))));
                vst1q_f32(a2 + j,
                          vreinterpretq_f32_f64(
                              vtrn2q_f64(vreinterpretq_f64_f32(t0),
                                         vreinterpretq_f64_f32(t2))));
                vst1q_f32(a3 + j,
                          vreinterpretq_f32_f64(
                              vtrn2q_f64(vreinterpretq_f64_f32(t1),
                                         vreinterpretq_f64_f32(t3))));
            }
            for (; j < cols; j++) {
                a0[j] = p[j * ldp + i + 0u];
                a1[j] = p[j * ldp + i + 1u];
                a2[j] = p[j * ldp + i + 2u];
                a3[j] = p[j * ldp + i + 3u];
            }
        }
        for (; i < r1; i++) {
            float *a0 = a + i * lda;
            for (size_t j = 0u; j < cols; j++) {
                a0[j] = p[j * ldp + i];
            }
        }
    }
}

static void panel_xpose_f32(float *a, size_t lda, float *p, size_t ldp,
                            size_t rows, size_t cols, int to_col,
                            uint32_t threads)
{
    uint32_t parts = (threads == 1u || rows * cols < 32768u || rows < 32u)
                         ? 1u
                         : clamp_threads(threads, perf_core_count());
    if (parts > rows / 16u) {
        parts = (uint32_t)(rows / 16u);
        if (parts < 1u) {
            parts = 1u;
        }
    }
    panel_xpose_f32_ctx ctx = {a, lda, p, ldp, rows, cols, to_col, parts};
    if (parts == 1u) {
        panel_xpose_f32_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(panel_xpose_f32_worker, &ctx, parts);
    }
}

// ---------------------------------------------------------------------------
// Recursive Column-Major Panel QR (DGEQRT3 / SGEQRT3 Style)
//   Factors P (rows x cols, column-major stride ldp) in place, producing
//   tau[0..cols-1] and upper-triangular Compact-WY T (cols x cols, stride ldt).
// ---------------------------------------------------------------------------

static void panel_leaf_col_f64(double *p, size_t ldp, size_t rows, size_t cols,
                               double *tau, double *t_mat, size_t ldt)
{
    for (size_t i = 0u; i < cols; i++) {
        memset(t_mat + i * ldt, 0, cols * sizeof(double));
    }
    for (size_t j = 0u; j < cols; j++) {
        double *col_j = p + j * ldp;
        const size_t tail = rows - j - 1u;
        larfg_f64(tail, col_j + j, col_j + j + 1u, tau + j);
        const double tj = tau[j];
        t_mat[j * ldt + j] = tj;
        if (tj == 0.0) {
            continue;
        }
        const double *v = col_j + j + 1u;
        // Apply H_j = I - tj * v_j * v_j^T to remaining leaf columns j+1..cols-1.
        size_t c = j + 1u;
        for (; c + 4u <= cols; c += 4u) {
            double *c0 = p + (c + 0u) * ldp;
            double *c1 = p + (c + 1u) * ldp;
            double *c2 = p + (c + 2u) * ldp;
            double *c3 = p + (c + 3u) * ldp;
            float64x2_t d0 = vdupq_n_f64(0.0), d1 = vdupq_n_f64(0.0);
            float64x2_t d2 = vdupq_n_f64(0.0), d3 = vdupq_n_f64(0.0);
            size_t i = 0u;
            for (; i + 2u <= tail; i += 2u) {
                float64x2_t vv = vld1q_f64(v + i);
                d0 = vfmaq_f64(d0, vv, vld1q_f64(c0 + j + 1u + i));
                d1 = vfmaq_f64(d1, vv, vld1q_f64(c1 + j + 1u + i));
                d2 = vfmaq_f64(d2, vv, vld1q_f64(c2 + j + 1u + i));
                d3 = vfmaq_f64(d3, vv, vld1q_f64(c3 + j + 1u + i));
            }
            double w0 = c0[j] + vaddvq_f64(d0);
            double w1 = c1[j] + vaddvq_f64(d1);
            double w2 = c2[j] + vaddvq_f64(d2);
            double w3 = c3[j] + vaddvq_f64(d3);
            for (; i < tail; i++) {
                const double vi = v[i];
                w0 += vi * c0[j + 1u + i];
                w1 += vi * c1[j + 1u + i];
                w2 += vi * c2[j + 1u + i];
                w3 += vi * c3[j + 1u + i];
            }
            w0 = -tj * w0;
            w1 = -tj * w1;
            w2 = -tj * w2;
            w3 = -tj * w3;
            c0[j] += w0;
            c1[j] += w1;
            c2[j] += w2;
            c3[j] += w3;
            const float64x2_t vw0 = vdupq_n_f64(w0), vw1 = vdupq_n_f64(w1);
            const float64x2_t vw2 = vdupq_n_f64(w2), vw3 = vdupq_n_f64(w3);
            i = 0u;
            for (; i + 2u <= tail; i += 2u) {
                float64x2_t vv = vld1q_f64(v + i);
                vst1q_f64(c0 + j + 1u + i,
                          vfmaq_f64(vld1q_f64(c0 + j + 1u + i), vv, vw0));
                vst1q_f64(c1 + j + 1u + i,
                          vfmaq_f64(vld1q_f64(c1 + j + 1u + i), vv, vw1));
                vst1q_f64(c2 + j + 1u + i,
                          vfmaq_f64(vld1q_f64(c2 + j + 1u + i), vv, vw2));
                vst1q_f64(c3 + j + 1u + i,
                          vfmaq_f64(vld1q_f64(c3 + j + 1u + i), vv, vw3));
            }
            for (; i < tail; i++) {
                const double vi = v[i];
                c0[j + 1u + i] += vi * w0;
                c1[j + 1u + i] += vi * w1;
                c2[j + 1u + i] += vi * w2;
                c3[j + 1u + i] += vi * w3;
            }
        }
        for (; c < cols; c++) {
            double *cc = p + c * ldp;
            double w = cc[j] + neon_dot_f64(v, cc + j + 1u, tail);
            w = -tj * w;
            cc[j] += w;
            neon_axpy_f64(cc + j + 1u, v, tail, w);
        }
        // Update column j of upper-triangular Compact-WY T:
        //   t[0..j-1, j] = -tj * T[0..j-1, 0..j-1] * (V[:, 0..j-1]^T * v_j)
        double z[16];
        for (size_t prev = 0u; prev < j; prev++) {
            const double *vp = p + prev * ldp;
            z[prev] = vp[j] + neon_dot_f64(vp + j + 1u, v, tail);
        }
        for (size_t r = 0u; r < j; r++) {
            double s = 0.0;
            for (size_t q = r; q < j; q++) {
                s += t_mat[r * ldt + q] * z[q];
            }
            t_mat[r * ldt + j] = -tj * s;
        }
    }
}

static void panel_leaf_col_f32(float *p, size_t ldp, size_t rows, size_t cols,
                               float *tau, float *t_mat, size_t ldt)
{
    for (size_t i = 0u; i < cols; i++) {
        memset(t_mat + i * ldt, 0, cols * sizeof(float));
    }
    for (size_t j = 0u; j < cols; j++) {
        float *col_j = p + j * ldp;
        const size_t tail = rows - j - 1u;
        larfg_f32(tail, col_j + j, col_j + j + 1u, tau + j);
        const float tj = tau[j];
        t_mat[j * ldt + j] = tj;
        if (tj == 0.0f) {
            continue;
        }
        const float *v = col_j + j + 1u;
        size_t c = j + 1u;
        for (; c + 4u <= cols; c += 4u) {
            float *c0 = p + (c + 0u) * ldp;
            float *c1 = p + (c + 1u) * ldp;
            float *c2 = p + (c + 2u) * ldp;
            float *c3 = p + (c + 3u) * ldp;
            float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
            float32x4_t d2 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
            size_t i = 0u;
            for (; i + 4u <= tail; i += 4u) {
                float32x4_t vv = vld1q_f32(v + i);
                d0 = vfmaq_f32(d0, vv, vld1q_f32(c0 + j + 1u + i));
                d1 = vfmaq_f32(d1, vv, vld1q_f32(c1 + j + 1u + i));
                d2 = vfmaq_f32(d2, vv, vld1q_f32(c2 + j + 1u + i));
                d3 = vfmaq_f32(d3, vv, vld1q_f32(c3 + j + 1u + i));
            }
            float w0 = c0[j] + vaddvq_f32(d0);
            float w1 = c1[j] + vaddvq_f32(d1);
            float w2 = c2[j] + vaddvq_f32(d2);
            float w3 = c3[j] + vaddvq_f32(d3);
            for (; i < tail; i++) {
                const float vi = v[i];
                w0 += vi * c0[j + 1u + i];
                w1 += vi * c1[j + 1u + i];
                w2 += vi * c2[j + 1u + i];
                w3 += vi * c3[j + 1u + i];
            }
            w0 = -tj * w0;
            w1 = -tj * w1;
            w2 = -tj * w2;
            w3 = -tj * w3;
            c0[j] += w0;
            c1[j] += w1;
            c2[j] += w2;
            c3[j] += w3;
            const float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1);
            const float32x4_t vw2 = vdupq_n_f32(w2), vw3 = vdupq_n_f32(w3);
            i = 0u;
            for (; i + 4u <= tail; i += 4u) {
                float32x4_t vv = vld1q_f32(v + i);
                vst1q_f32(c0 + j + 1u + i,
                          vfmaq_f32(vld1q_f32(c0 + j + 1u + i), vv, vw0));
                vst1q_f32(c1 + j + 1u + i,
                          vfmaq_f32(vld1q_f32(c1 + j + 1u + i), vv, vw1));
                vst1q_f32(c2 + j + 1u + i,
                          vfmaq_f32(vld1q_f32(c2 + j + 1u + i), vv, vw2));
                vst1q_f32(c3 + j + 1u + i,
                          vfmaq_f32(vld1q_f32(c3 + j + 1u + i), vv, vw3));
            }
            for (; i < tail; i++) {
                const float vi = v[i];
                c0[j + 1u + i] += vi * w0;
                c1[j + 1u + i] += vi * w1;
                c2[j + 1u + i] += vi * w2;
                c3[j + 1u + i] += vi * w3;
            }
        }
        for (; c < cols; c++) {
            float *cc = p + c * ldp;
            float w = cc[j] + neon_dot_f32(v, cc + j + 1u, tail);
            w = -tj * w;
            cc[j] += w;
            neon_axpy_f32(cc + j + 1u, v, tail, w);
        }
        float z[16];
        for (size_t prev = 0u; prev < j; prev++) {
            const float *vp = p + prev * ldp;
            z[prev] = vp[j] + neon_dot_f32(vp + j + 1u, v, tail);
        }
        for (size_t r = 0u; r < j; r++) {
            float s = 0.0f;
            for (size_t q = r; q < j; q++) {
                s += t_mat[r * ldt + q] * z[q];
            }
            t_mat[r * ldt + j] = -tj * s;
        }
    }
}

static void neon_gemm_nt_add_f64(size_t m, size_t n, size_t k, const double *a,
                                 size_t lda, const double *b, size_t ldb,
                                 double *c, size_t ldc);
static void neon_gemm_nn_sub_f64(size_t m, size_t n, size_t k, const double *a,
                                 size_t lda, const double *b, size_t ldb,
                                 double *c, size_t ldc);
static void neon_gemm_nt_add_f32(size_t m, size_t n, size_t k, const float *a,
                                 size_t lda, const float *b, size_t ldb,
                                 float *c, size_t ldc);
static void neon_gemm_nn_sub_f32(size_t m, size_t n, size_t k, const float *a,
                                 size_t lda, const float *b, size_t ldb,
                                 float *c, size_t ldc);

typedef struct {
    const double *a, *b;
    double *partials;
    size_t m, n, k, lda, ldb;
    uint32_t parts;
} panel_nt_f64_ctx;

static void panel_nt_f64_worker(void *vctx, uint32_t idx)
{
    panel_nt_f64_ctx *ctx = (panel_nt_f64_ctx *)vctx;
    const size_t k0 = (ctx->k * idx) / ctx->parts;
    const size_t k1 = (ctx->k * (idx + 1u)) / ctx->parts;
    double *dst = ctx->partials + (size_t)idx * ctx->m * ctx->n;
    memset(dst, 0, ctx->m * ctx->n * sizeof(double));
    for (size_t kb = k0; kb < k1; kb += 128u) {
        const size_t kl = k1 - kb < 128u ? k1 - kb : 128u;
        neon_gemm_nt_add_f64(ctx->m, ctx->n, kl, ctx->a + kb, ctx->lda,
                             ctx->b + kb, ctx->ldb, dst, ctx->n);
    }
}

static bm_status panel_gemm_nt_add_f64(size_t m, size_t n, size_t k,
                                       const double *a, size_t lda,
                                       const double *b, size_t ldb, double *c,
                                       size_t ldc, uint32_t threads,
                                       void *gemm_sc, size_t gemm_sc_bytes)
{
    if (m == 0u || n == 0u || k == 0u) {
        return BM_OK;
    }
    uint32_t parts =
        (threads == 1u || k < 384u || (double)m * (double)n * (double)k < 8.0e5)
            ? 1u
            : clamp_threads(threads, perf_core_count());
    if (parts > k / 128u) {
        parts = (uint32_t)(k / 128u);
        if (parts < 1u) {
            parts = 1u;
        }
    }
    if (parts == 1u) {
        for (size_t kb = 0u; kb < k; kb += 128u) {
            const size_t kl = k - kb < 128u ? k - kb : 128u;
            neon_gemm_nt_add_f64(m, n, kl, a + kb, lda, b + kb, ldb, c, ldc);
        }
        return BM_OK;
    }
    const size_t need = (size_t)parts * m * n * sizeof(double);
    double *heap = NULL;
    double *partials = (double *)gemm_sc;
    if (partials == NULL || gemm_sc_bytes < need) {
        heap = (double *)malloc(need);
        if (heap == NULL) {
            return BM_ERR_MEMORY;
        }
        partials = heap;
    }
    panel_nt_f64_ctx ctx = {a, b, partials, m, n, k, lda, ldb, parts};
    bm_sme_pool_run(panel_nt_f64_worker, &ctx, parts);
    for (uint32_t p = 0u; p < parts; p++) {
        const double *src = partials + (size_t)p * m * n;
        for (size_t i = 0u; i < m; i++) {
            double *cr = c + i * ldc;
            const double *sr = src + i * n;
            for (size_t j = 0u; j < n; j++) {
                cr[j] += sr[j];
            }
        }
    }
    free(heap);
    return BM_OK;
}

typedef struct {
    const double *a, *b;
    double *c;
    size_t m, n, k, lda, ldb, ldc;
    uint32_t parts;
} panel_nn_f64_ctx;

static void panel_nn_f64_worker(void *vctx, uint32_t idx)
{
    panel_nn_f64_ctx *ctx = (panel_nn_f64_ctx *)vctx;
    const size_t j0 = (ctx->n * idx) / ctx->parts;
    const size_t j1 = (ctx->n * (idx + 1u)) / ctx->parts;
    for (size_t jb = j0; jb < j1; jb += 128u) {
        const size_t jl = j1 - jb < 128u ? j1 - jb : 128u;
        neon_gemm_nn_sub_f64(ctx->m, jl, ctx->k, ctx->a, ctx->lda,
                             ctx->b + jb, ctx->ldb, ctx->c + jb, ctx->ldc);
    }
}

static void panel_gemm_nn_sub_f64(size_t m, size_t n, size_t k, const double *a,
                                  size_t lda, const double *b, size_t ldb,
                                  double *c, size_t ldc, uint32_t threads)
{
    if (m == 0u || n == 0u || k == 0u) {
        return;
    }
    uint32_t parts =
        (threads == 1u || n < 384u || (double)m * (double)n * (double)k < 8.0e5)
            ? 1u
            : clamp_threads(threads, perf_core_count());
    if (parts > n / 128u) {
        parts = (uint32_t)(n / 128u);
        if (parts < 1u) {
            parts = 1u;
        }
    }
    if (parts == 1u) {
        for (size_t jb = 0u; jb < n; jb += 128u) {
            const size_t jl = n - jb < 128u ? n - jb : 128u;
            neon_gemm_nn_sub_f64(m, jl, k, a, lda, b + jb, ldb, c + jb, ldc);
        }
        return;
    }
    panel_nn_f64_ctx ctx = {a, b, c, m, n, k, lda, ldb, ldc, parts};
    bm_sme_pool_run(panel_nn_f64_worker, &ctx, parts);
}

typedef struct {
    const float *a, *b;
    float *partials;
    size_t m, n, k, lda, ldb;
    uint32_t parts;
} panel_nt_f32_ctx;

static void panel_nt_f32_worker(void *vctx, uint32_t idx)
{
    panel_nt_f32_ctx *ctx = (panel_nt_f32_ctx *)vctx;
    const size_t k0 = (ctx->k * idx) / ctx->parts;
    const size_t k1 = (ctx->k * (idx + 1u)) / ctx->parts;
    float *dst = ctx->partials + (size_t)idx * ctx->m * ctx->n;
    memset(dst, 0, ctx->m * ctx->n * sizeof(float));
    for (size_t kb = k0; kb < k1; kb += 256u) {
        const size_t kl = k1 - kb < 256u ? k1 - kb : 256u;
        neon_gemm_nt_add_f32(ctx->m, ctx->n, kl, ctx->a + kb, ctx->lda,
                             ctx->b + kb, ctx->ldb, dst, ctx->n);
    }
}

static bm_status panel_gemm_nt_add_f32(size_t m, size_t n, size_t k,
                                       const float *a, size_t lda,
                                       const float *b, size_t ldb, float *c,
                                       size_t ldc, uint32_t threads,
                                       void *gemm_sc, size_t gemm_sc_bytes)
{
    if (m == 0u || n == 0u || k == 0u) {
        return BM_OK;
    }
    uint32_t parts =
        (threads == 1u || k < 512u || (double)m * (double)n * (double)k < 1.2e6)
            ? 1u
            : clamp_threads(threads, perf_core_count());
    if (parts > k / 256u) {
        parts = (uint32_t)(k / 256u);
        if (parts < 1u) {
            parts = 1u;
        }
    }
    if (parts == 1u) {
        for (size_t kb = 0u; kb < k; kb += 256u) {
            const size_t kl = k - kb < 256u ? k - kb : 256u;
            neon_gemm_nt_add_f32(m, n, kl, a + kb, lda, b + kb, ldb, c, ldc);
        }
        return BM_OK;
    }
    const size_t need = (size_t)parts * m * n * sizeof(float);
    float *heap = NULL;
    float *partials = (float *)gemm_sc;
    if (partials == NULL || gemm_sc_bytes < need) {
        heap = (float *)malloc(need);
        if (heap == NULL) {
            return BM_ERR_MEMORY;
        }
        partials = heap;
    }
    panel_nt_f32_ctx ctx = {a, b, partials, m, n, k, lda, ldb, parts};
    bm_sme_pool_run(panel_nt_f32_worker, &ctx, parts);
    for (uint32_t p = 0u; p < parts; p++) {
        const float *src = partials + (size_t)p * m * n;
        for (size_t i = 0u; i < m; i++) {
            float *cr = c + i * ldc;
            const float *sr = src + i * n;
            for (size_t j = 0u; j < n; j++) {
                cr[j] += sr[j];
            }
        }
    }
    free(heap);
    return BM_OK;
}

typedef struct {
    const float *a, *b;
    float *c;
    size_t m, n, k, lda, ldb, ldc;
    uint32_t parts;
} panel_nn_f32_ctx;

static void panel_nn_f32_worker(void *vctx, uint32_t idx)
{
    panel_nn_f32_ctx *ctx = (panel_nn_f32_ctx *)vctx;
    const size_t j0 = (ctx->n * idx) / ctx->parts;
    const size_t j1 = (ctx->n * (idx + 1u)) / ctx->parts;
    for (size_t jb = j0; jb < j1; jb += 256u) {
        const size_t jl = j1 - jb < 256u ? j1 - jb : 256u;
        neon_gemm_nn_sub_f32(ctx->m, jl, ctx->k, ctx->a, ctx->lda,
                             ctx->b + jb, ctx->ldb, ctx->c + jb, ctx->ldc);
    }
}

static void panel_gemm_nn_sub_f32(size_t m, size_t n, size_t k, const float *a,
                                  size_t lda, const float *b, size_t ldb,
                                  float *c, size_t ldc, uint32_t threads)
{
    if (m == 0u || n == 0u || k == 0u) {
        return;
    }
    uint32_t parts =
        (threads == 1u || n < 512u || (double)m * (double)n * (double)k < 1.2e6)
            ? 1u
            : clamp_threads(threads, perf_core_count());
    if (parts > n / 256u) {
        parts = (uint32_t)(n / 256u);
        if (parts < 1u) {
            parts = 1u;
        }
    }
    if (parts == 1u) {
        for (size_t jb = 0u; jb < n; jb += 256u) {
            const size_t jl = n - jb < 256u ? n - jb : 256u;
            neon_gemm_nn_sub_f32(m, jl, k, a, lda, b + jb, ldb, c + jb, ldc);
        }
        return;
    }
    panel_nn_f32_ctx ctx = {a, b, c, m, n, k, lda, ldb, ldc, parts};
    bm_sme_pool_run(panel_nn_f32_worker, &ctx, parts);
}

static bm_status panel_qr_rec_f64(double *p, size_t ldp, size_t rows,
                                  size_t cols, double *tau, double *t_mat,
                                  size_t ldt, uint32_t threads, void *gemm_sc,
                                  size_t gemm_sc_bytes, double *wt_buf)
{
    if (cols <= 8u) {
        panel_leaf_col_f64(p, ldp, rows, cols, tau, t_mat, ldt);
        return BM_OK;
    }
    const size_t c1 = cols / 2u;
    const size_t c2 = cols - c1;

    bm_status st = panel_qr_rec_f64(p, ldp, rows, c1, tau, t_mat, ldt, threads,
                                    gemm_sc, gemm_sc_bytes, wt_buf);
    if (st != BM_OK) {
        return st;
    }

    // Apply Q1^T = (I - V1 T11^T V1^T) to right half P_right (c2 cols, rows).
    // Row-major view of P_right is X (c2 x rows, stride ldp).
    // 1. Wt (c2 x c1) = X * V1 = X[:, 0:c1]*V1_tri + X[:, c1:rows]*V1_bot
    double *wt = wt_buf;
    double *wt2 = wt_buf + c2 * c1;

    double *x = p + c1 * ldp;
    for (size_t j = 0u; j < c2; j++) {
        const double *xj = x + j * ldp;
        for (size_t i = 0u; i < c1; i++) {
            const double *vi = p + i * ldp;
            double s = xj[i];
            for (size_t r = i + 1u; r < c1; r++) {
                s += xj[r] * vi[r];
            }
            wt[j * c1 + i] = s;
        }
    }
    if (rows > c1) {
        st = panel_gemm_nt_add_f64(c2, c1, rows - c1, x + c1, ldp, p + c1, ldp,
                                   wt, c1, threads, gemm_sc, gemm_sc_bytes);
        if (st != BM_OK) {
            return st;
        }
    }
    // 2. Wt2 = Wt * T11 (c2 x c1, T11 upper triangular).
    for (size_t j = 0u; j < c2; j++) {
        const double *wj = wt + j * c1;
        double *dj = wt2 + j * c1;
        for (size_t i = 0u; i < c1; i++) {
            double s = 0.0;
            for (size_t q = 0u; q <= i; q++) {
                s += wj[q] * t_mat[q * ldt + i];
            }
            dj[i] = s;
        }
    }
    // 3. X -= Wt2 * V1^T
    for (size_t j = 0u; j < c2; j++) {
        double *xj = x + j * ldp;
        const double *dj = wt2 + j * c1;
        for (size_t r = 0u; r < c1; r++) {
            double s = dj[r];
            for (size_t i = 0u; i < r; i++) {
                s += dj[i] * p[i * ldp + r];
            }
            xj[r] -= s;
        }
    }
    if (rows > c1) {
        panel_gemm_nn_sub_f64(c2, rows - c1, c1, wt2, c1, p + c1, ldp, x + c1,
                              ldp, threads);
    }

    // Factor bottom-right panel P[c1..rows, c1..cols] -> T22
    double *t22 = t_mat + c1 * ldt + c1;
    st = panel_qr_rec_f64(x + c1, ldp, rows - c1, c2, tau + c1, t22, ldt,
                          threads, gemm_sc, gemm_sc_bytes, wt_buf);
    if (st != BM_OK) {
        return st;
    }

    // Zero T21 (lower-left c2 x c1 block of T)
    for (size_t i = 0u; i < c2; i++) {
        memset(t_mat + (c1 + i) * ldt, 0, c1 * sizeof(double));
    }

    // Compute T12 = -T11 * (V1_bot^T * V22) * T22 (size c1 x c2)
    // Reuse wt as Z (c1 x c2) and wt2 as Z1 (c1 x c2).
    for (size_t i = 0u; i < c1; i++) {
        const double *vi = p + i * ldp + c1;
        for (size_t j = 0u; j < c2; j++) {
            const double *vj = x + j * ldp + c1;
            double s = vi[j];
            for (size_t r = j + 1u; r < c2; r++) {
                s += vi[r] * vj[r];
            }
            wt[i * c2 + j] = s;
        }
    }
    if (rows > c1 + c2) {
        const size_t tail_r = rows - c1 - c2;
        st = panel_gemm_nt_add_f64(c1, c2, tail_r, p + c1 + c2, ldp,
                                   x + c1 + c2, ldp, wt, c2, threads, gemm_sc,
                                   gemm_sc_bytes);
        if (st != BM_OK) {
            return st;
        }
    }
    // Z1 = T11 * Z
    for (size_t i = 0u; i < c1; i++) {
        double *z1r = wt2 + i * c2;
        for (size_t j = 0u; j < c2; j++) {
            double s = 0.0;
            for (size_t q = i; q < c1; q++) {
                s += t_mat[i * ldt + q] * wt[q * c2 + j];
            }
            z1r[j] = s;
        }
    }
    // T12 = -Z1 * T22
    for (size_t i = 0u; i < c1; i++) {
        const double *z1r = wt2 + i * c2;
        double *t12r = t_mat + i * ldt + c1;
        for (size_t j = 0u; j < c2; j++) {
            double s = 0.0;
            for (size_t q = 0u; q <= j; q++) {
                s += z1r[q] * t22[q * ldt + j];
            }
            t12r[j] = -s;
        }
    }

    return BM_OK;
}

static bm_status panel_qr_col_f64(double *p, size_t ldp, size_t rows,
                                  size_t cols, double *tau, double *t_mat,
                                  size_t ldt, uint32_t threads, void *gemm_sc,
                                  size_t gemm_sc_bytes)
{
    if (cols <= 8u) {
        panel_leaf_col_f64(p, ldp, rows, cols, tau, t_mat, ldt);
        return BM_OK;
    }
    const size_t half = (cols + 1u) / 2u;
    const size_t need = 2u * half * half;
    double wt_small[2048];
    double *wt_heap = NULL;
    double *wt_buf = wt_small;
    if (need > 2048u) {
        wt_heap = (double *)malloc(need * sizeof(double));
        if (wt_heap == NULL) {
            return BM_ERR_MEMORY;
        }
        wt_buf = wt_heap;
    }
    bm_status st = panel_qr_rec_f64(p, ldp, rows, cols, tau, t_mat, ldt,
                                    threads, gemm_sc, gemm_sc_bytes, wt_buf);
    free(wt_heap);
    return st;
}

static bm_status panel_qr_rec_f32(float *p, size_t ldp, size_t rows,
                                  size_t cols, float *tau, float *t_mat,
                                  size_t ldt, uint32_t threads, void *gemm_sc,
                                  size_t gemm_sc_bytes, float *wt_buf)
{
    if (cols <= 8u) {
        panel_leaf_col_f32(p, ldp, rows, cols, tau, t_mat, ldt);
        return BM_OK;
    }
    const size_t c1 = cols / 2u;
    const size_t c2 = cols - c1;

    bm_status st = panel_qr_rec_f32(p, ldp, rows, c1, tau, t_mat, ldt, threads,
                                    gemm_sc, gemm_sc_bytes, wt_buf);
    if (st != BM_OK) {
        return st;
    }

    float *wt = wt_buf;
    float *wt2 = wt_buf + c2 * c1;

    float *x = p + c1 * ldp;
    for (size_t j = 0u; j < c2; j++) {
        const float *xj = x + j * ldp;
        for (size_t i = 0u; i < c1; i++) {
            const float *vi = p + i * ldp;
            float s = xj[i];
            for (size_t r = i + 1u; r < c1; r++) {
                s += xj[r] * vi[r];
            }
            wt[j * c1 + i] = s;
        }
    }
    if (rows > c1) {
        st = panel_gemm_nt_add_f32(c2, c1, rows - c1, x + c1, ldp, p + c1, ldp,
                                   wt, c1, threads, gemm_sc, gemm_sc_bytes);
        if (st != BM_OK) {
            return st;
        }
    }
    for (size_t j = 0u; j < c2; j++) {
        const float *wj = wt + j * c1;
        float *dj = wt2 + j * c1;
        for (size_t i = 0u; i < c1; i++) {
            float s = 0.0f;
            for (size_t q = 0u; q <= i; q++) {
                s += wj[q] * t_mat[q * ldt + i];
            }
            dj[i] = s;
        }
    }
    for (size_t j = 0u; j < c2; j++) {
        float *xj = x + j * ldp;
        const float *dj = wt2 + j * c1;
        for (size_t r = 0u; r < c1; r++) {
            float s = dj[r];
            for (size_t i = 0u; i < r; i++) {
                s += dj[i] * p[i * ldp + r];
            }
            xj[r] -= s;
        }
    }
    if (rows > c1) {
        panel_gemm_nn_sub_f32(c2, rows - c1, c1, wt2, c1, p + c1, ldp, x + c1,
                              ldp, threads);
    }

    float *t22 = t_mat + c1 * ldt + c1;
    st = panel_qr_rec_f32(x + c1, ldp, rows - c1, c2, tau + c1, t22, ldt,
                          threads, gemm_sc, gemm_sc_bytes, wt_buf);
    if (st != BM_OK) {
        return st;
    }

    for (size_t i = 0u; i < c2; i++) {
        memset(t_mat + (c1 + i) * ldt, 0, c1 * sizeof(float));
    }

    for (size_t i = 0u; i < c1; i++) {
        const float *vi = p + i * ldp + c1;
        for (size_t j = 0u; j < c2; j++) {
            const float *vj = x + j * ldp + c1;
            float s = vi[j];
            for (size_t r = j + 1u; r < c2; r++) {
                s += vi[r] * vj[r];
            }
            wt[i * c2 + j] = s;
        }
    }
    if (rows > c1 + c2) {
        const size_t tail_r = rows - c1 - c2;
        st = panel_gemm_nt_add_f32(c1, c2, tail_r, p + c1 + c2, ldp,
                                   x + c1 + c2, ldp, wt, c2, threads, gemm_sc,
                                   gemm_sc_bytes);
        if (st != BM_OK) {
            return st;
        }
    }
    for (size_t i = 0u; i < c1; i++) {
        float *z1r = wt2 + i * c2;
        for (size_t j = 0u; j < c2; j++) {
            float s = 0.0f;
            for (size_t q = i; q < c1; q++) {
                s += t_mat[i * ldt + q] * wt[q * c2 + j];
            }
            z1r[j] = s;
        }
    }
    for (size_t i = 0u; i < c1; i++) {
        const float *z1r = wt2 + i * c2;
        float *t12r = t_mat + i * ldt + c1;
        for (size_t j = 0u; j < c2; j++) {
            float s = 0.0f;
            for (size_t q = 0u; q <= j; q++) {
                s += z1r[q] * t22[q * ldt + j];
            }
            t12r[j] = -s;
        }
    }

    return BM_OK;
}

static bm_status panel_qr_col_f32(float *p, size_t ldp, size_t rows,
                                  size_t cols, float *tau, float *t_mat,
                                  size_t ldt, uint32_t threads, void *gemm_sc,
                                  size_t gemm_sc_bytes)
{
    if (cols <= 8u) {
        panel_leaf_col_f32(p, ldp, rows, cols, tau, t_mat, ldt);
        return BM_OK;
    }
    const size_t half = (cols + 1u) / 2u;
    const size_t need = 2u * half * half;
    float wt_small[4096];
    float *wt_heap = NULL;
    float *wt_buf = wt_small;
    if (need > 4096u) {
        wt_heap = (float *)malloc(need * sizeof(float));
        if (wt_heap == NULL) {
            return BM_ERR_MEMORY;
        }
        wt_buf = wt_heap;
    }
    bm_status st = panel_qr_rec_f32(p, ldp, rows, cols, tau, t_mat, ldt,
                                    threads, gemm_sc, gemm_sc_bytes, wt_buf);
    free(wt_heap);
    return st;
}

// ---------------------------------------------------------------------------
// Compact-WY T Builder from Stored (V, tau) (dlarft / slarft for ORMQR)
// ---------------------------------------------------------------------------

static bm_status larft_f64(size_t m, size_t jb, const double *v_src, size_t ldv,
                           const double *tau, double *t_mat, size_t ldt,
                           uint32_t threads, void *gemm_sc,
                           size_t gemm_sc_bytes)
{
    for (size_t i = 0u; i < jb; i++) {
        memset(t_mat + i * ldt, 0, jb * sizeof(double));
    }
    // Gram matrix G = V^T * V (jb x jb) in one SME2 GEMM call!
    double *gram = (double *)malloc(jb * jb * sizeof(double));
    if (gram == NULL) {
        return BM_ERR_MEMORY;
    }
    // Build strictly lower-trapezoidal V^T * V using qr_gemm_f64(v_mode=1)
    // Wait: B in qr_gemm_f64 doesn't mask V's top triangle, so compute G_bot
    // on rows [jb..m) via SME2 GEMM and add the top jb x jb 1-diagonal lower part.
    memset(gram, 0, jb * jb * sizeof(double));
    if (m > jb) {
        bm_status st = qr_gemm_f64(jb, jb, m - jb, v_src + jb * ldv, ldv, 1, 0,
                                   v_src + jb * ldv, ldv, 0, gram, jb,
                                   /*mode=*/0, threads, gemm_sc, gemm_sc_bytes);
        if (st != BM_OK) {
            free(gram);
            return st;
        }
    }
    for (size_t i = 0u; i < jb; i++) {
        for (size_t j = i + 1u; j < jb; j++) {
            double s = v_src[j * ldv + i];
            for (size_t r = j + 1u; r < jb; r++) {
                s += v_src[r * ldv + i] * v_src[r * ldv + j];
            }
            gram[i * jb + j] += s;
        }
    }
    for (size_t j = 0u; j < jb; j++) {
        const double tj = tau[j];
        t_mat[j * ldt + j] = tj;
        if (tj == 0.0) {
            continue;
        }
        for (size_t r = 0u; r < j; r++) {
            double s = 0.0;
            for (size_t q = r; q < j; q++) {
                s += t_mat[r * ldt + q] * gram[q * jb + j];
            }
            t_mat[r * ldt + j] = -tj * s;
        }
    }
    free(gram);
    return BM_OK;
}

static bm_status larft_f32(size_t m, size_t jb, const float *v_src, size_t ldv,
                           const float *tau, float *t_mat, size_t ldt,
                           uint32_t threads, void *gemm_sc,
                           size_t gemm_sc_bytes)
{
    for (size_t i = 0u; i < jb; i++) {
        memset(t_mat + i * ldt, 0, jb * sizeof(float));
    }
    float *gram = (float *)malloc(jb * jb * sizeof(float));
    if (gram == NULL) {
        return BM_ERR_MEMORY;
    }
    memset(gram, 0, jb * jb * sizeof(float));
    if (m > jb) {
        bm_status st = qr_gemm_f32(jb, jb, m - jb, v_src + jb * ldv, ldv, 1, 0,
                                   v_src + jb * ldv, ldv, 0, gram, jb,
                                   /*mode=*/0, threads, gemm_sc, gemm_sc_bytes);
        if (st != BM_OK) {
            free(gram);
            return st;
        }
    }
    for (size_t i = 0u; i < jb; i++) {
        for (size_t j = i + 1u; j < jb; j++) {
            float s = v_src[j * ldv + i];
            for (size_t r = j + 1u; r < jb; r++) {
                s += v_src[r * ldv + i] * v_src[r * ldv + j];
            }
            gram[i * jb + j] += s;
        }
    }
    for (size_t j = 0u; j < jb; j++) {
        const float tj = tau[j];
        t_mat[j * ldt + j] = tj;
        if (tj == 0.0f) {
            continue;
        }
        for (size_t r = 0u; r < j; r++) {
            float s = 0.0f;
            for (size_t q = r; q < j; q++) {
                s += t_mat[r * ldt + q] * gram[q * jb + j];
            }
            t_mat[r * ldt + j] = -tj * s;
        }
    }
    free(gram);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Blocked Compact-WY Application: C <- (I - V * op(T) * V^T) * C
// ---------------------------------------------------------------------------

static bm_status apply_wy_f64(bm_qr_trans trans, size_t m, size_t n_cols,
                              size_t jb, const double *v_src, size_t ldv,
                              const double *t_mat, size_t ldt, double *c,
                              size_t ldc, uint32_t threads, void *scratch,
                              size_t scratch_bytes)
{
    if (m == 0u || n_cols == 0u || jb == 0u) {
        return BM_OK;
    }
    const size_t ldw = round_up_sz(n_cols, 16u);
    const size_t w_bytes = round_up_sz(2u * jb * ldw * sizeof(double), 128u);
    void *owned = NULL;
    size_t owned_bytes = 0u;
    void *buf = scratch;
    size_t avail = scratch_bytes;
    if (buf == NULL || avail < w_bytes + (1u << 20)) {
        const size_t want = w_bytes + (8u << 20);
        owned = qr_scratch_acquire(want, &owned_bytes);
        if (owned == NULL) {
            return BM_ERR_MEMORY;
        }
        buf = owned;
        avail = owned_bytes;
    }
    double *w1 = (double *)buf;
    double *w2 = w1 + jb * ldw;
    void *gemm_sc = (uint8_t *)buf + w_bytes;
    const size_t gemm_sc_bytes = avail > w_bytes ? avail - w_bytes : 0u;

    // 1. W1 = V^T * C (jb x n_cols)
    bm_status st = qr_gemm_f64(jb, n_cols, m, v_src, ldv, 1, /*v_mode=*/1, c,
                               ldc, 0, w1, ldw, /*mode=*/0, threads, gemm_sc,
                               gemm_sc_bytes);
    if (st != BM_OK) {
        qr_scratch_release(owned, owned_bytes);
        return st;
    }

    // 2. W2 = op(T) * W1 (jb x n_cols)
    const int tt = (trans == BM_QR_TRANS) ? 1 : 0;
    if (n_cols <= 16u && jb <= 64u) {
        for (size_t i = 0u; i < jb; i++) {
            double *dst = w2 + i * ldw;
            memset(dst, 0, n_cols * sizeof(double));
            const size_t qb = tt ? 0u : i;
            const size_t qe = tt ? (i + 1u) : jb;
            for (size_t q = qb; q < qe; q++) {
                const double tval =
                    tt ? t_mat[q * ldt + i] : t_mat[i * ldt + q];
                if (tval != 0.0) {
                    neon_axpy_f64(dst, w1 + q * ldw, n_cols, tval);
                }
            }
        }
    } else {
        st = qr_gemm_f64(jb, n_cols, jb, t_mat, ldt, tt, 0, w1, ldw, 0, w2, ldw,
                         /*mode=*/0, threads, gemm_sc, gemm_sc_bytes);
        if (st != BM_OK) {
            qr_scratch_release(owned, owned_bytes);
            return st;
        }
    }

    // 3. C -= V * W2 (m x n_cols)
    st = qr_gemm_f64(m, n_cols, jb, v_src, ldv, 0, /*v_mode=*/2, w2, ldw, 0, c,
                     ldc, /*mode=*/2, threads, gemm_sc, gemm_sc_bytes);
    qr_scratch_release(owned, owned_bytes);
    return st;
}

static bm_status apply_wy_f32(bm_qr_trans trans, size_t m, size_t n_cols,
                              size_t jb, const float *v_src, size_t ldv,
                              const float *t_mat, size_t ldt, float *c,
                              size_t ldc, uint32_t threads, void *scratch,
                              size_t scratch_bytes)
{
    if (m == 0u || n_cols == 0u || jb == 0u) {
        return BM_OK;
    }
    const size_t ldw = round_up_sz(n_cols, 16u);
    const size_t w_bytes = round_up_sz(2u * jb * ldw * sizeof(float), 128u);
    void *owned = NULL;
    size_t owned_bytes = 0u;
    void *buf = scratch;
    size_t avail = scratch_bytes;
    if (buf == NULL || avail < w_bytes + (1u << 20)) {
        const size_t want = w_bytes + (8u << 20);
        owned = qr_scratch_acquire(want, &owned_bytes);
        if (owned == NULL) {
            return BM_ERR_MEMORY;
        }
        buf = owned;
        avail = owned_bytes;
    }
    float *w1 = (float *)buf;
    float *w2 = w1 + jb * ldw;
    void *gemm_sc = (uint8_t *)buf + w_bytes;
    const size_t gemm_sc_bytes = avail > w_bytes ? avail - w_bytes : 0u;

    bm_status st = qr_gemm_f32(jb, n_cols, m, v_src, ldv, 1, /*v_mode=*/1, c,
                               ldc, 0, w1, ldw, /*mode=*/0, threads, gemm_sc,
                               gemm_sc_bytes);
    if (st != BM_OK) {
        qr_scratch_release(owned, owned_bytes);
        return st;
    }

    const int tt = (trans == BM_QR_TRANS) ? 1 : 0;
    if (n_cols <= 16u && jb <= 64u) {
        for (size_t i = 0u; i < jb; i++) {
            float *dst = w2 + i * ldw;
            memset(dst, 0, n_cols * sizeof(float));
            const size_t qb = tt ? 0u : i;
            const size_t qe = tt ? (i + 1u) : jb;
            for (size_t q = qb; q < qe; q++) {
                const float tval = tt ? t_mat[q * ldt + i] : t_mat[i * ldt + q];
                if (tval != 0.0f) {
                    neon_axpy_f32(dst, w1 + q * ldw, n_cols, tval);
                }
            }
        }
    } else {
        st = qr_gemm_f32(jb, n_cols, jb, t_mat, ldt, tt, 0, w1, ldw, 0, w2, ldw,
                         /*mode=*/0, threads, gemm_sc, gemm_sc_bytes);
        if (st != BM_OK) {
            qr_scratch_release(owned, owned_bytes);
            return st;
        }
    }

    st = qr_gemm_f32(m, n_cols, jb, v_src, ldv, 0, /*v_mode=*/2, w2, ldw, 0, c,
                     ldc, /*mode=*/2, threads, gemm_sc, gemm_sc_bytes);
    qr_scratch_release(owned, owned_bytes);
    return st;
}

// ---------------------------------------------------------------------------
// Public CPU API: GEQRF & ORMQR (FP64 & FP32)
// ---------------------------------------------------------------------------

static size_t choose_qr_nb_f64(size_t m, size_t n)
{
    const size_t k_max = m < n ? m : n;
    if (k_max <= 128u) {
        return 32u;
    }
    if (k_max <= 2048u) {
        return 64u;
    }
    if (k_max <= 3072u) {
        return 96u;
    }
    return 128u;
}

static size_t choose_qr_nb_f32(size_t m, size_t n)
{
    const size_t k_max = m < n ? m : n;
    if (k_max <= 128u) {
        return 32u;
    }
    if (k_max <= 2048u) {
        return 64u;
    }
    if (k_max <= 3072u) {
        return 96u;
    }
    return 128u;
}

bm_status bm_cpu_qr_dgeqrf(uint32_t m, uint32_t n, double *a, uint32_t lda,
                           double *tau, uint32_t threads)
{
    if (m == 0u || n == 0u || a == NULL || tau == NULL || lda < n) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !check_mat_overflow(m, n, lda, sizeof(double))) {
        return BM_ERR_RANGE;
    }

    const size_t k_max = m < n ? (size_t)m : (size_t)n;
    const double flops = 2.0 * (double)m * (double)n * (double)k_max;
    const uint32_t eff_th = (threads == 1u || flops < 1.5e7) ? 1u : threads;
    const size_t nb = choose_qr_nb_f64(m, n);

    const size_t ldp_max = round_up_sz(m, 16u) + 8u;
    const size_t panel_bytes = round_up_sz(nb * ldp_max * sizeof(double), 128u);
    const size_t t_bytes = round_up_sz(nb * nb * sizeof(double), 128u);
    const size_t ldw_max = round_up_sz(n, 16u);
    const size_t w_bytes = round_up_sz(2u * nb * ldw_max * sizeof(double), 128u);
    size_t sc_need = panel_bytes + t_bytes + w_bytes + (16u << 20);
    if (sc_need > QR_SCRATCH_MAX_BYTES) {
        sc_need = panel_bytes + t_bytes + w_bytes + (8u << 20);
    }
    size_t sc_bytes = 0u;
    void *sc = qr_scratch_acquire(sc_need, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    double *pcol = (double *)sc;
    double *t_mat = (double *)((uint8_t *)sc + panel_bytes);
    void *wy_sc = (uint8_t *)sc + panel_bytes + t_bytes;
    const size_t wy_sc_bytes =
        sc_bytes > panel_bytes + t_bytes ? sc_bytes - panel_bytes - t_bytes : 0u;

    bm_status st = BM_OK;
    for (size_t k = 0u; k < k_max; k += nb) {
        const size_t jb = k_max - k < nb ? k_max - k : nb;
        const size_t rows = (size_t)m - k;
        const size_t ldp = round_up_sz(rows, 16u) + 8u;

        panel_xpose_f64(a + k * (size_t)lda + k, lda, pcol, ldp, rows, jb, 1,
                        eff_th);
        st = panel_qr_col_f64(pcol, ldp, rows, jb, tau + k, t_mat, jb, eff_th,
                              wy_sc, wy_sc_bytes);
        if (st != BM_OK) {
            break;
        }
        panel_xpose_f64(a + k * (size_t)lda + k, lda, pcol, ldp, rows, jb, 0,
                        eff_th);

        if (k + jb < (size_t)n) {
            const size_t rem_c = (size_t)n - (k + jb);
            st = apply_wy_f64(BM_QR_TRANS, rows, rem_c, jb,
                              a + k * (size_t)lda + k, lda, t_mat, jb,
                              a + k * (size_t)lda + (k + jb), lda, eff_th,
                              wy_sc, wy_sc_bytes);
            if (st != BM_OK) {
                break;
            }
        }
    }

    qr_scratch_release(sc, sc_bytes);
    return st;
}

bm_status bm_cpu_qr_sgeqrf(uint32_t m, uint32_t n, float *a, uint32_t lda,
                           float *tau, uint32_t threads)
{
    if (m == 0u || n == 0u || a == NULL || tau == NULL || lda < n) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !check_mat_overflow(m, n, lda, sizeof(float))) {
        return BM_ERR_RANGE;
    }

    const size_t k_max = m < n ? (size_t)m : (size_t)n;
    const double flops = 2.0 * (double)m * (double)n * (double)k_max;
    const uint32_t eff_th = (threads == 1u || flops < 3.0e7) ? 1u : threads;
    const size_t nb = choose_qr_nb_f32(m, n);

    const size_t ldp_max = round_up_sz(m, 16u) + 16u;
    const size_t panel_bytes = round_up_sz(nb * ldp_max * sizeof(float), 128u);
    const size_t t_bytes = round_up_sz(nb * nb * sizeof(float), 128u);
    const size_t ldw_max = round_up_sz(n, 16u);
    const size_t w_bytes = round_up_sz(2u * nb * ldw_max * sizeof(float), 128u);
    size_t sc_need = panel_bytes + t_bytes + w_bytes + (16u << 20);
    if (sc_need > QR_SCRATCH_MAX_BYTES) {
        sc_need = panel_bytes + t_bytes + w_bytes + (8u << 20);
    }
    size_t sc_bytes = 0u;
    void *sc = qr_scratch_acquire(sc_need, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    float *pcol = (float *)sc;
    float *t_mat = (float *)((uint8_t *)sc + panel_bytes);
    void *wy_sc = (uint8_t *)sc + panel_bytes + t_bytes;
    const size_t wy_sc_bytes =
        sc_bytes > panel_bytes + t_bytes ? sc_bytes - panel_bytes - t_bytes : 0u;

    bm_status st = BM_OK;
    for (size_t k = 0u; k < k_max; k += nb) {
        const size_t jb = k_max - k < nb ? k_max - k : nb;
        const size_t rows = (size_t)m - k;
        const size_t ldp = round_up_sz(rows, 16u) + 16u;

        panel_xpose_f32(a + k * (size_t)lda + k, lda, pcol, ldp, rows, jb, 1,
                        eff_th);
        st = panel_qr_col_f32(pcol, ldp, rows, jb, tau + k, t_mat, jb, eff_th,
                              wy_sc, wy_sc_bytes);
        if (st != BM_OK) {
            break;
        }
        panel_xpose_f32(a + k * (size_t)lda + k, lda, pcol, ldp, rows, jb, 0,
                        eff_th);

        if (k + jb < (size_t)n) {
            const size_t rem_c = (size_t)n - (k + jb);
            st = apply_wy_f32(BM_QR_TRANS, rows, rem_c, jb,
                              a + k * (size_t)lda + k, lda, t_mat, jb,
                              a + k * (size_t)lda + (k + jb), lda, eff_th,
                              wy_sc, wy_sc_bytes);
            if (st != BM_OK) {
                break;
            }
        }
    }

    qr_scratch_release(sc, sc_bytes);
    return st;
}

bm_status bm_cpu_qr_dormqr(bm_qr_trans trans, uint32_t m, uint32_t nrhs,
                           uint32_t k, const double *a, uint32_t lda,
                           const double *tau, double *c, uint32_t ldc,
                           uint32_t threads)
{
    if ((trans != BM_QR_NO_TRANS && trans != BM_QR_TRANS) || m == 0u ||
        nrhs == 0u || k > m || c == NULL || ldc < nrhs) {
        return BM_ERR_ARG;
    }
    if (k > 0u && (a == NULL || tau == NULL || lda < k)) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !check_mat_overflow(m, nrhs, ldc, sizeof(double)) ||
        (k > 0u && !check_mat_overflow(m, k, lda, sizeof(double)))) {
        return BM_ERR_RANGE;
    }
    if (k == 0u) {
        return BM_OK;
    }

    const size_t nb = choose_qr_nb_f64(m, k);
    const double flops = 2.0 * (double)m * (double)nrhs * (double)k;
    const uint32_t eff_th = (threads == 1u || flops < 1.5e7) ? 1u : threads;

    const size_t t_bytes = round_up_sz(nb * nb * sizeof(double), 128u);
    const size_t ldw = round_up_sz(nrhs, 16u);
    const size_t w_bytes = round_up_sz(2u * nb * ldw * sizeof(double), 128u);
    size_t sc_need = t_bytes + w_bytes + (8u << 20);
    size_t sc_bytes = 0u;
    void *sc = qr_scratch_acquire(sc_need, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    double *t_mat = (double *)sc;
    void *wy_sc = (uint8_t *)sc + t_bytes;
    const size_t wy_sc_bytes = sc_bytes > t_bytes ? sc_bytes - t_bytes : 0u;

    bm_status st = BM_OK;
    if (trans == BM_QR_TRANS) {
        for (size_t p = 0u; p < (size_t)k; p += nb) {
            const size_t jb = (size_t)k - p < nb ? (size_t)k - p : nb;
            const size_t rows = (size_t)m - p;
            st = larft_f64(rows, jb, a + p * (size_t)lda + p, lda, tau + p,
                           t_mat, jb, eff_th, wy_sc, wy_sc_bytes);
            if (st != BM_OK) {
                break;
            }
            st = apply_wy_f64(BM_QR_TRANS, rows, nrhs, jb,
                              a + p * (size_t)lda + p, lda, t_mat, jb,
                              c + p * (size_t)ldc, ldc, eff_th, wy_sc,
                              wy_sc_bytes);
            if (st != BM_OK) {
                break;
            }
        }
    } else {
        const size_t last = (((size_t)k - 1u) / nb) * nb;
        for (size_t p = last;; p -= nb) {
            const size_t jb = (size_t)k - p < nb ? (size_t)k - p : nb;
            const size_t rows = (size_t)m - p;
            st = larft_f64(rows, jb, a + p * (size_t)lda + p, lda, tau + p,
                           t_mat, jb, eff_th, wy_sc, wy_sc_bytes);
            if (st != BM_OK) {
                break;
            }
            st = apply_wy_f64(BM_QR_NO_TRANS, rows, nrhs, jb,
                              a + p * (size_t)lda + p, lda, t_mat, jb,
                              c + p * (size_t)ldc, ldc, eff_th, wy_sc,
                              wy_sc_bytes);
            if (st != BM_OK || p == 0u) {
                break;
            }
        }
    }

    qr_scratch_release(sc, sc_bytes);
    return st;
}

bm_status bm_cpu_qr_sormqr(bm_qr_trans trans, uint32_t m, uint32_t nrhs,
                           uint32_t k, const float *a, uint32_t lda,
                           const float *tau, float *c, uint32_t ldc,
                           uint32_t threads)
{
    if ((trans != BM_QR_NO_TRANS && trans != BM_QR_TRANS) || m == 0u ||
        nrhs == 0u || k > m || c == NULL || ldc < nrhs) {
        return BM_ERR_ARG;
    }
    if (k > 0u && (a == NULL || tau == NULL || lda < k)) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !check_mat_overflow(m, nrhs, ldc, sizeof(float)) ||
        (k > 0u && !check_mat_overflow(m, k, lda, sizeof(float)))) {
        return BM_ERR_RANGE;
    }
    if (k == 0u) {
        return BM_OK;
    }

    const size_t nb = choose_qr_nb_f32(m, k);
    const double flops = 2.0 * (double)m * (double)nrhs * (double)k;
    const uint32_t eff_th = (threads == 1u || flops < 3.0e7) ? 1u : threads;

    const size_t t_bytes = round_up_sz(nb * nb * sizeof(float), 128u);
    const size_t ldw = round_up_sz(nrhs, 16u);
    const size_t w_bytes = round_up_sz(2u * nb * ldw * sizeof(float), 128u);
    size_t sc_need = t_bytes + w_bytes + (8u << 20);
    size_t sc_bytes = 0u;
    void *sc = qr_scratch_acquire(sc_need, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    float *t_mat = (float *)sc;
    void *wy_sc = (uint8_t *)sc + t_bytes;
    const size_t wy_sc_bytes = sc_bytes > t_bytes ? sc_bytes - t_bytes : 0u;

    bm_status st = BM_OK;
    if (trans == BM_QR_TRANS) {
        for (size_t p = 0u; p < (size_t)k; p += nb) {
            const size_t jb = (size_t)k - p < nb ? (size_t)k - p : nb;
            const size_t rows = (size_t)m - p;
            st = larft_f32(rows, jb, a + p * (size_t)lda + p, lda, tau + p,
                           t_mat, jb, eff_th, wy_sc, wy_sc_bytes);
            if (st != BM_OK) {
                break;
            }
            st = apply_wy_f32(BM_QR_TRANS, rows, nrhs, jb,
                              a + p * (size_t)lda + p, lda, t_mat, jb,
                              c + p * (size_t)ldc, ldc, eff_th, wy_sc,
                              wy_sc_bytes);
            if (st != BM_OK) {
                break;
            }
        }
    } else {
        const size_t last = (((size_t)k - 1u) / nb) * nb;
        for (size_t p = last;; p -= nb) {
            const size_t jb = (size_t)k - p < nb ? (size_t)k - p : nb;
            const size_t rows = (size_t)m - p;
            st = larft_f32(rows, jb, a + p * (size_t)lda + p, lda, tau + p,
                           t_mat, jb, eff_th, wy_sc, wy_sc_bytes);
            if (st != BM_OK) {
                break;
            }
            st = apply_wy_f32(BM_QR_NO_TRANS, rows, nrhs, jb,
                              a + p * (size_t)lda + p, lda, t_mat, jb,
                              c + p * (size_t)ldc, ldc, eff_th, wy_sc,
                              wy_sc_bytes);
            if (st != BM_OK || p == 0u) {
                break;
            }
        }
    }

    qr_scratch_release(sc, sc_bytes);
    return st;
}

// ---------------------------------------------------------------------------
// High-Throughput 10-Core NEON Blocked TPQRT for Communication-Avoiding TSQR
// ---------------------------------------------------------------------------

// C[m][n] += A[m][k] * B[n][k]^T (small L1-resident NEON 4x4 micro-kernel)
static void neon_gemm_nt_add_f64(size_t m, size_t n, size_t k, const double *a,
                                 size_t lda, const double *b, size_t ldb,
                                 double *c, size_t ldc)
{
    size_t i = 0u;
    for (; i + 4u <= m; i += 4u) {
        const double *a0 = a + (i + 0u) * lda;
        const double *a1 = a + (i + 1u) * lda;
        const double *a2 = a + (i + 2u) * lda;
        const double *a3 = a + (i + 3u) * lda;
        size_t j = 0u;
        for (; j + 4u <= n; j += 4u) {
            const double *b0 = b + (j + 0u) * ldb;
            const double *b1 = b + (j + 1u) * ldb;
            const double *b2 = b + (j + 2u) * ldb;
            const double *b3 = b + (j + 3u) * ldb;
            float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0);
            float64x2_t c02 = vdupq_n_f64(0.0), c03 = vdupq_n_f64(0.0);
            float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0);
            float64x2_t c12 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0);
            float64x2_t c20 = vdupq_n_f64(0.0), c21 = vdupq_n_f64(0.0);
            float64x2_t c22 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0);
            float64x2_t c30 = vdupq_n_f64(0.0), c31 = vdupq_n_f64(0.0);
            float64x2_t c32 = vdupq_n_f64(0.0), c33 = vdupq_n_f64(0.0);
            size_t p = 0u;
            for (; p + 2u <= k; p += 2u) {
                float64x2_t va0 = vld1q_f64(a0 + p), va1 = vld1q_f64(a1 + p);
                float64x2_t va2 = vld1q_f64(a2 + p), va3 = vld1q_f64(a3 + p);
                float64x2_t vb0 = vld1q_f64(b0 + p), vb1 = vld1q_f64(b1 + p);
                float64x2_t vb2 = vld1q_f64(b2 + p), vb3 = vld1q_f64(b3 + p);
                c00 = vfmaq_f64(c00, va0, vb0); c01 = vfmaq_f64(c01, va0, vb1);
                c02 = vfmaq_f64(c02, va0, vb2); c03 = vfmaq_f64(c03, va0, vb3);
                c10 = vfmaq_f64(c10, va1, vb0); c11 = vfmaq_f64(c11, va1, vb1);
                c12 = vfmaq_f64(c12, va1, vb2); c13 = vfmaq_f64(c13, va1, vb3);
                c20 = vfmaq_f64(c20, va2, vb0); c21 = vfmaq_f64(c21, va2, vb1);
                c22 = vfmaq_f64(c22, va2, vb2); c23 = vfmaq_f64(c23, va2, vb3);
                c30 = vfmaq_f64(c30, va3, vb0); c31 = vfmaq_f64(c31, va3, vb1);
                c32 = vfmaq_f64(c32, va3, vb2); c33 = vfmaq_f64(c33, va3, vb3);
            }
            double s00 = vaddvq_f64(c00), s01 = vaddvq_f64(c01), s02 = vaddvq_f64(c02), s03 = vaddvq_f64(c03);
            double s10 = vaddvq_f64(c10), s11 = vaddvq_f64(c11), s12 = vaddvq_f64(c12), s13 = vaddvq_f64(c13);
            double s20 = vaddvq_f64(c20), s21 = vaddvq_f64(c21), s22 = vaddvq_f64(c22), s23 = vaddvq_f64(c23);
            double s30 = vaddvq_f64(c30), s31 = vaddvq_f64(c31), s32 = vaddvq_f64(c32), s33 = vaddvq_f64(c33);
            for (; p < k; p++) {
                s00 += a0[p]*b0[p]; s01 += a0[p]*b1[p]; s02 += a0[p]*b2[p]; s03 += a0[p]*b3[p];
                s10 += a1[p]*b0[p]; s11 += a1[p]*b1[p]; s12 += a1[p]*b2[p]; s13 += a1[p]*b3[p];
                s20 += a2[p]*b0[p]; s21 += a2[p]*b1[p]; s22 += a2[p]*b2[p]; s23 += a2[p]*b3[p];
                s30 += a3[p]*b0[p]; s31 += a3[p]*b1[p]; s32 += a3[p]*b2[p]; s33 += a3[p]*b3[p];
            }
            c[(i+0u)*ldc + j+0u] += s00; c[(i+0u)*ldc + j+1u] += s01; c[(i+0u)*ldc + j+2u] += s02; c[(i+0u)*ldc + j+3u] += s03;
            c[(i+1u)*ldc + j+0u] += s10; c[(i+1u)*ldc + j+1u] += s11; c[(i+1u)*ldc + j+2u] += s12; c[(i+1u)*ldc + j+3u] += s13;
            c[(i+2u)*ldc + j+0u] += s20; c[(i+2u)*ldc + j+1u] += s21; c[(i+2u)*ldc + j+2u] += s22; c[(i+2u)*ldc + j+3u] += s23;
            c[(i+3u)*ldc + j+0u] += s30; c[(i+3u)*ldc + j+1u] += s31; c[(i+3u)*ldc + j+2u] += s32; c[(i+3u)*ldc + j+3u] += s33;
        }
        for (; j < n; j++) {
            const double *bj = b + j * ldb;
            c[(i + 0u) * ldc + j] += neon_dot_f64(a0, bj, k);
            c[(i + 1u) * ldc + j] += neon_dot_f64(a1, bj, k);
            c[(i + 2u) * ldc + j] += neon_dot_f64(a2, bj, k);
            c[(i + 3u) * ldc + j] += neon_dot_f64(a3, bj, k);
        }
    }
    for (; i < m; i++) {
        const double *ai = a + i * lda;
        for (size_t j = 0u; j < n; j++) {
            c[i * ldc + j] += neon_dot_f64(ai, b + j * ldb, k);
        }
    }
}

// C[m][n] -= A[m][k] * B[k][n] (L1-resident NEON 4x8 outer-product tile)
static void neon_gemm_nn_sub_f64(size_t m, size_t n, size_t k, const double *a,
                                 size_t lda, const double *b, size_t ldb,
                                 double *c, size_t ldc)
{
    size_t i = 0u;
    for (; i + 4u <= m; i += 4u) {
        const double *a0 = a + (i + 0u) * lda;
        const double *a1 = a + (i + 1u) * lda;
        const double *a2 = a + (i + 2u) * lda;
        const double *a3 = a + (i + 3u) * lda;
        double *c0 = c + (i + 0u) * ldc;
        double *c1 = c + (i + 1u) * ldc;
        double *c2 = c + (i + 2u) * ldc;
        double *c3 = c + (i + 3u) * ldc;
        size_t j = 0u;
        for (; j + 8u <= n; j += 8u) {
            float64x2_t r00 = vld1q_f64(c0+j+0u), r01 = vld1q_f64(c0+j+2u), r02 = vld1q_f64(c0+j+4u), r03 = vld1q_f64(c0+j+6u);
            float64x2_t r10 = vld1q_f64(c1+j+0u), r11 = vld1q_f64(c1+j+2u), r12 = vld1q_f64(c1+j+4u), r13 = vld1q_f64(c1+j+6u);
            float64x2_t r20 = vld1q_f64(c2+j+0u), r21 = vld1q_f64(c2+j+2u), r22 = vld1q_f64(c2+j+4u), r23 = vld1q_f64(c2+j+6u);
            float64x2_t r30 = vld1q_f64(c3+j+0u), r31 = vld1q_f64(c3+j+2u), r32 = vld1q_f64(c3+j+4u), r33 = vld1q_f64(c3+j+6u);
            for (size_t p = 0u; p < k; p++) {
                const double *bp = b + p * ldb + j;
                float64x2_t b0 = vld1q_f64(bp+0u), b1 = vld1q_f64(bp+2u), b2 = vld1q_f64(bp+4u), b3 = vld1q_f64(bp+6u);
                const double x0 = a0[p], x1 = a1[p], x2 = a2[p], x3 = a3[p];
                r00 = vfmsq_n_f64(r00, b0, x0); r01 = vfmsq_n_f64(r01, b1, x0); r02 = vfmsq_n_f64(r02, b2, x0); r03 = vfmsq_n_f64(r03, b3, x0);
                r10 = vfmsq_n_f64(r10, b0, x1); r11 = vfmsq_n_f64(r11, b1, x1); r12 = vfmsq_n_f64(r12, b2, x1); r13 = vfmsq_n_f64(r13, b3, x1);
                r20 = vfmsq_n_f64(r20, b0, x2); r21 = vfmsq_n_f64(r21, b1, x2); r22 = vfmsq_n_f64(r22, b2, x2); r23 = vfmsq_n_f64(r23, b3, x2);
                r30 = vfmsq_n_f64(r30, b0, x3); r31 = vfmsq_n_f64(r31, b1, x3); r32 = vfmsq_n_f64(r32, b2, x3); r33 = vfmsq_n_f64(r33, b3, x3);
            }
            vst1q_f64(c0+j+0u, r00); vst1q_f64(c0+j+2u, r01); vst1q_f64(c0+j+4u, r02); vst1q_f64(c0+j+6u, r03);
            vst1q_f64(c1+j+0u, r10); vst1q_f64(c1+j+2u, r11); vst1q_f64(c1+j+4u, r12); vst1q_f64(c1+j+6u, r13);
            vst1q_f64(c2+j+0u, r20); vst1q_f64(c2+j+2u, r21); vst1q_f64(c2+j+4u, r22); vst1q_f64(c2+j+6u, r23);
            vst1q_f64(c3+j+0u, r30); vst1q_f64(c3+j+2u, r31); vst1q_f64(c3+j+4u, r32); vst1q_f64(c3+j+6u, r33);
        }
        for (; j < n; j++) {
            double s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
            for (size_t p = 0u; p < k; p++) {
                const double bv = b[p * ldb + j];
                s0 -= a0[p] * bv; s1 -= a1[p] * bv; s2 -= a2[p] * bv; s3 -= a3[p] * bv;
            }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }
    for (; i < m; i++) {
        const double *ai = a + i * lda;
        double *ci = c + i * ldc;
        for (size_t p = 0u; p < k; p++) {
            neon_axpy_f64(ci, b + p * ldb, n, -ai[p]);
        }
    }
}

static void neon_gemm_nt_add_f32(size_t m, size_t n, size_t k, const float *a,
                                 size_t lda, const float *b, size_t ldb,
                                 float *c, size_t ldc)
{
    size_t i = 0u;
    for (; i + 4u <= m; i += 4u) {
        const float *a0 = a + (i + 0u) * lda;
        const float *a1 = a + (i + 1u) * lda;
        const float *a2 = a + (i + 2u) * lda;
        const float *a3 = a + (i + 3u) * lda;
        size_t j = 0u;
        for (; j + 4u <= n; j += 4u) {
            const float *b0 = b + (j + 0u) * ldb;
            const float *b1 = b + (j + 1u) * ldb;
            const float *b2 = b + (j + 2u) * ldb;
            const float *b3 = b + (j + 3u) * ldb;
            float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
            float32x4_t c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
            float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
            float32x4_t c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
            float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
            float32x4_t c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
            float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
            float32x4_t c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
            size_t p = 0u;
            for (; p + 4u <= k; p += 4u) {
                float32x4_t va0 = vld1q_f32(a0 + p), va1 = vld1q_f32(a1 + p);
                float32x4_t va2 = vld1q_f32(a2 + p), va3 = vld1q_f32(a3 + p);
                float32x4_t vb0 = vld1q_f32(b0 + p), vb1 = vld1q_f32(b1 + p);
                float32x4_t vb2 = vld1q_f32(b2 + p), vb3 = vld1q_f32(b3 + p);
                c00 = vfmaq_f32(c00, va0, vb0); c01 = vfmaq_f32(c01, va0, vb1);
                c02 = vfmaq_f32(c02, va0, vb2); c03 = vfmaq_f32(c03, va0, vb3);
                c10 = vfmaq_f32(c10, va1, vb0); c11 = vfmaq_f32(c11, va1, vb1);
                c12 = vfmaq_f32(c12, va1, vb2); c13 = vfmaq_f32(c13, va1, vb3);
                c20 = vfmaq_f32(c20, va2, vb0); c21 = vfmaq_f32(c21, va2, vb1);
                c22 = vfmaq_f32(c22, va2, vb2); c23 = vfmaq_f32(c23, va2, vb3);
                c30 = vfmaq_f32(c30, va3, vb0); c31 = vfmaq_f32(c31, va3, vb1);
                c32 = vfmaq_f32(c32, va3, vb2); c33 = vfmaq_f32(c33, va3, vb3);
            }
            float s00 = vaddvq_f32(c00), s01 = vaddvq_f32(c01), s02 = vaddvq_f32(c02), s03 = vaddvq_f32(c03);
            float s10 = vaddvq_f32(c10), s11 = vaddvq_f32(c11), s12 = vaddvq_f32(c12), s13 = vaddvq_f32(c13);
            float s20 = vaddvq_f32(c20), s21 = vaddvq_f32(c21), s22 = vaddvq_f32(c22), s23 = vaddvq_f32(c23);
            float s30 = vaddvq_f32(c30), s31 = vaddvq_f32(c31), s32 = vaddvq_f32(c32), s33 = vaddvq_f32(c33);
            for (; p < k; p++) {
                s00 += a0[p]*b0[p]; s01 += a0[p]*b1[p]; s02 += a0[p]*b2[p]; s03 += a0[p]*b3[p];
                s10 += a1[p]*b0[p]; s11 += a1[p]*b1[p]; s12 += a1[p]*b2[p]; s13 += a1[p]*b3[p];
                s20 += a2[p]*b0[p]; s21 += a2[p]*b1[p]; s22 += a2[p]*b2[p]; s23 += a2[p]*b3[p];
                s30 += a3[p]*b0[p]; s31 += a3[p]*b1[p]; s32 += a3[p]*b2[p]; s33 += a3[p]*b3[p];
            }
            c[(i+0u)*ldc + j+0u] += s00; c[(i+0u)*ldc + j+1u] += s01; c[(i+0u)*ldc + j+2u] += s02; c[(i+0u)*ldc + j+3u] += s03;
            c[(i+1u)*ldc + j+0u] += s10; c[(i+1u)*ldc + j+1u] += s11; c[(i+1u)*ldc + j+2u] += s12; c[(i+1u)*ldc + j+3u] += s13;
            c[(i+2u)*ldc + j+0u] += s20; c[(i+2u)*ldc + j+1u] += s21; c[(i+2u)*ldc + j+2u] += s22; c[(i+2u)*ldc + j+3u] += s23;
            c[(i+3u)*ldc + j+0u] += s30; c[(i+3u)*ldc + j+1u] += s31; c[(i+3u)*ldc + j+2u] += s32; c[(i+3u)*ldc + j+3u] += s33;
        }
        for (; j < n; j++) {
            const float *bj = b + j * ldb;
            c[(i + 0u) * ldc + j] += neon_dot_f32(a0, bj, k);
            c[(i + 1u) * ldc + j] += neon_dot_f32(a1, bj, k);
            c[(i + 2u) * ldc + j] += neon_dot_f32(a2, bj, k);
            c[(i + 3u) * ldc + j] += neon_dot_f32(a3, bj, k);
        }
    }
    for (; i < m; i++) {
        const float *ai = a + i * lda;
        for (size_t j = 0u; j < n; j++) {
            c[i * ldc + j] += neon_dot_f32(ai, b + j * ldb, k);
        }
    }
}

static void neon_gemm_nn_sub_f32(size_t m, size_t n, size_t k, const float *a,
                                 size_t lda, const float *b, size_t ldb,
                                 float *c, size_t ldc)
{
    size_t i = 0u;
    for (; i + 4u <= m; i += 4u) {
        const float *a0 = a + (i + 0u) * lda;
        const float *a1 = a + (i + 1u) * lda;
        const float *a2 = a + (i + 2u) * lda;
        const float *a3 = a + (i + 3u) * lda;
        float *c0 = c + (i + 0u) * ldc;
        float *c1 = c + (i + 1u) * ldc;
        float *c2 = c + (i + 2u) * ldc;
        float *c3 = c + (i + 3u) * ldc;
        size_t j = 0u;
        for (; j + 16u <= n; j += 16u) {
            float32x4_t r00 = vld1q_f32(c0+j+0u), r01 = vld1q_f32(c0+j+4u), r02 = vld1q_f32(c0+j+8u), r03 = vld1q_f32(c0+j+12u);
            float32x4_t r10 = vld1q_f32(c1+j+0u), r11 = vld1q_f32(c1+j+4u), r12 = vld1q_f32(c1+j+8u), r13 = vld1q_f32(c1+j+12u);
            float32x4_t r20 = vld1q_f32(c2+j+0u), r21 = vld1q_f32(c2+j+4u), r22 = vld1q_f32(c2+j+8u), r23 = vld1q_f32(c2+j+12u);
            float32x4_t r30 = vld1q_f32(c3+j+0u), r31 = vld1q_f32(c3+j+4u), r32 = vld1q_f32(c3+j+8u), r33 = vld1q_f32(c3+j+12u);
            for (size_t p = 0u; p < k; p++) {
                const float *bp = b + p * ldb + j;
                float32x4_t b0 = vld1q_f32(bp+0u), b1 = vld1q_f32(bp+4u), b2 = vld1q_f32(bp+8u), b3 = vld1q_f32(bp+12u);
                const float x0 = a0[p], x1 = a1[p], x2 = a2[p], x3 = a3[p];
                r00 = vfmsq_n_f32(r00, b0, x0); r01 = vfmsq_n_f32(r01, b1, x0); r02 = vfmsq_n_f32(r02, b2, x0); r03 = vfmsq_n_f32(r03, b3, x0);
                r10 = vfmsq_n_f32(r10, b0, x1); r11 = vfmsq_n_f32(r11, b1, x1); r12 = vfmsq_n_f32(r12, b2, x1); r13 = vfmsq_n_f32(r13, b3, x1);
                r20 = vfmsq_n_f32(r20, b0, x2); r21 = vfmsq_n_f32(r21, b1, x2); r22 = vfmsq_n_f32(r22, b2, x2); r23 = vfmsq_n_f32(r23, b3, x2);
                r30 = vfmsq_n_f32(r30, b0, x3); r31 = vfmsq_n_f32(r31, b1, x3); r32 = vfmsq_n_f32(r32, b2, x3); r33 = vfmsq_n_f32(r33, b3, x3);
            }
            vst1q_f32(c0+j+0u, r00); vst1q_f32(c0+j+4u, r01); vst1q_f32(c0+j+8u, r02); vst1q_f32(c0+j+12u, r03);
            vst1q_f32(c1+j+0u, r10); vst1q_f32(c1+j+4u, r11); vst1q_f32(c1+j+8u, r12); vst1q_f32(c1+j+12u, r13);
            vst1q_f32(c2+j+0u, r20); vst1q_f32(c2+j+4u, r21); vst1q_f32(c2+j+8u, r22); vst1q_f32(c2+j+12u, r23);
            vst1q_f32(c3+j+0u, r30); vst1q_f32(c3+j+4u, r31); vst1q_f32(c3+j+8u, r32); vst1q_f32(c3+j+12u, r33);
        }
        for (; j < n; j++) {
            float s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
            for (size_t p = 0u; p < k; p++) {
                const float bv = b[p * ldb + j];
                s0 -= a0[p] * bv; s1 -= a1[p] * bv; s2 -= a2[p] * bv; s3 -= a3[p] * bv;
            }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }
    for (; i < m; i++) {
        const float *ai = a + i * lda;
        float *ci = c + i * ldc;
        for (size_t p = 0u; p < k; p++) {
            neon_axpy_f32(ci, b + p * ldb, n, -ai[p]);
        }
    }
}

// Blocked TPQRT update of upper-triangular R (n x tot_c, stride ldr) stacked
// above dense column-major Bcol (tot_c x mb, stride ldb_col), applying the
// exact orthogonal reflections to all tot_c = n + nrhs columns.
static void tpqrt_block_f64(size_t n, size_t tot_c, size_t mb, double *r_mat,
                            size_t ldr, double *bcol, size_t ldb_col,
                            double *z_buf)
{
    const size_t nb = 16u;
    double t_mat[16][16];
    for (size_t j0 = 0u; j0 < n; j0 += nb) {
        const size_t jb = n - j0 < nb ? n - j0 : nb;
        for (size_t i = 0u; i < jb; i++) {
            memset(t_mat[i], 0, jb * sizeof(double));
        }
        // Factor jb columns of [R[j0..j0+jb, j0..j0+jb]; Bcol[j0..j0+jb, 0..mb)]
        for (size_t c = 0u; c < jb; c++) {
            const size_t col = j0 + c;
            double *w = bcol + col * ldb_col;
            double tau_c = 0.0;
            larfg_f64(mb, r_mat + col * ldr + col, w, &tau_c);
            t_mat[c][c] = tau_c;
            if (tau_c == 0.0) {
                continue;
            }
            // Update remaining columns inside the jb-wide panel
            for (size_t cc = c + 1u; cc < jb; cc++) {
                const size_t gcol = j0 + cc;
                double *bc = bcol + gcol * ldb_col;
                double d = r_mat[col * ldr + gcol] + neon_dot_f64(w, bc, mb);
                d = -tau_c * d;
                r_mat[col * ldr + gcol] += d;
                neon_axpy_f64(bc, w, mb, d);
            }
            // Build column c of upper-triangular T (v_prev^T v_c == w_prev^T w)
            double dot_v[16];
            for (size_t prev = 0u; prev < c; prev++) {
                dot_v[prev] =
                    neon_dot_f64(bcol + (j0 + prev) * ldb_col, w, mb);
            }
            for (size_t r = 0u; r < c; r++) {
                double s = 0.0;
                for (size_t q = r; q < c; q++) {
                    s += t_mat[r][q] * dot_v[q];
                }
                t_mat[r][c] = -tau_c * s;
            }
        }

        const size_t c_start = j0 + jb;
        if (c_start < tot_c) {
            const size_t rem_c = tot_c - c_start;
            double *z1 = z_buf;
            double *z2 = z_buf + rem_c * nb;
            // Z1[rem_c][jb] = R[j0..j0+jb, c_start..tot_c]^T + B2 * W^T
            for (size_t cc = 0u; cc < rem_c; cc++) {
                double *zr = z1 + cc * nb;
                for (size_t i = 0u; i < jb; i++) {
                    zr[i] = r_mat[(j0 + i) * ldr + (c_start + cc)];
                }
            }
            neon_gemm_nt_add_f64(rem_c, jb, mb, bcol + c_start * ldb_col,
                                 ldb_col, bcol + j0 * ldb_col, ldb_col, z1, nb);
            // Z2[rem_c][jb] = Z1 * T
            for (size_t cc = 0u; cc < rem_c; cc++) {
                const double *z1r = z1 + cc * nb;
                double *z2r = z2 + cc * nb;
                for (size_t i = 0u; i < jb; i++) {
                    double s = 0.0;
                    for (size_t q = 0u; q <= i; q++) {
                        s += z1r[q] * t_mat[q][i];
                    }
                    z2r[i] = s;
                    r_mat[(j0 + i) * ldr + (c_start + cc)] -= s;
                }
            }
            // B2[rem_c][mb] -= Z2[rem_c][jb] * W[jb][mb]
            neon_gemm_nn_sub_f64(rem_c, mb, jb, z2, nb, bcol + j0 * ldb_col,
                                 ldb_col, bcol + c_start * ldb_col, ldb_col);
        }
    }
}

static void tpqrt_block_f32(size_t n, size_t tot_c, size_t mb, float *r_mat,
                            size_t ldr, float *bcol, size_t ldb_col,
                            float *z_buf)
{
    const size_t nb = 16u;
    float t_mat[16][16];
    for (size_t j0 = 0u; j0 < n; j0 += nb) {
        const size_t jb = n - j0 < nb ? n - j0 : nb;
        for (size_t i = 0u; i < jb; i++) {
            memset(t_mat[i], 0, jb * sizeof(float));
        }
        for (size_t c = 0u; c < jb; c++) {
            const size_t col = j0 + c;
            float *w = bcol + col * ldb_col;
            float tau_c = 0.0f;
            larfg_f32(mb, r_mat + col * ldr + col, w, &tau_c);
            t_mat[c][c] = tau_c;
            if (tau_c == 0.0f) {
                continue;
            }
            for (size_t cc = c + 1u; cc < jb; cc++) {
                const size_t gcol = j0 + cc;
                float *bc = bcol + gcol * ldb_col;
                float d = r_mat[col * ldr + gcol] + neon_dot_f32(w, bc, mb);
                d = -tau_c * d;
                r_mat[col * ldr + gcol] += d;
                neon_axpy_f32(bc, w, mb, d);
            }
            float dot_v[16];
            for (size_t prev = 0u; prev < c; prev++) {
                dot_v[prev] =
                    neon_dot_f32(bcol + (j0 + prev) * ldb_col, w, mb);
            }
            for (size_t r = 0u; r < c; r++) {
                float s = 0.0f;
                for (size_t q = r; q < c; q++) {
                    s += t_mat[r][q] * dot_v[q];
                }
                t_mat[r][c] = -tau_c * s;
            }
        }

        const size_t c_start = j0 + jb;
        if (c_start < tot_c) {
            const size_t rem_c = tot_c - c_start;
            float *z1 = z_buf;
            float *z2 = z_buf + rem_c * nb;
            for (size_t cc = 0u; cc < rem_c; cc++) {
                float *zr = z1 + cc * nb;
                for (size_t i = 0u; i < jb; i++) {
                    zr[i] = r_mat[(j0 + i) * ldr + (c_start + cc)];
                }
            }
            neon_gemm_nt_add_f32(rem_c, jb, mb, bcol + c_start * ldb_col,
                                 ldb_col, bcol + j0 * ldb_col, ldb_col, z1, nb);
            for (size_t cc = 0u; cc < rem_c; cc++) {
                const float *z1r = z1 + cc * nb;
                float *z2r = z2 + cc * nb;
                for (size_t i = 0u; i < jb; i++) {
                    float s = 0.0f;
                    for (size_t q = 0u; q <= i; q++) {
                        s += z1r[q] * t_mat[q][i];
                    }
                    z2r[i] = s;
                    r_mat[(j0 + i) * ldr + (c_start + cc)] -= s;
                }
            }
            neon_gemm_nn_sub_f32(rem_c, mb, jb, z2, nb, bcol + j0 * ldb_col,
                                 ldb_col, bcol + c_start * ldb_col, ldb_col);
        }
    }
}

typedef struct {
    const double *a, *b;
    size_t m, n, nrhs, lda, ldb;
    size_t tot_c, ldr, tile_m, ldb_col;
    double *leaf_r;
    double *ws_base;
    size_t ws_stride;
    uint32_t parts;
} tsqr_leaf_f64_ctx;

static void tsqr_leaf_f64_worker(void *vctx, uint32_t idx)
{
    tsqr_leaf_f64_ctx *ctx = (tsqr_leaf_f64_ctx *)vctx;
    const size_t r0 = (ctx->m * idx) / ctx->parts;
    const size_t r1 = (ctx->m * (idx + 1u)) / ctx->parts;
    const size_t n = ctx->n;
    const size_t nrhs = ctx->nrhs;
    const size_t tot_c = ctx->tot_c;
    const size_t ldr = ctx->ldr;
    const size_t ldb_col = ctx->ldb_col;
    double *rm = ctx->leaf_r + (size_t)idx * n * ldr;
    for (size_t i = 0u; i < n; i++) {
        memset(rm + i * ldr, 0, tot_c * sizeof(double));
    }
    double *bcol = ctx->ws_base + (size_t)idx * ctx->ws_stride;
    double *zbuf = bcol + tot_c * ldb_col;

    for (size_t row = r0; row < r1; row += ctx->tile_m) {
        const size_t mb = r1 - row < ctx->tile_m ? r1 - row : ctx->tile_m;
        // Transpose A[row..row+mb, 0..n) into bcol[0..n, 0..mb)
        size_t i = 0u;
        for (; i + 2u <= mb; i += 2u) {
            const double *a0 = ctx->a + (row + i) * ctx->lda;
            const double *a1 = ctx->a + (row + i + 1u) * ctx->lda;
            size_t j = 0u;
            for (; j + 2u <= n; j += 2u) {
                float64x2_t v0 = vld1q_f64(a0 + j);
                float64x2_t v1 = vld1q_f64(a1 + j);
                vst1q_f64(bcol + j * ldb_col + i, vtrn1q_f64(v0, v1));
                vst1q_f64(bcol + (j + 1u) * ldb_col + i, vtrn2q_f64(v0, v1));
            }
            for (; j < n; j++) {
                bcol[j * ldb_col + i] = a0[j];
                bcol[j * ldb_col + i + 1u] = a1[j];
            }
        }
        if (i < mb) {
            const double *a0 = ctx->a + (row + i) * ctx->lda;
            for (size_t j = 0u; j < n; j++) {
                bcol[j * ldb_col + i] = a0[j];
            }
        }
        if (nrhs > 0u) {
            i = 0u;
            for (; i + 2u <= mb; i += 2u) {
                const double *b0 = ctx->b + (row + i) * ctx->ldb;
                const double *b1 = ctx->b + (row + i + 1u) * ctx->ldb;
                size_t j = 0u;
                for (; j + 2u <= nrhs; j += 2u) {
                    float64x2_t v0 = vld1q_f64(b0 + j);
                    float64x2_t v1 = vld1q_f64(b1 + j);
                    vst1q_f64(bcol + (n + j) * ldb_col + i, vtrn1q_f64(v0, v1));
                    vst1q_f64(bcol + (n + j + 1u) * ldb_col + i,
                              vtrn2q_f64(v0, v1));
                }
                for (; j < nrhs; j++) {
                    bcol[(n + j) * ldb_col + i] = b0[j];
                    bcol[(n + j) * ldb_col + i + 1u] = b1[j];
                }
            }
            if (i < mb) {
                const double *b0 = ctx->b + (row + i) * ctx->ldb;
                for (size_t j = 0u; j < nrhs; j++) {
                    bcol[(n + j) * ldb_col + i] = b0[j];
                }
            }
        }
        tpqrt_block_f64(n, tot_c, mb, rm, ldr, bcol, ldb_col, zbuf);
    }
}

typedef struct {
    const float *a, *b;
    size_t m, n, nrhs, lda, ldb;
    size_t tot_c, ldr, tile_m, ldb_col;
    float *leaf_r;
    float *ws_base;
    size_t ws_stride;
    uint32_t parts;
} tsqr_leaf_f32_ctx;

static void tsqr_leaf_f32_worker(void *vctx, uint32_t idx)
{
    tsqr_leaf_f32_ctx *ctx = (tsqr_leaf_f32_ctx *)vctx;
    const size_t r0 = (ctx->m * idx) / ctx->parts;
    const size_t r1 = (ctx->m * (idx + 1u)) / ctx->parts;
    const size_t n = ctx->n;
    const size_t nrhs = ctx->nrhs;
    const size_t tot_c = ctx->tot_c;
    const size_t ldr = ctx->ldr;
    const size_t ldb_col = ctx->ldb_col;
    float *rm = ctx->leaf_r + (size_t)idx * n * ldr;
    for (size_t i = 0u; i < n; i++) {
        memset(rm + i * ldr, 0, tot_c * sizeof(float));
    }
    float *bcol = ctx->ws_base + (size_t)idx * ctx->ws_stride;
    float *zbuf = bcol + tot_c * ldb_col;

    for (size_t row = r0; row < r1; row += ctx->tile_m) {
        const size_t mb = r1 - row < ctx->tile_m ? r1 - row : ctx->tile_m;
        size_t i = 0u;
        for (; i + 4u <= mb; i += 4u) {
            const float *a0 = ctx->a + (row + i + 0u) * ctx->lda;
            const float *a1 = ctx->a + (row + i + 1u) * ctx->lda;
            const float *a2 = ctx->a + (row + i + 2u) * ctx->lda;
            const float *a3 = ctx->a + (row + i + 3u) * ctx->lda;
            size_t j = 0u;
            for (; j + 4u <= n; j += 4u) {
                float32x4_t t0 = vtrn1q_f32(vld1q_f32(a0 + j), vld1q_f32(a1 + j));
                float32x4_t t1 = vtrn2q_f32(vld1q_f32(a0 + j), vld1q_f32(a1 + j));
                float32x4_t t2 = vtrn1q_f32(vld1q_f32(a2 + j), vld1q_f32(a3 + j));
                float32x4_t t3 = vtrn2q_f32(vld1q_f32(a2 + j), vld1q_f32(a3 + j));
                vst1q_f32(bcol + (j + 0u) * ldb_col + i,
                          vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
                vst1q_f32(bcol + (j + 1u) * ldb_col + i,
                          vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
                vst1q_f32(bcol + (j + 2u) * ldb_col + i,
                          vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
                vst1q_f32(bcol + (j + 3u) * ldb_col + i,
                          vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
            }
            for (; j < n; j++) {
                bcol[j * ldb_col + i + 0u] = a0[j];
                bcol[j * ldb_col + i + 1u] = a1[j];
                bcol[j * ldb_col + i + 2u] = a2[j];
                bcol[j * ldb_col + i + 3u] = a3[j];
            }
        }
        for (; i < mb; i++) {
            const float *a0 = ctx->a + (row + i) * ctx->lda;
            for (size_t j = 0u; j < n; j++) {
                bcol[j * ldb_col + i] = a0[j];
            }
        }
        if (nrhs > 0u) {
            i = 0u;
            for (; i < mb; i++) {
                const float *b0 = ctx->b + (row + i) * ctx->ldb;
                for (size_t j = 0u; j < nrhs; j++) {
                    bcol[(n + j) * ldb_col + i] = b0[j];
                }
            }
        }
        tpqrt_block_f32(n, tot_c, mb, rm, ldr, bcol, ldb_col, zbuf);
    }
}

typedef struct {
    double *leaf_r;
    double *ws_base;
    size_t n, tot_c, ldr, ldb_col, ws_stride;
    uint32_t active;
} tsqr_merge_f64_ctx;

static void tsqr_merge_f64_worker(void *vctx, uint32_t idx)
{
    tsqr_merge_f64_ctx *ctx = (tsqr_merge_f64_ctx *)vctx;
    const size_t n = ctx->n;
    const size_t tot_c = ctx->tot_c;
    const size_t ldr = ctx->ldr;
    const size_t ldb_col = ctx->ldb_col;
    double *r_top = ctx->leaf_r + (size_t)(2u * idx) * n * ldr;
    const double *r_bot = ctx->leaf_r + (size_t)(2u * idx + 1u) * n * ldr;
    double *bcol = ctx->ws_base + (size_t)idx * ctx->ws_stride;
    double *zbuf = bcol + tot_c * ldb_col;
    for (size_t j = 0u; j < tot_c; j++) {
        double *bc = bcol + j * ldb_col;
        for (size_t i = 0u; i < n; i++) {
            bc[i] = (j < n && i > j) ? 0.0 : r_bot[i * ldr + j];
        }
    }
    tpqrt_block_f64(n, tot_c, n, r_top, ldr, bcol, ldb_col, zbuf);
}

typedef struct {
    float *leaf_r;
    float *ws_base;
    size_t n, tot_c, ldr, ldb_col, ws_stride;
    uint32_t active;
} tsqr_merge_f32_ctx;

static void tsqr_merge_f32_worker(void *vctx, uint32_t idx)
{
    tsqr_merge_f32_ctx *ctx = (tsqr_merge_f32_ctx *)vctx;
    const size_t n = ctx->n;
    const size_t tot_c = ctx->tot_c;
    const size_t ldr = ctx->ldr;
    const size_t ldb_col = ctx->ldb_col;
    float *r_top = ctx->leaf_r + (size_t)(2u * idx) * n * ldr;
    const float *r_bot = ctx->leaf_r + (size_t)(2u * idx + 1u) * n * ldr;
    float *bcol = ctx->ws_base + (size_t)idx * ctx->ws_stride;
    float *zbuf = bcol + tot_c * ldb_col;
    for (size_t j = 0u; j < tot_c; j++) {
        float *bc = bcol + j * ldb_col;
        for (size_t i = 0u; i < n; i++) {
            bc[i] = (j < n && i > j) ? 0.0f : r_bot[i * ldr + j];
        }
    }
    tpqrt_block_f32(n, tot_c, n, r_top, ldr, bcol, ldb_col, zbuf);
}

// Core TSQR driver for n <= 256 (returns n x (n + nrhs) reduced [R | C] in
// out_rc with stride ld_out).
static bm_status tsqr_core_f64(size_t m, size_t n, size_t nrhs, const double *a,
                               size_t lda, const double *b, size_t ldb,
                               double *out_rc, size_t ld_out, uint32_t threads)
{
    const size_t tot_c = n + nrhs;
    const size_t ldr = round_up_sz(tot_c, 8u);
    const size_t tile_m = (n <= 64u) ? 256u : 512u;
    const size_t ldb_col = round_up_sz(tile_m > n ? tile_m : n, 8u) + 4u;
    uint32_t parts = clamp_threads(threads, perf_core_count());
    if (m < 2u * n || m < 512u || threads == 1u) {
        parts = 1u;
    } else if (m / parts < n) {
        parts = (uint32_t)(m / n);
        if (parts < 1u) {
            parts = 1u;
        }
    }

    const size_t ws_stride = round_up_sz(tot_c * ldb_col + 2u * tot_c * 16u, 16u);
    const size_t leaf_elems = round_up_sz((size_t)parts * n * ldr, 16u);
    const size_t ws_elems = (size_t)parts * ws_stride;
    const size_t need_bytes = (leaf_elems + ws_elems) * sizeof(double);
    size_t sc_bytes = 0u;
    void *sc = qr_scratch_acquire(need_bytes, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    double *leaf_r = (double *)sc;
    double *ws_base = leaf_r + leaf_elems;

    tsqr_leaf_f64_ctx lctx = {a,     b,      m,       n,         nrhs,
                              lda,   ldb,    tot_c,   ldr,       tile_m,
                              ldb_col, leaf_r, ws_base, ws_stride, parts};
    if (parts == 1u) {
        tsqr_leaf_f64_worker(&lctx, 0u);
    } else {
        bm_sme_pool_run(tsqr_leaf_f64_worker, &lctx, parts);
    }

    // Binary tree reduction across the P leaf R factors
    uint32_t active = parts;
    while (active > 1u) {
        const uint32_t pairs = active / 2u;
        tsqr_merge_f64_ctx mctx = {leaf_r,  ws_base,   n,      tot_c,
                                   ldr,     ldb_col,   ws_stride, active};
        if (pairs == 1u || threads == 1u) {
            for (uint32_t p = 0u; p < pairs; p++) {
                tsqr_merge_f64_worker(&mctx, p);
            }
        } else {
            bm_sme_pool_run(tsqr_merge_f64_worker, &mctx, pairs);
        }
        // Compact survivors [0, 2, 4, ...] into [0, 1, 2, ...]
        const uint32_t next_active = (active + 1u) / 2u;
        for (uint32_t k = 1u; k < next_active; k++) {
            const uint32_t src_idx = 2u * k;
            memmove(leaf_r + (size_t)k * n * ldr,
                    leaf_r + (size_t)src_idx * n * ldr,
                    n * ldr * sizeof(double));
        }
        active = next_active;
    }

    for (size_t i = 0u; i < n; i++) {
        memcpy(out_rc + i * ld_out, leaf_r + i * ldr, tot_c * sizeof(double));
    }
    qr_scratch_release(sc, sc_bytes);
    return BM_OK;
}

static bm_status tsqr_core_f32(size_t m, size_t n, size_t nrhs, const float *a,
                               size_t lda, const float *b, size_t ldb,
                               float *out_rc, size_t ld_out, uint32_t threads)
{
    const size_t tot_c = n + nrhs;
    const size_t ldr = round_up_sz(tot_c, 8u);
    const size_t tile_m = (n <= 64u) ? 256u : 512u;
    const size_t ldb_col = round_up_sz(tile_m > n ? tile_m : n, 8u) + 8u;
    uint32_t parts = clamp_threads(threads, perf_core_count());
    if (m < 2u * n || m < 512u || threads == 1u) {
        parts = 1u;
    } else if (m / parts < n) {
        parts = (uint32_t)(m / n);
        if (parts < 1u) {
            parts = 1u;
        }
    }

    const size_t ws_stride = round_up_sz(tot_c * ldb_col + 2u * tot_c * 16u, 16u);
    const size_t leaf_elems = round_up_sz((size_t)parts * n * ldr, 16u);
    const size_t ws_elems = (size_t)parts * ws_stride;
    const size_t need_bytes = (leaf_elems + ws_elems) * sizeof(float);
    size_t sc_bytes = 0u;
    void *sc = qr_scratch_acquire(need_bytes, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    float *leaf_r = (float *)sc;
    float *ws_base = leaf_r + leaf_elems;

    tsqr_leaf_f32_ctx lctx = {a,     b,      m,       n,         nrhs,
                              lda,   ldb,    tot_c,   ldr,       tile_m,
                              ldb_col, leaf_r, ws_base, ws_stride, parts};
    if (parts == 1u) {
        tsqr_leaf_f32_worker(&lctx, 0u);
    } else {
        bm_sme_pool_run(tsqr_leaf_f32_worker, &lctx, parts);
    }

    uint32_t active = parts;
    while (active > 1u) {
        const uint32_t pairs = active / 2u;
        tsqr_merge_f32_ctx mctx = {leaf_r,  ws_base,   n,      tot_c,
                                   ldr,     ldb_col,   ws_stride, active};
        if (pairs == 1u || threads == 1u) {
            for (uint32_t p = 0u; p < pairs; p++) {
                tsqr_merge_f32_worker(&mctx, p);
            }
        } else {
            bm_sme_pool_run(tsqr_merge_f32_worker, &mctx, pairs);
        }
        const uint32_t next_active = (active + 1u) / 2u;
        for (uint32_t k = 1u; k < next_active; k++) {
            const uint32_t src_idx = 2u * k;
            memmove(leaf_r + (size_t)k * n * ldr,
                    leaf_r + (size_t)src_idx * n * ldr,
                    n * ldr * sizeof(float));
        }
        active = next_active;
    }

    for (size_t i = 0u; i < n; i++) {
        memcpy(out_rc + i * ld_out, leaf_r + i * ldr, tot_c * sizeof(float));
    }
    qr_scratch_release(sc, sc_bytes);
    return BM_OK;
}

static void canonicalize_r_f64(size_t n, double *r, size_t ldr)
{
    for (size_t i = 0u; i < n; i++) {
        double *row = r + i * ldr;
        for (size_t j = 0u; j < i; j++) {
            row[j] = 0.0;
        }
        if (row[i] < 0.0) {
            for (size_t j = i; j < n; j++) {
                row[j] = -row[j];
            }
        }
    }
}

static void canonicalize_r_f32(size_t n, float *r, size_t ldr)
{
    for (size_t i = 0u; i < n; i++) {
        float *row = r + i * ldr;
        for (size_t j = 0u; j < i; j++) {
            row[j] = 0.0f;
        }
        if (row[i] < 0.0f) {
            for (size_t j = i; j < n; j++) {
                row[j] = -row[j];
            }
        }
    }
}

bm_status bm_cpu_qr_tsqr_f64(uint32_t m, uint32_t n, const double *a,
                             uint32_t lda, double *r_out, uint32_t ldr,
                             uint32_t threads)
{
    if (m == 0u || n == 0u || m < n || a == NULL || r_out == NULL || lda < n ||
        ldr < n) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !check_mat_overflow(m, n, lda, sizeof(double)) ||
        !check_mat_overflow(n, n, ldr, sizeof(double))) {
        return BM_ERR_RANGE;
    }

    if (n <= 256u) {
        bm_status st =
            tsqr_core_f64(m, n, 0u, a, lda, NULL, 0u, r_out, ldr, threads);
        if (st == BM_OK) {
            canonicalize_r_f64(n, r_out, ldr);
        }
        return st;
    }

    // Large-n fallback: copy A and factor via blocked SME2 GEQRF.
    double *acopy = (double *)malloc((size_t)m * (size_t)n * sizeof(double));
    double *tau = (double *)malloc((size_t)n * sizeof(double));
    if (acopy == NULL || tau == NULL) {
        free(tau);
        free(acopy);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < (size_t)m; i++) {
        memcpy(acopy + i * (size_t)n, a + i * (size_t)lda,
               (size_t)n * sizeof(double));
    }
    bm_status st = bm_cpu_qr_dgeqrf(m, n, acopy, n, tau, threads);
    if (st == BM_OK) {
        for (size_t i = 0u; i < (size_t)n; i++) {
            memcpy(r_out + i * (size_t)ldr, acopy + i * (size_t)n,
                   (size_t)n * sizeof(double));
        }
        canonicalize_r_f64(n, r_out, ldr);
    }
    free(tau);
    free(acopy);
    return st;
}

bm_status bm_cpu_qr_tsqr_f32(uint32_t m, uint32_t n, const float *a,
                             uint32_t lda, float *r_out, uint32_t ldr,
                             uint32_t threads)
{
    if (m == 0u || n == 0u || m < n || a == NULL || r_out == NULL || lda < n ||
        ldr < n) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !check_mat_overflow(m, n, lda, sizeof(float)) ||
        !check_mat_overflow(n, n, ldr, sizeof(float))) {
        return BM_ERR_RANGE;
    }

    if (n <= 256u) {
        bm_status st =
            tsqr_core_f32(m, n, 0u, a, lda, NULL, 0u, r_out, ldr, threads);
        if (st == BM_OK) {
            canonicalize_r_f32(n, r_out, ldr);
        }
        return st;
    }

    float *acopy = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
    float *tau = (float *)malloc((size_t)n * sizeof(float));
    if (acopy == NULL || tau == NULL) {
        free(tau);
        free(acopy);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < (size_t)m; i++) {
        memcpy(acopy + i * (size_t)n, a + i * (size_t)lda,
               (size_t)n * sizeof(float));
    }
    bm_status st = bm_cpu_qr_sgeqrf(m, n, acopy, n, tau, threads);
    if (st == BM_OK) {
        for (size_t i = 0u; i < (size_t)n; i++) {
            memcpy(r_out + i * (size_t)ldr, acopy + i * (size_t)n,
                   (size_t)n * sizeof(float));
        }
        canonicalize_r_f32(n, r_out, ldr);
    }
    free(tau);
    free(acopy);
    return st;
}

static int check_r_nonsingular_f64(size_t n, const double *r, size_t ldr)
{
    for (size_t i = 0u; i < n; i++) {
        const double d = r[i * ldr + i];
        if (!isfinite(d) || d == 0.0) {
            return 0;
        }
    }
    return 1;
}

static int check_r_nonsingular_f32(size_t n, const float *r, size_t ldr)
{
    for (size_t i = 0u; i < n; i++) {
        const float d = r[i * ldr + i];
        if (!isfinite(d) || d == 0.0f) {
            return 0;
        }
    }
    return 1;
}

bm_status bm_cpu_qr_tsqr_gels_f64(uint32_t m, uint32_t n, uint32_t nrhs,
                                  const double *a, uint32_t lda,
                                  const double *b, uint32_t ldb, double *x,
                                  uint32_t ldx, uint32_t threads)
{
    if (m == 0u || n == 0u || nrhs == 0u || m < n || a == NULL || b == NULL ||
        x == NULL || lda < n || ldb < nrhs || ldx < nrhs) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !check_mat_overflow(m, n, lda, sizeof(double)) ||
        !check_mat_overflow(m, nrhs, ldb, sizeof(double)) ||
        !check_mat_overflow(n, nrhs, ldx, sizeof(double))) {
        return BM_ERR_RANGE;
    }

    if (n <= 256u && nrhs <= 256u) {
        const size_t ld_rc = round_up_sz((size_t)n + (size_t)nrhs, 8u);
        double *rc = (double *)malloc((size_t)n * ld_rc * sizeof(double));
        if (rc == NULL) {
            return BM_ERR_MEMORY;
        }
        bm_status st =
            tsqr_core_f64(m, n, nrhs, a, lda, b, ldb, rc, ld_rc, threads);
        if (st == BM_OK) {
            if (!check_r_nonsingular_f64(n, rc, ld_rc)) {
                st = BM_ERR_RANGE;
            } else {
                for (size_t i = 0u; i < (size_t)n; i++) {
                    memcpy(x + i * (size_t)ldx, rc + i * ld_rc + (size_t)n,
                           (size_t)nrhs * sizeof(double));
                }
                st = bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                  BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n,
                                  nrhs, 1.0, rc, ld_rc, x, ldx, threads);
            }
        }
        free(rc);
        return st;
    }

    // General fallback: copy A & B, run GEQRF + ORMQR + TRSM.
    double *ac = (double *)malloc((size_t)m * (size_t)n * sizeof(double));
    double *bc = (double *)malloc((size_t)m * (size_t)nrhs * sizeof(double));
    if (ac == NULL || bc == NULL) {
        free(bc);
        free(ac);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < (size_t)m; i++) {
        memcpy(ac + i * (size_t)n, a + i * (size_t)lda,
               (size_t)n * sizeof(double));
        memcpy(bc + i * (size_t)nrhs, b + i * (size_t)ldb,
               (size_t)nrhs * sizeof(double));
    }
    bm_status st = bm_cpu_qr_dgels(m, n, nrhs, ac, n, bc, nrhs, threads);
    if (st == BM_OK) {
        for (size_t i = 0u; i < (size_t)n; i++) {
            memcpy(x + i * (size_t)ldx, bc + i * (size_t)nrhs,
                   (size_t)nrhs * sizeof(double));
        }
    }
    free(bc);
    free(ac);
    return st;
}

bm_status bm_cpu_qr_tsqr_gels_f32(uint32_t m, uint32_t n, uint32_t nrhs,
                                  const float *a, uint32_t lda, const float *b,
                                  uint32_t ldb, float *x, uint32_t ldx,
                                  uint32_t threads)
{
    if (m == 0u || n == 0u || nrhs == 0u || m < n || a == NULL || b == NULL ||
        x == NULL || lda < n || ldb < nrhs || ldx < nrhs) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !check_mat_overflow(m, n, lda, sizeof(float)) ||
        !check_mat_overflow(m, nrhs, ldb, sizeof(float)) ||
        !check_mat_overflow(n, nrhs, ldx, sizeof(float))) {
        return BM_ERR_RANGE;
    }

    if (n <= 256u && nrhs <= 256u) {
        const size_t ld_rc = round_up_sz((size_t)n + (size_t)nrhs, 8u);
        float *rc = (float *)malloc((size_t)n * ld_rc * sizeof(float));
        if (rc == NULL) {
            return BM_ERR_MEMORY;
        }
        bm_status st =
            tsqr_core_f32(m, n, nrhs, a, lda, b, ldb, rc, ld_rc, threads);
        if (st == BM_OK) {
            if (!check_r_nonsingular_f32(n, rc, ld_rc)) {
                st = BM_ERR_RANGE;
            } else {
                for (size_t i = 0u; i < (size_t)n; i++) {
                    memcpy(x + i * (size_t)ldx, rc + i * ld_rc + (size_t)n,
                           (size_t)nrhs * sizeof(float));
                }
                st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                  BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n,
                                  nrhs, 1.0f, rc, ld_rc, x, ldx, threads);
            }
        }
        free(rc);
        return st;
    }

    float *ac = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
    float *bc = (float *)malloc((size_t)m * (size_t)nrhs * sizeof(float));
    if (ac == NULL || bc == NULL) {
        free(bc);
        free(ac);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < (size_t)m; i++) {
        memcpy(ac + i * (size_t)n, a + i * (size_t)lda,
               (size_t)n * sizeof(float));
        memcpy(bc + i * (size_t)nrhs, b + i * (size_t)ldb,
               (size_t)nrhs * sizeof(float));
    }
    bm_status st = bm_cpu_qr_sgels(m, n, nrhs, ac, n, bc, nrhs, threads);
    if (st == BM_OK) {
        for (size_t i = 0u; i < (size_t)n; i++) {
            memcpy(x + i * (size_t)ldx, bc + i * (size_t)nrhs,
                   (size_t)nrhs * sizeof(float));
        }
    }
    free(bc);
    free(ac);
    return st;
}

// ---------------------------------------------------------------------------
// Public CPU API: Linear Least Squares GELS (FP64 & FP32)
// ---------------------------------------------------------------------------

bm_status bm_cpu_qr_dgels(uint32_t m, uint32_t n, uint32_t nrhs, double *a,
                          uint32_t lda, double *b, uint32_t ldb,
                          uint32_t threads)
{
    if (m == 0u || n == 0u || nrhs == 0u || m < n || a == NULL || b == NULL ||
        lda < n || ldb < nrhs) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !check_mat_overflow(m, n, lda, sizeof(double)) ||
        !check_mat_overflow(m, nrhs, ldb, sizeof(double))) {
        return BM_ERR_RANGE;
    }

    // Tall-skinny fast path: exact orthogonal communication-avoiding TSQR.
    if (m >= 2048u && n <= 256u && nrhs <= 256u && m >= 4u * n) {
        return bm_cpu_qr_tsqr_gels_f64(m, n, nrhs, a, lda, b, ldb, b, ldb,
                                       threads);
    }

    // Fused GEQRF + ORMQR(Q^T, B): apply each panel's Compact-WY T directly
    // to B before moving on (eliminates re-reading V and rebuilding T!).
    const double flops = 2.0 * (double)m * (double)n * (double)(n + nrhs);
    const uint32_t eff_th = (threads == 1u || flops < 1.5e7) ? 1u : threads;
    const size_t nb = choose_qr_nb_f64(m, n);

    const size_t ldp_max = round_up_sz(m, 16u) + 8u;
    const size_t panel_bytes = round_up_sz(nb * ldp_max * sizeof(double), 128u);
    const size_t t_bytes = round_up_sz(nb * nb * sizeof(double), 128u);
    const size_t max_c = n > nrhs ? (size_t)n : (size_t)nrhs;
    const size_t ldw_max = round_up_sz(max_c, 16u);
    const size_t w_bytes = round_up_sz(2u * nb * ldw_max * sizeof(double), 128u);
    size_t sc_need = panel_bytes + t_bytes + w_bytes + (16u << 20);
    if (sc_need > QR_SCRATCH_MAX_BYTES) {
        sc_need = panel_bytes + t_bytes + w_bytes + (8u << 20);
    }
    size_t sc_bytes = 0u;
    void *sc = qr_scratch_acquire(sc_need, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    double *tau = (double *)malloc((size_t)n * sizeof(double));
    if (tau == NULL) {
        qr_scratch_release(sc, sc_bytes);
        return BM_ERR_MEMORY;
    }

    double *pcol = (double *)sc;
    double *t_mat = (double *)((uint8_t *)sc + panel_bytes);
    void *wy_sc = (uint8_t *)sc + panel_bytes + t_bytes;
    const size_t wy_sc_bytes =
        sc_bytes > panel_bytes + t_bytes ? sc_bytes - panel_bytes - t_bytes : 0u;

    bm_status st = BM_OK;
    for (size_t k = 0u; k < (size_t)n; k += nb) {
        const size_t jb = (size_t)n - k < nb ? (size_t)n - k : nb;
        const size_t rows = (size_t)m - k;
        const size_t ldp = round_up_sz(rows, 16u) + 8u;

        panel_xpose_f64(a + k * (size_t)lda + k, lda, pcol, ldp, rows, jb, 1,
                        eff_th);
        st = panel_qr_col_f64(pcol, ldp, rows, jb, tau + k, t_mat, jb, eff_th,
                              wy_sc, wy_sc_bytes);
        if (st != BM_OK) {
            break;
        }
        panel_xpose_f64(a + k * (size_t)lda + k, lda, pcol, ldp, rows, jb, 0,
                        eff_th);

        if (k + jb < (size_t)n) {
            const size_t rem_c = (size_t)n - (k + jb);
            st = apply_wy_f64(BM_QR_TRANS, rows, rem_c, jb,
                              a + k * (size_t)lda + k, lda, t_mat, jb,
                              a + k * (size_t)lda + (k + jb), lda, eff_th,
                              wy_sc, wy_sc_bytes);
            if (st != BM_OK) {
                break;
            }
        }
        st = apply_wy_f64(BM_QR_TRANS, rows, nrhs, jb, a + k * (size_t)lda + k,
                          lda, t_mat, jb, b + k * (size_t)ldb, ldb, eff_th,
                          wy_sc, wy_sc_bytes);
        if (st != BM_OK) {
            break;
        }
    }

    free(tau);
    qr_scratch_release(sc, sc_bytes);
    if (st != BM_OK) {
        return st;
    }
    if (!check_r_nonsingular_f64(n, a, lda)) {
        return BM_ERR_RANGE;
    }
    return bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER, BM_LAPACK_NO_TRANS,
                        BM_LAPACK_NON_UNIT, n, nrhs, 1.0, a, lda, b, ldb,
                        threads);
}

bm_status bm_cpu_qr_sgels(uint32_t m, uint32_t n, uint32_t nrhs, float *a,
                          uint32_t lda, float *b, uint32_t ldb,
                          uint32_t threads)
{
    if (m == 0u || n == 0u || nrhs == 0u || m < n || a == NULL || b == NULL ||
        lda < n || ldb < nrhs) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !check_mat_overflow(m, n, lda, sizeof(float)) ||
        !check_mat_overflow(m, nrhs, ldb, sizeof(float))) {
        return BM_ERR_RANGE;
    }

    if (m >= 2048u && n <= 256u && nrhs <= 256u && m >= 4u * n) {
        return bm_cpu_qr_tsqr_gels_f32(m, n, nrhs, a, lda, b, ldb, b, ldb,
                                       threads);
    }

    const double flops = 2.0 * (double)m * (double)n * (double)(n + nrhs);
    const uint32_t eff_th = (threads == 1u || flops < 3.0e7) ? 1u : threads;
    const size_t nb = choose_qr_nb_f32(m, n);

    const size_t ldp_max = round_up_sz(m, 16u) + 16u;
    const size_t panel_bytes = round_up_sz(nb * ldp_max * sizeof(float), 128u);
    const size_t t_bytes = round_up_sz(nb * nb * sizeof(float), 128u);
    const size_t max_c = n > nrhs ? (size_t)n : (size_t)nrhs;
    const size_t ldw_max = round_up_sz(max_c, 16u);
    const size_t w_bytes = round_up_sz(2u * nb * ldw_max * sizeof(float), 128u);
    size_t sc_need = panel_bytes + t_bytes + w_bytes + (16u << 20);
    if (sc_need > QR_SCRATCH_MAX_BYTES) {
        sc_need = panel_bytes + t_bytes + w_bytes + (8u << 20);
    }
    size_t sc_bytes = 0u;
    void *sc = qr_scratch_acquire(sc_need, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    float *tau = (float *)malloc((size_t)n * sizeof(float));
    if (tau == NULL) {
        qr_scratch_release(sc, sc_bytes);
        return BM_ERR_MEMORY;
    }

    float *pcol = (float *)sc;
    float *t_mat = (float *)((uint8_t *)sc + panel_bytes);
    void *wy_sc = (uint8_t *)sc + panel_bytes + t_bytes;
    const size_t wy_sc_bytes =
        sc_bytes > panel_bytes + t_bytes ? sc_bytes - panel_bytes - t_bytes : 0u;

    bm_status st = BM_OK;
    for (size_t k = 0u; k < (size_t)n; k += nb) {
        const size_t jb = (size_t)n - k < nb ? (size_t)n - k : nb;
        const size_t rows = (size_t)m - k;
        const size_t ldp = round_up_sz(rows, 16u) + 16u;

        panel_xpose_f32(a + k * (size_t)lda + k, lda, pcol, ldp, rows, jb, 1,
                        eff_th);
        st = panel_qr_col_f32(pcol, ldp, rows, jb, tau + k, t_mat, jb, eff_th,
                              wy_sc, wy_sc_bytes);
        if (st != BM_OK) {
            break;
        }
        panel_xpose_f32(a + k * (size_t)lda + k, lda, pcol, ldp, rows, jb, 0,
                        eff_th);

        if (k + jb < (size_t)n) {
            const size_t rem_c = (size_t)n - (k + jb);
            st = apply_wy_f32(BM_QR_TRANS, rows, rem_c, jb,
                              a + k * (size_t)lda + k, lda, t_mat, jb,
                              a + k * (size_t)lda + (k + jb), lda, eff_th,
                              wy_sc, wy_sc_bytes);
            if (st != BM_OK) {
                break;
            }
        }
        st = apply_wy_f32(BM_QR_TRANS, rows, nrhs, jb, a + k * (size_t)lda + k,
                          lda, t_mat, jb, b + k * (size_t)ldb, ldb, eff_th,
                          wy_sc, wy_sc_bytes);
        if (st != BM_OK) {
            break;
        }
    }

    free(tau);
    qr_scratch_release(sc, sc_bytes);
    if (st != BM_OK) {
        return st;
    }
    if (!check_r_nonsingular_f32(n, a, lda)) {
        return BM_ERR_RANGE;
    }
    return bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER, BM_LAPACK_NO_TRANS,
                        BM_LAPACK_NON_UNIT, n, nrhs, 1.0f, a, lda, b, ldb,
                        threads);
}

// ---------------------------------------------------------------------------
// Hidden Internal FP32 Helpers Shared with src/gpu_qr.m (Zero-Copy Hetero)
// ---------------------------------------------------------------------------

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qr_panel_f32(uint32_t rows, uint32_t jb, float *a_sub, uint32_t lda,
                    float *tau_out, float *t_out, uint32_t ldt,
                    uint32_t threads)
{
    const size_t ldp = round_up_sz(rows, 16u) + 16u;
    const size_t p_bytes = round_up_sz((size_t)jb * ldp * sizeof(float), 128u);
    size_t sc_bytes = 0u;
    void *sc = qr_scratch_acquire(p_bytes + (4u << 20), &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    float *pcol = (float *)sc;
    void *gsc = (uint8_t *)sc + p_bytes;
    const size_t gsc_bytes = sc_bytes > p_bytes ? sc_bytes - p_bytes : 0u;

    panel_xpose_f32(a_sub, lda, pcol, ldp, rows, jb, 1, threads);
    bm_status st = panel_qr_col_f32(pcol, ldp, rows, jb, tau_out, t_out, ldt,
                                    threads, gsc, gsc_bytes);
    if (st == BM_OK) {
        panel_xpose_f32(a_sub, lda, pcol, ldp, rows, jb, 0, threads);
    }
    qr_scratch_release(sc, sc_bytes);
    return st;
}

__attribute__((visibility("hidden"))) void
bm_cpu_qr_panel_xpose_f32(float *a_sub, uint32_t lda, float *pcol, uint32_t ldp,
                          uint32_t rows, uint32_t jb, int to_col,
                          uint32_t threads)
{
    panel_xpose_f32(a_sub, lda, pcol, ldp, rows, jb, to_col, threads);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qr_panel_col_f32(float *pcol, uint32_t ldp, uint32_t rows, uint32_t jb,
                        float *tau_out, float *t_out, uint32_t ldt,
                        uint32_t threads)
{
    return panel_qr_col_f32(pcol, ldp, rows, jb, tau_out, t_out, ldt, threads,
                            NULL, 0u);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qr_apply_wy_f32(bm_qr_trans trans, uint32_t m, uint32_t n_cols,
                       uint32_t jb, const float *v_src, uint32_t ldv,
                       const float *t_mat, uint32_t ldt, float *c, uint32_t ldc,
                       uint32_t threads)
{
    return apply_wy_f32(trans, m, n_cols, jb, v_src, ldv, t_mat, ldt, c, ldc,
                        threads, NULL, 0u);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qr_larft_f32(uint32_t m, uint32_t jb, const float *v_src, uint32_t ldv,
                    const float *tau, float *t_mat, uint32_t ldt,
                    uint32_t threads)
{
    return larft_f32(m, jb, v_src, ldv, tau, t_mat, ldt, threads, NULL, 0u);
}
