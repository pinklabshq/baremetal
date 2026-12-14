// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/lapack.h>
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
#define KC64_SYRK_MAX 512u
#define KC32_SYRK_MAX 512u
#define NC64_STRIP 256u
#define NC32_STRIP 256u
#define SYRK_STRIP_COLS 512u
#define SYRK_MAX_STRIPS 32u

// Maximum retained scratch bytes per slot in the 2-slot cache (64 MiB).
#define LAPACK_SCRATCH_MAX_BYTES (64u << 20)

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

// Minimum thread count that mathematically cannot fit inside one P-core
// cluster (e.g. 6 threads on a 2x5-core M4 Pro), guaranteeing XNU schedules
// onto both SME2 engines with zero single-cluster collapse.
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
} scratch_slot;

static pthread_mutex_t g_scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static scratch_slot g_scratch[2];

static void *scratch_acquire(size_t need_bytes, size_t *out_bytes)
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
    if (pthread_mutex_trylock(&g_scratch_mu) == 0) {
        int pick = -1;
        if (g_scratch[0].ptr != NULL && g_scratch[0].bytes >= cap) {
            pick = 0;
        }
        if (g_scratch[1].ptr != NULL && g_scratch[1].bytes >= cap &&
            (pick < 0 || g_scratch[1].bytes < g_scratch[0].bytes)) {
            pick = 1;
        }
        if (pick < 0 && cap <= LAPACK_SCRATCH_MAX_BYTES) {
            if (g_scratch[0].ptr != NULL && g_scratch[1].ptr != NULL) {
                pick = g_scratch[0].bytes <= g_scratch[1].bytes ? 0 : 1;
            } else if (g_scratch[0].ptr != NULL) {
                pick = 0;
            } else if (g_scratch[1].ptr != NULL) {
                pick = 1;
            }
        }
        if (pick >= 0) {
            ptr = g_scratch[pick].ptr;
            got = g_scratch[pick].bytes;
            g_scratch[pick].ptr = NULL;
            g_scratch[pick].bytes = 0u;
        }
        pthread_mutex_unlock(&g_scratch_mu);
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

static void scratch_release(void *ptr, size_t bytes)
{
    if (ptr == NULL) {
        return;
    }
    void *evict = ptr;
    if (bytes <= LAPACK_SCRATCH_MAX_BYTES &&
        pthread_mutex_trylock(&g_scratch_mu) == 0) {
        if (g_scratch[0].ptr == NULL) {
            g_scratch[0].ptr = ptr;
            g_scratch[0].bytes = bytes;
            evict = NULL;
        } else if (g_scratch[1].ptr == NULL) {
            g_scratch[1].ptr = ptr;
            g_scratch[1].bytes = bytes;
            evict = NULL;
        } else {
            int sm = g_scratch[0].bytes <= g_scratch[1].bytes ? 0 : 1;
            if (bytes > g_scratch[sm].bytes) {
                evict = g_scratch[sm].ptr;
                g_scratch[sm].ptr = ptr;
                g_scratch[sm].bytes = bytes;
            }
        }
        pthread_mutex_unlock(&g_scratch_mu);
    }
    free(evict);
}

__attribute__((destructor)) static void scratch_fini(void)
{
    pthread_mutex_lock(&g_scratch_mu);
    for (int i = 0; i < 2; i++) {
        free(g_scratch[i].ptr);
        g_scratch[i].ptr = NULL;
        g_scratch[i].bytes = 0u;
    }
    pthread_mutex_unlock(&g_scratch_mu);
}

// ---------------------------------------------------------------------------
// Boundary validation helpers
// ---------------------------------------------------------------------------

static int check_mat_bounds(size_t rows, size_t cols, size_t ld, size_t elem)
{
    if (cols > 0u && ld < cols) {
        return 0;
    }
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

static inline size_t round_up_sz(size_t x, size_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

// ---------------------------------------------------------------------------
// Normal-mode NEON packing helpers (FP64 & FP32)
// ---------------------------------------------------------------------------

static inline void copy_32d(double *dst, const double *src)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    for (size_t i = 0; i < 32u; i += 2u) {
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
    for (size_t i = 0; i < 16u; i += 2u) {
        vst1q_f64(dst + i, vld1q_f64(src + i));
    }
}

static inline void copy_32f(float *dst, const float *src)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    for (size_t i = 0; i < 32u; i += 4u) {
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

// Copies a single vertical block of kc rows x width cols (<= wpad) from
// row-major src (stride ld) into packed dst[kc][wpad], zero-padding past width.
static void pack_copy_block_f64(const double *src, size_t ld, size_t kc,
                                size_t width, size_t wpad, double *dst)
{
    if (width == 32u && wpad == 32u) {
        for (size_t p = 0; p < kc; p++) {
            copy_32d(dst + p * 32u, src + p * ld);
        }
        return;
    }
    if (width == 16u && wpad == 16u) {
        for (size_t p = 0; p < kc; p++) {
            copy_16d(dst + p * 16u, src + p * ld);
        }
        return;
    }
    for (size_t p = 0; p < kc; p++) {
        double *d = dst + p * wpad;
        memcpy(d, src + p * ld, width * sizeof(double));
        for (size_t j = width; j < wpad; j++) {
            d[j] = 0.0;
        }
    }
}

static inline void trn2x2_f64(float64x2_t r0, float64x2_t r1, double *dst,
                              size_t stride, size_t g)
{
    vst1q_f64(dst + g, vtrn1q_f64(r0, r1));
    vst1q_f64(dst + stride + g, vtrn2q_f64(r0, r1));
}

// Transposes rows (<= wpad) x kc of row-major src (stride ld) into dst[kc][wpad],
// zero-padding rows >= rows. Outer loop walks 2 rows at a time so power-of-2
// leading dimensions (e.g. ld = 4096) never thrash the 8-way L1D cache.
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

// Transposes rows (<= 32) x kc of row-major src (stride ld) into dst[kc][32].
// Outer loop walks 4 rows at a time so power-of-2 leading dimensions never
// cause 8-way L1D set-associativity conflicts.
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

// ---------------------------------------------------------------------------
// SME2 FP64 FMOPS.D / FMOPA.D micro-kernels (2x4 ZA64 = 16x32)
// ---------------------------------------------------------------------------

#define RECT64_SUB_STEP(a0, a1, bm)                                            \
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

// C[0..rows, 0..cols) -= Ap[kc][16] * Bp[kc][32]
static inline __attribute__((always_inline)) void
rect_sub_f64_inner(const double *ap, const double *bp, double *c, size_t ldc,
                   uint32_t rows, size_t cols, size_t kc, int pf_next)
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

    const svcount_t full = svptrue_c64();
    size_t p = 0u;
    if (kc >= 4u) {
        svfloat64x4_t zn0 = svld1_f64_x4(full, ap);
        svfloat64x4_t zm00 = svld1_f64_x4(full, bp);
        svfloat64x4_t zm01 = svld1_f64_x4(full, bp + NR64);
        for (; p + 6u <= kc; p += 4u) {
            const svfloat64x4_t zn1 = svld1_f64_x4(full, ap + (p + 2u) * MR64);
            const svfloat64x4_t zm10 = svld1_f64_x4(full, bp + (p + 2u) * NR64);
            RECT64_SUB_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
            const svfloat64x4_t zm11 = svld1_f64_x4(full, bp + (p + 3u) * NR64);
            RECT64_SUB_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
            zn0 = svld1_f64_x4(full, ap + (p + 4u) * MR64);
            zm00 = svld1_f64_x4(full, bp + (p + 4u) * NR64);
            RECT64_SUB_STEP(svget4(zn1, 0), svget4(zn1, 1), zm10);
            zm01 = svld1_f64_x4(full, bp + (p + 5u) * NR64);
            RECT64_SUB_STEP(svget4(zn1, 2), svget4(zn1, 3), zm11);
        }
        RECT64_SUB_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
        RECT64_SUB_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
        p += 2u;
    }
    for (; p < kc; p++) {
        const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * MR64);
        const svfloat64x4_t zm = svld1_f64_x4(full, bp + p * NR64);
        RECT64_SUB_STEP(svget2(zn, 0), svget2(zn, 1), zm);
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
static void gemm_sub_strip_f64(const double *ap_base, const double *bp_strip,
                               double *c_base, size_t ldc, size_t r_start,
                               size_t r_end, size_t c_cols, size_t kc)
{
    for (size_t i = r_start; i < r_end; i += MR64) {
        const uint32_t rows = (uint32_t)(r_end - i < MR64 ? r_end - i : MR64);
        const double *ap = ap_base + (i / MR64) * kc * MR64;
        double *cr = c_base + i * ldc;
        for (size_t j = 0u; j < c_cols; j += NR64) {
            rect_sub_f64_inner(ap, bp_strip + j * kc, cr + j, ldc, rows,
                               c_cols - j, kc, j + NR64 < c_cols);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void gemm_sub_dyn_f64(const double *ap_base, const double *bp_base,
                             double *c_base, size_t ldc, size_t m, size_t nc,
                             size_t kc, size_t strip_cols, size_t row_chunk,
                             size_t n_rchunks, size_t total_tasks,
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
                rect_sub_f64_inner(ap, bp_strip + j * kc, cr + j, ldc, rows,
                                   sc - j, kc, j + NR64 < sc);
            }
        }
    }
}

#define RECT64_SUB_2B_STEP(a0, a1, b0, b1, b2, b3)                             \
    do {                                                                       \
        svmops_za64_f64_m(0, all, all, a0, b0);                                \
        svmops_za64_f64_m(1, all, all, a0, b1);                                \
        svmops_za64_f64_m(2, all, all, a0, b2);                                \
        svmops_za64_f64_m(3, all, all, a0, b3);                                \
        svmops_za64_f64_m(4, all, all, a1, b0);                                \
        svmops_za64_f64_m(5, all, all, a1, b1);                                \
        svmops_za64_f64_m(6, all, all, a1, b2);                                \
        svmops_za64_f64_m(7, all, all, a1, b3);                                \
    } while (0)

// Shared-pack SYRK off-diagonal tile: all blocks are contiguous [kc][MR64=16],
// so A is ap[kc][16] and B is the pair (bp0[kc][16], bp1[kc][16]). Three x4
// loads feed two full k-steps (16 FMOPS.D) with zero skipped cache lines.
static inline __attribute__((always_inline)) void
syrk_sub_f64_inner(const double *ap, const double *bp0, const double *bp1,
                   double *c, size_t ldc, uint32_t rows, size_t cols, size_t kc,
                   int pf_next)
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

    const svcount_t full = svptrue_c64();
    size_t p = 0u;
    if (kc >= 4u) {
        svfloat64x4_t zn0 = svld1_f64_x4(full, ap);
        svfloat64x4_t zm00 = svld1_f64_x4(full, bp0);
        svfloat64x4_t zm01 = svld1_f64_x4(full, bp1);
        for (; p + 6u <= kc; p += 4u) {
            const svfloat64x4_t zn1 = svld1_f64_x4(full, ap + (p + 2u) * MR64);
            const svfloat64x4_t zm10 =
                svld1_f64_x4(full, bp0 + (p + 2u) * MR64);
            RECT64_SUB_2B_STEP(svget4(zn0, 0), svget4(zn0, 1), svget4(zm00, 0),
                               svget4(zm00, 1), svget4(zm01, 0),
                               svget4(zm01, 1));
            const svfloat64x4_t zm11 =
                svld1_f64_x4(full, bp1 + (p + 2u) * MR64);
            RECT64_SUB_2B_STEP(svget4(zn0, 2), svget4(zn0, 3), svget4(zm00, 2),
                               svget4(zm00, 3), svget4(zm01, 2),
                               svget4(zm01, 3));
            zn0 = svld1_f64_x4(full, ap + (p + 4u) * MR64);
            zm00 = svld1_f64_x4(full, bp0 + (p + 4u) * MR64);
            RECT64_SUB_2B_STEP(svget4(zn1, 0), svget4(zn1, 1), svget4(zm10, 0),
                               svget4(zm10, 1), svget4(zm11, 0),
                               svget4(zm11, 1));
            zm01 = svld1_f64_x4(full, bp1 + (p + 4u) * MR64);
            RECT64_SUB_2B_STEP(svget4(zn1, 2), svget4(zn1, 3), svget4(zm10, 2),
                               svget4(zm10, 3), svget4(zm11, 2),
                               svget4(zm11, 3));
        }
        RECT64_SUB_2B_STEP(svget4(zn0, 0), svget4(zn0, 1), svget4(zm00, 0),
                           svget4(zm00, 1), svget4(zm01, 0), svget4(zm01, 1));
        RECT64_SUB_2B_STEP(svget4(zn0, 2), svget4(zn0, 3), svget4(zm00, 2),
                           svget4(zm00, 3), svget4(zm01, 2), svget4(zm01, 3));
        p += 2u;
    }
    for (; p < kc; p++) {
        const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * MR64);
        const svfloat64x2_t z0 = svld1_f64_x2(full, bp0 + p * MR64);
        const svfloat64x2_t z1 = svld1_f64_x2(full, bp1 + p * MR64);
        RECT64_SUB_2B_STEP(svget2(zn, 0), svget2(zn, 1), svget2(z0, 0),
                           svget2(z0, 1), svget2(z1, 0), svget2(z1, 1));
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

// Diagonal-masked SYRK tile: never reads or writes the opposite triangle.
static inline __attribute__((always_inline)) void
syrk_diag_f64_inner(const double *ap, const double *bp0, const double *bp1,
                    double *c, size_t ldc, uint32_t rows, size_t cols,
                    size_t kc, bm_lapack_uplo uplo, size_t gi0, size_t gj0)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const size_t o1 = cols > T64 ? T64 : 0u;
    const size_t o2 = cols > 2u * T64 ? 2u * T64 : 0u;
    const size_t o3 = cols > 3u * T64 ? 3u * T64 : 0u;
    const uint32_t top = rows < T64 ? rows : T64;
    svzero_za();

    const double *rp = c;
    for (uint32_t r = 0u; r < rows; r++) {
        const size_t gi = gi0 + r;
        svbool_t p0, p1, p2, p3;
        if (uplo == BM_LAPACK_LOWER) {
            const size_t lim =
                gi >= gj0 ? ((gi - gj0 + 1u) < cols ? (gi - gj0 + 1u) : cols)
                          : 0u;
            p0 = svwhilelt_b64_u64(0u, lim);
            p1 = svwhilelt_b64_u64(T64, lim);
            p2 = svwhilelt_b64_u64(2u * T64, lim);
            p3 = svwhilelt_b64_u64(3u * T64, lim);
        } else {
            const size_t st = gi > gj0 ? (gi - gj0) : 0u;
            p0 = svnot_b_z(svwhilelt_b64_u64(0u, cols),
                           svwhilelt_b64_u64(0u, st));
            p1 = svnot_b_z(svwhilelt_b64_u64(T64, cols),
                           svwhilelt_b64_u64(T64, st));
            p2 = svnot_b_z(svwhilelt_b64_u64(2u * T64, cols),
                           svwhilelt_b64_u64(2u * T64, st));
            p3 = svnot_b_z(svwhilelt_b64_u64(3u * T64, cols),
                           svwhilelt_b64_u64(3u * T64, st));
        }
        if (r < T64) {
            svld1_hor_za64(0, r, p0, rp);
            svld1_hor_za64(1, r, p1, rp + o1);
            svld1_hor_za64(2, r, p2, rp + o2);
            svld1_hor_za64(3, r, p3, rp + o3);
        } else {
            const uint32_t rb = r - T64;
            svld1_hor_za64(4, rb, p0, rp);
            svld1_hor_za64(5, rb, p1, rp + o1);
            svld1_hor_za64(6, rb, p2, rp + o2);
            svld1_hor_za64(7, rb, p3, rp + o3);
        }
        rp += ldc;
    }

    const svcount_t full = svptrue_c64();
    for (size_t p = 0u; p < kc; p++) {
        const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * MR64);
        const svfloat64x2_t z0 = svld1_f64_x2(full, bp0 + p * MR64);
        const svfloat64x2_t z1 = svld1_f64_x2(full, bp1 + p * MR64);
        RECT64_SUB_2B_STEP(svget2(zn, 0), svget2(zn, 1), svget2(z0, 0),
                           svget2(z0, 1), svget2(z1, 0), svget2(z1, 1));
    }

    double *wp = c;
    for (uint32_t r = 0u; r < rows; r++) {
        const size_t gi = gi0 + r;
        svbool_t p0, p1, p2, p3;
        if (uplo == BM_LAPACK_LOWER) {
            const size_t lim =
                gi >= gj0 ? ((gi - gj0 + 1u) < cols ? (gi - gj0 + 1u) : cols)
                          : 0u;
            p0 = svwhilelt_b64_u64(0u, lim);
            p1 = svwhilelt_b64_u64(T64, lim);
            p2 = svwhilelt_b64_u64(2u * T64, lim);
            p3 = svwhilelt_b64_u64(3u * T64, lim);
        } else {
            const size_t st = gi > gj0 ? (gi - gj0) : 0u;
            p0 = svnot_b_z(svwhilelt_b64_u64(0u, cols),
                           svwhilelt_b64_u64(0u, st));
            p1 = svnot_b_z(svwhilelt_b64_u64(T64, cols),
                           svwhilelt_b64_u64(T64, st));
            p2 = svnot_b_z(svwhilelt_b64_u64(2u * T64, cols),
                           svwhilelt_b64_u64(2u * T64, st));
            p3 = svnot_b_z(svwhilelt_b64_u64(3u * T64, cols),
                           svwhilelt_b64_u64(3u * T64, st));
        }
        if (r < top) {
            svst1_hor_za64(0, r, p0, wp);
            svst1_hor_za64(1, r, p1, wp + o1);
            svst1_hor_za64(2, r, p2, wp + o2);
            svst1_hor_za64(3, r, p3, wp + o3);
        } else {
            const uint32_t rb = r - T64;
            svst1_hor_za64(4, rb, p0, wp);
            svst1_hor_za64(5, rb, p1, wp + o1);
            svst1_hor_za64(6, rb, p2, wp + o2);
            svst1_hor_za64(7, rb, p3, wp + o3);
        }
        wp += ldc;
    }
}

__arm_locally_streaming __arm_new("za")
static void syrk_band_f64(const double *packed, double *c, size_t ldc, size_t n,
                          size_t kc, bm_lapack_uplo uplo, size_t b_start,
                          size_t b_end, size_t c_start, size_t c_end)
{
    for (size_t bi = b_start; bi < b_end; bi++) {
        const size_t i0 = bi * NR64;
        const size_t r_end = i0 + NR64 < n ? i0 + NR64 : n;
        for (size_t i = i0; i < r_end; i += MR64) {
            const uint32_t rows =
                (uint32_t)(r_end - i < MR64 ? r_end - i : MR64);
            const double *ap = packed + (i / MR64) * kc * MR64;
            double *cr = c + i * ldc;
            if (uplo == BM_LAPACK_LOWER) {
                size_t j_lim = i + rows;
                if (j_lim > c_end) {
                    j_lim = c_end;
                }
                for (size_t j = c_start; j < j_lim; j += NR64) {
                    const size_t cols = c_end - j < NR64 ? c_end - j : NR64;
                    const double *bp0 = packed + (j / MR64) * kc * MR64;
                    const double *bp1 = bp0 + kc * MR64;
                    if (j + cols - 1u <= i) {
                        syrk_sub_f64_inner(ap, bp0, bp1, cr + j, ldc, rows,
                                           cols, kc, j + NR64 < j_lim);
                    } else {
                        syrk_diag_f64_inner(ap, bp0, bp1, cr + j, ldc, rows,
                                            cols, kc, BM_LAPACK_LOWER, i, j);
                    }
                }
            } else {
                size_t j0 = i & ~(size_t)(NR64 - 1u);
                if (j0 < c_start) {
                    j0 = c_start;
                }
                for (size_t j = j0; j < c_end; j += NR64) {
                    const size_t cols = c_end - j < NR64 ? c_end - j : NR64;
                    const double *bp0 = packed + (j / MR64) * kc * MR64;
                    const double *bp1 = bp0 + kc * MR64;
                    if (j >= i + rows - 1u) {
                        syrk_sub_f64_inner(ap, bp0, bp1, cr + j, ldc, rows,
                                           cols, kc, j + NR64 < c_end);
                    } else {
                        syrk_diag_f64_inner(ap, bp0, bp1, cr + j, ldc, rows,
                                            cols, kc, BM_LAPACK_UPPER, i, j);
                    }
                }
            }
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void syrk_band_dyn_f64(const double *packed, double *c, size_t ldc,
                              size_t n, size_t kc, bm_lapack_uplo uplo,
                              size_t bs, size_t be, size_t c_start,
                              size_t c_end, _Atomic size_t *next_b)
{
    const size_t cnt = be - bs;
    for (;;) {
        const size_t k =
            atomic_fetch_add_explicit(next_b, 1u, memory_order_relaxed);
        if (k >= cnt) {
            break;
        }
        const size_t bi =
            (uplo == BM_LAPACK_LOWER) ? (be - 1u - k) : (bs + k);
        const size_t i0 = bi * NR64;
        const size_t r_end = i0 + NR64 < n ? i0 + NR64 : n;
        for (size_t i = i0; i < r_end; i += MR64) {
            const uint32_t rows =
                (uint32_t)(r_end - i < MR64 ? r_end - i : MR64);
            const double *ap = packed + (i / MR64) * kc * MR64;
            double *cr = c + i * ldc;
            if (uplo == BM_LAPACK_LOWER) {
                size_t j_lim = i + rows;
                if (j_lim > c_end) {
                    j_lim = c_end;
                }
                for (size_t j = c_start; j < j_lim; j += NR64) {
                    const size_t cols = c_end - j < NR64 ? c_end - j : NR64;
                    const double *bp0 = packed + (j / MR64) * kc * MR64;
                    const double *bp1 = bp0 + kc * MR64;
                    if (j + cols - 1u <= i) {
                        syrk_sub_f64_inner(ap, bp0, bp1, cr + j, ldc, rows,
                                           cols, kc, j + NR64 < j_lim);
                    } else {
                        syrk_diag_f64_inner(ap, bp0, bp1, cr + j, ldc, rows,
                                            cols, kc, BM_LAPACK_LOWER, i, j);
                    }
                }
            } else {
                size_t j0 = i & ~(size_t)(NR64 - 1u);
                if (j0 < c_start) {
                    j0 = c_start;
                }
                for (size_t j = j0; j < c_end; j += NR64) {
                    const size_t cols = c_end - j < NR64 ? c_end - j : NR64;
                    const double *bp0 = packed + (j / MR64) * kc * MR64;
                    const double *bp1 = bp0 + kc * MR64;
                    if (j >= i + rows - 1u) {
                        syrk_sub_f64_inner(ap, bp0, bp1, cr + j, ldc, rows,
                                           cols, kc, j + NR64 < c_end);
                    } else {
                        syrk_diag_f64_inner(ap, bp0, bp1, cr + j, ldc, rows,
                                            cols, kc, BM_LAPACK_UPPER, i, j);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SME2 FP32 FMOPS / FMOPA micro-kernels (2x2 ZA32 = 32x32)
// ---------------------------------------------------------------------------

#define SQ32_SUB_STEP(a0, a1, b0, b1)                                          \
    do {                                                                       \
        svmops_za32_f32_m(0, all, all, a0, b0);                                \
        svmops_za32_f32_m(1, all, all, a0, b1);                                \
        svmops_za32_f32_m(2, all, all, a1, b0);                                \
        svmops_za32_f32_m(3, all, all, a1, b1);                                \
    } while (0)

#define SQ32_SUB_PAIR(zn, zm)                                                  \
    do {                                                                       \
        SQ32_SUB_STEP(svget4(zn, 0), svget4(zn, 1), svget4(zm, 0),             \
                      svget4(zm, 1));                                          \
        SQ32_SUB_STEP(svget4(zn, 2), svget4(zn, 3), svget4(zm, 2),             \
                      svget4(zm, 3));                                          \
    } while (0)

static inline __attribute__((always_inline)) void
sq_sub_f32_inner(const float *ap, const float *bp, float *c, size_t ldc,
                 uint32_t rows, size_t cols, size_t kc, int pf_next)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svbool_t left = svwhilelt_b32_u64(0u, cols);
    const svbool_t right = svwhilelt_b32_u64(T32, cols);
    const size_t o1 = cols > T32 ? T32 : 0u;
    const uint32_t top = rows < T32 ? rows : T32;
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

    const svcount_t full = svptrue_c32();
    size_t p = 0u;
    if (kc >= 4u) {
        svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
        svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
        for (; p + 6u <= kc; p += 4u) {
            const svfloat32x4_t zn1 = svld1_f32_x4(full, ap + (p + 2u) * MR32);
            const svfloat32x4_t zm1 = svld1_f32_x4(full, bp + (p + 2u) * NR32);
            SQ32_SUB_PAIR(zn0, zm0);
            zn0 = svld1_f32_x4(full, ap + (p + 4u) * MR32);
            zm0 = svld1_f32_x4(full, bp + (p + 4u) * NR32);
            SQ32_SUB_PAIR(zn1, zm1);
        }
        SQ32_SUB_PAIR(zn0, zm0);
        p += 2u;
    }
    for (; p < kc; p++) {
        const svfloat32x2_t zn = svld1_f32_x2(full, ap + p * MR32);
        const svfloat32x2_t zm = svld1_f32_x2(full, bp + p * NR32);
        SQ32_SUB_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
                      svget2(zm, 1));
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
static void gemm_sub_strip_f32(const float *ap_base, const float *bp_strip,
                               float *c_base, size_t ldc, size_t r_start,
                               size_t r_end, size_t c_cols, size_t kc)
{
    for (size_t i = r_start; i < r_end; i += MR32) {
        const uint32_t rows = (uint32_t)(r_end - i < MR32 ? r_end - i : MR32);
        const float *ap = ap_base + (i / MR32) * kc * MR32;
        float *cr = c_base + i * ldc;
        for (size_t j = 0u; j < c_cols; j += NR32) {
            sq_sub_f32_inner(ap, bp_strip + j * kc, cr + j, ldc, rows,
                             c_cols - j, kc, j + NR32 < c_cols);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void gemm_sub_dyn_f32(const float *ap_base, const float *bp_base,
                             float *c_base, size_t ldc, size_t m, size_t nc,
                             size_t kc, size_t strip_cols, size_t row_chunk,
                             size_t n_rchunks, size_t total_tasks,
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
                sq_sub_f32_inner(ap, bp_strip + j * kc, cr + j, ldc, rows,
                                 sc - j, kc, j + NR32 < sc);
            }
        }
    }
}

static inline __attribute__((always_inline)) void
syrk_diag_f32_inner(const float *ap, const float *bp, float *c, size_t ldc,
                    uint32_t rows, size_t cols, size_t kc,
                    bm_lapack_uplo uplo, size_t gi0, size_t gj0)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const size_t o1 = cols > T32 ? T32 : 0u;
    svzero_za();

    const float *rp = c;
    for (uint32_t r = 0u; r < rows; r++) {
        const size_t gi = gi0 + r;
        svbool_t p0, p1;
        if (uplo == BM_LAPACK_LOWER) {
            const size_t lim =
                gi >= gj0 ? ((gi - gj0 + 1u) < cols ? (gi - gj0 + 1u) : cols)
                          : 0u;
            p0 = svwhilelt_b32_u64(0u, lim);
            p1 = svwhilelt_b32_u64(T32, lim);
        } else {
            const size_t st = gi > gj0 ? (gi - gj0) : 0u;
            p0 = svnot_b_z(svwhilelt_b32_u64(0u, cols),
                           svwhilelt_b32_u64(0u, st));
            p1 = svnot_b_z(svwhilelt_b32_u64(T32, cols),
                           svwhilelt_b32_u64(T32, st));
        }
        if (r < T32) {
            svld1_hor_za32(0, r, p0, rp);
            svld1_hor_za32(1, r, p1, rp + o1);
        } else {
            svld1_hor_za32(2, r - T32, p0, rp);
            svld1_hor_za32(3, r - T32, p1, rp + o1);
        }
        rp += ldc;
    }

    const svcount_t full = svptrue_c32();
    for (size_t p = 0u; p < kc; p++) {
        const svfloat32x2_t zn = svld1_f32_x2(full, ap + p * MR32);
        const svfloat32x2_t zm = svld1_f32_x2(full, bp + p * NR32);
        SQ32_SUB_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
                      svget2(zm, 1));
    }

    float *wp = c;
    for (uint32_t r = 0u; r < rows; r++) {
        const size_t gi = gi0 + r;
        svbool_t p0, p1;
        if (uplo == BM_LAPACK_LOWER) {
            const size_t lim =
                gi >= gj0 ? ((gi - gj0 + 1u) < cols ? (gi - gj0 + 1u) : cols)
                          : 0u;
            p0 = svwhilelt_b32_u64(0u, lim);
            p1 = svwhilelt_b32_u64(T32, lim);
        } else {
            const size_t st = gi > gj0 ? (gi - gj0) : 0u;
            p0 = svnot_b_z(svwhilelt_b32_u64(0u, cols),
                           svwhilelt_b32_u64(0u, st));
            p1 = svnot_b_z(svwhilelt_b32_u64(T32, cols),
                           svwhilelt_b32_u64(T32, st));
        }
        if (r < T32) {
            svst1_hor_za32(0, r, p0, wp);
            svst1_hor_za32(1, r, p1, wp + o1);
        } else {
            svst1_hor_za32(2, r - T32, p0, wp);
            svst1_hor_za32(3, r - T32, p1, wp + o1);
        }
        wp += ldc;
    }
}

__arm_locally_streaming __arm_new("za")
static void syrk_band_f32(const float *packed, float *c, size_t ldc, size_t n,
                          size_t kc, bm_lapack_uplo uplo, size_t b_start,
                          size_t b_end, size_t c_start, size_t c_end)
{
    for (size_t bi = b_start; bi < b_end; bi++) {
        const size_t i0 = bi * MR32;
        const uint32_t rows = (uint32_t)(n - i0 < MR32 ? n - i0 : MR32);
        const float *ap = packed + bi * kc * MR32;
        float *cr = c + i0 * ldc;
        if (uplo == BM_LAPACK_LOWER) {
            size_t j_lim = i0 + rows;
            if (j_lim > c_end) {
                j_lim = c_end;
            }
            for (size_t j = c_start; j < j_lim; j += NR32) {
                const size_t cols = c_end - j < NR32 ? c_end - j : NR32;
                const float *bp = packed + (j / NR32) * kc * NR32;
                if (j + cols - 1u <= i0) {
                    sq_sub_f32_inner(ap, bp, cr + j, ldc, rows, cols, kc,
                                     j + NR32 < j_lim);
                } else {
                    syrk_diag_f32_inner(ap, bp, cr + j, ldc, rows, cols, kc,
                                        BM_LAPACK_LOWER, i0, j);
                }
            }
        } else {
            size_t j0 = i0 & ~(size_t)(NR32 - 1u);
            if (j0 < c_start) {
                j0 = c_start;
            }
            for (size_t j = j0; j < c_end; j += NR32) {
                const size_t cols = c_end - j < NR32 ? c_end - j : NR32;
                const float *bp = packed + (j / NR32) * kc * NR32;
                if (j >= i0 + rows - 1u) {
                    sq_sub_f32_inner(ap, bp, cr + j, ldc, rows, cols, kc,
                                     j + NR32 < c_end);
                } else {
                    syrk_diag_f32_inner(ap, bp, cr + j, ldc, rows, cols, kc,
                                        BM_LAPACK_UPPER, i0, j);
                }
            }
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void syrk_band_dyn_f32(const float *packed, float *c, size_t ldc,
                              size_t n, size_t kc, bm_lapack_uplo uplo,
                              size_t bs, size_t be, size_t c_start,
                              size_t c_end, _Atomic size_t *next_b)
{
    const size_t cnt = be - bs;
    for (;;) {
        const size_t k =
            atomic_fetch_add_explicit(next_b, 1u, memory_order_relaxed);
        if (k >= cnt) {
            break;
        }
        const size_t bi =
            (uplo == BM_LAPACK_LOWER) ? (be - 1u - k) : (bs + k);
        const size_t i0 = bi * MR32;
        const uint32_t rows = (uint32_t)(n - i0 < MR32 ? n - i0 : MR32);
        const float *ap = packed + bi * kc * MR32;
        float *cr = c + i0 * ldc;
        if (uplo == BM_LAPACK_LOWER) {
            size_t j_lim = i0 + rows;
            if (j_lim > c_end) {
                j_lim = c_end;
            }
            for (size_t j = c_start; j < j_lim; j += NR32) {
                const size_t cols = c_end - j < NR32 ? c_end - j : NR32;
                const float *bp = packed + (j / NR32) * kc * NR32;
                if (j + cols - 1u <= i0) {
                    sq_sub_f32_inner(ap, bp, cr + j, ldc, rows, cols, kc,
                                     j + NR32 < j_lim);
                } else {
                    syrk_diag_f32_inner(ap, bp, cr + j, ldc, rows, cols, kc,
                                        BM_LAPACK_LOWER, i0, j);
                }
            }
        } else {
            size_t j0 = i0 & ~(size_t)(NR32 - 1u);
            if (j0 < c_start) {
                j0 = c_start;
            }
            for (size_t j = j0; j < c_end; j += NR32) {
                const size_t cols = c_end - j < NR32 ? c_end - j : NR32;
                const float *bp = packed + (j / NR32) * kc * NR32;
                if (j >= i0 + rows - 1u) {
                    sq_sub_f32_inner(ap, bp, cr + j, ldc, rows, cols, kc,
                                     j + NR32 < c_end);
                } else {
                    syrk_diag_f32_inner(ap, bp, cr + j, ldc, rows, cols, kc,
                                        BM_LAPACK_UPPER, i0, j);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar/NEON fallback GEMM & SYRK (used only when SME2 is unavailable)
// ---------------------------------------------------------------------------

static void gemm_sub_fallback_f64(size_t m, size_t n, size_t k, const double *a,
                                  size_t lda, int ta, const double *b,
                                  size_t ldb, int tb, double *c, size_t ldc)
{
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            double s = 0.0;
            for (size_t p = 0u; p < k; p++) {
                double av = ta ? a[p * lda + i] : a[i * lda + p];
                double bv = tb ? b[j * ldb + p] : b[p * ldb + j];
                s += av * bv;
            }
            c[i * ldc + j] -= s;
        }
    }
}

static void gemm_sub_fallback_f32(size_t m, size_t n, size_t k, const float *a,
                                  size_t lda, int ta, const float *b,
                                  size_t ldb, int tb, float *c, size_t ldc)
{
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            float s = 0.0f;
            for (size_t p = 0u; p < k; p++) {
                float av = ta ? a[p * lda + i] : a[i * lda + p];
                float bv = tb ? b[j * ldb + p] : b[p * ldb + j];
                s += av * bv;
            }
            c[i * ldc + j] -= s;
        }
    }
}

static void syrk_sub_fallback_f64(bm_lapack_uplo uplo, size_t n, size_t k,
                                  const double *a, size_t lda, double *c,
                                  size_t ldc, size_t r0, size_t r1, size_t c0,
                                  size_t c1)
{
    (void)n;
    for (size_t i = r0; i < r1; i++) {
        size_t js = (uplo == BM_LAPACK_LOWER) ? c0 : (i > c0 ? i : c0);
        size_t je =
            (uplo == BM_LAPACK_LOWER) ? (i + 1u < c1 ? i + 1u : c1) : c1;
        for (size_t j = js; j < je; j++) {
            double s = 0.0;
            for (size_t p = 0u; p < k; p++) {
                double av = (uplo == BM_LAPACK_LOWER) ? a[i * lda + p]
                                                      : a[p * lda + i];
                double bv = (uplo == BM_LAPACK_LOWER) ? a[j * lda + p]
                                                      : a[p * lda + j];
                s += av * bv;
            }
            c[i * ldc + j] -= s;
        }
    }
}

static void syrk_sub_fallback_f32(bm_lapack_uplo uplo, size_t n, size_t k,
                                  const float *a, size_t lda, float *c,
                                  size_t ldc, size_t r0, size_t r1, size_t c0,
                                  size_t c1)
{
    (void)n;
    for (size_t i = r0; i < r1; i++) {
        size_t js = (uplo == BM_LAPACK_LOWER) ? c0 : (i > c0 ? i : c0);
        size_t je =
            (uplo == BM_LAPACK_LOWER) ? (i + 1u < c1 ? i + 1u : c1) : c1;
        for (size_t j = js; j < je; j++) {
            float s = 0.0f;
            for (size_t p = 0u; p < k; p++) {
                float av = (uplo == BM_LAPACK_LOWER) ? a[i * lda + p]
                                                     : a[p * lda + i];
                float bv = (uplo == BM_LAPACK_LOWER) ? a[j * lda + p]
                                                     : a[p * lda + j];
                s += av * bv;
            }
            c[i * ldc + j] -= s;
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-threaded Strided SME2 GEMM: C -= opA(A) * opB(B)
// ---------------------------------------------------------------------------

typedef struct {
    const double *a, *b;
    size_t lda, ldb;
    int ta, tb;
    size_t m, n, p0, kc, j0, nc;
    size_t ba, bb;
    double *ap, *bp;
    uint32_t parts;
} pack_ab_f64_ctx;

static void pack_ab_f64_worker(void *vctx, uint32_t idx)
{
    pack_ab_f64_ctx *ctx = (pack_ab_f64_ctx *)vctx;
    const size_t tot = ctx->ba + ctx->bb;
    const size_t beg = (tot * idx) / ctx->parts;
    const size_t end = (tot * (idx + 1u)) / ctx->parts;
    for (size_t t = beg; t < end; t++) {
        if (t < ctx->ba) {
            const size_t i = t * MR64;
            const size_t rows = ctx->m - i < MR64 ? ctx->m - i : MR64;
            double *dst = ctx->ap + t * ctx->kc * MR64;
            if (!ctx->ta) {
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
    uint32_t parts;
    _Atomic size_t next_task;
} gemm_exec_f64_ctx;

static void gemm_exec_f64_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    gemm_exec_f64_ctx *ctx = (gemm_exec_f64_ctx *)vctx;
    if (ctx->parts == 1u) {
        for (size_t j = 0u; j < ctx->nc; j += NC64_STRIP) {
            const size_t sc =
                ctx->nc - j < NC64_STRIP ? ctx->nc - j : NC64_STRIP;
            gemm_sub_strip_f64(ctx->ap, ctx->bp + j * ctx->kc, ctx->c + j,
                               ctx->ldc, 0u, ctx->m, sc, ctx->kc);
        }
        return;
    }
    gemm_sub_dyn_f64(ctx->ap, ctx->bp, ctx->c, ctx->ldc, ctx->m, ctx->nc,
                     ctx->kc, ctx->strip_cols, ctx->row_chunk, ctx->n_rchunks,
                     ctx->total_tasks, &ctx->next_task);
}

static bm_status gemm_sub_f64(size_t m, size_t n, size_t k, const double *a,
                              size_t lda, int ta, const double *b, size_t ldb,
                              int tb, double *c, size_t ldc, uint32_t threads,
                              void *scratch, size_t scratch_bytes)
{
    if (m == 0u || n == 0u || k == 0u) {
        return BM_OK;
    }
    if (!bm_sme_f64_present()) {
        gemm_sub_fallback_f64(m, n, k, a, lda, ta, b, ldb, tb, c, ldc);
        return BM_OK;
    }

    const size_t kc_step = k < KC64_MAX ? k : KC64_MAX;
    const size_t m_pad = round_up_sz(m, MR64);
    // Keep packed B <= 16 MiB per outer strip (2M doubles) so it fits in L2.
    size_t nc_step = (2097152u / kc_step) & ~(size_t)(NR64 - 1u);
    if (nc_step < NR64) {
        nc_step = NR64;
    }
    if (nc_step > round_up_sz(n, NR64)) {
        nc_step = round_up_sz(n, NR64);
    }
    const size_t need_bytes = (m_pad * kc_step + nc_step * kc_step) *
                              sizeof(double);
    void *owned = NULL;
    size_t owned_bytes = 0u;
    void *buf = scratch;
    if (buf == NULL || scratch_bytes < need_bytes) {
        owned = scratch_acquire(need_bytes, &owned_bytes);
        if (owned == NULL) {
            return BM_ERR_MEMORY;
        }
        buf = owned;
    }
    double *ap = (double *)buf;
    double *bp = ap + m_pad * kc_step;

    const double flops = 2.0 * (double)m * (double)n * (double)k;
    const uint32_t want_eng =
        (flops >= 3.0e7) ? sme_span_threads(threads) : clamp_threads(threads, 2u);
    const uint32_t base_eng =
        (threads == 1u || flops < 2.0e6 || (m <= MR64 && n <= NR64))
            ? 1u
            : want_eng;
    const uint32_t pack_max =
        threads == 1u ? 1u : clamp_threads(threads, perf_core_count());

    for (size_t p0 = 0u; p0 < k; p0 += kc_step) {
        const size_t kc = k - p0 < kc_step ? k - p0 : kc_step;
        const size_t ba = m_pad / MR64;
        for (size_t j0 = 0u; j0 < n; j0 += nc_step) {
            const size_t nc = n - j0 < nc_step ? n - j0 : nc_step;
            const size_t bb = round_up_sz(nc, NR64) / NR64;
            const size_t cur_ba = (j0 == 0u) ? ba : 0u;
            const size_t tot_pack = cur_ba + bb;
            const size_t pack_bytes =
                (cur_ba * MR64 + bb * NR64) * kc * sizeof(double);
            uint32_t p_parts = 1u;
            if (pack_max > 1u && pack_bytes >= (512u << 10) && tot_pack >= 4u) {
                p_parts = tot_pack < pack_max ? (uint32_t)tot_pack : pack_max;
            }
            pack_ab_f64_ctx pctx = {
                .a = a,
                .b = b,
                .lda = lda,
                .ldb = ldb,
                .ta = ta,
                .tb = tb,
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
                pack_ab_f64_worker(&pctx, 0u);
            } else {
                bm_sme_pool_run(pack_ab_f64_worker, &pctx, p_parts);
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
            gemm_exec_f64_ctx ectx = {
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
                .parts = eng_parts,
            };
            atomic_init(&ectx.next_task, 0u);
            if (eng_parts == 1u) {
                gemm_exec_f64_worker(&ectx, 0u);
            } else {
                bm_sme_pool_run(gemm_exec_f64_worker, &ectx, eng_parts);
            }
        }
    }

    if (owned != NULL) {
        scratch_release(owned, owned_bytes);
    }
    return BM_OK;
}

typedef struct {
    const float *a, *b;
    size_t lda, ldb;
    int ta, tb;
    size_t m, n, p0, kc, j0, nc;
    size_t ba, bb;
    float *ap, *bp;
    uint32_t parts;
} pack_ab_f32_ctx;

static void pack_ab_f32_worker(void *vctx, uint32_t idx)
{
    pack_ab_f32_ctx *ctx = (pack_ab_f32_ctx *)vctx;
    const size_t tot = ctx->ba + ctx->bb;
    const size_t beg = (tot * idx) / ctx->parts;
    const size_t end = (tot * (idx + 1u)) / ctx->parts;
    for (size_t t = beg; t < end; t++) {
        if (t < ctx->ba) {
            const size_t i = t * MR32;
            const size_t rows = ctx->m - i < MR32 ? ctx->m - i : MR32;
            float *dst = ctx->ap + t * ctx->kc * MR32;
            if (!ctx->ta) {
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
    uint32_t parts;
    _Atomic size_t next_task;
} gemm_exec_f32_ctx;

static void gemm_exec_f32_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    gemm_exec_f32_ctx *ctx = (gemm_exec_f32_ctx *)vctx;
    if (ctx->parts == 1u) {
        for (size_t j = 0u; j < ctx->nc; j += NC32_STRIP) {
            const size_t sc =
                ctx->nc - j < NC32_STRIP ? ctx->nc - j : NC32_STRIP;
            gemm_sub_strip_f32(ctx->ap, ctx->bp + j * ctx->kc, ctx->c + j,
                               ctx->ldc, 0u, ctx->m, sc, ctx->kc);
        }
        return;
    }
    gemm_sub_dyn_f32(ctx->ap, ctx->bp, ctx->c, ctx->ldc, ctx->m, ctx->nc,
                     ctx->kc, ctx->strip_cols, ctx->row_chunk, ctx->n_rchunks,
                     ctx->total_tasks, &ctx->next_task);
}

static bm_status gemm_sub_f32(size_t m, size_t n, size_t k, const float *a,
                              size_t lda, int ta, const float *b, size_t ldb,
                              int tb, float *c, size_t ldc, uint32_t threads,
                              void *scratch, size_t scratch_bytes)
{
    if (m == 0u || n == 0u || k == 0u) {
        return BM_OK;
    }
    if (!bm_sme_present()) {
        gemm_sub_fallback_f32(m, n, k, a, lda, ta, b, ldb, tb, c, ldc);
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
    const size_t need_bytes = (m_pad * kc_step + nc_step * kc_step) *
                              sizeof(float);
    void *owned = NULL;
    size_t owned_bytes = 0u;
    void *buf = scratch;
    if (buf == NULL || scratch_bytes < need_bytes) {
        owned = scratch_acquire(need_bytes, &owned_bytes);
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
        (threads == 1u || flops < 8.0e6 || (m <= MR32 && n <= NR32))
            ? 1u
            : want_eng;
    const uint32_t pack_max =
        threads == 1u ? 1u : clamp_threads(threads, perf_core_count());

    for (size_t p0 = 0u; p0 < k; p0 += kc_step) {
        const size_t kc = k - p0 < kc_step ? k - p0 : kc_step;
        const size_t ba = m_pad / MR32;
        for (size_t j0 = 0u; j0 < n; j0 += nc_step) {
            const size_t nc = n - j0 < nc_step ? n - j0 : nc_step;
            const size_t bb = round_up_sz(nc, NR32) / NR32;
            const size_t cur_ba = (j0 == 0u) ? ba : 0u;
            const size_t tot_pack = cur_ba + bb;
            const size_t pack_bytes =
                (cur_ba * MR32 + bb * NR32) * kc * sizeof(float);
            uint32_t p_parts = 1u;
            if (pack_max > 1u && pack_bytes >= (512u << 10) && tot_pack >= 4u) {
                p_parts = tot_pack < pack_max ? (uint32_t)tot_pack : pack_max;
            }
            pack_ab_f32_ctx pctx = {
                .a = a,
                .b = b,
                .lda = lda,
                .ldb = ldb,
                .ta = ta,
                .tb = tb,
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
                pack_ab_f32_worker(&pctx, 0u);
            } else {
                bm_sme_pool_run(pack_ab_f32_worker, &pctx, p_parts);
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
            gemm_exec_f32_ctx ectx = {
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
                .parts = eng_parts,
            };
            atomic_init(&ectx.next_task, 0u);
            if (eng_parts == 1u) {
                gemm_exec_f32_worker(&ectx, 0u);
            } else {
                bm_sme_pool_run(gemm_exec_f32_worker, &ectx, eng_parts);
            }
        }
    }

    if (owned != NULL) {
        scratch_release(owned, owned_bytes);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Multi-threaded Symmetric Triangular SYRK: C -= L*L^T (lower) or U^T*U (upper)
// Supports row/col sub-range [r_start, r_end) x [c_start, c_end) with
// r_start % 32 == 0 and c_start % 32 == 0 (for whole-machine hetero splits).
// ---------------------------------------------------------------------------

typedef struct {
    bm_lapack_uplo uplo;
    const double *a;
    size_t lda, n, p0, kc, nblks;
    double *packed;
    uint32_t parts;
} syrk_pack_f64_ctx;

static void syrk_pack_f64_worker(void *vctx, uint32_t idx)
{
    syrk_pack_f64_ctx *ctx = (syrk_pack_f64_ctx *)vctx;
    // Pack contiguous [kc][MR64=16] blocks (even count = 2*nblks so bp1 is
    // always valid even on the last trailing column block!).
    const size_t mblks = ctx->nblks * 2u;
    const size_t b0 = (mblks * idx) / ctx->parts;
    const size_t b1 = (mblks * (idx + 1u)) / ctx->parts;
    for (size_t b = b0; b < b1; b++) {
        const size_t i = b * MR64;
        double *dst = ctx->packed + b * ctx->kc * MR64;
        if (i >= ctx->n) {
            memset(dst, 0, ctx->kc * MR64 * sizeof(double));
            continue;
        }
        const size_t len = ctx->n - i < MR64 ? ctx->n - i : MR64;
        if (ctx->uplo == BM_LAPACK_LOWER) {
            pack_trans_block_f64(ctx->a + i * ctx->lda + ctx->p0, ctx->lda, len,
                                 ctx->kc, MR64, dst);
        } else {
            pack_copy_block_f64(ctx->a + ctx->p0 * ctx->lda + i, ctx->lda,
                                ctx->kc, len, MR64, dst);
        }
    }
}

typedef struct {
    bm_lapack_uplo uplo;
    const double *packed;
    double *c;
    size_t ldc, n, kc;
    size_t blk_start, blk_count;
    size_t c_start, c_end;
    uint32_t parts;
    _Atomic size_t next_b;
} syrk_exec_f64_ctx;

static void syrk_exec_f64_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    syrk_exec_f64_ctx *ctx = (syrk_exec_f64_ctx *)vctx;
    size_t bs = ctx->blk_start;
    size_t be = ctx->blk_start + ctx->blk_count;
    if (ctx->uplo == BM_LAPACK_LOWER) {
        size_t min_b = ctx->c_start / NR64;
        if (bs < min_b) {
            bs = min_b;
        }
    } else {
        size_t max_b = (ctx->c_end + NR64 - 1u) / NR64;
        if (be > max_b) {
            be = max_b;
        }
    }
    if (bs >= be) {
        return;
    }
    if (ctx->parts == 1u) {
        syrk_band_f64(ctx->packed, ctx->c, ctx->ldc, ctx->n, ctx->kc, ctx->uplo,
                      bs, be, ctx->c_start, ctx->c_end);
        return;
    }
    // Single-streaming-entry longest-job-first dynamic row-block claiming
    // self-balances across both P-core clusters with one smstart/smstop.
    syrk_band_dyn_f64(ctx->packed, ctx->c, ctx->ldc, ctx->n, ctx->kc, ctx->uplo,
                      bs, be, ctx->c_start, ctx->c_end, &ctx->next_b);
}

static bm_status syrk_sub_f64_range(bm_lapack_uplo uplo, size_t n, size_t k,
                                    const double *a, size_t lda, double *c,
                                    size_t ldc, size_t r_start, size_t r_end,
                                    size_t c_start, size_t c_end,
                                    uint32_t threads, void *scratch,
                                    size_t scratch_bytes)
{
    if (n == 0u || k == 0u || r_start >= r_end || c_start >= c_end) {
        return BM_OK;
    }
    if (!bm_sme_f64_present()) {
        syrk_sub_fallback_f64(uplo, n, k, a, lda, c, ldc, r_start, r_end,
                              c_start, c_end);
        return BM_OK;
    }

    const size_t kc_step = k < KC64_SYRK_MAX ? k : KC64_SYRK_MAX;
    const size_t n_pad = round_up_sz(n, NR64);
    const size_t nblks = n_pad / NR64;
    const size_t need_bytes = n_pad * kc_step * sizeof(double);
    void *owned = NULL;
    size_t owned_bytes = 0u;
    void *buf = scratch;
    if (buf == NULL || scratch_bytes < need_bytes) {
        owned = scratch_acquire(need_bytes, &owned_bytes);
        if (owned == NULL) {
            return BM_ERR_MEMORY;
        }
        buf = owned;
    }
    double *packed = (double *)buf;

    const size_t blk_start = r_start / NR64;
    const size_t blk_end = (r_end + NR64 - 1u) / NR64;
    const size_t blk_count = blk_end > blk_start ? blk_end - blk_start : 0u;
    const double flops =
        (double)(r_end - r_start) * (double)(c_end - c_start) * (double)k;
    const uint32_t want_eng =
        (flops >= 6.0e6) ? sme_span_threads(threads) : clamp_threads(threads, 2u);
    uint32_t eng_parts =
        (threads == 1u || flops < 2.0e6 || blk_count < 2u)
            ? 1u
            : want_eng;
    if (eng_parts > blk_count) {
        eng_parts = (uint32_t)blk_count;
    }
    const uint32_t pack_max =
        threads == 1u ? 1u : clamp_threads(threads, perf_core_count());

    for (size_t p0 = 0u; p0 < k; p0 += kc_step) {
        const size_t kc = k - p0 < kc_step ? k - p0 : kc_step;
        const size_t pack_bytes = n_pad * kc * sizeof(double);
        uint32_t p_parts = 1u;
        if (pack_max > 1u && pack_bytes >= (512u << 10) && nblks >= 4u) {
            p_parts = nblks < pack_max ? (uint32_t)nblks : pack_max;
        }
        syrk_pack_f64_ctx pctx = {
            .uplo = uplo,
            .a = a,
            .lda = lda,
            .n = n,
            .p0 = p0,
            .kc = kc,
            .nblks = nblks,
            .packed = packed,
            .parts = p_parts,
        };
        if (p_parts == 1u) {
            syrk_pack_f64_worker(&pctx, 0u);
        } else {
            bm_sme_pool_run(syrk_pack_f64_worker, &pctx, p_parts);
        }

        syrk_exec_f64_ctx ectx = {
            .uplo = uplo,
            .packed = packed,
            .c = c,
            .ldc = ldc,
            .n = r_end,
            .kc = kc,
            .blk_start = blk_start,
            .blk_count = blk_count,
            .c_start = c_start,
            .c_end = c_end,
            .parts = eng_parts,
        };
        atomic_init(&ectx.next_b, 0u);
        if (eng_parts == 1u) {
            syrk_exec_f64_worker(&ectx, 0u);
        } else {
            bm_sme_pool_run(syrk_exec_f64_worker, &ectx, eng_parts);
        }
    }

    if (owned != NULL) {
        scratch_release(owned, owned_bytes);
    }
    return BM_OK;
}

typedef struct {
    bm_lapack_uplo uplo;
    const float *a;
    size_t lda, n, p0, kc, b_start, b_end;
    float *packed;
    uint32_t parts;
} syrk_pack_f32_ctx;

static void syrk_pack_f32_worker(void *vctx, uint32_t idx)
{
    syrk_pack_f32_ctx *ctx = (syrk_pack_f32_ctx *)vctx;
    const size_t cnt = ctx->b_end - ctx->b_start;
    const size_t b0 = ctx->b_start + (cnt * idx) / ctx->parts;
    const size_t b1 = ctx->b_start + (cnt * (idx + 1u)) / ctx->parts;
    for (size_t b = b0; b < b1; b++) {
        const size_t i = b * NR32;
        const size_t len = ctx->n - i < NR32 ? ctx->n - i : NR32;
        float *dst = ctx->packed + b * ctx->kc * NR32;
        if (ctx->uplo == BM_LAPACK_LOWER) {
            pack_trans_block_f32(ctx->a + i * ctx->lda + ctx->p0, ctx->lda, len,
                                 ctx->kc, dst);
        } else {
            pack_copy_block_f32(ctx->a + ctx->p0 * ctx->lda + i, ctx->lda,
                                ctx->kc, len, dst);
        }
    }
}

typedef struct {
    bm_lapack_uplo uplo;
    const float *packed;
    float *c;
    size_t ldc, n, kc;
    size_t blk_start, blk_count;
    size_t c_start, c_end;
    uint32_t parts;
    _Atomic size_t next_b;
} syrk_exec_f32_ctx;

static void syrk_exec_f32_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    syrk_exec_f32_ctx *ctx = (syrk_exec_f32_ctx *)vctx;
    size_t bs = ctx->blk_start;
    size_t be = ctx->blk_start + ctx->blk_count;
    if (ctx->uplo == BM_LAPACK_LOWER) {
        size_t min_b = ctx->c_start / NR32;
        if (bs < min_b) {
            bs = min_b;
        }
    } else {
        size_t max_b = (ctx->c_end + NR32 - 1u) / NR32;
        if (be > max_b) {
            be = max_b;
        }
    }
    if (bs >= be) {
        return;
    }
    if (ctx->parts == 1u) {
        syrk_band_f32(ctx->packed, ctx->c, ctx->ldc, ctx->n, ctx->kc, ctx->uplo,
                      bs, be, ctx->c_start, ctx->c_end);
        return;
    }
    syrk_band_dyn_f32(ctx->packed, ctx->c, ctx->ldc, ctx->n, ctx->kc, ctx->uplo,
                      bs, be, ctx->c_start, ctx->c_end, &ctx->next_b);
}

static bm_status syrk_sub_f32_range(bm_lapack_uplo uplo, size_t n, size_t k,
                                    const float *a, size_t lda, float *c,
                                    size_t ldc, size_t r_start, size_t r_end,
                                    size_t c_start, size_t c_end,
                                    uint32_t threads, void *scratch,
                                    size_t scratch_bytes)
{
    if (n == 0u || k == 0u || r_start >= r_end || c_start >= c_end) {
        return BM_OK;
    }
    if (!bm_sme_present()) {
        syrk_sub_fallback_f32(uplo, n, k, a, lda, c, ldc, r_start, r_end,
                              c_start, c_end);
        return BM_OK;
    }

    const size_t kc_step = k < KC32_SYRK_MAX ? k : KC32_SYRK_MAX;
    const size_t n_pad = round_up_sz(n, NR32);
    const size_t nblks = n_pad / NR32;
    const size_t need_bytes = n_pad * kc_step * sizeof(float);
    void *owned = NULL;
    size_t owned_bytes = 0u;
    void *buf = scratch;
    if (buf == NULL || scratch_bytes < need_bytes) {
        owned = scratch_acquire(need_bytes, &owned_bytes);
        if (owned == NULL) {
            return BM_ERR_MEMORY;
        }
        buf = owned;
    }
    float *packed = (float *)buf;

    const size_t blk_start = r_start / NR32;
    const size_t blk_end = (r_end + NR32 - 1u) / NR32;
    const size_t blk_count = blk_end > blk_start ? blk_end - blk_start : 0u;
    const double flops =
        (double)(r_end - r_start) * (double)(c_end - c_start) * (double)k;
    const uint32_t want_eng =
        (flops >= 1.6e7) ? sme_span_threads(threads) : clamp_threads(threads, 2u);
    uint32_t eng_parts =
        (threads == 1u || flops < 8.0e6 || blk_count < 2u)
            ? 1u
            : want_eng;
    if (eng_parts > blk_count) {
        eng_parts = (uint32_t)blk_count;
    }
    const uint32_t pack_max =
        threads == 1u ? 1u : clamp_threads(threads, perf_core_count());

    const size_t min_idx = r_start < c_start ? r_start : c_start;
    const size_t max_idx = r_end > c_end ? r_end : c_end;
    const size_t pack_b0 = min_idx / NR32;
    const size_t pack_b1 =
        (max_idx + NR32 - 1u) / NR32 < nblks ? (max_idx + NR32 - 1u) / NR32
                                             : nblks;
    const size_t pack_cnt = pack_b1 > pack_b0 ? pack_b1 - pack_b0 : 0u;

    for (size_t p0 = 0u; p0 < k; p0 += kc_step) {
        const size_t kc = k - p0 < kc_step ? k - p0 : kc_step;
        const size_t pack_bytes = pack_cnt * NR32 * kc * sizeof(float);
        uint32_t p_parts = 1u;
        if (pack_max > 1u && pack_bytes >= (256u << 10) && pack_cnt >= 4u) {
            p_parts = pack_cnt < pack_max ? (uint32_t)pack_cnt : pack_max;
        }
        syrk_pack_f32_ctx pctx = {
            .uplo = uplo,
            .a = a,
            .lda = lda,
            .n = n,
            .p0 = p0,
            .kc = kc,
            .b_start = pack_b0,
            .b_end = pack_b1,
            .packed = packed,
            .parts = p_parts,
        };
        if (p_parts == 1u) {
            syrk_pack_f32_worker(&pctx, 0u);
        } else {
            bm_sme_pool_run(syrk_pack_f32_worker, &pctx, p_parts);
        }

        syrk_exec_f32_ctx ectx = {
            .uplo = uplo,
            .packed = packed,
            .c = c,
            .ldc = ldc,
            .n = r_end,
            .kc = kc,
            .blk_start = blk_start,
            .blk_count = blk_count,
            .c_start = c_start,
            .c_end = c_end,
            .parts = eng_parts,
        };
        atomic_init(&ectx.next_b, 0u);
        if (eng_parts == 1u) {
            syrk_exec_f32_worker(&ectx, 0u);
        } else {
            bm_sme_pool_run(syrk_exec_f32_worker, &ectx, eng_parts);
        }
    }

    if (owned != NULL) {
        scratch_release(owned, owned_bytes);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Recursive Blocked TRSM (FP64 & FP32) — all 16 (side, uplo, trans, diag) modes
// ---------------------------------------------------------------------------

typedef struct {
    double *b;
    size_t ldb, m, n;
    double alpha;
    uint32_t parts;
} scale_f64_ctx;

static void scale_f64_worker(void *vctx, uint32_t idx)
{
    scale_f64_ctx *ctx = (scale_f64_ctx *)vctx;
    const size_t r0 = (ctx->m * idx) / ctx->parts;
    const size_t r1 = (ctx->m * (idx + 1u)) / ctx->parts;
    const float64x2_t va = vdupq_n_f64(ctx->alpha);
    for (size_t i = r0; i < r1; i++) {
        double *row = ctx->b + i * ctx->ldb;
        if (ctx->alpha == 0.0) {
            memset(row, 0, ctx->n * sizeof(double));
        } else {
            size_t j = 0u;
            for (; j + 4u <= ctx->n; j += 4u) {
                vst1q_f64(row + j, vmulq_f64(vld1q_f64(row + j), va));
                vst1q_f64(row + j + 2u, vmulq_f64(vld1q_f64(row + j + 2u), va));
            }
            for (; j < ctx->n; j++) {
                row[j] *= ctx->alpha;
            }
        }
    }
}

static void scale_mat_f64(double *b, size_t ldb, size_t m, size_t n,
                          double alpha, uint32_t threads)
{
    if (alpha == 1.0 || m == 0u || n == 0u) {
        return;
    }
    uint32_t p = (threads == 1u || m * n < 32768u || m < 4u)
                     ? 1u
                     : clamp_threads(threads, perf_core_count());
    if (p > m) {
        p = (uint32_t)m;
    }
    scale_f64_ctx ctx = {b, ldb, m, n, alpha, p};
    if (p == 1u) {
        scale_f64_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(scale_f64_worker, &ctx, p);
    }
}

typedef struct {
    bm_lapack_uplo uplo;
    bm_lapack_trans trans;
    bm_lapack_diag diag;
    size_t m, n;
    const double *a;
    size_t lda;
    double *b;
    size_t ldb;
    uint32_t parts;
} trsm_leaf_f64_ctx;

// Left leaf: op(A) * X = B, m <= 32, L1-tiled in 32-col contiguous stack
// blocks to avoid power-of-2 ldb aliasing across P-cores.
static void trsm_leaf_left_f64_worker(void *vctx, uint32_t idx)
{
    trsm_leaf_f64_ctx *ctx = (trsm_leaf_f64_ctx *)vctx;
    const size_t c0 = (ctx->n * idx) / ctx->parts;
    const size_t c1 = (ctx->n * (idx + 1u)) / ctx->parts;
    if (c0 >= c1) {
        return;
    }
    const size_t m = ctx->m;
    const double *a = ctx->a;
    const size_t lda = ctx->lda;
    double *b = ctx->b;
    const size_t ldb = ctx->ldb;
    const int fwd = (ctx->uplo == BM_LAPACK_LOWER) ==
                    (ctx->trans == BM_LAPACK_NO_TRANS);
    const int ta = ctx->trans == BM_LAPACK_TRANS;
    const int is_unit_diag = ctx->diag == BM_LAPACK_UNIT;

    double at[32][32];
    double inv_diag[32];
    for (size_t i = 0u; i < m; i++) {
        if (!is_unit_diag) {
            inv_diag[i] = 1.0 / a[i * lda + i];
        }
        const size_t kb = fwd ? (i + 1u) : 0u;
        const size_t ke = fwd ? m : i;
        for (size_t k = kb; k < ke; k++) {
            at[i][k] = ta ? a[i * lda + k] : a[k * lda + i];
        }
    }

    double bt[32][32];
    for (size_t j0 = c0; j0 < c1; j0 += 32u) {
        const size_t jb = c1 - j0 < 32u ? c1 - j0 : 32u;
        for (size_t i = 0u; i < m; i++) {
            memcpy(bt[i], b + i * ldb + j0, jb * sizeof(double));
        }
        for (size_t step = 0u; step < m; step++) {
            const size_t i = fwd ? step : (m - 1u - step);
            double *bi = bt[i];
            if (!is_unit_diag) {
                const double inv = inv_diag[i];
                const float64x2_t vinv = vdupq_n_f64(inv);
                size_t j = 0u;
                for (; j + 4u <= jb; j += 4u) {
                    vst1q_f64(bi + j, vmulq_f64(vld1q_f64(bi + j), vinv));
                    vst1q_f64(bi + j + 2u,
                              vmulq_f64(vld1q_f64(bi + j + 2u), vinv));
                }
                for (; j < jb; j++) {
                    bi[j] *= inv;
                }
            }
            const size_t kb = fwd ? (i + 1u) : 0u;
            const size_t ke = fwd ? m : i;
            for (size_t k = kb; k < ke; k++) {
                const double aik = at[i][k];
                if (aik == 0.0) {
                    continue;
                }
                const float64x2_t va = vdupq_n_f64(aik);
                double *bk = bt[k];
                size_t j = 0u;
                for (; j + 8u <= jb; j += 8u) {
                    vst1q_f64(bk + j,
                              vfmsq_f64(vld1q_f64(bk + j), va,
                                        vld1q_f64(bi + j)));
                    vst1q_f64(bk + j + 2u,
                              vfmsq_f64(vld1q_f64(bk + j + 2u), va,
                                        vld1q_f64(bi + j + 2u)));
                    vst1q_f64(bk + j + 4u,
                              vfmsq_f64(vld1q_f64(bk + j + 4u), va,
                                        vld1q_f64(bi + j + 4u)));
                    vst1q_f64(bk + j + 6u,
                              vfmsq_f64(vld1q_f64(bk + j + 6u), va,
                                        vld1q_f64(bi + j + 6u)));
                }
                for (; j + 2u <= jb; j += 2u) {
                    vst1q_f64(bk + j,
                              vfmsq_f64(vld1q_f64(bk + j), va,
                                        vld1q_f64(bi + j)));
                }
                for (; j < jb; j++) {
                    bk[j] -= aik * bi[j];
                }
            }
        }
        for (size_t i = 0u; i < m; i++) {
            memcpy(b + i * ldb + j0, bt[i], jb * sizeof(double));
        }
    }
}

// Right leaf: X * op(A) = B, n <= 32, NEON-vectorized across 8 rows at a time
// (4 independent FMA accumulators) over L1-contiguous bt[32][8] and at[32][32].
static void trsm_leaf_right_f64_worker(void *vctx, uint32_t idx)
{
    trsm_leaf_f64_ctx *ctx = (trsm_leaf_f64_ctx *)vctx;
    const size_t r0 = (ctx->m * idx) / ctx->parts;
    const size_t r1 = (ctx->m * (idx + 1u)) / ctx->parts;
    if (r0 >= r1) {
        return;
    }
    const size_t n = ctx->n;
    const double *a = ctx->a;
    const size_t lda = ctx->lda;
    double *b = ctx->b;
    const size_t ldb = ctx->ldb;
    const int fwd = (ctx->uplo == BM_LAPACK_UPPER) ==
                    (ctx->trans == BM_LAPACK_NO_TRANS);
    const int ta = ctx->trans == BM_LAPACK_TRANS;
    const int is_unit_diag = ctx->diag == BM_LAPACK_UNIT;

    double at[32][32];
    double inv_diag[32];
    for (size_t j = 0u; j < n; j++) {
        if (!is_unit_diag) {
            inv_diag[j] = 1.0 / a[j * lda + j];
        }
        const size_t kb = fwd ? 0u : (j + 1u);
        const size_t ke = fwd ? j : n;
        for (size_t k = kb; k < ke; k++) {
            at[j][k] = ta ? a[j * lda + k] : a[k * lda + j];
        }
    }

    double bt[32][8];
    size_t i = r0;
    for (; i + 8u <= r1; i += 8u) {
        double *b0 = b + (i + 0u) * ldb, *b1 = b + (i + 1u) * ldb;
        double *b2 = b + (i + 2u) * ldb, *b3 = b + (i + 3u) * ldb;
        double *b4 = b + (i + 4u) * ldb, *b5 = b + (i + 5u) * ldb;
        double *b6 = b + (i + 6u) * ldb, *b7 = b + (i + 7u) * ldb;
        size_t k = 0u;
        for (; k + 2u <= n; k += 2u) {
            trn2x2_f64(vld1q_f64(b0 + k), vld1q_f64(b1 + k), bt[k], 8u, 0u);
            trn2x2_f64(vld1q_f64(b2 + k), vld1q_f64(b3 + k), bt[k], 8u, 2u);
            trn2x2_f64(vld1q_f64(b4 + k), vld1q_f64(b5 + k), bt[k], 8u, 4u);
            trn2x2_f64(vld1q_f64(b6 + k), vld1q_f64(b7 + k), bt[k], 8u, 6u);
        }
        for (; k < n; k++) {
            bt[k][0] = b0[k];
            bt[k][1] = b1[k];
            bt[k][2] = b2[k];
            bt[k][3] = b3[k];
            bt[k][4] = b4[k];
            bt[k][5] = b5[k];
            bt[k][6] = b6[k];
            bt[k][7] = b7[k];
        }
        for (size_t step = 0u; step < n; step++) {
            const size_t j = fwd ? step : (n - 1u - step);
            float64x2_t x0 = vld1q_f64(bt[j] + 0u);
            float64x2_t x1 = vld1q_f64(bt[j] + 2u);
            float64x2_t x2 = vld1q_f64(bt[j] + 4u);
            float64x2_t x3 = vld1q_f64(bt[j] + 6u);
            const size_t kb = fwd ? 0u : (j + 1u);
            const size_t ke = fwd ? j : n;
            const double *aj = at[j];
            for (size_t kk = kb; kk < ke; kk++) {
                const double akj = aj[kk];
                x0 = vfmsq_n_f64(x0, vld1q_f64(bt[kk] + 0u), akj);
                x1 = vfmsq_n_f64(x1, vld1q_f64(bt[kk] + 2u), akj);
                x2 = vfmsq_n_f64(x2, vld1q_f64(bt[kk] + 4u), akj);
                x3 = vfmsq_n_f64(x3, vld1q_f64(bt[kk] + 6u), akj);
            }
            if (!is_unit_diag) {
                const double inv = inv_diag[j];
                x0 = vmulq_n_f64(x0, inv);
                x1 = vmulq_n_f64(x1, inv);
                x2 = vmulq_n_f64(x2, inv);
                x3 = vmulq_n_f64(x3, inv);
            }
            vst1q_f64(bt[j] + 0u, x0);
            vst1q_f64(bt[j] + 2u, x1);
            vst1q_f64(bt[j] + 4u, x2);
            vst1q_f64(bt[j] + 6u, x3);
        }
        k = 0u;
        for (; k + 2u <= n; k += 2u) {
            float64x2_t u0 = vld1q_f64(bt[k] + 0u), v0 = vld1q_f64(bt[k + 1u] + 0u);
            vst1q_f64(b0 + k, vtrn1q_f64(u0, v0));
            vst1q_f64(b1 + k, vtrn2q_f64(u0, v0));
            float64x2_t u1 = vld1q_f64(bt[k] + 2u), v1 = vld1q_f64(bt[k + 1u] + 2u);
            vst1q_f64(b2 + k, vtrn1q_f64(u1, v1));
            vst1q_f64(b3 + k, vtrn2q_f64(u1, v1));
            float64x2_t u2 = vld1q_f64(bt[k] + 4u), v2 = vld1q_f64(bt[k + 1u] + 4u);
            vst1q_f64(b4 + k, vtrn1q_f64(u2, v2));
            vst1q_f64(b5 + k, vtrn2q_f64(u2, v2));
            float64x2_t u3 = vld1q_f64(bt[k] + 6u), v3 = vld1q_f64(bt[k + 1u] + 6u);
            vst1q_f64(b6 + k, vtrn1q_f64(u3, v3));
            vst1q_f64(b7 + k, vtrn2q_f64(u3, v3));
        }
        for (; k < n; k++) {
            b0[k] = bt[k][0];
            b1[k] = bt[k][1];
            b2[k] = bt[k][2];
            b3[k] = bt[k][3];
            b4[k] = bt[k][4];
            b5[k] = bt[k][5];
            b6[k] = bt[k][6];
            b7[k] = bt[k][7];
        }
    }
    for (; i < r1; i++) {
        double *bi = b + i * ldb;
        double row[32];
        memcpy(row, bi, n * sizeof(double));
        for (size_t step = 0u; step < n; step++) {
            const size_t j = fwd ? step : (n - 1u - step);
            double x = row[j];
            const size_t kb = fwd ? 0u : (j + 1u);
            const size_t ke = fwd ? j : n;
            const double *aj = at[j];
            for (size_t k = kb; k < ke; k++) {
                x -= row[k] * aj[k];
            }
            if (!is_unit_diag) {
                x *= inv_diag[j];
            }
            row[j] = x;
        }
        memcpy(bi, row, n * sizeof(double));
    }
}

static bm_status trsm_rec_f64(bm_lapack_side side, bm_lapack_uplo uplo,
                              bm_lapack_trans trans, bm_lapack_diag diag,
                              size_t m, size_t n, const double *a, size_t lda,
                              double *b, size_t ldb, uint32_t threads,
                              void *scratch, size_t scratch_bytes)
{
    if (m == 0u || n == 0u) {
        return BM_OK;
    }
    if (side == BM_LAPACK_LEFT) {
        if (m <= 32u) {
            uint32_t p = (threads == 1u || m * n < 16384u || n < 64u)
                             ? 1u
                             : clamp_threads(threads, perf_core_count());
            if (p > n / 32u) {
                p = (uint32_t)(n / 32u);
                if (p < 1u) {
                    p = 1u;
                }
            }
            trsm_leaf_f64_ctx ctx = {uplo, trans, diag, m, n, a, lda, b, ldb,
                                     p};
            if (p == 1u) {
                trsm_leaf_left_f64_worker(&ctx, 0u);
            } else {
                bm_sme_pool_run(trsm_leaf_left_f64_worker, &ctx, p);
            }
            return BM_OK;
        }
        size_t m1 = m / 2u;
        if (m >= 64u) {
            m1 = (m1 + 15u) & ~(size_t)15u;
            if (m1 >= m) {
                m1 = m / 2u;
            }
        }
        const size_t m2 = m - m1;
        const int fwd = (uplo == BM_LAPACK_LOWER) ==
                        (trans == BM_LAPACK_NO_TRANS);
        const int ta = trans == BM_LAPACK_TRANS;
        bm_status st;
        if (fwd) {
            st = trsm_rec_f64(side, uplo, trans, diag, m1, n, a, lda, b, ldb,
                              threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            const double *a_off =
                ta ? (a + m1) : (a + m1 * lda);
            st = gemm_sub_f64(m2, n, m1, a_off, lda, ta, b, ldb, 0,
                              b + m1 * ldb, ldb, threads, scratch,
                              scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            return trsm_rec_f64(side, uplo, trans, diag, m2, n,
                                a + m1 * lda + m1, lda, b + m1 * ldb, ldb,
                                threads, scratch, scratch_bytes);
        } else {
            st = trsm_rec_f64(side, uplo, trans, diag, m2, n,
                              a + m1 * lda + m1, lda, b + m1 * ldb, ldb,
                              threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            const double *a_off =
                ta ? (a + m1 * lda) : (a + m1);
            st = gemm_sub_f64(m1, n, m2, a_off, lda, ta, b + m1 * ldb, ldb, 0,
                              b, ldb, threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            return trsm_rec_f64(side, uplo, trans, diag, m1, n, a, lda, b, ldb,
                                threads, scratch, scratch_bytes);
        }
    } else {
        if (n <= 32u) {
            uint32_t p = (threads == 1u || m * n < 16384u || m < 32u)
                             ? 1u
                             : clamp_threads(threads, perf_core_count());
            if (p > m / 16u) {
                p = (uint32_t)(m / 16u);
                if (p < 1u) {
                    p = 1u;
                }
            }
            trsm_leaf_f64_ctx ctx = {uplo, trans, diag, m, n, a, lda, b, ldb,
                                     p};
            if (p == 1u) {
                trsm_leaf_right_f64_worker(&ctx, 0u);
            } else {
                bm_sme_pool_run(trsm_leaf_right_f64_worker, &ctx, p);
            }
            return BM_OK;
        }
        size_t n1 = n / 2u;
        if (n >= 64u) {
            n1 = (n1 + 15u) & ~(size_t)15u;
            if (n1 >= n) {
                n1 = n / 2u;
            }
        }
        const size_t n2 = n - n1;
        const int fwd = (uplo == BM_LAPACK_UPPER) ==
                        (trans == BM_LAPACK_NO_TRANS);
        const int tb = trans == BM_LAPACK_TRANS;
        bm_status st;
        if (fwd) {
            st = trsm_rec_f64(side, uplo, trans, diag, m, n1, a, lda, b, ldb,
                              threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            const double *a_off = tb ? (a + n1 * lda) : (a + n1);
            st = gemm_sub_f64(m, n2, n1, b, ldb, 0, a_off, lda, tb, b + n1, ldb,
                              threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            return trsm_rec_f64(side, uplo, trans, diag, m, n2,
                                a + n1 * lda + n1, lda, b + n1, ldb, threads,
                                scratch, scratch_bytes);
        } else {
            st = trsm_rec_f64(side, uplo, trans, diag, m, n2,
                              a + n1 * lda + n1, lda, b + n1, ldb, threads,
                              scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            const double *a_off = tb ? (a + n1) : (a + n1 * lda);
            st = gemm_sub_f64(m, n1, n2, b + n1, ldb, 0, a_off, lda, tb, b, ldb,
                              threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            return trsm_rec_f64(side, uplo, trans, diag, m, n1, a, lda, b, ldb,
                                threads, scratch, scratch_bytes);
        }
    }
}

typedef struct {
    float *b;
    size_t ldb, m, n;
    float alpha;
    uint32_t parts;
} scale_f32_ctx;

static void scale_f32_worker(void *vctx, uint32_t idx)
{
    scale_f32_ctx *ctx = (scale_f32_ctx *)vctx;
    const size_t r0 = (ctx->m * idx) / ctx->parts;
    const size_t r1 = (ctx->m * (idx + 1u)) / ctx->parts;
    const float32x4_t va = vdupq_n_f32(ctx->alpha);
    for (size_t i = r0; i < r1; i++) {
        float *row = ctx->b + i * ctx->ldb;
        if (ctx->alpha == 0.0f) {
            memset(row, 0, ctx->n * sizeof(float));
        } else {
            size_t j = 0u;
            for (; j + 8u <= ctx->n; j += 8u) {
                vst1q_f32(row + j, vmulq_f32(vld1q_f32(row + j), va));
                vst1q_f32(row + j + 4u, vmulq_f32(vld1q_f32(row + j + 4u), va));
            }
            for (; j < ctx->n; j++) {
                row[j] *= ctx->alpha;
            }
        }
    }
}

static void scale_mat_f32(float *b, size_t ldb, size_t m, size_t n, float alpha,
                          uint32_t threads)
{
    if (alpha == 1.0f || m == 0u || n == 0u) {
        return;
    }
    uint32_t p = (threads == 1u || m * n < 65536u || m < 4u)
                     ? 1u
                     : clamp_threads(threads, perf_core_count());
    if (p > m) {
        p = (uint32_t)m;
    }
    scale_f32_ctx ctx = {b, ldb, m, n, alpha, p};
    if (p == 1u) {
        scale_f32_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(scale_f32_worker, &ctx, p);
    }
}

typedef struct {
    bm_lapack_uplo uplo;
    bm_lapack_trans trans;
    bm_lapack_diag diag;
    size_t m, n;
    const float *a;
    size_t lda;
    float *b;
    size_t ldb;
    uint32_t parts;
} trsm_leaf_f32_ctx;

static void trsm_leaf_left_f32_worker(void *vctx, uint32_t idx)
{
    trsm_leaf_f32_ctx *ctx = (trsm_leaf_f32_ctx *)vctx;
    const size_t c0 = (ctx->n * idx) / ctx->parts;
    const size_t c1 = (ctx->n * (idx + 1u)) / ctx->parts;
    if (c0 >= c1) {
        return;
    }
    const size_t m = ctx->m;
    const float *a = ctx->a;
    const size_t lda = ctx->lda;
    float *b = ctx->b;
    const size_t ldb = ctx->ldb;
    const int fwd = (ctx->uplo == BM_LAPACK_LOWER) ==
                    (ctx->trans == BM_LAPACK_NO_TRANS);
    const int ta = ctx->trans == BM_LAPACK_TRANS;
    const int is_unit_diag = ctx->diag == BM_LAPACK_UNIT;

    float at[32][32];
    float inv_diag[32];
    for (size_t i = 0u; i < m; i++) {
        if (!is_unit_diag) {
            inv_diag[i] = 1.0f / a[i * lda + i];
        }
        const size_t kb = fwd ? (i + 1u) : 0u;
        const size_t ke = fwd ? m : i;
        for (size_t k = kb; k < ke; k++) {
            at[i][k] = ta ? a[i * lda + k] : a[k * lda + i];
        }
    }

    float bt[32][64];
    for (size_t j0 = c0; j0 < c1; j0 += 64u) {
        const size_t jb = c1 - j0 < 64u ? c1 - j0 : 64u;
        for (size_t i = 0u; i < m; i++) {
            memcpy(bt[i], b + i * ldb + j0, jb * sizeof(float));
        }
        for (size_t step = 0u; step < m; step++) {
            const size_t i = fwd ? step : (m - 1u - step);
            float *bi = bt[i];
            if (!is_unit_diag) {
                const float inv = inv_diag[i];
                const float32x4_t vinv = vdupq_n_f32(inv);
                size_t j = 0u;
                for (; j + 8u <= jb; j += 8u) {
                    vst1q_f32(bi + j, vmulq_f32(vld1q_f32(bi + j), vinv));
                    vst1q_f32(bi + j + 4u,
                              vmulq_f32(vld1q_f32(bi + j + 4u), vinv));
                }
                for (; j < jb; j++) {
                    bi[j] *= inv;
                }
            }
            const size_t kb = fwd ? (i + 1u) : 0u;
            const size_t ke = fwd ? m : i;
            for (size_t k = kb; k < ke; k++) {
                const float aik = at[i][k];
                if (aik == 0.0f) {
                    continue;
                }
                const float32x4_t va = vdupq_n_f32(aik);
                float *bk = bt[k];
                size_t j = 0u;
                for (; j + 16u <= jb; j += 16u) {
                    vst1q_f32(bk + j,
                              vfmsq_f32(vld1q_f32(bk + j), va,
                                        vld1q_f32(bi + j)));
                    vst1q_f32(bk + j + 4u,
                              vfmsq_f32(vld1q_f32(bk + j + 4u), va,
                                        vld1q_f32(bi + j + 4u)));
                    vst1q_f32(bk + j + 8u,
                              vfmsq_f32(vld1q_f32(bk + j + 8u), va,
                                        vld1q_f32(bi + j + 8u)));
                    vst1q_f32(bk + j + 12u,
                              vfmsq_f32(vld1q_f32(bk + j + 12u), va,
                                        vld1q_f32(bi + j + 12u)));
                }
                for (; j + 4u <= jb; j += 4u) {
                    vst1q_f32(bk + j,
                              vfmsq_f32(vld1q_f32(bk + j), va,
                                        vld1q_f32(bi + j)));
                }
                for (; j < jb; j++) {
                    bk[j] -= aik * bi[j];
                }
            }
        }
        for (size_t i = 0u; i < m; i++) {
            memcpy(b + i * ldb + j0, bt[i], jb * sizeof(float));
        }
    }
}

static inline void trn4x4_f32_16(float32x4_t r0, float32x4_t r1, float32x4_t r2,
                                 float32x4_t r3, float *dst, size_t g)
{
    float32x4_t t0 = vtrn1q_f32(r0, r1);
    float32x4_t t1 = vtrn2q_f32(r0, r1);
    float32x4_t t2 = vtrn1q_f32(r2, r3);
    float32x4_t t3 = vtrn2q_f32(r2, r3);
    vst1q_f32(dst + 0u * 16u + g,
              vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0),
                                               vreinterpretq_f64_f32(t2))));
    vst1q_f32(dst + 1u * 16u + g,
              vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1),
                                               vreinterpretq_f64_f32(t3))));
    vst1q_f32(dst + 2u * 16u + g,
              vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0),
                                               vreinterpretq_f64_f32(t2))));
    vst1q_f32(dst + 3u * 16u + g,
              vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1),
                                               vreinterpretq_f64_f32(t3))));
}

static inline void trn4x4_f32_out(const float *src, size_t g, float *r0,
                                  float *r1, float *r2, float *r3)
{
    float32x4_t a0 = vld1q_f32(src + 0u * 16u + g);
    float32x4_t a1 = vld1q_f32(src + 1u * 16u + g);
    float32x4_t a2 = vld1q_f32(src + 2u * 16u + g);
    float32x4_t a3 = vld1q_f32(src + 3u * 16u + g);
    float32x4_t t0 = vtrn1q_f32(a0, a1);
    float32x4_t t1 = vtrn2q_f32(a0, a1);
    float32x4_t t2 = vtrn1q_f32(a2, a3);
    float32x4_t t3 = vtrn2q_f32(a2, a3);
    vst1q_f32(r0, vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0),
                                                   vreinterpretq_f64_f32(t2))));
    vst1q_f32(r1, vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1),
                                                   vreinterpretq_f64_f32(t3))));
    vst1q_f32(r2, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0),
                                                   vreinterpretq_f64_f32(t2))));
    vst1q_f32(r3, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1),
                                                   vreinterpretq_f64_f32(t3))));
}

static void trsm_leaf_right_f32_worker(void *vctx, uint32_t idx)
{
    trsm_leaf_f32_ctx *ctx = (trsm_leaf_f32_ctx *)vctx;
    const size_t r0 = (ctx->m * idx) / ctx->parts;
    const size_t r1 = (ctx->m * (idx + 1u)) / ctx->parts;
    if (r0 >= r1) {
        return;
    }
    const size_t n = ctx->n;
    const float *a = ctx->a;
    const size_t lda = ctx->lda;
    float *b = ctx->b;
    const size_t ldb = ctx->ldb;
    const int fwd = (ctx->uplo == BM_LAPACK_UPPER) ==
                    (ctx->trans == BM_LAPACK_NO_TRANS);
    const int ta = ctx->trans == BM_LAPACK_TRANS;
    const int is_unit_diag = ctx->diag == BM_LAPACK_UNIT;

    float at[32][32];
    float inv_diag[32];
    for (size_t j = 0u; j < n; j++) {
        if (!is_unit_diag) {
            inv_diag[j] = 1.0f / a[j * lda + j];
        }
        const size_t kb = fwd ? 0u : (j + 1u);
        const size_t ke = fwd ? j : n;
        for (size_t k = kb; k < ke; k++) {
            at[j][k] = ta ? a[j * lda + k] : a[k * lda + j];
        }
    }

    float bt[32][16];
    size_t i = r0;
    for (; i + 16u <= r1; i += 16u) {
        float *rows[16];
        for (size_t q = 0u; q < 16u; q++) {
            rows[q] = b + (i + q) * ldb;
        }
        size_t k = 0u;
        for (; k + 4u <= n; k += 4u) {
            trn4x4_f32_16(vld1q_f32(rows[0] + k), vld1q_f32(rows[1] + k),
                          vld1q_f32(rows[2] + k), vld1q_f32(rows[3] + k),
                          bt[k], 0u);
            trn4x4_f32_16(vld1q_f32(rows[4] + k), vld1q_f32(rows[5] + k),
                          vld1q_f32(rows[6] + k), vld1q_f32(rows[7] + k),
                          bt[k], 4u);
            trn4x4_f32_16(vld1q_f32(rows[8] + k), vld1q_f32(rows[9] + k),
                          vld1q_f32(rows[10] + k), vld1q_f32(rows[11] + k),
                          bt[k], 8u);
            trn4x4_f32_16(vld1q_f32(rows[12] + k), vld1q_f32(rows[13] + k),
                          vld1q_f32(rows[14] + k), vld1q_f32(rows[15] + k),
                          bt[k], 12u);
        }
        for (; k < n; k++) {
            for (size_t q = 0u; q < 16u; q++) {
                bt[k][q] = rows[q][k];
            }
        }
        for (size_t step = 0u; step < n; step++) {
            const size_t j = fwd ? step : (n - 1u - step);
            float32x4_t x0 = vld1q_f32(bt[j] + 0u);
            float32x4_t x1 = vld1q_f32(bt[j] + 4u);
            float32x4_t x2 = vld1q_f32(bt[j] + 8u);
            float32x4_t x3 = vld1q_f32(bt[j] + 12u);
            const size_t kb = fwd ? 0u : (j + 1u);
            const size_t ke = fwd ? j : n;
            const float *aj = at[j];
            for (size_t kk = kb; kk < ke; kk++) {
                const float akj = aj[kk];
                x0 = vfmsq_n_f32(x0, vld1q_f32(bt[kk] + 0u), akj);
                x1 = vfmsq_n_f32(x1, vld1q_f32(bt[kk] + 4u), akj);
                x2 = vfmsq_n_f32(x2, vld1q_f32(bt[kk] + 8u), akj);
                x3 = vfmsq_n_f32(x3, vld1q_f32(bt[kk] + 12u), akj);
            }
            if (!is_unit_diag) {
                const float inv = inv_diag[j];
                x0 = vmulq_n_f32(x0, inv);
                x1 = vmulq_n_f32(x1, inv);
                x2 = vmulq_n_f32(x2, inv);
                x3 = vmulq_n_f32(x3, inv);
            }
            vst1q_f32(bt[j] + 0u, x0);
            vst1q_f32(bt[j] + 4u, x1);
            vst1q_f32(bt[j] + 8u, x2);
            vst1q_f32(bt[j] + 12u, x3);
        }
        k = 0u;
        for (; k + 4u <= n; k += 4u) {
            trn4x4_f32_out(bt[k], 0u, rows[0] + k, rows[1] + k, rows[2] + k,
                           rows[3] + k);
            trn4x4_f32_out(bt[k], 4u, rows[4] + k, rows[5] + k, rows[6] + k,
                           rows[7] + k);
            trn4x4_f32_out(bt[k], 8u, rows[8] + k, rows[9] + k, rows[10] + k,
                           rows[11] + k);
            trn4x4_f32_out(bt[k], 12u, rows[12] + k, rows[13] + k, rows[14] + k,
                           rows[15] + k);
        }
        for (; k < n; k++) {
            for (size_t q = 0u; q < 16u; q++) {
                rows[q][k] = bt[k][q];
            }
        }
    }
    for (; i < r1; i++) {
        float *bi = b + i * ldb;
        float row[32];
        memcpy(row, bi, n * sizeof(float));
        for (size_t step = 0u; step < n; step++) {
            const size_t j = fwd ? step : (n - 1u - step);
            float x = row[j];
            const size_t kb = fwd ? 0u : (j + 1u);
            const size_t ke = fwd ? j : n;
            const float *aj = at[j];
            for (size_t k = kb; k < ke; k++) {
                x -= row[k] * aj[k];
            }
            if (!is_unit_diag) {
                x *= inv_diag[j];
            }
            row[j] = x;
        }
        memcpy(bi, row, n * sizeof(float));
    }
}

static bm_status trsm_rec_f32(bm_lapack_side side, bm_lapack_uplo uplo,
                              bm_lapack_trans trans, bm_lapack_diag diag,
                              size_t m, size_t n, const float *a, size_t lda,
                              float *b, size_t ldb, uint32_t threads,
                              void *scratch, size_t scratch_bytes)
{
    if (m == 0u || n == 0u) {
        return BM_OK;
    }
    if (side == BM_LAPACK_LEFT) {
        if (m <= 32u) {
            uint32_t p = (threads == 1u || m * n < 32768u || n < 128u)
                             ? 1u
                             : clamp_threads(threads, perf_core_count());
            if (p > n / 64u) {
                p = (uint32_t)(n / 64u);
                if (p < 1u) {
                    p = 1u;
                }
            }
            trsm_leaf_f32_ctx ctx = {uplo, trans, diag, m, n, a, lda, b, ldb,
                                     p};
            if (p == 1u) {
                trsm_leaf_left_f32_worker(&ctx, 0u);
            } else {
                bm_sme_pool_run(trsm_leaf_left_f32_worker, &ctx, p);
            }
            return BM_OK;
        }
        size_t m1 = m / 2u;
        if (m >= 64u) {
            m1 = (m1 + 31u) & ~(size_t)31u;
            if (m1 >= m) {
                m1 = m / 2u;
            }
        }
        const size_t m2 = m - m1;
        const int fwd = (uplo == BM_LAPACK_LOWER) ==
                        (trans == BM_LAPACK_NO_TRANS);
        const int ta = trans == BM_LAPACK_TRANS;
        bm_status st;
        if (fwd) {
            st = trsm_rec_f32(side, uplo, trans, diag, m1, n, a, lda, b, ldb,
                              threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            const float *a_off = ta ? (a + m1) : (a + m1 * lda);
            st = gemm_sub_f32(m2, n, m1, a_off, lda, ta, b, ldb, 0,
                              b + m1 * ldb, ldb, threads, scratch,
                              scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            return trsm_rec_f32(side, uplo, trans, diag, m2, n,
                                a + m1 * lda + m1, lda, b + m1 * ldb, ldb,
                                threads, scratch, scratch_bytes);
        } else {
            st = trsm_rec_f32(side, uplo, trans, diag, m2, n,
                              a + m1 * lda + m1, lda, b + m1 * ldb, ldb,
                              threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            const float *a_off = ta ? (a + m1 * lda) : (a + m1);
            st = gemm_sub_f32(m1, n, m2, a_off, lda, ta, b + m1 * ldb, ldb, 0,
                              b, ldb, threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            return trsm_rec_f32(side, uplo, trans, diag, m1, n, a, lda, b, ldb,
                                threads, scratch, scratch_bytes);
        }
    } else {
        if (n <= 32u) {
            uint32_t p = (threads == 1u || m * n < 32768u || m < 64u)
                             ? 1u
                             : clamp_threads(threads, perf_core_count());
            if (p > m / 32u) {
                p = (uint32_t)(m / 32u);
                if (p < 1u) {
                    p = 1u;
                }
            }
            trsm_leaf_f32_ctx ctx = {uplo, trans, diag, m, n, a, lda, b, ldb,
                                     p};
            if (p == 1u) {
                trsm_leaf_right_f32_worker(&ctx, 0u);
            } else {
                bm_sme_pool_run(trsm_leaf_right_f32_worker, &ctx, p);
            }
            return BM_OK;
        }
        size_t n1 = n / 2u;
        if (n >= 64u) {
            n1 = (n1 + 31u) & ~(size_t)31u;
            if (n1 >= n) {
                n1 = n / 2u;
            }
        }
        const size_t n2 = n - n1;
        const int fwd = (uplo == BM_LAPACK_UPPER) ==
                        (trans == BM_LAPACK_NO_TRANS);
        const int tb = trans == BM_LAPACK_TRANS;
        bm_status st;
        if (fwd) {
            st = trsm_rec_f32(side, uplo, trans, diag, m, n1, a, lda, b, ldb,
                              threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            const float *a_off = tb ? (a + n1 * lda) : (a + n1);
            st = gemm_sub_f32(m, n2, n1, b, ldb, 0, a_off, lda, tb, b + n1, ldb,
                              threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            return trsm_rec_f32(side, uplo, trans, diag, m, n2,
                                a + n1 * lda + n1, lda, b + n1, ldb, threads,
                                scratch, scratch_bytes);
        } else {
            st = trsm_rec_f32(side, uplo, trans, diag, m, n2,
                              a + n1 * lda + n1, lda, b + n1, ldb, threads,
                              scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            const float *a_off = tb ? (a + n1) : (a + n1 * lda);
            st = gemm_sub_f32(m, n1, n2, b + n1, ldb, 0, a_off, lda, tb, b, ldb,
                              threads, scratch, scratch_bytes);
            if (st != BM_OK) {
                return st;
            }
            return trsm_rec_f32(side, uplo, trans, diag, m, n1, a, lda, b, ldb,
                                threads, scratch, scratch_bytes);
        }
    }
}

static bm_status validate_trsm_args(bm_lapack_side side, bm_lapack_uplo uplo,
                                    bm_lapack_trans trans, bm_lapack_diag diag,
                                    size_t m, size_t n, const void *a,
                                    size_t lda, const void *b, size_t ldb,
                                    size_t elem)
{
    if ((side != BM_LAPACK_LEFT && side != BM_LAPACK_RIGHT) ||
        (uplo != BM_LAPACK_LOWER && uplo != BM_LAPACK_UPPER) ||
        (trans != BM_LAPACK_NO_TRANS && trans != BM_LAPACK_TRANS) ||
        (diag != BM_LAPACK_NON_UNIT && diag != BM_LAPACK_UNIT)) {
        return BM_ERR_ARG;
    }
    const size_t adim = (side == BM_LAPACK_LEFT) ? m : n;
    if (!check_mat_bounds(adim, adim, lda, elem) ||
        !check_mat_bounds(m, n, ldb, elem)) {
        return BM_ERR_ARG;
    }
    if (m > 0u && n > 0u && (a == NULL || b == NULL)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_cpu_dtrsm(bm_lapack_side side, bm_lapack_uplo uplo,
                       bm_lapack_trans trans, bm_lapack_diag diag, size_t m,
                       size_t n, double alpha, const double *a, size_t lda,
                       double *b, size_t ldb, uint32_t threads)
{
    bm_status st = validate_trsm_args(side, uplo, trans, diag, m, n, a, lda, b,
                                      ldb, sizeof(double));
    if (st != BM_OK || m == 0u || n == 0u) {
        return st;
    }
    scale_mat_f64(b, ldb, m, n, alpha, threads);
    if (alpha == 0.0) {
        return BM_OK;
    }
    const size_t side_dim = side == BM_LAPACK_LEFT ? m : n;
    size_t sc_bytes = 0u;
    void *sc = NULL;
    if (side_dim > 32u) {
        const size_t half = round_up_sz(side_dim / 2u + 16u, MR64);
        const size_t kc = half < KC64_MAX ? half : KC64_MAX;
        const size_t mp =
            round_up_sz(side == BM_LAPACK_LEFT ? half : m, MR64);
        size_t need = (mp * kc + 2097152u) * sizeof(double);
        if (need > LAPACK_SCRATCH_MAX_BYTES) {
            need = LAPACK_SCRATCH_MAX_BYTES;
        }
        sc = scratch_acquire(need, &sc_bytes);
    }
    st = trsm_rec_f64(side, uplo, trans, diag, m, n, a, lda, b, ldb, threads,
                      sc, sc_bytes);
    scratch_release(sc, sc_bytes);
    return st;
}

static bm_status trsm_u12_panel_f32(size_t jb, size_t rem_c, const float *l11,
                                    size_t lda, float *u12, size_t ldu,
                                    uint32_t threads, void *sc,
                                    size_t sc_bytes);

bm_status bm_cpu_strsm(bm_lapack_side side, bm_lapack_uplo uplo,
                       bm_lapack_trans trans, bm_lapack_diag diag, size_t m,
                       size_t n, float alpha, const float *a, size_t lda,
                       float *b, size_t ldb, uint32_t threads)
{
    bm_status st = validate_trsm_args(side, uplo, trans, diag, m, n, a, lda, b,
                                      ldb, sizeof(float));
    if (st != BM_OK || m == 0u || n == 0u) {
        return st;
    }
    scale_mat_f32(b, ldb, m, n, alpha, threads);
    if (alpha == 0.0f) {
        return BM_OK;
    }
    // Fast 10-core pre-packed Left Lower NoTrans 1-diagonal panel path (U12).
    if (side == BM_LAPACK_LEFT && uplo == BM_LAPACK_LOWER &&
        trans == BM_LAPACK_NO_TRANS && diag == BM_LAPACK_UNIT && m <= 512u &&
        n >= 128u && threads != 1u) {
        return trsm_u12_panel_f32(m, n, a, lda, b, ldb, threads, NULL, 0u);
    }
    const size_t side_dim = side == BM_LAPACK_LEFT ? m : n;
    size_t sc_bytes = 0u;
    void *sc = NULL;
    if (side_dim > 32u) {
        const size_t half = round_up_sz(side_dim / 2u + 32u, MR32);
        const size_t kc = half < KC32_MAX ? half : KC32_MAX;
        const size_t mp =
            round_up_sz(side == BM_LAPACK_LEFT ? half : m, MR32);
        size_t need = (mp * kc + 4194304u) * sizeof(float);
        if (need > LAPACK_SCRATCH_MAX_BYTES) {
            need = LAPACK_SCRATCH_MAX_BYTES;
        }
        sc = scratch_acquire(need, &sc_bytes);
    }
    st = trsm_rec_f32(side, uplo, trans, diag, m, n, a, lda, b, ldb, threads,
                      sc, sc_bytes);
    scratch_release(sc, sc_bytes);
    return st;
}

// ---------------------------------------------------------------------------
// Recursive Cholesky Factorization (POTRF) & Solve (POTRS)
// ---------------------------------------------------------------------------

// L1-resident NEON Cholesky leaf for n <= 64 (32 KB tile). Copies only the
// active triangle into a contiguous stack tile, runs 2-column unrolled NEON
// rank-1 updates, and writes back only the active triangle.
static void potf2_f64(bm_lapack_uplo uplo, size_t n, double *a, size_t lda,
                      size_t global_off, int32_t *info)
{
    double t[64][64];
    if (uplo == BM_LAPACK_LOWER) {
        // Store L^T in t[col][row] so column scaling & updates are contiguous.
        for (size_t i = 0u; i < n; i++) {
            const double *ar = a + i * lda;
            for (size_t j = 0u; j <= i; j++) {
                t[j][i] = ar[j];
            }
        }
        size_t done = n;
        for (size_t j = 0u; j < n; j++) {
            const double ajj = t[j][j];
            if (!(ajj > 0.0) || !isfinite(ajj)) {
                a[j * lda + j] = ajj;
                *info = (int32_t)(global_off + j + 1u);
                done = j;
                break;
            }
            const double ljj = sqrt(ajj);
            const double inv = 1.0 / ljj;
            t[j][j] = ljj;
            double *cj = t[j];
            const float64x2_t vinv = vdupq_n_f64(inv);
            size_t i = j + 1u;
            for (; i + 4u <= n; i += 4u) {
                vst1q_f64(cj + i, vmulq_f64(vld1q_f64(cj + i), vinv));
                vst1q_f64(cj + i + 2u, vmulq_f64(vld1q_f64(cj + i + 2u), vinv));
            }
            for (; i < n; i++) {
                cj[i] *= inv;
            }
            size_t k = j + 1u;
            for (; k + 1u < n; k += 2u) {
                const double l0 = cj[k];
                const double l1 = cj[k + 1u];
                const float64x2_t v0 = vdupq_n_f64(l0);
                const float64x2_t v1 = vdupq_n_f64(l1);
                double *c0 = t[k];
                double *c1 = t[k + 1u];
                c0[k] -= l0 * l0;
                size_t r = k + 1u;
                for (; r + 4u <= n; r += 4u) {
                    const float64x2_t x0 = vld1q_f64(cj + r);
                    const float64x2_t x1 = vld1q_f64(cj + r + 2u);
                    vst1q_f64(c0 + r, vfmsq_f64(vld1q_f64(c0 + r), v0, x0));
                    vst1q_f64(c0 + r + 2u,
                              vfmsq_f64(vld1q_f64(c0 + r + 2u), v0, x1));
                    vst1q_f64(c1 + r, vfmsq_f64(vld1q_f64(c1 + r), v1, x0));
                    vst1q_f64(c1 + r + 2u,
                              vfmsq_f64(vld1q_f64(c1 + r + 2u), v1, x1));
                }
                for (; r < n; r++) {
                    c0[r] -= l0 * cj[r];
                    c1[r] -= l1 * cj[r];
                }
            }
            for (; k < n; k++) {
                const double lkj = cj[k];
                const float64x2_t vl = vdupq_n_f64(lkj);
                double *ck = t[k];
                size_t r = k;
                for (; r + 4u <= n; r += 4u) {
                    vst1q_f64(ck + r,
                              vfmsq_f64(vld1q_f64(ck + r), vl,
                                        vld1q_f64(cj + r)));
                    vst1q_f64(ck + r + 2u,
                              vfmsq_f64(vld1q_f64(ck + r + 2u), vl,
                                        vld1q_f64(cj + r + 2u)));
                }
                for (; r < n; r++) {
                    ck[r] -= lkj * cj[r];
                }
            }
        }
        for (size_t i = 0u; i < n; i++) {
            double *ar = a + i * lda;
            const size_t jlim = i + 1u < done ? i + 1u : done;
            for (size_t j = 0u; j < jlim; j++) {
                ar[j] = t[j][i];
            }
        }
    } else {
        // Upper triangle rows are already contiguous in t[row][col].
        for (size_t i = 0u; i < n; i++) {
            memcpy(t[i] + i, a + i * lda + i, (n - i) * sizeof(double));
        }
        size_t done = n;
        for (size_t j = 0u; j < n; j++) {
            const double ajj = t[j][j];
            if (!(ajj > 0.0) || !isfinite(ajj)) {
                a[j * lda + j] = ajj;
                *info = (int32_t)(global_off + j + 1u);
                done = j;
                break;
            }
            const double ujj = sqrt(ajj);
            const double inv = 1.0 / ujj;
            t[j][j] = ujj;
            double *rj = t[j];
            const float64x2_t vinv = vdupq_n_f64(inv);
            size_t i = j + 1u;
            for (; i + 4u <= n; i += 4u) {
                vst1q_f64(rj + i, vmulq_f64(vld1q_f64(rj + i), vinv));
                vst1q_f64(rj + i + 2u, vmulq_f64(vld1q_f64(rj + i + 2u), vinv));
            }
            for (; i < n; i++) {
                rj[i] *= inv;
            }
            size_t k = j + 1u;
            for (; k + 1u < n; k += 2u) {
                const double u0 = rj[k];
                const double u1 = rj[k + 1u];
                const float64x2_t v0 = vdupq_n_f64(u0);
                const float64x2_t v1 = vdupq_n_f64(u1);
                double *r0 = t[k];
                double *r1 = t[k + 1u];
                r0[k] -= u0 * u0;
                size_t c = k + 1u;
                for (; c + 4u <= n; c += 4u) {
                    const float64x2_t x0 = vld1q_f64(rj + c);
                    const float64x2_t x1 = vld1q_f64(rj + c + 2u);
                    vst1q_f64(r0 + c, vfmsq_f64(vld1q_f64(r0 + c), v0, x0));
                    vst1q_f64(r0 + c + 2u,
                              vfmsq_f64(vld1q_f64(r0 + c + 2u), v0, x1));
                    vst1q_f64(r1 + c, vfmsq_f64(vld1q_f64(r1 + c), v1, x0));
                    vst1q_f64(r1 + c + 2u,
                              vfmsq_f64(vld1q_f64(r1 + c + 2u), v1, x1));
                }
                for (; c < n; c++) {
                    r0[c] -= u0 * rj[c];
                    r1[c] -= u1 * rj[c];
                }
            }
            for (; k < n; k++) {
                const double ujk = rj[k];
                const float64x2_t vu = vdupq_n_f64(ujk);
                double *rk = t[k];
                size_t c = k;
                for (; c + 4u <= n; c += 4u) {
                    vst1q_f64(rk + c,
                              vfmsq_f64(vld1q_f64(rk + c), vu,
                                        vld1q_f64(rj + c)));
                    vst1q_f64(rk + c + 2u,
                              vfmsq_f64(vld1q_f64(rk + c + 2u), vu,
                                        vld1q_f64(rj + c + 2u)));
                }
                for (; c < n; c++) {
                    rk[c] -= ujk * rj[c];
                }
            }
        }
        for (size_t i = 0u; i < done; i++) {
            memcpy(a + i * lda + i, t[i] + i, (n - i) * sizeof(double));
        }
    }
}

static bm_status potrf_rec_f64(bm_lapack_uplo uplo, size_t n, double *a,
                               size_t lda, size_t global_off, int32_t *info,
                               uint32_t threads, void *scratch,
                               size_t scratch_bytes)
{
    if (n <= 64u) {
        potf2_f64(uplo, n, a, lda, global_off, info);
        return BM_OK;
    }
    const uint32_t sub_th = (n <= 256u) ? 1u : threads;
    size_t n1 = n / 2u;
    n1 = (n1 + 15u) & ~(size_t)15u;
    if (n1 >= n) {
        n1 = n / 2u;
    }
    const size_t n2 = n - n1;
    bm_status st = potrf_rec_f64(uplo, n1, a, lda, global_off, info, sub_th,
                                 scratch, scratch_bytes);
    if (st != BM_OK || *info != 0) {
        return st;
    }
    if (uplo == BM_LAPACK_LOWER) {
        st = trsm_rec_f64(BM_LAPACK_RIGHT, BM_LAPACK_LOWER, BM_LAPACK_TRANS,
                          BM_LAPACK_NON_UNIT, n2, n1, a, lda, a + n1 * lda, lda,
                          sub_th, scratch, scratch_bytes);
        if (st != BM_OK) {
            return st;
        }
        st = syrk_sub_f64_range(BM_LAPACK_LOWER, n2, n1, a + n1 * lda, lda,
                                a + n1 * lda + n1, lda, 0u, n2, 0u, n2, sub_th,
                                scratch, scratch_bytes);
        if (st != BM_OK) {
            return st;
        }
    } else {
        st = trsm_rec_f64(BM_LAPACK_LEFT, BM_LAPACK_UPPER, BM_LAPACK_TRANS,
                          BM_LAPACK_NON_UNIT, n1, n2, a, lda, a + n1, lda,
                          sub_th, scratch, scratch_bytes);
        if (st != BM_OK) {
            return st;
        }
        st = syrk_sub_f64_range(BM_LAPACK_UPPER, n2, n1, a + n1, lda,
                                a + n1 * lda + n1, lda, 0u, n2, 0u, n2, sub_th,
                                scratch, scratch_bytes);
        if (st != BM_OK) {
            return st;
        }
    }
    return potrf_rec_f64(uplo, n2, a + n1 * lda + n1, lda, global_off + n1,
                         info, sub_th, scratch, scratch_bytes);
}

static void potf2_f32(bm_lapack_uplo uplo, size_t n, float *a, size_t lda,
                      size_t global_off, int32_t *info)
{
    float t[64][64];
    if (uplo == BM_LAPACK_LOWER) {
        for (size_t i = 0u; i < n; i++) {
            const float *ar = a + i * lda;
            for (size_t j = 0u; j <= i; j++) {
                t[j][i] = ar[j];
            }
        }
        size_t done = n;
        for (size_t j = 0u; j < n; j++) {
            const float ajj = t[j][j];
            if (!(ajj > 0.0f) || !isfinite(ajj)) {
                a[j * lda + j] = ajj;
                *info = (int32_t)(global_off + j + 1u);
                done = j;
                break;
            }
            const float ljj = sqrtf(ajj);
            const float inv = 1.0f / ljj;
            t[j][j] = ljj;
            float *cj = t[j];
            const float32x4_t vinv = vdupq_n_f32(inv);
            size_t i = j + 1u;
            for (; i + 8u <= n; i += 8u) {
                vst1q_f32(cj + i, vmulq_f32(vld1q_f32(cj + i), vinv));
                vst1q_f32(cj + i + 4u, vmulq_f32(vld1q_f32(cj + i + 4u), vinv));
            }
            for (; i < n; i++) {
                cj[i] *= inv;
            }
            size_t k = j + 1u;
            for (; k + 1u < n; k += 2u) {
                const float l0 = cj[k];
                const float l1 = cj[k + 1u];
                const float32x4_t v0 = vdupq_n_f32(l0);
                const float32x4_t v1 = vdupq_n_f32(l1);
                float *c0 = t[k];
                float *c1 = t[k + 1u];
                c0[k] -= l0 * l0;
                size_t r = k + 1u;
                for (; r + 8u <= n; r += 8u) {
                    const float32x4_t x0 = vld1q_f32(cj + r);
                    const float32x4_t x1 = vld1q_f32(cj + r + 4u);
                    vst1q_f32(c0 + r, vfmsq_f32(vld1q_f32(c0 + r), v0, x0));
                    vst1q_f32(c0 + r + 4u,
                              vfmsq_f32(vld1q_f32(c0 + r + 4u), v0, x1));
                    vst1q_f32(c1 + r, vfmsq_f32(vld1q_f32(c1 + r), v1, x0));
                    vst1q_f32(c1 + r + 4u,
                              vfmsq_f32(vld1q_f32(c1 + r + 4u), v1, x1));
                }
                for (; r < n; r++) {
                    c0[r] -= l0 * cj[r];
                    c1[r] -= l1 * cj[r];
                }
            }
            for (; k < n; k++) {
                const float lkj = cj[k];
                const float32x4_t vl = vdupq_n_f32(lkj);
                float *ck = t[k];
                size_t r = k;
                for (; r + 8u <= n; r += 8u) {
                    vst1q_f32(ck + r,
                              vfmsq_f32(vld1q_f32(ck + r), vl,
                                        vld1q_f32(cj + r)));
                    vst1q_f32(ck + r + 4u,
                              vfmsq_f32(vld1q_f32(ck + r + 4u), vl,
                                        vld1q_f32(cj + r + 4u)));
                }
                for (; r < n; r++) {
                    ck[r] -= lkj * cj[r];
                }
            }
        }
        for (size_t i = 0u; i < n; i++) {
            float *ar = a + i * lda;
            const size_t jlim = i + 1u < done ? i + 1u : done;
            for (size_t j = 0u; j < jlim; j++) {
                ar[j] = t[j][i];
            }
        }
    } else {
        for (size_t i = 0u; i < n; i++) {
            memcpy(t[i] + i, a + i * lda + i, (n - i) * sizeof(float));
        }
        size_t done = n;
        for (size_t j = 0u; j < n; j++) {
            const float ajj = t[j][j];
            if (!(ajj > 0.0f) || !isfinite(ajj)) {
                a[j * lda + j] = ajj;
                *info = (int32_t)(global_off + j + 1u);
                done = j;
                break;
            }
            const float ujj = sqrtf(ajj);
            const float inv = 1.0f / ujj;
            t[j][j] = ujj;
            float *rj = t[j];
            const float32x4_t vinv = vdupq_n_f32(inv);
            size_t i = j + 1u;
            for (; i + 8u <= n; i += 8u) {
                vst1q_f32(rj + i, vmulq_f32(vld1q_f32(rj + i), vinv));
                vst1q_f32(rj + i + 4u, vmulq_f32(vld1q_f32(rj + i + 4u), vinv));
            }
            for (; i < n; i++) {
                rj[i] *= inv;
            }
            size_t k = j + 1u;
            for (; k + 1u < n; k += 2u) {
                const float u0 = rj[k];
                const float u1 = rj[k + 1u];
                const float32x4_t v0 = vdupq_n_f32(u0);
                const float32x4_t v1 = vdupq_n_f32(u1);
                float *r0 = t[k];
                float *r1 = t[k + 1u];
                r0[k] -= u0 * u0;
                size_t c = k + 1u;
                for (; c + 8u <= n; c += 8u) {
                    const float32x4_t x0 = vld1q_f32(rj + c);
                    const float32x4_t x1 = vld1q_f32(rj + c + 4u);
                    vst1q_f32(r0 + c, vfmsq_f32(vld1q_f32(r0 + c), v0, x0));
                    vst1q_f32(r0 + c + 4u,
                              vfmsq_f32(vld1q_f32(r0 + c + 4u), v0, x1));
                    vst1q_f32(r1 + c, vfmsq_f32(vld1q_f32(r1 + c), v1, x0));
                    vst1q_f32(r1 + c + 4u,
                              vfmsq_f32(vld1q_f32(r1 + c + 4u), v1, x1));
                }
                for (; c < n; c++) {
                    r0[c] -= u0 * rj[c];
                    r1[c] -= u1 * rj[c];
                }
            }
            for (; k < n; k++) {
                const float ujk = rj[k];
                const float32x4_t vu = vdupq_n_f32(ujk);
                float *rk = t[k];
                size_t c = k;
                for (; c + 8u <= n; c += 8u) {
                    vst1q_f32(rk + c,
                              vfmsq_f32(vld1q_f32(rk + c), vu,
                                        vld1q_f32(rj + c)));
                    vst1q_f32(rk + c + 4u,
                              vfmsq_f32(vld1q_f32(rk + c + 4u), vu,
                                        vld1q_f32(rj + c + 4u)));
                }
                for (; c < n; c++) {
                    rk[c] -= ujk * rj[c];
                }
            }
        }
        for (size_t i = 0u; i < done; i++) {
            memcpy(a + i * lda + i, t[i] + i, (n - i) * sizeof(float));
        }
    }
}

static bm_status potrf_rec_f32(bm_lapack_uplo uplo, size_t n, float *a,
                               size_t lda, size_t global_off, int32_t *info,
                               uint32_t threads, void *scratch,
                               size_t scratch_bytes)
{
    if (n <= 64u) {
        potf2_f32(uplo, n, a, lda, global_off, info);
        return BM_OK;
    }
    const uint32_t sub_th = (n <= 384u) ? 1u : threads;
    size_t n1 = n / 2u;
    n1 = (n1 + 31u) & ~(size_t)31u;
    if (n1 >= n) {
        n1 = n / 2u;
    }
    const size_t n2 = n - n1;
    bm_status st = potrf_rec_f32(uplo, n1, a, lda, global_off, info, sub_th,
                                 scratch, scratch_bytes);
    if (st != BM_OK || *info != 0) {
        return st;
    }
    if (uplo == BM_LAPACK_LOWER) {
        st = trsm_rec_f32(BM_LAPACK_RIGHT, BM_LAPACK_LOWER, BM_LAPACK_TRANS,
                          BM_LAPACK_NON_UNIT, n2, n1, a, lda, a + n1 * lda, lda,
                          sub_th, scratch, scratch_bytes);
        if (st != BM_OK) {
            return st;
        }
        st = syrk_sub_f32_range(BM_LAPACK_LOWER, n2, n1, a + n1 * lda, lda,
                                a + n1 * lda + n1, lda, 0u, n2, 0u, n2, sub_th,
                                scratch, scratch_bytes);
        if (st != BM_OK) {
            return st;
        }
    } else {
        st = trsm_rec_f32(BM_LAPACK_LEFT, BM_LAPACK_UPPER, BM_LAPACK_TRANS,
                          BM_LAPACK_NON_UNIT, n1, n2, a, lda, a + n1, lda,
                          sub_th, scratch, scratch_bytes);
        if (st != BM_OK) {
            return st;
        }
        st = syrk_sub_f32_range(BM_LAPACK_UPPER, n2, n1, a + n1, lda,
                                a + n1 * lda + n1, lda, 0u, n2, 0u, n2, sub_th,
                                scratch, scratch_bytes);
        if (st != BM_OK) {
            return st;
        }
    }
    return potrf_rec_f32(uplo, n2, a + n1 * lda + n1, lda, global_off + n1,
                         info, sub_th, scratch, scratch_bytes);
}

typedef struct {
    bm_lapack_uplo uplo;
    size_t m, jb, ldd, lda, tile_dim;
    const double *d11;
    const double *p11;
    size_t p11_off[16];
    double *a_panel;
    double *syrk_packed;
    double *wbuf_base;
    size_t wbuf_stride;
    _Atomic size_t next_pos;
} potrf_trsm_pack_f64_ctx;

static void potrf_trsm_pack_lower_f64_worker(void *vctx, uint32_t idx)
{
    potrf_trsm_pack_f64_ctx *c = (potrf_trsm_pack_f64_ctx *)vctx;
    const size_t jb = c->jb;
    const size_t ldw = round_up_sz(jb, 16u) + 8u;
    double *bt = c->wbuf_base + (size_t)idx * c->wbuf_stride;
    double *ap = bt + c->tile_dim * ldw;
    const size_t row_bytes = jb * sizeof(double);

    for (;;) {
        const size_t r0 = atomic_fetch_add_explicit(&c->next_pos, c->tile_dim,
                                                    memory_order_relaxed);
        if (r0 >= c->m) {
            break;
        }
        size_t r1 = r0 + c->tile_dim;
        if (r1 > c->m) {
            r1 = c->m;
        }
        const size_t rows = r1 - r0;
        for (size_t r = 0u; r < rows; r++) {
            memcpy(bt + r * ldw, c->a_panel + (r0 + r) * c->lda, row_bytes);
        }
        size_t step = 0u;
        for (size_t j = 0u; j < jb; j += 32u, step++) {
            const size_t kc = jb - j < 32u ? jb - j : 32u;
            trsm_leaf_f64_ctx lctx = {BM_LAPACK_LOWER,
                                      BM_LAPACK_TRANS,
                                      BM_LAPACK_NON_UNIT,
                                      rows,
                                      kc,
                                      c->d11 + j * c->ldd + j,
                                      c->ldd,
                                      bt + j,
                                      ldw,
                                      1u};
            trsm_leaf_right_f64_worker(&lctx, 0u);
            if (j + kc < jb) {
                const size_t nc = jb - (j + kc);
                const size_t m_blks = (rows + MR64 - 1u) / MR64;
                for (size_t bi = 0u; bi < m_blks; bi++) {
                    const size_t i = bi * MR64;
                    const size_t rlen = rows - i < MR64 ? rows - i : MR64;
                    pack_trans_block_f64(bt + i * ldw + j, ldw, rlen, kc, MR64,
                                         ap + bi * kc * MR64);
                }
                gemm_sub_strip_f64(ap, c->p11 + c->p11_off[step], bt + j + kc,
                                   ldw, 0u, rows, nc, kc);
            }
        }
        for (size_t r = 0u; r < rows; r++) {
            memcpy(c->a_panel + (r0 + r) * c->lda, bt + r * ldw, row_bytes);
        }
        const size_t b_start = r0 / MR64;
        const size_t m_blks = (rows + MR64 - 1u) / MR64;
        for (size_t bi = 0u; bi < m_blks; bi++) {
            const size_t i = bi * MR64;
            const size_t rlen = rows - i < MR64 ? rows - i : MR64;
            pack_trans_block_f64(bt + i * ldw, ldw, rlen, jb, MR64,
                                 c->syrk_packed + (b_start + bi) * jb * MR64);
        }
    }
}

static void potrf_trsm_pack_upper_f64_worker(void *vctx, uint32_t idx)
{
    potrf_trsm_pack_f64_ctx *c = (potrf_trsm_pack_f64_ctx *)vctx;
    const size_t jb = c->jb;
    const size_t ldw = round_up_sz(c->tile_dim, 16u) + 8u;
    double *bt = c->wbuf_base + (size_t)idx * c->wbuf_stride;
    double *bp = bt + jb * ldw;

    for (;;) {
        const size_t c0 = atomic_fetch_add_explicit(&c->next_pos, c->tile_dim,
                                                    memory_order_relaxed);
        if (c0 >= c->m) {
            break;
        }
        size_t c1 = c0 + c->tile_dim;
        if (c1 > c->m) {
            c1 = c->m;
        }
        const size_t cols = c1 - c0;
        const size_t col_bytes = cols * sizeof(double);
        for (size_t r = 0u; r < jb; r++) {
            memcpy(bt + r * ldw, c->a_panel + r * c->lda + c0, col_bytes);
        }
        size_t step = 0u;
        for (size_t j = 0u; j < jb; j += 32u, step++) {
            const size_t kc = jb - j < 32u ? jb - j : 32u;
            trsm_leaf_f64_ctx lctx = {BM_LAPACK_UPPER,
                                      BM_LAPACK_TRANS,
                                      BM_LAPACK_NON_UNIT,
                                      kc,
                                      cols,
                                      c->d11 + j * c->ldd + j,
                                      c->ldd,
                                      bt + j * ldw,
                                      ldw,
                                      1u};
            trsm_leaf_left_f64_worker(&lctx, 0u);
            if (j + kc < jb) {
                const size_t mr = jb - (j + kc);
                const size_t n_blks = (cols + NR64 - 1u) / NR64;
                for (size_t bj = 0u; bj < n_blks; bj++) {
                    const size_t col = bj * NR64;
                    const size_t clen = cols - col < NR64 ? cols - col : NR64;
                    pack_copy_block_f64(bt + j * ldw + col, ldw, kc, clen, NR64,
                                        bp + bj * kc * NR64);
                }
                gemm_sub_strip_f64(c->p11 + c->p11_off[step], bp,
                                   bt + (j + kc) * ldw, ldw, 0u, mr, cols, kc);
            }
        }
        for (size_t r = 0u; r < jb; r++) {
            memcpy(c->a_panel + r * c->lda + c0, bt + r * ldw, col_bytes);
        }
        const size_t b_start = c0 / MR64;
        const size_t c_blks = (cols + MR64 - 1u) / MR64;
        for (size_t bi = 0u; bi < c_blks; bi++) {
            const size_t col = bi * MR64;
            const size_t clen = cols - col < MR64 ? cols - col : MR64;
            pack_copy_block_f64(bt + col, ldw, jb, clen, MR64,
                                c->syrk_packed + (b_start + bi) * jb * MR64);
        }
    }
}

bm_status bm_cpu_dpotrf(bm_lapack_uplo uplo, size_t n, double *a, size_t lda,
                        int32_t *info, uint32_t threads)
{
    if (uplo != BM_LAPACK_LOWER && uplo != BM_LAPACK_UPPER) {
        return BM_ERR_ARG;
    }
    if (!check_mat_bounds(n, n, lda, sizeof(double))) {
        return BM_ERR_ARG;
    }
    if (n > 0u && a == NULL) {
        return BM_ERR_ARG;
    }
    int32_t local_info = 0;
    if (n == 0u) {
        if (info != NULL) {
            *info = 0;
        }
        return BM_OK;
    }
    const size_t nb = n <= 512u ? 64u : (n <= 1536u ? 128u : 160u);
    const size_t ldd_max = round_up_sz(nb, 16u) + 8u;
    const size_t n_pad = round_up_sz(n, NR64);
    const uint32_t max_p =
        threads == 1u ? 1u : clamp_threads(threads, perf_core_count());
    const size_t max_tile = 64u;
    const size_t wbuf_stride =
        round_up_sz(nb * (round_up_sz(max_tile, 16u) + 8u) +
                        max_tile * ldd_max + 64u * 32u,
                    16u);
    const size_t diag_elems = round_up_sz(nb * ldd_max, 16u);
    const size_t p11_elems =
        round_up_sz(round_up_sz(nb, NR64) * nb, 16u);
    const size_t syrk_elems = round_up_sz(n_pad * nb, 16u);
    const size_t wbuf_elems = (size_t)max_p * wbuf_stride;
    const size_t diag_sc_elems = round_up_sz(nb * nb * 2u + 4096u, 16u);
    const size_t fused_need_bytes =
        (diag_elems + p11_elems + syrk_elems + wbuf_elems + diag_sc_elems) *
        sizeof(double);

    size_t sc_bytes = 0u;
    void *sc = NULL;
    if (n > 64u) {
        size_t need = (n <= 128u) ? (n_pad * n_pad * sizeof(double))
                                  : fused_need_bytes;
        if (need > LAPACK_SCRATCH_MAX_BYTES) {
            need = LAPACK_SCRATCH_MAX_BYTES;
        }
        sc = scratch_acquire(need, &sc_bytes);
    }

    bm_status st = BM_OK;
    if (n <= 128u) {
        st = potrf_rec_f64(uplo, n, a, lda, 0u, &local_info, 1u, sc, sc_bytes);
    } else if (bm_sme_f64_present() && sc != NULL &&
               sc_bytes >= fused_need_bytes) {
        double *diag_w = (double *)sc;
        double *p11 = diag_w + diag_elems;
        double *syrk_packed = p11 + p11_elems;
        double *wbuf = syrk_packed + syrk_elems;
        double *diag_sc = wbuf + wbuf_elems;
        const size_t diag_sc_bytes = diag_sc_elems * sizeof(double);

        for (size_t k = 0u; k < n; k += nb) {
            const size_t jb = n - k < nb ? n - k : nb;
            const size_t ldd = round_up_sz(jb, 16u) + 8u;
            if (uplo == BM_LAPACK_LOWER) {
                for (size_t i = 0u; i < jb; i++) {
                    memcpy(diag_w + i * ldd, a + (k + i) * lda + k,
                           (i + 1u) * sizeof(double));
                }
            } else {
                for (size_t i = 0u; i < jb; i++) {
                    memcpy(diag_w + i * ldd + i, a + (k + i) * lda + (k + i),
                           (jb - i) * sizeof(double));
                }
            }
            st = potrf_rec_f64(uplo, jb, diag_w, ldd, k, &local_info, 1u,
                               diag_sc, diag_sc_bytes);
            if (st != BM_OK) {
                break;
            }
            const size_t done_d =
                (local_info != 0) ? (size_t)(local_info - 1) - k : jb;
            if (uplo == BM_LAPACK_LOWER) {
                for (size_t i = 0u; i < jb; i++) {
                    const size_t jlim = i + 1u < done_d ? i + 1u : done_d;
                    if (jlim > 0u) {
                        memcpy(a + (k + i) * lda + k, diag_w + i * ldd,
                               jlim * sizeof(double));
                    }
                }
                if (local_info != 0) {
                    a[(k + done_d) * lda + (k + done_d)] =
                        diag_w[done_d * ldd + done_d];
                    break;
                }
            } else {
                for (size_t i = 0u; i < done_d; i++) {
                    memcpy(a + (k + i) * lda + (k + i), diag_w + i * ldd + i,
                           (jb - i) * sizeof(double));
                }
                if (local_info != 0) {
                    a[(k + done_d) * lda + (k + done_d)] =
                        diag_w[done_d * ldd + done_d];
                    break;
                }
            }

            if (k + jb < n) {
                const size_t rem = n - (k + jb);
                const size_t rem_pad = round_up_sz(rem, NR64);
                const size_t used_mblks = (rem + MR64 - 1u) / MR64;
                const size_t tot_mblks = rem_pad / MR64;
                for (size_t b = used_mblks; b < tot_mblks; b++) {
                    memset(syrk_packed + b * jb * MR64, 0,
                           jb * MR64 * sizeof(double));
                }

                potrf_trsm_pack_f64_ctx fctx;
                fctx.uplo = uplo;
                fctx.m = rem;
                fctx.jb = jb;
                fctx.ldd = ldd;
                fctx.lda = lda;
                fctx.tile_dim = rem >= 640u ? 64u : 32u;
                fctx.d11 = diag_w;
                fctx.p11 = p11;
                fctx.a_panel = (uplo == BM_LAPACK_LOWER)
                                   ? (a + (k + jb) * lda + k)
                                   : (a + k * lda + (k + jb));
                fctx.syrk_packed = syrk_packed;
                fctx.wbuf_base = wbuf;
                fctx.wbuf_stride = wbuf_stride;

                size_t poff = 0u;
                size_t step = 0u;
                for (size_t j = 0u; j < jb; j += 32u, step++) {
                    const size_t kc = jb - j < 32u ? jb - j : 32u;
                    fctx.p11_off[step] = poff;
                    if (j + kc < jb) {
                        const size_t span = jb - (j + kc);
                        if (uplo == BM_LAPACK_LOWER) {
                            const size_t bb = round_up_sz(span, NR64) / NR64;
                            for (size_t bj = 0u; bj < bb; bj++) {
                                const size_t col = j + kc + bj * NR64;
                                const size_t cols =
                                    jb - col < NR64 ? jb - col : NR64;
                                pack_trans_block_f64(
                                    diag_w + col * ldd + j, ldd, cols, kc, NR64,
                                    p11 + poff + bj * kc * NR64);
                            }
                            poff += bb * kc * NR64;
                        } else {
                            const size_t ba = round_up_sz(span, MR64) / MR64;
                            for (size_t bi = 0u; bi < ba; bi++) {
                                const size_t row = j + kc + bi * MR64;
                                const size_t rows =
                                    jb - row < MR64 ? jb - row : MR64;
                                pack_copy_block_f64(
                                    diag_w + j * ldd + row, ldd, kc, rows, MR64,
                                    p11 + poff + bi * kc * MR64);
                            }
                            poff += ba * kc * MR64;
                        }
                    }
                }
                atomic_init(&fctx.next_pos, 0u);
                const size_t ntiles =
                    (rem + fctx.tile_dim - 1u) / fctx.tile_dim;
                uint32_t tp = (threads == 1u || rem <= 64u || ntiles < 2u)
                                  ? 1u
                                  : max_p;
                if (tp > ntiles) {
                    tp = (uint32_t)ntiles;
                }
                if (uplo == BM_LAPACK_LOWER) {
                    if (tp == 1u) {
                        potrf_trsm_pack_lower_f64_worker(&fctx, 0u);
                    } else {
                        bm_sme_pool_run(potrf_trsm_pack_lower_f64_worker, &fctx,
                                        tp);
                    }
                } else {
                    if (tp == 1u) {
                        potrf_trsm_pack_upper_f64_worker(&fctx, 0u);
                    } else {
                        bm_sme_pool_run(potrf_trsm_pack_upper_f64_worker, &fctx,
                                        tp);
                    }
                }

                const size_t blk_count = rem_pad / NR64;
                const double sflops =
                    (double)rem * (double)rem * (double)jb;
                const uint32_t want_sp =
                    (sflops >= 6.0e6) ? sme_span_threads(threads)
                                      : clamp_threads(threads, 2u);
                uint32_t sp =
                    (threads == 1u || sflops < 2.0e6 || blk_count < 2u)
                        ? 1u
                        : want_sp;
                if (sp > blk_count) {
                    sp = (uint32_t)blk_count;
                }
                syrk_exec_f64_ctx ectx = {
                    .uplo = uplo,
                    .packed = syrk_packed,
                    .c = a + (k + jb) * lda + (k + jb),
                    .ldc = lda,
                    .n = rem,
                    .kc = jb,
                    .blk_start = 0u,
                    .blk_count = blk_count,
                    .c_start = 0u,
                    .c_end = rem,
                    .parts = sp,
                };
                atomic_init(&ectx.next_b, 0u);
                if (sp == 1u) {
                    syrk_exec_f64_worker(&ectx, 0u);
                } else {
                    bm_sme_pool_run(syrk_exec_f64_worker, &ectx, sp);
                }
            }
        }
    } else {
        for (size_t k = 0u; k < n; k += nb) {
            const size_t jb = n - k < nb ? n - k : nb;
            st = potrf_rec_f64(uplo, jb, a + k * lda + k, lda, k, &local_info,
                               1u, sc, sc_bytes);
            if (st != BM_OK || local_info != 0) {
                break;
            }
            if (k + jb < n) {
                const size_t rem = n - (k + jb);
                if (uplo == BM_LAPACK_LOWER) {
                    st = trsm_rec_f64(BM_LAPACK_RIGHT, BM_LAPACK_LOWER,
                                      BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, rem,
                                      jb, a + k * lda + k, lda,
                                      a + (k + jb) * lda + k, lda, threads, sc,
                                      sc_bytes);
                    if (st != BM_OK) {
                        break;
                    }
                    st = syrk_sub_f64_range(BM_LAPACK_LOWER, rem, jb,
                                            a + (k + jb) * lda + k, lda,
                                            a + (k + jb) * lda + (k + jb), lda,
                                            0u, rem, 0u, rem, threads, sc,
                                            sc_bytes);
                } else {
                    st = trsm_rec_f64(BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                      BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, jb,
                                      rem, a + k * lda + k, lda,
                                      a + k * lda + (k + jb), lda, threads, sc,
                                      sc_bytes);
                    if (st != BM_OK) {
                        break;
                    }
                    st = syrk_sub_f64_range(BM_LAPACK_UPPER, rem, jb,
                                            a + k * lda + (k + jb), lda,
                                            a + (k + jb) * lda + (k + jb), lda,
                                            0u, rem, 0u, rem, threads, sc,
                                            sc_bytes);
                }
                if (st != BM_OK) {
                    break;
                }
            }
        }
    }
    scratch_release(sc, sc_bytes);
    if (info != NULL) {
        *info = local_info;
    }
    return st;
}

typedef struct {
    bm_lapack_uplo uplo;
    size_t m, jb, ldd, lda, tile_dim;
    const float *d11;
    const float *p11;
    size_t p11_off[16];
    float *a_panel;
    float *syrk_packed; // optional; NULL skips SYRK packing
    float *wbuf_base;
    size_t wbuf_stride;
    _Atomic size_t next_pos;
} potrf_trsm_pack_f32_ctx;

static void potrf_trsm_pack_lower_f32_worker(void *vctx, uint32_t idx)
{
    potrf_trsm_pack_f32_ctx *c = (potrf_trsm_pack_f32_ctx *)vctx;
    const size_t jb = c->jb;
    const size_t ldw = round_up_sz(jb, 32u) + 16u;
    float *bt = c->wbuf_base + (size_t)idx * c->wbuf_stride;
    float *ap = bt + c->tile_dim * ldw;
    const size_t row_bytes = jb * sizeof(float);

    for (;;) {
        const size_t r0 = atomic_fetch_add_explicit(&c->next_pos, c->tile_dim,
                                                    memory_order_relaxed);
        if (r0 >= c->m) {
            break;
        }
        size_t r1 = r0 + c->tile_dim;
        if (r1 > c->m) {
            r1 = c->m;
        }
        const size_t rows = r1 - r0;
        for (size_t r = 0u; r < rows; r++) {
            memcpy(bt + r * ldw, c->a_panel + (r0 + r) * c->lda, row_bytes);
        }
        size_t step = 0u;
        for (size_t j = 0u; j < jb; j += 32u, step++) {
            const size_t kc = jb - j < 32u ? jb - j : 32u;
            trsm_leaf_f32_ctx lctx = {BM_LAPACK_LOWER,
                                      BM_LAPACK_TRANS,
                                      BM_LAPACK_NON_UNIT,
                                      rows,
                                      kc,
                                      c->d11 + j * c->ldd + j,
                                      c->ldd,
                                      bt + j,
                                      ldw,
                                      1u};
            trsm_leaf_right_f32_worker(&lctx, 0u);
            if (j + kc < jb) {
                const size_t nc = jb - (j + kc);
                const size_t m_blks = (rows + MR32 - 1u) / MR32;
                for (size_t bi = 0u; bi < m_blks; bi++) {
                    const size_t i = bi * MR32;
                    const size_t rlen = rows - i < MR32 ? rows - i : MR32;
                    pack_trans_block_f32(bt + i * ldw + j, ldw, rlen, kc,
                                         ap + bi * kc * MR32);
                }
                gemm_sub_strip_f32(ap, c->p11 + c->p11_off[step], bt + j + kc,
                                   ldw, 0u, rows, nc, kc);
            }
        }
        for (size_t r = 0u; r < rows; r++) {
            memcpy(c->a_panel + (r0 + r) * c->lda, bt + r * ldw, row_bytes);
        }
        if (c->syrk_packed != NULL) {
            const size_t b_start = r0 / MR32;
            const size_t m_blks = (rows + MR32 - 1u) / MR32;
            for (size_t bi = 0u; bi < m_blks; bi++) {
                const size_t i = bi * MR32;
                const size_t rlen = rows - i < MR32 ? rows - i : MR32;
                pack_trans_block_f32(bt + i * ldw, ldw, rlen, jb,
                                     c->syrk_packed +
                                         (b_start + bi) * jb * MR32);
            }
        }
    }
}

static void potrf_trsm_pack_upper_f32_worker(void *vctx, uint32_t idx)
{
    potrf_trsm_pack_f32_ctx *c = (potrf_trsm_pack_f32_ctx *)vctx;
    const size_t jb = c->jb;
    const size_t ldw = round_up_sz(c->tile_dim, 32u) + 16u;
    float *bt = c->wbuf_base + (size_t)idx * c->wbuf_stride;
    float *bp = bt + jb * ldw;

    for (;;) {
        const size_t c0 = atomic_fetch_add_explicit(&c->next_pos, c->tile_dim,
                                                    memory_order_relaxed);
        if (c0 >= c->m) {
            break;
        }
        size_t c1 = c0 + c->tile_dim;
        if (c1 > c->m) {
            c1 = c->m;
        }
        const size_t cols = c1 - c0;
        const size_t col_bytes = cols * sizeof(float);
        for (size_t r = 0u; r < jb; r++) {
            memcpy(bt + r * ldw, c->a_panel + r * c->lda + c0, col_bytes);
        }
        size_t step = 0u;
        for (size_t j = 0u; j < jb; j += 32u, step++) {
            const size_t kc = jb - j < 32u ? jb - j : 32u;
            trsm_leaf_f32_ctx lctx = {BM_LAPACK_UPPER,
                                      BM_LAPACK_TRANS,
                                      BM_LAPACK_NON_UNIT,
                                      kc,
                                      cols,
                                      c->d11 + j * c->ldd + j,
                                      c->ldd,
                                      bt + j * ldw,
                                      ldw,
                                      1u};
            trsm_leaf_left_f32_worker(&lctx, 0u);
            if (j + kc < jb) {
                const size_t mr = jb - (j + kc);
                const size_t n_blks = (cols + NR32 - 1u) / NR32;
                for (size_t bj = 0u; bj < n_blks; bj++) {
                    const size_t col = bj * NR32;
                    const size_t clen = cols - col < NR32 ? cols - col : NR32;
                    pack_copy_block_f32(bt + j * ldw + col, ldw, kc, clen,
                                        bp + bj * kc * NR32);
                }
                gemm_sub_strip_f32(c->p11 + c->p11_off[step], bp,
                                   bt + (j + kc) * ldw, ldw, 0u, mr, cols, kc);
            }
        }
        for (size_t r = 0u; r < jb; r++) {
            memcpy(c->a_panel + r * c->lda + c0, bt + r * ldw, col_bytes);
        }
        if (c->syrk_packed != NULL) {
            const size_t b_start = c0 / MR32;
            const size_t c_blks = (cols + MR32 - 1u) / MR32;
            for (size_t bi = 0u; bi < c_blks; bi++) {
                const size_t col = bi * MR32;
                const size_t clen = cols - col < MR32 ? cols - col : MR32;
                pack_copy_block_f32(bt + col, ldw, jb, clen,
                                    c->syrk_packed +
                                        (b_start + bi) * jb * MR32);
            }
        }
    }
}

static void potrf_panel_fused_f32(bm_lapack_uplo uplo, size_t rem, size_t jb,
                                  const float *diag_w, size_t ldd,
                                  float *a_panel, size_t lda, float *p11,
                                  float *syrk_packed, float *wbuf,
                                  size_t wbuf_stride, uint32_t max_p,
                                  uint32_t threads)
{
    potrf_trsm_pack_f32_ctx fctx;
    fctx.uplo = uplo;
    fctx.m = rem;
    fctx.jb = jb;
    fctx.ldd = ldd;
    fctx.lda = lda;
    fctx.tile_dim = rem >= 640u ? 128u : (rem >= 256u ? 64u : 32u);
    fctx.d11 = diag_w;
    fctx.p11 = p11;
    fctx.a_panel = a_panel;
    fctx.syrk_packed = syrk_packed;
    fctx.wbuf_base = wbuf;
    fctx.wbuf_stride = wbuf_stride;

    size_t poff = 0u;
    size_t step = 0u;
    for (size_t j = 0u; j < jb; j += 32u, step++) {
        const size_t kc = jb - j < 32u ? jb - j : 32u;
        fctx.p11_off[step] = poff;
        if (j + kc < jb) {
            const size_t span = jb - (j + kc);
            if (uplo == BM_LAPACK_LOWER) {
                const size_t bb = round_up_sz(span, NR32) / NR32;
                for (size_t bj = 0u; bj < bb; bj++) {
                    const size_t col = j + kc + bj * NR32;
                    const size_t cols = jb - col < NR32 ? jb - col : NR32;
                    pack_trans_block_f32(diag_w + col * ldd + j, ldd, cols, kc,
                                         p11 + poff + bj * kc * NR32);
                }
                poff += bb * kc * NR32;
            } else {
                const size_t ba = round_up_sz(span, MR32) / MR32;
                for (size_t bi = 0u; bi < ba; bi++) {
                    const size_t row = j + kc + bi * MR32;
                    const size_t rows = jb - row < MR32 ? jb - row : MR32;
                    pack_copy_block_f32(diag_w + j * ldd + row, ldd, kc, rows,
                                        p11 + poff + bi * kc * MR32);
                }
                poff += ba * kc * MR32;
            }
        }
    }
    atomic_init(&fctx.next_pos, 0u);
    const size_t ntiles = (rem + fctx.tile_dim - 1u) / fctx.tile_dim;
    uint32_t tp = (threads == 1u || rem <= 64u || ntiles < 2u) ? 1u : max_p;
    if (tp > ntiles) {
        tp = (uint32_t)ntiles;
    }
    if (uplo == BM_LAPACK_LOWER) {
        if (tp == 1u) {
            potrf_trsm_pack_lower_f32_worker(&fctx, 0u);
        } else {
            bm_sme_pool_run(potrf_trsm_pack_lower_f32_worker, &fctx, tp);
        }
    } else {
        if (tp == 1u) {
            potrf_trsm_pack_upper_f32_worker(&fctx, 0u);
        } else {
            bm_sme_pool_run(potrf_trsm_pack_upper_f32_worker, &fctx, tp);
        }
    }
}

// Fast 10-core pre-packed Left Lower NoTrans 1-diagonal TRSM for wide U12
// panels (jb <= 512, rem_c >= 128) in FP32 LU factorization.
typedef struct {
    size_t jb, rem_c, ldd, lda, tile_cols;
    const float *l11;
    const float *ap_l11;
    size_t ap_off[16];
    float *u12;
    float *wbuf_base;
    size_t wbuf_stride;
    _Atomic size_t next_c;
} trsm_u12_f32_ctx;

static void trsm_u12_f32_worker(void *vctx, uint32_t idx)
{
    trsm_u12_f32_ctx *c = (trsm_u12_f32_ctx *)vctx;
    const size_t jb = c->jb;
    const size_t ldw = round_up_sz(c->tile_cols, 32u) + 16u;
    float *bt = c->wbuf_base + (size_t)idx * c->wbuf_stride;
    float *bp = bt + jb * ldw;

    for (;;) {
        const size_t c0 = atomic_fetch_add_explicit(&c->next_c, c->tile_cols,
                                                    memory_order_relaxed);
        if (c0 >= c->rem_c) {
            break;
        }
        size_t c1 = c0 + c->tile_cols;
        if (c1 > c->rem_c) {
            c1 = c->rem_c;
        }
        const size_t cols = c1 - c0;
        const size_t col_bytes = cols * sizeof(float);
        for (size_t r = 0u; r < jb; r++) {
            memcpy(bt + r * ldw, c->u12 + r * c->lda + c0, col_bytes);
        }
        size_t step = 0u;
        for (size_t j = 0u; j < jb; j += 32u, step++) {
            const size_t kc = jb - j < 32u ? jb - j : 32u;
            trsm_leaf_f32_ctx lctx = {BM_LAPACK_LOWER,
                                      BM_LAPACK_NO_TRANS,
                                      BM_LAPACK_UNIT,
                                      kc,
                                      cols,
                                      c->l11 + j * c->ldd + j,
                                      c->ldd,
                                      bt + j * ldw,
                                      ldw,
                                      1u};
            trsm_leaf_left_f32_worker(&lctx, 0u);
            if (j + kc < jb) {
                const size_t mr = jb - (j + kc);
                const size_t n_blks = (cols + NR32 - 1u) / NR32;
                for (size_t bj = 0u; bj < n_blks; bj++) {
                    const size_t col = bj * NR32;
                    const size_t clen = cols - col < NR32 ? cols - col : NR32;
                    pack_copy_block_f32(bt + j * ldw + col, ldw, kc, clen,
                                        bp + bj * kc * NR32);
                }
                gemm_sub_strip_f32(c->ap_l11 + c->ap_off[step], bp,
                                   bt + (j + kc) * ldw, ldw, 0u, mr, cols, kc);
            }
        }
        for (size_t r = 0u; r < jb; r++) {
            memcpy(c->u12 + r * c->lda + c0, bt + r * ldw, col_bytes);
        }
    }
}

static bm_status trsm_u12_panel_f32(size_t jb, size_t rem_c, const float *l11,
                                    size_t lda, float *u12, size_t ldu,
                                    uint32_t threads, void *sc, size_t sc_bytes)
{
    if (jb == 0u || rem_c == 0u) {
        return BM_OK;
    }
    if (!bm_sme_present() || jb > 512u || rem_c < 128u || threads == 1u) {
        return trsm_rec_f32(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                            BM_LAPACK_UNIT, jb, rem_c, l11, lda, u12, ldu,
                            threads, sc, sc_bytes);
    }
    const uint32_t max_p = clamp_threads(threads, perf_core_count());
    const size_t tile_cols = rem_c >= 640u ? 128u : 64u;
    const size_t ldd = round_up_sz(jb, 32u) + 16u;
    const size_t ldw = round_up_sz(tile_cols, 32u) + 16u;
    const size_t l11_elems = round_up_sz(jb * ldd, 16u);
    const size_t ap_elems = round_up_sz(round_up_sz(jb, MR32) * jb, 16u);
    const size_t wbuf_stride =
        round_up_sz(jb * ldw + round_up_sz(tile_cols, NR32) * 32u, 16u);
    const size_t need_bytes =
        (l11_elems + ap_elems + (size_t)max_p * wbuf_stride) * sizeof(float);

    void *owned = NULL;
    size_t owned_bytes = 0u;
    void *buf = sc;
    if (buf == NULL || sc_bytes < need_bytes) {
        owned = scratch_acquire(need_bytes, &owned_bytes);
        if (owned == NULL) {
            return trsm_rec_f32(BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                BM_LAPACK_NO_TRANS, BM_LAPACK_UNIT, jb, rem_c,
                                l11, lda, u12, ldu, threads, sc, sc_bytes);
        }
        buf = owned;
    }
    float *l11_w = (float *)buf;
    float *ap_l11 = l11_w + l11_elems;
    float *wbuf = ap_l11 + ap_elems;
    for (size_t i = 0u; i < jb; i++) {
        memcpy(l11_w + i * ldd, l11 + i * lda, (i + 1u) * sizeof(float));
    }

    trsm_u12_f32_ctx ctx;
    ctx.jb = jb;
    ctx.rem_c = rem_c;
    ctx.ldd = ldd;
    ctx.lda = ldu;
    ctx.tile_cols = tile_cols;
    ctx.l11 = l11_w;
    ctx.ap_l11 = ap_l11;
    ctx.u12 = u12;
    ctx.wbuf_base = wbuf;
    ctx.wbuf_stride = wbuf_stride;

    size_t poff = 0u;
    size_t step = 0u;
    for (size_t j = 0u; j < jb; j += 32u, step++) {
        const size_t kc = jb - j < 32u ? jb - j : 32u;
        ctx.ap_off[step] = poff;
        if (j + kc < jb) {
            const size_t mr = jb - (j + kc);
            const size_t ba = round_up_sz(mr, MR32) / MR32;
            for (size_t bi = 0u; bi < ba; bi++) {
                const size_t row = j + kc + bi * MR32;
                const size_t rows = jb - row < MR32 ? jb - row : MR32;
                pack_trans_block_f32(l11_w + row * ldd + j, ldd, rows, kc,
                                     ap_l11 + poff + bi * kc * MR32);
            }
            poff += ba * kc * MR32;
        }
    }
    atomic_init(&ctx.next_c, 0u);
    const size_t ntiles = (rem_c + tile_cols - 1u) / tile_cols;
    uint32_t tp = ntiles < max_p ? (uint32_t)ntiles : max_p;
    if (tp <= 1u) {
        trsm_u12_f32_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(trsm_u12_f32_worker, &ctx, tp);
    }
    if (owned != NULL) {
        scratch_release(owned, owned_bytes);
    }
    return BM_OK;
}

bm_status bm_cpu_spotrf(bm_lapack_uplo uplo, size_t n, float *a, size_t lda,
                        int32_t *info, uint32_t threads)
{
    if (uplo != BM_LAPACK_LOWER && uplo != BM_LAPACK_UPPER) {
        return BM_ERR_ARG;
    }
    if (!check_mat_bounds(n, n, lda, sizeof(float))) {
        return BM_ERR_ARG;
    }
    if (n > 0u && a == NULL) {
        return BM_ERR_ARG;
    }
    int32_t local_info = 0;
    if (n == 0u) {
        if (info != NULL) {
            *info = 0;
        }
        return BM_OK;
    }
    const size_t nb = n <= 512u ? 96u : (n <= 1536u ? 128u : 192u);
    const size_t ldd_max = round_up_sz(nb, 32u) + 16u;
    const size_t n_pad = round_up_sz(n, NR32);
    const uint32_t max_p =
        threads == 1u ? 1u : clamp_threads(threads, perf_core_count());
    const size_t max_tile = 128u;
    const size_t wbuf_stride =
        round_up_sz(nb * (round_up_sz(max_tile, 32u) + 16u) +
                        max_tile * ldd_max + 128u * 32u,
                    16u);
    const size_t diag_elems = round_up_sz(nb * ldd_max, 16u);
    const size_t p11_elems = round_up_sz(round_up_sz(nb, NR32) * nb, 16u);
    const size_t syrk_elems = round_up_sz(n_pad * nb, 16u);
    const size_t wbuf_elems = (size_t)max_p * wbuf_stride;
    const size_t diag_sc_elems = round_up_sz(nb * nb * 2u + 8192u, 16u);
    const size_t fused_need_bytes =
        (diag_elems + p11_elems + syrk_elems + wbuf_elems + diag_sc_elems) *
        sizeof(float);

    size_t sc_bytes = 0u;
    void *sc = NULL;
    if (n > 64u) {
        size_t need = (n <= 160u) ? (n_pad * n_pad * sizeof(float))
                                  : fused_need_bytes;
        if (need > LAPACK_SCRATCH_MAX_BYTES) {
            need = LAPACK_SCRATCH_MAX_BYTES;
        }
        sc = scratch_acquire(need, &sc_bytes);
    }

    bm_status st = BM_OK;
    if (n <= 160u) {
        st = potrf_rec_f32(uplo, n, a, lda, 0u, &local_info, 1u, sc, sc_bytes);
    } else if (bm_sme_present() && sc != NULL && sc_bytes >= fused_need_bytes) {
        float *diag_w = (float *)sc;
        float *p11 = diag_w + diag_elems;
        float *syrk_packed = p11 + p11_elems;
        float *wbuf = syrk_packed + syrk_elems;
        float *diag_sc = wbuf + wbuf_elems;
        const size_t diag_sc_bytes = diag_sc_elems * sizeof(float);

        for (size_t k = 0u; k < n; k += nb) {
            const size_t jb = n - k < nb ? n - k : nb;
            const size_t ldd = round_up_sz(jb, 32u) + 16u;
            if (uplo == BM_LAPACK_LOWER) {
                for (size_t i = 0u; i < jb; i++) {
                    memcpy(diag_w + i * ldd, a + (k + i) * lda + k,
                           (i + 1u) * sizeof(float));
                }
            } else {
                for (size_t i = 0u; i < jb; i++) {
                    memcpy(diag_w + i * ldd + i, a + (k + i) * lda + (k + i),
                           (jb - i) * sizeof(float));
                }
            }
            st = potrf_rec_f32(uplo, jb, diag_w, ldd, k, &local_info, 1u,
                               diag_sc, diag_sc_bytes);
            if (st != BM_OK) {
                break;
            }
            const size_t done_d =
                (local_info != 0) ? (size_t)(local_info - 1) - k : jb;
            if (uplo == BM_LAPACK_LOWER) {
                for (size_t i = 0u; i < jb; i++) {
                    const size_t jlim = i + 1u < done_d ? i + 1u : done_d;
                    if (jlim > 0u) {
                        memcpy(a + (k + i) * lda + k, diag_w + i * ldd,
                               jlim * sizeof(float));
                    }
                }
                if (local_info != 0) {
                    a[(k + done_d) * lda + (k + done_d)] =
                        diag_w[done_d * ldd + done_d];
                    break;
                }
            } else {
                for (size_t i = 0u; i < done_d; i++) {
                    memcpy(a + (k + i) * lda + (k + i), diag_w + i * ldd + i,
                           (jb - i) * sizeof(float));
                }
                if (local_info != 0) {
                    a[(k + done_d) * lda + (k + done_d)] =
                        diag_w[done_d * ldd + done_d];
                    break;
                }
            }

            if (k + jb < n) {
                const size_t rem = n - (k + jb);
                const size_t rem_pad = round_up_sz(rem, NR32);
                float *a_panel = (uplo == BM_LAPACK_LOWER)
                                     ? (a + (k + jb) * lda + k)
                                     : (a + k * lda + (k + jb));
                potrf_panel_fused_f32(uplo, rem, jb, diag_w, ldd, a_panel, lda,
                                      p11, syrk_packed, wbuf, wbuf_stride,
                                      max_p, threads);

                const size_t blk_count = rem_pad / NR32;
                const double sflops =
                    (double)rem * (double)rem * (double)jb;
                const uint32_t want_sp =
                    (sflops >= 1.6e7) ? sme_span_threads(threads)
                                      : clamp_threads(threads, 2u);
                uint32_t sp =
                    (threads == 1u || sflops < 8.0e6 || blk_count < 2u)
                        ? 1u
                        : want_sp;
                if (sp > blk_count) {
                    sp = (uint32_t)blk_count;
                }
                syrk_exec_f32_ctx ectx = {
                    .uplo = uplo,
                    .packed = syrk_packed,
                    .c = a + (k + jb) * lda + (k + jb),
                    .ldc = lda,
                    .n = rem,
                    .kc = jb,
                    .blk_start = 0u,
                    .blk_count = blk_count,
                    .c_start = 0u,
                    .c_end = rem,
                    .parts = sp,
                };
                atomic_init(&ectx.next_b, 0u);
                if (sp == 1u) {
                    syrk_exec_f32_worker(&ectx, 0u);
                } else {
                    bm_sme_pool_run(syrk_exec_f32_worker, &ectx, sp);
                }
            }
        }
    } else {
        for (size_t k = 0u; k < n; k += nb) {
            const size_t jb = n - k < nb ? n - k : nb;
            st = potrf_rec_f32(uplo, jb, a + k * lda + k, lda, k, &local_info,
                               1u, sc, sc_bytes);
            if (st != BM_OK || local_info != 0) {
                break;
            }
            if (k + jb < n) {
                const size_t rem = n - (k + jb);
                if (uplo == BM_LAPACK_LOWER) {
                    st = trsm_rec_f32(BM_LAPACK_RIGHT, BM_LAPACK_LOWER,
                                      BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, rem,
                                      jb, a + k * lda + k, lda,
                                      a + (k + jb) * lda + k, lda, threads, sc,
                                      sc_bytes);
                    if (st != BM_OK) {
                        break;
                    }
                    st = syrk_sub_f32_range(BM_LAPACK_LOWER, rem, jb,
                                            a + (k + jb) * lda + k, lda,
                                            a + (k + jb) * lda + (k + jb), lda,
                                            0u, rem, 0u, rem, threads, sc,
                                            sc_bytes);
                } else {
                    st = trsm_rec_f32(BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                      BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, jb,
                                      rem, a + k * lda + k, lda,
                                      a + k * lda + (k + jb), lda, threads, sc,
                                      sc_bytes);
                    if (st != BM_OK) {
                        break;
                    }
                    st = syrk_sub_f32_range(BM_LAPACK_UPPER, rem, jb,
                                            a + k * lda + (k + jb), lda,
                                            a + (k + jb) * lda + (k + jb), lda,
                                            0u, rem, 0u, rem, threads, sc,
                                            sc_bytes);
                }
                if (st != BM_OK) {
                    break;
                }
            }
        }
    }
    scratch_release(sc, sc_bytes);
    if (info != NULL) {
        *info = local_info;
    }
    return st;
}

bm_status bm_cpu_dpotrs(bm_lapack_uplo uplo, size_t n, size_t nrhs,
                        const double *a, size_t lda, double *b, size_t ldb,
                        uint32_t threads)
{
    if (uplo != BM_LAPACK_LOWER && uplo != BM_LAPACK_UPPER) {
        return BM_ERR_ARG;
    }
    if (!check_mat_bounds(n, n, lda, sizeof(double)) ||
        !check_mat_bounds(n, nrhs, ldb, sizeof(double))) {
        return BM_ERR_ARG;
    }
    if (n > 0u && nrhs > 0u && (a == NULL || b == NULL)) {
        return BM_ERR_ARG;
    }
    if (n == 0u || nrhs == 0u) {
        return BM_OK;
    }
    bm_status st;
    if (uplo == BM_LAPACK_LOWER) {
        st = bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                          BM_LAPACK_NON_UNIT, n, nrhs, 1.0, a, lda, b, ldb,
                          threads);
        if (st == BM_OK) {
            st = bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_TRANS,
                              BM_LAPACK_NON_UNIT, n, nrhs, 1.0, a, lda, b, ldb,
                              threads);
        }
    } else {
        st = bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER, BM_LAPACK_TRANS,
                          BM_LAPACK_NON_UNIT, n, nrhs, 1.0, a, lda, b, ldb,
                          threads);
        if (st == BM_OK) {
            st = bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                              BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n, nrhs,
                              1.0, a, lda, b, ldb, threads);
        }
    }
    return st;
}

bm_status bm_cpu_spotrs(bm_lapack_uplo uplo, size_t n, size_t nrhs,
                        const float *a, size_t lda, float *b, size_t ldb,
                        uint32_t threads)
{
    if (uplo != BM_LAPACK_LOWER && uplo != BM_LAPACK_UPPER) {
        return BM_ERR_ARG;
    }
    if (!check_mat_bounds(n, n, lda, sizeof(float)) ||
        !check_mat_bounds(n, nrhs, ldb, sizeof(float))) {
        return BM_ERR_ARG;
    }
    if (n > 0u && nrhs > 0u && (a == NULL || b == NULL)) {
        return BM_ERR_ARG;
    }
    if (n == 0u || nrhs == 0u) {
        return BM_OK;
    }
    bm_status st;
    if (uplo == BM_LAPACK_LOWER) {
        st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                          BM_LAPACK_NON_UNIT, n, nrhs, 1.0f, a, lda, b, ldb,
                          threads);
        if (st == BM_OK) {
            st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_TRANS,
                              BM_LAPACK_NON_UNIT, n, nrhs, 1.0f, a, lda, b, ldb,
                              threads);
        }
    } else {
        st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER, BM_LAPACK_TRANS,
                          BM_LAPACK_NON_UNIT, n, nrhs, 1.0f, a, lda, b, ldb,
                          threads);
        if (st == BM_OK) {
            st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                              BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n, nrhs,
                              1.0f, a, lda, b, ldb, threads);
        }
    }
    return st;
}

// ---------------------------------------------------------------------------
// Parallel NEON Row Interchanges (LASWP) & Panel Transposes
// ---------------------------------------------------------------------------

typedef struct {
    double *a;
    size_t lda, c0, c1, k1, k2;
    const int32_t *ipiv;
    int rev;
    uint32_t parts;
} laswp_f64_ctx;

static void laswp_f64_worker(void *vctx, uint32_t idx)
{
    laswp_f64_ctx *ctx = (laswp_f64_ctx *)vctx;
    const size_t ncols = ctx->c1 - ctx->c0;
    const size_t j0 = ctx->c0 + (ncols * idx) / ctx->parts;
    const size_t j1 = ctx->c0 + (ncols * (idx + 1u)) / ctx->parts;
    if (j0 >= j1) {
        return;
    }
    const size_t count = ctx->k2 - ctx->k1;
    for (size_t s = 0u; s < count; s++) {
        const size_t i = ctx->rev ? (ctx->k2 - 1u - s) : (ctx->k1 + s);
        const size_t p = (size_t)ctx->ipiv[i];
        if (p == i) {
            continue;
        }
        double *r0 = ctx->a + i * ctx->lda;
        double *r1 = ctx->a + p * ctx->lda;
        size_t j = j0;
        for (; j + 8u <= j1; j += 8u) {
            float64x2_t a0 = vld1q_f64(r0 + j + 0u), b0 = vld1q_f64(r1 + j + 0u);
            float64x2_t a1 = vld1q_f64(r0 + j + 2u), b1 = vld1q_f64(r1 + j + 2u);
            float64x2_t a2 = vld1q_f64(r0 + j + 4u), b2 = vld1q_f64(r1 + j + 4u);
            float64x2_t a3 = vld1q_f64(r0 + j + 6u), b3 = vld1q_f64(r1 + j + 6u);
            vst1q_f64(r0 + j + 0u, b0);
            vst1q_f64(r1 + j + 0u, a0);
            vst1q_f64(r0 + j + 2u, b1);
            vst1q_f64(r1 + j + 2u, a1);
            vst1q_f64(r0 + j + 4u, b2);
            vst1q_f64(r1 + j + 4u, a2);
            vst1q_f64(r0 + j + 6u, b3);
            vst1q_f64(r1 + j + 6u, a3);
        }
        for (; j + 2u <= j1; j += 2u) {
            float64x2_t a0 = vld1q_f64(r0 + j), b0 = vld1q_f64(r1 + j);
            vst1q_f64(r0 + j, b0);
            vst1q_f64(r1 + j, a0);
        }
        for (; j < j1; j++) {
            double t = r0[j];
            r0[j] = r1[j];
            r1[j] = t;
        }
    }
}

static void laswp_f64(double *a, size_t lda, size_t c0, size_t c1, size_t k1,
                      size_t k2, const int32_t *ipiv, int rev, uint32_t threads)
{
    if (c0 >= c1 || k1 >= k2) {
        return;
    }
    const size_t ncols = c1 - c0;
    const size_t steps = k2 - k1;
    uint32_t p = (threads == 1u || ncols * steps < 16384u || ncols < 64u)
                     ? 1u
                     : clamp_threads(threads, perf_core_count());
    if (p > ncols / 32u) {
        p = (uint32_t)(ncols / 32u);
        if (p < 1u) {
            p = 1u;
        }
    }
    laswp_f64_ctx ctx = {a, lda, c0, c1, k1, k2, ipiv, rev, p};
    if (p == 1u) {
        laswp_f64_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(laswp_f64_worker, &ctx, p);
    }
}

typedef struct {
    float *a;
    size_t lda, c0, c1, k1, k2;
    const int32_t *ipiv;
    int rev;
    uint32_t parts;
} laswp_f32_ctx;

static void laswp_f32_worker(void *vctx, uint32_t idx)
{
    laswp_f32_ctx *ctx = (laswp_f32_ctx *)vctx;
    const size_t ncols = ctx->c1 - ctx->c0;
    const size_t j0 = ctx->c0 + (ncols * idx) / ctx->parts;
    const size_t j1 = ctx->c0 + (ncols * (idx + 1u)) / ctx->parts;
    if (j0 >= j1) {
        return;
    }
    const size_t count = ctx->k2 - ctx->k1;
    for (size_t s = 0u; s < count; s++) {
        const size_t i = ctx->rev ? (ctx->k2 - 1u - s) : (ctx->k1 + s);
        const size_t p = (size_t)ctx->ipiv[i];
        if (p == i) {
            continue;
        }
        float *r0 = ctx->a + i * ctx->lda;
        float *r1 = ctx->a + p * ctx->lda;
        size_t j = j0;
        for (; j + 16u <= j1; j += 16u) {
            float32x4_t a0 = vld1q_f32(r0 + j + 0u), b0 = vld1q_f32(r1 + j + 0u);
            float32x4_t a1 = vld1q_f32(r0 + j + 4u), b1 = vld1q_f32(r1 + j + 4u);
            float32x4_t a2 = vld1q_f32(r0 + j + 8u), b2 = vld1q_f32(r1 + j + 8u);
            float32x4_t a3 = vld1q_f32(r0 + j + 12u),
                        b3 = vld1q_f32(r1 + j + 12u);
            vst1q_f32(r0 + j + 0u, b0);
            vst1q_f32(r1 + j + 0u, a0);
            vst1q_f32(r0 + j + 4u, b1);
            vst1q_f32(r1 + j + 4u, a1);
            vst1q_f32(r0 + j + 8u, b2);
            vst1q_f32(r1 + j + 8u, a2);
            vst1q_f32(r0 + j + 12u, b3);
            vst1q_f32(r1 + j + 12u, a3);
        }
        for (; j + 4u <= j1; j += 4u) {
            float32x4_t a0 = vld1q_f32(r0 + j), b0 = vld1q_f32(r1 + j);
            vst1q_f32(r0 + j, b0);
            vst1q_f32(r1 + j, a0);
        }
        for (; j < j1; j++) {
            float t = r0[j];
            r0[j] = r1[j];
            r1[j] = t;
        }
    }
}

static void laswp_f32(float *a, size_t lda, size_t c0, size_t c1, size_t k1,
                      size_t k2, const int32_t *ipiv, int rev, uint32_t threads)
{
    if (c0 >= c1 || k1 >= k2) {
        return;
    }
    const size_t ncols = c1 - c0;
    const size_t steps = k2 - k1;
    uint32_t p = (threads == 1u || ncols * steps < 32768u || ncols < 128u)
                     ? 1u
                     : clamp_threads(threads, perf_core_count());
    if (p > ncols / 64u) {
        p = (uint32_t)(ncols / 64u);
        if (p < 1u) {
            p = 1u;
        }
    }
    laswp_f32_ctx ctx = {a, lda, c0, c1, k1, k2, ipiv, rev, p};
    if (p == 1u) {
        laswp_f32_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(laswp_f32_worker, &ctx, p);
    }
}

// Deferred left-column swaps: each panel p in [0, npanels-1) covers columns
// [starts[p], ends[p]) and needs swaps ipiv[ends[p] .. k_max - 1] applied.
typedef struct {
    double *a;
    size_t lda, k_max;
    const int32_t *ipiv;
    const size_t *starts;
    const size_t *ends;
    size_t npanels;
    _Atomic size_t next_p;
} left_swp_f64_ctx;

static void left_swp_f64_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    left_swp_f64_ctx *ctx = (left_swp_f64_ctx *)vctx;
    for (;;) {
        const size_t p = atomic_fetch_add_explicit(&ctx->next_p, 1u,
                                                   memory_order_relaxed);
        if (p >= ctx->npanels) {
            break;
        }
        const size_t c0 = ctx->starts[p];
        const size_t c1 = ctx->ends[p];
        if (c1 < ctx->k_max) {
            laswp_f64_ctx sub = {ctx->a,  ctx->lda,  c0, c1, c1,
                                 ctx->k_max, ctx->ipiv, 0,  1u};
            laswp_f64_worker(&sub, 0u);
        }
    }
}

typedef struct {
    float *a;
    size_t lda, k_max;
    const int32_t *ipiv;
    const size_t *starts;
    const size_t *ends;
    size_t npanels;
    _Atomic size_t next_p;
} left_swp_f32_ctx;

static void left_swp_f32_worker(void *vctx, uint32_t idx)
{
    (void)idx;
    left_swp_f32_ctx *ctx = (left_swp_f32_ctx *)vctx;
    for (;;) {
        const size_t p = atomic_fetch_add_explicit(&ctx->next_p, 1u,
                                                   memory_order_relaxed);
        if (p >= ctx->npanels) {
            break;
        }
        const size_t c0 = ctx->starts[p];
        const size_t c1 = ctx->ends[p];
        if (c1 < ctx->k_max) {
            laswp_f32_ctx sub = {ctx->a,  ctx->lda,  c0, c1, c1,
                                 ctx->k_max, ctx->ipiv, 0,  1u};
            laswp_f32_worker(&sub, 0u);
        }
    }
}

// ---------------------------------------------------------------------------
// Column-major Panel Scratch Transpose & Recursive GETF2 (FP64 & FP32)
// ---------------------------------------------------------------------------

typedef struct {
    double *row_mat;
    size_t lda;
    double *col_mat;
    size_t ldw, rows, cols;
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
    const size_t ldw = ctx->ldw;
    if (ctx->to_col) {
        size_t r = r0;
        for (; r + 2u <= r1; r += 2u) {
            const double *src0 = ctx->row_mat + r * lda;
            const double *src1 = ctx->row_mat + (r + 1u) * lda;
            size_t c = 0u;
            for (; c + 2u <= cols; c += 2u) {
                float64x2_t v0 = vld1q_f64(src0 + c);
                float64x2_t v1 = vld1q_f64(src1 + c);
                vst1q_f64(ctx->col_mat + c * ldw + r, vtrn1q_f64(v0, v1));
                vst1q_f64(ctx->col_mat + (c + 1u) * ldw + r, vtrn2q_f64(v0, v1));
            }
            for (; c < cols; c++) {
                ctx->col_mat[c * ldw + r] = src0[c];
                ctx->col_mat[c * ldw + r + 1u] = src1[c];
            }
        }
        for (; r < r1; r++) {
            const double *src0 = ctx->row_mat + r * lda;
            for (size_t c = 0u; c < cols; c++) {
                ctx->col_mat[c * ldw + r] = src0[c];
            }
        }
    } else {
        size_t r = r0;
        for (; r + 2u <= r1; r += 2u) {
            double *d0 = ctx->row_mat + r * lda;
            double *d1 = ctx->row_mat + (r + 1u) * lda;
            size_t c = 0u;
            for (; c + 2u <= cols; c += 2u) {
                float64x2_t v0 = vld1q_f64(ctx->col_mat + c * ldw + r);
                float64x2_t v1 = vld1q_f64(ctx->col_mat + (c + 1u) * ldw + r);
                vst1q_f64(d0 + c, vtrn1q_f64(v0, v1));
                vst1q_f64(d1 + c, vtrn2q_f64(v0, v1));
            }
            for (; c < cols; c++) {
                d0[c] = ctx->col_mat[c * ldw + r];
                d1[c] = ctx->col_mat[c * ldw + r + 1u];
            }
        }
        for (; r < r1; r++) {
            double *d0 = ctx->row_mat + r * lda;
            for (size_t c = 0u; c < cols; c++) {
                d0[c] = ctx->col_mat[c * ldw + r];
            }
        }
    }
}

static void panel_xpose_f64(double *row_mat, size_t lda, double *col_mat,
                            size_t ldw, size_t rows, size_t cols, int to_col,
                            uint32_t threads)
{
    uint32_t p = (threads == 1u || rows * cols < 16384u || rows < 32u)
                     ? 1u
                     : clamp_threads(threads, perf_core_count());
    if (p > rows / 16u) {
        p = (uint32_t)(rows / 16u);
        if (p < 1u) {
            p = 1u;
        }
    }
    panel_xpose_f64_ctx ctx = {row_mat, lda, col_mat, ldw, rows, cols, to_col,
                               p};
    if (p == 1u) {
        panel_xpose_f64_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(panel_xpose_f64_worker, &ctx, p);
    }
}

static size_t argmax_abs_f64(const double *col, size_t start, size_t end)
{
    size_t best_i = start;
    double best_v = fabs(col[start]);
    size_t i = start + 1u;
    for (; i + 8u <= end; i += 8u) {
        float64x2_t m0 =
            vmaxnmq_f64(vabsq_f64(vld1q_f64(col + i)),
                        vabsq_f64(vld1q_f64(col + i + 2u)));
        float64x2_t m1 =
            vmaxnmq_f64(vabsq_f64(vld1q_f64(col + i + 4u)),
                        vabsq_f64(vld1q_f64(col + i + 6u)));
        double bmax = vmaxnmvq_f64(vmaxnmq_f64(m0, m1));
        if (bmax > best_v) {
            for (size_t k = i; k < i + 8u; k++) {
                double v = fabs(col[k]);
                if (v > best_v) {
                    best_v = v;
                    best_i = k;
                }
            }
        }
    }
    for (; i < end; i++) {
        double v = fabs(col[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return best_i;
}

static void swap_col_rows_f64(double *wcol, size_t ldw, size_t c_beg,
                              size_t c_end, size_t k1, size_t k2,
                              const int32_t *ipiv_local)
{
    for (size_t c = c_beg; c < c_end; c++) {
        double *col = wcol + c * ldw;
        for (size_t i = k1; i < k2; i++) {
            const size_t p = (size_t)ipiv_local[i];
            if (p != i) {
                double t = col[i];
                col[i] = col[p];
                col[p] = t;
            }
        }
    }
}

static bm_status getf2_col_f64(double *wcol, size_t ldw, size_t rows, size_t c0,
                               size_t ncols, size_t global_k,
                               int32_t *ipiv_local, int32_t *info,
                               uint32_t threads, void *gemm_sc,
                               size_t gemm_sc_bytes)
{
    if (ncols <= 8u) {
        for (size_t j = 0u; j < ncols; j++) {
            const size_t col = c0 + j;
            double *cp = wcol + col * ldw;
            const size_t piv_i = argmax_abs_f64(cp, col, rows);
            ipiv_local[col] = (int32_t)piv_i;
            if (piv_i != col) {
                for (size_t c = c0; c < c0 + ncols; c++) {
                    double *cc = wcol + c * ldw;
                    double t = cc[col];
                    cc[col] = cc[piv_i];
                    cc[piv_i] = t;
                }
            }
            const double piv = cp[col];
            if (piv == 0.0) {
                if (*info == 0) {
                    *info = (int32_t)(global_k + col + 1u);
                }
                continue;
            }
            const double inv = 1.0 / piv;
            const float64x2_t vinv = vdupq_n_f64(inv);
            size_t r = col + 1u;
            for (; r + 4u <= rows; r += 4u) {
                vst1q_f64(cp + r, vmulq_f64(vld1q_f64(cp + r), vinv));
                vst1q_f64(cp + r + 2u, vmulq_f64(vld1q_f64(cp + r + 2u), vinv));
            }
            for (; r < rows; r++) {
                cp[r] *= inv;
            }
            size_t c = col + 1u;
            for (; c + 2u <= c0 + ncols; c += 2u) {
                double *d0 = wcol + c * ldw;
                double *d1 = wcol + (c + 1u) * ldw;
                const double u0 = d0[col], u1 = d1[col];
                const float64x2_t vu0 = vdupq_n_f64(u0);
                const float64x2_t vu1 = vdupq_n_f64(u1);
                r = col + 1u;
                for (; r + 4u <= rows; r += 4u) {
                    float64x2_t l0 = vld1q_f64(cp + r);
                    float64x2_t l1 = vld1q_f64(cp + r + 2u);
                    vst1q_f64(d0 + r, vfmsq_f64(vld1q_f64(d0 + r), l0, vu0));
                    vst1q_f64(d0 + r + 2u,
                              vfmsq_f64(vld1q_f64(d0 + r + 2u), l1, vu0));
                    vst1q_f64(d1 + r, vfmsq_f64(vld1q_f64(d1 + r), l0, vu1));
                    vst1q_f64(d1 + r + 2u,
                              vfmsq_f64(vld1q_f64(d1 + r + 2u), l1, vu1));
                }
                for (; r < rows; r++) {
                    d0[r] -= cp[r] * u0;
                    d1[r] -= cp[r] * u1;
                }
            }
            for (; c < c0 + ncols; c++) {
                double *d0 = wcol + c * ldw;
                const double u0 = d0[col];
                const float64x2_t vu0 = vdupq_n_f64(u0);
                r = col + 1u;
                for (; r + 2u <= rows; r += 2u) {
                    vst1q_f64(d0 + r,
                              vfmsq_f64(vld1q_f64(d0 + r), vld1q_f64(cp + r),
                                        vu0));
                }
                for (; r < rows; r++) {
                    d0[r] -= cp[r] * u0;
                }
            }
        }
        return BM_OK;
    }

    const size_t n1 = ncols / 2u;
    const size_t n2 = ncols - n1;
    bm_status st = getf2_col_f64(wcol, ldw, rows, c0, n1, global_k, ipiv_local,
                                 info, threads, gemm_sc, gemm_sc_bytes);
    if (st != BM_OK) {
        return st;
    }
    swap_col_rows_f64(wcol, ldw, c0 + n1, c0 + ncols, c0, c0 + n1, ipiv_local);
    // 1-diagonal lower forward solve L11 * U12 = A12 in column-major W_col.
    for (size_t c = c0 + n1; c < c0 + ncols; c++) {
        double *u = wcol + c * ldw;
        for (size_t i = c0; i < c0 + n1; i++) {
            const double ui = u[i];
            if (ui == 0.0) {
                continue;
            }
            const double *lc = wcol + i * ldw;
            const float64x2_t vui = vdupq_n_f64(ui);
            size_t r = i + 1u;
            for (; r + 4u <= c0 + n1; r += 4u) {
                vst1q_f64(u + r,
                          vfmsq_f64(vld1q_f64(u + r), vld1q_f64(lc + r), vui));
                vst1q_f64(u + r + 2u,
                          vfmsq_f64(vld1q_f64(u + r + 2u),
                                    vld1q_f64(lc + r + 2u), vui));
            }
            for (; r < c0 + n1; r++) {
                u[r] -= lc[r] * ui;
            }
        }
    }
    // Trailing panel update A22 -= L21 * U12 via row-major identity
    // (A22^T -= U12^T * L21^T) directly on W_col with zero transpose.
    const size_t rem_r = rows - (c0 + n1);
    if (rem_r > 0u) {
        const uint32_t gth =
            (rem_r * n2 * n1 < 2000000u) ? 1u : threads;
        st = gemm_sub_f64(n2, rem_r, n1, wcol + (c0 + n1) * ldw + c0, ldw, 0,
                          wcol + c0 * ldw + (c0 + n1), ldw, 0,
                          wcol + (c0 + n1) * ldw + (c0 + n1), ldw, gth,
                          gemm_sc, gemm_sc_bytes);
        if (st != BM_OK) {
            return st;
        }
    }
    st = getf2_col_f64(wcol, ldw, rows, c0 + n1, n2, global_k, ipiv_local, info,
                       threads, gemm_sc, gemm_sc_bytes);
    if (st != BM_OK) {
        return st;
    }
    swap_col_rows_f64(wcol, ldw, c0, c0 + n1, c0 + n1, c0 + ncols, ipiv_local);
    return BM_OK;
}

typedef struct {
    float *row_mat;
    size_t lda;
    float *col_mat;
    size_t ldw, rows, cols;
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
    const size_t ldw = ctx->ldw;
    if (ctx->to_col) {
        size_t r = r0;
        for (; r + 4u <= r1; r += 4u) {
            const float *src0 = ctx->row_mat + (r + 0u) * lda;
            const float *src1 = ctx->row_mat + (r + 1u) * lda;
            const float *src2 = ctx->row_mat + (r + 2u) * lda;
            const float *src3 = ctx->row_mat + (r + 3u) * lda;
            size_t c = 0u;
            for (; c + 4u <= cols; c += 4u) {
                float32x4_t v0 = vld1q_f32(src0 + c), v1 = vld1q_f32(src1 + c);
                float32x4_t v2 = vld1q_f32(src2 + c), v3 = vld1q_f32(src3 + c);
                float32x4_t t0 = vtrn1q_f32(v0, v1), t1 = vtrn2q_f32(v0, v1);
                float32x4_t t2 = vtrn1q_f32(v2, v3), t3 = vtrn2q_f32(v2, v3);
                vst1q_f32(ctx->col_mat + (c + 0u) * ldw + r,
                          vreinterpretq_f32_f64(
                              vtrn1q_f64(vreinterpretq_f64_f32(t0),
                                         vreinterpretq_f64_f32(t2))));
                vst1q_f32(ctx->col_mat + (c + 1u) * ldw + r,
                          vreinterpretq_f32_f64(
                              vtrn1q_f64(vreinterpretq_f64_f32(t1),
                                         vreinterpretq_f64_f32(t3))));
                vst1q_f32(ctx->col_mat + (c + 2u) * ldw + r,
                          vreinterpretq_f32_f64(
                              vtrn2q_f64(vreinterpretq_f64_f32(t0),
                                         vreinterpretq_f64_f32(t2))));
                vst1q_f32(ctx->col_mat + (c + 3u) * ldw + r,
                          vreinterpretq_f32_f64(
                              vtrn2q_f64(vreinterpretq_f64_f32(t1),
                                         vreinterpretq_f64_f32(t3))));
            }
            for (; c < cols; c++) {
                ctx->col_mat[c * ldw + r + 0u] = src0[c];
                ctx->col_mat[c * ldw + r + 1u] = src1[c];
                ctx->col_mat[c * ldw + r + 2u] = src2[c];
                ctx->col_mat[c * ldw + r + 3u] = src3[c];
            }
        }
        for (; r < r1; r++) {
            const float *src0 = ctx->row_mat + r * lda;
            for (size_t c = 0u; c < cols; c++) {
                ctx->col_mat[c * ldw + r] = src0[c];
            }
        }
    } else {
        size_t r = r0;
        for (; r + 4u <= r1; r += 4u) {
            float *d0 = ctx->row_mat + (r + 0u) * lda;
            float *d1 = ctx->row_mat + (r + 1u) * lda;
            float *d2 = ctx->row_mat + (r + 2u) * lda;
            float *d3 = ctx->row_mat + (r + 3u) * lda;
            size_t c = 0u;
            for (; c + 4u <= cols; c += 4u) {
                float32x4_t v0 = vld1q_f32(ctx->col_mat + (c + 0u) * ldw + r);
                float32x4_t v1 = vld1q_f32(ctx->col_mat + (c + 1u) * ldw + r);
                float32x4_t v2 = vld1q_f32(ctx->col_mat + (c + 2u) * ldw + r);
                float32x4_t v3 = vld1q_f32(ctx->col_mat + (c + 3u) * ldw + r);
                float32x4_t t0 = vtrn1q_f32(v0, v1), t1 = vtrn2q_f32(v0, v1);
                float32x4_t t2 = vtrn1q_f32(v2, v3), t3 = vtrn2q_f32(v2, v3);
                vst1q_f32(d0 + c,
                          vreinterpretq_f32_f64(
                              vtrn1q_f64(vreinterpretq_f64_f32(t0),
                                         vreinterpretq_f64_f32(t2))));
                vst1q_f32(d1 + c,
                          vreinterpretq_f32_f64(
                              vtrn1q_f64(vreinterpretq_f64_f32(t1),
                                         vreinterpretq_f64_f32(t3))));
                vst1q_f32(d2 + c,
                          vreinterpretq_f32_f64(
                              vtrn2q_f64(vreinterpretq_f64_f32(t0),
                                         vreinterpretq_f64_f32(t2))));
                vst1q_f32(d3 + c,
                          vreinterpretq_f32_f64(
                              vtrn2q_f64(vreinterpretq_f64_f32(t1),
                                         vreinterpretq_f64_f32(t3))));
            }
            for (; c < cols; c++) {
                d0[c] = ctx->col_mat[c * ldw + r + 0u];
                d1[c] = ctx->col_mat[c * ldw + r + 1u];
                d2[c] = ctx->col_mat[c * ldw + r + 2u];
                d3[c] = ctx->col_mat[c * ldw + r + 3u];
            }
        }
        for (; r < r1; r++) {
            float *d0 = ctx->row_mat + r * lda;
            for (size_t c = 0u; c < cols; c++) {
                d0[c] = ctx->col_mat[c * ldw + r];
            }
        }
    }
}

static void panel_xpose_f32(float *row_mat, size_t lda, float *col_mat,
                            size_t ldw, size_t rows, size_t cols, int to_col,
                            uint32_t threads)
{
    uint32_t p = (threads == 1u || rows * cols < 32768u || rows < 32u)
                     ? 1u
                     : clamp_threads(threads, perf_core_count());
    if (p > rows / 16u) {
        p = (uint32_t)(rows / 16u);
        if (p < 1u) {
            p = 1u;
        }
    }
    panel_xpose_f32_ctx ctx = {row_mat, lda, col_mat, ldw, rows, cols, to_col,
                               p};
    if (p == 1u) {
        panel_xpose_f32_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(panel_xpose_f32_worker, &ctx, p);
    }
}

static size_t argmax_abs_f32(const float *col, size_t start, size_t end)
{
    size_t best_i = start;
    float best_v = fabsf(col[start]);
    size_t i = start + 1u;
    for (; i + 16u <= end; i += 16u) {
        float32x4_t m0 =
            vmaxnmq_f32(vabsq_f32(vld1q_f32(col + i)),
                        vabsq_f32(vld1q_f32(col + i + 4u)));
        float32x4_t m1 =
            vmaxnmq_f32(vabsq_f32(vld1q_f32(col + i + 8u)),
                        vabsq_f32(vld1q_f32(col + i + 12u)));
        float bmax = vmaxnmvq_f32(vmaxnmq_f32(m0, m1));
        if (bmax > best_v) {
            for (size_t k = i; k < i + 16u; k++) {
                float v = fabsf(col[k]);
                if (v > best_v) {
                    best_v = v;
                    best_i = k;
                }
            }
        }
    }
    for (; i < end; i++) {
        float v = fabsf(col[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return best_i;
}

static void swap_col_rows_f32(float *wcol, size_t ldw, size_t c_beg,
                              size_t c_end, size_t k1, size_t k2,
                              const int32_t *ipiv_local)
{
    for (size_t c = c_beg; c < c_end; c++) {
        float *col = wcol + c * ldw;
        for (size_t i = k1; i < k2; i++) {
            const size_t p = (size_t)ipiv_local[i];
            if (p != i) {
                float t = col[i];
                col[i] = col[p];
                col[p] = t;
            }
        }
    }
}

typedef struct {
    float *wcol;
    size_t ldw, c0, n1, n2;
    const int32_t *ipiv_local;
    uint32_t parts;
} getf2_u12_f32_ctx;

static void getf2_u12_f32_worker(void *vctx, uint32_t idx)
{
    getf2_u12_f32_ctx *ctx = (getf2_u12_f32_ctx *)vctx;
    const size_t c0 = ctx->c0;
    const size_t n1 = ctx->n1;
    const size_t cb = c0 + n1 + (ctx->n2 * idx) / ctx->parts;
    const size_t ce = c0 + n1 + (ctx->n2 * (idx + 1u)) / ctx->parts;
    if (cb >= ce) {
        return;
    }
    swap_col_rows_f32(ctx->wcol, ctx->ldw, cb, ce, c0, c0 + n1,
                      ctx->ipiv_local);
    for (size_t c = cb; c < ce; c++) {
        float *u = ctx->wcol + c * ctx->ldw;
        for (size_t i = c0; i < c0 + n1; i++) {
            const float ui = u[i];
            if (ui == 0.0f) {
                continue;
            }
            const float *lc = ctx->wcol + i * ctx->ldw;
            const float32x4_t vui = vdupq_n_f32(ui);
            size_t r = i + 1u;
            for (; r + 8u <= c0 + n1; r += 8u) {
                vst1q_f32(u + r,
                          vfmsq_f32(vld1q_f32(u + r), vld1q_f32(lc + r), vui));
                vst1q_f32(u + r + 4u,
                          vfmsq_f32(vld1q_f32(u + r + 4u),
                                    vld1q_f32(lc + r + 4u), vui));
            }
            for (; r < c0 + n1; r++) {
                u[r] -= lc[r] * ui;
            }
        }
    }
}

typedef struct {
    float *wcol;
    size_t ldw, c_beg, c_end, k1, k2;
    const int32_t *ipiv_local;
    uint32_t parts;
} swap_col_f32_ctx;

static void swap_col_f32_worker(void *vctx, uint32_t idx)
{
    swap_col_f32_ctx *ctx = (swap_col_f32_ctx *)vctx;
    const size_t nc = ctx->c_end - ctx->c_beg;
    const size_t cb = ctx->c_beg + (nc * idx) / ctx->parts;
    const size_t ce = ctx->c_beg + (nc * (idx + 1u)) / ctx->parts;
    if (cb < ce) {
        swap_col_rows_f32(ctx->wcol, ctx->ldw, cb, ce, ctx->k1, ctx->k2,
                          ctx->ipiv_local);
    }
}

typedef struct {
    float *wcol;
    size_t ldw, rows, c0, n1, n2;
    uint32_t parts;
} getf2_rk_f32_ctx;

// Zero-pack contiguous NEON rank-n1 update for small panel widths (n2 <= 16).
static void getf2_rk_f32_worker(void *vctx, uint32_t idx)
{
    getf2_rk_f32_ctx *ctx = (getf2_rk_f32_ctx *)vctx;
    const size_t c0 = ctx->c0;
    const size_t n1 = ctx->n1;
    const size_t n2 = ctx->n2;
    const size_t ldw = ctx->ldw;
    const size_t rb = c0 + n1;
    const size_t span = ctx->rows - rb;
    const size_t r0 = rb + (span * idx) / ctx->parts;
    const size_t r1 = rb + (span * (idx + 1u)) / ctx->parts;
    if (r0 >= r1) {
        return;
    }
    size_t j = 0u;
    for (; j + 4u <= n2; j += 4u) {
        float *d0 = ctx->wcol + (c0 + n1 + j + 0u) * ldw;
        float *d1 = ctx->wcol + (c0 + n1 + j + 1u) * ldw;
        float *d2 = ctx->wcol + (c0 + n1 + j + 2u) * ldw;
        float *d3 = ctx->wcol + (c0 + n1 + j + 3u) * ldw;
        size_t r = r0;
        for (; r + 4u <= r1; r += 4u) {
            float32x4_t a0 = vld1q_f32(d0 + r);
            float32x4_t a1 = vld1q_f32(d1 + r);
            float32x4_t a2 = vld1q_f32(d2 + r);
            float32x4_t a3 = vld1q_f32(d3 + r);
            for (size_t p = 0u; p < n1; p++) {
                float32x4_t lv = vld1q_f32(ctx->wcol + (c0 + p) * ldw + r);
                a0 = vfmsq_f32(a0, lv, vdupq_n_f32(d0[c0 + p]));
                a1 = vfmsq_f32(a1, lv, vdupq_n_f32(d1[c0 + p]));
                a2 = vfmsq_f32(a2, lv, vdupq_n_f32(d2[c0 + p]));
                a3 = vfmsq_f32(a3, lv, vdupq_n_f32(d3[c0 + p]));
            }
            vst1q_f32(d0 + r, a0);
            vst1q_f32(d1 + r, a1);
            vst1q_f32(d2 + r, a2);
            vst1q_f32(d3 + r, a3);
        }
        for (; r < r1; r++) {
            float v0 = d0[r], v1 = d1[r], v2 = d2[r], v3 = d3[r];
            for (size_t p = 0u; p < n1; p++) {
                const float lv = ctx->wcol[(c0 + p) * ldw + r];
                v0 -= lv * d0[c0 + p];
                v1 -= lv * d1[c0 + p];
                v2 -= lv * d2[c0 + p];
                v3 -= lv * d3[c0 + p];
            }
            d0[r] = v0;
            d1[r] = v1;
            d2[r] = v2;
            d3[r] = v3;
        }
    }
    for (; j < n2; j++) {
        float *d0 = ctx->wcol + (c0 + n1 + j) * ldw;
        size_t r = r0;
        for (; r + 4u <= r1; r += 4u) {
            float32x4_t a0 = vld1q_f32(d0 + r);
            for (size_t p = 0u; p < n1; p++) {
                float32x4_t lv = vld1q_f32(ctx->wcol + (c0 + p) * ldw + r);
                a0 = vfmsq_f32(a0, lv, vdupq_n_f32(d0[c0 + p]));
            }
            vst1q_f32(d0 + r, a0);
        }
        for (; r < r1; r++) {
            float v0 = d0[r];
            for (size_t p = 0u; p < n1; p++) {
                v0 -= ctx->wcol[(c0 + p) * ldw + r] * d0[c0 + p];
            }
            d0[r] = v0;
        }
    }
}

static bm_status getf2_col_f32(float *wcol, size_t ldw, size_t rows, size_t c0,
                               size_t ncols, size_t global_k,
                               int32_t *ipiv_local, int32_t *info,
                               uint32_t threads, void *gemm_sc,
                               size_t gemm_sc_bytes)
{
    if (ncols <= 8u) {
        for (size_t j = 0u; j < ncols; j++) {
            const size_t col = c0 + j;
            float *cp = wcol + col * ldw;
            const size_t piv_i = argmax_abs_f32(cp, col, rows);
            ipiv_local[col] = (int32_t)piv_i;
            if (piv_i != col) {
                for (size_t c = c0; c < c0 + ncols; c++) {
                    float *cc = wcol + c * ldw;
                    float t = cc[col];
                    cc[col] = cc[piv_i];
                    cc[piv_i] = t;
                }
            }
            const float piv = cp[col];
            if (piv == 0.0f) {
                if (*info == 0) {
                    *info = (int32_t)(global_k + col + 1u);
                }
                continue;
            }
            const float inv = 1.0f / piv;
            const float32x4_t vinv = vdupq_n_f32(inv);
            size_t r = col + 1u;
            for (; r + 8u <= rows; r += 8u) {
                vst1q_f32(cp + r, vmulq_f32(vld1q_f32(cp + r), vinv));
                vst1q_f32(cp + r + 4u, vmulq_f32(vld1q_f32(cp + r + 4u), vinv));
            }
            for (; r < rows; r++) {
                cp[r] *= inv;
            }
            size_t c = col + 1u;
            for (; c + 4u <= c0 + ncols; c += 4u) {
                float *d0 = wcol + (c + 0u) * ldw;
                float *d1 = wcol + (c + 1u) * ldw;
                float *d2 = wcol + (c + 2u) * ldw;
                float *d3 = wcol + (c + 3u) * ldw;
                const float u0 = d0[col], u1 = d1[col];
                const float u2 = d2[col], u3 = d3[col];
                const float32x4_t vu0 = vdupq_n_f32(u0);
                const float32x4_t vu1 = vdupq_n_f32(u1);
                const float32x4_t vu2 = vdupq_n_f32(u2);
                const float32x4_t vu3 = vdupq_n_f32(u3);
                r = col + 1u;
                for (; r + 8u <= rows; r += 8u) {
                    float32x4_t l0 = vld1q_f32(cp + r);
                    float32x4_t l1 = vld1q_f32(cp + r + 4u);
                    vst1q_f32(d0 + r, vfmsq_f32(vld1q_f32(d0 + r), l0, vu0));
                    vst1q_f32(d0 + r + 4u,
                              vfmsq_f32(vld1q_f32(d0 + r + 4u), l1, vu0));
                    vst1q_f32(d1 + r, vfmsq_f32(vld1q_f32(d1 + r), l0, vu1));
                    vst1q_f32(d1 + r + 4u,
                              vfmsq_f32(vld1q_f32(d1 + r + 4u), l1, vu1));
                    vst1q_f32(d2 + r, vfmsq_f32(vld1q_f32(d2 + r), l0, vu2));
                    vst1q_f32(d2 + r + 4u,
                              vfmsq_f32(vld1q_f32(d2 + r + 4u), l1, vu2));
                    vst1q_f32(d3 + r, vfmsq_f32(vld1q_f32(d3 + r), l0, vu3));
                    vst1q_f32(d3 + r + 4u,
                              vfmsq_f32(vld1q_f32(d3 + r + 4u), l1, vu3));
                }
                for (; r < rows; r++) {
                    const float lr = cp[r];
                    d0[r] -= lr * u0;
                    d1[r] -= lr * u1;
                    d2[r] -= lr * u2;
                    d3[r] -= lr * u3;
                }
            }
            for (; c + 2u <= c0 + ncols; c += 2u) {
                float *d0 = wcol + c * ldw;
                float *d1 = wcol + (c + 1u) * ldw;
                const float u0 = d0[col], u1 = d1[col];
                const float32x4_t vu0 = vdupq_n_f32(u0);
                const float32x4_t vu1 = vdupq_n_f32(u1);
                r = col + 1u;
                for (; r + 8u <= rows; r += 8u) {
                    float32x4_t l0 = vld1q_f32(cp + r);
                    float32x4_t l1 = vld1q_f32(cp + r + 4u);
                    vst1q_f32(d0 + r, vfmsq_f32(vld1q_f32(d0 + r), l0, vu0));
                    vst1q_f32(d0 + r + 4u,
                              vfmsq_f32(vld1q_f32(d0 + r + 4u), l1, vu0));
                    vst1q_f32(d1 + r, vfmsq_f32(vld1q_f32(d1 + r), l0, vu1));
                    vst1q_f32(d1 + r + 4u,
                              vfmsq_f32(vld1q_f32(d1 + r + 4u), l1, vu1));
                }
                for (; r < rows; r++) {
                    d0[r] -= cp[r] * u0;
                    d1[r] -= cp[r] * u1;
                }
            }
            for (; c < c0 + ncols; c++) {
                float *d0 = wcol + c * ldw;
                const float u0 = d0[col];
                const float32x4_t vu0 = vdupq_n_f32(u0);
                r = col + 1u;
                for (; r + 4u <= rows; r += 4u) {
                    vst1q_f32(d0 + r,
                              vfmsq_f32(vld1q_f32(d0 + r), vld1q_f32(cp + r),
                                        vu0));
                }
                for (; r < rows; r++) {
                    d0[r] -= cp[r] * u0;
                }
            }
        }
        return BM_OK;
    }

    const size_t n1 = ncols / 2u;
    const size_t n2 = ncols - n1;
    bm_status st = getf2_col_f32(wcol, ldw, rows, c0, n1, global_k, ipiv_local,
                                 info, threads, gemm_sc, gemm_sc_bytes);
    if (st != BM_OK) {
        return st;
    }
    uint32_t up = (threads == 1u || n1 * n2 < 512u || n2 < 16u)
                      ? 1u
                      : clamp_threads(threads, perf_core_count());
    if (up > n2 / 8u) {
        up = (uint32_t)(n2 / 8u);
        if (up < 1u) {
            up = 1u;
        }
    }
    getf2_u12_f32_ctx uctx = {wcol, ldw, c0, n1, n2, ipiv_local, up};
    if (up == 1u) {
        getf2_u12_f32_worker(&uctx, 0u);
    } else {
        bm_sme_pool_run(getf2_u12_f32_worker, &uctx, up);
    }
    const size_t rem_r = rows - (c0 + n1);
    if (rem_r > 0u) {
        if (n2 <= 16u) {
            uint32_t rp = (threads == 1u || rem_r < 512u)
                              ? 1u
                              : clamp_threads(threads, 4u);
            getf2_rk_f32_ctx rctx = {wcol, ldw, rows, c0, n1, n2, rp};
            if (rp == 1u) {
                getf2_rk_f32_worker(&rctx, 0u);
            } else {
                bm_sme_pool_run(getf2_rk_f32_worker, &rctx, rp);
            }
        } else {
            st = gemm_sub_f32(n2, rem_r, n1, wcol + (c0 + n1) * ldw + c0, ldw,
                              0, wcol + c0 * ldw + (c0 + n1), ldw, 0,
                              wcol + (c0 + n1) * ldw + (c0 + n1), ldw, threads,
                              gemm_sc, gemm_sc_bytes);
            if (st != BM_OK) {
                return st;
            }
        }
    }
    st = getf2_col_f32(wcol, ldw, rows, c0 + n1, n2, global_k, ipiv_local, info,
                       threads, gemm_sc, gemm_sc_bytes);
    if (st != BM_OK) {
        return st;
    }
    uint32_t sp = (threads == 1u || n1 < 32u || n2 < 32u)
                      ? 1u
                      : clamp_threads(threads, perf_core_count());
    if (sp > n1 / 16u) {
        sp = (uint32_t)(n1 / 16u);
        if (sp < 1u) {
            sp = 1u;
        }
    }
    swap_col_f32_ctx sctx = {wcol, ldw, c0, c0 + n1, c0 + n1, c0 + ncols,
                             ipiv_local, sp};
    if (sp == 1u) {
        swap_col_f32_worker(&sctx, 0u);
    } else {
        bm_sme_pool_run(swap_col_f32_worker, &sctx, sp);
    }
    return BM_OK;
}

static size_t choose_getrf_nb_f64(size_t k_max)
{
    if (k_max <= 256u) {
        return 48u;
    }
    if (k_max <= 512u) {
        return 96u;
    }
    if (k_max <= 1536u) {
        return 128u;
    }
    return 256u;
}

static size_t choose_getrf_nb_f32(size_t k_max)
{
    if (k_max <= 256u) {
        return 64u;
    }
    if (k_max <= 1024u) {
        return 128u;
    }
    return 256u;
}

bm_status bm_cpu_dgetrf(size_t m, size_t n, double *a, size_t lda,
                        int32_t *ipiv, int32_t *info, uint32_t threads)
{
    if (!check_mat_bounds(m, n, lda, sizeof(double))) {
        return BM_ERR_ARG;
    }
    const size_t k_max = m < n ? m : n;
    if (m > 0u && n > 0u && (a == NULL || ipiv == NULL)) {
        return BM_ERR_ARG;
    }
    int32_t local_info = 0;
    if (k_max == 0u) {
        if (info != NULL) {
            *info = 0;
        }
        return BM_OK;
    }

    const uint32_t eff_th =
        (threads == 1u || (double)m * (double)n * (double)k_max < 2.0e7)
            ? 1u
            : threads;
    const size_t nb = choose_getrf_nb_f64(k_max);
    const size_t ldw_max = round_up_sz(m, 16u) + 8u;
    const size_t panel_bytes = round_up_sz(nb * ldw_max * sizeof(double), 128u);
    const size_t gemm_need =
        (round_up_sz(m, MR64) * nb + round_up_sz(n, NR64) * nb) *
        sizeof(double);
    size_t sc_need = panel_bytes + gemm_need;
    if (sc_need > LAPACK_SCRATCH_MAX_BYTES) {
        sc_need = panel_bytes + (16u << 20);
    }
    size_t sc_bytes = 0u;
    void *sc = scratch_acquire(sc_need, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    double *wcol = (double *)sc;
    void *gemm_sc = (uint8_t *)sc + panel_bytes;
    const size_t gemm_sc_bytes =
        sc_bytes > panel_bytes ? sc_bytes - panel_bytes : 0u;

    const size_t max_panels = (k_max + nb - 1u) / nb;
    size_t p_stk[128];
    int32_t ipiv_stk[512];
    size_t *p_heap = NULL;
    int32_t *ipiv_heap = NULL;
    size_t *p_starts = p_stk;
    int32_t *ipiv_local = ipiv_stk;
    if (max_panels > 64u) {
        p_heap = (size_t *)malloc(max_panels * 2u * sizeof(size_t));
        p_starts = p_heap;
    }
    if (nb > 512u) {
        ipiv_heap = (int32_t *)malloc(nb * sizeof(int32_t));
        ipiv_local = ipiv_heap;
    }
    if (p_starts == NULL || ipiv_local == NULL) {
        free(p_heap);
        free(ipiv_heap);
        scratch_release(sc, sc_bytes);
        return BM_ERR_MEMORY;
    }
    size_t *p_ends = p_starts + max_panels;
    size_t npanels = 0u;

    bm_status st = BM_OK;
    for (size_t k = 0u; k < k_max; k += nb) {
        const size_t jb = k_max - k < nb ? k_max - k : nb;
        const size_t rows = m - k;
        const size_t ldw = round_up_sz(rows, 16u) + 8u;

        panel_xpose_f64(a + k * lda + k, lda, wcol, ldw, rows, jb, 1, eff_th);
        st = getf2_col_f64(wcol, ldw, rows, 0u, jb, k, ipiv_local, &local_info,
                           eff_th, gemm_sc, gemm_sc_bytes);
        if (st != BM_OK) {
            break;
        }
        panel_xpose_f64(a + k * lda + k, lda, wcol, ldw, rows, jb, 0, eff_th);
        for (size_t i = 0u; i < jb; i++) {
            ipiv[k + i] = (int32_t)(k + (size_t)ipiv_local[i]);
        }

        p_starts[npanels] = k;
        p_ends[npanels] = k + jb;
        npanels++;

        if (k + jb < n) {
            const size_t rem_c = n - (k + jb);
            laswp_f64(a, lda, k + jb, n, k, k + jb, ipiv, 0, eff_th);
            st = trsm_rec_f64(BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                              BM_LAPACK_NO_TRANS, BM_LAPACK_UNIT, jb, rem_c,
                              a + k * lda + k, lda, a + k * lda + (k + jb), lda,
                              eff_th, gemm_sc, gemm_sc_bytes);
            if (st != BM_OK) {
                break;
            }
            if (k + jb < m) {
                const size_t rem_r = m - (k + jb);
                st = gemm_sub_f64(rem_r, rem_c, jb, a + (k + jb) * lda + k, lda,
                                  0, a + k * lda + (k + jb), lda, 0,
                                  a + (k + jb) * lda + (k + jb), lda, eff_th,
                                  gemm_sc, gemm_sc_bytes);
                if (st != BM_OK) {
                    break;
                }
            }
        }
    }

    if (st == BM_OK && npanels > 1u) {
        uint32_t sw_parts =
            (eff_th == 1u || k_max < 384u)
                ? 1u
                : clamp_threads(eff_th, perf_core_count());
        if (sw_parts > npanels - 1u) {
            sw_parts = (uint32_t)(npanels - 1u);
        }
        left_swp_f64_ctx lctx = {a, lda, k_max, ipiv, p_starts, p_ends,
                                 npanels - 1u, 0u};
        if (sw_parts == 1u) {
            left_swp_f64_worker(&lctx, 0u);
        } else {
            bm_sme_pool_run(left_swp_f64_worker, &lctx, sw_parts);
        }
    }

    free(p_heap);
    free(ipiv_heap);
    scratch_release(sc, sc_bytes);
    if (info != NULL) {
        *info = local_info;
    }
    return st;
}

bm_status bm_cpu_sgetrf(size_t m, size_t n, float *a, size_t lda,
                        int32_t *ipiv, int32_t *info, uint32_t threads)
{
    if (!check_mat_bounds(m, n, lda, sizeof(float))) {
        return BM_ERR_ARG;
    }
    const size_t k_max = m < n ? m : n;
    if (m > 0u && n > 0u && (a == NULL || ipiv == NULL)) {
        return BM_ERR_ARG;
    }
    int32_t local_info = 0;
    if (k_max == 0u) {
        if (info != NULL) {
            *info = 0;
        }
        return BM_OK;
    }

    const uint32_t eff_th =
        (threads == 1u || (double)m * (double)n * (double)k_max < 4.0e7)
            ? 1u
            : threads;
    const size_t nb = choose_getrf_nb_f32(k_max);
    const size_t ldw_max = round_up_sz(m, 16u) + 16u;
    const size_t panel_bytes = round_up_sz(nb * ldw_max * sizeof(float), 128u);
    const size_t gemm_need =
        (round_up_sz(m, MR32) * nb + round_up_sz(n, NR32) * nb) * sizeof(float);
    size_t sc_need = panel_bytes + gemm_need;
    if (sc_need > LAPACK_SCRATCH_MAX_BYTES) {
        sc_need = panel_bytes + (16u << 20);
    }
    size_t sc_bytes = 0u;
    void *sc = scratch_acquire(sc_need, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    float *wcol = (float *)sc;
    void *gemm_sc = (uint8_t *)sc + panel_bytes;
    const size_t gemm_sc_bytes =
        sc_bytes > panel_bytes ? sc_bytes - panel_bytes : 0u;

    const size_t max_panels = (k_max + nb - 1u) / nb;
    size_t p_stk[128];
    int32_t ipiv_stk[512];
    size_t *p_heap = NULL;
    int32_t *ipiv_heap = NULL;
    size_t *p_starts = p_stk;
    int32_t *ipiv_local = ipiv_stk;
    if (max_panels > 64u) {
        p_heap = (size_t *)malloc(max_panels * 2u * sizeof(size_t));
        p_starts = p_heap;
    }
    if (nb > 512u) {
        ipiv_heap = (int32_t *)malloc(nb * sizeof(int32_t));
        ipiv_local = ipiv_heap;
    }
    if (p_starts == NULL || ipiv_local == NULL) {
        free(p_heap);
        free(ipiv_heap);
        scratch_release(sc, sc_bytes);
        return BM_ERR_MEMORY;
    }
    size_t *p_ends = p_starts + max_panels;
    size_t npanels = 0u;

    bm_status st = BM_OK;
    for (size_t k = 0u; k < k_max; k += nb) {
        const size_t jb = k_max - k < nb ? k_max - k : nb;
        const size_t rows = m - k;
        const size_t ldw = round_up_sz(rows, 16u) + 16u;

        panel_xpose_f32(a + k * lda + k, lda, wcol, ldw, rows, jb, 1, eff_th);
        st = getf2_col_f32(wcol, ldw, rows, 0u, jb, k, ipiv_local, &local_info,
                           eff_th, gemm_sc, gemm_sc_bytes);
        if (st != BM_OK) {
            break;
        }
        panel_xpose_f32(a + k * lda + k, lda, wcol, ldw, rows, jb, 0, eff_th);
        for (size_t i = 0u; i < jb; i++) {
            ipiv[k + i] = (int32_t)(k + (size_t)ipiv_local[i]);
        }

        p_starts[npanels] = k;
        p_ends[npanels] = k + jb;
        npanels++;

        if (k + jb < n) {
            const size_t rem_c = n - (k + jb);
            laswp_f32(a, lda, k + jb, n, k, k + jb, ipiv, 0, eff_th);
            st = trsm_u12_panel_f32(jb, rem_c, a + k * lda + k, lda,
                                    a + k * lda + (k + jb), lda, eff_th,
                                    gemm_sc, gemm_sc_bytes);
            if (st != BM_OK) {
                break;
            }
            if (k + jb < m) {
                const size_t rem_r = m - (k + jb);
                st = gemm_sub_f32(rem_r, rem_c, jb, a + (k + jb) * lda + k, lda,
                                  0, a + k * lda + (k + jb), lda, 0,
                                  a + (k + jb) * lda + (k + jb), lda, eff_th,
                                  gemm_sc, gemm_sc_bytes);
                if (st != BM_OK) {
                    break;
                }
            }
        }
    }

    if (st == BM_OK && npanels > 1u) {
        uint32_t sw_parts =
            (eff_th == 1u || k_max < 512u)
                ? 1u
                : clamp_threads(eff_th, perf_core_count());
        if (sw_parts > npanels - 1u) {
            sw_parts = (uint32_t)(npanels - 1u);
        }
        left_swp_f32_ctx lctx = {a, lda, k_max, ipiv, p_starts, p_ends,
                                 npanels - 1u, 0u};
        if (sw_parts == 1u) {
            left_swp_f32_worker(&lctx, 0u);
        } else {
            bm_sme_pool_run(left_swp_f32_worker, &lctx, sw_parts);
        }
    }

    free(p_heap);
    free(ipiv_heap);
    scratch_release(sc, sc_bytes);
    if (info != NULL) {
        *info = local_info;
    }
    return st;
}

static int validate_ipiv(const int32_t *ipiv, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (ipiv[i] < 0 || (size_t)ipiv[i] >= n) {
            return 0;
        }
    }
    return 1;
}

bm_status bm_cpu_dgetrs(bm_lapack_trans trans, size_t n, size_t nrhs,
                        const double *a, size_t lda, const int32_t *ipiv,
                        double *b, size_t ldb, uint32_t threads)
{
    if (trans != BM_LAPACK_NO_TRANS && trans != BM_LAPACK_TRANS) {
        return BM_ERR_ARG;
    }
    if (!check_mat_bounds(n, n, lda, sizeof(double)) ||
        !check_mat_bounds(n, nrhs, ldb, sizeof(double))) {
        return BM_ERR_ARG;
    }
    if (n > 0u && nrhs > 0u && (a == NULL || b == NULL || ipiv == NULL)) {
        return BM_ERR_ARG;
    }
    if (n == 0u || nrhs == 0u) {
        return BM_OK;
    }
    if (!validate_ipiv(ipiv, n)) {
        return BM_ERR_ARG;
    }
    bm_status st;
    if (trans == BM_LAPACK_NO_TRANS) {
        laswp_f64(b, ldb, 0u, nrhs, 0u, n, ipiv, 0, threads);
        st = bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                          BM_LAPACK_UNIT, n, nrhs, 1.0, a, lda, b, ldb,
                          threads);
        if (st == BM_OK) {
            st = bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                              BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n, nrhs,
                              1.0, a, lda, b, ldb, threads);
        }
    } else {
        st = bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER, BM_LAPACK_TRANS,
                          BM_LAPACK_NON_UNIT, n, nrhs, 1.0, a, lda, b, ldb,
                          threads);
        if (st == BM_OK) {
            st = bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_TRANS,
                              BM_LAPACK_UNIT, n, nrhs, 1.0, a, lda, b, ldb,
                              threads);
        }
        if (st == BM_OK) {
            laswp_f64(b, ldb, 0u, nrhs, 0u, n, ipiv, 1, threads);
        }
    }
    return st;
}

bm_status bm_cpu_sgetrs(bm_lapack_trans trans, size_t n, size_t nrhs,
                        const float *a, size_t lda, const int32_t *ipiv,
                        float *b, size_t ldb, uint32_t threads)
{
    if (trans != BM_LAPACK_NO_TRANS && trans != BM_LAPACK_TRANS) {
        return BM_ERR_ARG;
    }
    if (!check_mat_bounds(n, n, lda, sizeof(float)) ||
        !check_mat_bounds(n, nrhs, ldb, sizeof(float))) {
        return BM_ERR_ARG;
    }
    if (n > 0u && nrhs > 0u && (a == NULL || b == NULL || ipiv == NULL)) {
        return BM_ERR_ARG;
    }
    if (n == 0u || nrhs == 0u) {
        return BM_OK;
    }
    if (!validate_ipiv(ipiv, n)) {
        return BM_ERR_ARG;
    }
    bm_status st;
    if (trans == BM_LAPACK_NO_TRANS) {
        laswp_f32(b, ldb, 0u, nrhs, 0u, n, ipiv, 0, threads);
        st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                          BM_LAPACK_UNIT, n, nrhs, 1.0f, a, lda, b, ldb,
                          threads);
        if (st == BM_OK) {
            st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                              BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT, n, nrhs,
                              1.0f, a, lda, b, ldb, threads);
        }
    } else {
        st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_UPPER, BM_LAPACK_TRANS,
                          BM_LAPACK_NON_UNIT, n, nrhs, 1.0f, a, lda, b, ldb,
                          threads);
        if (st == BM_OK) {
            st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_TRANS,
                              BM_LAPACK_UNIT, n, nrhs, 1.0f, a, lda, b, ldb,
                              threads);
        }
        if (st == BM_OK) {
            laswp_f32(b, ldb, 0u, nrhs, 0u, n, ipiv, 1, threads);
        }
    }
    return st;
}

// ---------------------------------------------------------------------------
// Hidden internal FP32 helpers shared with src/gpu_lapack.m (zero-copy hetero)
// ---------------------------------------------------------------------------

__attribute__((visibility("hidden"))) bm_status
bm_cpu_lapack_gemm_f32_sub(size_t m, size_t n, size_t k, const float *a,
                           size_t lda, int ta, const float *b, size_t ldb,
                           int tb, float *c, size_t ldc)
{
    return gemm_sub_f32(m, n, k, a, lda, ta, b, ldb, tb, c, ldc, 0u, NULL, 0u);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_lapack_syrk_f32_range(bm_lapack_uplo uplo, size_t n, size_t k,
                             const float *a, size_t lda, float *c, size_t ldc,
                             size_t r_start, size_t r_end, size_t c_start,
                             size_t c_end)
{
    return syrk_sub_f32_range(uplo, n, k, a, lda, c, ldc, r_start, r_end,
                              c_start, c_end, 0u, NULL, 0u);
}

__attribute__((visibility("hidden"))) void
bm_cpu_lapack_laswp_f32(float *a, size_t lda, size_t c0, size_t c1, size_t k1,
                        size_t k2, const int32_t *ipiv, int rev)
{
    laswp_f32(a, lda, c0, c1, k1, k2, ipiv, rev, 0u);
}

// Factors one Cholesky panel of width jb at global offset k (A[k..n, k..n]):
// contiguous diagonal jb x jb POTRF + 10-core pre-packed off-diagonal TRSM.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_lapack_panel_spotrf(bm_lapack_uplo uplo, size_t rem, size_t jb,
                           float *a_sub, size_t lda, size_t global_off,
                           int32_t *info)
{
    int32_t loc = 0;
    const uint32_t max_p = perf_core_count();
    const size_t ldd = round_up_sz(jb, 32u) + 16u;
    const size_t max_tile = 128u;
    const size_t wbuf_stride =
        round_up_sz(jb * (round_up_sz(max_tile, 32u) + 16u) +
                        max_tile * ldd + 128u * 32u,
                    16u);
    const size_t diag_elems = round_up_sz(jb * ldd, 16u);
    const size_t p11_elems = round_up_sz(round_up_sz(jb, NR32) * jb, 16u);
    const size_t wbuf_elems = (size_t)max_p * wbuf_stride;
    const size_t diag_sc_elems = round_up_sz(jb * jb * 2u + 8192u, 16u);
    const size_t need_bytes =
        (diag_elems + p11_elems + wbuf_elems + diag_sc_elems) * sizeof(float);

    size_t sc_bytes = 0u;
    void *sc = scratch_acquire(need_bytes > (4u << 20) ? need_bytes : (4u << 20),
                               &sc_bytes);
    bm_status st = BM_OK;
    if (bm_sme_present() && jb <= 512u && sc != NULL &&
        sc_bytes >= need_bytes) {
        float *diag_w = (float *)sc;
        float *p11 = diag_w + diag_elems;
        float *wbuf = p11 + p11_elems;
        float *diag_sc = wbuf + wbuf_elems;
        if (uplo == BM_LAPACK_LOWER) {
            for (size_t i = 0u; i < jb; i++) {
                memcpy(diag_w + i * ldd, a_sub + i * lda,
                       (i + 1u) * sizeof(float));
            }
        } else {
            for (size_t i = 0u; i < jb; i++) {
                memcpy(diag_w + i * ldd + i, a_sub + i * lda + i,
                       (jb - i) * sizeof(float));
            }
        }
        st = potrf_rec_f32(uplo, jb, diag_w, ldd, global_off, &loc, 1u, diag_sc,
                           diag_sc_elems * sizeof(float));
        if (st == BM_OK) {
            const size_t done_d =
                (loc != 0) ? (size_t)(loc - 1) - global_off : jb;
            if (uplo == BM_LAPACK_LOWER) {
                for (size_t i = 0u; i < jb; i++) {
                    const size_t jlim = i + 1u < done_d ? i + 1u : done_d;
                    if (jlim > 0u) {
                        memcpy(a_sub + i * lda, diag_w + i * ldd,
                               jlim * sizeof(float));
                    }
                }
            } else {
                for (size_t i = 0u; i < done_d; i++) {
                    memcpy(a_sub + i * lda + i, diag_w + i * ldd + i,
                           (jb - i) * sizeof(float));
                }
            }
            if (loc != 0) {
                a_sub[done_d * lda + done_d] = diag_w[done_d * ldd + done_d];
            } else if (rem > jb) {
                const size_t tail = rem - jb;
                float *a_panel = (uplo == BM_LAPACK_LOWER)
                                     ? (a_sub + jb * lda)
                                     : (a_sub + jb);
                potrf_panel_fused_f32(uplo, tail, jb, diag_w, ldd, a_panel, lda,
                                      p11, NULL, wbuf, wbuf_stride, max_p, 0u);
            }
        }
    } else {
        st = potrf_rec_f32(uplo, jb, a_sub, lda, global_off, &loc, 1u, sc,
                           sc_bytes);
        if (st == BM_OK && loc == 0 && rem > jb) {
            const size_t tail = rem - jb;
            if (uplo == BM_LAPACK_LOWER) {
                st = trsm_rec_f32(BM_LAPACK_RIGHT, BM_LAPACK_LOWER,
                                  BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, tail, jb,
                                  a_sub, lda, a_sub + jb * lda, lda, 0u, sc,
                                  sc_bytes);
            } else {
                st = trsm_rec_f32(BM_LAPACK_LEFT, BM_LAPACK_UPPER,
                                  BM_LAPACK_TRANS, BM_LAPACK_NON_UNIT, jb, tail,
                                  a_sub, lda, a_sub + jb, lda, 0u, sc,
                                  sc_bytes);
            }
        }
    }
    scratch_release(sc, sc_bytes);
    if (info != NULL) {
        *info = loc;
    }
    return st;
}

// Factors one LU panel rows x jb at global offset k into a_sub (stride lda),
// writing global 0-based pivot indices into ipiv[k .. k + jb - 1] and updating
// *info with the first 1-based zero pivot.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_lapack_panel_sgetrf(size_t rows, size_t jb, float *a_sub, size_t lda,
                           size_t global_k, int32_t *ipiv, int32_t *info)
{
    const size_t ldw = round_up_sz(rows, 16u) + 16u;
    const size_t p_bytes = round_up_sz(jb * ldw * sizeof(float), 128u);
    const size_t need = p_bytes + (4u << 20);
    size_t sc_bytes = 0u;
    void *sc = scratch_acquire(need, &sc_bytes);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    int32_t *ipiv_loc = (int32_t *)malloc(jb * sizeof(int32_t));
    if (ipiv_loc == NULL) {
        scratch_release(sc, sc_bytes);
        return BM_ERR_MEMORY;
    }
    float *wcol = (float *)sc;
    void *gsc = (uint8_t *)sc + p_bytes;
    const size_t gsc_bytes = sc_bytes > p_bytes ? sc_bytes - p_bytes : 0u;

    panel_xpose_f32(a_sub, lda, wcol, ldw, rows, jb, 1, 0u);
    bm_status st = getf2_col_f32(wcol, ldw, rows, 0u, jb, global_k, ipiv_loc,
                                 info, 0u, gsc, gsc_bytes);
    if (st == BM_OK) {
        panel_xpose_f32(a_sub, lda, wcol, ldw, rows, jb, 0, 0u);
        for (size_t i = 0u; i < jb; i++) {
            ipiv[global_k + i] = (int32_t)(global_k + (size_t)ipiv_loc[i]);
        }
    }
    free(ipiv_loc);
    scratch_release(sc, sc_bytes);
    return st;
}
