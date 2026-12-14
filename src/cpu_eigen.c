// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/eigen.h>
#include <baremetal/qr.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// SME2 tile geometry:
//   FP64: 8 ZA64 tiles (8x8 each) in a 2x4 grid -> MR64 = 16, NR64 = 32
//   FP32: 4 ZA32 tiles (16x16 each) in a 2x2 grid -> MR32 = 32, NR32 = 32
#define EIG_T64 8u
#define EIG_MR64 16u
#define EIG_NR64 32u

#define EIG_T32 16u
#define EIG_MR32 32u
#define EIG_NR32 32u

#define EIG_KC64_MAX 1024u
#define EIG_KC32_MAX 1024u
#define EIG_NC64_STRIP 256u
#define EIG_NC32_STRIP 256u
#define EIG_SCRATCH_MAX_BYTES (256u << 20)

// Optional external FP32 GEMM callback used by GPU/HETERO D&C tree merges.
typedef bm_status (*bm_eigen_gemm_f32_cb)(void *ctx, uint32_t m, uint32_t n,
                                          uint32_t k, const float *a,
                                          uint32_t lda, const float *b,
                                          uint32_t ldb, float *c, uint32_t ldc);

// ---------------------------------------------------------------------------
// Core Count, Thread Selection, Alignment & Overflow Guards
// ---------------------------------------------------------------------------

static uint32_t eig_perf_cores(void)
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

static uint32_t eig_clamp_threads(uint32_t req, uint32_t max_use)
{
    uint32_t pcores = eig_perf_cores();
    uint32_t cap = max_use < pcores ? max_use : pcores;
    if (cap < 1u) {
        cap = 1u;
    }
    if (req == 0u || req > cap) {
        return cap;
    }
    return req;
}

static uint32_t eig_sme_threads(uint32_t req)
{
    uint32_t pcores = eig_perf_cores();
    uint32_t span = pcores >= 4u ? (pcores / 2u + 1u) : pcores;
    return eig_clamp_threads(req, span);
}

static inline size_t align_up_sz(size_t x, size_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static int eig_check_mat_overflow(size_t rows, size_t cols, size_t ld,
                                  size_t elem)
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

static void *eig_alloc(size_t bytes)
{
    if (bytes == 0u) {
        bytes = 128u;
    }
    size_t cap = align_up_sz(bytes, 128u);
    void *ptr = NULL;
    if (posix_memalign(&ptr, 128u, cap) != 0) {
        return NULL;
    }
    return ptr;
}

static void *eig_calloc(size_t count, size_t elem)
{
    if (count > 0u && elem > SIZE_MAX / count) {
        return NULL;
    }
    size_t bytes = count * elem;
    void *ptr = eig_alloc(bytes);
    if (ptr != NULL && bytes > 0u) {
        memset(ptr, 0, bytes);
    }
    return ptr;
}

static inline size_t pad_stride_f64(size_t n)
{
    size_t s = align_up_sz(n, 16u);
    if ((s & 255u) == 0u) {
        s += 8u;
    }
    return s;
}

static inline size_t pad_stride_f32(size_t n)
{
    size_t s = align_up_sz(n, 32u);
    if ((s & 511u) == 0u) {
        s += 16u;
    }
    return s;
}

typedef struct {
    void *ptr;
    size_t bytes;
} eig_scratch_slot;

static pthread_mutex_t g_eig_scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static eig_scratch_slot g_eig_scratch[4];

static void *eig_scratch_acquire(size_t need_bytes, size_t *out_bytes)
{
    if (need_bytes == 0u) {
        *out_bytes = 0u;
        return NULL;
    }
    if (need_bytes > SIZE_MAX - 4096u) {
        return NULL;
    }
    const size_t cap = (need_bytes + 4095u) & ~(size_t)4095u;
    void *ptr = NULL;
    size_t got = 0u;
    if (pthread_mutex_trylock(&g_eig_scratch_mu) == 0) {
        int pick = -1;
        for (int i = 0; i < 4; i++) {
            if (g_eig_scratch[i].ptr != NULL && g_eig_scratch[i].bytes >= cap) {
                if (pick < 0 ||
                    g_eig_scratch[i].bytes < g_eig_scratch[pick].bytes) {
                    pick = i;
                }
            }
        }
        if (pick < 0 && cap <= EIG_SCRATCH_MAX_BYTES) {
            for (int i = 0; i < 4; i++) {
                if (g_eig_scratch[i].ptr != NULL &&
                    (pick < 0 ||
                     g_eig_scratch[i].bytes < g_eig_scratch[pick].bytes)) {
                    pick = i;
                }
            }
        }
        if (pick >= 0) {
            ptr = g_eig_scratch[pick].ptr;
            got = g_eig_scratch[pick].bytes;
            g_eig_scratch[pick].ptr = NULL;
            g_eig_scratch[pick].bytes = 0u;
        }
        pthread_mutex_unlock(&g_eig_scratch_mu);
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

static void eig_scratch_release(void *ptr, size_t bytes)
{
    if (ptr == NULL) {
        return;
    }
    void *evict = ptr;
    if (bytes <= EIG_SCRATCH_MAX_BYTES &&
        pthread_mutex_trylock(&g_eig_scratch_mu) == 0) {
        int slot = -1;
        for (int i = 0; i < 4; i++) {
            if (g_eig_scratch[i].ptr == NULL) {
                slot = i;
                break;
            }
        }
        if (slot >= 0) {
            g_eig_scratch[slot].ptr = ptr;
            g_eig_scratch[slot].bytes = bytes;
            evict = NULL;
        } else {
            int sm = 0;
            for (int i = 1; i < 4; i++) {
                if (g_eig_scratch[i].bytes < g_eig_scratch[sm].bytes) {
                    sm = i;
                }
            }
            if (bytes > g_eig_scratch[sm].bytes) {
                evict = g_eig_scratch[sm].ptr;
                g_eig_scratch[sm].ptr = ptr;
                g_eig_scratch[sm].bytes = bytes;
            }
        }
        pthread_mutex_unlock(&g_eig_scratch_mu);
    }
    free(evict);
}

__attribute__((destructor)) static void eig_scratch_fini(void)
{
    pthread_mutex_lock(&g_eig_scratch_mu);
    for (int i = 0; i < 4; i++) {
        free(g_eig_scratch[i].ptr);
        g_eig_scratch[i].ptr = NULL;
        g_eig_scratch[i].bytes = 0u;
    }
    pthread_mutex_unlock(&g_eig_scratch_mu);
}

static inline void eig_spin_pause(uint32_t iter)
{
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    (void)iter;
    sched_yield();
    return;
#endif
#endif
    if (iter < 65536u) {
        __asm__ volatile("yield");
    } else {
        sched_yield();
    }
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

static void pack_copy_f64(const double *src, size_t ld, size_t kc, size_t width,
                          size_t wpad, double *dst)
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

static void pack_trans_f64(const double *src, size_t ld, size_t rows, size_t kc,
                           size_t wpad, double *dst)
{
    size_t g = 0u;
    for (; g + 2u <= rows; g += 2u) {
        const double *sr0 = src + g * ld;
        const double *sr1 = src + (g + 1u) * ld;
        size_t q = 0u;
        for (; q + 8u <= kc; q += 8u) {
            if (q + 32u < kc) {
                __builtin_prefetch(sr0 + q + 24u);
                __builtin_prefetch(sr1 + q + 24u);
            }
            double *d = dst + q * wpad;
            trn2x2_f64(vld1q_f64(sr0 + q + 0u), vld1q_f64(sr1 + q + 0u),
                       d + 0u * wpad, wpad, g);
            trn2x2_f64(vld1q_f64(sr0 + q + 2u), vld1q_f64(sr1 + q + 2u),
                       d + 2u * wpad, wpad, g);
            trn2x2_f64(vld1q_f64(sr0 + q + 4u), vld1q_f64(sr1 + q + 4u),
                       d + 4u * wpad, wpad, g);
            trn2x2_f64(vld1q_f64(sr0 + q + 6u), vld1q_f64(sr1 + q + 6u),
                       d + 6u * wpad, wpad, g);
        }
        for (; q + 2u <= kc; q += 2u) {
            trn2x2_f64(vld1q_f64(sr0 + q), vld1q_f64(sr1 + q), dst + q * wpad,
                       wpad, g);
        }
        for (; q < kc; q++) {
            dst[q * wpad + g] = sr0[q];
            dst[q * wpad + g + 1u] = sr1[q];
        }
    }
    if (g < rows) {
        const double *sr0 = src + g * ld;
        for (size_t q = 0u; q < kc; q++) {
            dst[q * wpad + g] = sr0[q];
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

static void pack_copy_f32(const float *src, size_t ld, size_t kc, size_t width,
                          float *dst)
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

static void pack_trans_f32(const float *src, size_t ld, size_t rows, size_t kc,
                           float *dst)
{
    size_t g = 0u;
    for (; g + 4u <= rows; g += 4u) {
        const float *sr0 = src + (g + 0u) * ld;
        const float *sr1 = src + (g + 1u) * ld;
        const float *sr2 = src + (g + 2u) * ld;
        const float *sr3 = src + (g + 3u) * ld;
        size_t q = 0u;
        for (; q + 16u <= kc; q += 16u) {
            if (q + 64u < kc) {
                __builtin_prefetch(sr0 + q + 48u);
                __builtin_prefetch(sr1 + q + 48u);
                __builtin_prefetch(sr2 + q + 48u);
                __builtin_prefetch(sr3 + q + 48u);
            }
            trn4x4_f32(vld1q_f32(sr0 + q + 0u), vld1q_f32(sr1 + q + 0u),
                       vld1q_f32(sr2 + q + 0u), vld1q_f32(sr3 + q + 0u),
                       dst + (q + 0u) * 32u, g);
            trn4x4_f32(vld1q_f32(sr0 + q + 4u), vld1q_f32(sr1 + q + 4u),
                       vld1q_f32(sr2 + q + 4u), vld1q_f32(sr3 + q + 4u),
                       dst + (q + 4u) * 32u, g);
            trn4x4_f32(vld1q_f32(sr0 + q + 8u), vld1q_f32(sr1 + q + 8u),
                       vld1q_f32(sr2 + q + 8u), vld1q_f32(sr3 + q + 8u),
                       dst + (q + 8u) * 32u, g);
            trn4x4_f32(vld1q_f32(sr0 + q + 12u), vld1q_f32(sr1 + q + 12u),
                       vld1q_f32(sr2 + q + 12u), vld1q_f32(sr3 + q + 12u),
                       dst + (q + 12u) * 32u, g);
        }
        for (; q + 4u <= kc; q += 4u) {
            trn4x4_f32(vld1q_f32(sr0 + q), vld1q_f32(sr1 + q),
                       vld1q_f32(sr2 + q), vld1q_f32(sr3 + q),
                       dst + q * 32u, g);
        }
        for (; q < kc; q++) {
            float *d = dst + q * 32u;
            d[g + 0u] = sr0[q];
            d[g + 1u] = sr1[q];
            d[g + 2u] = sr2[q];
            d[g + 3u] = sr3[q];
        }
    }
    for (; g < rows; g++) {
        const float *sr = src + g * ld;
        for (size_t q = 0u; q < kc; q++) {
            dst[q * 32u + g] = sr[q];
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
// SME2 FP64 Micro-Kernels (2x4 ZA64 = 16x32)
// ---------------------------------------------------------------------------

#define EIG64_ADD_STEP(a0, a1, bm)                                             \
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

#define EIG64_SUB_STEP(a0, a1, bm)                                             \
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
eig_rect_f64_inner(const double *ap, const double *bp, double *c, size_t ldc,
                   uint32_t rows, size_t cols, size_t kc, int mode, int pf_next)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svbool_t c0 = svwhilelt_b64_u64(0u, cols);
    const svbool_t c1 = svwhilelt_b64_u64(EIG_T64, cols);
    const svbool_t c2 = svwhilelt_b64_u64(2u * EIG_T64, cols);
    const svbool_t c3 = svwhilelt_b64_u64(3u * EIG_T64, cols);
    const size_t o1 = cols > EIG_T64 ? EIG_T64 : 0u;
    const size_t o2 = cols > 2u * EIG_T64 ? 2u * EIG_T64 : 0u;
    const size_t o3 = cols > 3u * EIG_T64 ? 3u * EIG_T64 : 0u;
    const uint32_t top = rows < EIG_T64 ? rows : EIG_T64;

    if (mode == 0) {
        svzero_za();
    } else {
        if (rows < EIG_MR64) {
            svzero_za();
        }
        const double *rp = c;
        for (uint32_t r = 0u; r < top; r++) {
            svld1_hor_za64(0, r, c0, rp);
            svld1_hor_za64(1, r, c1, rp + o1);
            svld1_hor_za64(2, r, c2, rp + o2);
            svld1_hor_za64(3, r, c3, rp + o3);
            if (pf_next) {
                __builtin_prefetch(rp + EIG_NR64, 1, 3);
                __builtin_prefetch(rp + EIG_NR64 + 16u, 1, 3);
            }
            rp += ldc;
        }
        for (uint32_t r = 0u; r + EIG_T64 < rows; r++) {
            svld1_hor_za64(4, r, c0, rp);
            svld1_hor_za64(5, r, c1, rp + o1);
            svld1_hor_za64(6, r, c2, rp + o2);
            svld1_hor_za64(7, r, c3, rp + o3);
            if (pf_next) {
                __builtin_prefetch(rp + EIG_NR64, 1, 3);
                __builtin_prefetch(rp + EIG_NR64 + 16u, 1, 3);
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
            svfloat64x4_t zm01 = svld1_f64_x4(full, bp + EIG_NR64);
            for (; p + 6u <= kc; p += 4u) {
                const svfloat64x4_t zn1 =
                    svld1_f64_x4(full, ap + (p + 2u) * EIG_MR64);
                const svfloat64x4_t zm10 =
                    svld1_f64_x4(full, bp + (p + 2u) * EIG_NR64);
                EIG64_SUB_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
                const svfloat64x4_t zm11 =
                    svld1_f64_x4(full, bp + (p + 3u) * EIG_NR64);
                EIG64_SUB_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
                zn0 = svld1_f64_x4(full, ap + (p + 4u) * EIG_MR64);
                zm00 = svld1_f64_x4(full, bp + (p + 4u) * EIG_NR64);
                EIG64_SUB_STEP(svget4(zn1, 0), svget4(zn1, 1), zm10);
                zm01 = svld1_f64_x4(full, bp + (p + 5u) * EIG_NR64);
                EIG64_SUB_STEP(svget4(zn1, 2), svget4(zn1, 3), zm11);
            }
            EIG64_SUB_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
            EIG64_SUB_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
            p += 2u;
        }
        for (; p < kc; p++) {
            const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * EIG_MR64);
            const svfloat64x4_t zm = svld1_f64_x4(full, bp + p * EIG_NR64);
            EIG64_SUB_STEP(svget2(zn, 0), svget2(zn, 1), zm);
        }
    } else {
        if (kc >= 4u) {
            svfloat64x4_t zn0 = svld1_f64_x4(full, ap);
            svfloat64x4_t zm00 = svld1_f64_x4(full, bp);
            svfloat64x4_t zm01 = svld1_f64_x4(full, bp + EIG_NR64);
            for (; p + 6u <= kc; p += 4u) {
                const svfloat64x4_t zn1 =
                    svld1_f64_x4(full, ap + (p + 2u) * EIG_MR64);
                const svfloat64x4_t zm10 =
                    svld1_f64_x4(full, bp + (p + 2u) * EIG_NR64);
                EIG64_ADD_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
                const svfloat64x4_t zm11 =
                    svld1_f64_x4(full, bp + (p + 3u) * EIG_NR64);
                EIG64_ADD_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
                zn0 = svld1_f64_x4(full, ap + (p + 4u) * EIG_MR64);
                zm00 = svld1_f64_x4(full, bp + (p + 4u) * EIG_NR64);
                EIG64_ADD_STEP(svget4(zn1, 0), svget4(zn1, 1), zm10);
                zm01 = svld1_f64_x4(full, bp + (p + 5u) * EIG_NR64);
                EIG64_ADD_STEP(svget4(zn1, 2), svget4(zn1, 3), zm11);
            }
            EIG64_ADD_STEP(svget4(zn0, 0), svget4(zn0, 1), zm00);
            EIG64_ADD_STEP(svget4(zn0, 2), svget4(zn0, 3), zm01);
            p += 2u;
        }
        for (; p < kc; p++) {
            const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * EIG_MR64);
            const svfloat64x4_t zm = svld1_f64_x4(full, bp + p * EIG_NR64);
            EIG64_ADD_STEP(svget2(zn, 0), svget2(zn, 1), zm);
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
    for (uint32_t r = 0u; r + EIG_T64 < rows; r++) {
        svst1_hor_za64(4, r, c0, wp);
        svst1_hor_za64(5, r, c1, wp + o1);
        svst1_hor_za64(6, r, c2, wp + o2);
        svst1_hor_za64(7, r, c3, wp + o3);
        wp += ldc;
    }
}

static inline __attribute__((always_inline)) void
eig_syr2k_diag_f64_inner(const double *ap, const double *bp, double *c,
                         size_t ldc, uint32_t rows, size_t cols, size_t kc,
                         size_t gi0, size_t gj0)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const size_t o1 = cols > EIG_T64 ? EIG_T64 : 0u;
    const size_t o2 = cols > 2u * EIG_T64 ? 2u * EIG_T64 : 0u;
    const size_t o3 = cols > 3u * EIG_T64 ? 3u * EIG_T64 : 0u;
    svzero_za();

    const double *rp = c;
    for (uint32_t r = 0u; r < rows; r++) {
        const size_t gi = gi0 + r;
        const size_t lim =
            gi >= gj0 ? ((gi - gj0 + 1u) < cols ? (gi - gj0 + 1u) : cols) : 0u;
        const svbool_t p0 = svwhilelt_b64_u64(0u, lim);
        const svbool_t p1 = svwhilelt_b64_u64(EIG_T64, lim);
        const svbool_t p2 = svwhilelt_b64_u64(2u * EIG_T64, lim);
        const svbool_t p3 = svwhilelt_b64_u64(3u * EIG_T64, lim);
        if (r < EIG_T64) {
            svld1_hor_za64(0, r, p0, rp);
            svld1_hor_za64(1, r, p1, rp + o1);
            svld1_hor_za64(2, r, p2, rp + o2);
            svld1_hor_za64(3, r, p3, rp + o3);
        } else {
            const uint32_t rb = r - EIG_T64;
            svld1_hor_za64(4, rb, p0, rp);
            svld1_hor_za64(5, rb, p1, rp + o1);
            svld1_hor_za64(6, rb, p2, rp + o2);
            svld1_hor_za64(7, rb, p3, rp + o3);
        }
        rp += ldc;
    }

    const svcount_t full = svptrue_c64();
    for (size_t p = 0u; p < kc; p++) {
        const svfloat64x2_t zn = svld1_f64_x2(full, ap + p * EIG_MR64);
        const svfloat64x4_t zm = svld1_f64_x4(full, bp + p * EIG_NR64);
        EIG64_SUB_STEP(svget2(zn, 0), svget2(zn, 1), zm);
    }

    double *wp = c;
    for (uint32_t r = 0u; r < rows; r++) {
        const size_t gi = gi0 + r;
        const size_t lim =
            gi >= gj0 ? ((gi - gj0 + 1u) < cols ? (gi - gj0 + 1u) : cols) : 0u;
        const svbool_t p0 = svwhilelt_b64_u64(0u, lim);
        const svbool_t p1 = svwhilelt_b64_u64(EIG_T64, lim);
        const svbool_t p2 = svwhilelt_b64_u64(2u * EIG_T64, lim);
        const svbool_t p3 = svwhilelt_b64_u64(3u * EIG_T64, lim);
        if (r < EIG_T64) {
            svst1_hor_za64(0, r, p0, wp);
            svst1_hor_za64(1, r, p1, wp + o1);
            svst1_hor_za64(2, r, p2, wp + o2);
            svst1_hor_za64(3, r, p3, wp + o3);
        } else {
            const uint32_t rb = r - EIG_T64;
            svst1_hor_za64(4, rb, p0, wp);
            svst1_hor_za64(5, rb, p1, wp + o1);
            svst1_hor_za64(6, rb, p2, wp + o2);
            svst1_hor_za64(7, rb, p3, wp + o3);
        }
        wp += ldc;
    }
}

__arm_locally_streaming __arm_new("za") static void
eig_gemm_dyn_f64(const double *ap_base, const double *bp_base, double *c_base,
                 size_t ldc, size_t m, size_t nc, size_t kc, size_t strip_cols,
                 size_t row_chunk, size_t n_rchunks, size_t total_tasks,
                 int mode, _Atomic size_t *next_task)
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
        const size_t r0 = rc * row_chunk * EIG_MR64;
        size_t r1 = r0 + row_chunk * EIG_MR64;
        if (r1 > m) {
            r1 = m;
        }
        const double *bp_strip = bp_base + j0 * kc;
        for (size_t i = r0; i < r1; i += EIG_MR64) {
            const uint32_t rows =
                (uint32_t)(r1 - i < EIG_MR64 ? r1 - i : EIG_MR64);
            const double *ap = ap_base + (i / EIG_MR64) * kc * EIG_MR64;
            double *cr = c_base + i * ldc + j0;
            for (size_t j = 0u; j < sc; j += EIG_NR64) {
                eig_rect_f64_inner(ap, bp_strip + j * kc, cr + j, ldc, rows,
                                   sc - j, kc, mode, j + EIG_NR64 < sc);
            }
        }
    }
}

__arm_locally_streaming __arm_new("za") static void
eig_gemm_local_f64(const double *ap_base, const double *bp_base, double *c_base,
                   size_t ldc, size_t m, size_t nc, size_t kc, int mode)
{
    for (size_t i = 0u; i < m; i += EIG_MR64) {
        const uint32_t rows = (uint32_t)(m - i < EIG_MR64 ? m - i : EIG_MR64);
        const double *ap = ap_base + (i / EIG_MR64) * kc * EIG_MR64;
        double *cr = c_base + i * ldc;
        for (size_t j = 0u; j < nc; j += EIG_NR64) {
            eig_rect_f64_inner(ap, bp_base + j * kc, cr + j, ldc, rows, nc - j,
                               kc, mode, j + EIG_NR64 < nc);
        }
    }
}

__arm_locally_streaming __arm_new("za") static void
eig_syr2k_dyn_f64(const double *ap_base, const double *bp_base, double *c_base,
                  size_t ldc, size_t r_start, size_t r_end, size_t kc,
                  _Atomic size_t *next_blk)
{
    const size_t n_blks = (r_end - r_start + EIG_NR64 - 1u) / EIG_NR64;
    for (;;) {
        const size_t bk =
            atomic_fetch_add_explicit(next_blk, 1u, memory_order_relaxed);
        if (bk >= n_blks) {
            break;
        }
        // Claim from bottom (largest row width) first for optimal load balance.
        const size_t bi = n_blks - 1u - bk;
        const size_t i0 = r_start + bi * EIG_NR64;
        const size_t i_lim = i0 + EIG_NR64 < r_end ? i0 + EIG_NR64 : r_end;
        for (size_t i = i0; i < i_lim; i += EIG_MR64) {
            const uint32_t rows =
                (uint32_t)(i_lim - i < EIG_MR64 ? i_lim - i : EIG_MR64);
            const double *ap =
                ap_base + ((i - r_start) / EIG_MR64) * kc * EIG_MR64;
            double *cr = c_base + i * ldc;
            const size_t j_lim = i + rows;
            for (size_t j = 0u; j < j_lim; j += EIG_NR64) {
                const size_t cols = j_lim - j < EIG_NR64 ? j_lim - j : EIG_NR64;
                const double *bp = bp_base + (j / EIG_NR64) * kc * EIG_NR64;
                if (j + cols - 1u <= i) {
                    eig_rect_f64_inner(ap, bp, cr + j, ldc, rows, cols, kc, 2,
                                       j + EIG_NR64 < j_lim);
                } else {
                    eig_syr2k_diag_f64_inner(ap, bp, cr + j, ldc, rows, cols,
                                             kc, i, j);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SME2 FP32 Micro-Kernels (2x2 ZA32 = 32x32)
// ---------------------------------------------------------------------------

#define EIG32_ADD_STEP(a0, a1, b0, b1)                                         \
    do {                                                                       \
        svmopa_za32_f32_m(0, all, all, a0, b0);                                \
        svmopa_za32_f32_m(1, all, all, a0, b1);                                \
        svmopa_za32_f32_m(2, all, all, a1, b0);                                \
        svmopa_za32_f32_m(3, all, all, a1, b1);                                \
    } while (0)

#define EIG32_ADD_PAIR(zn, zm)                                                 \
    do {                                                                       \
        EIG32_ADD_STEP(svget4(zn, 0), svget4(zn, 1), svget4(zm, 0),            \
                       svget4(zm, 1));                                         \
        EIG32_ADD_STEP(svget4(zn, 2), svget4(zn, 3), svget4(zm, 2),            \
                       svget4(zm, 3));                                         \
    } while (0)

#define EIG32_SUB_STEP(a0, a1, b0, b1)                                         \
    do {                                                                       \
        svmops_za32_f32_m(0, all, all, a0, b0);                                \
        svmops_za32_f32_m(1, all, all, a0, b1);                                \
        svmops_za32_f32_m(2, all, all, a1, b0);                                \
        svmops_za32_f32_m(3, all, all, a1, b1);                                \
    } while (0)

#define EIG32_SUB_PAIR(zn, zm)                                                 \
    do {                                                                       \
        EIG32_SUB_STEP(svget4(zn, 0), svget4(zn, 1), svget4(zm, 0),            \
                       svget4(zm, 1));                                         \
        EIG32_SUB_STEP(svget4(zn, 2), svget4(zn, 3), svget4(zm, 2),            \
                       svget4(zm, 3));                                         \
    } while (0)

static inline __attribute__((always_inline)) void
eig_sq_f32_inner(const float *ap, const float *bp, float *c, size_t ldc,
                 uint32_t rows, size_t cols, size_t kc, int mode, int pf_next)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svbool_t left = svwhilelt_b32_u64(0u, cols);
    const svbool_t right = svwhilelt_b32_u64(EIG_T32, cols);
    const size_t o1 = cols > EIG_T32 ? EIG_T32 : 0u;
    const uint32_t top = rows < EIG_T32 ? rows : EIG_T32;

    if (mode == 0) {
        svzero_za();
    } else {
        if (rows < EIG_MR32) {
            svzero_za();
        }
        const float *rp = c;
        for (uint32_t r = 0u; r < top; r++) {
            svld1_hor_za32(0, r, left, rp);
            svld1_hor_za32(1, r, right, rp + o1);
            if (pf_next) {
                __builtin_prefetch(rp + EIG_NR32, 1, 3);
            }
            rp += ldc;
        }
        for (uint32_t r = 0u; r + EIG_T32 < rows; r++) {
            svld1_hor_za32(2, r, left, rp);
            svld1_hor_za32(3, r, right, rp + o1);
            if (pf_next) {
                __builtin_prefetch(rp + EIG_NR32, 1, 3);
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
                    svld1_f32_x4(full, ap + (p + 2u) * EIG_MR32);
                const svfloat32x4_t zm1 =
                    svld1_f32_x4(full, bp + (p + 2u) * EIG_NR32);
                EIG32_SUB_PAIR(zn0, zm0);
                zn0 = svld1_f32_x4(full, ap + (p + 4u) * EIG_MR32);
                zm0 = svld1_f32_x4(full, bp + (p + 4u) * EIG_NR32);
                EIG32_SUB_PAIR(zn1, zm1);
            }
            EIG32_SUB_PAIR(zn0, zm0);
            p += 2u;
        }
        for (; p < kc; p++) {
            const svfloat32x2_t zn = svld1_f32_x2(full, ap + p * EIG_MR32);
            const svfloat32x2_t zm = svld1_f32_x2(full, bp + p * EIG_NR32);
            EIG32_SUB_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
                           svget2(zm, 1));
        }
    } else {
        if (kc >= 4u) {
            svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
            svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
            for (; p + 6u <= kc; p += 4u) {
                const svfloat32x4_t zn1 =
                    svld1_f32_x4(full, ap + (p + 2u) * EIG_MR32);
                const svfloat32x4_t zm1 =
                    svld1_f32_x4(full, bp + (p + 2u) * EIG_NR32);
                EIG32_ADD_PAIR(zn0, zm0);
                zn0 = svld1_f32_x4(full, ap + (p + 4u) * EIG_MR32);
                zm0 = svld1_f32_x4(full, bp + (p + 4u) * EIG_NR32);
                EIG32_ADD_PAIR(zn1, zm1);
            }
            EIG32_ADD_PAIR(zn0, zm0);
            p += 2u;
        }
        for (; p < kc; p++) {
            const svfloat32x2_t zn = svld1_f32_x2(full, ap + p * EIG_MR32);
            const svfloat32x2_t zm = svld1_f32_x2(full, bp + p * EIG_NR32);
            EIG32_ADD_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
                           svget2(zm, 1));
        }
    }

    float *wp = c;
    for (uint32_t r = 0u; r < top; r++) {
        svst1_hor_za32(0, r, left, wp);
        svst1_hor_za32(1, r, right, wp + o1);
        wp += ldc;
    }
    for (uint32_t r = 0u; r + EIG_T32 < rows; r++) {
        svst1_hor_za32(2, r, left, wp);
        svst1_hor_za32(3, r, right, wp + o1);
        wp += ldc;
    }
}

static inline __attribute__((always_inline)) void
eig_syr2k_diag_f32_inner(const float *ap, const float *bp, float *c, size_t ldc,
                         uint32_t rows, size_t cols, size_t kc, size_t gi0,
                         size_t gj0) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const size_t o1 = cols > EIG_T32 ? EIG_T32 : 0u;
    svzero_za();

    const float *rp = c;
    for (uint32_t r = 0u; r < rows; r++) {
        const size_t gi = gi0 + r;
        const size_t lim =
            gi >= gj0 ? ((gi - gj0 + 1u) < cols ? (gi - gj0 + 1u) : cols) : 0u;
        const svbool_t p0 = svwhilelt_b32_u64(0u, lim);
        const svbool_t p1 = svwhilelt_b32_u64(EIG_T32, lim);
        if (r < EIG_T32) {
            svld1_hor_za32(0, r, p0, rp);
            svld1_hor_za32(1, r, p1, rp + o1);
        } else {
            svld1_hor_za32(2, r - EIG_T32, p0, rp);
            svld1_hor_za32(3, r - EIG_T32, p1, rp + o1);
        }
        rp += ldc;
    }

    const svcount_t full = svptrue_c32();
    for (size_t p = 0u; p < kc; p++) {
        const svfloat32x2_t zn = svld1_f32_x2(full, ap + p * EIG_MR32);
        const svfloat32x2_t zm = svld1_f32_x2(full, bp + p * EIG_NR32);
        EIG32_SUB_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
                       svget2(zm, 1));
    }

    float *wp = c;
    for (uint32_t r = 0u; r < rows; r++) {
        const size_t gi = gi0 + r;
        const size_t lim =
            gi >= gj0 ? ((gi - gj0 + 1u) < cols ? (gi - gj0 + 1u) : cols) : 0u;
        const svbool_t p0 = svwhilelt_b32_u64(0u, lim);
        const svbool_t p1 = svwhilelt_b32_u64(EIG_T32, lim);
        if (r < EIG_T32) {
            svst1_hor_za32(0, r, p0, wp);
            svst1_hor_za32(1, r, p1, wp + o1);
        } else {
            svst1_hor_za32(2, r - EIG_T32, p0, wp);
            svst1_hor_za32(3, r - EIG_T32, p1, wp + o1);
        }
        wp += ldc;
    }
}

__arm_locally_streaming __arm_new("za") static void
eig_gemm_dyn_f32(const float *ap_base, const float *bp_base, float *c_base,
                 size_t ldc, size_t m, size_t nc, size_t kc, size_t strip_cols,
                 size_t row_chunk, size_t n_rchunks, size_t total_tasks,
                 int mode, _Atomic size_t *next_task)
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
        const size_t r0 = rc * row_chunk * EIG_MR32;
        size_t r1 = r0 + row_chunk * EIG_MR32;
        if (r1 > m) {
            r1 = m;
        }
        const float *bp_strip = bp_base + j0 * kc;
        for (size_t i = r0; i < r1; i += EIG_MR32) {
            const uint32_t rows =
                (uint32_t)(r1 - i < EIG_MR32 ? r1 - i : EIG_MR32);
            const float *ap = ap_base + (i / EIG_MR32) * kc * EIG_MR32;
            float *cr = c_base + i * ldc + j0;
            for (size_t j = 0u; j < sc; j += EIG_NR32) {
                eig_sq_f32_inner(ap, bp_strip + j * kc, cr + j, ldc, rows,
                                 sc - j, kc, mode, j + EIG_NR32 < sc);
            }
        }
    }
}

__arm_locally_streaming __arm_new("za") static void
eig_gemm_local_f32(const float *ap_base, const float *bp_base, float *c_base,
                   size_t ldc, size_t m, size_t nc, size_t kc, int mode)
{
    for (size_t i = 0u; i < m; i += EIG_MR32) {
        const uint32_t rows = (uint32_t)(m - i < EIG_MR32 ? m - i : EIG_MR32);
        const float *ap = ap_base + (i / EIG_MR32) * kc * EIG_MR32;
        float *cr = c_base + i * ldc;
        for (size_t j = 0u; j < nc; j += EIG_NR32) {
            eig_sq_f32_inner(ap, bp_base + j * kc, cr + j, ldc, rows, nc - j,
                             kc, mode, j + EIG_NR32 < nc);
        }
    }
}

__arm_locally_streaming __arm_new("za") static void
eig_syr2k_dyn_f32(const float *ap_base, const float *bp_base, float *c_base,
                  size_t ldc, size_t r_start, size_t r_end, size_t kc,
                  _Atomic size_t *next_blk)
{
    const size_t n_blks = (r_end - r_start + EIG_MR32 - 1u) / EIG_MR32;
    for (;;) {
        const size_t bk =
            atomic_fetch_add_explicit(next_blk, 1u, memory_order_relaxed);
        if (bk >= n_blks) {
            break;
        }
        const size_t bi = n_blks - 1u - bk;
        const size_t i = r_start + bi * EIG_MR32;
        const uint32_t rows =
            (uint32_t)(r_end - i < EIG_MR32 ? r_end - i : EIG_MR32);
        const float *ap = ap_base + bi * kc * EIG_MR32;
        float *cr = c_base + i * ldc;
        const size_t j_lim = i + rows;
        for (size_t j = 0u; j < j_lim; j += EIG_NR32) {
            const size_t cols = j_lim - j < EIG_NR32 ? j_lim - j : EIG_NR32;
            const float *bp = bp_base + (j / EIG_NR32) * kc * EIG_NR32;
            if (j + cols - 1u <= i) {
                eig_sq_f32_inner(ap, bp, cr + j, ldc, rows, cols, kc, 2,
                                 j + EIG_NR32 < j_lim);
            } else {
                eig_syr2k_diag_f32_inner(ap, bp, cr + j, ldc, rows, cols, kc, i,
                                         j);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Parallel Strided GEMM & Lower-Triangle SYR2K Dispatchers (FP64 & FP32)
// ---------------------------------------------------------------------------

typedef struct {
    const double *a;
    const double *b;
    double *c;
    double *ap;
    double *bp;
    size_t m, n, k, lda, ldb, ldc;
    size_t k0, kc;
    int ta, tb, mode;
    size_t strip_cols, row_chunk, n_rchunks, total_tasks;
    uint32_t nthreads;
    _Atomic size_t next_task;
} eig_gemm_ctx_f64;

static void eig_pack_ab_f64_part(void *vctx, uint32_t tid)
{
    eig_gemm_ctx_f64 *ctx = (eig_gemm_ctx_f64 *)vctx;
    const size_t na = (ctx->m + EIG_MR64 - 1u) / EIG_MR64;
    const size_t a0 = (na * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t a1 = (na * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t bi = a0; bi < a1; bi++) {
        const size_t i = bi * EIG_MR64;
        const size_t rows = ctx->m - i < EIG_MR64 ? ctx->m - i : EIG_MR64;
        double *dst = ctx->ap + bi * ctx->kc * EIG_MR64;
        if (ctx->ta == 0) {
            pack_trans_f64(ctx->a + i * ctx->lda + ctx->k0, ctx->lda, rows,
                           ctx->kc, EIG_MR64, dst);
        } else {
            pack_copy_f64(ctx->a + ctx->k0 * ctx->lda + i, ctx->lda, ctx->kc,
                          rows, EIG_MR64, dst);
        }
    }
    const size_t nb = (ctx->n + EIG_NR64 - 1u) / EIG_NR64;
    const size_t b0 = (nb * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t b1 = (nb * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t bj = b0; bj < b1; bj++) {
        const size_t j = bj * EIG_NR64;
        const size_t cols = ctx->n - j < EIG_NR64 ? ctx->n - j : EIG_NR64;
        double *dst = ctx->bp + bj * ctx->kc * EIG_NR64;
        if (ctx->tb == 0) {
            pack_copy_f64(ctx->b + ctx->k0 * ctx->ldb + j, ctx->ldb, ctx->kc,
                          cols, EIG_NR64, dst);
        } else {
            pack_trans_f64(ctx->b + j * ctx->ldb + ctx->k0, ctx->ldb, cols,
                           ctx->kc, EIG_NR64, dst);
        }
    }
}

static void eig_gemm_f64_part(void *vctx, uint32_t tid)
{
    (void)tid;
    eig_gemm_ctx_f64 *ctx = (eig_gemm_ctx_f64 *)vctx;
    eig_gemm_dyn_f64(ctx->ap, ctx->bp, ctx->c, ctx->ldc, ctx->m, ctx->n,
                     ctx->kc, ctx->strip_cols, ctx->row_chunk, ctx->n_rchunks,
                     ctx->total_tasks, ctx->mode, &ctx->next_task);
}

static void eig_gemm_scalar_f64(int ta, int tb, size_t m, size_t n, size_t k,
                                const double *a, size_t lda, const double *b,
                                size_t ldb, double *c, size_t ldc, int mode)
{
    if (mode == 0) {
        for (size_t i = 0u; i < m; i++) {
            memset(c + i * ldc, 0, n * sizeof(double));
        }
    }
    const double sgn = (mode == 2) ? -1.0 : 1.0;
    if (ta == 0 && tb == 0) {
        for (size_t i = 0u; i < m; i++) {
            double *cr = c + i * ldc;
            const double *ar = a + i * lda;
            for (size_t p = 0u; p < k; p++) {
                const double av = sgn * ar[p];
                const double *br = b + p * ldb;
                const float64x2_t va = vdupq_n_f64(av);
                size_t j = 0u;
                for (; j + 4u <= n; j += 4u) {
                    vst1q_f64(cr + j, vfmaq_f64(vld1q_f64(cr + j), va,
                                                vld1q_f64(br + j)));
                    vst1q_f64(cr + j + 2u,
                              vfmaq_f64(vld1q_f64(cr + j + 2u), va,
                                        vld1q_f64(br + j + 2u)));
                }
                for (; j < n; j++) {
                    cr[j] += av * br[j];
                }
            }
        }
    } else if (ta == 1 && tb == 0) {
        for (size_t p = 0u; p < k; p++) {
            const double *ar = a + p * lda;
            const double *br = b + p * ldb;
            for (size_t i = 0u; i < m; i++) {
                const double av = sgn * ar[i];
                double *cr = c + i * ldc;
                const float64x2_t va = vdupq_n_f64(av);
                size_t j = 0u;
                for (; j + 4u <= n; j += 4u) {
                    vst1q_f64(cr + j, vfmaq_f64(vld1q_f64(cr + j), va,
                                                vld1q_f64(br + j)));
                    vst1q_f64(cr + j + 2u,
                              vfmaq_f64(vld1q_f64(cr + j + 2u), va,
                                        vld1q_f64(br + j + 2u)));
                }
                for (; j < n; j++) {
                    cr[j] += av * br[j];
                }
            }
        }
    } else if (ta == 0 && tb == 1) {
        for (size_t i = 0u; i < m; i++) {
            const double *ar = a + i * lda;
            double *cr = c + i * ldc;
            for (size_t j = 0u; j < n; j++) {
                const double *br = b + j * ldb;
                float64x2_t acc0 = vdupq_n_f64(0.0);
                float64x2_t acc1 = vdupq_n_f64(0.0);
                size_t p = 0u;
                for (; p + 4u <= k; p += 4u) {
                    acc0 = vfmaq_f64(acc0, vld1q_f64(ar + p), vld1q_f64(br + p));
                    acc1 = vfmaq_f64(acc1, vld1q_f64(ar + p + 2u),
                                     vld1q_f64(br + p + 2u));
                }
                double sum = vaddvq_f64(vaddq_f64(acc0, acc1));
                for (; p < k; p++) {
                    sum += ar[p] * br[p];
                }
                cr[j] += sgn * sum;
            }
        }
    } else {
        for (size_t i = 0u; i < m; i++) {
            double *cr = c + i * ldc;
            for (size_t j = 0u; j < n; j++) {
                double sum = 0.0;
                const double *br = b + j * ldb;
                for (size_t p = 0u; p < k; p++) {
                    sum += a[p * lda + i] * br[p];
                }
                cr[j] += sgn * sum;
            }
        }
    }
}

static bm_status eig_gemm_f64(int ta, int tb, size_t m, size_t n, size_t k,
                              const double *a, size_t lda, const double *b,
                              size_t ldb, double *c, size_t ldc, int mode,
                              uint32_t threads)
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
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    if (!bm_sme_f64_present() || flops < 2.0e5 || m < 8u || n < 8u) {
        eig_gemm_scalar_f64(ta, tb, m, n, k, a, lda, b, ldb, c, ldc, mode);
        return BM_OK;
    }

    // Fast path for tightly packed NN overwrite large products.
    if (ta == 0 && tb == 0 && mode == 0 && lda == k && ldb == n && ldc == n &&
        flops >= 8.0e6) {
        return bm_sme_dgemm(m, n, k, a, b, c, threads);
    }

    const size_t kc_cap = k < EIG_KC64_MAX ? k : EIG_KC64_MAX;
    const size_t m_pad = align_up_sz(m, EIG_MR64);
    const size_t n_pad = align_up_sz(n, EIG_NR64);
    const size_t ap_elems = align_up_sz(m_pad * kc_cap, 16u);
    const size_t bp_elems = n_pad * kc_cap;
    size_t scr_bytes = 0u;
    double *scr = (double *)eig_scratch_acquire(
        (ap_elems + bp_elems) * sizeof(double), &scr_bytes);
    if (scr == NULL) {
        return BM_ERR_MEMORY;
    }
    double *ap = scr;
    double *bp = scr + ap_elems;

    const uint32_t pack_th =
        flops >= 1.5e6 ? eig_clamp_threads(threads, 10u) : 1u;
    const uint32_t comp_th =
        flops >= 2.0e6 ? eig_sme_threads(threads) : 1u;
    const size_t strip_cols = EIG_NC64_STRIP;
    const size_t n_strips = (n + strip_cols - 1u) / strip_cols;
    const size_t n_rblks = (m + EIG_MR64 - 1u) / EIG_MR64;
    size_t row_chunk = 4u;
    if (n_rblks <= 8u) {
        row_chunk = 1u;
    } else if (n_rblks <= 24u) {
        row_chunk = 2u;
    }
    const size_t n_rchunks = (n_rblks + row_chunk - 1u) / row_chunk;
    const size_t total_tasks = n_strips * n_rchunks;

    for (size_t k0 = 0u; k0 < k; k0 += kc_cap) {
        const size_t kc = k - k0 < kc_cap ? k - k0 : kc_cap;
        const int cur_mode = (k0 == 0u) ? mode : (mode == 2 ? 2 : 1);
        eig_gemm_ctx_f64 ctx = {
            .a = a,
            .b = b,
            .c = c,
            .ap = ap,
            .bp = bp,
            .m = m,
            .n = n,
            .k = k,
            .lda = lda,
            .ldb = ldb,
            .ldc = ldc,
            .k0 = k0,
            .kc = kc,
            .ta = ta,
            .tb = tb,
            .mode = cur_mode,
            .strip_cols = strip_cols,
            .row_chunk = row_chunk,
            .n_rchunks = n_rchunks,
            .total_tasks = total_tasks,
            .nthreads = pack_th,
        };
        atomic_init(&ctx.next_task, 0u);
        if (pack_th > 1u) {
            bm_sme_pool_run(eig_pack_ab_f64_part, &ctx, pack_th);
        } else {
            eig_pack_ab_f64_part(&ctx, 0u);
        }
        if (comp_th > 1u && total_tasks > 1u) {
            bm_sme_pool_run(eig_gemm_f64_part, &ctx, comp_th);
        } else {
            eig_gemm_f64_part(&ctx, 0u);
        }
    }

    eig_scratch_release(scr, scr_bytes);
    return BM_OK;
}

typedef struct {
    const float *a;
    const float *b;
    float *c;
    float *ap;
    float *bp;
    size_t m, n, k, lda, ldb, ldc;
    size_t k0, kc;
    int ta, tb, mode;
    size_t strip_cols, row_chunk, n_rchunks, total_tasks;
    uint32_t nthreads;
    _Atomic size_t next_task;
} eig_gemm_ctx_f32;

static void eig_pack_ab_f32_part(void *vctx, uint32_t tid)
{
    eig_gemm_ctx_f32 *ctx = (eig_gemm_ctx_f32 *)vctx;
    const size_t na = (ctx->m + EIG_MR32 - 1u) / EIG_MR32;
    const size_t a0 = (na * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t a1 = (na * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t bi = a0; bi < a1; bi++) {
        const size_t i = bi * EIG_MR32;
        const size_t rows = ctx->m - i < EIG_MR32 ? ctx->m - i : EIG_MR32;
        float *dst = ctx->ap + bi * ctx->kc * EIG_MR32;
        if (ctx->ta == 0) {
            pack_trans_f32(ctx->a + i * ctx->lda + ctx->k0, ctx->lda, rows,
                           ctx->kc, dst);
        } else {
            pack_copy_f32(ctx->a + ctx->k0 * ctx->lda + i, ctx->lda, ctx->kc,
                          rows, dst);
        }
    }
    const size_t nb = (ctx->n + EIG_NR32 - 1u) / EIG_NR32;
    const size_t b0 = (nb * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t b1 = (nb * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t bj = b0; bj < b1; bj++) {
        const size_t j = bj * EIG_NR32;
        const size_t cols = ctx->n - j < EIG_NR32 ? ctx->n - j : EIG_NR32;
        float *dst = ctx->bp + bj * ctx->kc * EIG_NR32;
        if (ctx->tb == 0) {
            pack_copy_f32(ctx->b + ctx->k0 * ctx->ldb + j, ctx->ldb, ctx->kc,
                          cols, dst);
        } else {
            pack_trans_f32(ctx->b + j * ctx->ldb + ctx->k0, ctx->ldb, cols,
                           ctx->kc, dst);
        }
    }
}

static void eig_gemm_f32_part(void *vctx, uint32_t tid)
{
    (void)tid;
    eig_gemm_ctx_f32 *ctx = (eig_gemm_ctx_f32 *)vctx;
    eig_gemm_dyn_f32(ctx->ap, ctx->bp, ctx->c, ctx->ldc, ctx->m, ctx->n,
                     ctx->kc, ctx->strip_cols, ctx->row_chunk, ctx->n_rchunks,
                     ctx->total_tasks, ctx->mode, &ctx->next_task);
}

static void eig_gemm_scalar_f32(int ta, int tb, size_t m, size_t n, size_t k,
                                const float *a, size_t lda, const float *b,
                                size_t ldb, float *c, size_t ldc, int mode)
{
    if (mode == 0) {
        for (size_t i = 0u; i < m; i++) {
            memset(c + i * ldc, 0, n * sizeof(float));
        }
    }
    const float sgn = (mode == 2) ? -1.0f : 1.0f;
    if (ta == 0 && tb == 0) {
        for (size_t i = 0u; i < m; i++) {
            float *cr = c + i * ldc;
            const float *ar = a + i * lda;
            for (size_t p = 0u; p < k; p++) {
                const float av = sgn * ar[p];
                const float *br = b + p * ldb;
                const float32x4_t va = vdupq_n_f32(av);
                size_t j = 0u;
                for (; j + 8u <= n; j += 8u) {
                    vst1q_f32(cr + j, vfmaq_f32(vld1q_f32(cr + j), va,
                                                vld1q_f32(br + j)));
                    vst1q_f32(cr + j + 4u,
                              vfmaq_f32(vld1q_f32(cr + j + 4u), va,
                                        vld1q_f32(br + j + 4u)));
                }
                for (; j < n; j++) {
                    cr[j] += av * br[j];
                }
            }
        }
    } else if (ta == 1 && tb == 0) {
        for (size_t p = 0u; p < k; p++) {
            const float *ar = a + p * lda;
            const float *br = b + p * ldb;
            for (size_t i = 0u; i < m; i++) {
                const float av = sgn * ar[i];
                float *cr = c + i * ldc;
                const float32x4_t va = vdupq_n_f32(av);
                size_t j = 0u;
                for (; j + 8u <= n; j += 8u) {
                    vst1q_f32(cr + j, vfmaq_f32(vld1q_f32(cr + j), va,
                                                vld1q_f32(br + j)));
                    vst1q_f32(cr + j + 4u,
                              vfmaq_f32(vld1q_f32(cr + j + 4u), va,
                                        vld1q_f32(br + j + 4u)));
                }
                for (; j < n; j++) {
                    cr[j] += av * br[j];
                }
            }
        }
    } else if (ta == 0 && tb == 1) {
        for (size_t i = 0u; i < m; i++) {
            const float *ar = a + i * lda;
            float *cr = c + i * ldc;
            for (size_t j = 0u; j < n; j++) {
                const float *br = b + j * ldb;
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                size_t p = 0u;
                for (; p + 8u <= k; p += 8u) {
                    acc0 = vfmaq_f32(acc0, vld1q_f32(ar + p), vld1q_f32(br + p));
                    acc1 = vfmaq_f32(acc1, vld1q_f32(ar + p + 4u),
                                     vld1q_f32(br + p + 4u));
                }
                float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
                for (; p < k; p++) {
                    sum += ar[p] * br[p];
                }
                cr[j] += sgn * sum;
            }
        }
    } else {
        for (size_t i = 0u; i < m; i++) {
            float *cr = c + i * ldc;
            for (size_t j = 0u; j < n; j++) {
                float sum = 0.0f;
                const float *br = b + j * ldb;
                for (size_t p = 0u; p < k; p++) {
                    sum += a[p * lda + i] * br[p];
                }
                cr[j] += sgn * sum;
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_gemm_f32(int ta, int tb, size_t m, size_t n, size_t k,
                      const float *a, size_t lda, const float *b, size_t ldb,
                      float *c, size_t ldc, int mode, uint32_t threads)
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
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    if (!bm_sme_present() || flops < 3.0e5 || m < 16u || n < 16u) {
        eig_gemm_scalar_f32(ta, tb, m, n, k, a, lda, b, ldb, c, ldc, mode);
        return BM_OK;
    }

    if (ta == 0 && tb == 0 && mode == 0 && lda == k && ldb == n && ldc == n &&
        flops >= 1.6e7) {
        return bm_sme_sgemm(m, n, k, a, b, c, threads);
    }

    const size_t kc_cap = k < EIG_KC32_MAX ? k : EIG_KC32_MAX;
    const size_t m_pad = align_up_sz(m, EIG_MR32);
    const size_t n_pad = align_up_sz(n, EIG_NR32);
    const size_t ap_elems = align_up_sz(m_pad * kc_cap, 32u);
    const size_t bp_elems = n_pad * kc_cap;
    size_t scr_bytes = 0u;
    float *scr = (float *)eig_scratch_acquire(
        (ap_elems + bp_elems) * sizeof(float), &scr_bytes);
    if (scr == NULL) {
        return BM_ERR_MEMORY;
    }
    float *ap = scr;
    float *bp = scr + ap_elems;

    const uint32_t pack_th =
        flops >= 2.0e6 ? eig_clamp_threads(threads, 10u) : 1u;
    const uint32_t comp_th =
        flops >= 3.0e6 ? eig_sme_threads(threads) : 1u;
    const size_t strip_cols = EIG_NC32_STRIP;
    const size_t n_strips = (n + strip_cols - 1u) / strip_cols;
    const size_t n_rblks = (m + EIG_MR32 - 1u) / EIG_MR32;
    size_t row_chunk = 4u;
    if (n_rblks <= 8u) {
        row_chunk = 1u;
    } else if (n_rblks <= 24u) {
        row_chunk = 2u;
    }
    const size_t n_rchunks = (n_rblks + row_chunk - 1u) / row_chunk;
    const size_t total_tasks = n_strips * n_rchunks;

    for (size_t k0 = 0u; k0 < k; k0 += kc_cap) {
        const size_t kc = k - k0 < kc_cap ? k - k0 : kc_cap;
        const int cur_mode = (k0 == 0u) ? mode : (mode == 2 ? 2 : 1);
        eig_gemm_ctx_f32 ctx = {
            .a = a,
            .b = b,
            .c = c,
            .ap = ap,
            .bp = bp,
            .m = m,
            .n = n,
            .k = k,
            .lda = lda,
            .ldb = ldb,
            .ldc = ldc,
            .k0 = k0,
            .kc = kc,
            .ta = ta,
            .tb = tb,
            .mode = cur_mode,
            .strip_cols = strip_cols,
            .row_chunk = row_chunk,
            .n_rchunks = n_rchunks,
            .total_tasks = total_tasks,
            .nthreads = pack_th,
        };
        atomic_init(&ctx.next_task, 0u);
        if (pack_th > 1u) {
            bm_sme_pool_run(eig_pack_ab_f32_part, &ctx, pack_th);
        } else {
            eig_pack_ab_f32_part(&ctx, 0u);
        }
        if (comp_th > 1u && total_tasks > 1u) {
            bm_sme_pool_run(eig_gemm_f32_part, &ctx, comp_th);
        } else {
            eig_gemm_f32_part(&ctx, 0u);
        }
    }

    eig_scratch_release(scr, scr_bytes);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Lower-Triangle SYR2K: A[i, j] -= V[i]*W[j]^T + W[i]*V[j]^T (i >= j)
// ---------------------------------------------------------------------------

typedef struct {
    const double *v;
    const double *w;
    double *a;
    double *ap;
    double *bp;
    size_t n, jb, ldv, ldw, lda;
    size_t r_start, r_end;
    uint32_t nthreads;
    _Atomic size_t next_blk;
} eig_syr2k_ctx_f64;

static void eig_syr2k_pack_f64_part(void *vctx, uint32_t tid)
{
    eig_syr2k_ctx_f64 *ctx = (eig_syr2k_ctx_f64 *)vctx;
    const size_t kc = 2u * ctx->jb;
    const size_t m_rows = ctx->r_end - ctx->r_start;
    const size_t na = (m_rows + EIG_MR64 - 1u) / EIG_MR64;
    const size_t a0 = (na * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t a1 = (na * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t bi = a0; bi < a1; bi++) {
        const size_t i = ctx->r_start + bi * EIG_MR64;
        const size_t rows = ctx->r_end - i < EIG_MR64 ? ctx->r_end - i : EIG_MR64;
        double *dst = ctx->ap + bi * kc * EIG_MR64;
        pack_trans_f64(ctx->v + i * ctx->ldv, ctx->ldv, rows, ctx->jb, EIG_MR64,
                       dst);
        pack_trans_f64(ctx->w + i * ctx->ldw, ctx->ldw, rows, ctx->jb, EIG_MR64,
                       dst + ctx->jb * EIG_MR64);
    }
    const size_t nb = (ctx->r_end + EIG_NR64 - 1u) / EIG_NR64;
    const size_t b0 = (nb * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t b1 = (nb * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t bj = b0; bj < b1; bj++) {
        const size_t j = bj * EIG_NR64;
        const size_t cols = ctx->r_end - j < EIG_NR64 ? ctx->r_end - j : EIG_NR64;
        double *dst = ctx->bp + bj * kc * EIG_NR64;
        pack_trans_f64(ctx->w + j * ctx->ldw, ctx->ldw, cols, ctx->jb, EIG_NR64,
                       dst);
        pack_trans_f64(ctx->v + j * ctx->ldv, ctx->ldv, cols, ctx->jb, EIG_NR64,
                       dst + ctx->jb * EIG_NR64);
    }
}

static void eig_syr2k_comp_f64_part(void *vctx, uint32_t tid)
{
    (void)tid;
    eig_syr2k_ctx_f64 *ctx = (eig_syr2k_ctx_f64 *)vctx;
    eig_syr2k_dyn_f64(ctx->ap, ctx->bp, ctx->a, ctx->lda, ctx->r_start,
                      ctx->r_end, 2u * ctx->jb, &ctx->next_blk);
}

static bm_status eig_syr2k_lower_f64(size_t n, size_t jb, const double *v,
                                     size_t ldv, const double *w, size_t ldw,
                                     double *a, size_t lda, size_t r_start,
                                     size_t r_end, uint32_t threads)
{
    if (r_end > n) {
        r_end = n;
    }
    if (r_start >= r_end || jb == 0u) {
        return BM_OK;
    }
    const size_t m_rows = r_end - r_start;
    if (!bm_sme_f64_present() || m_rows < 16u || r_end < 32u) {
        for (size_t i = r_start; i < r_end; i++) {
            double *ar = a + i * lda;
            const double *vr = v + i * ldv;
            const double *wr = w + i * ldw;
            for (size_t j = 0u; j <= i; j++) {
                const double *vj = v + j * ldv;
                const double *wj = w + j * ldw;
                double sum = 0.0;
                for (size_t p = 0u; p < jb; p++) {
                    sum += vr[p] * wj[p] + wr[p] * vj[p];
                }
                ar[j] -= sum;
            }
        }
        return BM_OK;
    }

    const size_t kc = 2u * jb;
    const size_t ap_rows = align_up_sz(m_rows, EIG_MR64);
    const size_t bp_cols = align_up_sz(r_end, EIG_NR64);
    const size_t ap_elems = align_up_sz(ap_rows * kc, 16u);
    const size_t bp_elems = bp_cols * kc;
    size_t scr_bytes = 0u;
    double *scr = (double *)eig_scratch_acquire(
        (ap_elems + bp_elems) * sizeof(double), &scr_bytes);
    if (scr == NULL) {
        return BM_ERR_MEMORY;
    }
    double *ap = scr;
    double *bp = scr + ap_elems;
    const double flops = 2.0 * (double)m_rows * (double)r_end * (double)jb;
    const uint32_t pack_th =
        flops >= 1.5e6 ? eig_clamp_threads(threads, 10u) : 1u;
    const uint32_t comp_th =
        flops >= 2.0e6 ? eig_sme_threads(threads) : 1u;

    eig_syr2k_ctx_f64 ctx = {
        .v = v,
        .w = w,
        .a = a,
        .ap = ap,
        .bp = bp,
        .n = n,
        .jb = jb,
        .ldv = ldv,
        .ldw = ldw,
        .lda = lda,
        .r_start = r_start,
        .r_end = r_end,
        .nthreads = pack_th,
    };
    atomic_init(&ctx.next_blk, 0u);
    if (pack_th > 1u) {
        bm_sme_pool_run(eig_syr2k_pack_f64_part, &ctx, pack_th);
    } else {
        eig_syr2k_pack_f64_part(&ctx, 0u);
    }
    if (comp_th > 1u) {
        bm_sme_pool_run(eig_syr2k_comp_f64_part, &ctx, comp_th);
    } else {
        eig_syr2k_comp_f64_part(&ctx, 0u);
    }
    eig_scratch_release(scr, scr_bytes);
    return BM_OK;
}

typedef struct {
    const float *v;
    const float *w;
    float *a;
    float *ap;
    float *bp;
    size_t n, jb, ldv, ldw, lda;
    size_t r_start, r_end;
    uint32_t nthreads;
    _Atomic size_t next_blk;
} eig_syr2k_ctx_f32;

static void eig_syr2k_pack_f32_part(void *vctx, uint32_t tid)
{
    eig_syr2k_ctx_f32 *ctx = (eig_syr2k_ctx_f32 *)vctx;
    const size_t kc = 2u * ctx->jb;
    const size_t m_rows = ctx->r_end - ctx->r_start;
    const size_t na = (m_rows + EIG_MR32 - 1u) / EIG_MR32;
    const size_t a0 = (na * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t a1 = (na * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t bi = a0; bi < a1; bi++) {
        const size_t i = ctx->r_start + bi * EIG_MR32;
        const size_t rows = ctx->r_end - i < EIG_MR32 ? ctx->r_end - i : EIG_MR32;
        float *dst = ctx->ap + bi * kc * EIG_MR32;
        pack_trans_f32(ctx->v + i * ctx->ldv, ctx->ldv, rows, ctx->jb, dst);
        pack_trans_f32(ctx->w + i * ctx->ldw, ctx->ldw, rows, ctx->jb,
                       dst + ctx->jb * EIG_MR32);
    }
    const size_t nb = (ctx->r_end + EIG_NR32 - 1u) / EIG_NR32;
    const size_t b0 = (nb * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t b1 = (nb * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t bj = b0; bj < b1; bj++) {
        const size_t j = bj * EIG_NR32;
        const size_t cols = ctx->r_end - j < EIG_NR32 ? ctx->r_end - j : EIG_NR32;
        float *dst = ctx->bp + bj * kc * EIG_NR32;
        pack_trans_f32(ctx->w + j * ctx->ldw, ctx->ldw, cols, ctx->jb, dst);
        pack_trans_f32(ctx->v + j * ctx->ldv, ctx->ldv, cols, ctx->jb,
                       dst + ctx->jb * EIG_NR32);
    }
}

static void eig_syr2k_comp_f32_part(void *vctx, uint32_t tid)
{
    (void)tid;
    eig_syr2k_ctx_f32 *ctx = (eig_syr2k_ctx_f32 *)vctx;
    eig_syr2k_dyn_f32(ctx->ap, ctx->bp, ctx->a, ctx->lda, ctx->r_start,
                      ctx->r_end, 2u * ctx->jb, &ctx->next_blk);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_syr2k_f32(size_t n, size_t jb, const float *v, size_t ldv,
                       const float *w, size_t ldw, float *a, size_t lda,
                       size_t r_start, size_t r_end, uint32_t threads)
{
    if (r_end > n) {
        r_end = n;
    }
    if (r_start >= r_end || jb == 0u) {
        return BM_OK;
    }
    const size_t m_rows = r_end - r_start;
    if (!bm_sme_present() || m_rows < 32u || r_end < 32u) {
        for (size_t i = r_start; i < r_end; i++) {
            float *ar = a + i * lda;
            const float *vr = v + i * ldv;
            const float *wr = w + i * ldw;
            for (size_t j = 0u; j <= i; j++) {
                const float *vj = v + j * ldv;
                const float *wj = w + j * ldw;
                float sum = 0.0f;
                for (size_t p = 0u; p < jb; p++) {
                    sum += vr[p] * wj[p] + wr[p] * vj[p];
                }
                ar[j] -= sum;
            }
        }
        return BM_OK;
    }

    const size_t kc = 2u * jb;
    const size_t ap_rows = align_up_sz(m_rows, EIG_MR32);
    const size_t bp_cols = align_up_sz(r_end, EIG_NR32);
    const size_t ap_elems = align_up_sz(ap_rows * kc, 32u);
    const size_t bp_elems = bp_cols * kc;
    size_t scr_bytes = 0u;
    float *scr = (float *)eig_scratch_acquire(
        (ap_elems + bp_elems) * sizeof(float), &scr_bytes);
    if (scr == NULL) {
        return BM_ERR_MEMORY;
    }
    float *ap = scr;
    float *bp = scr + ap_elems;
    const double flops = 2.0 * (double)m_rows * (double)r_end * (double)jb;
    const uint32_t pack_th =
        flops >= 2.0e6 ? eig_clamp_threads(threads, 10u) : 1u;
    const uint32_t comp_th =
        flops >= 3.0e6 ? eig_sme_threads(threads) : 1u;

    eig_syr2k_ctx_f32 ctx = {
        .v = v,
        .w = w,
        .a = a,
        .ap = ap,
        .bp = bp,
        .n = n,
        .jb = jb,
        .ldv = ldv,
        .ldw = ldw,
        .lda = lda,
        .r_start = r_start,
        .r_end = r_end,
        .nthreads = pack_th,
    };
    atomic_init(&ctx.next_blk, 0u);
    if (pack_th > 1u) {
        bm_sme_pool_run(eig_syr2k_pack_f32_part, &ctx, pack_th);
    } else {
        eig_syr2k_pack_f32_part(&ctx, 0u);
    }
    if (comp_th > 1u) {
        bm_sme_pool_run(eig_syr2k_comp_f32_part, &ctx, comp_th);
    } else {
        eig_syr2k_comp_f32_part(&ctx, 0u);
    }
    eig_scratch_release(scr, scr_bytes);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Parallel Tiled Symmetric Lower -> Upper Mirror
// ---------------------------------------------------------------------------

typedef struct {
    double *a;
    size_t n, lda;
    _Atomic size_t next_bi;
} eig_mirror_ctx_f64;

static void eig_mirror_f64_part(void *vctx, uint32_t tid)
{
    (void)tid;
    eig_mirror_ctx_f64 *ctx = (eig_mirror_ctx_f64 *)vctx;
    const size_t blk = 16u;
    const size_t nb = (ctx->n + blk - 1u) / blk;
    const size_t lda = ctx->lda;
    double *a = ctx->a;
    double tmp[16 * 16];
    for (;;) {
        const size_t bi =
            atomic_fetch_add_explicit(&ctx->next_bi, 1u, memory_order_relaxed);
        if (bi >= nb) {
            break;
        }
        const size_t i0 = bi * blk;
        const size_t i1 = i0 + blk < ctx->n ? i0 + blk : ctx->n;
        const size_t rh = i1 - i0;
        for (size_t bj = 0u; bj <= bi; bj++) {
            const size_t j0 = bj * blk;
            const size_t j1 = j0 + blk < ctx->n ? j0 + blk : ctx->n;
            const size_t cw = j1 - j0;
            if (bi == bj) {
                for (size_t i = i0; i < i1; i++) {
                    for (size_t j = j0; j < i; j++) {
                        a[j * lda + i] = a[i * lda + j];
                    }
                }
            } else if (rh == 16u && cw == 16u) {
                for (size_t r = 0u; r < 16u; r += 2u) {
                    const double *s0 = a + (i0 + r) * lda + j0;
                    const double *s1 = a + (i0 + r + 1u) * lda + j0;
                    for (size_t c = 0u; c < 16u; c += 2u) {
                        float64x2_t v0 = vld1q_f64(s0 + c);
                        float64x2_t v1 = vld1q_f64(s1 + c);
                        vst1q_f64(tmp + c * 16u + r, vtrn1q_f64(v0, v1));
                        vst1q_f64(tmp + (c + 1u) * 16u + r, vtrn2q_f64(v0, v1));
                    }
                }
                for (size_t c = 0u; c < 16u; c++) {
                    copy_16d(a + (j0 + c) * lda + i0, tmp + c * 16u);
                }
            } else {
                for (size_t r = 0u; r < rh; r++) {
                    const double *src = a + (i0 + r) * lda + j0;
                    for (size_t c = 0u; c < cw; c++) {
                        tmp[c * 16u + r] = src[c];
                    }
                }
                for (size_t c = 0u; c < cw; c++) {
                    memcpy(a + (j0 + c) * lda + i0, tmp + c * 16u,
                           rh * sizeof(double));
                }
            }
        }
    }
}

static void eig_mirror_lower_f64(double *a, size_t n, size_t lda,
                                 uint32_t threads)
{
    if (n <= 1u) {
        return;
    }
    eig_mirror_ctx_f64 ctx = {.a = a, .n = n, .lda = lda};
    atomic_init(&ctx.next_bi, 0u);
    const uint32_t nt = n >= 192u ? eig_clamp_threads(threads, 10u) : 1u;
    if (nt > 1u) {
        bm_sme_pool_run(eig_mirror_f64_part, &ctx, nt);
    } else {
        eig_mirror_f64_part(&ctx, 0u);
    }
}

typedef struct {
    float *a;
    size_t n, lda;
    _Atomic size_t next_bi;
} eig_mirror_ctx_f32;

static void eig_mirror_f32_part(void *vctx, uint32_t tid)
{
    (void)tid;
    eig_mirror_ctx_f32 *ctx = (eig_mirror_ctx_f32 *)vctx;
    const size_t blk = 16u;
    const size_t nb = (ctx->n + blk - 1u) / blk;
    const size_t lda = ctx->lda;
    float *a = ctx->a;
    float tmp[16 * 16];
    for (;;) {
        const size_t bi =
            atomic_fetch_add_explicit(&ctx->next_bi, 1u, memory_order_relaxed);
        if (bi >= nb) {
            break;
        }
        const size_t i0 = bi * blk;
        const size_t i1 = i0 + blk < ctx->n ? i0 + blk : ctx->n;
        const size_t rh = i1 - i0;
        for (size_t bj = 0u; bj <= bi; bj++) {
            const size_t j0 = bj * blk;
            const size_t j1 = j0 + blk < ctx->n ? j0 + blk : ctx->n;
            const size_t cw = j1 - j0;
            if (bi == bj) {
                for (size_t i = i0; i < i1; i++) {
                    for (size_t j = j0; j < i; j++) {
                        a[j * lda + i] = a[i * lda + j];
                    }
                }
            } else if (rh == 16u && cw == 16u) {
                for (size_t r = 0u; r < 16u; r += 4u) {
                    const float *s0 = a + (i0 + r + 0u) * lda + j0;
                    const float *s1 = a + (i0 + r + 1u) * lda + j0;
                    const float *s2 = a + (i0 + r + 2u) * lda + j0;
                    const float *s3 = a + (i0 + r + 3u) * lda + j0;
                    for (size_t c = 0u; c < 16u; c += 4u) {
                        float32x4_t t0 =
                            vtrn1q_f32(vld1q_f32(s0 + c), vld1q_f32(s1 + c));
                        float32x4_t t1 =
                            vtrn2q_f32(vld1q_f32(s0 + c), vld1q_f32(s1 + c));
                        float32x4_t t2 =
                            vtrn1q_f32(vld1q_f32(s2 + c), vld1q_f32(s3 + c));
                        float32x4_t t3 =
                            vtrn2q_f32(vld1q_f32(s2 + c), vld1q_f32(s3 + c));
                        vst1q_f32(tmp + (c + 0u) * 16u + r,
                                  vreinterpretq_f32_f64(vtrn1q_f64(
                                      vreinterpretq_f64_f32(t0),
                                      vreinterpretq_f64_f32(t2))));
                        vst1q_f32(tmp + (c + 1u) * 16u + r,
                                  vreinterpretq_f32_f64(vtrn1q_f64(
                                      vreinterpretq_f64_f32(t1),
                                      vreinterpretq_f64_f32(t3))));
                        vst1q_f32(tmp + (c + 2u) * 16u + r,
                                  vreinterpretq_f32_f64(vtrn2q_f64(
                                      vreinterpretq_f64_f32(t0),
                                      vreinterpretq_f64_f32(t2))));
                        vst1q_f32(tmp + (c + 3u) * 16u + r,
                                  vreinterpretq_f32_f64(vtrn2q_f64(
                                      vreinterpretq_f64_f32(t1),
                                      vreinterpretq_f64_f32(t3))));
                    }
                }
                for (size_t c = 0u; c < 16u; c++) {
                    float *dst = a + (j0 + c) * lda + i0;
                    const float *src = tmp + c * 16u;
                    vst1q_f32(dst + 0u, vld1q_f32(src + 0u));
                    vst1q_f32(dst + 4u, vld1q_f32(src + 4u));
                    vst1q_f32(dst + 8u, vld1q_f32(src + 8u));
                    vst1q_f32(dst + 12u, vld1q_f32(src + 12u));
                }
            } else {
                for (size_t r = 0u; r < rh; r++) {
                    const float *src = a + (i0 + r) * lda + j0;
                    for (size_t c = 0u; c < cw; c++) {
                        tmp[c * 16u + r] = src[c];
                    }
                }
                for (size_t c = 0u; c < cw; c++) {
                    memcpy(a + (j0 + c) * lda + i0, tmp + c * 16u,
                           rh * sizeof(float));
                }
            }
        }
    }
}

static void eig_mirror_lower_f32(float *a, size_t n, size_t lda,
                                 uint32_t threads)
{
    if (n <= 1u) {
        return;
    }
    eig_mirror_ctx_f32 ctx = {.a = a, .n = n, .lda = lda};
    atomic_init(&ctx.next_bi, 0u);
    const uint32_t nt = n >= 192u ? eig_clamp_threads(threads, 10u) : 1u;
    if (nt > 1u) {
        bm_sme_pool_run(eig_mirror_f32_part, &ctx, nt);
    } else {
        eig_mirror_f32_part(&ctx, 0u);
    }
}

// ---------------------------------------------------------------------------
// Householder Reflectors (safmin-guarded LARFG) & Recursive NEON Panel QR
// ---------------------------------------------------------------------------

static double eig_nrm2_f64(const double *x, size_t n)
{
    if (n == 0u) {
        return 0.0;
    }
    double scale = 0.0;
    double ssq = 1.0;
    for (size_t i = 0u; i < n; i++) {
        double ax = fabs(x[i]);
        if (ax != 0.0) {
            if (scale < ax) {
                double r = scale / ax;
                ssq = 1.0 + ssq * r * r;
                scale = ax;
            } else {
                double r = ax / scale;
                ssq += r * r;
            }
        }
    }
    return scale * sqrt(ssq);
}

static double eig_dot_f64(const double *x, const double *y, size_t n)
{
    float64x2_t a0 = vdupq_n_f64(0.0);
    float64x2_t a1 = vdupq_n_f64(0.0);
    float64x2_t a2 = vdupq_n_f64(0.0);
    float64x2_t a3 = vdupq_n_f64(0.0);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        a0 = vfmaq_f64(a0, vld1q_f64(x + i), vld1q_f64(y + i));
        a1 = vfmaq_f64(a1, vld1q_f64(x + i + 2u), vld1q_f64(y + i + 2u));
        a2 = vfmaq_f64(a2, vld1q_f64(x + i + 4u), vld1q_f64(y + i + 4u));
        a3 = vfmaq_f64(a3, vld1q_f64(x + i + 6u), vld1q_f64(y + i + 6u));
    }
    double sum = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
    for (; i < n; i++) {
        sum += x[i] * y[i];
    }
    return sum;
}

static void eig_axpy_f64(double alpha, const double *x, double *y, size_t n)
{
    const float64x2_t va = vdupq_n_f64(alpha);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), va, vld1q_f64(x + i)));
        vst1q_f64(y + i + 2u,
                  vfmaq_f64(vld1q_f64(y + i + 2u), va, vld1q_f64(x + i + 2u)));
        vst1q_f64(y + i + 4u,
                  vfmaq_f64(vld1q_f64(y + i + 4u), va, vld1q_f64(x + i + 4u)));
        vst1q_f64(y + i + 6u,
                  vfmaq_f64(vld1q_f64(y + i + 6u), va, vld1q_f64(x + i + 6u)));
    }
    for (; i < n; i++) {
        y[i] += alpha * x[i];
    }
}

static void eig_scal_f64(double alpha, double *x, size_t n)
{
    const float64x2_t va = vdupq_n_f64(alpha);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        vst1q_f64(x + i, vmulq_f64(va, vld1q_f64(x + i)));
        vst1q_f64(x + i + 2u, vmulq_f64(va, vld1q_f64(x + i + 2u)));
    }
    for (; i < n; i++) {
        x[i] *= alpha;
    }
}

// Generates Householder H = I - tau * v * v^T (v[0] = 1 implicit) such that
// H * [alpha; x] = [beta; 0]. Overwrites *alpha with beta and x with v[1..].
static double eig_larfg_f64(size_t n, double *alpha, double *x)
{
    if (n <= 1u) {
        return 0.0;
    }
    const size_t tail = n - 1u;
    double xnorm = eig_nrm2_f64(x, tail);
    if (xnorm == 0.0) {
        return 0.0;
    }
    const double safmin = DBL_MIN / DBL_EPSILON;
    const double rsafmn = 1.0 / safmin;
    double beta = -copysign(hypot(*alpha, xnorm), *alpha);
    int knt = 0;
    if (fabs(beta) < safmin) {
        do {
            knt++;
            eig_scal_f64(rsafmn, x, tail);
            beta *= rsafmn;
            *alpha *= rsafmn;
        } while (fabs(beta) < safmin && knt < 20);
        xnorm = eig_nrm2_f64(x, tail);
        beta = -copysign(hypot(*alpha, xnorm), *alpha);
    }
    const double tau = (beta - *alpha) / beta;
    const double inv = 1.0 / (*alpha - beta);
    eig_scal_f64(inv, x, tail);
    for (int j = 0; j < knt; j++) {
        beta *= safmin;
    }
    *alpha = beta;
    return tau;
}

static float eig_nrm2_f32(const float *x, size_t n)
{
    if (n == 0u) {
        return 0.0f;
    }
    double scale = 0.0;
    double ssq = 1.0;
    for (size_t i = 0u; i < n; i++) {
        double ax = fabs((double)x[i]);
        if (ax != 0.0) {
            if (scale < ax) {
                double r = scale / ax;
                ssq = 1.0 + ssq * r * r;
                scale = ax;
            } else {
                double r = ax / scale;
                ssq += r * r;
            }
        }
    }
    return (float)(scale * sqrt(ssq));
}

static float eig_dot_f32(const float *x, const float *y, size_t n)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        a0 = vfmaq_f32(a0, vld1q_f32(x + i), vld1q_f32(y + i));
        a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4u), vld1q_f32(y + i + 4u));
        a2 = vfmaq_f32(a2, vld1q_f32(x + i + 8u), vld1q_f32(y + i + 8u));
        a3 = vfmaq_f32(a3, vld1q_f32(x + i + 12u), vld1q_f32(y + i + 12u));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < n; i++) {
        sum += x[i] * y[i];
    }
    return sum;
}

static void eig_axpy_f32(float alpha, const float *x, float *y, size_t n)
{
    const float32x4_t va = vdupq_n_f32(alpha);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
        vst1q_f32(y + i + 4u,
                  vfmaq_f32(vld1q_f32(y + i + 4u), va, vld1q_f32(x + i + 4u)));
        vst1q_f32(y + i + 8u,
                  vfmaq_f32(vld1q_f32(y + i + 8u), va, vld1q_f32(x + i + 8u)));
        vst1q_f32(y + i + 12u, vfmaq_f32(vld1q_f32(y + i + 12u), va,
                                         vld1q_f32(x + i + 12u)));
    }
    for (; i < n; i++) {
        y[i] += alpha * x[i];
    }
}

static void eig_scal_f32(float alpha, float *x, size_t n)
{
    const float32x4_t va = vdupq_n_f32(alpha);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        vst1q_f32(x + i, vmulq_f32(va, vld1q_f32(x + i)));
        vst1q_f32(x + i + 4u, vmulq_f32(va, vld1q_f32(x + i + 4u)));
    }
    for (; i < n; i++) {
        x[i] *= alpha;
    }
}

static float eig_larfg_f32(size_t n, float *alpha, float *x)
{
    if (n <= 1u) {
        return 0.0f;
    }
    const size_t tail = n - 1u;
    float xnorm = eig_nrm2_f32(x, tail);
    if (xnorm == 0.0f) {
        return 0.0f;
    }
    const float safmin = FLT_MIN / FLT_EPSILON;
    const float rsafmn = 1.0f / safmin;
    float beta = -copysignf(hypotf(*alpha, xnorm), *alpha);
    int knt = 0;
    if (fabsf(beta) < safmin) {
        do {
            knt++;
            eig_scal_f32(rsafmn, x, tail);
            beta *= rsafmn;
            *alpha *= rsafmn;
        } while (fabsf(beta) < safmin && knt < 20);
        xnorm = eig_nrm2_f32(x, tail);
        beta = -copysignf(hypotf(*alpha, xnorm), *alpha);
    }
    const float tau = (beta - *alpha) / beta;
    const float inv = 1.0f / (*alpha - beta);
    eig_scal_f32(inv, x, tail);
    for (int j = 0; j < knt; j++) {
        beta *= safmin;
    }
    *alpha = beta;
    return tau;
}

// Column-major panel QR + forward LARFT:
//   pcol[col * ldp + row], rows x jb (jb <= rows).
//   Outputs upper-triangular R in pcol (row <= col), scaled reflector tails in
//   pcol (row > col), tau[0..jb-1], and upper-triangular T (jb x jb, stride ldt).
static void eig_panel_qr_col_f64(double *pcol, size_t ldp, size_t rows,
                                 size_t jb, double *tau, double *t_mat,
                                 size_t ldt, double *work)
{
    if (jb == 0u || rows == 0u) {
        return;
    }
    if (jb <= 8u) {
        for (size_t j = 0u; j < jb; j++) {
            double *col_j = pcol + j * ldp;
            tau[j] = eig_larfg_f64(rows - j, &col_j[j], col_j + j + 1u);
            if (tau[j] != 0.0 && j + 1u < jb) {
                for (size_t c = j + 1u; c < jb; c++) {
                    double *col_c = pcol + c * ldp;
                    double dot =
                        col_c[j] +
                        eig_dot_f64(col_j + j + 1u, col_c + j + 1u,
                                    rows - j - 1u);
                    double s = -tau[j] * dot;
                    col_c[j] += s;
                    eig_axpy_f64(s, col_j + j + 1u, col_c + j + 1u,
                                 rows - j - 1u);
                }
            }
        }
        // Build jb x jb upper-triangular T via forward LARFT.
        for (size_t i = 0u; i < jb; i++) {
            memset(t_mat + i * ldt, 0, jb * sizeof(double));
        }
        for (size_t j = 0u; j < jb; j++) {
            t_mat[j * ldt + j] = tau[j];
            if (tau[j] == 0.0 || j == 0u) {
                continue;
            }
            const double *vj = pcol + j * ldp;
            double z[8];
            for (size_t i = 0u; i < j; i++) {
                const double *vi = pcol + i * ldp;
                z[i] = vi[j] +
                       eig_dot_f64(vi + j + 1u, vj + j + 1u, rows - j - 1u);
            }
            for (size_t r = 0u; r < j; r++) {
                double sum = 0.0;
                for (size_t c = r; c < j; c++) {
                    sum += t_mat[r * ldt + c] * z[c];
                }
                t_mat[r * ldt + j] = -tau[j] * sum;
            }
        }
        return;
    }

    const size_t n1 = jb / 2u;
    const size_t n2 = jb - n1;
    // Left half
    eig_panel_qr_col_f64(pcol, ldp, rows, n1, tau, t_mat, ldt, work);

    // Update right half: C2 <- (I - V1 * T1^T * V1^T) * C2
    // W = V1^T * C2 (n1 x n2, row-major in work)
    double *w = work;
    double *z = work + n1 * n2;
    for (size_t i = 0u; i < n1; i++) {
        const double *vi = pcol + i * ldp;
        for (size_t c = 0u; c < n2; c++) {
            const double *cc = pcol + (n1 + c) * ldp;
            w[i * n2 + c] =
                cc[i] + eig_dot_f64(vi + i + 1u, cc + i + 1u, rows - i - 1u);
        }
    }
    // Z = T1^T * W (T1 is upper-triangular n1 x n1)
    for (size_t i = 0u; i < n1; i++) {
        for (size_t c = 0u; c < n2; c++) {
            double sum = 0.0;
            for (size_t p = 0u; p <= i; p++) {
                sum += t_mat[p * ldt + i] * w[p * n2 + c];
            }
            z[i * n2 + c] = sum;
        }
    }
    // C2 -= V1 * Z
    for (size_t c = 0u; c < n2; c++) {
        double *cc = pcol + (n1 + c) * ldp;
        for (size_t i = 0u; i < n1; i++) {
            const double zv = -z[i * n2 + c];
            const double *vi = pcol + i * ldp;
            cc[i] += zv;
            eig_axpy_f64(zv, vi + i + 1u, cc + i + 1u, rows - i - 1u);
        }
    }

    // Right half (rows - n1) x n2
    eig_panel_qr_col_f64(pcol + n1 * ldp + n1, ldp, rows - n1, n2, tau + n1,
                         t_mat + n1 * ldt + n1, ldt, work);

    // Combine T: T12 = -T1 * (V1^T * V2) * T2
    // First compute G = V1^T * V2 (n1 x n2) in w
    for (size_t i = 0u; i < n1; i++) {
        const double *vi = pcol + i * ldp;
        for (size_t j = 0u; j < n2; j++) {
            const double *vj = pcol + (n1 + j) * ldp;
            const size_t rj = n1 + j;
            w[i * n2 + j] =
                vi[rj] + eig_dot_f64(vi + rj + 1u, vj + rj + 1u, rows - rj - 1u);
        }
    }
    // Z = T1 * G (n1 x n2)
    for (size_t i = 0u; i < n1; i++) {
        for (size_t j = 0u; j < n2; j++) {
            double sum = 0.0;
            for (size_t p = i; p < n1; p++) {
                sum += t_mat[i * ldt + p] * w[p * n2 + j];
            }
            z[i * n2 + j] = sum;
        }
    }
    // T12 = -Z * T2 (T2 is upper-triangular n2 x n2)
    for (size_t i = 0u; i < n1; i++) {
        for (size_t j = 0u; j < n2; j++) {
            double sum = 0.0;
            for (size_t p = 0u; p <= j; p++) {
                sum += z[i * n2 + p] * t_mat[(n1 + p) * ldt + (n1 + j)];
            }
            t_mat[i * ldt + (n1 + j)] = -sum;
        }
    }
    for (size_t i = n1; i < jb; i++) {
        memset(t_mat + i * ldt, 0, n1 * sizeof(double));
    }
}

static void eig_panel_qr_col_f32(float *pcol, size_t ldp, size_t rows,
                                 size_t jb, float *tau, float *t_mat,
                                 size_t ldt, float *work)
{
    if (jb == 0u || rows == 0u) {
        return;
    }
    if (jb <= 8u) {
        for (size_t j = 0u; j < jb; j++) {
            float *col_j = pcol + j * ldp;
            tau[j] = eig_larfg_f32(rows - j, &col_j[j], col_j + j + 1u);
            if (tau[j] != 0.0f && j + 1u < jb) {
                for (size_t c = j + 1u; c < jb; c++) {
                    float *col_c = pcol + c * ldp;
                    float dot =
                        col_c[j] +
                        eig_dot_f32(col_j + j + 1u, col_c + j + 1u,
                                    rows - j - 1u);
                    float s = -tau[j] * dot;
                    col_c[j] += s;
                    eig_axpy_f32(s, col_j + j + 1u, col_c + j + 1u,
                                 rows - j - 1u);
                }
            }
        }
        for (size_t i = 0u; i < jb; i++) {
            memset(t_mat + i * ldt, 0, jb * sizeof(float));
        }
        for (size_t j = 0u; j < jb; j++) {
            t_mat[j * ldt + j] = tau[j];
            if (tau[j] == 0.0f || j == 0u) {
                continue;
            }
            const float *vj = pcol + j * ldp;
            float z[8];
            for (size_t i = 0u; i < j; i++) {
                const float *vi = pcol + i * ldp;
                z[i] = vi[j] +
                       eig_dot_f32(vi + j + 1u, vj + j + 1u, rows - j - 1u);
            }
            for (size_t r = 0u; r < j; r++) {
                float sum = 0.0f;
                for (size_t c = r; c < j; c++) {
                    sum += t_mat[r * ldt + c] * z[c];
                }
                t_mat[r * ldt + j] = -tau[j] * sum;
            }
        }
        return;
    }

    const size_t n1 = jb / 2u;
    const size_t n2 = jb - n1;
    eig_panel_qr_col_f32(pcol, ldp, rows, n1, tau, t_mat, ldt, work);

    float *w = work;
    float *z = work + n1 * n2;
    for (size_t i = 0u; i < n1; i++) {
        const float *vi = pcol + i * ldp;
        for (size_t c = 0u; c < n2; c++) {
            const float *cc = pcol + (n1 + c) * ldp;
            w[i * n2 + c] =
                cc[i] + eig_dot_f32(vi + i + 1u, cc + i + 1u, rows - i - 1u);
        }
    }
    for (size_t i = 0u; i < n1; i++) {
        for (size_t c = 0u; c < n2; c++) {
            float sum = 0.0f;
            for (size_t p = 0u; p <= i; p++) {
                sum += t_mat[p * ldt + i] * w[p * n2 + c];
            }
            z[i * n2 + c] = sum;
        }
    }
    for (size_t c = 0u; c < n2; c++) {
        float *cc = pcol + (n1 + c) * ldp;
        for (size_t i = 0u; i < n1; i++) {
            const float zv = -z[i * n2 + c];
            const float *vi = pcol + i * ldp;
            cc[i] += zv;
            eig_axpy_f32(zv, vi + i + 1u, cc + i + 1u, rows - i - 1u);
        }
    }

    eig_panel_qr_col_f32(pcol + n1 * ldp + n1, ldp, rows - n1, n2, tau + n1,
                         t_mat + n1 * ldt + n1, ldt, work);

    for (size_t i = 0u; i < n1; i++) {
        const float *vi = pcol + i * ldp;
        for (size_t j = 0u; j < n2; j++) {
            const float *vj = pcol + (n1 + j) * ldp;
            const size_t rj = n1 + j;
            w[i * n2 + j] =
                vi[rj] + eig_dot_f32(vi + rj + 1u, vj + rj + 1u, rows - rj - 1u);
        }
    }
    for (size_t i = 0u; i < n1; i++) {
        for (size_t j = 0u; j < n2; j++) {
            float sum = 0.0f;
            for (size_t p = i; p < n1; p++) {
                sum += t_mat[i * ldt + p] * w[p * n2 + j];
            }
            z[i * n2 + j] = sum;
        }
    }
    for (size_t i = 0u; i < n1; i++) {
        for (size_t j = 0u; j < n2; j++) {
            float sum = 0.0f;
            for (size_t p = 0u; p <= j; p++) {
                sum += z[i * n2 + p] * t_mat[(n1 + p) * ldt + (n1 + j)];
            }
            t_mat[i * ldt + (n1 + j)] = -sum;
        }
    }
    for (size_t i = n1; i < jb; i++) {
        memset(t_mat + i * ldt, 0, n1 * sizeof(float));
    }
}

// Factors row-major panel a_sub (rows x cols, stride lda), producing:
//   - R (jb x cols upper-trapezoidal) written to r_out (stride ldr) if non-NULL
//   - Dense 1-diagonal lower-trapezoidal V (rows x jb, stride ldv) in v_out
//   - Upper-triangular T (jb x jb, stride ldt) in t_out
// where jb = min(rows, cols).
static bm_status eig_panel_qr_f64(size_t rows, size_t cols, const double *a_sub,
                                  size_t lda, double *r_out, size_t ldr,
                                  double *v_out, size_t ldv, double *t_out,
                                  size_t ldt)
{
    const size_t jb = rows < cols ? rows : cols;
    const size_t ldp = align_up_sz(rows, 16u) + 8u;
    double *pcol = (double *)eig_alloc(cols * ldp * sizeof(double));
    double *tau = (double *)eig_alloc(jb * sizeof(double));
    double *work = (double *)eig_alloc(2u * jb * cols * sizeof(double));
    if (pcol == NULL || tau == NULL || work == NULL) {
        free(pcol);
        free(tau);
        free(work);
        return BM_ERR_MEMORY;
    }
    for (size_t r = 0u; r < rows; r++) {
        const double *sr = a_sub + r * lda;
        for (size_t c = 0u; c < cols; c++) {
            pcol[c * ldp + r] = sr[c];
        }
    }
    eig_panel_qr_col_f64(pcol, ldp, rows, jb, tau, t_out, ldt, work);
    if (cols > jb) {
        // Apply Q^T = I - V * T^T * V^T to trailing columns [jb .. cols)
        const size_t rem = cols - jb;
        double *w = work;
        double *z = work + jb * rem;
        for (size_t i = 0u; i < jb; i++) {
            const double *vi = pcol + i * ldp;
            for (size_t c = 0u; c < rem; c++) {
                const double *cc = pcol + (jb + c) * ldp;
                w[i * rem + c] =
                    cc[i] +
                    eig_dot_f64(vi + i + 1u, cc + i + 1u, rows - i - 1u);
            }
        }
        for (size_t i = 0u; i < jb; i++) {
            for (size_t c = 0u; c < rem; c++) {
                double sum = 0.0;
                for (size_t p = 0u; p <= i; p++) {
                    sum += t_out[p * ldt + i] * w[p * rem + c];
                }
                z[i * rem + c] = sum;
            }
        }
        for (size_t c = 0u; c < rem; c++) {
            double *cc = pcol + (jb + c) * ldp;
            for (size_t i = 0u; i < jb; i++) {
                const double zv = -z[i * rem + c];
                const double *vi = pcol + i * ldp;
                cc[i] += zv;
                eig_axpy_f64(zv, vi + i + 1u, cc + i + 1u, rows - i - 1u);
            }
        }
    }
    if (r_out != NULL) {
        for (size_t r = 0u; r < jb; r++) {
            double *dr = r_out + r * ldr;
            for (size_t c = 0u; c < r; c++) {
                dr[c] = 0.0;
            }
            for (size_t c = r; c < cols; c++) {
                dr[c] = pcol[c * ldp + r];
            }
        }
    }
    if (v_out != NULL) {
        for (size_t r = 0u; r < rows; r++) {
            double *vr = v_out + r * ldv;
            for (size_t c = 0u; c < jb; c++) {
                if (r > c) {
                    vr[c] = pcol[c * ldp + r];
                } else if (r == c) {
                    vr[c] = 1.0;
                } else {
                    vr[c] = 0.0;
                }
            }
        }
    }
    free(pcol);
    free(tau);
    free(work);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_qr_panel_f32(size_t rows, size_t cols, const float *a_sub,
                          size_t lda, float *r_out, size_t ldr, float *v_out,
                          size_t ldv, float *t_out, size_t ldt)
{
    const size_t jb = rows < cols ? rows : cols;
    const size_t ldp = align_up_sz(rows, 16u) + 16u;
    float *pcol = (float *)eig_alloc(cols * ldp * sizeof(float));
    float *tau = (float *)eig_alloc(jb * sizeof(float));
    float *work = (float *)eig_alloc(2u * jb * cols * sizeof(float));
    if (pcol == NULL || tau == NULL || work == NULL) {
        free(pcol);
        free(tau);
        free(work);
        return BM_ERR_MEMORY;
    }
    for (size_t r = 0u; r < rows; r++) {
        const float *sr = a_sub + r * lda;
        for (size_t c = 0u; c < cols; c++) {
            pcol[c * ldp + r] = sr[c];
        }
    }
    eig_panel_qr_col_f32(pcol, ldp, rows, jb, tau, t_out, ldt, work);
    if (cols > jb) {
        const size_t rem = cols - jb;
        float *w = work;
        float *z = work + jb * rem;
        for (size_t i = 0u; i < jb; i++) {
            const float *vi = pcol + i * ldp;
            for (size_t c = 0u; c < rem; c++) {
                const float *cc = pcol + (jb + c) * ldp;
                w[i * rem + c] =
                    cc[i] +
                    eig_dot_f32(vi + i + 1u, cc + i + 1u, rows - i - 1u);
            }
        }
        for (size_t i = 0u; i < jb; i++) {
            for (size_t c = 0u; c < rem; c++) {
                float sum = 0.0f;
                for (size_t p = 0u; p <= i; p++) {
                    sum += t_out[p * ldt + i] * w[p * rem + c];
                }
                z[i * rem + c] = sum;
            }
        }
        for (size_t c = 0u; c < rem; c++) {
            float *cc = pcol + (jb + c) * ldp;
            for (size_t i = 0u; i < jb; i++) {
                const float zv = -z[i * rem + c];
                const float *vi = pcol + i * ldp;
                cc[i] += zv;
                eig_axpy_f32(zv, vi + i + 1u, cc + i + 1u, rows - i - 1u);
            }
        }
    }
    if (r_out != NULL) {
        for (size_t r = 0u; r < jb; r++) {
            float *dr = r_out + r * ldr;
            for (size_t c = 0u; c < r; c++) {
                dr[c] = 0.0f;
            }
            for (size_t c = r; c < cols; c++) {
                dr[c] = pcol[c * ldp + r];
            }
        }
    }
    if (v_out != NULL) {
        for (size_t r = 0u; r < rows; r++) {
            float *vr = v_out + r * ldv;
            for (size_t c = 0u; c < jb; c++) {
                if (r > c) {
                    vr[c] = pcol[c * ldp + r];
                } else if (r == c) {
                    vr[c] = 1.0f;
                } else {
                    vr[c] = 0.0f;
                }
            }
        }
    }
    free(pcol);
    free(tau);
    free(work);
    return BM_OK;
}

// Factors row-major row-panel a_sub (rows x cols, stride lda) from the right:
//   a_sub * Q_R = L_out (rows x jb lower-trapezoidal, stride ldl),
//   where Q_R = I - V_R * T_R * V_R^T (V_R is cols x jb 1-diag lower).
// Zero-transpose: rows of a_sub are directly columns of a_sub^T!
static bm_status eig_panel_lq_f64(size_t rows, size_t cols, const double *a_sub,
                                  size_t lda, double *l_out, size_t ldl,
                                  double *v_out, size_t ldv, double *t_out,
                                  size_t ldt)
{
    const size_t jb = rows < cols ? rows : cols;
    const size_t ldp = align_up_sz(cols, 16u) + 8u;
    double *pcol = (double *)eig_alloc(rows * ldp * sizeof(double));
    double *tau = (double *)eig_alloc(jb * sizeof(double));
    double *work = (double *)eig_alloc(2u * jb * rows * sizeof(double));
    if (pcol == NULL || tau == NULL || work == NULL) {
        free(pcol);
        free(tau);
        free(work);
        return BM_ERR_MEMORY;
    }
    for (size_t r = 0u; r < rows; r++) {
        memcpy(pcol + r * ldp, a_sub + r * lda, cols * sizeof(double));
    }
    eig_panel_qr_col_f64(pcol, ldp, cols, jb, tau, t_out, ldt, work);
    if (rows > jb) {
        const size_t rem = rows - jb;
        double *w = work;
        double *z = work + jb * rem;
        for (size_t i = 0u; i < jb; i++) {
            const double *vi = pcol + i * ldp;
            for (size_t c = 0u; c < rem; c++) {
                const double *cc = pcol + (jb + c) * ldp;
                w[i * rem + c] =
                    cc[i] +
                    eig_dot_f64(vi + i + 1u, cc + i + 1u, cols - i - 1u);
            }
        }
        for (size_t i = 0u; i < jb; i++) {
            for (size_t c = 0u; c < rem; c++) {
                double sum = 0.0;
                for (size_t p = 0u; p <= i; p++) {
                    sum += t_out[p * ldt + i] * w[p * rem + c];
                }
                z[i * rem + c] = sum;
            }
        }
        for (size_t c = 0u; c < rem; c++) {
            double *cc = pcol + (jb + c) * ldp;
            for (size_t i = 0u; i < jb; i++) {
                const double zv = -z[i * rem + c];
                const double *vi = pcol + i * ldp;
                cc[i] += zv;
                eig_axpy_f64(zv, vi + i + 1u, cc + i + 1u, cols - i - 1u);
            }
        }
    }
    if (l_out != NULL) {
        for (size_t r = 0u; r < rows; r++) {
            double *lr = l_out + r * ldl;
            const size_t lim = r + 1u < jb ? r + 1u : jb;
            for (size_t c = 0u; c < lim; c++) {
                lr[c] = pcol[r * ldp + c];
            }
            for (size_t c = lim; c < jb; c++) {
                lr[c] = 0.0;
            }
        }
    }
    if (v_out != NULL) {
        for (size_t r = 0u; r < cols; r++) {
            double *vr = v_out + r * ldv;
            for (size_t c = 0u; c < jb; c++) {
                if (r > c) {
                    vr[c] = pcol[c * ldp + r];
                } else if (r == c) {
                    vr[c] = 1.0;
                } else {
                    vr[c] = 0.0;
                }
            }
        }
    }
    free(pcol);
    free(tau);
    free(work);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_lq_panel_f32(size_t rows, size_t cols, const float *a_sub,
                          size_t lda, float *l_out, size_t ldl, float *v_out,
                          size_t ldv, float *t_out, size_t ldt)
{
    const size_t jb = rows < cols ? rows : cols;
    const size_t ldp = align_up_sz(cols, 16u) + 16u;
    float *pcol = (float *)eig_alloc(rows * ldp * sizeof(float));
    float *tau = (float *)eig_alloc(jb * sizeof(float));
    float *work = (float *)eig_alloc(2u * jb * rows * sizeof(float));
    if (pcol == NULL || tau == NULL || work == NULL) {
        free(pcol);
        free(tau);
        free(work);
        return BM_ERR_MEMORY;
    }
    for (size_t r = 0u; r < rows; r++) {
        memcpy(pcol + r * ldp, a_sub + r * lda, cols * sizeof(float));
    }
    eig_panel_qr_col_f32(pcol, ldp, cols, jb, tau, t_out, ldt, work);
    if (rows > jb) {
        const size_t rem = rows - jb;
        float *w = work;
        float *z = work + jb * rem;
        for (size_t i = 0u; i < jb; i++) {
            const float *vi = pcol + i * ldp;
            for (size_t c = 0u; c < rem; c++) {
                const float *cc = pcol + (jb + c) * ldp;
                w[i * rem + c] =
                    cc[i] +
                    eig_dot_f32(vi + i + 1u, cc + i + 1u, cols - i - 1u);
            }
        }
        for (size_t i = 0u; i < jb; i++) {
            for (size_t c = 0u; c < rem; c++) {
                float sum = 0.0f;
                for (size_t p = 0u; p <= i; p++) {
                    sum += t_out[p * ldt + i] * w[p * rem + c];
                }
                z[i * rem + c] = sum;
            }
        }
        for (size_t c = 0u; c < rem; c++) {
            float *cc = pcol + (jb + c) * ldp;
            for (size_t i = 0u; i < jb; i++) {
                const float zv = -z[i * rem + c];
                const float *vi = pcol + i * ldp;
                cc[i] += zv;
                eig_axpy_f32(zv, vi + i + 1u, cc + i + 1u, cols - i - 1u);
            }
        }
    }
    if (l_out != NULL) {
        for (size_t r = 0u; r < rows; r++) {
            float *lr = l_out + r * ldl;
            const size_t lim = r + 1u < jb ? r + 1u : jb;
            for (size_t c = 0u; c < lim; c++) {
                lr[c] = pcol[r * ldp + c];
            }
            for (size_t c = lim; c < jb; c++) {
                lr[c] = 0.0f;
            }
        }
    }
    if (v_out != NULL) {
        for (size_t r = 0u; r < cols; r++) {
            float *vr = v_out + r * ldv;
            for (size_t c = 0u; c < jb; c++) {
                if (r > c) {
                    vr[c] = pcol[c * ldp + r];
                } else if (r == c) {
                    vr[c] = 1.0f;
                } else {
                    vr[c] = 0.0f;
                }
            }
        }
    }
    free(pcol);
    free(tau);
    free(work);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Exact Givens, 2x2 Symmetric Solver, Implicit Wilkinson QR (STEQR), and
// Bottom-Up Gu-Eisenstat Tridiagonal Divide-and-Conquer (STEDC)
// ---------------------------------------------------------------------------

static inline void eig_givens_f64(double f, double g, double *c, double *s,
                                  double *r)
{
    if (g == 0.0) {
        *c = 1.0;
        *s = 0.0;
        *r = f;
    } else if (f == 0.0) {
        *c = 0.0;
        *s = g >= 0.0 ? 1.0 : -1.0;
        *r = fabs(g);
    } else {
        double h = hypot(f, g);
        double sgn = f >= 0.0 ? 1.0 : -1.0;
        *c = fabs(f) / h;
        *s = sgn * g / h;
        *r = sgn * h;
    }
}

static void eig_sym2x2_f64(double a, double b, double c, double *rt1,
                           double *rt2, double *cs1, double *sn1)
{
    if (b == 0.0) {
        if (a <= c) {
            *rt1 = a;
            *rt2 = c;
            *cs1 = 1.0;
            *sn1 = 0.0;
        } else {
            *rt1 = c;
            *rt2 = a;
            *cs1 = 0.0;
            *sn1 = 1.0;
        }
        return;
    }
    const double sm = a + c;
    const double df = a - c;
    const double rt = hypot(df, 2.0 * b);
    double lam_lo, lam_hi;
    const double acmx = fabs(a) > fabs(c) ? a : c;
    const double acmn = fabs(a) > fabs(c) ? c : a;
    if (sm < 0.0) {
        lam_lo = 0.5 * (sm - rt);
        lam_hi = (acmx / lam_lo) * acmn - (b / lam_lo) * b;
    } else if (sm > 0.0) {
        lam_hi = 0.5 * (sm + rt);
        lam_lo = (acmx / lam_hi) * acmn - (b / lam_hi) * b;
    } else {
        lam_lo = -0.5 * rt;
        lam_hi = 0.5 * rt;
    }
    *rt1 = lam_lo;
    *rt2 = lam_hi;
    const double u1 = a - lam_lo;
    const double u2 = c - lam_lo;
    if (fabs(u1) >= fabs(u2)) {
        const double h = hypot(b, u1);
        *cs1 = -b / h;
        *sn1 = u1 / h;
    } else {
        const double h = hypot(u2, b);
        *cs1 = u2 / h;
        *sn1 = -b / h;
    }
}

// Implicit-shift Wilkinson QR for symmetric tridiagonal (d[0..n-1], e[0..n-2]).
// If compz != 0, overwrites z (n x n row-major, stride ldz) with orthonormal
// eigenvectors in columns. Sorts eigenvalues ascending.
static bm_status eig_steqr_f64(size_t n, double *d, double *e, double *z,
                               size_t ldz, int compz)
{
    if (compz) {
        for (size_t i = 0u; i < n; i++) {
            memset(z + i * ldz, 0, n * sizeof(double));
            z[i * ldz + i] = 1.0;
        }
    }
    if (n <= 1u) {
        return BM_OK;
    }
    if (n == 2u) {
        double r1, r2, cs, sn;
        eig_sym2x2_f64(d[0], e[0], d[1], &r1, &r2, &cs, &sn);
        d[0] = r1;
        d[1] = r2;
        if (compz) {
            z[0 * ldz + 0] = cs;
            z[1 * ldz + 0] = sn;
            z[0 * ldz + 1] = -sn;
            z[1 * ldz + 1] = cs;
        }
        return BM_OK;
    }

    const double eps = DBL_EPSILON;
    const double safmin = DBL_MIN / DBL_EPSILON;
    double anorm = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = fabs(d[i]);
        if (i + 1u < n) {
            v += fabs(e[i]);
        }
        if (i > 0u) {
            v += fabs(e[i - 1u]);
        }
        if (v > anorm) {
            anorm = v;
        }
    }
    if (anorm == 0.0) {
        return BM_OK;
    }

    // Exact power-of-2 scaling so QR never overflows or underflows.
    int exp_s = 0;
    double inv_scale = 1.0;
    if (anorm < 1e-60 || anorm > 1e60) {
        exp_s = ilogb(anorm);
        const double sc = ldexp(1.0, -exp_s);
        inv_scale = ldexp(1.0, exp_s);
        for (size_t i = 0u; i < n; i++) {
            d[i] *= sc;
        }
        for (size_t i = 0u; i + 1u < n; i++) {
            e[i] *= sc;
        }
    }

    const size_t max_iter = 40u * n;
    size_t iter = 0u;
    size_t m = n - 1u;
    while (m > 0u) {
        // Find smallest l <= m such that block l..m is unreduced.
        size_t l = m;
        while (l > 0u) {
            const double tst = fabs(e[l - 1u]);
            const double bound =
                eps * (fabs(d[l - 1u]) + fabs(d[l])) + safmin;
            if (tst <= bound) {
                e[l - 1u] = 0.0;
                break;
            }
            l--;
        }
        if (l == m) {
            m--;
            continue;
        }
        if (l + 1u == m) {
            double r1, r2, cs, sn;
            eig_sym2x2_f64(d[l], e[l], d[m], &r1, &r2, &cs, &sn);
            d[l] = r1;
            d[m] = r2;
            e[l] = 0.0;
            if (compz) {
                for (size_t r = 0u; r < n; r++) {
                    double zl = z[r * ldz + l];
                    double zm = z[r * ldz + m];
                    z[r * ldz + l] = cs * zl + sn * zm;
                    z[r * ldz + m] = -sn * zl + cs * zm;
                }
            }
            if (l == 0u) {
                break;
            }
            m = l - 1u;
            continue;
        }
        if (++iter > max_iter) {
            break;
        }

        // Wilkinson shift from bottom 2x2 block.
        double mu;
        if (fabs(e[m - 1u]) == 0.0) {
            mu = d[m];
        } else {
            double g = (d[m - 1u] - d[m]) / (2.0 * e[m - 1u]);
            double r = hypot(g, 1.0);
            mu = d[m] - e[m - 1u] / (g + copysign(r, g));
        }

        double p = d[l] - mu;
        double q = e[l];
        for (size_t i = l; i < m; i++) {
            double cs, sn, rr;
            eig_givens_f64(p, q, &cs, &sn, &rr);
            if (i > l) {
                e[i - 1u] = rr;
            }
            const double di = d[i];
            const double di1 = d[i + 1u];
            const double ei = e[i];
            const double t1 = cs * di + sn * ei;
            const double t2 = cs * ei + sn * di1;
            const double t3 = -sn * di + cs * ei;
            const double t4 = -sn * ei + cs * di1;
            d[i] = cs * t1 + sn * t2;
            d[i + 1u] = -sn * t3 + cs * t4;
            const double new_ei = -sn * t1 + cs * t2;
            e[i] = new_ei;
            if (i + 1u < m) {
                p = new_ei;
                q = sn * e[i + 1u];
                e[i + 1u] = cs * e[i + 1u];
            }
            if (compz) {
                for (size_t r = 0u; r < n; r++) {
                    double z0 = z[r * ldz + i];
                    double z1 = z[r * ldz + i + 1u];
                    z[r * ldz + i] = cs * z0 + sn * z1;
                    z[r * ldz + i + 1u] = -sn * z0 + cs * z1;
                }
            }
        }
    }

    if (exp_s != 0) {
        for (size_t i = 0u; i < n; i++) {
            d[i] *= inv_scale;
        }
    }

    // Selection/insertion sort ascending (n is small for compz, or O(n log n)
    // merge/heap sort if large).
    if (!compz && n > 64u) {
        // Heapsort ascending for large VALUES_ONLY vectors.
        for (size_t start = n / 2u; start > 0u; start--) {
            size_t root = start - 1u;
            while (2u * root + 1u < n) {
                size_t ch = 2u * root + 1u;
                if (ch + 1u < n && d[ch] < d[ch + 1u]) {
                    ch++;
                }
                if (d[root] < d[ch]) {
                    double tmp = d[root];
                    d[root] = d[ch];
                    d[ch] = tmp;
                    root = ch;
                } else {
                    break;
                }
            }
        }
        for (size_t end = n - 1u; end > 0u; end--) {
            double tmp = d[0];
            d[0] = d[end];
            d[end] = tmp;
            size_t root = 0u;
            while (2u * root + 1u < end) {
                size_t ch = 2u * root + 1u;
                if (ch + 1u < end && d[ch] < d[ch + 1u]) {
                    ch++;
                }
                if (d[root] < d[ch]) {
                    double t2 = d[root];
                    d[root] = d[ch];
                    d[ch] = t2;
                    root = ch;
                } else {
                    break;
                }
            }
        }
    } else {
        for (size_t i = 0u; i + 1u < n; i++) {
            size_t best = i;
            double vmin = d[i];
            for (size_t j = i + 1u; j < n; j++) {
                if (d[j] < vmin) {
                    vmin = d[j];
                    best = j;
                }
            }
            if (best != i) {
                d[best] = d[i];
                d[i] = vmin;
                if (compz) {
                    for (size_t r = 0u; r < n; r++) {
                        double tmp = z[r * ldz + i];
                        z[r * ldz + i] = z[r * ldz + best];
                        z[r * ldz + best] = tmp;
                    }
                }
            }
        }
    }
    return BM_OK;
}

// Shifted-origin Gu-Eisenstat secular root finder for symmetric rank-1 update:
//   f(lambda) = 1 + rho * sum_{j=0}^{k-1} z[j]^2 / (d[j] - lambda) = 0,
//   with rho > 0, d[0] < d[1] < ... < d[k-1], z[j] != 0.
// Outputs origin index *org_out (either i or i+1), shift *tau_out = lambda - d[org],
// and root *lam_out = d[org] + tau.
static void eig_secular_sym_root(size_t k, size_t i, double rho,
                                 const double *d, const double *z2,
                                 size_t *org_out, double *tau_out,
                                 double *lam_out)
{
    const double eps = DBL_EPSILON;
    if (i + 1u == k) {
        // Rightmost root in (d[k-1], d[k-1] + rho * sum z2)
        const size_t org = k - 1u;
        const double d_org = d[org];
        double zsum = 0.0;
        for (size_t j = 0u; j < k; j++) {
            zsum += z2[j];
        }
        double lo = 0.0;
        double hi = rho * zsum;
        if (hi <= 0.0) {
            *org_out = org;
            *tau_out = 0.0;
            *lam_out = d_org;
            return;
        }
        // Ensure f(hi) >= 0 (guaranteed since every d_j - (d_org + rho*zsum) <= -rho*zsum)
        double tau = 0.5 * hi;
        if (k == 1u) {
            tau = rho * z2[0];
            *org_out = org;
            *tau_out = tau;
            *lam_out = d_org + tau;
            return;
        }
        for (int it = 0; it < 64; it++) {
            double psi = 0.0;
            double dpsi = 0.0;
            for (size_t j = 0u; j < k; j++) {
                const double del = (d[j] - d_org) - tau;
                const double t = z2[j] / del;
                psi += t;
                dpsi += t / del;
            }
            psi *= rho;
            dpsi *= rho;
            const double f = 1.0 + psi;
            if (fabs(f) <= 8.0 * eps * (1.0 + fabs(psi)) ||
                (hi - lo) <= 4.0 * eps * fabs(tau)) {
                break;
            }
            if (f < 0.0) {
                lo = tau;
            } else {
                hi = tau;
            }
            const double a = -tau; // (d[org] - d_org) - tau < 0
            const double denom = f - a * dpsi;
            double tau_new;
            if (denom > 0.0) {
                tau_new = tau + (a * f) / denom;
            } else {
                tau_new = 0.5 * (lo + hi);
            }
            if (!isfinite(tau_new) || tau_new <= lo || tau_new >= hi) {
                tau_new = 0.5 * (lo + hi);
            }
            if (tau_new == tau) {
                break;
            }
            tau = tau_new;
        }
        *org_out = org;
        *tau_out = tau;
        *lam_out = d_org + tau;
        return;
    }

    // Interior root in (d[i], d[i+1]). Pick closer pole as origin.
    const double gap = d[i + 1u] - d[i];
    const double half = 0.5 * gap;
    double psi_mid = 0.0, phi_mid = 0.0;
    for (size_t j = 0u; j <= i; j++) {
        psi_mid += z2[j] / ((d[j] - d[i]) - half);
    }
    for (size_t j = i + 1u; j < k; j++) {
        phi_mid += z2[j] / ((d[j] - d[i]) - half);
    }
    const double f_mid = 1.0 + rho * (psi_mid + phi_mid);

    size_t org;
    double lo, hi, tau;
    if (f_mid >= 0.0) {
        org = i;
        lo = 0.0;
        hi = half;
        tau = 0.25 * gap;
    } else {
        org = i + 1u;
        lo = -half;
        hi = 0.0;
        tau = -0.25 * gap;
    }
    const double d_org = d[org];

    for (int it = 0; it < 64; it++) {
        double psi = 0.0, dpsi = 0.0;
        double phi = 0.0, dphi = 0.0;
        for (size_t j = 0u; j <= i; j++) {
            const double del = (d[j] - d_org) - tau;
            const double t = z2[j] / del;
            psi += t;
            dpsi += t / del;
        }
        for (size_t j = i + 1u; j < k; j++) {
            const double del = (d[j] - d_org) - tau;
            const double t = z2[j] / del;
            phi += t;
            dphi += t / del;
        }
        psi *= rho;
        dpsi *= rho;
        phi *= rho;
        dphi *= rho;
        const double f = 1.0 + psi + phi;
        const double df = dpsi + dphi;
        if (fabs(f) <= 8.0 * eps * (1.0 + fabs(psi) + fabs(phi)) ||
            (hi - lo) <= 4.0 * eps * fabs(tau)) {
            break;
        }
        if (f < 0.0) {
            lo = tau;
        } else {
            hi = tau;
        }

        // 2-pole rational interpolation: c*eta^2 - B_neg*eta + a*b*f = 0
        const double a = (d[i] - d_org) - tau;
        const double b = (d[i + 1u] - d_org) - tau;
        const double c = f - a * dpsi - b * dphi;
        const double ab = a * b;
        const double b_neg = (a + b) * f - ab * df;
        const double abf = ab * f;
        double disc = b_neg * b_neg - 4.0 * c * abf;
        double eta;
        if (disc >= 0.0) {
            const double sq = sqrt(disc);
            if (b_neg >= 0.0) {
                eta = (b_neg + sq != 0.0) ? (2.0 * abf) / (b_neg + sq) : 0.0;
            } else if (c != 0.0) {
                eta = (b_neg - sq) / (2.0 * c);
            } else {
                eta = abf / b_neg;
            }
        } else {
            eta = 0.0;
        }
        double tau_new = tau + eta;
        if (!isfinite(tau_new) || tau_new <= lo || tau_new >= hi) {
            tau_new = 0.5 * (lo + hi);
        }
        if (tau_new == tau) {
            break;
        }
        tau = tau_new;
    }

    *org_out = org;
    *tau_out = tau;
    *lam_out = d_org + tau;
}

typedef struct {
    size_t k;
    double rho;
    const double *d;
    const double *z;
    const double *z2;
    size_t *org;
    double *tau;
    double *lam;
    double *zhat;
    double *u_sec_d;
    float *u_sec_f;
    uint32_t nthreads;
} eig_sec_sym_ctx;

static void eig_sec_sym_roots_part(void *vctx, uint32_t tid)
{
    eig_sec_sym_ctx *ctx = (eig_sec_sym_ctx *)vctx;
    const size_t i0 = (ctx->k * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t i1 = (ctx->k * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t i = i0; i < i1; i++) {
        eig_secular_sym_root(ctx->k, i, ctx->rho, ctx->d, ctx->z2,
                             &ctx->org[i], &ctx->tau[i], &ctx->lam[i]);
    }
}

static void eig_sec_sym_zhat_part(void *vctx, uint32_t tid)
{
    eig_sec_sym_ctx *ctx = (eig_sec_sym_ctx *)vctx;
    const size_t k = ctx->k;
    const size_t j0 = (k * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t j1 = (k * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t j = j0; j < j1; j++) {
        const double dj = ctx->d[j];
        const double del_jj = (dj - ctx->d[ctx->org[j]]) - ctx->tau[j];
        double prod = (-del_jj) / ctx->rho;
        int exp_acc = 0;
        if (prod <= 0.0 || !isfinite(prod)) {
            ctx->zhat[j] = 0.0;
            continue;
        }
        for (size_t i = 0u; i < k; i++) {
            if (i == j) {
                continue;
            }
            const double del_ij = (dj - ctx->d[ctx->org[i]]) - ctx->tau[i];
            const double ratio = del_ij / (dj - ctx->d[i]);
            prod *= ratio;
            if (prod > 1e100 || prod < 1e-100) {
                int e = 0;
                prod = frexp(prod, &e);
                exp_acc += e;
            }
        }
        const double val = ldexp(prod, exp_acc);
        ctx->zhat[j] =
            (val > 0.0 && isfinite(val)) ? copysign(sqrt(val), ctx->z[j]) : 0.0;
    }
}

static void eig_sec_sym_vecs_part(void *vctx, uint32_t tid)
{
    eig_sec_sym_ctx *ctx = (eig_sec_sym_ctx *)vctx;
    const size_t k = ctx->k;
    const size_t i0 = (k * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t i1 = (k * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t i = i0; i < i1; i++) {
        const double d_org = ctx->d[ctx->org[i]];
        const double ti = ctx->tau[i];
        double scale = 0.0;
        double ssq = 1.0;
        for (size_t j = 0u; j < k; j++) {
            const double del = (ctx->d[j] - d_org) - ti;
            const double v = ctx->zhat[j] / del;
            const double av = fabs(v);
            if (av != 0.0) {
                if (scale < av) {
                    double r = scale / av;
                    ssq = 1.0 + ssq * r * r;
                    scale = av;
                } else {
                    double r = av / scale;
                    ssq += r * r;
                }
            }
        }
        const double inv_nrm =
            (scale > 0.0) ? (1.0 / (scale * sqrt(ssq))) : 0.0;
        if (ctx->u_sec_d != NULL) {
            for (size_t j = 0u; j < k; j++) {
                const double del = (ctx->d[j] - d_org) - ti;
                ctx->u_sec_d[j * k + i] = (ctx->zhat[j] / del) * inv_nrm;
            }
        } else {
            for (size_t j = 0u; j < k; j++) {
                const double del = (ctx->d[j] - d_org) - ti;
                ctx->u_sec_f[j * k + i] =
                    (float)((ctx->zhat[j] / del) * inv_nrm);
            }
        }
    }
}

typedef struct {
    size_t n1, n, k, k_top, k_bot, ldq, ldw;
    const size_t *left_p, *left_c, *right_p, *right_c;
    const size_t *top_src, *bot_src;
    const uint8_t *src_is_u;
    const size_t *src_col;
    const double *q_d;
    double *qw_d, *qt_d, *qb_d, *qnew_d, *qout_d;
    const float *q_f;
    float *qw_f, *qt_f, *qb_f, *qnew_f, *qout_f;
    uint32_t nthreads;
} eig_stedc_copy_ctx;

static void eig_stedc_gather_qwork_part(void *vctx, uint32_t tid)
{
    eig_stedc_copy_ctx *ctx = (eig_stedc_copy_ctx *)vctx;
    const size_t r0 = (ctx->n * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t r1 = (ctx->n * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    const size_t n1 = ctx->n1;
    const size_t n2 = ctx->n - n1;
    if (ctx->qw_d != NULL) {
        for (size_t r = r0; r < r1; r++) {
            double *wr = ctx->qw_d + r * ctx->ldw;
            const double *qr = ctx->q_d + r * ctx->ldq;
            memset(wr, 0, ctx->n * sizeof(double));
            if (r < n1) {
                for (size_t i = 0u; i < n1; i++) {
                    wr[ctx->left_p[i]] = qr[ctx->left_c[i]];
                }
            } else {
                for (size_t i = 0u; i < n2; i++) {
                    wr[ctx->right_p[i]] = qr[ctx->right_c[i]];
                }
            }
        }
    } else {
        for (size_t r = r0; r < r1; r++) {
            float *wr = ctx->qw_f + r * ctx->ldw;
            const float *qr = ctx->q_f + r * ctx->ldq;
            memset(wr, 0, ctx->n * sizeof(float));
            if (r < n1) {
                for (size_t i = 0u; i < n1; i++) {
                    wr[ctx->left_p[i]] = qr[ctx->left_c[i]];
                }
            } else {
                for (size_t i = 0u; i < n2; i++) {
                    wr[ctx->right_p[i]] = qr[ctx->right_c[i]];
                }
            }
        }
    }
}

static void eig_stedc_pack_qtb_part(void *vctx, uint32_t tid)
{
    eig_stedc_copy_ctx *ctx = (eig_stedc_copy_ctx *)vctx;
    const size_t r0 = (ctx->n * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t r1 = (ctx->n * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    const size_t n1 = ctx->n1;
    if (ctx->qw_d != NULL) {
        for (size_t r = r0; r < r1; r++) {
            const double *wr = ctx->qw_d + r * ctx->ldw;
            if (r < n1) {
                if (ctx->k_top > 0u) {
                    double *dst = ctx->qt_d + r * ctx->k_top;
                    for (size_t p = 0u; p < ctx->k_top; p++) {
                        dst[p] = wr[ctx->top_src[p]];
                    }
                }
            } else {
                if (ctx->k_bot > 0u) {
                    double *dst = ctx->qb_d + (r - n1) * ctx->k_bot;
                    for (size_t p = 0u; p < ctx->k_bot; p++) {
                        dst[p] = wr[ctx->bot_src[p]];
                    }
                }
            }
        }
    } else {
        for (size_t r = r0; r < r1; r++) {
            const float *wr = ctx->qw_f + r * ctx->ldw;
            if (r < n1) {
                if (ctx->k_top > 0u) {
                    float *dst = ctx->qt_f + r * ctx->k_top;
                    for (size_t p = 0u; p < ctx->k_top; p++) {
                        dst[p] = wr[ctx->top_src[p]];
                    }
                }
            } else {
                if (ctx->k_bot > 0u) {
                    float *dst = ctx->qb_f + (r - n1) * ctx->k_bot;
                    for (size_t p = 0u; p < ctx->k_bot; p++) {
                        dst[p] = wr[ctx->bot_src[p]];
                    }
                }
            }
        }
    }
}

static void eig_stedc_scatter_q_part(void *vctx, uint32_t tid)
{
    eig_stedc_copy_ctx *ctx = (eig_stedc_copy_ctx *)vctx;
    const size_t r0 = (ctx->n * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t r1 = (ctx->n * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    if (ctx->qout_d != NULL) {
        for (size_t r = r0; r < r1; r++) {
            double *qr = ctx->qout_d + r * ctx->ldq;
            const double *unew_r = ctx->qnew_d + r * ctx->k;
            const double *work_r = ctx->qw_d + r * ctx->ldw;
            for (size_t c = 0u; c < ctx->n; c++) {
                qr[c] = ctx->src_is_u[c] ? unew_r[ctx->src_col[c]]
                                         : work_r[ctx->src_col[c]];
            }
        }
    } else {
        for (size_t r = r0; r < r1; r++) {
            float *qr = ctx->qout_f + r * ctx->ldq;
            const float *unew_r = ctx->qnew_f + r * ctx->k;
            const float *work_r = ctx->qw_f + r * ctx->ldw;
            for (size_t c = 0u; c < ctx->n; c++) {
                qr[c] = ctx->src_is_u[c] ? unew_r[ctx->src_col[c]]
                                         : work_r[ctx->src_col[c]];
            }
        }
    }
}

// Merge two adjacent solved tridiagonal subproblems [0..m-1] and [m..n-1]
// inside global n_tot matrix Q (row-major, offset row0, col0, stride ldq).
// Subproblem size is n = n1 + n2, coupled by off-diagonal beta.
static bm_status eig_stedc_merge_f64(size_t n1, size_t n2, double beta,
                                     double *d, double *q, size_t ldq,
                                     uint32_t threads)
{
    const size_t n = n1 + n2;
    if (beta == 0.0) {
        // Pure sorted merge of two disjoint blocks.
        double *d_tmp = (double *)eig_alloc(n * sizeof(double));
        double *q_tmp = (double *)eig_alloc(n * n * sizeof(double));
        if (d_tmp == NULL || q_tmp == NULL) {
            free(d_tmp);
            free(q_tmp);
            return BM_ERR_MEMORY;
        }
        size_t i1 = 0u, i2 = 0u, dst = 0u;
        while (i1 < n1 && i2 < n2) {
            if (d[i1] <= d[n1 + i2]) {
                d_tmp[dst] = d[i1];
                for (size_t r = 0u; r < n1; r++) {
                    q_tmp[r * n + dst] = q[r * ldq + i1];
                }
                for (size_t r = n1; r < n; r++) {
                    q_tmp[r * n + dst] = 0.0;
                }
                i1++;
            } else {
                d_tmp[dst] = d[n1 + i2];
                for (size_t r = 0u; r < n1; r++) {
                    q_tmp[r * n + dst] = 0.0;
                }
                for (size_t r = n1; r < n; r++) {
                    q_tmp[r * n + dst] = q[r * ldq + (n1 + i2)];
                }
                i2++;
            }
            dst++;
        }
        while (i1 < n1) {
            d_tmp[dst] = d[i1];
            for (size_t r = 0u; r < n1; r++) {
                q_tmp[r * n + dst] = q[r * ldq + i1];
            }
            for (size_t r = n1; r < n; r++) {
                q_tmp[r * n + dst] = 0.0;
            }
            i1++;
            dst++;
        }
        while (i2 < n2) {
            d_tmp[dst] = d[n1 + i2];
            for (size_t r = 0u; r < n1; r++) {
                q_tmp[r * n + dst] = 0.0;
            }
            for (size_t r = n1; r < n; r++) {
                q_tmp[r * n + dst] = q[r * ldq + (n1 + i2)];
            }
            i2++;
            dst++;
        }
        memcpy(d, d_tmp, n * sizeof(double));
        for (size_t r = 0u; r < n; r++) {
            memcpy(q + r * ldq, q_tmp + r * n, n * sizeof(double));
        }
        free(d_tmp);
        free(q_tmp);
        return BM_OK;
    }

    const double rho_raw = fabs(beta);
    const double sgn = beta >= 0.0 ? 1.0 : -1.0;

    // 1. Build z = [sgn * Q1[n1-1, :]; Q2[0, :]] and merge-sort (d, z) ascending.
    double *d_srt = (double *)eig_alloc(n * sizeof(double));
    double *z_srt = (double *)eig_alloc(n * sizeof(double));
    size_t *orig_col = (size_t *)eig_alloc(n * sizeof(size_t));
    uint8_t *ctype = (uint8_t *)eig_alloc(n * sizeof(uint8_t)); // 0=left, 1=right, 2=dense, 3=deflated
    if (d_srt == NULL || z_srt == NULL || orig_col == NULL || ctype == NULL) {
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        return BM_ERR_MEMORY;
    }
    {
        size_t i1 = 0u, i2 = 0u, p = 0u;
        const double *q1_last = q + (n1 - 1u) * ldq;
        const double *q2_first = q + n1 * ldq + n1;
        while (i1 < n1 && i2 < n2) {
            if (d[i1] <= d[n1 + i2]) {
                d_srt[p] = d[i1];
                z_srt[p] = sgn * q1_last[i1];
                orig_col[p] = i1;
                ctype[p] = 0u;
                i1++;
            } else {
                d_srt[p] = d[n1 + i2];
                z_srt[p] = q2_first[i2];
                orig_col[p] = n1 + i2;
                ctype[p] = 1u;
                i2++;
            }
            p++;
        }
        while (i1 < n1) {
            d_srt[p] = d[i1];
            z_srt[p] = sgn * q1_last[i1];
            orig_col[p] = i1;
            ctype[p] = 0u;
            i1++;
            p++;
        }
        while (i2 < n2) {
            d_srt[p] = d[n1 + i2];
            z_srt[p] = q2_first[i2];
            orig_col[p] = n1 + i2;
            ctype[p] = 1u;
            i2++;
            p++;
        }
    }

    const double znrm = eig_nrm2_f64(z_srt, n);
    double rho = rho_raw * znrm * znrm;
    if (znrm > 0.0) {
        eig_scal_f64(1.0 / znrm, z_srt, n);
    }

    double dmax = fabs(d_srt[0]) > fabs(d_srt[n - 1u]) ? fabs(d_srt[0])
                                                       : fabs(d_srt[n - 1u]);
    const double d_scale = dmax > rho ? dmax : rho;
    const double tol = 8.0 * DBL_EPSILON * d_scale;

    // Gather sorted Q columns into row-major padded q_work (n x ldw).
    const size_t ldw = pad_stride_f64(n);
    size_t qw_bytes = 0u;
    double *q_work =
        (double *)eig_scratch_acquire(n * ldw * sizeof(double), &qw_bytes);
    size_t *left_p = (size_t *)eig_alloc(n * sizeof(size_t));
    size_t *left_c = (size_t *)eig_alloc(n * sizeof(size_t));
    if (q_work == NULL || left_p == NULL || left_c == NULL) {
        eig_scratch_release(q_work, qw_bytes);
        free(left_p);
        free(left_c);
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        return BM_ERR_MEMORY;
    }
    size_t *right_p = left_p + n1;
    size_t *right_c = left_c + n1;
    {
        size_t il = 0u, ir = 0u;
        for (size_t p = 0u; p < n; p++) {
            if (ctype[p] == 0u) {
                left_p[il] = p;
                left_c[il] = orig_col[p];
                il++;
            } else {
                right_p[ir] = p;
                right_c[ir] = orig_col[p];
                ir++;
            }
        }
    }
    const uint32_t copy_th =
        (n >= 256u && threads != 1u) ? eig_clamp_threads(threads, 10u) : 1u;
    eig_stedc_copy_ctx cctx = {
        .n1 = n1,
        .n = n,
        .ldq = ldq,
        .ldw = ldw,
        .left_p = left_p,
        .left_c = left_c,
        .right_p = right_p,
        .right_c = right_c,
        .q_d = q,
        .qw_d = q_work,
        .nthreads = copy_th,
    };
    if (copy_th > 1u) {
        bm_sme_pool_run(eig_stedc_gather_qwork_part, &cctx, copy_th);
    } else {
        eig_stedc_gather_qwork_part(&cctx, 0u);
    }
    free(left_p);
    free(left_c);

    // 2. Exact Gu-Eisenstat / DLAED2 Deflation.
    size_t k = 0u;
    size_t *undef_idx = (size_t *)eig_alloc(n * sizeof(size_t));
    size_t *def_idx = (size_t *)eig_alloc(n * sizeof(size_t));
    size_t n_def = 0u;
    if (undef_idx == NULL || def_idx == NULL) {
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        eig_scratch_release(q_work, qw_bytes);
        free(undef_idx);
        free(def_idx);
        return BM_ERR_MEMORY;
    }

    size_t pj = SIZE_MAX;
    for (size_t j = 0u; j < n; j++) {
        if (rho * fabs(z_srt[j]) <= tol) {
            def_idx[n_def++] = j;
            continue;
        }
        if (pj == SIZE_MAX) {
            pj = j;
            continue;
        }
        // Check close eigenvalues d_srt[j] - d_srt[pj].
        const double z_pj = z_srt[pj];
        const double z_j = z_srt[j];
        const double r = hypot(z_pj, z_j);
        const double cs = z_j / r;
        const double sn = -z_pj / r;
        const double tau_rot = cs * sn * (d_srt[j] - d_srt[pj]);
        if (fabs(tau_rot) <= tol) {
            // Deflate pj into j with Givens rotation on columns (pj, j).
            z_srt[pj] = 0.0;
            z_srt[j] = r;
            const double d_pj_new =
                cs * cs * d_srt[pj] + sn * sn * d_srt[j];
            const double d_j_new =
                sn * sn * d_srt[pj] + cs * cs * d_srt[j];
            d_srt[pj] = d_pj_new;
            d_srt[j] = d_j_new;
            const uint8_t tp = ctype[pj];
            const uint8_t tj = ctype[j];
            size_t r0 = 0u, r1 = n;
            if (tp == 0u && tj == 0u) {
                r1 = n1;
            } else if (tp == 1u && tj == 1u) {
                r0 = n1;
            } else {
                ctype[pj] = 2u;
                ctype[j] = 2u;
            }
            for (size_t row = r0; row < r1; row++) {
                double vp = q_work[row * ldw + pj];
                double vj = q_work[row * ldw + j];
                q_work[row * ldw + pj] = cs * vp + sn * vj;
                q_work[row * ldw + j] = -sn * vp + cs * vj;
            }
            def_idx[n_def++] = pj;
            pj = j;
        } else {
            undef_idx[k++] = pj;
            pj = j;
        }
    }
    if (pj != SIZE_MAX) {
        undef_idx[k++] = pj;
    }

    // 3. If all deflated, just sort & copy back.
    if (k == 0u) {
        // q_work already holds eigenvectors for d_srt; sort by d_srt.
        for (size_t i = 0u; i < n; i++) {
            d[i] = d_srt[i];
        }
        // Simple insertion sort of indices (already nearly sorted).
        size_t *perm = orig_col;
        for (size_t i = 0u; i < n; i++) {
            perm[i] = i;
        }
        for (size_t i = 1u; i < n; i++) {
            size_t key = perm[i];
            double dv = d_srt[key];
            size_t j = i;
            while (j > 0u && d_srt[perm[j - 1u]] > dv) {
                perm[j] = perm[j - 1u];
                j--;
            }
            perm[j] = key;
        }
        for (size_t i = 0u; i < n; i++) {
            d[i] = d_srt[perm[i]];
        }
        for (size_t r = 0u; r < n; r++) {
            double *qr = q + r * ldq;
            const double *wr = q_work + r * ldw;
            for (size_t i = 0u; i < n; i++) {
                qr[i] = wr[perm[i]];
            }
        }
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        eig_scratch_release(q_work, qw_bytes);
        free(undef_idx);
        free(def_idx);
        return BM_OK;
    }

    // 4. Solve secular in sorted order, then pack block-sparse GEMMs row-major!
    double *d_u = (double *)eig_alloc(k * sizeof(double));
    double *z_u = (double *)eig_alloc(k * sizeof(double));
    double *z2_u = (double *)eig_alloc(k * sizeof(double));
    size_t *org_u = (size_t *)eig_alloc(k * sizeof(size_t));
    double *tau_u = (double *)eig_alloc(k * sizeof(double));
    double *lam_u = (double *)eig_alloc(k * sizeof(double));
    double *zhat_u = (double *)eig_alloc(k * sizeof(double));
    size_t usec_bytes = 0u;
    double *u_sec =
        (double *)eig_scratch_acquire(k * k * sizeof(double), &usec_bytes);
    if (d_u == NULL || z_u == NULL || z2_u == NULL || org_u == NULL ||
        tau_u == NULL || lam_u == NULL || zhat_u == NULL || u_sec == NULL) {
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        eig_scratch_release(q_work, qw_bytes);
        free(undef_idx);
        free(def_idx);
        free(d_u);
        free(z_u);
        free(z2_u);
        free(org_u);
        free(tau_u);
        free(lam_u);
        free(zhat_u);
        eig_scratch_release(u_sec, usec_bytes);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < k; i++) {
        const size_t idx = undef_idx[i];
        d_u[i] = d_srt[idx];
        z_u[i] = z_srt[idx];
        z2_u[i] = z_u[i] * z_u[i];
    }

    const uint32_t sec_th =
        (k >= 128u && threads != 1u) ? eig_clamp_threads(threads, 10u) : 1u;
    eig_sec_sym_ctx sctx = {
        .k = k,
        .rho = rho,
        .d = d_u,
        .z = z_u,
        .z2 = z2_u,
        .org = org_u,
        .tau = tau_u,
        .lam = lam_u,
        .zhat = zhat_u,
        .u_sec_d = u_sec,
        .u_sec_f = NULL,
        .nthreads = sec_th,
    };
    if (sec_th > 1u) {
        bm_sme_pool_run(eig_sec_sym_roots_part, &sctx, sec_th);
        bm_sme_pool_run(eig_sec_sym_zhat_part, &sctx, sec_th);
        bm_sme_pool_run(eig_sec_sym_vecs_part, &sctx, sec_th);
    } else {
        eig_sec_sym_roots_part(&sctx, 0u);
        eig_sec_sym_zhat_part(&sctx, 0u);
        eig_sec_sym_vecs_part(&sctx, 0u);
    }

    // 5. Partition undeflated indices into [left (0), dense (2), right (1)].
    size_t c_left = 0u, c_dense = 0u, c_right = 0u;
    for (size_t i = 0u; i < k; i++) {
        uint8_t t = ctype[undef_idx[i]];
        if (t == 0u) {
            c_left++;
        } else if (t == 2u) {
            c_dense++;
        } else {
            c_right++;
        }
    }
    const size_t k_top = c_left + c_dense;
    const size_t k_bot = c_dense + c_right;
    const size_t e_qt = align_up_sz(n1 * k_top, 16u);
    const size_t e_ut = align_up_sz(k_top * k, 16u);
    const size_t e_qb = align_up_sz(n2 * k_bot, 16u);
    const size_t e_ub = align_up_sz(k_bot * k, 16u);
    const size_t e_qn = align_up_sz(n * k, 16u);
    size_t gm_bytes = 0u;
    double *gm_buf = (double *)eig_scratch_acquire(
        (e_qt + e_ut + e_qb + e_ub + e_qn) * sizeof(double), &gm_bytes);
    size_t *top_src = (size_t *)eig_alloc((k_top + k_bot + 2u) * sizeof(size_t));
    if (gm_buf == NULL || top_src == NULL) {
        eig_scratch_release(gm_buf, gm_bytes);
        free(top_src);
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        eig_scratch_release(q_work, qw_bytes);
        free(undef_idx);
        free(def_idx);
        free(d_u);
        free(z_u);
        free(z2_u);
        free(org_u);
        free(tau_u);
        free(lam_u);
        free(zhat_u);
        eig_scratch_release(u_sec, usec_bytes);
        return BM_ERR_MEMORY;
    }
    double *q_top = gm_buf;
    double *u_top = q_top + e_qt;
    double *q_bot = u_top + e_ut;
    double *u_bot = q_bot + e_qb;
    double *q_new = u_bot + e_ub;
    size_t *bot_src = top_src + k_top + 1u;

    {
        size_t pt = 0u, pb = 0u;
        for (size_t i = 0u; i < k; i++) {
            const size_t idx = undef_idx[i];
            if (ctype[idx] == 0u) {
                top_src[pt] = idx;
                memcpy(u_top + pt * k, u_sec + i * k, k * sizeof(double));
                pt++;
            }
        }
        for (size_t i = 0u; i < k; i++) {
            const size_t idx = undef_idx[i];
            if (ctype[idx] == 2u) {
                top_src[pt] = idx;
                memcpy(u_top + pt * k, u_sec + i * k, k * sizeof(double));
                pt++;
                bot_src[pb] = idx;
                memcpy(u_bot + pb * k, u_sec + i * k, k * sizeof(double));
                pb++;
            }
        }
        for (size_t i = 0u; i < k; i++) {
            const size_t idx = undef_idx[i];
            if (ctype[idx] == 1u) {
                bot_src[pb] = idx;
                memcpy(u_bot + pb * k, u_sec + i * k, k * sizeof(double));
                pb++;
            }
        }
    }
    cctx.k_top = k_top;
    cctx.k_bot = k_bot;
    cctx.top_src = top_src;
    cctx.bot_src = bot_src;
    cctx.qt_d = q_top;
    cctx.qb_d = q_bot;
    if (copy_th > 1u) {
        bm_sme_pool_run(eig_stedc_pack_qtb_part, &cctx, copy_th);
    } else {
        eig_stedc_pack_qtb_part(&cctx, 0u);
    }
    free(top_src);
    eig_scratch_release(u_sec, usec_bytes);
    u_sec = NULL;

    bm_status st = BM_OK;
    if (k_top > 0u) {
        st = eig_gemm_f64(0, 0, n1, k, k_top, q_top, k_top, u_top, k, q_new, k,
                          0, threads);
    } else {
        memset(q_new, 0, n1 * k * sizeof(double));
    }
    if (st == BM_OK && k_bot > 0u) {
        st = eig_gemm_f64(0, 0, n2, k, k_bot, q_bot, k_bot, u_bot, k,
                          q_new + n1 * k, k, 0, threads);
    } else if (st == BM_OK) {
        memset(q_new + n1 * k, 0, n2 * k * sizeof(double));
    }
    if (st != BM_OK) {
        eig_scratch_release(gm_buf, gm_bytes);
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        eig_scratch_release(q_work, qw_bytes);
        free(undef_idx);
        free(def_idx);
        free(d_u);
        free(z_u);
        free(z2_u);
        free(org_u);
        free(tau_u);
        free(lam_u);
        free(zhat_u);
        return st;
    }

    // 6. Sort deflated indices by d_srt, then merge lam_u[0..k-1] and deflated
    //    into final ascending d[0..n-1] and Q (n x n, stride ldq).
    for (size_t i = 1u; i < n_def; i++) {
        size_t key = def_idx[i];
        double dv = d_srt[key];
        size_t j = i;
        while (j > 0u && d_srt[def_idx[j - 1u]] > dv) {
            def_idx[j] = def_idx[j - 1u];
            j--;
        }
        def_idx[j] = key;
    }

    {
        size_t iu = 0u, id = 0u, dst = 0u;
        uint8_t *src_is_u = ctype;
        size_t *src_col = orig_col;
        while (iu < k && id < n_def) {
            if (lam_u[iu] <= d_srt[def_idx[id]]) {
                d[dst] = lam_u[iu];
                src_is_u[dst] = 1u;
                src_col[dst] = iu;
                iu++;
            } else {
                d[dst] = d_srt[def_idx[id]];
                src_is_u[dst] = 0u;
                src_col[dst] = def_idx[id];
                id++;
            }
            dst++;
        }
        while (iu < k) {
            d[dst] = lam_u[iu];
            src_is_u[dst] = 1u;
            src_col[dst] = iu;
            iu++;
            dst++;
        }
        while (id < n_def) {
            d[dst] = d_srt[def_idx[id]];
            src_is_u[dst] = 0u;
            src_col[dst] = def_idx[id];
            id++;
            dst++;
        }
        cctx.k = k;
        cctx.src_is_u = src_is_u;
        cctx.src_col = src_col;
        cctx.qnew_d = q_new;
        cctx.qout_d = q;
        if (copy_th > 1u) {
            bm_sme_pool_run(eig_stedc_scatter_q_part, &cctx, copy_th);
        } else {
            eig_stedc_scatter_q_part(&cctx, 0u);
        }
    }

    eig_scratch_release(gm_buf, gm_bytes);
    free(d_srt);
    free(z_srt);
    free(orig_col);
    free(ctype);
    eig_scratch_release(q_work, qw_bytes);
    free(undef_idx);
    free(def_idx);
    free(d_u);
    free(z_u);
    free(z2_u);
    free(org_u);
    free(tau_u);
    free(lam_u);
    free(zhat_u);
    return BM_OK;
}

typedef struct {
    size_t n_leaves;
    const size_t *leaf_off;
    double *d;
    double *e;
    double *z_d;
    float *z_f;
    size_t ldz;
    uint32_t nthreads;
    _Atomic int err;
} eig_stedc_leaf_ctx;

static void eig_stedc_leaf_part(void *vctx, uint32_t tid)
{
    eig_stedc_leaf_ctx *ctx = (eig_stedc_leaf_ctx *)vctx;
    const size_t l0 = (ctx->n_leaves * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t l1 =
        (ctx->n_leaves * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t li = l0; li < l1; li++) {
        const size_t off = ctx->leaf_off[li];
        const size_t len = ctx->leaf_off[li + 1u] - off;
        if (ctx->z_d != NULL) {
            bm_status st = eig_steqr_f64(len, ctx->d + off, ctx->e + off,
                                         ctx->z_d + off * ctx->ldz + off,
                                         ctx->ldz, 1);
            if (st != BM_OK) {
                atomic_store_explicit(&ctx->err, (int)st, memory_order_relaxed);
            }
        } else {
            double zloc[32 * 32];
            bm_status st =
                eig_steqr_f64(len, ctx->d + off, ctx->e + off, zloc, len, 1);
            if (st != BM_OK) {
                atomic_store_explicit(&ctx->err, (int)st, memory_order_relaxed);
                continue;
            }
            for (size_t r = 0u; r < len; r++) {
                float *dst = ctx->z_f + (off + r) * ctx->ldz + off;
                const double *src = zloc + r * len;
                for (size_t c = 0u; c < len; c++) {
                    dst[c] = (float)src[c];
                }
            }
        }
    }
}

typedef struct {
    size_t n_pairs;
    const size_t *off_a;
    const size_t *len_a;
    const size_t *len_b;
    const double *betas;
    double *d;
    double *z_d;
    float *z_f;
    size_t ldz;
    uint32_t nthreads;
    _Atomic int err;
} eig_stedc_par_merge_ctx;

static bm_status eig_stedc_merge_f32(size_t n1, size_t n2, double beta,
                                     double *d, float *q, size_t ldq,
                                     uint32_t threads,
                                     bm_eigen_gemm_f32_cb gemm_cb,
                                     void *gemm_ctx);

static void eig_stedc_par_merge_part(void *vctx, uint32_t tid)
{
    eig_stedc_par_merge_ctx *ctx = (eig_stedc_par_merge_ctx *)vctx;
    const size_t p0 = (ctx->n_pairs * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t p1 =
        (ctx->n_pairs * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t p = p0; p < p1; p++) {
        const size_t off = ctx->off_a[p];
        bm_status st;
        if (ctx->z_d != NULL) {
            st = eig_stedc_merge_f64(ctx->len_a[p], ctx->len_b[p],
                                     ctx->betas[p], ctx->d + off,
                                     ctx->z_d + off * ctx->ldz + off, ctx->ldz,
                                     1u);
        } else {
            st = eig_stedc_merge_f32(ctx->len_a[p], ctx->len_b[p],
                                     ctx->betas[p], ctx->d + off,
                                     ctx->z_f + off * ctx->ldz + off, ctx->ldz,
                                     1u, NULL, NULL);
        }
        if (st != BM_OK) {
            atomic_store_explicit(&ctx->err, (int)st, memory_order_relaxed);
        }
    }
}

// FP32 STEDC merge with double-precision secular solver + Loewner reconstruction
// and FP32 SME2 / GPU GEMM tree merges.
static bm_status eig_stedc_merge_f32(size_t n1, size_t n2, double beta,
                                     double *d, float *q, size_t ldq,
                                     uint32_t threads,
                                     bm_eigen_gemm_f32_cb gemm_cb,
                                     void *gemm_ctx)
{
    const size_t n = n1 + n2;
    if (beta == 0.0) {
        double *d_tmp = (double *)eig_alloc(n * sizeof(double));
        float *q_tmp = (float *)eig_alloc(n * n * sizeof(float));
        if (d_tmp == NULL || q_tmp == NULL) {
            free(d_tmp);
            free(q_tmp);
            return BM_ERR_MEMORY;
        }
        size_t i1 = 0u, i2 = 0u, dst = 0u;
        while (i1 < n1 && i2 < n2) {
            if (d[i1] <= d[n1 + i2]) {
                d_tmp[dst] = d[i1];
                for (size_t r = 0u; r < n1; r++) {
                    q_tmp[r * n + dst] = q[r * ldq + i1];
                }
                for (size_t r = n1; r < n; r++) {
                    q_tmp[r * n + dst] = 0.0f;
                }
                i1++;
            } else {
                d_tmp[dst] = d[n1 + i2];
                for (size_t r = 0u; r < n1; r++) {
                    q_tmp[r * n + dst] = 0.0f;
                }
                for (size_t r = n1; r < n; r++) {
                    q_tmp[r * n + dst] = q[r * ldq + (n1 + i2)];
                }
                i2++;
            }
            dst++;
        }
        while (i1 < n1) {
            d_tmp[dst] = d[i1];
            for (size_t r = 0u; r < n1; r++) {
                q_tmp[r * n + dst] = q[r * ldq + i1];
            }
            for (size_t r = n1; r < n; r++) {
                q_tmp[r * n + dst] = 0.0f;
            }
            i1++;
            dst++;
        }
        while (i2 < n2) {
            d_tmp[dst] = d[n1 + i2];
            for (size_t r = 0u; r < n1; r++) {
                q_tmp[r * n + dst] = 0.0f;
            }
            for (size_t r = n1; r < n; r++) {
                q_tmp[r * n + dst] = q[r * ldq + (n1 + i2)];
            }
            i2++;
            dst++;
        }
        memcpy(d, d_tmp, n * sizeof(double));
        for (size_t r = 0u; r < n; r++) {
            memcpy(q + r * ldq, q_tmp + r * n, n * sizeof(float));
        }
        free(d_tmp);
        free(q_tmp);
        return BM_OK;
    }

    const double rho_raw = fabs(beta);
    const double sgn = beta >= 0.0 ? 1.0 : -1.0;

    double *d_srt = (double *)eig_alloc(n * sizeof(double));
    double *z_srt = (double *)eig_alloc(n * sizeof(double));
    size_t *orig_col = (size_t *)eig_alloc(n * sizeof(size_t));
    uint8_t *ctype = (uint8_t *)eig_alloc(n * sizeof(uint8_t));
    if (d_srt == NULL || z_srt == NULL || orig_col == NULL || ctype == NULL) {
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        return BM_ERR_MEMORY;
    }
    {
        size_t i1 = 0u, i2 = 0u, p = 0u;
        const float *q1_last = q + (n1 - 1u) * ldq;
        const float *q2_first = q + n1 * ldq + n1;
        while (i1 < n1 && i2 < n2) {
            if (d[i1] <= d[n1 + i2]) {
                d_srt[p] = d[i1];
                z_srt[p] = sgn * (double)q1_last[i1];
                orig_col[p] = i1;
                ctype[p] = 0u;
                i1++;
            } else {
                d_srt[p] = d[n1 + i2];
                z_srt[p] = (double)q2_first[i2];
                orig_col[p] = n1 + i2;
                ctype[p] = 1u;
                i2++;
            }
            p++;
        }
        while (i1 < n1) {
            d_srt[p] = d[i1];
            z_srt[p] = sgn * (double)q1_last[i1];
            orig_col[p] = i1;
            ctype[p] = 0u;
            i1++;
            p++;
        }
        while (i2 < n2) {
            d_srt[p] = d[n1 + i2];
            z_srt[p] = (double)q2_first[i2];
            orig_col[p] = n1 + i2;
            ctype[p] = 1u;
            i2++;
            p++;
        }
    }

    const double znrm = eig_nrm2_f64(z_srt, n);
    double rho = rho_raw * znrm * znrm;
    if (znrm > 0.0) {
        eig_scal_f64(1.0 / znrm, z_srt, n);
    }

    const double dmax = fabs(d_srt[0]) > fabs(d_srt[n - 1u])
                            ? fabs(d_srt[0])
                            : fabs(d_srt[n - 1u]);
    const double d_scale = dmax > rho ? dmax : rho;
    // Deflate at FP32 tolerance so clustered FP32 matrices converge fast and
    // stay well within FP32 backward-error budget (8 * FLT_EPSILON).
    const double tol = 4.0 * (double)FLT_EPSILON * d_scale;

    const size_t ldw = pad_stride_f32(n);
    size_t qw_bytes = 0u;
    float *q_work =
        (float *)eig_scratch_acquire(n * ldw * sizeof(float), &qw_bytes);
    size_t *left_p = (size_t *)eig_alloc(n * sizeof(size_t));
    size_t *left_c = (size_t *)eig_alloc(n * sizeof(size_t));
    size_t *undef_idx = (size_t *)eig_alloc(n * sizeof(size_t));
    size_t *def_idx = (size_t *)eig_alloc(n * sizeof(size_t));
    if (q_work == NULL || left_p == NULL || left_c == NULL ||
        undef_idx == NULL || def_idx == NULL) {
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        eig_scratch_release(q_work, qw_bytes);
        free(left_p);
        free(left_c);
        free(undef_idx);
        free(def_idx);
        return BM_ERR_MEMORY;
    }
    size_t *right_p = left_p + n1;
    size_t *right_c = left_c + n1;
    {
        size_t il = 0u, ir = 0u;
        for (size_t p = 0u; p < n; p++) {
            if (ctype[p] == 0u) {
                left_p[il] = p;
                left_c[il] = orig_col[p];
                il++;
            } else {
                right_p[ir] = p;
                right_c[ir] = orig_col[p];
                ir++;
            }
        }
    }
    const uint32_t copy_th =
        (n >= 256u && threads != 1u) ? eig_clamp_threads(threads, 10u) : 1u;
    eig_stedc_copy_ctx cctx = {
        .n1 = n1,
        .n = n,
        .ldq = ldq,
        .ldw = ldw,
        .left_p = left_p,
        .left_c = left_c,
        .right_p = right_p,
        .right_c = right_c,
        .q_f = q,
        .qw_f = q_work,
        .nthreads = copy_th,
    };
    if (copy_th > 1u) {
        bm_sme_pool_run(eig_stedc_gather_qwork_part, &cctx, copy_th);
    } else {
        eig_stedc_gather_qwork_part(&cctx, 0u);
    }
    free(left_p);
    free(left_c);

    size_t k = 0u, n_def = 0u;
    size_t pj = SIZE_MAX;
    for (size_t j = 0u; j < n; j++) {
        if (rho * fabs(z_srt[j]) <= tol) {
            def_idx[n_def++] = j;
            continue;
        }
        if (pj == SIZE_MAX) {
            pj = j;
            continue;
        }
        const double z_pj = z_srt[pj];
        const double z_j = z_srt[j];
        const double r = hypot(z_pj, z_j);
        const double cs = z_j / r;
        const double sn = -z_pj / r;
        const double tau_rot = cs * sn * (d_srt[j] - d_srt[pj]);
        if (fabs(tau_rot) <= tol) {
            z_srt[pj] = 0.0;
            z_srt[j] = r;
            const double d_pj_new = cs * cs * d_srt[pj] + sn * sn * d_srt[j];
            const double d_j_new = sn * sn * d_srt[pj] + cs * cs * d_srt[j];
            d_srt[pj] = d_pj_new;
            d_srt[j] = d_j_new;
            const uint8_t tp = ctype[pj];
            const uint8_t tj = ctype[j];
            size_t r0 = 0u, r1 = n;
            if (tp == 0u && tj == 0u) {
                r1 = n1;
            } else if (tp == 1u && tj == 1u) {
                r0 = n1;
            } else {
                ctype[pj] = 2u;
                ctype[j] = 2u;
            }
            const float csf = (float)cs, snf = (float)sn;
            for (size_t row = r0; row < r1; row++) {
                float vp = q_work[row * ldw + pj];
                float vj = q_work[row * ldw + j];
                q_work[row * ldw + pj] = csf * vp + snf * vj;
                q_work[row * ldw + j] = -snf * vp + csf * vj;
            }
            def_idx[n_def++] = pj;
            pj = j;
        } else {
            undef_idx[k++] = pj;
            pj = j;
        }
    }
    if (pj != SIZE_MAX) {
        undef_idx[k++] = pj;
    }

    if (k == 0u) {
        size_t *perm = orig_col;
        for (size_t i = 0u; i < n; i++) {
            perm[i] = i;
        }
        for (size_t i = 1u; i < n; i++) {
            size_t key = perm[i];
            double dv = d_srt[key];
            size_t j = i;
            while (j > 0u && d_srt[perm[j - 1u]] > dv) {
                perm[j] = perm[j - 1u];
                j--;
            }
            perm[j] = key;
        }
        for (size_t i = 0u; i < n; i++) {
            d[i] = d_srt[perm[i]];
        }
        for (size_t r = 0u; r < n; r++) {
            float *qr = q + r * ldq;
            const float *wr = q_work + r * ldw;
            for (size_t i = 0u; i < n; i++) {
                qr[i] = wr[perm[i]];
            }
        }
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        eig_scratch_release(q_work, qw_bytes);
        free(undef_idx);
        free(def_idx);
        return BM_OK;
    }

    double *d_u = (double *)eig_alloc(k * sizeof(double));
    double *z_u = (double *)eig_alloc(k * sizeof(double));
    double *z2_u = (double *)eig_alloc(k * sizeof(double));
    size_t *org_u = (size_t *)eig_alloc(k * sizeof(size_t));
    double *tau_u = (double *)eig_alloc(k * sizeof(double));
    double *lam_u = (double *)eig_alloc(k * sizeof(double));
    double *zhat_u = (double *)eig_alloc(k * sizeof(double));
    size_t usec_bytes = 0u;
    float *u_sec =
        (float *)eig_scratch_acquire(k * k * sizeof(float), &usec_bytes);
    if (d_u == NULL || z_u == NULL || z2_u == NULL || org_u == NULL ||
        tau_u == NULL || lam_u == NULL || zhat_u == NULL || u_sec == NULL) {
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        eig_scratch_release(q_work, qw_bytes);
        free(undef_idx);
        free(def_idx);
        free(d_u);
        free(z_u);
        free(z2_u);
        free(org_u);
        free(tau_u);
        free(lam_u);
        free(zhat_u);
        eig_scratch_release(u_sec, usec_bytes);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < k; i++) {
        const size_t idx = undef_idx[i];
        d_u[i] = d_srt[idx];
        z_u[i] = z_srt[idx];
        z2_u[i] = z_u[i] * z_u[i];
    }

    const uint32_t sec_th =
        (k >= 128u && threads != 1u) ? eig_clamp_threads(threads, 10u) : 1u;
    eig_sec_sym_ctx sctx = {
        .k = k,
        .rho = rho,
        .d = d_u,
        .z = z_u,
        .z2 = z2_u,
        .org = org_u,
        .tau = tau_u,
        .lam = lam_u,
        .zhat = zhat_u,
        .u_sec_d = NULL,
        .u_sec_f = u_sec,
        .nthreads = sec_th,
    };
    if (sec_th > 1u) {
        bm_sme_pool_run(eig_sec_sym_roots_part, &sctx, sec_th);
        bm_sme_pool_run(eig_sec_sym_zhat_part, &sctx, sec_th);
        bm_sme_pool_run(eig_sec_sym_vecs_part, &sctx, sec_th);
    } else {
        eig_sec_sym_roots_part(&sctx, 0u);
        eig_sec_sym_zhat_part(&sctx, 0u);
        eig_sec_sym_vecs_part(&sctx, 0u);
    }

    size_t c_left = 0u, c_dense = 0u, c_right = 0u;
    for (size_t i = 0u; i < k; i++) {
        uint8_t t = ctype[undef_idx[i]];
        if (t == 0u) {
            c_left++;
        } else if (t == 2u) {
            c_dense++;
        } else {
            c_right++;
        }
    }
    const size_t k_top = c_left + c_dense;
    const size_t k_bot = c_dense + c_right;
    const size_t e_qt = align_up_sz(n1 * k_top, 32u);
    const size_t e_ut = align_up_sz(k_top * k, 32u);
    const size_t e_qb = align_up_sz(n2 * k_bot, 32u);
    const size_t e_ub = align_up_sz(k_bot * k, 32u);
    const size_t e_qn = align_up_sz(n * k, 32u);
    size_t gm_bytes = 0u;
    float *gm_buf = (float *)eig_scratch_acquire(
        (e_qt + e_ut + e_qb + e_ub + e_qn) * sizeof(float), &gm_bytes);
    size_t *top_src = (size_t *)eig_alloc((k_top + k_bot + 2u) * sizeof(size_t));
    if (gm_buf == NULL || top_src == NULL) {
        eig_scratch_release(gm_buf, gm_bytes);
        free(top_src);
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        eig_scratch_release(q_work, qw_bytes);
        free(undef_idx);
        free(def_idx);
        free(d_u);
        free(z_u);
        free(z2_u);
        free(org_u);
        free(tau_u);
        free(lam_u);
        free(zhat_u);
        eig_scratch_release(u_sec, usec_bytes);
        return BM_ERR_MEMORY;
    }
    float *q_top = gm_buf;
    float *u_top = q_top + e_qt;
    float *q_bot = u_top + e_ut;
    float *u_bot = q_bot + e_qb;
    float *q_new = u_bot + e_ub;
    size_t *bot_src = top_src + k_top + 1u;

    {
        size_t pt = 0u, pb = 0u;
        for (size_t i = 0u; i < k; i++) {
            const size_t idx = undef_idx[i];
            if (ctype[idx] == 0u) {
                top_src[pt] = idx;
                memcpy(u_top + pt * k, u_sec + i * k, k * sizeof(float));
                pt++;
            }
        }
        for (size_t i = 0u; i < k; i++) {
            const size_t idx = undef_idx[i];
            if (ctype[idx] == 2u) {
                top_src[pt] = idx;
                memcpy(u_top + pt * k, u_sec + i * k, k * sizeof(float));
                pt++;
                bot_src[pb] = idx;
                memcpy(u_bot + pb * k, u_sec + i * k, k * sizeof(float));
                pb++;
            }
        }
        for (size_t i = 0u; i < k; i++) {
            const size_t idx = undef_idx[i];
            if (ctype[idx] == 1u) {
                bot_src[pb] = idx;
                memcpy(u_bot + pb * k, u_sec + i * k, k * sizeof(float));
                pb++;
            }
        }
    }
    cctx.k_top = k_top;
    cctx.k_bot = k_bot;
    cctx.top_src = top_src;
    cctx.bot_src = bot_src;
    cctx.qt_f = q_top;
    cctx.qb_f = q_bot;
    if (copy_th > 1u) {
        bm_sme_pool_run(eig_stedc_pack_qtb_part, &cctx, copy_th);
    } else {
        eig_stedc_pack_qtb_part(&cctx, 0u);
    }
    free(top_src);
    eig_scratch_release(u_sec, usec_bytes);
    u_sec = NULL;

    bm_status st = BM_OK;
    if (k_top > 0u) {
        if (gemm_cb != NULL && (double)n1 * (double)k * (double)k_top >= 3.0e7) {
            st = gemm_cb(gemm_ctx, (uint32_t)n1, (uint32_t)k, (uint32_t)k_top,
                         q_top, (uint32_t)k_top, u_top, (uint32_t)k, q_new,
                         (uint32_t)k);
        } else {
            st = bm_cpu_eigen_gemm_f32(0, 0, n1, k, k_top, q_top, k_top, u_top,
                                       k, q_new, k, 0, threads);
        }
    } else {
        memset(q_new, 0, n1 * k * sizeof(float));
    }
    if (st == BM_OK && k_bot > 0u) {
        if (gemm_cb != NULL && (double)n2 * (double)k * (double)k_bot >= 3.0e7) {
            st = gemm_cb(gemm_ctx, (uint32_t)n2, (uint32_t)k, (uint32_t)k_bot,
                         q_bot, (uint32_t)k_bot, u_bot, (uint32_t)k,
                         q_new + n1 * k, (uint32_t)k);
        } else {
            st = bm_cpu_eigen_gemm_f32(0, 0, n2, k, k_bot, q_bot, k_bot, u_bot,
                                       k, q_new + n1 * k, k, 0, threads);
        }
    } else if (st == BM_OK) {
        memset(q_new + n1 * k, 0, n2 * k * sizeof(float));
    }
    if (st != BM_OK) {
        eig_scratch_release(gm_buf, gm_bytes);
        free(d_srt);
        free(z_srt);
        free(orig_col);
        free(ctype);
        eig_scratch_release(q_work, qw_bytes);
        free(undef_idx);
        free(def_idx);
        free(d_u);
        free(z_u);
        free(z2_u);
        free(org_u);
        free(tau_u);
        free(lam_u);
        free(zhat_u);
        return st;
    }

    for (size_t i = 1u; i < n_def; i++) {
        size_t key = def_idx[i];
        double dv = d_srt[key];
        size_t j = i;
        while (j > 0u && d_srt[def_idx[j - 1u]] > dv) {
            def_idx[j] = def_idx[j - 1u];
            j--;
        }
        def_idx[j] = key;
    }

    {
        size_t iu = 0u, id = 0u, dst = 0u;
        uint8_t *src_is_u = ctype;
        size_t *src_col = orig_col;
        while (iu < k && id < n_def) {
            if (lam_u[iu] <= d_srt[def_idx[id]]) {
                d[dst] = lam_u[iu];
                src_is_u[dst] = 1u;
                src_col[dst] = iu;
                iu++;
            } else {
                d[dst] = d_srt[def_idx[id]];
                src_is_u[dst] = 0u;
                src_col[dst] = def_idx[id];
                id++;
            }
            dst++;
        }
        while (iu < k) {
            d[dst] = lam_u[iu];
            src_is_u[dst] = 1u;
            src_col[dst] = iu;
            iu++;
            dst++;
        }
        while (id < n_def) {
            d[dst] = d_srt[def_idx[id]];
            src_is_u[dst] = 0u;
            src_col[dst] = def_idx[id];
            id++;
            dst++;
        }
        cctx.k = k;
        cctx.src_is_u = src_is_u;
        cctx.src_col = src_col;
        cctx.qnew_f = q_new;
        cctx.qout_f = q;
        if (copy_th > 1u) {
            bm_sme_pool_run(eig_stedc_scatter_q_part, &cctx, copy_th);
        } else {
            eig_stedc_scatter_q_part(&cctx, 0u);
        }
    }

    eig_scratch_release(gm_buf, gm_bytes);
    free(d_srt);
    free(z_srt);
    free(orig_col);
    free(ctype);
    eig_scratch_release(q_work, qw_bytes);
    free(undef_idx);
    free(def_idx);
    free(d_u);
    free(z_u);
    free(z2_u);
    free(org_u);
    free(tau_u);
    free(lam_u);
    free(zhat_u);
    return BM_OK;
}

static bm_status eig_stedc_driver(size_t n, double *d, double *e, double *z_d,
                                  float *z_f, size_t ldz, int compz,
                                  uint32_t threads,
                                  bm_eigen_gemm_f32_cb gemm_cb, void *gemm_ctx)
{
    if (!compz || n <= 32u) {
        if (!compz) {
            return eig_steqr_f64(n, d, e, NULL, 0u, 0);
        }
        if (z_d != NULL) {
            return eig_steqr_f64(n, d, e, z_d, ldz, 1);
        }
        double zloc[32 * 32];
        bm_status st = eig_steqr_f64(n, d, e, zloc, n, 1);
        if (st == BM_OK) {
            for (size_t r = 0u; r < n; r++) {
                for (size_t c = 0u; c < n; c++) {
                    z_f[r * ldz + c] = (float)zloc[r * n + c];
                }
            }
        }
        return st;
    }

    // Zero output Z once (off-diagonal blocks remain zero until merged).
    if (z_d != NULL) {
        for (size_t r = 0u; r < n; r++) {
            memset(z_d + r * ldz, 0, n * sizeof(double));
        }
    } else {
        for (size_t r = 0u; r < n; r++) {
            memset(z_f + r * ldz, 0, n * sizeof(float));
        }
    }

    // Build balanced binary split tree with leaves <= 32.
    size_t max_leaves = 1u;
    while ((n + max_leaves - 1u) / max_leaves > 32u) {
        max_leaves <<= 1u;
    }
    size_t *offs = (size_t *)eig_alloc((max_leaves + 1u) * sizeof(size_t));
    size_t *next_offs = (size_t *)eig_alloc((max_leaves + 1u) * sizeof(size_t));
    double *cut_e = (double *)eig_alloc(max_leaves * sizeof(double));
    size_t *pair_off = (size_t *)eig_alloc(max_leaves * sizeof(size_t));
    size_t *pair_la = (size_t *)eig_alloc(max_leaves * sizeof(size_t));
    size_t *pair_lb = (size_t *)eig_alloc(max_leaves * sizeof(size_t));
    double *pair_b = (double *)eig_alloc(max_leaves * sizeof(double));
    if (offs == NULL || next_offs == NULL || cut_e == NULL ||
        pair_off == NULL || pair_la == NULL || pair_lb == NULL ||
        pair_b == NULL) {
        free(offs);
        free(next_offs);
        free(cut_e);
        free(pair_off);
        free(pair_la);
        free(pair_lb);
        free(pair_b);
        return BM_ERR_MEMORY;
    }

    // Compute balanced leaf offsets and tear off rank-1 couplings.
    size_t n_leaves = max_leaves;
    for (size_t i = 0u; i <= n_leaves; i++) {
        offs[i] = (n * i) / n_leaves;
    }
    for (size_t i = 0u; i + 1u < n_leaves; i++) {
        const size_t cut = offs[i + 1u] - 1u;
        const double b = e[cut];
        cut_e[i] = b;
        e[cut] = 0.0;
        const double ab = fabs(b);
        d[cut] -= ab;
        d[cut + 1u] -= ab;
    }

    // Level 0: solve all leaves in parallel.
    const uint32_t leaf_th = eig_clamp_threads(threads, (uint32_t)n_leaves);
    eig_stedc_leaf_ctx lctx = {
        .n_leaves = n_leaves,
        .leaf_off = offs,
        .d = d,
        .e = e,
        .z_d = z_d,
        .z_f = z_f,
        .ldz = ldz,
        .nthreads = leaf_th,
    };
    atomic_init(&lctx.err, 0);
    if (leaf_th > 1u) {
        bm_sme_pool_run(eig_stedc_leaf_part, &lctx, leaf_th);
    } else {
        eig_stedc_leaf_part(&lctx, 0u);
    }
    bm_status st = (bm_status)atomic_load_explicit(&lctx.err, memory_order_relaxed);

    // Bottom-up merge levels.
    size_t cur_n = n_leaves;
    while (st == BM_OK && cur_n > 1u) {
        size_t n_pairs = cur_n / 2u;
        size_t max_sub = 0u;
        for (size_t p = 0u; p < n_pairs; p++) {
            const size_t o0 = offs[2u * p];
            const size_t o1 = offs[2u * p + 1u];
            const size_t o2 = offs[2u * p + 2u];
            pair_off[p] = o0;
            pair_la[p] = o1 - o0;
            pair_lb[p] = o2 - o1;
            pair_b[p] = cut_e[2u * p];
            if (o2 - o0 > max_sub) {
                max_sub = o2 - o0;
            }
            next_offs[p] = o0;
            if (p + 1u < n_pairs) {
                cut_e[p] = cut_e[2u * p + 1u];
            }
        }
        next_offs[n_pairs] = n;

        if (n_pairs >= 2u && max_sub <= 256u && threads != 1u) {
            const uint32_t mt = eig_clamp_threads(threads, (uint32_t)n_pairs);
            eig_stedc_par_merge_ctx mctx = {
                .n_pairs = n_pairs,
                .off_a = pair_off,
                .len_a = pair_la,
                .len_b = pair_lb,
                .betas = pair_b,
                .d = d,
                .z_d = z_d,
                .z_f = z_f,
                .ldz = ldz,
                .nthreads = mt,
            };
            atomic_init(&mctx.err, 0);
            bm_sme_pool_run(eig_stedc_par_merge_part, &mctx, mt);
            st = (bm_status)atomic_load_explicit(&mctx.err,
                                                 memory_order_relaxed);
        } else {
            for (size_t p = 0u; p < n_pairs && st == BM_OK; p++) {
                const size_t off = pair_off[p];
                if (z_d != NULL) {
                    st = eig_stedc_merge_f64(pair_la[p], pair_lb[p], pair_b[p],
                                             d + off, z_d + off * ldz + off,
                                             ldz, threads);
                } else {
                    st = eig_stedc_merge_f32(pair_la[p], pair_lb[p], pair_b[p],
                                             d + off, z_f + off * ldz + off,
                                             ldz, threads, gemm_cb, gemm_ctx);
                }
            }
        }

        memcpy(offs, next_offs, (n_pairs + 1u) * sizeof(size_t));
        cur_n = n_pairs;
    }

    free(offs);
    free(next_offs);
    free(cut_e);
    free(pair_off);
    free(pair_la);
    free(pair_lb);
    free(pair_b);
    return st;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_stedc_f32(uint32_t n, double *d, double *e, float *z, uint32_t ldz,
                       int compz, uint32_t threads,
                       bm_eigen_gemm_f32_cb gemm_cb, void *gemm_ctx)
{
    return eig_stedc_driver(n, d, e, NULL, z, ldz, compz, threads, gemm_cb,
                            gemm_ctx);
}

// ---------------------------------------------------------------------------
// Stage 2: Multi-Core Pipelined Symmetric Band -> Tridiagonal Bulge Chasing
// ---------------------------------------------------------------------------

typedef struct {
    size_t n, b, ldb;
    double *ab_d;
    float *ab_f;
    const size_t *sweep_off;
    double *v_store_d;
    double *tau_store_d;
    float *v_store_f;
    float *tau_store_f;
    int compz;
    _Atomic uint32_t *done_k; // stride 16 (64B padded per sweep)
    uint32_t nthreads;
    uint32_t at_once;
} eig_sb2st_ctx;

static void eig_sb2st_sweep_f64(eig_sb2st_ctx *ctx, size_t i, int parallel)
{
    const size_t n = ctx->n;
    const size_t b = ctx->b;
    const size_t ldb = ctx->ldb;
    double *ab = ctx->ab_d;
    double v[128], pvec[128], wvec[128], uvec[128];

    size_t k = 0u;
    for (;;) {
        const size_t r1 = i + 1u + k * b;
        if (r1 >= n - 1u) {
            break;
        }
        if (parallel && i > 0u) {
            const uint32_t need = (uint32_t)(k + 3u);
            uint32_t spin = 0u;
            while (atomic_load_explicit(&ctx->done_k[(i - 1u) * 16u],
                                        memory_order_acquire) < need) {
                eig_spin_pause(spin++);
            }
        }
        const size_t r2 = i + (k + 1u) * b < n - 1u ? i + (k + 1u) * b : n - 1u;
        const size_t len = r2 - r1 + 1u;
        const size_t col_tgt = (k == 0u) ? i : (i + 1u + (k - 1u) * b);

        double *tgt = ab + col_tgt * ldb + (r1 - col_tgt);
        for (size_t j = 0u; j < len; j++) {
            v[j] = tgt[j];
        }
        const double tau = eig_larfg_f64(len, &v[0], v + 1u);
        tgt[0] = v[0];
        for (size_t j = 1u; j < len; j++) {
            tgt[j] = 0.0;
        }
        v[0] = 1.0;

        if (ctx->compz) {
            const size_t ref_idx = ctx->sweep_off[i] + k;
            ctx->tau_store_d[ref_idx] = tau;
            double *vs = ctx->v_store_d + ref_idx * b;
            vs[0] = 1.0;
            for (size_t j = 1u; j < len; j++) {
                vs[j] = v[j];
            }
        }

        if (tau != 0.0) {
            // 1. Left update on columns [col_tgt + 1 .. r1 - 1] (k >= 1).
            if (k > 0u) {
                for (size_t c = col_tgt + 1u; c < r1; c++) {
                    double *cp = ab + c * ldb + (r1 - c);
                    const double dot = eig_dot_f64(v, cp, len);
                    eig_axpy_f64(-tau * dot, v, cp, len);
                }
            }
            // 2. Direct lower-triangle symmetric congruence on B[r1..r2, r1..r2].
            memset(pvec, 0, len * sizeof(double));
            for (size_t cc = 0u; cc < len; cc++) {
                const double *src = ab + (r1 + cc) * ldb;
                const size_t tail = len - 1u - cc;
                const double vc = v[cc];
                double s = src[0] * vc;
                if (tail > 0u) {
                    s += eig_dot_f64(src + 1u, v + cc + 1u, tail);
                    eig_axpy_f64(vc, src + 1u, pvec + cc + 1u, tail);
                }
                pvec[cc] += s;
            }
            eig_scal_f64(tau, pvec, len);
            const double alpha = -0.5 * tau * eig_dot_f64(v, pvec, len);
            for (size_t rr = 0u; rr < len; rr++) {
                wvec[rr] = pvec[rr] + alpha * v[rr];
            }
            for (size_t cc = 0u; cc < len; cc++) {
                double *dst = ab + (r1 + cc) * ldb;
                const size_t rem = len - cc;
                const double *vp = v + cc;
                const double *wp = wvec + cc;
                const float64x2_t nwc = vdupq_n_f64(-wvec[cc]);
                const float64x2_t nvc = vdupq_n_f64(-v[cc]);
                size_t p = 0u;
                for (; p + 4u <= rem; p += 4u) {
                    float64x2_t d0 = vld1q_f64(dst + p);
                    float64x2_t d1 = vld1q_f64(dst + p + 2u);
                    d0 = vfmaq_f64(d0, nwc, vld1q_f64(vp + p));
                    d1 = vfmaq_f64(d1, nwc, vld1q_f64(vp + p + 2u));
                    d0 = vfmaq_f64(d0, nvc, vld1q_f64(wp + p));
                    d1 = vfmaq_f64(d1, nvc, vld1q_f64(wp + p + 2u));
                    vst1q_f64(dst + p, d0);
                    vst1q_f64(dst + p + 2u, d1);
                }
                for (; p < rem; p++) {
                    dst[p] -= vp[p] * wvec[cc] + wp[p] * v[cc];
                }
            }
            // 3. Right update on subdiagonal block B[r2+1..r3, r1..r2].
            if (r2 + 1u < n) {
                const size_t r3 = r2 + b < n - 1u ? r2 + b : n - 1u;
                const size_t len_next = r3 - r2;
                memset(uvec, 0, len_next * sizeof(double));
                for (size_t cc = 0u; cc < len; cc++) {
                    const size_t col = r1 + cc;
                    const double *src = ab + col * ldb + (r2 + 1u - col);
                    eig_axpy_f64(v[cc], src, uvec, len_next);
                }
                for (size_t cc = 0u; cc < len; cc++) {
                    const size_t col = r1 + cc;
                    double *dst = ab + col * ldb + (r2 + 1u - col);
                    eig_axpy_f64(-tau * v[cc], uvec, dst, len_next);
                }
            }
        }

        k++;
        if (parallel) {
            atomic_store_explicit(&ctx->done_k[i * 16u], (uint32_t)k,
                                  memory_order_release);
        }
    }
    if (parallel) {
        atomic_store_explicit(&ctx->done_k[i * 16u], UINT32_MAX,
                              memory_order_release);
    }
}

static void eig_sb2st_sweep_f32(eig_sb2st_ctx *ctx, size_t i, int parallel)
{
    const size_t n = ctx->n;
    const size_t b = ctx->b;
    const size_t ldb = ctx->ldb;
    float *ab = ctx->ab_f;
    float v[128], pvec[128], wvec[128], uvec[128];

    size_t k = 0u;
    for (;;) {
        const size_t r1 = i + 1u + k * b;
        if (r1 >= n - 1u) {
            break;
        }
        if (parallel && i > 0u) {
            const uint32_t need = (uint32_t)(k + 3u);
            uint32_t spin = 0u;
            while (atomic_load_explicit(&ctx->done_k[(i - 1u) * 16u],
                                        memory_order_acquire) < need) {
                eig_spin_pause(spin++);
            }
        }
        const size_t r2 = i + (k + 1u) * b < n - 1u ? i + (k + 1u) * b : n - 1u;
        const size_t len = r2 - r1 + 1u;
        const size_t col_tgt = (k == 0u) ? i : (i + 1u + (k - 1u) * b);

        float *tgt = ab + col_tgt * ldb + (r1 - col_tgt);
        for (size_t j = 0u; j < len; j++) {
            v[j] = tgt[j];
        }
        const float tau = eig_larfg_f32(len, &v[0], v + 1u);
        tgt[0] = v[0];
        for (size_t j = 1u; j < len; j++) {
            tgt[j] = 0.0f;
        }
        v[0] = 1.0f;

        if (ctx->compz) {
            const size_t ref_idx = ctx->sweep_off[i] + k;
            ctx->tau_store_f[ref_idx] = tau;
            float *vs = ctx->v_store_f + ref_idx * b;
            vs[0] = 1.0f;
            for (size_t j = 1u; j < len; j++) {
                vs[j] = v[j];
            }
        }

        if (tau != 0.0f) {
            if (k > 0u) {
                for (size_t c = col_tgt + 1u; c < r1; c++) {
                    float *cp = ab + c * ldb + (r1 - c);
                    const float dot = eig_dot_f32(v, cp, len);
                    eig_axpy_f32(-tau * dot, v, cp, len);
                }
            }
            memset(pvec, 0, len * sizeof(float));
            for (size_t cc = 0u; cc < len; cc++) {
                const float *src = ab + (r1 + cc) * ldb;
                const size_t tail = len - 1u - cc;
                const float vc = v[cc];
                float s = src[0] * vc;
                if (tail > 0u) {
                    s += eig_dot_f32(src + 1u, v + cc + 1u, tail);
                    eig_axpy_f32(vc, src + 1u, pvec + cc + 1u, tail);
                }
                pvec[cc] += s;
            }
            eig_scal_f32(tau, pvec, len);
            const float alpha = -0.5f * tau * eig_dot_f32(v, pvec, len);
            for (size_t rr = 0u; rr < len; rr++) {
                wvec[rr] = pvec[rr] + alpha * v[rr];
            }
            for (size_t cc = 0u; cc < len; cc++) {
                float *dst = ab + (r1 + cc) * ldb;
                const size_t rem = len - cc;
                const float *vp = v + cc;
                const float *wp = wvec + cc;
                const float32x4_t nwc = vdupq_n_f32(-wvec[cc]);
                const float32x4_t nvc = vdupq_n_f32(-v[cc]);
                size_t p = 0u;
                for (; p + 8u <= rem; p += 8u) {
                    float32x4_t d0 = vld1q_f32(dst + p);
                    float32x4_t d1 = vld1q_f32(dst + p + 4u);
                    d0 = vfmaq_f32(d0, nwc, vld1q_f32(vp + p));
                    d1 = vfmaq_f32(d1, nwc, vld1q_f32(vp + p + 4u));
                    d0 = vfmaq_f32(d0, nvc, vld1q_f32(wp + p));
                    d1 = vfmaq_f32(d1, nvc, vld1q_f32(wp + p + 4u));
                    vst1q_f32(dst + p, d0);
                    vst1q_f32(dst + p + 4u, d1);
                }
                for (; p < rem; p++) {
                    dst[p] -= vp[p] * wvec[cc] + wp[p] * v[cc];
                }
            }
            if (r2 + 1u < n) {
                const size_t r3 = r2 + b < n - 1u ? r2 + b : n - 1u;
                const size_t len_next = r3 - r2;
                memset(uvec, 0, len_next * sizeof(float));
                for (size_t cc = 0u; cc < len; cc++) {
                    const size_t col = r1 + cc;
                    const float *src = ab + col * ldb + (r2 + 1u - col);
                    eig_axpy_f32(v[cc], src, uvec, len_next);
                }
                for (size_t cc = 0u; cc < len; cc++) {
                    const size_t col = r1 + cc;
                    float *dst = ab + col * ldb + (r2 + 1u - col);
                    eig_axpy_f32(-tau * v[cc], uvec, dst, len_next);
                }
            }
        }

        k++;
        if (parallel) {
            atomic_store_explicit(&ctx->done_k[i * 16u], (uint32_t)k,
                                  memory_order_release);
        }
    }
    if (parallel) {
        atomic_store_explicit(&ctx->done_k[i * 16u], UINT32_MAX,
                              memory_order_release);
    }
}

static void eig_sb2st_part(void *vctx, uint32_t tid)
{
    eig_sb2st_ctx *ctx = (eig_sb2st_ctx *)vctx;
    if (ctx->at_once < ctx->nthreads) {
        if (tid == 0u) {
            for (size_t i = 0u; i + 2u < ctx->n; i++) {
                if (ctx->ab_d != NULL) {
                    eig_sb2st_sweep_f64(ctx, i, 0);
                } else {
                    eig_sb2st_sweep_f32(ctx, i, 0);
                }
            }
        }
        return;
    }
    for (size_t i = (size_t)tid; i + 2u < ctx->n; i += (size_t)ctx->nthreads) {
        if (ctx->ab_d != NULL) {
            eig_sb2st_sweep_f64(ctx, i, 1);
        } else {
            eig_sb2st_sweep_f32(ctx, i, 1);
        }
    }
}

__attribute__((visibility("hidden"))) size_t
bm_cpu_eigen_bulge_prefix_sums(size_t n, size_t b, size_t *sweep_off)
{
    size_t total = 0u;
    const size_t n_sweeps = n > 2u ? n - 2u : 0u;
    for (size_t i = 0u; i < n_sweeps; i++) {
        sweep_off[i] = total;
        const size_t rem = (n - 1u) - (i + 1u);
        const size_t kcnt = (rem + b - 1u) / b;
        total += kcnt;
    }
    sweep_off[n_sweeps] = total;
    return total;
}

static size_t eig_bulge_prefix_sums(size_t n, size_t b, size_t *sweep_off)
{
    return bm_cpu_eigen_bulge_prefix_sums(n, b, sweep_off);
}

static bm_status eig_band2tridiag_f64(size_t n, size_t b, double *ab,
                                      size_t ldb, double *d, double *e,
                                      int compz, const size_t *sweep_off,
                                      double *v_store, double *tau_store,
                                      uint32_t threads)
{
    const size_t n_sweeps = n > 2u ? n - 2u : 0u;
    const size_t max_pipe = (n / b) / 3u;
    uint32_t nt =
        (n >= 256u && max_pipe >= 2u)
            ? eig_clamp_threads(threads, max_pipe < 10u ? (uint32_t)max_pipe : 10u)
            : 1u;
    _Atomic uint32_t *done_k = NULL;
    if (nt > 1u) {
        done_k = (_Atomic uint32_t *)eig_alloc(n_sweeps * 16u *
                                               sizeof(_Atomic uint32_t));
        if (done_k == NULL) {
            return BM_ERR_MEMORY;
        }
        for (size_t i = 0u; i < n_sweeps; i++) {
            atomic_init(&done_k[i * 16u], 0u);
        }
    }

    eig_sb2st_ctx ctx = {
        .n = n,
        .b = b,
        .ldb = ldb,
        .ab_d = ab,
        .ab_f = NULL,
        .sweep_off = sweep_off,
        .v_store_d = v_store,
        .tau_store_d = tau_store,
        .v_store_f = NULL,
        .tau_store_f = NULL,
        .compz = compz,
        .done_k = done_k,
        .nthreads = nt,
        .at_once = 1u,
    };
    if (nt > 1u) {
        bm_sme_pool_run_report(eig_sb2st_part, &ctx, nt, &ctx.at_once);
    } else {
        for (size_t i = 0u; i < n_sweeps; i++) {
            eig_sb2st_sweep_f64(&ctx, i, 0);
        }
    }
    free(done_k);

    for (size_t c = 0u; c < n; c++) {
        d[c] = ab[c * ldb + 0u];
    }
    for (size_t c = 0u; c + 1u < n; c++) {
        e[c] = ab[c * ldb + 1u];
    }
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_band2tridiag_f32(uint32_t n, uint32_t b, float *ab, uint32_t ldb,
                              double *d, double *e, int compz,
                              const size_t *sweep_off, float *v_store,
                              float *tau_store, uint32_t threads)
{
    const size_t n_sweeps = n > 2u ? (size_t)n - 2u : 0u;
    const size_t max_pipe = (n / b) / 3u;
    uint32_t nt =
        (n >= 256u && max_pipe >= 2u)
            ? eig_clamp_threads(threads, max_pipe < 10u ? (uint32_t)max_pipe : 10u)
            : 1u;
    _Atomic uint32_t *done_k = NULL;
    if (nt > 1u) {
        done_k = (_Atomic uint32_t *)eig_alloc(n_sweeps * 16u *
                                               sizeof(_Atomic uint32_t));
        if (done_k == NULL) {
            return BM_ERR_MEMORY;
        }
        for (size_t i = 0u; i < n_sweeps; i++) {
            atomic_init(&done_k[i * 16u], 0u);
        }
    }

    eig_sb2st_ctx ctx = {
        .n = n,
        .b = b,
        .ldb = ldb,
        .ab_d = NULL,
        .ab_f = ab,
        .sweep_off = sweep_off,
        .v_store_d = NULL,
        .tau_store_d = NULL,
        .v_store_f = v_store,
        .tau_store_f = tau_store,
        .compz = compz,
        .done_k = done_k,
        .nthreads = nt,
        .at_once = 1u,
    };
    if (nt > 1u) {
        bm_sme_pool_run_report(eig_sb2st_part, &ctx, nt, &ctx.at_once);
    } else {
        for (size_t i = 0u; i < n_sweeps; i++) {
            eig_sb2st_sweep_f32(&ctx, i, 0);
        }
    }
    free(done_k);

    for (size_t c = 0u; c < n; c++) {
        d[c] = (double)ab[c * ldb + 0u];
    }
    for (size_t c = 0u; c + 1u < n; c++) {
        e[c] = (double)ab[c * ldb + 1u];
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Stage 4: Blocked Compact-WY Bulge & Stage-1 Back-Transformation
// ---------------------------------------------------------------------------
// Pre-assembled metadata for each (group gr, step k) WY block so both CPU
// L2-resident column-strip SME2 back-transform and Metal GPU wavefront
// back-transform share the exact same block table.

typedef struct {
    uint32_t row_beg;
    uint32_t h;   // row span <= b + g - 1
    uint32_t cnt; // number of reflectors <= g
    uint32_t gr;
    uint32_t k;
    size_t v_off; // element offset into flat v_blks (each h * cnt)
    size_t t_off; // element offset into flat t_blks (each cnt * cnt)
} eig_wy_blk;

typedef struct {
    size_t n, b, g;
    size_t n_blks;
    const eig_wy_blk *blks;
    const size_t *sweep_off;
    const double *v_raw_d;
    const double *tau_raw_d;
    double *v_blks_d;
    double *t_blks_d;
    const float *v_raw_f;
    const float *tau_raw_f;
    float *v_blks_f;
    float *t_blks_f;
    uint32_t nthreads;
} eig_wy_build_ctx;

static void eig_wy_build_part(void *vctx, uint32_t tid)
{
    eig_wy_build_ctx *ctx = (eig_wy_build_ctx *)vctx;
    const size_t i0 = (ctx->n_blks * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t i1 = (ctx->n_blks * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    const size_t n = ctx->n;
    const size_t b = ctx->b;
    const size_t g = ctx->g;

    for (size_t bi = i0; bi < i1; bi++) {
        const eig_wy_blk *bk = &ctx->blks[bi];
        const size_t sw0 = (size_t)bk->gr * g;
        const size_t k = bk->k;
        const size_t h = bk->h;
        const size_t cnt = bk->cnt;
        const size_t row_beg = bk->row_beg;

        if (ctx->v_blks_d != NULL) {
            double *vb = ctx->v_blks_d + bk->v_off;
            double *tb = ctx->t_blks_d + bk->t_off;
            memset(vb, 0, h * cnt * sizeof(double));
            memset(tb, 0, cnt * cnt * sizeof(double));
            for (size_t j = 0u; j < cnt; j++) {
                const size_t sw = sw0 + j;
                const size_t r1 = sw + 1u + k * b;
                const size_t r2 =
                    sw + (k + 1u) * b < n - 1u ? sw + (k + 1u) * b : n - 1u;
                const size_t len = r2 - r1 + 1u;
                const size_t ref_idx = ctx->sweep_off[sw] + k;
                const double *vr = ctx->v_raw_d + ref_idx * b;
                const double tau_j = ctx->tau_raw_d[ref_idx];
                const size_t loc0 = r1 - row_beg;
                vb[loc0 * cnt + j] = 1.0;
                for (size_t p = 1u; p < len; p++) {
                    vb[(loc0 + p) * cnt + j] = vr[p];
                }
                tb[j * cnt + j] = tau_j;
                if (tau_j != 0.0 && j > 0u) {
                    double zv[64];
                    for (size_t c = 0u; c < j; c++) {
                        double sum = 0.0;
                        for (size_t p = 0u; p < len; p++) {
                            sum += vb[(loc0 + p) * cnt + c] *
                                   vb[(loc0 + p) * cnt + j];
                        }
                        zv[c] = sum;
                    }
                    for (size_t r = 0u; r < j; r++) {
                        double sum = 0.0;
                        for (size_t c = r; c < j; c++) {
                            sum += tb[r * cnt + c] * zv[c];
                        }
                        tb[r * cnt + j] = -tau_j * sum;
                    }
                }
            }
        } else {
            float *vb = ctx->v_blks_f + bk->v_off;
            float *tb = ctx->t_blks_f + bk->t_off;
            memset(vb, 0, h * cnt * sizeof(float));
            memset(tb, 0, cnt * cnt * sizeof(float));
            for (size_t j = 0u; j < cnt; j++) {
                const size_t sw = sw0 + j;
                const size_t r1 = sw + 1u + k * b;
                const size_t r2 =
                    sw + (k + 1u) * b < n - 1u ? sw + (k + 1u) * b : n - 1u;
                const size_t len = r2 - r1 + 1u;
                const size_t ref_idx = ctx->sweep_off[sw] + k;
                const float *vr = ctx->v_raw_f + ref_idx * b;
                const float tau_j = ctx->tau_raw_f[ref_idx];
                const size_t loc0 = r1 - row_beg;
                vb[loc0 * cnt + j] = 1.0f;
                for (size_t p = 1u; p < len; p++) {
                    vb[(loc0 + p) * cnt + j] = vr[p];
                }
                tb[j * cnt + j] = tau_j;
                if (tau_j != 0.0f && j > 0u) {
                    float zv[64];
                    for (size_t c = 0u; c < j; c++) {
                        float sum = 0.0f;
                        for (size_t p = 0u; p < len; p++) {
                            sum += vb[(loc0 + p) * cnt + c] *
                                   vb[(loc0 + p) * cnt + j];
                        }
                        zv[c] = sum;
                    }
                    for (size_t r = 0u; r < j; r++) {
                        float sum = 0.0f;
                        for (size_t c = r; c < j; c++) {
                            sum += tb[r * cnt + c] * zv[c];
                        }
                        tb[r * cnt + j] = -tau_j * sum;
                    }
                }
            }
        }
    }
}

static bm_status eig_plan_bulge_wy(size_t n, size_t b, size_t g,
                                   eig_wy_blk **blks_out, size_t *n_blks_out,
                                   size_t *v_tot_out, size_t *t_tot_out)
{
    const size_t n_sweeps = n > 2u ? n - 2u : 0u;
    const size_t n_grp = (n_sweeps + g - 1u) / g;
    size_t cap = 0u;
    for (size_t gr = 0u; gr < n_grp; gr++) {
        const size_t sw0 = gr * g;
        const size_t rem = (n - 1u) - (sw0 + 1u);
        cap += (rem + b - 1u) / b;
    }
    eig_wy_blk *blks =
        (eig_wy_blk *)eig_alloc((cap > 0u ? cap : 1u) * sizeof(eig_wy_blk));
    if (blks == NULL) {
        return BM_ERR_MEMORY;
    }
    size_t nb = 0u, v_off = 0u, t_off = 0u;
    // Order: gr = n_grp - 1 down to 0; within gr, k = 0 up to k_max - 1.
    for (size_t gi = 0u; gi < n_grp; gi++) {
        const size_t gr = n_grp - 1u - gi;
        const size_t sw0 = gr * g;
        const size_t g_cur = n_sweeps - sw0 < g ? n_sweeps - sw0 : g;
        const size_t rem = (n - 1u) - (sw0 + 1u);
        const size_t k_max = (rem + b - 1u) / b;
        for (size_t k = 0u; k < k_max; k++) {
            size_t cnt = 0u;
            while (cnt < g_cur && (sw0 + cnt + 1u + k * b) < n - 1u) {
                cnt++;
            }
            if (cnt == 0u) {
                continue;
            }
            const size_t rb = sw0 + 1u + k * b;
            const size_t re =
                (sw0 + cnt - 1u + (k + 1u) * b) < n - 1u
                    ? (sw0 + cnt - 1u + (k + 1u) * b)
                    : (n - 1u);
            const size_t h = re - rb + 1u;
            blks[nb].row_beg = (uint32_t)rb;
            blks[nb].h = (uint32_t)h;
            blks[nb].cnt = (uint32_t)cnt;
            blks[nb].gr = (uint32_t)gr;
            blks[nb].k = (uint32_t)k;
            blks[nb].v_off = v_off;
            blks[nb].t_off = t_off;
            v_off += h * cnt;
            t_off += cnt * cnt;
            nb++;
        }
    }
    *blks_out = blks;
    *n_blks_out = nb;
    *v_tot_out = v_off;
    *t_tot_out = t_off;
    return BM_OK;
}

// Single-thread L2-resident WY update on an (h x nc) strip of Z_loc (stride nc):
//   Z_sub <- (I - V * T * V^T) * Z_sub
static void eig_apply_wy_strip_f64(size_t h, size_t cnt, size_t nc,
                                   const double *v, size_t ldv, const double *t,
                                   size_t ldt, double *z_sub, size_t ldz,
                                   double *w1, double *w2, double *ap,
                                   double *bp, int use_sme)
{
    if (h == 0u || cnt == 0u || nc == 0u) {
        return;
    }
    if (!use_sme || nc < 16u || cnt < 8u || h < 16u) {
        // W1 (cnt x nc) = V^T * Z_sub
        eig_gemm_scalar_f64(1, 0, cnt, nc, h, v, ldv, z_sub, ldz, w1, nc, 0);
        // W2 (cnt x nc) = T * W1 (T is upper-triangular cnt x cnt)
        for (size_t i = 0u; i < cnt; i++) {
            double *w2r = w2 + i * nc;
            memset(w2r, 0, nc * sizeof(double));
            for (size_t p = i; p < cnt; p++) {
                const double tp = t[i * ldt + p];
                if (tp != 0.0) {
                    eig_axpy_f64(tp, w1 + p * nc, w2r, nc);
                }
            }
        }
        // Z_sub -= V * W2
        eig_gemm_scalar_f64(0, 0, h, nc, cnt, v, ldv, w2, nc, z_sub, ldz, 2);
        return;
    }

    // 1. W1 (cnt x nc) = V^T * Z_sub via SME2
    for (size_t bi = 0u; bi < (cnt + EIG_MR64 - 1u) / EIG_MR64; bi++) {
        const size_t i = bi * EIG_MR64;
        const size_t rows = cnt - i < EIG_MR64 ? cnt - i : EIG_MR64;
        pack_copy_f64(v + i, ldv, h, rows, EIG_MR64, ap + bi * h * EIG_MR64);
    }
    for (size_t bj = 0u; bj < (nc + EIG_NR64 - 1u) / EIG_NR64; bj++) {
        const size_t j = bj * EIG_NR64;
        const size_t cols = nc - j < EIG_NR64 ? nc - j : EIG_NR64;
        pack_copy_f64(z_sub + j, ldz, h, cols, EIG_NR64,
                      bp + bj * h * EIG_NR64);
    }
    eig_gemm_local_f64(ap, bp, w1, nc, cnt, nc, h, 0);

    // 2. W2 (cnt x nc) = T * W1 (upper-triangular small multiply in L1)
    for (size_t i = 0u; i < cnt; i++) {
        double *w2r = w2 + i * nc;
        memset(w2r, 0, nc * sizeof(double));
        for (size_t p = i; p < cnt; p++) {
            const double tp = t[i * ldt + p];
            if (tp != 0.0) {
                eig_axpy_f64(tp, w1 + p * nc, w2r, nc);
            }
        }
    }

    // 3. Z_sub (h x nc) -= V (h x cnt) * W2 (cnt x nc) via SME2
    for (size_t bi = 0u; bi < (h + EIG_MR64 - 1u) / EIG_MR64; bi++) {
        const size_t i = bi * EIG_MR64;
        const size_t rows = h - i < EIG_MR64 ? h - i : EIG_MR64;
        pack_trans_f64(v + i * ldv, ldv, rows, cnt, EIG_MR64,
                       ap + bi * cnt * EIG_MR64);
    }
    for (size_t bj = 0u; bj < (nc + EIG_NR64 - 1u) / EIG_NR64; bj++) {
        const size_t j = bj * EIG_NR64;
        const size_t cols = nc - j < EIG_NR64 ? nc - j : EIG_NR64;
        pack_copy_f64(w2 + j, nc, cnt, cols, EIG_NR64,
                      bp + bj * cnt * EIG_NR64);
    }
    eig_gemm_local_f64(ap, bp, z_sub, ldz, h, nc, cnt, 2);
}

static void eig_apply_wy_strip_f32(size_t h, size_t cnt, size_t nc,
                                   const float *v, size_t ldv, const float *t,
                                   size_t ldt, float *z_sub, size_t ldz,
                                   float *w1, float *w2, float *ap, float *bp,
                                   int use_sme)
{
    if (h == 0u || cnt == 0u || nc == 0u) {
        return;
    }
    if (!use_sme || nc < 16u || cnt < 8u || h < 16u) {
        eig_gemm_scalar_f32(1, 0, cnt, nc, h, v, ldv, z_sub, ldz, w1, nc, 0);
        for (size_t i = 0u; i < cnt; i++) {
            float *w2r = w2 + i * nc;
            memset(w2r, 0, nc * sizeof(float));
            for (size_t p = i; p < cnt; p++) {
                const float tp = t[i * ldt + p];
                if (tp != 0.0f) {
                    eig_axpy_f32(tp, w1 + p * nc, w2r, nc);
                }
            }
        }
        eig_gemm_scalar_f32(0, 0, h, nc, cnt, v, ldv, w2, nc, z_sub, ldz, 2);
        return;
    }

    for (size_t bi = 0u; bi < (cnt + EIG_MR32 - 1u) / EIG_MR32; bi++) {
        const size_t i = bi * EIG_MR32;
        const size_t rows = cnt - i < EIG_MR32 ? cnt - i : EIG_MR32;
        pack_copy_f32(v + i, ldv, h, rows, ap + bi * h * EIG_MR32);
    }
    for (size_t bj = 0u; bj < (nc + EIG_NR32 - 1u) / EIG_NR32; bj++) {
        const size_t j = bj * EIG_NR32;
        const size_t cols = nc - j < EIG_NR32 ? nc - j : EIG_NR32;
        pack_copy_f32(z_sub + j, ldz, h, cols, bp + bj * h * EIG_NR32);
    }
    eig_gemm_local_f32(ap, bp, w1, nc, cnt, nc, h, 0);

    for (size_t i = 0u; i < cnt; i++) {
        float *w2r = w2 + i * nc;
        memset(w2r, 0, nc * sizeof(float));
        for (size_t p = i; p < cnt; p++) {
            const float tp = t[i * ldt + p];
            if (tp != 0.0f) {
                eig_axpy_f32(tp, w1 + p * nc, w2r, nc);
            }
        }
    }

    for (size_t bi = 0u; bi < (h + EIG_MR32 - 1u) / EIG_MR32; bi++) {
        const size_t i = bi * EIG_MR32;
        const size_t rows = h - i < EIG_MR32 ? h - i : EIG_MR32;
        pack_trans_f32(v + i * ldv, ldv, rows, cnt, ap + bi * cnt * EIG_MR32);
    }
    for (size_t bj = 0u; bj < (nc + EIG_NR32 - 1u) / EIG_NR32; bj++) {
        const size_t j = bj * EIG_NR32;
        const size_t cols = nc - j < EIG_NR32 ? nc - j : EIG_NR32;
        pack_copy_f32(w2 + j, nc, cnt, cols, bp + bj * cnt * EIG_NR32);
    }
    eig_gemm_local_f32(ap, bp, z_sub, ldz, h, nc, cnt, 2);
}

// Stage-1 panel metadata for Stage-4 back-transform:
//   Each step s applies (I - V1[s] * T1[s] * V1[s]^T) to rows [r0 .. m_tot-1].
typedef struct {
    uint32_t r0;
    uint32_t m_rows;
    uint32_t jb;
    size_t v_off; // offset in flat v1 buffer (dense m_rows x jb)
    size_t t_off; // offset in flat t1 buffer (jb x jb)
} eig_stage1_blk;

typedef struct {
    uint32_t row_beg;
    uint32_t h;
    uint32_t cnt;
    size_t vt_off;
    size_t t_off;
    size_t vn_off;
    size_t src_v_off;
    size_t src_t_off;
    uint8_t is_s1;
} eig_bt_op;

typedef struct {
    size_t n_ops;
    const eig_bt_op *ops;
    const double *bv_d, *bt_d, *s1v_d, *s1t_d;
    double *pack_d;
    const float *bv_f, *bt_f, *s1v_f, *s1t_f;
    float *pack_f;
    uint32_t nthreads;
} eig_bt_pack_ctx;

static void eig_bt_pack_f64_part(void *vctx, uint32_t tid)
{
    eig_bt_pack_ctx *ctx = (eig_bt_pack_ctx *)vctx;
    const size_t i0 = (ctx->n_ops * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t i1 = (ctx->n_ops * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t oi = i0; oi < i1; oi++) {
        const eig_bt_op *op = &ctx->ops[oi];
        const size_t h = op->h;
        const size_t cnt = op->cnt;
        const double *v =
            (op->is_s1 ? ctx->s1v_d : ctx->bv_d) + op->src_v_off;
        const double *t =
            (op->is_s1 ? ctx->s1t_d : ctx->bt_d) + op->src_t_off;
        double *vt_dst = ctx->pack_d + op->vt_off;
        double *t_dst = ctx->pack_d + op->t_off;
        double *vn_dst = ctx->pack_d + op->vn_off;
        for (size_t bi = 0u; bi < (cnt + EIG_MR64 - 1u) / EIG_MR64; bi++) {
            const size_t i = bi * EIG_MR64;
            const size_t rows = cnt - i < EIG_MR64 ? cnt - i : EIG_MR64;
            pack_copy_f64(v + i, cnt, h, rows, EIG_MR64,
                          vt_dst + bi * h * EIG_MR64);
            pack_trans_f64(t + i * cnt, cnt, rows, cnt, EIG_MR64,
                           t_dst + bi * cnt * EIG_MR64);
        }
        for (size_t bi = 0u; bi < (h + EIG_MR64 - 1u) / EIG_MR64; bi++) {
            const size_t i = bi * EIG_MR64;
            const size_t rows = h - i < EIG_MR64 ? h - i : EIG_MR64;
            pack_trans_f64(v + i * cnt, cnt, rows, cnt, EIG_MR64,
                           vn_dst + bi * cnt * EIG_MR64);
        }
    }
}

static void eig_bt_pack_f32_part(void *vctx, uint32_t tid)
{
    eig_bt_pack_ctx *ctx = (eig_bt_pack_ctx *)vctx;
    const size_t i0 = (ctx->n_ops * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t i1 = (ctx->n_ops * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t oi = i0; oi < i1; oi++) {
        const eig_bt_op *op = &ctx->ops[oi];
        const size_t h = op->h;
        const size_t cnt = op->cnt;
        const float *v =
            (op->is_s1 ? ctx->s1v_f : ctx->bv_f) + op->src_v_off;
        const float *t =
            (op->is_s1 ? ctx->s1t_f : ctx->bt_f) + op->src_t_off;
        float *vt_dst = ctx->pack_f + op->vt_off;
        float *t_dst = ctx->pack_f + op->t_off;
        float *vn_dst = ctx->pack_f + op->vn_off;
        for (size_t bi = 0u; bi < (cnt + EIG_MR32 - 1u) / EIG_MR32; bi++) {
            const size_t i = bi * EIG_MR32;
            const size_t rows = cnt - i < EIG_MR32 ? cnt - i : EIG_MR32;
            pack_copy_f32(v + i, cnt, h, rows, vt_dst + bi * h * EIG_MR32);
            pack_trans_f32(t + i * cnt, cnt, rows, cnt,
                           t_dst + bi * cnt * EIG_MR32);
        }
        for (size_t bi = 0u; bi < (h + EIG_MR32 - 1u) / EIG_MR32; bi++) {
            const size_t i = bi * EIG_MR32;
            const size_t rows = h - i < EIG_MR32 ? h - i : EIG_MR32;
            pack_trans_f32(v + i * cnt, cnt, rows, cnt,
                           vn_dst + bi * cnt * EIG_MR32);
        }
    }
}

__arm_locally_streaming __arm_new("za") static void
eig_backtr_strip_sme_f64(size_t m_out, size_t n_panels, size_t max_cnt,
                         const eig_bt_op *ops, size_t n_ops,
                         const double *pack_d, double *z_loc, double *w1,
                         double *w2)
{
    const size_t p_stride = m_out * EIG_NR64;
    const size_t w_stride = max_cnt * EIG_NR64;
    for (size_t oi = 0u; oi < n_ops; oi++) {
        const eig_bt_op *op = &ops[oi];
        const size_t rb = op->row_beg;
        const size_t h = op->h;
        const size_t cnt = op->cnt;
        const double *vt_p = pack_d + op->vt_off;
        const double *t_p = pack_d + op->t_off;
        const double *vn_p = pack_d + op->vn_off;

        // 1. W1 (cnt x 32) = V^T * Z_sub for all panels (chunk h <= 512 for L1D)
        for (size_t k0 = 0u; k0 < h; k0 += 512u) {
            const size_t kc = h - k0 < 512u ? h - k0 : 512u;
            const int mode = (k0 == 0u) ? 0 : 1;
            for (size_t bi = 0u; bi < (cnt + EIG_MR64 - 1u) / EIG_MR64; bi++) {
                const size_t i = bi * EIG_MR64;
                const uint32_t rows =
                    (uint32_t)(cnt - i < EIG_MR64 ? cnt - i : EIG_MR64);
                const double *ap = vt_p + bi * h * EIG_MR64 + k0 * EIG_MR64;
                for (size_t p = 0u; p < n_panels; p++) {
                    const double *bp =
                        z_loc + p * p_stride + (rb + k0) * EIG_NR64;
                    double *cp = w1 + p * w_stride + i * EIG_NR64;
                    eig_rect_f64_inner(ap, bp, cp, EIG_NR64, rows, EIG_NR64, kc,
                                       mode, 0);
                }
            }
        }
        // 2. W2 (cnt x 32) = T * W1
        for (size_t bi = 0u; bi < (cnt + EIG_MR64 - 1u) / EIG_MR64; bi++) {
            const size_t i = bi * EIG_MR64;
            const uint32_t rows =
                (uint32_t)(cnt - i < EIG_MR64 ? cnt - i : EIG_MR64);
            const double *ap = t_p + bi * cnt * EIG_MR64;
            for (size_t p = 0u; p < n_panels; p++) {
                const double *bp = w1 + p * w_stride;
                double *cp = w2 + p * w_stride + i * EIG_NR64;
                eig_rect_f64_inner(ap, bp, cp, EIG_NR64, rows, EIG_NR64, cnt, 0,
                                   0);
            }
        }
        // 3. Z_sub (h x 32) -= V * W2
        for (size_t bi = 0u; bi < (h + EIG_MR64 - 1u) / EIG_MR64; bi++) {
            const size_t i = bi * EIG_MR64;
            const uint32_t rows =
                (uint32_t)(h - i < EIG_MR64 ? h - i : EIG_MR64);
            const double *ap = vn_p + bi * cnt * EIG_MR64;
            for (size_t p = 0u; p < n_panels; p++) {
                const double *bp = w2 + p * w_stride;
                double *cp = z_loc + p * p_stride + (rb + i) * EIG_NR64;
                eig_rect_f64_inner(ap, bp, cp, EIG_NR64, rows, EIG_NR64, cnt, 2,
                                   0);
            }
        }
    }
}

__arm_locally_streaming __arm_new("za") static void
eig_backtr_strip_sme_f32(size_t m_out, size_t n_panels, size_t max_cnt,
                         const eig_bt_op *ops, size_t n_ops,
                         const float *pack_f, float *z_loc, float *w1,
                         float *w2)
{
    const size_t p_stride = m_out * EIG_NR32;
    const size_t w_stride = max_cnt * EIG_NR32;
    for (size_t oi = 0u; oi < n_ops; oi++) {
        const eig_bt_op *op = &ops[oi];
        const size_t rb = op->row_beg;
        const size_t h = op->h;
        const size_t cnt = op->cnt;
        const float *vt_p = pack_f + op->vt_off;
        const float *t_p = pack_f + op->t_off;
        const float *vn_p = pack_f + op->vn_off;

        for (size_t k0 = 0u; k0 < h; k0 += 512u) {
            const size_t kc = h - k0 < 512u ? h - k0 : 512u;
            const int mode = (k0 == 0u) ? 0 : 1;
            for (size_t bi = 0u; bi < (cnt + EIG_MR32 - 1u) / EIG_MR32; bi++) {
                const size_t i = bi * EIG_MR32;
                const uint32_t rows =
                    (uint32_t)(cnt - i < EIG_MR32 ? cnt - i : EIG_MR32);
                const float *ap = vt_p + bi * h * EIG_MR32 + k0 * EIG_MR32;
                for (size_t p = 0u; p < n_panels; p++) {
                    const float *bp =
                        z_loc + p * p_stride + (rb + k0) * EIG_NR32;
                    float *cp = w1 + p * w_stride + i * EIG_NR32;
                    eig_sq_f32_inner(ap, bp, cp, EIG_NR32, rows, EIG_NR32, kc,
                                     mode, 0);
                }
            }
        }
        for (size_t bi = 0u; bi < (cnt + EIG_MR32 - 1u) / EIG_MR32; bi++) {
            const size_t i = bi * EIG_MR32;
            const uint32_t rows =
                (uint32_t)(cnt - i < EIG_MR32 ? cnt - i : EIG_MR32);
            const float *ap = t_p + bi * cnt * EIG_MR32;
            for (size_t p = 0u; p < n_panels; p++) {
                const float *bp = w1 + p * w_stride;
                float *cp = w2 + p * w_stride + i * EIG_NR32;
                eig_sq_f32_inner(ap, bp, cp, EIG_NR32, rows, EIG_NR32, cnt, 0,
                                 0);
            }
        }
        for (size_t bi = 0u; bi < (h + EIG_MR32 - 1u) / EIG_MR32; bi++) {
            const size_t i = bi * EIG_MR32;
            const uint32_t rows =
                (uint32_t)(h - i < EIG_MR32 ? h - i : EIG_MR32);
            const float *ap = vn_p + bi * cnt * EIG_MR32;
            for (size_t p = 0u; p < n_panels; p++) {
                const float *bp = w2 + p * w_stride;
                float *cp = z_loc + p * p_stride + (rb + i) * EIG_NR32;
                eig_sq_f32_inner(ap, bp, cp, EIG_NR32, rows, EIG_NR32, cnt, 2,
                                 0);
            }
        }
    }
}

typedef struct {
    size_t m_out;
    size_t n_in;
    size_t c_start, c_end;
    size_t strip_w;
    size_t n_strips;
    const eig_bt_op *ops;
    size_t n_ops;
    const eig_wy_blk *bulge_blks;
    size_t n_bulge;
    const eig_stage1_blk *s1_blks;
    size_t n_s1;
    // FP64 pointers
    const double *z_in_d;
    size_t ldz_in;
    double *out_d;
    size_t ld_out;
    const double *bv_d;
    const double *bt_d;
    const double *s1v_d;
    const double *s1t_d;
    const double *pack_d;
    double *thr_scr_d;
    // FP32 pointers
    const float *z_in_f;
    float *out_f;
    const float *bv_f;
    const float *bt_f;
    const float *s1v_f;
    const float *s1t_f;
    const float *pack_f;
    float *thr_scr_f;
    size_t thr_stride;
    size_t max_h;
    size_t max_cnt;
    int use_sme;
    _Atomic size_t next_strip;
    _Atomic int err;
} eig_backtr_ctx;

static void eig_backtr_part(void *vctx, uint32_t tid)
{
    eig_backtr_ctx *ctx = (eig_backtr_ctx *)vctx;
    const size_t sw = ctx->strip_w;
    const size_t m_out = ctx->m_out;
    const size_t n_in = ctx->n_in;
    const size_t max_cnt = ctx->max_cnt;

    if (ctx->out_d != NULL) {
        if (ctx->use_sme) {
            const size_t max_panels = (sw + EIG_NR64 - 1u) / EIG_NR64;
            double *base = ctx->thr_scr_d + (size_t)tid * ctx->thr_stride;
            double *z_loc = base;
            double *w1 = z_loc + max_panels * m_out * EIG_NR64;
            double *w2 = w1 + max_panels * max_cnt * EIG_NR64;
            for (;;) {
                const size_t s = atomic_fetch_add_explicit(
                    &ctx->next_strip, 1u, memory_order_relaxed);
                if (s >= ctx->n_strips) {
                    break;
                }
                const size_t c0 = ctx->c_start + s * sw;
                const size_t nc = ctx->c_end - c0 < sw ? ctx->c_end - c0 : sw;
                const size_t n_panels = (nc + EIG_NR64 - 1u) / EIG_NR64;
                for (size_t p = 0u; p < n_panels; p++) {
                    const size_t pc0 = c0 + p * EIG_NR64;
                    const size_t rem =
                        ctx->c_end - pc0 < EIG_NR64 ? ctx->c_end - pc0 : EIG_NR64;
                    double *zp = z_loc + p * m_out * EIG_NR64;
                    if (rem == EIG_NR64) {
                        for (size_t r = 0u; r < n_in; r++) {
                            copy_32d(zp + r * EIG_NR64,
                                     ctx->z_in_d + r * ctx->ldz_in + pc0);
                        }
                    } else {
                        for (size_t r = 0u; r < n_in; r++) {
                            double *dr = zp + r * EIG_NR64;
                            memcpy(dr, ctx->z_in_d + r * ctx->ldz_in + pc0,
                                   rem * sizeof(double));
                            memset(dr + rem, 0,
                                   (EIG_NR64 - rem) * sizeof(double));
                        }
                    }
                    if (n_in < m_out) {
                        memset(zp + n_in * EIG_NR64, 0,
                               (m_out - n_in) * EIG_NR64 * sizeof(double));
                    }
                }
                eig_backtr_strip_sme_f64(m_out, n_panels, max_cnt, ctx->ops,
                                         ctx->n_ops, ctx->pack_d, z_loc, w1,
                                         w2);
                for (size_t p = 0u; p < n_panels; p++) {
                    const size_t pc0 = c0 + p * EIG_NR64;
                    const size_t rem =
                        ctx->c_end - pc0 < EIG_NR64 ? ctx->c_end - pc0 : EIG_NR64;
                    const double *zp = z_loc + p * m_out * EIG_NR64;
                    if (rem == EIG_NR64) {
                        for (size_t r = 0u; r < m_out; r++) {
                            copy_32d(ctx->out_d + r * ctx->ld_out + pc0,
                                     zp + r * EIG_NR64);
                        }
                    } else {
                        for (size_t r = 0u; r < m_out; r++) {
                            memcpy(ctx->out_d + r * ctx->ld_out + pc0,
                                   zp + r * EIG_NR64, rem * sizeof(double));
                        }
                    }
                }
            }
            return;
        }
        double *z_loc = (double *)eig_alloc(m_out * sw * sizeof(double));
        double *w1 = (double *)eig_alloc(max_cnt * sw * sizeof(double));
        double *w2 = (double *)eig_alloc(max_cnt * sw * sizeof(double));
        if (z_loc == NULL || w1 == NULL || w2 == NULL) {
            free(z_loc);
            free(w1);
            free(w2);
            atomic_store_explicit(&ctx->err, (int)BM_ERR_MEMORY,
                                  memory_order_relaxed);
            return;
        }
        for (;;) {
            const size_t s = atomic_fetch_add_explicit(&ctx->next_strip, 1u,
                                                       memory_order_relaxed);
            if (s >= ctx->n_strips) {
                break;
            }
            const size_t c0 = ctx->c_start + s * sw;
            const size_t nc = ctx->c_end - c0 < sw ? ctx->c_end - c0 : sw;
            for (size_t r = 0u; r < n_in; r++) {
                memcpy(z_loc + r * nc, ctx->z_in_d + r * ctx->ldz_in + c0,
                       nc * sizeof(double));
            }
            for (size_t r = n_in; r < m_out; r++) {
                memset(z_loc + r * nc, 0, nc * sizeof(double));
            }
            for (size_t bi = 0u; bi < ctx->n_bulge; bi++) {
                const eig_wy_blk *bk = &ctx->bulge_blks[bi];
                eig_apply_wy_strip_f64(bk->h, bk->cnt, nc,
                                       ctx->bv_d + bk->v_off, bk->cnt,
                                       ctx->bt_d + bk->t_off, bk->cnt,
                                       z_loc + (size_t)bk->row_beg * nc, nc, w1,
                                       w2, NULL, NULL, 0);
            }
            for (size_t si = ctx->n_s1; si > 0u; si--) {
                const eig_stage1_blk *sb = &ctx->s1_blks[si - 1u];
                eig_apply_wy_strip_f64(sb->m_rows, sb->jb, nc,
                                       ctx->s1v_d + sb->v_off, sb->jb,
                                       ctx->s1t_d + sb->t_off, sb->jb,
                                       z_loc + (size_t)sb->r0 * nc, nc, w1, w2,
                                       NULL, NULL, 0);
            }
            for (size_t r = 0u; r < m_out; r++) {
                memcpy(ctx->out_d + r * ctx->ld_out + c0, z_loc + r * nc,
                       nc * sizeof(double));
            }
        }
        free(z_loc);
        free(w1);
        free(w2);
    } else {
        if (ctx->use_sme) {
            const size_t max_panels = (sw + EIG_NR32 - 1u) / EIG_NR32;
            float *base = ctx->thr_scr_f + (size_t)tid * ctx->thr_stride;
            float *z_loc = base;
            float *w1 = z_loc + max_panels * m_out * EIG_NR32;
            float *w2 = w1 + max_panels * max_cnt * EIG_NR32;
            for (;;) {
                const size_t s = atomic_fetch_add_explicit(
                    &ctx->next_strip, 1u, memory_order_relaxed);
                if (s >= ctx->n_strips) {
                    break;
                }
                const size_t c0 = ctx->c_start + s * sw;
                const size_t nc = ctx->c_end - c0 < sw ? ctx->c_end - c0 : sw;
                const size_t n_panels = (nc + EIG_NR32 - 1u) / EIG_NR32;
                for (size_t p = 0u; p < n_panels; p++) {
                    const size_t pc0 = c0 + p * EIG_NR32;
                    const size_t rem =
                        ctx->c_end - pc0 < EIG_NR32 ? ctx->c_end - pc0 : EIG_NR32;
                    float *zp = z_loc + p * m_out * EIG_NR32;
                    if (rem == EIG_NR32) {
                        for (size_t r = 0u; r < n_in; r++) {
                            copy_32f(zp + r * EIG_NR32,
                                     ctx->z_in_f + r * ctx->ldz_in + pc0);
                        }
                    } else {
                        for (size_t r = 0u; r < n_in; r++) {
                            float *dr = zp + r * EIG_NR32;
                            memcpy(dr, ctx->z_in_f + r * ctx->ldz_in + pc0,
                                   rem * sizeof(float));
                            memset(dr + rem, 0,
                                   (EIG_NR32 - rem) * sizeof(float));
                        }
                    }
                    if (n_in < m_out) {
                        memset(zp + n_in * EIG_NR32, 0,
                               (m_out - n_in) * EIG_NR32 * sizeof(float));
                    }
                }
                eig_backtr_strip_sme_f32(m_out, n_panels, max_cnt, ctx->ops,
                                         ctx->n_ops, ctx->pack_f, z_loc, w1,
                                         w2);
                for (size_t p = 0u; p < n_panels; p++) {
                    const size_t pc0 = c0 + p * EIG_NR32;
                    const size_t rem =
                        ctx->c_end - pc0 < EIG_NR32 ? ctx->c_end - pc0 : EIG_NR32;
                    const float *zp = z_loc + p * m_out * EIG_NR32;
                    if (rem == EIG_NR32) {
                        for (size_t r = 0u; r < m_out; r++) {
                            copy_32f(ctx->out_f + r * ctx->ld_out + pc0,
                                     zp + r * EIG_NR32);
                        }
                    } else {
                        for (size_t r = 0u; r < m_out; r++) {
                            memcpy(ctx->out_f + r * ctx->ld_out + pc0,
                                   zp + r * EIG_NR32, rem * sizeof(float));
                        }
                    }
                }
            }
            return;
        }
        float *z_loc = (float *)eig_alloc(m_out * sw * sizeof(float));
        float *w1 = (float *)eig_alloc(max_cnt * sw * sizeof(float));
        float *w2 = (float *)eig_alloc(max_cnt * sw * sizeof(float));
        if (z_loc == NULL || w1 == NULL || w2 == NULL) {
            free(z_loc);
            free(w1);
            free(w2);
            atomic_store_explicit(&ctx->err, (int)BM_ERR_MEMORY,
                                  memory_order_relaxed);
            return;
        }
        for (;;) {
            const size_t s = atomic_fetch_add_explicit(&ctx->next_strip, 1u,
                                                       memory_order_relaxed);
            if (s >= ctx->n_strips) {
                break;
            }
            const size_t c0 = ctx->c_start + s * sw;
            const size_t nc = ctx->c_end - c0 < sw ? ctx->c_end - c0 : sw;
            for (size_t r = 0u; r < n_in; r++) {
                memcpy(z_loc + r * nc, ctx->z_in_f + r * ctx->ldz_in + c0,
                       nc * sizeof(float));
            }
            for (size_t r = n_in; r < m_out; r++) {
                memset(z_loc + r * nc, 0, nc * sizeof(float));
            }
            for (size_t bi = 0u; bi < ctx->n_bulge; bi++) {
                const eig_wy_blk *bk = &ctx->bulge_blks[bi];
                eig_apply_wy_strip_f32(bk->h, bk->cnt, nc,
                                       ctx->bv_f + bk->v_off, bk->cnt,
                                       ctx->bt_f + bk->t_off, bk->cnt,
                                       z_loc + (size_t)bk->row_beg * nc, nc, w1,
                                       w2, NULL, NULL, 0);
            }
            for (size_t si = ctx->n_s1; si > 0u; si--) {
                const eig_stage1_blk *sb = &ctx->s1_blks[si - 1u];
                eig_apply_wy_strip_f32(sb->m_rows, sb->jb, nc,
                                       ctx->s1v_f + sb->v_off, sb->jb,
                                       ctx->s1t_f + sb->t_off, sb->jb,
                                       z_loc + (size_t)sb->r0 * nc, nc, w1, w2,
                                       NULL, NULL, 0);
            }
            for (size_t r = 0u; r < m_out; r++) {
                memcpy(ctx->out_f + r * ctx->ld_out + c0, z_loc + r * nc,
                       nc * sizeof(float));
            }
        }
        free(z_loc);
        free(w1);
        free(w2);
    }
}

static bm_status eig_run_backtr_f64(size_t m_out, size_t n_in, size_t c_start,
                                    size_t c_end, const double *z_in,
                                    size_t ldz_in, double *out, size_t ld_out,
                                    const eig_wy_blk *bulge_blks,
                                    size_t n_bulge, const double *bv,
                                    const double *bt,
                                    const eig_stage1_blk *s1_blks, size_t n_s1,
                                    const double *s1v, const double *s1t,
                                    uint32_t threads)
{
    if (c_start >= c_end) {
        return BM_OK;
    }
    const size_t cols = c_end - c_start;
    size_t max_h = 1u, max_cnt = 1u;
    for (size_t i = 0u; i < n_bulge; i++) {
        if (bulge_blks[i].h > max_h) {
            max_h = bulge_blks[i].h;
        }
        if (bulge_blks[i].cnt > max_cnt) {
            max_cnt = bulge_blks[i].cnt;
        }
    }
    for (size_t i = 0u; i < n_s1; i++) {
        if (s1_blks[i].m_rows > max_h) {
            max_h = s1_blks[i].m_rows;
        }
        if (s1_blks[i].jb > max_cnt) {
            max_cnt = s1_blks[i].jb;
        }
    }
    const size_t strip_w = cols >= 256u ? 128u : (cols >= 64u ? 64u : cols);
    const size_t n_strips = (cols + strip_w - 1u) / strip_w;
    const uint32_t nt = n_strips > 1u ? eig_sme_threads(threads) : 1u;
    const uint32_t use_nt = nt < (uint32_t)n_strips ? nt : (uint32_t)n_strips;
    const int use_sme = bm_sme_f64_present() && cols >= 16u &&
                        (n_bulge + n_s1) > 0u;

    eig_bt_op *ops = NULL;
    size_t n_ops = 0u;
    double *pack_d = NULL;
    size_t pack_bytes = 0u;
    double *thr_scr_d = NULL;
    size_t thr_bytes = 0u;
    size_t thr_stride = 0u;

    if (use_sme) {
        ops = (eig_bt_op *)eig_alloc((n_bulge + n_s1) * sizeof(eig_bt_op));
        if (ops == NULL) {
            return BM_ERR_MEMORY;
        }
        size_t p_off = 0u;
        for (size_t i = 0u; i < n_bulge; i++) {
            const eig_wy_blk *bk = &bulge_blks[i];
            if (bk->h == 0u || bk->cnt == 0u) {
                continue;
            }
            eig_bt_op *op = &ops[n_ops++];
            op->row_beg = bk->row_beg;
            op->h = bk->h;
            op->cnt = bk->cnt;
            op->src_v_off = bk->v_off;
            op->src_t_off = bk->t_off;
            op->is_s1 = 0u;
            const size_t c_pad = align_up_sz(bk->cnt, EIG_MR64);
            const size_t h_pad = align_up_sz(bk->h, EIG_MR64);
            op->vt_off = p_off;
            p_off += c_pad * bk->h;
            op->t_off = p_off;
            p_off += c_pad * bk->cnt;
            op->vn_off = p_off;
            p_off += h_pad * bk->cnt;
        }
        for (size_t si = n_s1; si > 0u; si--) {
            const eig_stage1_blk *sb = &s1_blks[si - 1u];
            if (sb->m_rows == 0u || sb->jb == 0u) {
                continue;
            }
            eig_bt_op *op = &ops[n_ops++];
            op->row_beg = sb->r0;
            op->h = sb->m_rows;
            op->cnt = sb->jb;
            op->src_v_off = sb->v_off;
            op->src_t_off = sb->t_off;
            op->is_s1 = 1u;
            const size_t c_pad = align_up_sz(sb->jb, EIG_MR64);
            const size_t h_pad = align_up_sz(sb->m_rows, EIG_MR64);
            op->vt_off = p_off;
            p_off += c_pad * sb->m_rows;
            op->t_off = p_off;
            p_off += c_pad * sb->jb;
            op->vn_off = p_off;
            p_off += h_pad * sb->jb;
        }
        const size_t max_panels = (strip_w + EIG_NR64 - 1u) / EIG_NR64;
        thr_stride = align_up_sz(
            max_panels * (m_out + 2u * max_cnt) * EIG_NR64, 16u);
        pack_d = (double *)eig_scratch_acquire(
            (p_off > 0u ? p_off : 1u) * sizeof(double), &pack_bytes);
        thr_scr_d = (double *)eig_scratch_acquire(
            (size_t)use_nt * thr_stride * sizeof(double), &thr_bytes);
        if (pack_d == NULL || thr_scr_d == NULL) {
            free(ops);
            eig_scratch_release(pack_d, pack_bytes);
            eig_scratch_release(thr_scr_d, thr_bytes);
            return BM_ERR_MEMORY;
        }
        const uint32_t pth =
            n_ops >= 8u ? eig_clamp_threads(threads, 10u) : 1u;
        eig_bt_pack_ctx pctx = {
            .n_ops = n_ops,
            .ops = ops,
            .bv_d = bv,
            .bt_d = bt,
            .s1v_d = s1v,
            .s1t_d = s1t,
            .pack_d = pack_d,
            .nthreads = pth,
        };
        if (pth > 1u) {
            bm_sme_pool_run(eig_bt_pack_f64_part, &pctx, pth);
        } else {
            eig_bt_pack_f64_part(&pctx, 0u);
        }
    }

    eig_backtr_ctx ctx = {
        .m_out = m_out,
        .n_in = n_in,
        .c_start = c_start,
        .c_end = c_end,
        .strip_w = strip_w,
        .n_strips = n_strips,
        .ops = ops,
        .n_ops = n_ops,
        .bulge_blks = bulge_blks,
        .n_bulge = n_bulge,
        .s1_blks = s1_blks,
        .n_s1 = n_s1,
        .z_in_d = z_in,
        .ldz_in = ldz_in,
        .out_d = out,
        .ld_out = ld_out,
        .bv_d = bv,
        .bt_d = bt,
        .s1v_d = s1v,
        .s1t_d = s1t,
        .pack_d = pack_d,
        .thr_scr_d = thr_scr_d,
        .thr_stride = thr_stride,
        .max_h = max_h,
        .max_cnt = max_cnt,
        .use_sme = use_sme,
    };
    atomic_init(&ctx.next_strip, 0u);
    atomic_init(&ctx.err, 0);
    if (use_nt > 1u) {
        bm_sme_pool_run(eig_backtr_part, &ctx, use_nt);
    } else {
        eig_backtr_part(&ctx, 0u);
    }
    bm_status st = (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
    free(ops);
    eig_scratch_release(pack_d, pack_bytes);
    eig_scratch_release(thr_scr_d, thr_bytes);
    return st;
}

static bm_status eig_run_backtr_f32(size_t m_out, size_t n_in, size_t c_start,
                                    size_t c_end, const float *z_in,
                                    size_t ldz_in, float *out, size_t ld_out,
                                    const eig_wy_blk *bulge_blks,
                                    size_t n_bulge, const float *bv,
                                    const float *bt,
                                    const eig_stage1_blk *s1_blks, size_t n_s1,
                                    const float *s1v, const float *s1t,
                                    uint32_t threads)
{
    if (c_start >= c_end) {
        return BM_OK;
    }
    const size_t cols = c_end - c_start;
    size_t max_h = 1u, max_cnt = 1u;
    for (size_t i = 0u; i < n_bulge; i++) {
        if (bulge_blks[i].h > max_h) {
            max_h = bulge_blks[i].h;
        }
        if (bulge_blks[i].cnt > max_cnt) {
            max_cnt = bulge_blks[i].cnt;
        }
    }
    for (size_t i = 0u; i < n_s1; i++) {
        if (s1_blks[i].m_rows > max_h) {
            max_h = s1_blks[i].m_rows;
        }
        if (s1_blks[i].jb > max_cnt) {
            max_cnt = s1_blks[i].jb;
        }
    }
    const size_t strip_w = cols >= 256u ? 128u : (cols >= 64u ? 64u : cols);
    const size_t n_strips = (cols + strip_w - 1u) / strip_w;
    const uint32_t nt = n_strips > 1u ? eig_sme_threads(threads) : 1u;
    const uint32_t use_nt = nt < (uint32_t)n_strips ? nt : (uint32_t)n_strips;
    const int use_sme = bm_sme_present() && cols >= 16u &&
                        (n_bulge + n_s1) > 0u;

    eig_bt_op *ops = NULL;
    size_t n_ops = 0u;
    float *pack_f = NULL;
    size_t pack_bytes = 0u;
    float *thr_scr_f = NULL;
    size_t thr_bytes = 0u;
    size_t thr_stride = 0u;

    if (use_sme) {
        ops = (eig_bt_op *)eig_alloc((n_bulge + n_s1) * sizeof(eig_bt_op));
        if (ops == NULL) {
            return BM_ERR_MEMORY;
        }
        size_t p_off = 0u;
        for (size_t i = 0u; i < n_bulge; i++) {
            const eig_wy_blk *bk = &bulge_blks[i];
            if (bk->h == 0u || bk->cnt == 0u) {
                continue;
            }
            eig_bt_op *op = &ops[n_ops++];
            op->row_beg = bk->row_beg;
            op->h = bk->h;
            op->cnt = bk->cnt;
            op->src_v_off = bk->v_off;
            op->src_t_off = bk->t_off;
            op->is_s1 = 0u;
            const size_t c_pad = align_up_sz(bk->cnt, EIG_MR32);
            const size_t h_pad = align_up_sz(bk->h, EIG_MR32);
            op->vt_off = p_off;
            p_off += c_pad * bk->h;
            op->t_off = p_off;
            p_off += c_pad * bk->cnt;
            op->vn_off = p_off;
            p_off += h_pad * bk->cnt;
        }
        for (size_t si = n_s1; si > 0u; si--) {
            const eig_stage1_blk *sb = &s1_blks[si - 1u];
            if (sb->m_rows == 0u || sb->jb == 0u) {
                continue;
            }
            eig_bt_op *op = &ops[n_ops++];
            op->row_beg = sb->r0;
            op->h = sb->m_rows;
            op->cnt = sb->jb;
            op->src_v_off = sb->v_off;
            op->src_t_off = sb->t_off;
            op->is_s1 = 1u;
            const size_t c_pad = align_up_sz(sb->jb, EIG_MR32);
            const size_t h_pad = align_up_sz(sb->m_rows, EIG_MR32);
            op->vt_off = p_off;
            p_off += c_pad * sb->m_rows;
            op->t_off = p_off;
            p_off += c_pad * sb->jb;
            op->vn_off = p_off;
            p_off += h_pad * sb->jb;
        }
        const size_t max_panels = (strip_w + EIG_NR32 - 1u) / EIG_NR32;
        thr_stride = align_up_sz(
            max_panels * (m_out + 2u * max_cnt) * EIG_NR32, 32u);
        pack_f = (float *)eig_scratch_acquire(
            (p_off > 0u ? p_off : 1u) * sizeof(float), &pack_bytes);
        thr_scr_f = (float *)eig_scratch_acquire(
            (size_t)use_nt * thr_stride * sizeof(float), &thr_bytes);
        if (pack_f == NULL || thr_scr_f == NULL) {
            free(ops);
            eig_scratch_release(pack_f, pack_bytes);
            eig_scratch_release(thr_scr_f, thr_bytes);
            return BM_ERR_MEMORY;
        }
        const uint32_t pth =
            n_ops >= 8u ? eig_clamp_threads(threads, 10u) : 1u;
        eig_bt_pack_ctx pctx = {
            .n_ops = n_ops,
            .ops = ops,
            .bv_f = bv,
            .bt_f = bt,
            .s1v_f = s1v,
            .s1t_f = s1t,
            .pack_f = pack_f,
            .nthreads = pth,
        };
        if (pth > 1u) {
            bm_sme_pool_run(eig_bt_pack_f32_part, &pctx, pth);
        } else {
            eig_bt_pack_f32_part(&pctx, 0u);
        }
    }

    eig_backtr_ctx ctx = {
        .m_out = m_out,
        .n_in = n_in,
        .c_start = c_start,
        .c_end = c_end,
        .strip_w = strip_w,
        .n_strips = n_strips,
        .ops = ops,
        .n_ops = n_ops,
        .bulge_blks = bulge_blks,
        .n_bulge = n_bulge,
        .s1_blks = s1_blks,
        .n_s1 = n_s1,
        .z_in_f = z_in,
        .ldz_in = ldz_in,
        .out_f = out,
        .ld_out = ld_out,
        .bv_f = bv,
        .bt_f = bt,
        .s1v_f = s1v,
        .s1t_f = s1t,
        .pack_f = pack_f,
        .thr_scr_f = thr_scr_f,
        .thr_stride = thr_stride,
        .max_h = max_h,
        .max_cnt = max_cnt,
        .use_sme = use_sme,
    };
    atomic_init(&ctx.next_strip, 0u);
    atomic_init(&ctx.err, 0);
    if (use_nt > 1u) {
        bm_sme_pool_run(eig_backtr_part, &ctx, use_nt);
    } else {
        eig_backtr_part(&ctx, 0u);
    }
    bm_status st = (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
    free(ops);
    eig_scratch_release(pack_f, pack_bytes);
    eig_scratch_release(thr_scr_f, thr_bytes);
    return st;
}

// Hidden FP32 bulge WY build + CPU column-slice back-transform helpers for
// src/gpu_eigen.m.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_build_bulge_wy_f32(uint32_t n, uint32_t b, uint32_t g,
                                const size_t *sweep_off, const float *v_raw,
                                const float *tau_raw, void **blks_out,
                                size_t *n_blks_out, float **v_blks_out,
                                size_t *v_tot_out, float **t_blks_out,
                                size_t *t_tot_out, uint32_t threads)
{
    eig_wy_blk *blks = NULL;
    size_t n_blks = 0u, v_tot = 0u, t_tot = 0u;
    bm_status st =
        eig_plan_bulge_wy(n, b, g, &blks, &n_blks, &v_tot, &t_tot);
    if (st != BM_OK) {
        return st;
    }
    float *vb = (float *)eig_alloc((v_tot > 0u ? v_tot : 1u) * sizeof(float));
    float *tb = (float *)eig_alloc((t_tot > 0u ? t_tot : 1u) * sizeof(float));
    if (vb == NULL || tb == NULL) {
        free(blks);
        free(vb);
        free(tb);
        return BM_ERR_MEMORY;
    }
    const uint32_t nt =
        n_blks >= 16u ? eig_clamp_threads(threads, 10u) : 1u;
    eig_wy_build_ctx bctx = {
        .n = n,
        .b = b,
        .g = g,
        .n_blks = n_blks,
        .blks = blks,
        .sweep_off = sweep_off,
        .v_raw_f = v_raw,
        .tau_raw_f = tau_raw,
        .v_blks_f = vb,
        .t_blks_f = tb,
        .nthreads = nt,
    };
    if (nt > 1u) {
        bm_sme_pool_run(eig_wy_build_part, &bctx, nt);
    } else {
        eig_wy_build_part(&bctx, 0u);
    }
    *blks_out = blks;
    *n_blks_out = n_blks;
    *v_blks_out = vb;
    *v_tot_out = v_tot;
    *t_blks_out = tb;
    *t_tot_out = t_tot;
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_backtr_slice_f32(uint32_t m_out, uint32_t n_in, uint32_t c_start,
                              uint32_t c_end, const float *z_in,
                              uint32_t ldz_in, float *out, uint32_t ld_out,
                              const void *bulge_blks, size_t n_bulge,
                              const float *bv, const float *bt,
                              const void *s1_blks, size_t n_s1,
                              const float *s1v, const float *s1t,
                              uint32_t threads)
{
    return eig_run_backtr_f32(m_out, n_in, c_start, c_end, z_in, ldz_in, out,
                              ld_out, (const eig_wy_blk *)bulge_blks, n_bulge,
                              bv, bt, (const eig_stage1_blk *)s1_blks, n_s1,
                              s1v, s1t, threads);
}

// ---------------------------------------------------------------------------
// Direct 1-Stage SYTRD (Small n <= 64) & 2-Stage SBR SYEVD (FP64 & FP32)
// ---------------------------------------------------------------------------

static bm_status eig_syevd_small_f64(bm_eigen_job job, size_t n, double *s,
                                     size_t lds, double *w, double *a_out,
                                     size_t lda, int exp_a)
{
    double *d = (double *)eig_alloc(n * sizeof(double));
    double *e = (double *)eig_alloc(n * sizeof(double));
    double *tau = (double *)eig_alloc(n * sizeof(double));
    double *v = (double *)eig_alloc(n * sizeof(double));
    double *p = (double *)eig_alloc(n * sizeof(double));
    double *z = (job == BM_EIGEN_VECTORS)
                    ? (double *)eig_alloc(n * n * sizeof(double))
                    : NULL;
    if (d == NULL || e == NULL || tau == NULL || v == NULL || p == NULL ||
        (job == BM_EIGEN_VECTORS && z == NULL)) {
        free(d);
        free(e);
        free(tau);
        free(v);
        free(p);
        free(z);
        return BM_ERR_MEMORY;
    }

    // 1-stage Householder tridiagonalization on full symmetric s (n x lds).
    for (size_t i = 0u; i + 2u < n; i++) {
        const size_t len = n - (i + 1u);
        for (size_t r = 0u; r < len; r++) {
            v[r] = s[(i + 1u + r) * lds + i];
        }
        const double ti = eig_larfg_f64(len, &v[0], v + 1u);
        e[i] = v[0];
        tau[i] = ti;
        v[0] = 1.0;
        // Store reflector tail below subdiagonal in column i of s.
        for (size_t r = 1u; r < len; r++) {
            s[(i + 1u + r) * lds + i] = v[r];
        }
        if (ti != 0.0) {
            for (size_t r = 0u; r < len; r++) {
                p[r] = ti * eig_dot_f64(s + (i + 1u + r) * lds + (i + 1u), v,
                                        len);
            }
            const double alpha = -0.5 * ti * eig_dot_f64(v, p, len);
            eig_axpy_f64(alpha, v, p, len);
            for (size_t r = 0u; r < len; r++) {
                double *sr = s + (i + 1u + r) * lds + (i + 1u);
                const double vr = v[r], pr = p[r];
                for (size_t c = 0u; c < len; c++) {
                    sr[c] -= vr * p[c] + pr * v[c];
                }
            }
        }
    }
    for (size_t i = 0u; i < n; i++) {
        d[i] = s[i * lds + i];
    }
    if (n >= 2u) {
        e[n - 2u] = s[(n - 1u) * lds + (n - 2u)];
    }

    bm_status st = eig_steqr_f64(n, d, e, z, n, job == BM_EIGEN_VECTORS);
    if (st == BM_OK) {
        for (size_t i = 0u; i < n; i++) {
            w[i] = exp_a != 0 ? ldexp(d[i], exp_a) : d[i];
        }
        if (job == BM_EIGEN_VECTORS) {
            for (size_t ii = n > 2u ? n - 2u : 0u; ii > 0u; ii--) {
                const size_t i = ii - 1u;
                const double ti = tau[i];
                if (ti == 0.0) {
                    continue;
                }
                const size_t len = n - (i + 1u);
                v[0] = 1.0;
                for (size_t r = 1u; r < len; r++) {
                    v[r] = s[(i + 1u + r) * lds + i];
                }
                for (size_t c = 0u; c < n; c++) {
                    double dot = 0.0;
                    for (size_t r = 0u; r < len; r++) {
                        dot += v[r] * z[(i + 1u + r) * n + c];
                    }
                    const double sc = -ti * dot;
                    for (size_t r = 0u; r < len; r++) {
                        z[(i + 1u + r) * n + c] += sc * v[r];
                    }
                }
            }
            for (size_t r = 0u; r < n; r++) {
                memcpy(a_out + r * lda, z + r * n, n * sizeof(double));
            }
        }
    }
    free(d);
    free(e);
    free(tau);
    free(v);
    free(p);
    free(z);
    return st;
}

static size_t eig_choose_nb(size_t n)
{
    (void)n;
    return 32u;
}

bm_status bm_cpu_eigen_dsyevd(bm_eigen_job job, bm_eigen_uplo uplo, uint32_t n,
                              double *a, uint32_t lda, double *w,
                              uint32_t threads)
{
    if ((job != BM_EIGEN_VALUES_ONLY && job != BM_EIGEN_VECTORS) ||
        (uplo != BM_EIGEN_LOWER && uplo != BM_EIGEN_UPPER) || n == 0u ||
        a == NULL || w == NULL || lda < n) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !eig_check_mat_overflow(n, n, lda, sizeof(double))) {
        return BM_ERR_RANGE;
    }

    // 1. Inspect ONLY the active triangle: check finiteness & find max |A_ij|.
    double anrm = 0.0;
    if (uplo == BM_EIGEN_LOWER) {
        for (size_t i = 0u; i < n; i++) {
            const double *ar = a + i * (size_t)lda;
            for (size_t j = 0u; j <= i; j++) {
                const double v = ar[j];
                if (!isfinite(v)) {
                    return BM_ERR_NONFINITE;
                }
                const double av = fabs(v);
                if (av > anrm) {
                    anrm = av;
                }
            }
        }
    } else {
        for (size_t i = 0u; i < n; i++) {
            const double *ar = a + i * (size_t)lda;
            for (size_t j = i; j < n; j++) {
                const double v = ar[j];
                if (!isfinite(v)) {
                    return BM_ERR_NONFINITE;
                }
                const double av = fabs(v);
                if (av > anrm) {
                    anrm = av;
                }
            }
        }
    }

    if (anrm == 0.0) {
        memset(w, 0, (size_t)n * sizeof(double));
        if (job == BM_EIGEN_VECTORS) {
            for (size_t i = 0u; i < n; i++) {
                memset(a + i * (size_t)lda, 0, (size_t)n * sizeof(double));
                a[i * (size_t)lda + i] = 1.0;
            }
        }
        return BM_OK;
    }
    if (n == 1u) {
        w[0] = a[0];
        if (job == BM_EIGEN_VECTORS) {
            a[0] = 1.0;
        }
        return BM_OK;
    }

    int exp_a = 0;
    double scale = 1.0;
    if (anrm < 1e-60 || anrm > 1e60) {
        exp_a = ilogb(anrm);
        scale = ldexp(1.0, -exp_a);
    }

    // 2. Copy active triangle into aligned non-power-of-two workspace S.
    const size_t lds = pad_stride_f64(n);
    double *s = (double *)eig_alloc((size_t)n * lds * sizeof(double));
    if (s == NULL) {
        return BM_ERR_MEMORY;
    }
    if (uplo == BM_EIGEN_LOWER) {
        for (size_t i = 0u; i < n; i++) {
            const double *ar = a + i * (size_t)lda;
            double *sr = s + i * lds;
            for (size_t j = 0u; j <= i; j++) {
                const double val = ar[j] * scale;
                sr[j] = val;
                s[j * lds + i] = val;
            }
        }
    } else {
        for (size_t i = 0u; i < n; i++) {
            const double *ar = a + i * (size_t)lda;
            double *sr = s + i * lds;
            for (size_t j = i; j < n; j++) {
                const double val = ar[j] * scale;
                sr[j] = val;
                s[j * lds + i] = val;
            }
        }
    }

    if (n <= 64u) {
        bm_status st =
            eig_syevd_small_f64(job, n, s, lds, w, a, lda, exp_a);
        free(s);
        return st;
    }

    // 3. 2-Stage Successive Band Reduction: Stage 1 (Full -> Band width nb).
    const size_t nb = eig_choose_nb(n);
    const size_t ldb = 2u * nb + 1u;
    double *ab = (double *)eig_calloc((size_t)n * ldb, sizeof(double));
    const size_t max_steps = (n + nb - 1u) / nb;
    eig_stage1_blk *s1_blks =
        (eig_stage1_blk *)eig_alloc(max_steps * sizeof(eig_stage1_blk));
    size_t s1_v_cap = ((size_t)n * (size_t)n) / 2u + (size_t)n * nb;
    size_t s1_t_cap = max_steps * nb * nb;
    double *s1_v = (job == BM_EIGEN_VECTORS)
                       ? (double *)eig_alloc(s1_v_cap * sizeof(double))
                       : NULL;
    double *s1_t = (job == BM_EIGEN_VECTORS)
                       ? (double *)eig_alloc(s1_t_cap * sizeof(double))
                       : NULL;
    double *v_cur = (double *)eig_alloc((size_t)n * nb * sizeof(double));
    double *t_cur = (double *)eig_alloc(nb * nb * sizeof(double));
    double *r_cur = (double *)eig_alloc(nb * nb * sizeof(double));
    double *x_cur = (double *)eig_alloc((size_t)n * nb * sizeof(double));
    double *y_cur = (double *)eig_alloc((size_t)n * nb * sizeof(double));
    double *w_cur = (double *)eig_alloc((size_t)n * nb * sizeof(double));
    double *g_cur = (double *)eig_alloc(nb * nb * sizeof(double));
    double *m_cur = (double *)eig_alloc(nb * nb * sizeof(double));
    if (ab == NULL || s1_blks == NULL ||
        (job == BM_EIGEN_VECTORS && (s1_v == NULL || s1_t == NULL)) ||
        v_cur == NULL || t_cur == NULL || r_cur == NULL || x_cur == NULL ||
        y_cur == NULL || w_cur == NULL || g_cur == NULL || m_cur == NULL) {
        free(s);
        free(ab);
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(v_cur);
        free(t_cur);
        free(r_cur);
        free(x_cur);
        free(y_cur);
        free(w_cur);
        free(g_cur);
        free(m_cur);
        return BM_ERR_MEMORY;
    }

    size_t n_s1 = 0u, s1_v_off = 0u, s1_t_off = 0u;
    bm_status st = BM_OK;
    size_t k = 0u;
    for (; k + nb + 1u < n && st == BM_OK; k += nb) {
        const size_t r0 = k + nb;
        const size_t m = n - r0;
        const size_t jb = m < nb ? m : nb;

        // Extract diagonal band block [k..k+nb-1, k..k+nb-1].
        for (size_t c = 0u; c < nb; c++) {
            double *dst = ab + (k + c) * ldb;
            for (size_t r = c; r < nb; r++) {
                dst[r - c] = s[(k + r) * lds + (k + c)];
            }
        }

        // Factor subdiagonal panel S[r0..n-1, k..k+nb-1] (m x nb).
        st = eig_panel_qr_f64(m, nb, s + r0 * lds + k, lds, r_cur, nb, v_cur,
                              jb, t_cur, jb);
        if (st != BM_OK) {
            break;
        }
        // Extract upper-trapezoidal R_cur (jb x nb) into band AB.
        for (size_t r = 0u; r < jb; r++) {
            for (size_t c = r; c < nb; c++) {
                const size_t gr = r0 + r;
                const size_t gc = k + c;
                ab[gc * ldb + (gr - gc)] = r_cur[r * nb + c];
            }
        }

        if (job == BM_EIGEN_VECTORS) {
            s1_blks[n_s1].r0 = (uint32_t)r0;
            s1_blks[n_s1].m_rows = (uint32_t)m;
            s1_blks[n_s1].jb = (uint32_t)jb;
            s1_blks[n_s1].v_off = s1_v_off;
            s1_blks[n_s1].t_off = s1_t_off;
            memcpy(s1_v + s1_v_off, v_cur, m * jb * sizeof(double));
            memcpy(s1_t + s1_t_off, t_cur, jb * jb * sizeof(double));
            s1_v_off += m * jb;
            s1_t_off += jb * jb;
            n_s1++;
        }

        // Symmetric congruence on A22 = S[r0..n-1, r0..n-1] (m x m):
        //   X = A22 * V (m x jb)
        //   Y = X * T (m x jb)
        //   G = V^T * Y (jb x jb)
        //   M = 0.5 * (T^T * G + (T^T * G)^T)
        //   W = Y - 0.5 * V * M (m x jb)
        //   A22 <- A22 - V * W^T - W * V^T (lower triangle), then mirror!
        double *a22 = s + r0 * lds + r0;
        st = eig_gemm_f64(0, 0, m, jb, m, a22, lds, v_cur, jb, x_cur, jb, 0,
                          threads);
        if (st != BM_OK) {
            break;
        }
        st = eig_gemm_f64(0, 0, m, jb, jb, x_cur, jb, t_cur, jb, y_cur, jb, 0,
                          threads);
        if (st != BM_OK) {
            break;
        }
        st = eig_gemm_f64(1, 0, jb, jb, m, v_cur, jb, y_cur, jb, g_cur, jb, 0,
                          threads);
        if (st != BM_OK) {
            break;
        }
        eig_gemm_scalar_f64(1, 0, jb, jb, jb, t_cur, jb, g_cur, jb, m_cur, jb,
                            0);
        for (size_t i = 0u; i < jb; i++) {
            for (size_t j = i; j < jb; j++) {
                double sym = 0.25 * (m_cur[i * jb + j] + m_cur[j * jb + i]);
                m_cur[i * jb + j] = sym;
                m_cur[j * jb + i] = sym;
            }
        }
        memcpy(w_cur, y_cur, m * jb * sizeof(double));
        st = eig_gemm_f64(0, 0, m, jb, jb, v_cur, jb, m_cur, jb, w_cur, jb, 2,
                          threads);
        if (st != BM_OK) {
            break;
        }
        st = eig_syr2k_lower_f64(m, jb, v_cur, jb, w_cur, jb, a22, lds, 0u, m,
                                 threads);
        if (st != BM_OK) {
            break;
        }
        if (r0 + nb + 1u < n) {
            eig_mirror_lower_f64(a22, m, lds, threads);
        }
    }

    // Extract final bottom-right corner [k..n-1, k..n-1] into AB.
    if (st == BM_OK) {
        for (size_t c = k; c < n; c++) {
            double *dst = ab + c * ldb;
            for (size_t r = c; r < n; r++) {
                dst[r - c] = s[r * lds + c];
            }
        }
    }

    free(s);
    free(v_cur);
    free(t_cur);
    free(r_cur);
    free(x_cur);
    free(y_cur);
    free(w_cur);
    free(g_cur);
    free(m_cur);
    if (st != BM_OK) {
        free(ab);
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        return st;
    }

    // 4. Stage 2: Symmetric Band (nb) -> Tridiagonal (d, e).
    size_t *sweep_off = (size_t *)eig_alloc(((size_t)n + 1u) * sizeof(size_t));
    double *d = (double *)eig_alloc((size_t)n * sizeof(double));
    double *e = (double *)eig_alloc((size_t)n * sizeof(double));
    if (sweep_off == NULL || d == NULL || e == NULL) {
        free(ab);
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(sweep_off);
        free(d);
        free(e);
        return BM_ERR_MEMORY;
    }
    const size_t total_refs = eig_bulge_prefix_sums(n, nb, sweep_off);
    double *v_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                        ? (double *)eig_alloc(total_refs * nb * sizeof(double))
                        : NULL;
    double *tau_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                          ? (double *)eig_alloc(total_refs * sizeof(double))
                          : NULL;
    if (job == BM_EIGEN_VECTORS && total_refs > 0u &&
        (v_raw == NULL || tau_raw == NULL)) {
        free(ab);
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(sweep_off);
        free(d);
        free(e);
        free(v_raw);
        free(tau_raw);
        return BM_ERR_MEMORY;
    }

    st = eig_band2tridiag_f64(n, nb, ab, ldb, d, e, job == BM_EIGEN_VECTORS,
                              sweep_off, v_raw, tau_raw, threads);
    free(ab);
    if (st != BM_OK) {
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(sweep_off);
        free(d);
        free(e);
        free(v_raw);
        free(tau_raw);
        return st;
    }

    // 5. Stage 3: Tridiagonal Divide-and-Conquer (STEDC).
    const size_t ldz = pad_stride_f64(n);
    double *z = (job == BM_EIGEN_VECTORS)
                    ? (double *)eig_alloc((size_t)n * ldz * sizeof(double))
                    : NULL;
    if (job == BM_EIGEN_VECTORS && z == NULL) {
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(sweep_off);
        free(d);
        free(e);
        free(v_raw);
        free(tau_raw);
        return BM_ERR_MEMORY;
    }
    st = eig_stedc_driver(n, d, e, z, NULL, ldz, job == BM_EIGEN_VECTORS,
                          threads, NULL, NULL);
    free(e);
    if (st == BM_OK) {
        for (size_t i = 0u; i < n; i++) {
            w[i] = exp_a != 0 ? ldexp(d[i], exp_a) : d[i];
        }
    }
    free(d);
    if (st != BM_OK || job == BM_EIGEN_VALUES_ONLY) {
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(sweep_off);
        free(v_raw);
        free(tau_raw);
        free(z);
        return st;
    }

    // 6. Stage 4: Blocked Compact-WY Bulge & Stage-1 Back-Transformation.
    const size_t g_blk = nb >= 16u ? 16u : nb;
    eig_wy_blk *bulge_blks = NULL;
    size_t n_bulge = 0u, bv_tot = 0u, bt_tot = 0u;
    st = eig_plan_bulge_wy(n, nb, g_blk, &bulge_blks, &n_bulge, &bv_tot,
                           &bt_tot);
    double *bv = (st == BM_OK)
                     ? (double *)eig_alloc((bv_tot > 0u ? bv_tot : 1u) *
                                           sizeof(double))
                     : NULL;
    double *bt = (st == BM_OK)
                     ? (double *)eig_alloc((bt_tot > 0u ? bt_tot : 1u) *
                                           sizeof(double))
                     : NULL;
    if (st == BM_OK && (bv == NULL || bt == NULL)) {
        st = BM_ERR_MEMORY;
    }
    if (st == BM_OK && n_bulge > 0u) {
        const uint32_t bth =
            n_bulge >= 16u ? eig_clamp_threads(threads, 10u) : 1u;
        eig_wy_build_ctx bctx = {
            .n = n,
            .b = nb,
            .g = g_blk,
            .n_blks = n_bulge,
            .blks = bulge_blks,
            .sweep_off = sweep_off,
            .v_raw_d = v_raw,
            .tau_raw_d = tau_raw,
            .v_blks_d = bv,
            .t_blks_d = bt,
            .nthreads = bth,
        };
        if (bth > 1u) {
            bm_sme_pool_run(eig_wy_build_part, &bctx, bth);
        } else {
            eig_wy_build_part(&bctx, 0u);
        }
    }
    free(sweep_off);
    free(v_raw);
    free(tau_raw);

    if (st == BM_OK) {
        st = eig_run_backtr_f64(n, n, 0u, n, z, ldz, a, lda, bulge_blks,
                                n_bulge, bv, bt, s1_blks, n_s1, s1_v, s1_t,
                                threads);
    }

    free(bulge_blks);
    free(bv);
    free(bt);
    free(s1_blks);
    free(s1_v);
    free(s1_t);
    free(z);
    return st;
}

bm_status bm_cpu_eigen_ssyevd(bm_eigen_job job, bm_eigen_uplo uplo, uint32_t n,
                              float *a, uint32_t lda, float *w,
                              uint32_t threads)
{
    if ((job != BM_EIGEN_VALUES_ONLY && job != BM_EIGEN_VECTORS) ||
        (uplo != BM_EIGEN_LOWER && uplo != BM_EIGEN_UPPER) || n == 0u ||
        a == NULL || w == NULL || lda < n) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !eig_check_mat_overflow(n, n, lda, sizeof(float))) {
        return BM_ERR_RANGE;
    }

    // Inspect ONLY active triangle.
    float anrm = 0.0f;
    if (uplo == BM_EIGEN_LOWER) {
        for (size_t i = 0u; i < n; i++) {
            const float *ar = a + i * (size_t)lda;
            for (size_t j = 0u; j <= i; j++) {
                const float v = ar[j];
                if (!isfinite(v)) {
                    return BM_ERR_NONFINITE;
                }
                const float av = fabsf(v);
                if (av > anrm) {
                    anrm = av;
                }
            }
        }
    } else {
        for (size_t i = 0u; i < n; i++) {
            const float *ar = a + i * (size_t)lda;
            for (size_t j = i; j < n; j++) {
                const float v = ar[j];
                if (!isfinite(v)) {
                    return BM_ERR_NONFINITE;
                }
                const float av = fabsf(v);
                if (av > anrm) {
                    anrm = av;
                }
            }
        }
    }

    if (anrm == 0.0f) {
        memset(w, 0, (size_t)n * sizeof(float));
        if (job == BM_EIGEN_VECTORS) {
            for (size_t i = 0u; i < n; i++) {
                memset(a + i * (size_t)lda, 0, (size_t)n * sizeof(float));
                a[i * (size_t)lda + i] = 1.0f;
            }
        }
        return BM_OK;
    }
    if (n == 1u) {
        w[0] = a[0];
        if (job == BM_EIGEN_VECTORS) {
            a[0] = 1.0f;
        }
        return BM_OK;
    }

    int exp_a = 0;
    float scale = 1.0f;
    if (anrm < 1e-4f || anrm > 1e4f) {
        exp_a = ilogbf(anrm);
        scale = ldexpf(1.0f, -exp_a);
    }

    // Small n <= 64: run exact double-precision path and narrow once.
    if (n <= 64u) {
        const size_t lds = align_up_sz(n, 16u);
        double *sd = (double *)eig_alloc((size_t)n * lds * sizeof(double));
        double *wd = (double *)eig_alloc((size_t)n * sizeof(double));
        double *ad = (job == BM_EIGEN_VECTORS)
                         ? (double *)eig_alloc((size_t)n * (size_t)n *
                                               sizeof(double))
                         : NULL;
        if (sd == NULL || wd == NULL || (job == BM_EIGEN_VECTORS && ad == NULL)) {
            free(sd);
            free(wd);
            free(ad);
            return BM_ERR_MEMORY;
        }
        if (uplo == BM_EIGEN_LOWER) {
            for (size_t i = 0u; i < n; i++) {
                const float *ar = a + i * (size_t)lda;
                for (size_t j = 0u; j <= i; j++) {
                    const double val = (double)(ar[j] * scale);
                    sd[i * lds + j] = val;
                    sd[j * lds + i] = val;
                }
            }
        } else {
            for (size_t i = 0u; i < n; i++) {
                const float *ar = a + i * (size_t)lda;
                for (size_t j = i; j < n; j++) {
                    const double val = (double)(ar[j] * scale);
                    sd[i * lds + j] = val;
                    sd[j * lds + i] = val;
                }
            }
        }
        bm_status st = eig_syevd_small_f64(job, n, sd, lds, wd, ad, n, exp_a);
        if (st == BM_OK) {
            for (size_t i = 0u; i < n; i++) {
                w[i] = (float)wd[i];
            }
            if (job == BM_EIGEN_VECTORS) {
                for (size_t r = 0u; r < n; r++) {
                    float *ar = a + r * (size_t)lda;
                    const double *dr = ad + r * (size_t)n;
                    for (size_t c = 0u; c < n; c++) {
                        ar[c] = (float)dr[c];
                    }
                }
            }
        }
        free(sd);
        free(wd);
        free(ad);
        return st;
    }

    const size_t lds = pad_stride_f32(n);
    float *s = (float *)eig_alloc((size_t)n * lds * sizeof(float));
    if (s == NULL) {
        return BM_ERR_MEMORY;
    }
    if (uplo == BM_EIGEN_LOWER) {
        for (size_t i = 0u; i < n; i++) {
            const float *ar = a + i * (size_t)lda;
            float *sr = s + i * lds;
            for (size_t j = 0u; j <= i; j++) {
                const float val = ar[j] * scale;
                sr[j] = val;
                s[j * lds + i] = val;
            }
        }
    } else {
        for (size_t i = 0u; i < n; i++) {
            const float *ar = a + i * (size_t)lda;
            float *sr = s + i * lds;
            for (size_t j = i; j < n; j++) {
                const float val = ar[j] * scale;
                sr[j] = val;
                s[j * lds + i] = val;
            }
        }
    }

    const size_t nb = eig_choose_nb(n);
    const size_t ldb = 2u * nb + 1u;
    float *ab = (float *)eig_calloc((size_t)n * ldb, sizeof(float));
    const size_t max_steps = (n + nb - 1u) / nb;
    eig_stage1_blk *s1_blks =
        (eig_stage1_blk *)eig_alloc(max_steps * sizeof(eig_stage1_blk));
    size_t s1_v_cap = ((size_t)n * (size_t)n) / 2u + (size_t)n * nb;
    size_t s1_t_cap = max_steps * nb * nb;
    float *s1_v = (job == BM_EIGEN_VECTORS)
                      ? (float *)eig_alloc(s1_v_cap * sizeof(float))
                      : NULL;
    float *s1_t = (job == BM_EIGEN_VECTORS)
                      ? (float *)eig_alloc(s1_t_cap * sizeof(float))
                      : NULL;
    float *v_cur = (float *)eig_alloc((size_t)n * nb * sizeof(float));
    float *t_cur = (float *)eig_alloc(nb * nb * sizeof(float));
    float *r_cur = (float *)eig_alloc(nb * nb * sizeof(float));
    float *x_cur = (float *)eig_alloc((size_t)n * nb * sizeof(float));
    float *y_cur = (float *)eig_alloc((size_t)n * nb * sizeof(float));
    float *w_cur = (float *)eig_alloc((size_t)n * nb * sizeof(float));
    float *g_cur = (float *)eig_alloc(nb * nb * sizeof(float));
    float *m_cur = (float *)eig_alloc(nb * nb * sizeof(float));
    if (ab == NULL || s1_blks == NULL ||
        (job == BM_EIGEN_VECTORS && (s1_v == NULL || s1_t == NULL)) ||
        v_cur == NULL || t_cur == NULL || r_cur == NULL || x_cur == NULL ||
        y_cur == NULL || w_cur == NULL || g_cur == NULL || m_cur == NULL) {
        free(s);
        free(ab);
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(v_cur);
        free(t_cur);
        free(r_cur);
        free(x_cur);
        free(y_cur);
        free(w_cur);
        free(g_cur);
        free(m_cur);
        return BM_ERR_MEMORY;
    }

    size_t n_s1 = 0u, s1_v_off = 0u, s1_t_off = 0u;
    bm_status st = BM_OK;
    size_t k = 0u;
    for (; k + nb + 1u < n && st == BM_OK; k += nb) {
        const size_t r0 = k + nb;
        const size_t m = n - r0;
        const size_t jb = m < nb ? m : nb;

        for (size_t c = 0u; c < nb; c++) {
            float *dst = ab + (k + c) * ldb;
            for (size_t r = c; r < nb; r++) {
                dst[r - c] = s[(k + r) * lds + (k + c)];
            }
        }

        st = bm_cpu_eigen_qr_panel_f32(m, nb, s + r0 * lds + k, lds, r_cur, nb,
                                       v_cur, jb, t_cur, jb);
        if (st != BM_OK) {
            break;
        }
        for (size_t r = 0u; r < jb; r++) {
            for (size_t c = r; c < nb; c++) {
                const size_t gr = r0 + r;
                const size_t gc = k + c;
                ab[gc * ldb + (gr - gc)] = r_cur[r * nb + c];
            }
        }

        if (job == BM_EIGEN_VECTORS) {
            s1_blks[n_s1].r0 = (uint32_t)r0;
            s1_blks[n_s1].m_rows = (uint32_t)m;
            s1_blks[n_s1].jb = (uint32_t)jb;
            s1_blks[n_s1].v_off = s1_v_off;
            s1_blks[n_s1].t_off = s1_t_off;
            memcpy(s1_v + s1_v_off, v_cur, m * jb * sizeof(float));
            memcpy(s1_t + s1_t_off, t_cur, jb * jb * sizeof(float));
            s1_v_off += m * jb;
            s1_t_off += jb * jb;
            n_s1++;
        }

        float *a22 = s + r0 * lds + r0;
        st = bm_cpu_eigen_gemm_f32(0, 0, m, jb, m, a22, lds, v_cur, jb, x_cur,
                                   jb, 0, threads);
        if (st != BM_OK) {
            break;
        }
        st = bm_cpu_eigen_gemm_f32(0, 0, m, jb, jb, x_cur, jb, t_cur, jb, y_cur,
                                   jb, 0, threads);
        if (st != BM_OK) {
            break;
        }
        st = bm_cpu_eigen_gemm_f32(1, 0, jb, jb, m, v_cur, jb, y_cur, jb, g_cur,
                                   jb, 0, threads);
        if (st != BM_OK) {
            break;
        }
        eig_gemm_scalar_f32(1, 0, jb, jb, jb, t_cur, jb, g_cur, jb, m_cur, jb,
                            0);
        for (size_t i = 0u; i < jb; i++) {
            for (size_t j = i; j < jb; j++) {
                float sym = 0.25f * (m_cur[i * jb + j] + m_cur[j * jb + i]);
                m_cur[i * jb + j] = sym;
                m_cur[j * jb + i] = sym;
            }
        }
        memcpy(w_cur, y_cur, m * jb * sizeof(float));
        st = bm_cpu_eigen_gemm_f32(0, 0, m, jb, jb, v_cur, jb, m_cur, jb, w_cur,
                                   jb, 2, threads);
        if (st != BM_OK) {
            break;
        }
        st = bm_cpu_eigen_syr2k_f32(m, jb, v_cur, jb, w_cur, jb, a22, lds, 0u,
                                    m, threads);
        if (st != BM_OK) {
            break;
        }
        if (r0 + nb + 1u < n) {
            eig_mirror_lower_f32(a22, m, lds, threads);
        }
    }

    if (st == BM_OK) {
        for (size_t c = k; c < n; c++) {
            float *dst = ab + c * ldb;
            for (size_t r = c; r < n; r++) {
                dst[r - c] = s[r * lds + c];
            }
        }
    }

    free(s);
    free(v_cur);
    free(t_cur);
    free(r_cur);
    free(x_cur);
    free(y_cur);
    free(w_cur);
    free(g_cur);
    free(m_cur);
    if (st != BM_OK) {
        free(ab);
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        return st;
    }

    size_t *sweep_off = (size_t *)eig_alloc(((size_t)n + 1u) * sizeof(size_t));
    double *d = (double *)eig_alloc((size_t)n * sizeof(double));
    double *e = (double *)eig_alloc((size_t)n * sizeof(double));
    if (sweep_off == NULL || d == NULL || e == NULL) {
        free(ab);
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(sweep_off);
        free(d);
        free(e);
        return BM_ERR_MEMORY;
    }
    const size_t total_refs = eig_bulge_prefix_sums(n, nb, sweep_off);
    float *v_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                       ? (float *)eig_alloc(total_refs * nb * sizeof(float))
                       : NULL;
    float *tau_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                         ? (float *)eig_alloc(total_refs * sizeof(float))
                         : NULL;
    if (job == BM_EIGEN_VECTORS && total_refs > 0u &&
        (v_raw == NULL || tau_raw == NULL)) {
        free(ab);
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(sweep_off);
        free(d);
        free(e);
        free(v_raw);
        free(tau_raw);
        return BM_ERR_MEMORY;
    }

    st = bm_cpu_eigen_band2tridiag_f32(n, (uint32_t)nb, ab, (uint32_t)ldb, d, e,
                                       job == BM_EIGEN_VECTORS, sweep_off,
                                       v_raw, tau_raw, threads);
    free(ab);
    if (st != BM_OK) {
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(sweep_off);
        free(d);
        free(e);
        free(v_raw);
        free(tau_raw);
        return st;
    }

    const size_t ldz = pad_stride_f32(n);
    float *z = (job == BM_EIGEN_VECTORS)
                   ? (float *)eig_alloc((size_t)n * ldz * sizeof(float))
                   : NULL;
    if (job == BM_EIGEN_VECTORS && z == NULL) {
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(sweep_off);
        free(d);
        free(e);
        free(v_raw);
        free(tau_raw);
        return BM_ERR_MEMORY;
    }
    st = eig_stedc_driver(n, d, e, NULL, z, ldz, job == BM_EIGEN_VECTORS,
                          threads, NULL, NULL);
    free(e);
    if (st == BM_OK) {
        for (size_t i = 0u; i < n; i++) {
            w[i] = (float)(exp_a != 0 ? ldexp(d[i], exp_a) : d[i]);
        }
    }
    free(d);
    if (st != BM_OK || job == BM_EIGEN_VALUES_ONLY) {
        free(s1_blks);
        free(s1_v);
        free(s1_t);
        free(sweep_off);
        free(v_raw);
        free(tau_raw);
        free(z);
        return st;
    }

    const size_t g_blk = nb >= 32u ? 32u : nb;
    void *bulge_blks_v = NULL;
    size_t n_bulge = 0u, bv_tot = 0u, bt_tot = 0u;
    float *bv = NULL, *bt = NULL;
    st = bm_cpu_eigen_build_bulge_wy_f32(n, (uint32_t)nb, (uint32_t)g_blk,
                                         sweep_off, v_raw, tau_raw,
                                         &bulge_blks_v, &n_bulge, &bv, &bv_tot,
                                         &bt, &bt_tot, threads);
    free(sweep_off);
    free(v_raw);
    free(tau_raw);
    if (st == BM_OK) {
        st = eig_run_backtr_f32(n, n, 0u, n, z, ldz, a, lda,
                                (const eig_wy_blk *)bulge_blks_v, n_bulge, bv,
                                bt, s1_blks, n_s1, s1_v, s1_t, threads);
    }

    free(bulge_blks_v);
    free(bv);
    free(bt);
    free(s1_blks);
    free(s1_v);
    free(s1_t);
    free(z);
    return st;
}

// ---------------------------------------------------------------------------
// Exact 2x2 SVD (DLASV2), Demmel-Kahan Bidiagonal QR (BDSQR), and
// Bottom-Up Gu-Eisenstat Bidiagonal Divide-and-Conquer (BDSDC)
// ---------------------------------------------------------------------------

// Exact 2x2 SVD for upper-triangular [[f, g], [0, h]]:
//   [[f, g], [0, h]] = U * diag(ssmax, ssmin) * VT, ssmax >= ssmin >= 0,
//   where U  = [[u00, u01], [u10, u11]] (columns are left singular vectors)
//   and   VT = [[v00, v01], [v10, v11]] (rows are right singular vectors).
static void eig_svd2x2_f64(double f, double g, double h, double *ssmax,
                           double *ssmin, double *u00, double *u01, double *u10,
                           double *u11, double *v00, double *v01, double *v10,
                           double *v11)
{
    if (g == 0.0) {
        const double af = fabs(f), ah = fabs(h);
        const double sf = f >= 0.0 ? 1.0 : -1.0;
        const double sh = h >= 0.0 ? 1.0 : -1.0;
        if (af >= ah) {
            *ssmax = af;
            *ssmin = ah;
            *u00 = sf;
            *u01 = 0.0;
            *u10 = 0.0;
            *u11 = sh;
            *v00 = 1.0;
            *v01 = 0.0;
            *v10 = 0.0;
            *v11 = 1.0;
        } else {
            *ssmax = ah;
            *ssmin = af;
            *u00 = 0.0;
            *u01 = sf;
            *u10 = sh;
            *u11 = 0.0;
            *v00 = 0.0;
            *v01 = 1.0;
            *v10 = 1.0;
            *v11 = 0.0;
        }
        return;
    }
    if (f == 0.0) {
        const double r = hypot(g, h);
        *ssmax = r;
        *ssmin = 0.0;
        *u00 = g / r;
        *u10 = h / r;
        *u01 = -h / r;
        *u11 = g / r;
        *v00 = 0.0;
        *v01 = 1.0;
        *v10 = 1.0;
        *v11 = 0.0;
        return;
    }
    if (h == 0.0) {
        const double r = hypot(f, g);
        *ssmax = r;
        *ssmin = 0.0;
        *u00 = 1.0;
        *u01 = 0.0;
        *u10 = 0.0;
        *u11 = 1.0;
        *v00 = f / r;
        *v01 = g / r;
        *v10 = -g / r;
        *v11 = f / r;
        return;
    }

    double ft = f, gt = g, ht = h;
    int swapped = 0;
    if (fabs(ht) > fabs(ft)) {
        ft = h;
        ht = f;
        swapped = 1;
    }
    const double fa = fabs(ft);
    const double ha = fabs(ht);
    const double d = (fa - ha) / fa;
    const double m = gt / ft;
    const double t = 2.0 - d;
    const double s = hypot(t, m);
    const double r = (d == 0.0) ? fabs(m) : hypot(d, m);
    const double a = 0.5 * (s + r);
    const double smax = fa * a;
    const double smin = ha / a;

    // Exact cancellation-free tangent of dominant right singular vector.
    const double tan_r =
        0.5 * (m / (s + t) + m / (r + d)) * (a + 1.0);
    const double hv = hypot(1.0, tan_r);
    const double vr0 = 1.0 / hv;
    const double vr1 = tan_r / hv;

    // Dominant left singular vector u = M * v / smax.
    double ul0 = (ft * vr0 + gt * vr1) / smax;
    double ul1 = (ht * vr1) / smax;
    const double hu = hypot(ul0, ul1);
    ul0 /= hu;
    ul1 /= hu;

    // Second singular vectors orthogonal to first; enforce positive smin.
    double vrp0 = -vr1, vrp1 = vr0;
    double ulp0 = -ul1, ulp1 = ul0;
    const double mv0 = ft * vrp0 + gt * vrp1;
    const double mv1 = ht * vrp1;
    if (ulp0 * mv0 + ulp1 * mv1 < 0.0) {
        ulp0 = -ulp0;
        ulp1 = -ulp1;
    }

    *ssmax = smax;
    *ssmin = smin;
    if (!swapped) {
        *u00 = ul0;
        *u10 = ul1;
        *u01 = ulp0;
        *u11 = ulp1;
        *v00 = vr0;
        *v01 = vr1;
        *v10 = vrp0;
        *v11 = vrp1;
    } else {
        // M_orig = P * M_work^T * P = (P * V_work) * S * (U_work^T * P)
        // P swaps rows 0 <-> 1 (for U) and cols 0 <-> 1 (for VT).
        *u00 = vr1;
        *u10 = vr0;
        *u01 = vrp1;
        *u11 = vrp0;
        *v00 = ul1;
        *v01 = ul0;
        *v10 = ulp1;
        *v11 = ulp0;
    }
}

// Demmel-Kahan zero-shift + Wilkinson-shift implicit QR SVD of n x n upper
// bidiagonal B (d[0..n-1], e[0..n-2]).
// If compuv != 0, initializes U = I_n (ldu) and VT = I_n (ldvt) and computes
// B = U * diag(d) * VT. If ascending != 0, sorts d ascending (for BDSDC leaf),
// else descending.
static bm_status eig_bdsqr_f64(size_t n, double *d, double *e, double *u,
                               size_t ldu, double *vt, size_t ldvt, int compuv,
                               int ascending)
{
    if (compuv) {
        for (size_t i = 0u; i < n; i++) {
            memset(u + i * ldu, 0, n * sizeof(double));
            u[i * ldu + i] = 1.0;
            memset(vt + i * ldvt, 0, n * sizeof(double));
            vt[i * ldvt + i] = 1.0;
        }
    }
    if (n == 0u) {
        return BM_OK;
    }
    if (n == 1u) {
        if (d[0] < 0.0) {
            d[0] = -d[0];
            if (compuv) {
                u[0] = -1.0;
            }
        }
        return BM_OK;
    }

    const double eps = DBL_EPSILON;
    const double tol = 10.0 * eps;
    const double unf = DBL_MIN / DBL_EPSILON;

    // Power-of-2 scaling so QR never overflows or underflows.
    double bmax = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (fabs(d[i]) > bmax) {
            bmax = fabs(d[i]);
        }
        if (i + 1u < n && fabs(e[i]) > bmax) {
            bmax = fabs(e[i]);
        }
    }
    if (bmax == 0.0) {
        return BM_OK;
    }
    int exp_s = 0;
    double inv_scale = 1.0;
    if (bmax < 1e-60 || bmax > 1e60) {
        exp_s = ilogb(bmax);
        const double sc = ldexp(1.0, -exp_s);
        inv_scale = ldexp(1.0, exp_s);
        for (size_t i = 0u; i < n; i++) {
            d[i] *= sc;
        }
        for (size_t i = 0u; i + 1u < n; i++) {
            e[i] *= sc;
        }
    }

    const size_t max_iter = 60u * n * n;
    size_t iter = 0u;
    size_t m = n - 1u;

    while (m > 0u) {
        // Compute global thresh against smallest unreduced singular estimate.
        double smax = 0.0;
        for (size_t i = 0u; i <= m; i++) {
            if (fabs(d[i]) > smax) {
                smax = fabs(d[i]);
            }
            if (i < m && fabs(e[i]) > smax) {
                smax = fabs(e[i]);
            }
        }
        if (smax == 0.0) {
            break;
        }

        // Split off trailing deflated entries using Demmel-Kahan relative bound.
        if (fabs(e[m - 1u]) <= tol * fabs(d[m]) ||
            fabs(e[m - 1u]) <= tol * fabs(d[m - 1u]) ||
            fabs(e[m - 1u]) <= unf) {
            // Check tighter relative test before zeroing e[m-1] when one
            // diagonal is zero.
            if (fabs(d[m]) == 0.0 || fabs(d[m - 1u]) == 0.0) {
                // Handle exact zero diagonal below; do not drop nonzero e!
            } else if (fabs(e[m - 1u]) <=
                       tol * (fabs(d[m]) < fabs(d[m - 1u]) ? fabs(d[m])
                                                           : fabs(d[m - 1u]))) {
                e[m - 1u] = 0.0;
                m--;
                continue;
            }
        }
        if (e[m - 1u] == 0.0) {
            m--;
            continue;
        }

        // Find unreduced block [l .. m].
        size_t l = m;
        while (l > 0u && e[l - 1u] != 0.0) {
            l--;
        }

        // Demmel-Kahan forward & backward lower-bound scan for relative splits.
        double sminl = fabs(d[l]);
        int split_found = 0;
        if (sminl > 0.0) {
            double mu = sminl;
            for (size_t i = l; i < m; i++) {
                const double ae = fabs(e[i]);
                if (ae <= tol * mu) {
                    e[i] = 0.0;
                    split_found = 1;
                    break;
                }
                const double ad = fabs(d[i + 1u]);
                mu = ad * (mu / (mu + ae));
                if (mu < sminl) {
                    sminl = mu;
                }
            }
        }
        if (split_found) {
            continue;
        }
        if (fabs(d[m]) > 0.0) {
            double lam = fabs(d[m]);
            for (size_t i = m; i > l; i--) {
                const double ae = fabs(e[i - 1u]);
                if (ae <= tol * lam) {
                    e[i - 1u] = 0.0;
                    split_found = 1;
                    break;
                }
                const double ad = fabs(d[i - 1u]);
                lam = ad * (lam / (lam + ae));
                if (lam < sminl) {
                    sminl = lam;
                }
            }
        }
        if (split_found) {
            continue;
        }

        // Handle any zero diagonal entry inside [l .. m] by chasing e out.
        int zero_diag = 0;
        for (size_t k = l; k <= m; k++) {
            if (fabs(d[k]) <= unf) {
                d[k] = 0.0;
                if (k < m) {
                    // Chase e[k] right using left rotations on rows (k, j).
                    double f = e[k];
                    e[k] = 0.0;
                    for (size_t j = k + 1u; j <= m; j++) {
                        double cs, sn, rr;
                        eig_givens_f64(d[j], f, &cs, &sn, &rr);
                        d[j] = rr;
                        if (j < m) {
                            f = -sn * e[j];
                            e[j] = cs * e[j];
                        }
                        if (compuv) {
                            // G_L^T on rows (j, k) => G_L on cols (j, k)
                            for (size_t row = 0u; row < n; row++) {
                                double uj = u[row * ldu + j];
                                double uk = u[row * ldu + k];
                                u[row * ldu + j] = cs * uj + sn * uk;
                                u[row * ldu + k] = -sn * uj + cs * uk;
                            }
                        }
                    }
                } else {
                    // k == m: chase e[m-1] up using right rotations on cols (j, m).
                    double f = e[m - 1u];
                    e[m - 1u] = 0.0;
                    for (size_t jj = m; jj > l; jj--) {
                        const size_t j = jj - 1u;
                        double cs, sn, rr;
                        eig_givens_f64(d[j], f, &cs, &sn, &rr);
                        d[j] = rr;
                        if (j > l) {
                            f = -sn * e[j - 1u];
                            e[j - 1u] = cs * e[j - 1u];
                        }
                        if (compuv) {
                            for (size_t col = 0u; col < n; col++) {
                                double vj = vt[j * ldvt + col];
                                double vm = vt[m * ldvt + col];
                                vt[j * ldvt + col] = cs * vj + sn * vm;
                                vt[m * ldvt + col] = -sn * vj + cs * vm;
                            }
                        }
                    }
                }
                zero_diag = 1;
                break;
            }
        }
        if (zero_diag) {
            continue;
        }

        // Exact 2x2 base case.
        if (l + 1u == m) {
            double smx, smn, u00, u01, u10, u11, v00, v01, v10, v11;
            eig_svd2x2_f64(d[l], e[l], d[m], &smx, &smn, &u00, &u01, &u10, &u11,
                           &v00, &v01, &v10, &v11);
            d[l] = smx;
            d[m] = smn;
            e[l] = 0.0;
            if (compuv) {
                for (size_t row = 0u; row < n; row++) {
                    double ul = u[row * ldu + l];
                    double um = u[row * ldu + m];
                    u[row * ldu + l] = ul * u00 + um * u10;
                    u[row * ldu + m] = ul * u01 + um * u11;
                }
                for (size_t col = 0u; col < n; col++) {
                    double vl = vt[l * ldvt + col];
                    double vm = vt[m * ldvt + col];
                    vt[l * ldvt + col] = v00 * vl + v01 * vm;
                    vt[m * ldvt + col] = v10 * vl + v11 * vm;
                }
            }
            if (l == 0u) {
                break;
            }
            m = l - 1u;
            continue;
        }

        if (++iter > max_iter) {
            break;
        }

        // Choose chase direction from larger end to smaller end.
        const int top_down = (fabs(d[l]) >= fabs(d[m])) ? 1 : 0;
        const double d_start = top_down ? fabs(d[l]) : fabs(d[m]);
        double shift = 0.0;
        int use_zero_shift = 0;

        if ((double)(m - l + 1u) * tol * (sminl / smax) <=
            (eps > 0.01 * tol ? eps : 0.01 * tol)) {
            use_zero_shift = 1;
        } else {
            double smx, smn, u00, u01, u10, u11, v00, v01, v10, v11;
            if (top_down) {
                eig_svd2x2_f64(d[m - 1u], e[m - 1u], d[m], &smx, &smn, &u00,
                               &u01, &u10, &u11, &v00, &v01, &v10, &v11);
            } else {
                eig_svd2x2_f64(d[l], e[l], d[l + 1u], &smx, &smn, &u00, &u01,
                               &u10, &u11, &v00, &v01, &v10, &v11);
            }
            shift = smn;
            if (d_start > 0.0 && (shift / d_start) * (shift / d_start) < eps) {
                use_zero_shift = 1;
            }
        }

        if (use_zero_shift) {
            if (top_down) {
                double oldcs = 1.0, oldsn = 0.0, cs = 1.0, sn = 0.0, r = 0.0;
                for (size_t i = l; i < m; i++) {
                    eig_givens_f64(cs * d[i], e[i], &cs, &sn, &r);
                    if (i > l) {
                        e[i - 1u] = oldsn * r;
                    }
                    if (compuv) {
                        for (size_t col = 0u; col < n; col++) {
                            double v0 = vt[i * ldvt + col];
                            double v1 = vt[(i + 1u) * ldvt + col];
                            vt[i * ldvt + col] = cs * v0 + sn * v1;
                            vt[(i + 1u) * ldvt + col] = -sn * v0 + cs * v1;
                        }
                    }
                    eig_givens_f64(oldcs * r, d[i + 1u] * sn, &oldcs, &oldsn,
                                   &d[i]);
                    if (compuv) {
                        for (size_t row = 0u; row < n; row++) {
                            double u0 = u[row * ldu + i];
                            double u1 = u[row * ldu + i + 1u];
                            u[row * ldu + i] = oldcs * u0 + oldsn * u1;
                            u[row * ldu + i + 1u] = -oldsn * u0 + oldcs * u1;
                        }
                    }
                }
                const double h = d[m] * cs;
                d[m] = h * oldcs;
                e[m - 1u] = h * oldsn;
            } else {
                double oldcs = 1.0, oldsn = 0.0, cs = 1.0, sn = 0.0, r = 0.0;
                for (size_t i = m; i > l; i--) {
                    eig_givens_f64(cs * d[i], e[i - 1u], &cs, &sn, &r);
                    if (i < m) {
                        e[i] = oldsn * r;
                    }
                    if (compuv) {
                        for (size_t row = 0u; row < n; row++) {
                            double u0 = u[row * ldu + i];
                            double u1 = u[row * ldu + i - 1u];
                            u[row * ldu + i] = cs * u0 + sn * u1;
                            u[row * ldu + i - 1u] = -sn * u0 + cs * u1;
                        }
                    }
                    eig_givens_f64(oldcs * r, d[i - 1u] * sn, &oldcs, &oldsn,
                                   &d[i]);
                    if (compuv) {
                        for (size_t col = 0u; col < n; col++) {
                            double v0 = vt[i * ldvt + col];
                            double v1 = vt[(i - 1u) * ldvt + col];
                            vt[i * ldvt + col] = oldcs * v0 + oldsn * v1;
                            vt[(i - 1u) * ldvt + col] =
                                -oldsn * v0 + oldcs * v1;
                        }
                    }
                }
                const double h = d[l] * cs;
                d[l] = h * oldcs;
                e[l] = h * oldsn;
            }
        } else {
            if (top_down) {
                double f = (fabs(d[l]) - shift) *
                           (copysign(1.0, d[l]) + shift / d[l]);
                double g = e[l];
                for (size_t i = l; i < m; i++) {
                    double cs, sn, rr;
                    eig_givens_f64(f, g, &cs, &sn, &rr);
                    if (i > l) {
                        e[i - 1u] = rr;
                    }
                    f = cs * d[i] + sn * e[i];
                    e[i] = cs * e[i] - sn * d[i];
                    g = sn * d[i + 1u];
                    d[i + 1u] = cs * d[i + 1u];
                    if (compuv) {
                        for (size_t col = 0u; col < n; col++) {
                            double v0 = vt[i * ldvt + col];
                            double v1 = vt[(i + 1u) * ldvt + col];
                            vt[i * ldvt + col] = cs * v0 + sn * v1;
                            vt[(i + 1u) * ldvt + col] = -sn * v0 + cs * v1;
                        }
                    }
                    eig_givens_f64(f, g, &cs, &sn, &rr);
                    d[i] = rr;
                    f = cs * e[i] + sn * d[i + 1u];
                    d[i + 1u] = cs * d[i + 1u] - sn * e[i];
                    if (i + 1u < m) {
                        g = sn * e[i + 1u];
                        e[i + 1u] = cs * e[i + 1u];
                    }
                    if (compuv) {
                        for (size_t row = 0u; row < n; row++) {
                            double u0 = u[row * ldu + i];
                            double u1 = u[row * ldu + i + 1u];
                            u[row * ldu + i] = cs * u0 + sn * u1;
                            u[row * ldu + i + 1u] = -sn * u0 + cs * u1;
                        }
                    }
                }
                e[m - 1u] = f;
            } else {
                double f = (fabs(d[m]) - shift) *
                           (copysign(1.0, d[m]) + shift / d[m]);
                double g = e[m - 1u];
                for (size_t i = m; i > l; i--) {
                    double cs, sn, rr;
                    eig_givens_f64(f, g, &cs, &sn, &rr);
                    if (i < m) {
                        e[i] = rr;
                    }
                    f = cs * d[i] + sn * e[i - 1u];
                    e[i - 1u] = cs * e[i - 1u] - sn * d[i];
                    g = sn * d[i - 1u];
                    d[i - 1u] = cs * d[i - 1u];
                    if (compuv) {
                        for (size_t row = 0u; row < n; row++) {
                            double u0 = u[row * ldu + i];
                            double u1 = u[row * ldu + i - 1u];
                            u[row * ldu + i] = cs * u0 + sn * u1;
                            u[row * ldu + i - 1u] = -sn * u0 + cs * u1;
                        }
                    }
                    eig_givens_f64(f, g, &cs, &sn, &rr);
                    d[i] = rr;
                    f = cs * e[i - 1u] + sn * d[i - 1u];
                    d[i - 1u] = cs * d[i - 1u] - sn * e[i - 1u];
                    if (i - 1u > l) {
                        g = sn * e[i - 2u];
                        e[i - 2u] = cs * e[i - 2u];
                    }
                    if (compuv) {
                        for (size_t col = 0u; col < n; col++) {
                            double v0 = vt[i * ldvt + col];
                            double v1 = vt[(i - 1u) * ldvt + col];
                            vt[i * ldvt + col] = cs * v0 + sn * v1;
                            vt[(i - 1u) * ldvt + col] = -sn * v0 + cs * v1;
                        }
                    }
                }
                e[l] = f;
            }
        }
    }

    // Enforce non-negative singular values and unscale.
    for (size_t i = 0u; i < n; i++) {
        if (d[i] < 0.0) {
            d[i] = -d[i];
            if (compuv) {
                for (size_t row = 0u; row < n; row++) {
                    u[row * ldu + i] = -u[row * ldu + i];
                }
            }
        }
        if (exp_s != 0) {
            d[i] *= inv_scale;
        }
    }

    // Sort singular values (and U cols / VT rows).
    for (size_t i = 0u; i + 1u < n; i++) {
        size_t best = i;
        double vbest = d[i];
        for (size_t j = i + 1u; j < n; j++) {
            if (ascending ? (d[j] < vbest) : (d[j] > vbest)) {
                vbest = d[j];
                best = j;
            }
        }
        if (best != i) {
            d[best] = d[i];
            d[i] = vbest;
            if (compuv) {
                for (size_t row = 0u; row < n; row++) {
                    double tmp = u[row * ldu + i];
                    u[row * ldu + i] = u[row * ldu + best];
                    u[row * ldu + best] = tmp;
                }
                for (size_t col = 0u; col < n; col++) {
                    double tmp = vt[i * ldvt + col];
                    vt[i * ldvt + col] = vt[best * ldvt + col];
                    vt[best * ldvt + col] = tmp;
                }
            }
        }
    }
    return BM_OK;
}

// Shifted-origin Gu-Eisenstat SVD secular root finder:
//   f(sigma) = 1 + sum_{j=0}^{k-1} z[j]^2 / ((d[j] - sigma) * (d[j] + sigma)) = 0,
//   with 0 = d[0] < d[1] < ... < d[k-1], z[j] != 0 (except possibly z[0] == 0).
// Never squares d[j] or sigma! Preserves full relative accuracy at cond = 1e14.
static void eig_secular_svd_root(size_t k, size_t i, const double *d,
                                 const double *z2, size_t *org_out,
                                 double *tau_out, double *sig_out)
{
    const double eps = DBL_EPSILON;
    if (i == 0u && z2[0] == 0.0) {
        *org_out = 0u;
        *tau_out = 0.0;
        *sig_out = 0.0;
        return;
    }
    if (i + 1u == k) {
        const size_t org = k - 1u;
        const double d_org = d[org];
        double zn = 0.0;
        for (size_t j = 0u; j < k; j++) {
            zn += z2[j];
        }
        zn = sqrt(zn);
        double lo = 0.0;
        double hi = zn;
        if (hi <= 0.0) {
            *org_out = org;
            *tau_out = 0.0;
            *sig_out = d_org;
            return;
        }
        if (k == 1u) {
            *org_out = 0u;
            *tau_out = zn;
            *sig_out = d_org + zn;
            return;
        }
        double tau = 0.5 * hi;
        for (int it = 0; it < 64; it++) {
            const double sig = d_org + tau;
            double psi = 0.0, dpsi = 0.0;
            for (size_t j = 0u; j < k; j++) {
                const double dm = (d[j] - d_org) - tau;
                const double dp = (d[j] + d_org) + tau;
                const double den = dm * dp;
                const double t = z2[j] / den;
                psi += t;
                dpsi += (2.0 * sig) * t / den;
            }
            const double f = 1.0 + psi;
            if (fabs(f) <= 8.0 * eps * (1.0 + fabs(psi)) ||
                (hi - lo) <= 4.0 * eps * fabs(tau)) {
                break;
            }
            if (f < 0.0) {
                lo = tau;
            } else {
                hi = tau;
            }
            const double a = -tau;
            const double denom = f - a * dpsi;
            double tau_new = (denom > 0.0) ? (tau + (a * f) / denom)
                                           : (0.5 * (lo + hi));
            if (!isfinite(tau_new) || tau_new <= lo || tau_new >= hi) {
                tau_new = 0.5 * (lo + hi);
            }
            if (tau_new == tau) {
                break;
            }
            tau = tau_new;
        }
        *org_out = org;
        *tau_out = tau;
        *sig_out = d_org + tau;
        return;
    }

    // Interior root in (d[i], d[i+1]).
    const double gap = d[i + 1u] - d[i];
    const double half = 0.5 * gap;
    double f_mid = 1.0;
    for (size_t j = 0u; j < k; j++) {
        const double dm = (d[j] - d[i]) - half;
        const double dp = (d[j] + d[i]) + half;
        f_mid += z2[j] / (dm * dp);
    }
    size_t org;
    double lo, hi, tau;
    if (f_mid >= 0.0) {
        org = i;
        lo = 0.0;
        hi = half;
        tau = 0.25 * gap;
    } else {
        org = i + 1u;
        lo = -half;
        hi = 0.0;
        tau = -0.25 * gap;
    }
    const double d_org = d[org];

    for (int it = 0; it < 64; it++) {
        const double sig = d_org + tau;
        double psi = 0.0, dpsi = 0.0;
        double phi = 0.0, dphi = 0.0;
        for (size_t j = 0u; j <= i; j++) {
            const double dm = (d[j] - d_org) - tau;
            const double dp = (d[j] + d_org) + tau;
            const double den = dm * dp;
            const double t = z2[j] / den;
            psi += t;
            dpsi += (2.0 * sig) * t / den;
        }
        for (size_t j = i + 1u; j < k; j++) {
            const double dm = (d[j] - d_org) - tau;
            const double dp = (d[j] + d_org) + tau;
            const double den = dm * dp;
            const double t = z2[j] / den;
            phi += t;
            dphi += (2.0 * sig) * t / den;
        }
        const double f = 1.0 + psi + phi;
        const double df = dpsi + dphi;
        if (fabs(f) <= 8.0 * eps * (1.0 + fabs(psi) + fabs(phi)) ||
            (hi - lo) <= 4.0 * eps * fabs(tau)) {
            break;
        }
        if (f < 0.0) {
            lo = tau;
        } else {
            hi = tau;
        }

        const double a = (d[i] - d_org) - tau;
        const double b = (d[i + 1u] - d_org) - tau;
        const double c = f - a * dpsi - b * dphi;
        const double ab = a * b;
        const double b_neg = (a + b) * f - ab * df;
        const double abf = ab * f;
        const double disc = b_neg * b_neg - 4.0 * c * abf;
        double eta = 0.0;
        if (disc >= 0.0) {
            const double sq = sqrt(disc);
            if (b_neg >= 0.0) {
                eta = (b_neg + sq != 0.0) ? (2.0 * abf) / (b_neg + sq) : 0.0;
            } else if (c != 0.0) {
                eta = (b_neg - sq) / (2.0 * c);
            } else {
                eta = abf / b_neg;
            }
        }
        double tau_new = tau + eta;
        if (!isfinite(tau_new) || tau_new <= lo || tau_new >= hi) {
            tau_new = 0.5 * (lo + hi);
        }
        if (tau_new == tau) {
            break;
        }
        tau = tau_new;
    }

    *org_out = org;
    *tau_out = tau;
    *sig_out = d_org + tau;
}

typedef struct {
    size_t k;
    const double *d;
    const double *z;
    const double *z2;
    size_t *org;
    double *tau;
    double *sig;
    double *zhat;
    double *u_sec_d;
    double *vt_sec_d;
    float *u_sec_f;
    float *vt_sec_f;
    uint32_t nthreads;
} eig_sec_svd_ctx;

static void eig_sec_svd_roots_part(void *vctx, uint32_t tid)
{
    eig_sec_svd_ctx *ctx = (eig_sec_svd_ctx *)vctx;
    const size_t i0 = (ctx->k * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t i1 = (ctx->k * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t i = i0; i < i1; i++) {
        eig_secular_svd_root(ctx->k, i, ctx->d, ctx->z2, &ctx->org[i],
                             &ctx->tau[i], &ctx->sig[i]);
    }
}

static void eig_sec_svd_zhat_part(void *vctx, uint32_t tid)
{
    eig_sec_svd_ctx *ctx = (eig_sec_svd_ctx *)vctx;
    const size_t k = ctx->k;
    const size_t j0 = (k * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t j1 = (k * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    const int z0_zero = (ctx->z2[0] == 0.0);
    for (size_t j = j0; j < j1; j++) {
        if (j == 0u && z0_zero) {
            ctx->zhat[0] = 0.0;
            continue;
        }
        const double dj = ctx->d[j];
        const double d_oj = ctx->d[ctx->org[j]];
        const double tj = ctx->tau[j];
        const double dm_jj = (dj - d_oj) - tj;
        const double dp_jj = (dj + d_oj) + tj;
        double prod = (-dm_jj) * dp_jj;
        int exp_acc = 0;
        if (prod <= 0.0 || !isfinite(prod)) {
            ctx->zhat[j] = 0.0;
            continue;
        }
        for (size_t i = 0u; i < k; i++) {
            if (i == j) {
                continue;
            }
            if (i == 0u && z0_zero) {
                // sigma_0 = d_0 = 0 cancels (dj - 0)*(dj + 0) / (dj - 0)*(dj + 0) = 1
                continue;
            }
            const double d_oi = ctx->d[ctx->org[i]];
            const double ti = ctx->tau[i];
            const double dm_ij = (dj - d_oi) - ti;
            const double dp_ij = (dj + d_oi) + ti;
            const double num = dm_ij * dp_ij;
            const double den = (dj - ctx->d[i]) * (dj + ctx->d[i]);
            prod *= num / den;
            if (prod > 1e100 || prod < 1e-100) {
                int e = 0;
                prod = frexp(prod, &e);
                exp_acc += e;
            }
        }
        const double val = ldexp(prod, exp_acc);
        ctx->zhat[j] =
            (val > 0.0 && isfinite(val)) ? copysign(sqrt(val), ctx->z[j]) : 0.0;
    }
}

static void eig_sec_svd_vecs_part(void *vctx, uint32_t tid)
{
    eig_sec_svd_ctx *ctx = (eig_sec_svd_ctx *)vctx;
    const size_t k = ctx->k;
    const size_t i0 = (k * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t i1 = (k * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    const int z0_zero = (ctx->z2[0] == 0.0);

    for (size_t i = i0; i < i1; i++) {
        if (i == 0u && z0_zero) {
            // Exact sigma_0 = 0: v = e_0, u = [1, -zhat_1/d_1, ...] normalized.
            double sc = 1.0, ssq = 1.0;
            for (size_t j = 1u; j < k; j++) {
                double uval = -ctx->zhat[j] / ctx->d[j];
                double av = fabs(uval);
                if (av != 0.0) {
                    if (sc < av) {
                        double r = sc / av;
                        ssq = 1.0 + ssq * r * r;
                        sc = av;
                    } else {
                        double r = av / sc;
                        ssq += r * r;
                    }
                }
            }
            const double inv_u = 1.0 / (sc * sqrt(ssq));
            if (ctx->u_sec_d != NULL) {
                ctx->vt_sec_d[0 * k + 0] = 1.0;
                ctx->u_sec_d[0 * k + 0] = inv_u;
                for (size_t j = 1u; j < k; j++) {
                    ctx->vt_sec_d[0 * k + j] = 0.0;
                    ctx->u_sec_d[j * k + 0] = (-ctx->zhat[j] / ctx->d[j]) * inv_u;
                }
            } else {
                ctx->vt_sec_f[0 * k + 0] = 1.0f;
                ctx->u_sec_f[0 * k + 0] = (float)inv_u;
                for (size_t j = 1u; j < k; j++) {
                    ctx->vt_sec_f[0 * k + j] = 0.0f;
                    ctx->u_sec_f[j * k + 0] =
                        (float)((-ctx->zhat[j] / ctx->d[j]) * inv_u);
                }
            }
            continue;
        }

        const double d_oi = ctx->d[ctx->org[i]];
        const double ti = ctx->tau[i];
        double v_sc = 0.0, v_ssq = 1.0;
        double u_sc = 1.0, u_ssq = 1.0; // u[0] = -1.0
        for (size_t j = 0u; j < k; j++) {
            const double dm = (ctx->d[j] - d_oi) - ti;
            const double dp = (ctx->d[j] + d_oi) + ti;
            const double vv = ctx->zhat[j] / (dm * dp);
            const double av = fabs(vv);
            if (av != 0.0) {
                if (v_sc < av) {
                    double r = v_sc / av;
                    v_ssq = 1.0 + v_ssq * r * r;
                    v_sc = av;
                } else {
                    double r = av / v_sc;
                    v_ssq += r * r;
                }
            }
            if (j > 0u) {
                const double uv = ctx->d[j] * vv;
                const double au = fabs(uv);
                if (au != 0.0) {
                    if (u_sc < au) {
                        double r = u_sc / au;
                        u_ssq = 1.0 + u_ssq * r * r;
                        u_sc = au;
                    } else {
                        double r = au / u_sc;
                        u_ssq += r * r;
                    }
                }
            }
        }
        const double inv_v = (v_sc > 0.0) ? (1.0 / (v_sc * sqrt(v_ssq))) : 0.0;
        const double inv_u = 1.0 / (u_sc * sqrt(u_ssq));

        // U_sec is k x k (column i = u_i); VT_sec is k x k (row i = v_i^T).
        if (ctx->u_sec_d != NULL) {
            ctx->u_sec_d[0u * k + i] = -inv_u;
            for (size_t j = 0u; j < k; j++) {
                const double dm = (ctx->d[j] - d_oi) - ti;
                const double dp = (ctx->d[j] + d_oi) + ti;
                const double vv = ctx->zhat[j] / (dm * dp);
                ctx->vt_sec_d[i * k + j] = vv * inv_v;
                if (j > 0u) {
                    ctx->u_sec_d[j * k + i] = (ctx->d[j] * vv) * inv_u;
                }
            }
        } else {
            ctx->u_sec_f[0u * k + i] = (float)(-inv_u);
            for (size_t j = 0u; j < k; j++) {
                const double dm = (ctx->d[j] - d_oi) - ti;
                const double dp = (ctx->d[j] + d_oi) + ti;
                const double vv = ctx->zhat[j] / (dm * dp);
                ctx->vt_sec_f[i * k + j] = (float)(vv * inv_v);
                if (j > 0u) {
                    ctx->u_sec_f[j * k + i] = (float)((ctx->d[j] * vv) * inv_u);
                }
            }
        }
    }
}

// Leaf solver for n x (n + sqre) upper bidiagonal B (n <= 32, sqre in {0, 1}).
// Produces ascending d[0..n-1], U (n x n, stride ldu), VT ((n+sqre) x (n+sqre),
// stride ldvt; when sqre == 1, row n of VT is the null-space vector).
static bm_status eig_bdsdc_leaf_f64(size_t n, int sqre, double *d, double *e,
                                    double *u, size_t ldu, double *vt,
                                    size_t ldvt)
{
    if (sqre == 0) {
        return eig_bdsqr_f64(n, d, e, u, ldu, vt, ldvt, 1, 1);
    }
    const size_t m = n + 1u;
    double vtg[33 * 33];
    for (size_t i = 0u; i < m; i++) {
        memset(vtg + i * m, 0, m * sizeof(double));
        vtg[i * m + i] = 1.0;
    }
    // Chase e[n-1] (entry (n-1, n)) upward via right Givens rotations.
    double extra = e[n - 1u];
    for (size_t ii = n; ii > 0u; ii--) {
        const size_t i = ii - 1u;
        double cs, sn, rr;
        eig_givens_f64(d[i], extra, &cs, &sn, &rr);
        d[i] = rr;
        if (i > 0u) {
            extra = -sn * e[i - 1u];
            e[i - 1u] = cs * e[i - 1u];
        }
        // Accumulate G_i^T from the left onto rows (i, n) of vtg.
        for (size_t col = 0u; col < m; col++) {
            double vi = vtg[i * m + col];
            double vn = vtg[n * m + col];
            vtg[i * m + col] = cs * vi + sn * vn;
            vtg[n * m + col] = -sn * vi + cs * vn;
        }
    }

    double vtsq[32 * 32];
    bm_status st = eig_bdsqr_f64(n, d, e, u, ldu, vtsq, n, 1, 1);
    if (st != BM_OK) {
        return st;
    }
    // VT[0..n-1, :] = vtsq (n x n) * vtg[0..n-1, :] (n x m); VT[n, :] = vtg[n, :]
    for (size_t i = 0u; i < n; i++) {
        double *vr = vt + i * ldvt;
        for (size_t col = 0u; col < m; col++) {
            double sum = 0.0;
            for (size_t p = 0u; p < n; p++) {
                sum += vtsq[i * n + p] * vtg[p * m + col];
            }
            vr[col] = sum;
        }
    }
    memcpy(vt + n * ldvt, vtg + n * m, m * sizeof(double));
    return BM_OK;
}

// Merge node for Gu-Eisenstat BDSDC (FP64):
//   Child 1: nl x (nl+1), rows [0..nl-1], cols [0..nl], U1 in U[0..nl-1, 0..nl-1],
//            VT1 in VT[0..nl, 0..nl] (row nl is Child 1 null vector).
//   Row nl:  alpha at col nl, beta at col nl+1.
//   Child 2: nr x (nr+sqre), rows [nl+1..n-1], cols [nl+1..m-1], U2 in
//            U[nl+1..n-1, nl+1..n-1], VT2 in VT[nl+1..m-1, nl+1..m-1].
static bm_status eig_bdsdc_merge_f64(size_t nl, size_t nr, int sqre,
                                     double alpha, double beta, double *d,
                                     double *u, size_t ldu, double *vt,
                                     size_t ldvt, uint32_t threads)
{
    const size_t n = nl + 1u + nr;
    const size_t m = n + (size_t)sqre;

    // 1. Assemble sorted arrowhead (d_srt[0..n-1], z_srt[0..n-1]) and null row.
    //    Index 0 is the special row nl / combined null-space column.
    double *d_srt = (double *)eig_alloc(n * sizeof(double));
    double *z_srt = (double *)eig_alloc(n * sizeof(double));
    double *u_work = (double *)eig_calloc(n * n, sizeof(double));
    double *vt_work = (double *)eig_calloc(m * m, sizeof(double));
    uint8_t *ctype = (uint8_t *)eig_alloc(n * sizeof(uint8_t)); // 0=left, 1=right, 2=dense
    size_t *undef_idx = (size_t *)eig_alloc(n * sizeof(size_t));
    size_t *def_idx = (size_t *)eig_alloc(n * sizeof(size_t));
    if (d_srt == NULL || z_srt == NULL || u_work == NULL || vt_work == NULL ||
        ctype == NULL || undef_idx == NULL || def_idx == NULL) {
        free(d_srt);
        free(z_srt);
        free(u_work);
        free(vt_work);
        free(ctype);
        free(undef_idx);
        free(def_idx);
        return BM_ERR_MEMORY;
    }

    // Slot 0: U col 0 = e_{nl}; VT row 0 = combined null vectors of Child 1 & 2.
    d_srt[0] = 0.0;
    u_work[nl * n + 0u] = 1.0;
    ctype[0] = 2u; // special row/col
    const double z0_a = alpha * vt[nl * ldvt + nl];
    if (sqre == 0) {
        z_srt[0] = z0_a;
        memcpy(vt_work + 0u * m, vt + nl * ldvt, (nl + 1u) * sizeof(double));
    } else {
        const double z0_b = beta * vt[(m - 1u) * ldvt + (nl + 1u)];
        double cs, sn, rr;
        eig_givens_f64(z0_a, z0_b, &cs, &sn, &rr);
        z_srt[0] = rr;
        const double *v1_null = vt + nl * ldvt;
        const double *v2_null = vt + (m - 1u) * ldvt + (nl + 1u);
        // Row 0 of vt_work: [cs * v1_null, sn * v2_null]
        // Row n of vt_work (new null vector!): [-sn * v1_null, cs * v2_null]
        for (size_t c = 0u; c <= nl; c++) {
            vt_work[0u * m + c] = cs * v1_null[c];
            vt_work[n * m + c] = -sn * v1_null[c];
        }
        for (size_t c = 0u; c < nr + 1u; c++) {
            vt_work[0u * m + (nl + 1u + c)] = sn * v2_null[c];
            vt_work[n * m + (nl + 1u + c)] = cs * v2_null[c];
        }
    }

    // Merge-sort Child 1 (0..nl-1) and Child 2 (nl+1..n-1) into slots 1..n-1.
    {
        size_t *l_dst = (size_t *)eig_alloc((n + 1u) * sizeof(size_t));
        size_t *l_src = (size_t *)eig_alloc((n + 1u) * sizeof(size_t));
        if (l_dst == NULL || l_src == NULL) {
            free(l_dst);
            free(l_src);
            free(d_srt);
            free(z_srt);
            free(u_work);
            free(vt_work);
            free(ctype);
            free(undef_idx);
            free(def_idx);
            return BM_ERR_MEMORY;
        }
        size_t *r_dst = l_dst + nl;
        size_t *r_src = l_src + nl;
        size_t i1 = 0u, i2 = 0u, dst = 1u;
        const size_t nr_cols = nr + (size_t)sqre;
        while (i1 < nl && i2 < nr) {
            if (d[i1] <= d[nl + 1u + i2]) {
                d_srt[dst] = d[i1];
                z_srt[dst] = alpha * vt[i1 * ldvt + nl];
                ctype[dst] = 0u;
                l_dst[i1] = dst;
                l_src[i1] = i1;
                memcpy(vt_work + dst * m, vt + i1 * ldvt,
                       (nl + 1u) * sizeof(double));
                i1++;
            } else {
                const size_t g2 = nl + 1u + i2;
                d_srt[dst] = d[g2];
                z_srt[dst] = beta * vt[g2 * ldvt + (nl + 1u)];
                ctype[dst] = 1u;
                r_dst[i2] = dst;
                r_src[i2] = g2;
                memcpy(vt_work + dst * m + (nl + 1u),
                       vt + g2 * ldvt + (nl + 1u), nr_cols * sizeof(double));
                i2++;
            }
            dst++;
        }
        while (i1 < nl) {
            d_srt[dst] = d[i1];
            z_srt[dst] = alpha * vt[i1 * ldvt + nl];
            ctype[dst] = 0u;
            l_dst[i1] = dst;
            l_src[i1] = i1;
            memcpy(vt_work + dst * m, vt + i1 * ldvt,
                   (nl + 1u) * sizeof(double));
            i1++;
            dst++;
        }
        while (i2 < nr) {
            const size_t g2 = nl + 1u + i2;
            d_srt[dst] = d[g2];
            z_srt[dst] = beta * vt[g2 * ldvt + (nl + 1u)];
            ctype[dst] = 1u;
            r_dst[i2] = dst;
            r_src[i2] = g2;
            memcpy(vt_work + dst * m + (nl + 1u), vt + g2 * ldvt + (nl + 1u),
                   nr_cols * sizeof(double));
            i2++;
            dst++;
        }
        for (size_t r = 0u; r < nl; r++) {
            double *wr = u_work + r * n;
            const double *ur = u + r * ldu;
            for (size_t j = 0u; j < nl; j++) {
                wr[l_dst[j]] = ur[l_src[j]];
            }
        }
        for (size_t r = nl + 1u; r < n; r++) {
            double *wr = u_work + r * n;
            const double *ur = u + r * ldu;
            for (size_t j = 0u; j < nr; j++) {
                wr[r_dst[j]] = ur[r_src[j]];
            }
        }
        free(l_dst);
        free(l_src);
    }

    // 2. Exact DLASD2 Deflation (preserving small singular values down to 1e-14!).
    const double znrm = eig_nrm2_f64(z_srt, n);
    const double dmax = d_srt[n - 1u] > znrm ? d_srt[n - 1u] : znrm;
    const double tol = 8.0 * DBL_EPSILON * dmax;

    size_t k = 0u, n_def = 0u;
    // Slot 0 (d_srt[0] = 0.0) always enters the secular problem unless all
    // z[1..n-1] are zero!
    if (fabs(z_srt[0]) <= tol && znrm <= tol) {
        // Entire coupling row is zero: everything deflates!
        for (size_t j = 0u; j < n; j++) {
            def_idx[n_def++] = j;
        }
    } else {
        // Check if any d_srt[j] (j >= 1) is identically 0 -> rotate into slot 0!
        size_t pj = 0u;
        for (size_t j = 1u; j < n; j++) {
            if (fabs(z_srt[j]) <= tol) {
                def_idx[n_def++] = j;
                continue;
            }
            // Only deflate d_srt[j] against d_srt[pj] when pj >= 1, OR when
            // pj == 0 and d_srt[j] == 0.0 (exact zero singular value)!
            const double z_pj = z_srt[pj];
            const double z_j = z_srt[j];
            const double r = hypot(z_pj, z_j);
            const double cs = z_j / r;
            const double sn = -z_pj / r;
            const double tau_rot = cs * sn * (d_srt[j] - d_srt[pj]);
            if (pj >= 1u && fabs(tau_rot) <= tol) {
                // Deflate pj into j: rotate BOTH U cols (pj, j) and VT rows (pj, j).
                z_srt[pj] = 0.0;
                z_srt[j] = r;
                const double d_pj_new = cs * cs * d_srt[pj] + sn * sn * d_srt[j];
                const double d_j_new = sn * sn * d_srt[pj] + cs * cs * d_srt[j];
                d_srt[pj] = d_pj_new;
                d_srt[j] = d_j_new;
                const uint8_t tp = ctype[pj];
                const uint8_t tj = ctype[j];
                if (tp != tj) {
                    ctype[pj] = 2u;
                    ctype[j] = 2u;
                }
                for (size_t row = 0u; row < n; row++) {
                    double up = u_work[row * n + pj];
                    double uj = u_work[row * n + j];
                    u_work[row * n + pj] = cs * up + sn * uj;
                    u_work[row * n + j] = -sn * up + cs * uj;
                }
                double *vp_row = vt_work + pj * m;
                double *vj_row = vt_work + j * m;
                for (size_t col = 0u; col < m; col++) {
                    double vp = vp_row[col];
                    double vj = vj_row[col];
                    vp_row[col] = cs * vp + sn * vj;
                    vj_row[col] = -sn * vp + cs * vj;
                }
                def_idx[n_def++] = pj;
                pj = j;
            } else if (pj == 0u && d_srt[j] <= tol) {
                // Exact/near-zero singular value merges into slot 0 (right
                // Givens only on VT rows (0, j), U col j stays orthogonal!).
                double gcs, gsn, grr;
                eig_givens_f64(z_srt[0], z_srt[j], &gcs, &gsn, &grr);
                z_srt[0] = grr;
                z_srt[j] = 0.0;
                double *v0_row = vt_work + 0u * m;
                double *vj_row = vt_work + j * m;
                for (size_t col = 0u; col < m; col++) {
                    double v0 = v0_row[col];
                    double vj = vj_row[col];
                    v0_row[col] = gcs * v0 + gsn * vj;
                    vj_row[col] = -gsn * v0 + gcs * vj;
                }
                def_idx[n_def++] = j;
            } else {
                undef_idx[k++] = pj;
                pj = j;
            }
        }
        undef_idx[k++] = pj;
    }

    // Special case: k == 0 (all deflated) or k == 1 (only slot 0 undeflated).
    if (k == 0u) {
        for (size_t i = 0u; i < n; i++) {
            d[i] = fabs(d_srt[i]);
        }
        for (size_t r = 0u; r < n; r++) {
            memcpy(u + r * ldu, u_work + r * n, n * sizeof(double));
        }
        for (size_t r = 0u; r < m; r++) {
            memcpy(vt + r * ldvt, vt_work + r * m, m * sizeof(double));
        }
        free(d_srt);
        free(z_srt);
        free(u_work);
        free(vt_work);
        free(ctype);
        free(undef_idx);
        free(def_idx);
        return BM_OK;
    }

    // 3. Secular root finding + Gu-Eisenstat Loewner reconstruction.
    double *d_u = (double *)eig_alloc(k * sizeof(double));
    double *z_u = (double *)eig_alloc(k * sizeof(double));
    double *z2_u = (double *)eig_alloc(k * sizeof(double));
    size_t *org_u = (size_t *)eig_alloc(k * sizeof(size_t));
    double *tau_u = (double *)eig_alloc(k * sizeof(double));
    double *sig_u = (double *)eig_alloc(k * sizeof(double));
    double *zhat_u = (double *)eig_alloc(k * sizeof(double));
    double *u_sec = (double *)eig_alloc(k * k * sizeof(double));
    double *vt_sec = (double *)eig_alloc(k * k * sizeof(double));
    if (d_u == NULL || z_u == NULL || z2_u == NULL || org_u == NULL ||
        tau_u == NULL || sig_u == NULL || zhat_u == NULL || u_sec == NULL ||
        vt_sec == NULL) {
        free(d_srt);
        free(z_srt);
        free(u_work);
        free(vt_work);
        free(ctype);
        free(undef_idx);
        free(def_idx);
        free(d_u);
        free(z_u);
        free(z2_u);
        free(org_u);
        free(tau_u);
        free(sig_u);
        free(zhat_u);
        free(u_sec);
        free(vt_sec);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < k; i++) {
        const size_t idx = undef_idx[i];
        d_u[i] = d_srt[idx];
        z_u[i] = z_srt[idx];
        z2_u[i] = z_u[i] * z_u[i];
    }

    if (k == 1u) {
        // Only slot 0 (d=0, z=z_u[0]): M = [z_u[0]], sigma = |z_u[0]|,
        // U_sec = [sgn(z_u[0])], VT_sec = [1].
        sig_u[0] = fabs(z_u[0]);
        u_sec[0] = z_u[0] >= 0.0 ? 1.0 : -1.0;
        vt_sec[0] = 1.0;
    } else {
        const uint32_t sec_th = (k >= 128u && threads != 1u)
                                    ? eig_clamp_threads(threads, 10u)
                                    : 1u;
        eig_sec_svd_ctx sctx = {
            .k = k,
            .d = d_u,
            .z = z_u,
            .z2 = z2_u,
            .org = org_u,
            .tau = tau_u,
            .sig = sig_u,
            .zhat = zhat_u,
            .u_sec_d = u_sec,
            .vt_sec_d = vt_sec,
            .u_sec_f = NULL,
            .vt_sec_f = NULL,
            .nthreads = sec_th,
        };
        if (sec_th > 1u) {
            bm_sme_pool_run(eig_sec_svd_roots_part, &sctx, sec_th);
            bm_sme_pool_run(eig_sec_svd_zhat_part, &sctx, sec_th);
            bm_sme_pool_run(eig_sec_svd_vecs_part, &sctx, sec_th);
        } else {
            eig_sec_svd_roots_part(&sctx, 0u);
            eig_sec_svd_zhat_part(&sctx, 0u);
            eig_sec_svd_vecs_part(&sctx, 0u);
        }
    }

    // 4. Block-sparse Level-3 GEMM merge for U_new (n x k) and VT_new (k x m):
    //    U_new  = U_undef (n x k) * U_sec (k x k)
    //    VT_new = VT_sec (k x k) * VT_undef (k x m)
    double *u_new = (double *)eig_calloc(n * k, sizeof(double));
    double *vt_new = (double *)eig_calloc(k * m, sizeof(double));
    if (u_new == NULL || vt_new == NULL) {
        free(u_new);
        free(vt_new);
        free(d_srt);
        free(z_srt);
        free(u_work);
        free(vt_work);
        free(ctype);
        free(undef_idx);
        free(def_idx);
        free(d_u);
        free(z_u);
        free(z2_u);
        free(org_u);
        free(tau_u);
        free(sig_u);
        free(zhat_u);
        free(u_sec);
        free(vt_sec);
        return BM_ERR_MEMORY;
    }

    // Row nl of u_new comes ONLY from column 0 of u_work (e_{nl})!
    memcpy(u_new + nl * k, u_sec + 0u * k, k * sizeof(double));

    // Partition undeflated 1..k-1 into left (0), dense (2), right (1) for U,
    // and include slot 0 (dense) for VT.
    size_t c_left = 0u, c_dense_u = 0u, c_right = 0u;
    for (size_t i = 1u; i < k; i++) {
        uint8_t t = ctype[undef_idx[i]];
        if (t == 0u) {
            c_left++;
        } else if (t == 2u) {
            c_dense_u++;
        } else {
            c_right++;
        }
    }
    const size_t ku_top = c_left + c_dense_u;
    const size_t ku_bot = c_dense_u + c_right;
    const size_t kv_left = 1u + c_left + c_dense_u; // slot 0 touches left & right
    const size_t kv_right = 1u + c_dense_u + c_right;
    const size_t m_left = nl + 1u;
    const size_t m_right = nr + (size_t)sqre;

    const size_t e_uta = align_up_sz(nl * ku_top, 16u);
    const size_t e_utb = align_up_sz(ku_top * k, 16u);
    const size_t e_uba = align_up_sz(nr * ku_bot, 16u);
    const size_t e_ubb = align_up_sz(ku_bot * k, 16u);
    const size_t e_vla = align_up_sz(k * kv_left, 16u);
    const size_t e_vlb = align_up_sz(kv_left * m_left, 16u);
    const size_t e_vra = align_up_sz(k * kv_right, 16u);
    const size_t e_vrb = align_up_sz(kv_right * m_right, 16u);
    size_t bg_bytes = 0u;
    double *bg_buf = (double *)eig_scratch_acquire(
        (e_uta + e_utb + e_uba + e_ubb + e_vla + e_vlb + e_vra + e_vrb) *
            sizeof(double),
        &bg_bytes);
    size_t *idx_buf = (size_t *)eig_alloc(
        (ku_top + ku_bot + kv_left + kv_right + 4u) * sizeof(size_t));
    bm_status st = BM_OK;
    if (bg_buf == NULL || idx_buf == NULL) {
        st = BM_ERR_MEMORY;
    }

    if (st == BM_OK) {
        double *ut_a = bg_buf;
        double *ut_b = ut_a + e_uta;
        double *ub_a = ut_b + e_utb;
        double *ub_b = ub_a + e_uba;
        double *vl_a = ub_b + e_ubb;
        double *vl_b = vl_a + e_vla;
        double *vr_a = vl_b + e_vlb;
        double *vr_b = vr_a + e_vra;
        size_t *ut_src = idx_buf;
        size_t *ub_src = ut_src + ku_top + 1u;
        size_t *vl_src = ub_src + ku_bot + 1u;
        size_t *vr_src = vl_src + kv_left + 1u;

        size_t pu_t = 0u, pu_b = 0u, pv_l = 0u, pv_r = 0u;
        vl_src[pv_l] = 0u;
        memcpy(vl_b + pv_l * m_left, vt_work + 0u * m,
               m_left * sizeof(double));
        pv_l++;
        if (m_right > 0u) {
            vr_src[pv_r] = 0u;
            memcpy(vr_b + pv_r * m_right, vt_work + 0u * m + m_left,
                   m_right * sizeof(double));
            pv_r++;
        }
        for (size_t i = 1u; i < k; i++) {
            const size_t idx = undef_idx[i];
            const uint8_t t = ctype[idx];
            if (t == 0u || t == 2u) {
                ut_src[pu_t] = idx;
                memcpy(ut_b + pu_t * k, u_sec + i * k, k * sizeof(double));
                pu_t++;
                vl_src[pv_l] = i;
                memcpy(vl_b + pv_l * m_left, vt_work + idx * m,
                       m_left * sizeof(double));
                pv_l++;
            }
            if (t == 1u || t == 2u) {
                ub_src[pu_b] = idx;
                memcpy(ub_b + pu_b * k, u_sec + i * k, k * sizeof(double));
                pu_b++;
                if (m_right > 0u) {
                    vr_src[pv_r] = i;
                    memcpy(vr_b + pv_r * m_right, vt_work + idx * m + m_left,
                           m_right * sizeof(double));
                    pv_r++;
                }
            }
        }
        if (ku_top > 0u) {
            for (size_t r = 0u; r < nl; r++) {
                double *dr = ut_a + r * ku_top;
                const double *sr = u_work + r * n;
                for (size_t p = 0u; p < ku_top; p++) {
                    dr[p] = sr[ut_src[p]];
                }
            }
        }
        if (ku_bot > 0u) {
            for (size_t r = 0u; r < nr; r++) {
                double *dr = ub_a + r * ku_bot;
                const double *sr = u_work + (nl + 1u + r) * n;
                for (size_t p = 0u; p < ku_bot; p++) {
                    dr[p] = sr[ub_src[p]];
                }
            }
        }
        for (size_t r = 0u; r < k; r++) {
            double *dr = vl_a + r * kv_left;
            const double *sr = vt_sec + r * k;
            for (size_t p = 0u; p < kv_left; p++) {
                dr[p] = sr[vl_src[p]];
            }
        }
        if (m_right > 0u) {
            for (size_t r = 0u; r < k; r++) {
                double *dr = vr_a + r * kv_right;
                const double *sr = vt_sec + r * k;
                for (size_t p = 0u; p < kv_right; p++) {
                    dr[p] = sr[vr_src[p]];
                }
            }
        }
        if (ku_top > 0u) {
            st = eig_gemm_f64(0, 0, nl, k, ku_top, ut_a, ku_top, ut_b, k, u_new,
                              k, 0, threads);
        }
        if (st == BM_OK && ku_bot > 0u) {
            st = eig_gemm_f64(0, 0, nr, k, ku_bot, ub_a, ku_bot, ub_b, k,
                              u_new + (nl + 1u) * k, k, 0, threads);
        }
        if (st == BM_OK) {
            st = eig_gemm_f64(0, 0, k, m_left, kv_left, vl_a, kv_left, vl_b,
                              m_left, vt_new, m, 0, threads);
        }
        if (st == BM_OK && m_right > 0u) {
            st = eig_gemm_f64(0, 0, k, m_right, kv_right, vr_a, kv_right, vr_b,
                              m_right, vt_new + m_left, m, 0, threads);
        }
    }
    eig_scratch_release(bg_buf, bg_bytes);
    free(idx_buf);

    if (st == BM_OK) {
        // Sort deflated indices ascending by d_srt and merge with sig_u[0..k-1].
        for (size_t i = 1u; i < n_def; i++) {
            size_t key = def_idx[i];
            double dv = d_srt[key];
            size_t j = i;
            while (j > 0u && d_srt[def_idx[j - 1u]] > dv) {
                def_idx[j] = def_idx[j - 1u];
                j--;
            }
            def_idx[j] = key;
        }
        uint8_t *src_is_u = ctype;
        size_t *src_idx = (size_t *)eig_alloc(n * sizeof(size_t));
        if (src_idx == NULL) {
            st = BM_ERR_MEMORY;
        } else {
            size_t iu = 0u, id = 0u, dst = 0u;
            while (iu < k && id < n_def) {
                if (sig_u[iu] <= d_srt[def_idx[id]]) {
                    d[dst] = sig_u[iu];
                    src_is_u[dst] = 1u;
                    src_idx[dst] = iu;
                    iu++;
                } else {
                    d[dst] = d_srt[def_idx[id]];
                    src_is_u[dst] = 0u;
                    src_idx[dst] = def_idx[id];
                    id++;
                }
                dst++;
            }
            while (iu < k) {
                d[dst] = sig_u[iu];
                src_is_u[dst] = 1u;
                src_idx[dst] = iu;
                iu++;
                dst++;
            }
            while (id < n_def) {
                d[dst] = d_srt[def_idx[id]];
                src_is_u[dst] = 0u;
                src_idx[dst] = def_idx[id];
                id++;
                dst++;
            }
            for (size_t r = 0u; r < n; r++) {
                double *ur = u + r * ldu;
                const double *un_r = u_new + r * k;
                const double *uw_r = u_work + r * n;
                for (size_t c = 0u; c < n; c++) {
                    ur[c] = src_is_u[c] ? un_r[src_idx[c]] : uw_r[src_idx[c]];
                }
            }
            for (size_t r = 0u; r < n; r++) {
                const double *src = src_is_u[r] ? (vt_new + src_idx[r] * m)
                                                : (vt_work + src_idx[r] * m);
                memcpy(vt + r * ldvt, src, m * sizeof(double));
            }
            if (sqre == 1) {
                memcpy(vt + n * ldvt, vt_work + n * m, m * sizeof(double));
            }
            free(src_idx);
        }
    }

    free(u_new);
    free(vt_new);
    free(d_srt);
    free(z_srt);
    free(u_work);
    free(vt_work);
    free(ctype);
    free(undef_idx);
    free(def_idx);
    free(d_u);
    free(z_u);
    free(z2_u);
    free(org_u);
    free(tau_u);
    free(sig_u);
    free(zhat_u);
    free(u_sec);
    free(vt_sec);
    return st;
}

// FP32 Gu-Eisenstat BDSDC merge (double secular + Loewner, FP32 SME2/GPU GEMM).
static bm_status eig_bdsdc_merge_f32(size_t nl, size_t nr, int sqre,
                                     double alpha, double beta, double *d,
                                     float *u, size_t ldu, float *vt,
                                     size_t ldvt, uint32_t threads,
                                     bm_eigen_gemm_f32_cb gemm_cb,
                                     void *gemm_ctx)
{
    const size_t n = nl + 1u + nr;
    const size_t m = n + (size_t)sqre;

    double *d_srt = (double *)eig_alloc(n * sizeof(double));
    double *z_srt = (double *)eig_alloc(n * sizeof(double));
    float *u_work = (float *)eig_calloc(n * n, sizeof(float));
    float *vt_work = (float *)eig_calloc(m * m, sizeof(float));
    uint8_t *ctype = (uint8_t *)eig_alloc(n * sizeof(uint8_t));
    size_t *undef_idx = (size_t *)eig_alloc(n * sizeof(size_t));
    size_t *def_idx = (size_t *)eig_alloc(n * sizeof(size_t));
    if (d_srt == NULL || z_srt == NULL || u_work == NULL || vt_work == NULL ||
        ctype == NULL || undef_idx == NULL || def_idx == NULL) {
        free(d_srt);
        free(z_srt);
        free(u_work);
        free(vt_work);
        free(ctype);
        free(undef_idx);
        free(def_idx);
        return BM_ERR_MEMORY;
    }

    d_srt[0] = 0.0;
    u_work[nl * n + 0u] = 1.0f;
    ctype[0] = 2u;
    const double z0_a = alpha * (double)vt[nl * ldvt + nl];
    if (sqre == 0) {
        z_srt[0] = z0_a;
        memcpy(vt_work + 0u * m, vt + nl * ldvt, (nl + 1u) * sizeof(float));
    } else {
        const double z0_b = beta * (double)vt[(m - 1u) * ldvt + (nl + 1u)];
        double cs, sn, rr;
        eig_givens_f64(z0_a, z0_b, &cs, &sn, &rr);
        z_srt[0] = rr;
        const float *v1_null = vt + nl * ldvt;
        const float *v2_null = vt + (m - 1u) * ldvt + (nl + 1u);
        const float csf = (float)cs, snf = (float)sn;
        for (size_t c = 0u; c <= nl; c++) {
            vt_work[0u * m + c] = csf * v1_null[c];
            vt_work[n * m + c] = -snf * v1_null[c];
        }
        for (size_t c = 0u; c < nr + 1u; c++) {
            vt_work[0u * m + (nl + 1u + c)] = snf * v2_null[c];
            vt_work[n * m + (nl + 1u + c)] = csf * v2_null[c];
        }
    }

    {
        size_t *l_dst = (size_t *)eig_alloc((n + 1u) * sizeof(size_t));
        size_t *l_src = (size_t *)eig_alloc((n + 1u) * sizeof(size_t));
        if (l_dst == NULL || l_src == NULL) {
            free(l_dst);
            free(l_src);
            free(d_srt);
            free(z_srt);
            free(u_work);
            free(vt_work);
            free(ctype);
            free(undef_idx);
            free(def_idx);
            return BM_ERR_MEMORY;
        }
        size_t *r_dst = l_dst + nl;
        size_t *r_src = l_src + nl;
        size_t i1 = 0u, i2 = 0u, dst = 1u;
        const size_t nr_cols = nr + (size_t)sqre;
        while (i1 < nl && i2 < nr) {
            if (d[i1] <= d[nl + 1u + i2]) {
                d_srt[dst] = d[i1];
                z_srt[dst] = alpha * (double)vt[i1 * ldvt + nl];
                ctype[dst] = 0u;
                l_dst[i1] = dst;
                l_src[i1] = i1;
                memcpy(vt_work + dst * m, vt + i1 * ldvt,
                       (nl + 1u) * sizeof(float));
                i1++;
            } else {
                const size_t g2 = nl + 1u + i2;
                d_srt[dst] = d[g2];
                z_srt[dst] = beta * (double)vt[g2 * ldvt + (nl + 1u)];
                ctype[dst] = 1u;
                r_dst[i2] = dst;
                r_src[i2] = g2;
                memcpy(vt_work + dst * m + (nl + 1u),
                       vt + g2 * ldvt + (nl + 1u), nr_cols * sizeof(float));
                i2++;
            }
            dst++;
        }
        while (i1 < nl) {
            d_srt[dst] = d[i1];
            z_srt[dst] = alpha * (double)vt[i1 * ldvt + nl];
            ctype[dst] = 0u;
            l_dst[i1] = dst;
            l_src[i1] = i1;
            memcpy(vt_work + dst * m, vt + i1 * ldvt,
                   (nl + 1u) * sizeof(float));
            i1++;
            dst++;
        }
        while (i2 < nr) {
            const size_t g2 = nl + 1u + i2;
            d_srt[dst] = d[g2];
            z_srt[dst] = beta * (double)vt[g2 * ldvt + (nl + 1u)];
            ctype[dst] = 1u;
            r_dst[i2] = dst;
            r_src[i2] = g2;
            memcpy(vt_work + dst * m + (nl + 1u), vt + g2 * ldvt + (nl + 1u),
                   nr_cols * sizeof(float));
            i2++;
            dst++;
        }
        for (size_t r = 0u; r < nl; r++) {
            float *wr = u_work + r * n;
            const float *ur = u + r * ldu;
            for (size_t j = 0u; j < nl; j++) {
                wr[l_dst[j]] = ur[l_src[j]];
            }
        }
        for (size_t r = nl + 1u; r < n; r++) {
            float *wr = u_work + r * n;
            const float *ur = u + r * ldu;
            for (size_t j = 0u; j < nr; j++) {
                wr[r_dst[j]] = ur[r_src[j]];
            }
        }
        free(l_dst);
        free(l_src);
    }

    const double znrm = eig_nrm2_f64(z_srt, n);
    const double dmax = d_srt[n - 1u] > znrm ? d_srt[n - 1u] : znrm;
    // Keep tight deflation tolerance (1 * FLT_EPSILON) so cond = 1e5 small
    // singular values are never accidentally truncated!
    const double tol = 2.0 * (double)FLT_EPSILON * dmax;

    size_t k = 0u, n_def = 0u;
    if (fabs(z_srt[0]) <= tol && znrm <= tol) {
        for (size_t j = 0u; j < n; j++) {
            def_idx[n_def++] = j;
        }
    } else {
        size_t pj = 0u;
        for (size_t j = 1u; j < n; j++) {
            if (fabs(z_srt[j]) <= tol) {
                def_idx[n_def++] = j;
                continue;
            }
            const double z_pj = z_srt[pj];
            const double z_j = z_srt[j];
            const double r = hypot(z_pj, z_j);
            const double cs = z_j / r;
            const double sn = -z_pj / r;
            const double tau_rot = cs * sn * (d_srt[j] - d_srt[pj]);
            if (pj >= 1u && fabs(tau_rot) <= tol) {
                z_srt[pj] = 0.0;
                z_srt[j] = r;
                const double d_pj_new = cs * cs * d_srt[pj] + sn * sn * d_srt[j];
                const double d_j_new = sn * sn * d_srt[pj] + cs * cs * d_srt[j];
                d_srt[pj] = d_pj_new;
                d_srt[j] = d_j_new;
                if (ctype[pj] != ctype[j]) {
                    ctype[pj] = 2u;
                    ctype[j] = 2u;
                }
                const float csf = (float)cs, snf = (float)sn;
                for (size_t row = 0u; row < n; row++) {
                    float up = u_work[row * n + pj];
                    float uj = u_work[row * n + j];
                    u_work[row * n + pj] = csf * up + snf * uj;
                    u_work[row * n + j] = -snf * up + csf * uj;
                }
                float *vp_row = vt_work + pj * m;
                float *vj_row = vt_work + j * m;
                for (size_t col = 0u; col < m; col++) {
                    float vp = vp_row[col];
                    float vj = vj_row[col];
                    vp_row[col] = csf * vp + snf * vj;
                    vj_row[col] = -snf * vp + csf * vj;
                }
                def_idx[n_def++] = pj;
                pj = j;
            } else if (pj == 0u && d_srt[j] <= tol) {
                double gcs, gsn, grr;
                eig_givens_f64(z_srt[0], z_srt[j], &gcs, &gsn, &grr);
                z_srt[0] = grr;
                z_srt[j] = 0.0;
                const float csf = (float)gcs, snf = (float)gsn;
                float *v0_row = vt_work + 0u * m;
                float *vj_row = vt_work + j * m;
                for (size_t col = 0u; col < m; col++) {
                    float v0 = v0_row[col];
                    float vj = vj_row[col];
                    v0_row[col] = csf * v0 + snf * vj;
                    vj_row[col] = -snf * v0 + csf * vj;
                }
                def_idx[n_def++] = j;
            } else {
                undef_idx[k++] = pj;
                pj = j;
            }
        }
        undef_idx[k++] = pj;
    }

    if (k == 0u) {
        for (size_t i = 0u; i < n; i++) {
            d[i] = fabs(d_srt[i]);
        }
        for (size_t r = 0u; r < n; r++) {
            memcpy(u + r * ldu, u_work + r * n, n * sizeof(float));
        }
        for (size_t r = 0u; r < m; r++) {
            memcpy(vt + r * ldvt, vt_work + r * m, m * sizeof(float));
        }
        free(d_srt);
        free(z_srt);
        free(u_work);
        free(vt_work);
        free(ctype);
        free(undef_idx);
        free(def_idx);
        return BM_OK;
    }

    double *d_u = (double *)eig_alloc(k * sizeof(double));
    double *z_u = (double *)eig_alloc(k * sizeof(double));
    double *z2_u = (double *)eig_alloc(k * sizeof(double));
    size_t *org_u = (size_t *)eig_alloc(k * sizeof(size_t));
    double *tau_u = (double *)eig_alloc(k * sizeof(double));
    double *sig_u = (double *)eig_alloc(k * sizeof(double));
    double *zhat_u = (double *)eig_alloc(k * sizeof(double));
    float *u_sec = (float *)eig_alloc(k * k * sizeof(float));
    float *vt_sec = (float *)eig_alloc(k * k * sizeof(float));
    if (d_u == NULL || z_u == NULL || z2_u == NULL || org_u == NULL ||
        tau_u == NULL || sig_u == NULL || zhat_u == NULL || u_sec == NULL ||
        vt_sec == NULL) {
        free(d_srt);
        free(z_srt);
        free(u_work);
        free(vt_work);
        free(ctype);
        free(undef_idx);
        free(def_idx);
        free(d_u);
        free(z_u);
        free(z2_u);
        free(org_u);
        free(tau_u);
        free(sig_u);
        free(zhat_u);
        free(u_sec);
        free(vt_sec);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < k; i++) {
        const size_t idx = undef_idx[i];
        d_u[i] = d_srt[idx];
        z_u[i] = z_srt[idx];
        z2_u[i] = z_u[i] * z_u[i];
    }

    if (k == 1u) {
        sig_u[0] = fabs(z_u[0]);
        u_sec[0] = z_u[0] >= 0.0 ? 1.0f : -1.0f;
        vt_sec[0] = 1.0f;
    } else {
        const uint32_t sec_th = (k >= 128u && threads != 1u)
                                    ? eig_clamp_threads(threads, 10u)
                                    : 1u;
        eig_sec_svd_ctx sctx = {
            .k = k,
            .d = d_u,
            .z = z_u,
            .z2 = z2_u,
            .org = org_u,
            .tau = tau_u,
            .sig = sig_u,
            .zhat = zhat_u,
            .u_sec_d = NULL,
            .vt_sec_d = NULL,
            .u_sec_f = u_sec,
            .vt_sec_f = vt_sec,
            .nthreads = sec_th,
        };
        if (sec_th > 1u) {
            bm_sme_pool_run(eig_sec_svd_roots_part, &sctx, sec_th);
            bm_sme_pool_run(eig_sec_svd_zhat_part, &sctx, sec_th);
            bm_sme_pool_run(eig_sec_svd_vecs_part, &sctx, sec_th);
        } else {
            eig_sec_svd_roots_part(&sctx, 0u);
            eig_sec_svd_zhat_part(&sctx, 0u);
            eig_sec_svd_vecs_part(&sctx, 0u);
        }
    }

    float *u_new = (float *)eig_calloc(n * k, sizeof(float));
    float *vt_new = (float *)eig_calloc(k * m, sizeof(float));
    if (u_new == NULL || vt_new == NULL) {
        free(u_new);
        free(vt_new);
        free(d_srt);
        free(z_srt);
        free(u_work);
        free(vt_work);
        free(ctype);
        free(undef_idx);
        free(def_idx);
        free(d_u);
        free(z_u);
        free(z2_u);
        free(org_u);
        free(tau_u);
        free(sig_u);
        free(zhat_u);
        free(u_sec);
        free(vt_sec);
        return BM_ERR_MEMORY;
    }

    memcpy(u_new + nl * k, u_sec + 0u * k, k * sizeof(float));

    size_t c_left = 0u, c_dense_u = 0u, c_right = 0u;
    for (size_t i = 1u; i < k; i++) {
        uint8_t t = ctype[undef_idx[i]];
        if (t == 0u) {
            c_left++;
        } else if (t == 2u) {
            c_dense_u++;
        } else {
            c_right++;
        }
    }
    const size_t ku_top = c_left + c_dense_u;
    const size_t ku_bot = c_dense_u + c_right;
    const size_t kv_left = 1u + c_left + c_dense_u;
    const size_t kv_right = 1u + c_dense_u + c_right;
    const size_t m_left = nl + 1u;
    const size_t m_right = nr + (size_t)sqre;

    const size_t e_uta = align_up_sz(nl * ku_top, 32u);
    const size_t e_utb = align_up_sz(ku_top * k, 32u);
    const size_t e_uba = align_up_sz(nr * ku_bot, 32u);
    const size_t e_ubb = align_up_sz(ku_bot * k, 32u);
    const size_t e_vla = align_up_sz(k * kv_left, 32u);
    const size_t e_vlb = align_up_sz(kv_left * m_left, 32u);
    const size_t e_vra = align_up_sz(k * kv_right, 32u);
    const size_t e_vrb = align_up_sz(kv_right * m_right, 32u);
    size_t bg_bytes = 0u;
    float *bg_buf = (float *)eig_scratch_acquire(
        (e_uta + e_utb + e_uba + e_ubb + e_vla + e_vlb + e_vra + e_vrb) *
            sizeof(float),
        &bg_bytes);
    size_t *idx_buf = (size_t *)eig_alloc(
        (ku_top + ku_bot + kv_left + kv_right + 4u) * sizeof(size_t));
    bm_status st = BM_OK;
    if (bg_buf == NULL || idx_buf == NULL) {
        st = BM_ERR_MEMORY;
    }

    if (st == BM_OK) {
        float *ut_a = bg_buf;
        float *ut_b = ut_a + e_uta;
        float *ub_a = ut_b + e_utb;
        float *ub_b = ub_a + e_uba;
        float *vl_a = ub_b + e_ubb;
        float *vl_b = vl_a + e_vla;
        float *vr_a = vl_b + e_vlb;
        float *vr_b = vr_a + e_vra;
        size_t *ut_src = idx_buf;
        size_t *ub_src = ut_src + ku_top + 1u;
        size_t *vl_src = ub_src + ku_bot + 1u;
        size_t *vr_src = vl_src + kv_left + 1u;

        size_t pu_t = 0u, pu_b = 0u, pv_l = 0u, pv_r = 0u;
        vl_src[pv_l] = 0u;
        memcpy(vl_b + pv_l * m_left, vt_work + 0u * m, m_left * sizeof(float));
        pv_l++;
        if (m_right > 0u) {
            vr_src[pv_r] = 0u;
            memcpy(vr_b + pv_r * m_right, vt_work + 0u * m + m_left,
                   m_right * sizeof(float));
            pv_r++;
        }
        for (size_t i = 1u; i < k; i++) {
            const size_t idx = undef_idx[i];
            const uint8_t t = ctype[idx];
            if (t == 0u || t == 2u) {
                ut_src[pu_t] = idx;
                memcpy(ut_b + pu_t * k, u_sec + i * k, k * sizeof(float));
                pu_t++;
                vl_src[pv_l] = i;
                memcpy(vl_b + pv_l * m_left, vt_work + idx * m,
                       m_left * sizeof(float));
                pv_l++;
            }
            if (t == 1u || t == 2u) {
                ub_src[pu_b] = idx;
                memcpy(ub_b + pu_b * k, u_sec + i * k, k * sizeof(float));
                pu_b++;
                if (m_right > 0u) {
                    vr_src[pv_r] = i;
                    memcpy(vr_b + pv_r * m_right, vt_work + idx * m + m_left,
                           m_right * sizeof(float));
                    pv_r++;
                }
            }
        }
        if (ku_top > 0u) {
            for (size_t r = 0u; r < nl; r++) {
                float *dr = ut_a + r * ku_top;
                const float *sr = u_work + r * n;
                for (size_t p = 0u; p < ku_top; p++) {
                    dr[p] = sr[ut_src[p]];
                }
            }
        }
        if (ku_bot > 0u) {
            for (size_t r = 0u; r < nr; r++) {
                float *dr = ub_a + r * ku_bot;
                const float *sr = u_work + (nl + 1u + r) * n;
                for (size_t p = 0u; p < ku_bot; p++) {
                    dr[p] = sr[ub_src[p]];
                }
            }
        }
        for (size_t r = 0u; r < k; r++) {
            float *dr = vl_a + r * kv_left;
            const float *sr = vt_sec + r * k;
            for (size_t p = 0u; p < kv_left; p++) {
                dr[p] = sr[vl_src[p]];
            }
        }
        if (m_right > 0u) {
            for (size_t r = 0u; r < k; r++) {
                float *dr = vr_a + r * kv_right;
                const float *sr = vt_sec + r * k;
                for (size_t p = 0u; p < kv_right; p++) {
                    dr[p] = sr[vr_src[p]];
                }
            }
        }
        if (ku_top > 0u) {
            if (gemm_cb != NULL &&
                (double)nl * (double)k * (double)ku_top >= 3.0e7) {
                st = gemm_cb(gemm_ctx, (uint32_t)nl, (uint32_t)k,
                             (uint32_t)ku_top, ut_a, (uint32_t)ku_top, ut_b,
                             (uint32_t)k, u_new, (uint32_t)k);
            } else {
                st = bm_cpu_eigen_gemm_f32(0, 0, nl, k, ku_top, ut_a, ku_top,
                                           ut_b, k, u_new, k, 0, threads);
            }
        }
        if (st == BM_OK && ku_bot > 0u) {
            if (gemm_cb != NULL &&
                (double)nr * (double)k * (double)ku_bot >= 3.0e7) {
                st = gemm_cb(gemm_ctx, (uint32_t)nr, (uint32_t)k,
                             (uint32_t)ku_bot, ub_a, (uint32_t)ku_bot, ub_b,
                             (uint32_t)k, u_new + (nl + 1u) * k, (uint32_t)k);
            } else {
                st = bm_cpu_eigen_gemm_f32(0, 0, nr, k, ku_bot, ub_a, ku_bot,
                                           ub_b, k, u_new + (nl + 1u) * k, k, 0,
                                           threads);
            }
        }
        if (st == BM_OK) {
            if (gemm_cb != NULL &&
                (double)k * (double)m_left * (double)kv_left >= 3.0e7) {
                st = gemm_cb(gemm_ctx, (uint32_t)k, (uint32_t)m_left,
                             (uint32_t)kv_left, vl_a, (uint32_t)kv_left, vl_b,
                             (uint32_t)m_left, vt_new, (uint32_t)m);
            } else {
                st = bm_cpu_eigen_gemm_f32(0, 0, k, m_left, kv_left, vl_a,
                                           kv_left, vl_b, m_left, vt_new, m, 0,
                                           threads);
            }
        }
        if (st == BM_OK && m_right > 0u) {
            if (gemm_cb != NULL &&
                (double)k * (double)m_right * (double)kv_right >= 3.0e7) {
                st = gemm_cb(gemm_ctx, (uint32_t)k, (uint32_t)m_right,
                             (uint32_t)kv_right, vr_a, (uint32_t)kv_right, vr_b,
                             (uint32_t)m_right, vt_new + m_left, (uint32_t)m);
            } else {
                st = bm_cpu_eigen_gemm_f32(0, 0, k, m_right, kv_right, vr_a,
                                           kv_right, vr_b, m_right,
                                           vt_new + m_left, m, 0, threads);
            }
        }
    }
    eig_scratch_release(bg_buf, bg_bytes);
    free(idx_buf);

    if (st == BM_OK) {
        for (size_t i = 1u; i < n_def; i++) {
            size_t key = def_idx[i];
            double dv = d_srt[key];
            size_t j = i;
            while (j > 0u && d_srt[def_idx[j - 1u]] > dv) {
                def_idx[j] = def_idx[j - 1u];
                j--;
            }
            def_idx[j] = key;
        }
        uint8_t *src_is_u = ctype;
        size_t *src_idx = (size_t *)eig_alloc(n * sizeof(size_t));
        if (src_idx == NULL) {
            st = BM_ERR_MEMORY;
        } else {
            size_t iu = 0u, id = 0u, dst = 0u;
            while (iu < k && id < n_def) {
                if (sig_u[iu] <= d_srt[def_idx[id]]) {
                    d[dst] = sig_u[iu];
                    src_is_u[dst] = 1u;
                    src_idx[dst] = iu;
                    iu++;
                } else {
                    d[dst] = d_srt[def_idx[id]];
                    src_is_u[dst] = 0u;
                    src_idx[dst] = def_idx[id];
                    id++;
                }
                dst++;
            }
            while (iu < k) {
                d[dst] = sig_u[iu];
                src_is_u[dst] = 1u;
                src_idx[dst] = iu;
                iu++;
                dst++;
            }
            while (id < n_def) {
                d[dst] = d_srt[def_idx[id]];
                src_is_u[dst] = 0u;
                src_idx[dst] = def_idx[id];
                id++;
                dst++;
            }
            for (size_t r = 0u; r < n; r++) {
                float *ur = u + r * ldu;
                const float *un_r = u_new + r * k;
                const float *uw_r = u_work + r * n;
                for (size_t c = 0u; c < n; c++) {
                    ur[c] = src_is_u[c] ? un_r[src_idx[c]] : uw_r[src_idx[c]];
                }
            }
            for (size_t r = 0u; r < n; r++) {
                const float *src = src_is_u[r] ? (vt_new + src_idx[r] * m)
                                               : (vt_work + src_idx[r] * m);
                memcpy(vt + r * ldvt, src, m * sizeof(float));
            }
            if (sqre == 1) {
                memcpy(vt + n * ldvt, vt_work + n * m, m * sizeof(float));
            }
            free(src_idx);
        }
    }

    free(u_new);
    free(vt_new);
    free(d_srt);
    free(z_srt);
    free(u_work);
    free(vt_work);
    free(ctype);
    free(undef_idx);
    free(def_idx);
    free(d_u);
    free(z_u);
    free(z2_u);
    free(org_u);
    free(tau_u);
    free(sig_u);
    free(zhat_u);
    free(u_sec);
    free(vt_sec);
    return st;
}

// Bottom-up binary tree node for BDSDC.
typedef struct {
    size_t off;
    size_t n;
    size_t nl;
    size_t nr;
    int sqre;
    int lvl;
    double alpha;
    double beta;
} eig_bdsdc_node;

static int eig_bdsdc_build_tree(size_t off, size_t n, int sqre, const double *d,
                                const double *e, eig_bdsdc_node *nodes,
                                size_t *count)
{
    const size_t id = (*count)++;
    nodes[id].off = off;
    nodes[id].n = n;
    nodes[id].sqre = sqre;
    if (n <= 32u) {
        nodes[id].nl = 0u;
        nodes[id].nr = 0u;
        nodes[id].lvl = 0;
        nodes[id].alpha = 0.0;
        nodes[id].beta = 0.0;
        return 0;
    }
    const size_t nl = n / 2u;
    const size_t nr = n - nl - 1u;
    nodes[id].nl = nl;
    nodes[id].nr = nr;
    nodes[id].alpha = d[off + nl];
    nodes[id].beta = e[off + nl];
    int l1 = eig_bdsdc_build_tree(off, nl, 1, d, e, nodes, count);
    int l2 = eig_bdsdc_build_tree(off + nl + 1u, nr, sqre, d, e, nodes, count);
    int my_lvl = (l1 > l2 ? l1 : l2) + 1;
    nodes[id].lvl = my_lvl;
    return my_lvl;
}

typedef struct {
    const eig_bdsdc_node *nodes;
    const size_t *ids;
    size_t cnt;
    double *d;
    double *e;
    double *u_d;
    double *vt_d;
    float *u_f;
    float *vt_f;
    size_t ldu, ldvt;
    uint32_t nthreads;
    _Atomic int err;
} eig_bdsdc_lvl_ctx;

static void eig_bdsdc_leaf_part(void *vctx, uint32_t tid)
{
    eig_bdsdc_lvl_ctx *ctx = (eig_bdsdc_lvl_ctx *)vctx;
    const size_t i0 = (ctx->cnt * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t i1 = (ctx->cnt * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t idx = i0; idx < i1; idx++) {
        const eig_bdsdc_node *nd = &ctx->nodes[ctx->ids[idx]];
        const size_t off = nd->off;
        const size_t nn = nd->n;
        const size_t mm = nn + (size_t)nd->sqre;
        if (ctx->u_d != NULL) {
            bm_status st = eig_bdsdc_leaf_f64(
                nn, nd->sqre, ctx->d + off, ctx->e + off,
                ctx->u_d + off * ctx->ldu + off, ctx->ldu,
                ctx->vt_d + off * ctx->ldvt + off, ctx->ldvt);
            if (st != BM_OK) {
                atomic_store_explicit(&ctx->err, (int)st, memory_order_relaxed);
            }
        } else {
            double uloc[32 * 32], vtloc[33 * 33];
            bm_status st = eig_bdsdc_leaf_f64(nn, nd->sqre, ctx->d + off,
                                              ctx->e + off, uloc, nn, vtloc,
                                              mm);
            if (st != BM_OK) {
                atomic_store_explicit(&ctx->err, (int)st, memory_order_relaxed);
                continue;
            }
            for (size_t r = 0u; r < nn; r++) {
                float *ur = ctx->u_f + (off + r) * ctx->ldu + off;
                for (size_t c = 0u; c < nn; c++) {
                    ur[c] = (float)uloc[r * nn + c];
                }
            }
            for (size_t r = 0u; r < mm; r++) {
                float *vr = ctx->vt_f + (off + r) * ctx->ldvt + off;
                for (size_t c = 0u; c < mm; c++) {
                    vr[c] = (float)vtloc[r * mm + c];
                }
            }
        }
    }
}

static void eig_bdsdc_par_merge_part(void *vctx, uint32_t tid)
{
    eig_bdsdc_lvl_ctx *ctx = (eig_bdsdc_lvl_ctx *)vctx;
    const size_t i0 = (ctx->cnt * (size_t)tid) / (size_t)ctx->nthreads;
    const size_t i1 = (ctx->cnt * (size_t)(tid + 1u)) / (size_t)ctx->nthreads;
    for (size_t idx = i0; idx < i1; idx++) {
        const eig_bdsdc_node *nd = &ctx->nodes[ctx->ids[idx]];
        const size_t off = nd->off;
        bm_status st;
        if (ctx->u_d != NULL) {
            st = eig_bdsdc_merge_f64(nd->nl, nd->nr, nd->sqre, nd->alpha,
                                     nd->beta, ctx->d + off,
                                     ctx->u_d + off * ctx->ldu + off, ctx->ldu,
                                     ctx->vt_d + off * ctx->ldvt + off,
                                     ctx->ldvt, 1u);
        } else {
            st = eig_bdsdc_merge_f32(nd->nl, nd->nr, nd->sqre, nd->alpha,
                                     nd->beta, ctx->d + off,
                                     ctx->u_f + off * ctx->ldu + off, ctx->ldu,
                                     ctx->vt_f + off * ctx->ldvt + off,
                                     ctx->ldvt, 1u, NULL, NULL);
        }
        if (st != BM_OK) {
            atomic_store_explicit(&ctx->err, (int)st, memory_order_relaxed);
        }
    }
}

static bm_status eig_bdsdc_driver(size_t n, double *d, double *e, double *u_d,
                                  double *vt_d, float *u_f, float *vt_f,
                                  size_t ldu, size_t ldvt, int compuv,
                                  uint32_t threads,
                                  bm_eigen_gemm_f32_cb gemm_cb, void *gemm_ctx)
{
    if (!compuv || n <= 32u) {
        if (!compuv) {
            return eig_bdsqr_f64(n, d, e, NULL, 0u, NULL, 0u, 0, 0);
        }
        if (u_d != NULL) {
            return eig_bdsqr_f64(n, d, e, u_d, ldu, vt_d, ldvt, 1, 0);
        }
        double uloc[32 * 32], vtloc[32 * 32];
        bm_status st = eig_bdsqr_f64(n, d, e, uloc, n, vtloc, n, 1, 0);
        if (st == BM_OK) {
            for (size_t r = 0u; r < n; r++) {
                for (size_t c = 0u; c < n; c++) {
                    u_f[r * ldu + c] = (float)uloc[r * n + c];
                    vt_f[r * ldvt + c] = (float)vtloc[r * n + c];
                }
            }
        }
        return st;
    }

    if (u_d != NULL) {
        for (size_t r = 0u; r < n; r++) {
            memset(u_d + r * ldu, 0, n * sizeof(double));
            memset(vt_d + r * ldvt, 0, n * sizeof(double));
        }
    } else {
        for (size_t r = 0u; r < n; r++) {
            memset(u_f + r * ldu, 0, n * sizeof(float));
            memset(vt_f + r * ldvt, 0, n * sizeof(float));
        }
    }

    const size_t max_nodes = 4u * ((n + 15u) / 16u) + 8u;
    eig_bdsdc_node *nodes =
        (eig_bdsdc_node *)eig_alloc(max_nodes * sizeof(eig_bdsdc_node));
    size_t *lvl_ids = (size_t *)eig_alloc(max_nodes * sizeof(size_t));
    if (nodes == NULL || lvl_ids == NULL) {
        free(nodes);
        free(lvl_ids);
        return BM_ERR_MEMORY;
    }

    size_t n_nodes = 0u;
    const int max_lvl = eig_bdsdc_build_tree(0u, n, 0, d, e, nodes, &n_nodes);

    bm_status st = BM_OK;
    for (int lvl = 0; lvl <= max_lvl && st == BM_OK; lvl++) {
        size_t cnt = 0u;
        size_t max_sub = 0u;
        for (size_t i = 0u; i < n_nodes; i++) {
            if (nodes[i].lvl == lvl) {
                lvl_ids[cnt++] = i;
                if (nodes[i].n > max_sub) {
                    max_sub = nodes[i].n;
                }
            }
        }
        if (cnt == 0u) {
            continue;
        }
        if (lvl == 0) {
            const uint32_t lt = eig_clamp_threads(threads, (uint32_t)cnt);
            eig_bdsdc_lvl_ctx lctx = {
                .nodes = nodes,
                .ids = lvl_ids,
                .cnt = cnt,
                .d = d,
                .e = e,
                .u_d = u_d,
                .vt_d = vt_d,
                .u_f = u_f,
                .vt_f = vt_f,
                .ldu = ldu,
                .ldvt = ldvt,
                .nthreads = lt,
            };
            atomic_init(&lctx.err, 0);
            if (lt > 1u) {
                bm_sme_pool_run(eig_bdsdc_leaf_part, &lctx, lt);
            } else {
                eig_bdsdc_leaf_part(&lctx, 0u);
            }
            st = (bm_status)atomic_load_explicit(&lctx.err,
                                                 memory_order_relaxed);
        } else if (cnt >= 2u && max_sub <= 256u && threads != 1u) {
            const uint32_t mt = eig_clamp_threads(threads, (uint32_t)cnt);
            eig_bdsdc_lvl_ctx mctx = {
                .nodes = nodes,
                .ids = lvl_ids,
                .cnt = cnt,
                .d = d,
                .e = e,
                .u_d = u_d,
                .vt_d = vt_d,
                .u_f = u_f,
                .vt_f = vt_f,
                .ldu = ldu,
                .ldvt = ldvt,
                .nthreads = mt,
            };
            atomic_init(&mctx.err, 0);
            bm_sme_pool_run(eig_bdsdc_par_merge_part, &mctx, mt);
            st = (bm_status)atomic_load_explicit(&mctx.err,
                                                 memory_order_relaxed);
        } else {
            for (size_t idx = 0u; idx < cnt && st == BM_OK; idx++) {
                const eig_bdsdc_node *nd = &nodes[lvl_ids[idx]];
                const size_t off = nd->off;
                if (u_d != NULL) {
                    st = eig_bdsdc_merge_f64(nd->nl, nd->nr, nd->sqre,
                                             nd->alpha, nd->beta, d + off,
                                             u_d + off * ldu + off, ldu,
                                             vt_d + off * ldvt + off, ldvt,
                                             threads);
                } else {
                    st = eig_bdsdc_merge_f32(nd->nl, nd->nr, nd->sqre,
                                             nd->alpha, nd->beta, d + off,
                                             u_f + off * ldu + off, ldu,
                                             vt_f + off * ldvt + off, ldvt,
                                             threads, gemm_cb, gemm_ctx);
                }
            }
        }
    }

    free(nodes);
    free(lvl_ids);
    if (st != BM_OK) {
        return st;
    }

    // Reverse ascending singular values (and U cols, VT rows) to descending!
    for (size_t i = 0u; i < n / 2u; i++) {
        const size_t j = n - 1u - i;
        double td = d[i];
        d[i] = d[j];
        d[j] = td;
        if (u_d != NULL) {
            for (size_t r = 0u; r < n; r++) {
                double tu = u_d[r * ldu + i];
                u_d[r * ldu + i] = u_d[r * ldu + j];
                u_d[r * ldu + j] = tu;
            }
            for (size_t c = 0u; c < n; c++) {
                double tv = vt_d[i * ldvt + c];
                vt_d[i * ldvt + c] = vt_d[j * ldvt + c];
                vt_d[j * ldvt + c] = tv;
            }
        } else {
            for (size_t r = 0u; r < n; r++) {
                float tu = u_f[r * ldu + i];
                u_f[r * ldu + i] = u_f[r * ldu + j];
                u_f[r * ldu + j] = tu;
            }
            for (size_t c = 0u; c < n; c++) {
                float tv = vt_f[i * ldvt + c];
                vt_f[i * ldvt + c] = vt_f[j * ldvt + c];
                vt_f[j * ldvt + c] = tv;
            }
        }
    }
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_bdsdc_f32(uint32_t n, double *d, double *e, float *u, uint32_t ldu,
                       float *vt, uint32_t ldvt, int compuv, uint32_t threads,
                       bm_eigen_gemm_f32_cb gemm_cb, void *gemm_ctx)
{
    return eig_bdsdc_driver(n, d, e, NULL, NULL, u, vt, ldu, ldvt, compuv,
                            threads, gemm_cb, gemm_ctx);
}

// ---------------------------------------------------------------------------
// Stage 2 (GESVD): Multi-Core Pipelined Upper Band -> Upper Bidiagonal
// ---------------------------------------------------------------------------

typedef struct {
    size_t n, b, stride;
    double *bb_d;
    float *bb_f;
    const size_t *sweep_off;
    double *vl_d, *taul_d, *vr_d, *taur_d;
    float *vl_f, *taul_f, *vr_f, *taur_f;
    int compuv;
    _Atomic uint32_t *done_k;
    uint32_t nthreads;
    uint32_t at_once;
} eig_gb2bd_ctx;

static void eig_gb2bd_sweep_f64(eig_gb2bd_ctx *ctx, size_t i, int parallel)
{
    const size_t n = ctx->n;
    const size_t b = ctx->b;
    const size_t stride = ctx->stride;
    double *bb = ctx->bb_d;
    double vr[128], vl[128], uvec[256];

    size_t k = 0u;
    for (;;) {
        const size_t c1 = i + 1u + k * b;
        if (c1 >= n - 1u) {
            break;
        }
        if (parallel && i > 0u) {
            const uint32_t need = (uint32_t)(k + 3u);
            uint32_t spin = 0u;
            while (atomic_load_explicit(&ctx->done_k[(i - 1u) * 16u],
                                        memory_order_acquire) < need) {
                eig_spin_pause(spin++);
            }
        }
        const size_t c2 = i + (k + 1u) * b < n - 1u ? i + (k + 1u) * b : n - 1u;
        const size_t len = c2 - c1 + 1u;
        const size_t row_tgt = (k == 0u) ? i : (i + 1u + (k - 1u) * b);

        // Part A: Right reflector H_{R, i, k} zeroing B[row_tgt, c1+1..c2].
        double *tgt_r = bb + row_tgt * stride + (c1 - row_tgt + b);
        for (size_t j = 0u; j < len; j++) {
            vr[j] = tgt_r[j];
        }
        const double tau_r = eig_larfg_f64(len, &vr[0], vr + 1u);
        tgt_r[0] = vr[0];
        for (size_t j = 1u; j < len; j++) {
            tgt_r[j] = 0.0;
        }
        vr[0] = 1.0;

        if (ctx->compuv) {
            const size_t ref_idx = ctx->sweep_off[i] + k;
            ctx->taur_d[ref_idx] = tau_r;
            double *vs = ctx->vr_d + ref_idx * b;
            vs[0] = 1.0;
            for (size_t j = 1u; j < len; j++) {
                vs[j] = vr[j];
            }
        }
        if (tau_r != 0.0) {
            for (size_t r = row_tgt + 1u; r <= c2; r++) {
                double *rp = bb + r * stride + (c1 + b - r);
                const double dot = eig_dot_f64(rp, vr, len);
                eig_axpy_f64(-tau_r * dot, vr, rp, len);
            }
        }

        // Part B: Left reflector H_{L, i, k} zeroing B[c1+1..c2, c1].
        for (size_t p = 0u; p < len; p++) {
            vl[p] = bb[(c1 + p) * stride + (b - p)];
        }
        const double tau_l = eig_larfg_f64(len, &vl[0], vl + 1u);
        bb[c1 * stride + b] = vl[0];
        for (size_t p = 1u; p < len; p++) {
            bb[(c1 + p) * stride + (b - p)] = 0.0;
        }
        vl[0] = 1.0;

        if (ctx->compuv) {
            const size_t ref_idx = ctx->sweep_off[i] + k;
            ctx->taul_d[ref_idx] = tau_l;
            double *vs = ctx->vl_d + ref_idx * b;
            vs[0] = 1.0;
            for (size_t p = 1u; p < len; p++) {
                vs[p] = vl[p];
            }
        }
        if (tau_l != 0.0 && c1 + 1u < n) {
            const size_t c3 = c2 + b < n - 1u ? c2 + b : n - 1u;
            const size_t nc = c3 - c1;
            memset(uvec, 0, nc * sizeof(double));
            for (size_t p = 0u; p < len; p++) {
                const double *rp = bb + (c1 + p) * stride + (b + 1u - p);
                eig_axpy_f64(vl[p], rp, uvec, nc);
            }
            for (size_t p = 0u; p < len; p++) {
                double *rp = bb + (c1 + p) * stride + (b + 1u - p);
                eig_axpy_f64(-tau_l * vl[p], uvec, rp, nc);
            }
        }

        k++;
        if (parallel) {
            atomic_store_explicit(&ctx->done_k[i * 16u], (uint32_t)k,
                                  memory_order_release);
        }
    }
    if (parallel) {
        atomic_store_explicit(&ctx->done_k[i * 16u], UINT32_MAX,
                              memory_order_release);
    }
}

static void eig_gb2bd_sweep_f32(eig_gb2bd_ctx *ctx, size_t i, int parallel)
{
    const size_t n = ctx->n;
    const size_t b = ctx->b;
    const size_t stride = ctx->stride;
    float *bb = ctx->bb_f;
    float vr[128], vl[128], uvec[256];

    size_t k = 0u;
    for (;;) {
        const size_t c1 = i + 1u + k * b;
        if (c1 >= n - 1u) {
            break;
        }
        if (parallel && i > 0u) {
            const uint32_t need = (uint32_t)(k + 3u);
            uint32_t spin = 0u;
            while (atomic_load_explicit(&ctx->done_k[(i - 1u) * 16u],
                                        memory_order_acquire) < need) {
                eig_spin_pause(spin++);
            }
        }
        const size_t c2 = i + (k + 1u) * b < n - 1u ? i + (k + 1u) * b : n - 1u;
        const size_t len = c2 - c1 + 1u;
        const size_t row_tgt = (k == 0u) ? i : (i + 1u + (k - 1u) * b);

        float *tgt_r = bb + row_tgt * stride + (c1 - row_tgt + b);
        for (size_t j = 0u; j < len; j++) {
            vr[j] = tgt_r[j];
        }
        const float tau_r = eig_larfg_f32(len, &vr[0], vr + 1u);
        tgt_r[0] = vr[0];
        for (size_t j = 1u; j < len; j++) {
            tgt_r[j] = 0.0f;
        }
        vr[0] = 1.0f;

        if (ctx->compuv) {
            const size_t ref_idx = ctx->sweep_off[i] + k;
            ctx->taur_f[ref_idx] = tau_r;
            float *vs = ctx->vr_f + ref_idx * b;
            vs[0] = 1.0f;
            for (size_t j = 1u; j < len; j++) {
                vs[j] = vr[j];
            }
        }
        if (tau_r != 0.0f) {
            for (size_t r = row_tgt + 1u; r <= c2; r++) {
                float *rp = bb + r * stride + (c1 + b - r);
                const float dot = eig_dot_f32(rp, vr, len);
                eig_axpy_f32(-tau_r * dot, vr, rp, len);
            }
        }

        for (size_t p = 0u; p < len; p++) {
            vl[p] = bb[(c1 + p) * stride + (b - p)];
        }
        const float tau_l = eig_larfg_f32(len, &vl[0], vl + 1u);
        bb[c1 * stride + b] = vl[0];
        for (size_t p = 1u; p < len; p++) {
            bb[(c1 + p) * stride + (b - p)] = 0.0f;
        }
        vl[0] = 1.0f;

        if (ctx->compuv) {
            const size_t ref_idx = ctx->sweep_off[i] + k;
            ctx->taul_f[ref_idx] = tau_l;
            float *vs = ctx->vl_f + ref_idx * b;
            vs[0] = 1.0f;
            for (size_t p = 1u; p < len; p++) {
                vs[p] = vl[p];
            }
        }
        if (tau_l != 0.0f && c1 + 1u < n) {
            const size_t c3 = c2 + b < n - 1u ? c2 + b : n - 1u;
            const size_t nc = c3 - c1;
            memset(uvec, 0, nc * sizeof(float));
            for (size_t p = 0u; p < len; p++) {
                const float *rp = bb + (c1 + p) * stride + (b + 1u - p);
                eig_axpy_f32(vl[p], rp, uvec, nc);
            }
            for (size_t p = 0u; p < len; p++) {
                float *rp = bb + (c1 + p) * stride + (b + 1u - p);
                eig_axpy_f32(-tau_l * vl[p], uvec, rp, nc);
            }
        }

        k++;
        if (parallel) {
            atomic_store_explicit(&ctx->done_k[i * 16u], (uint32_t)k,
                                  memory_order_release);
        }
    }
    if (parallel) {
        atomic_store_explicit(&ctx->done_k[i * 16u], UINT32_MAX,
                              memory_order_release);
    }
}

static void eig_gb2bd_part(void *vctx, uint32_t tid)
{
    eig_gb2bd_ctx *ctx = (eig_gb2bd_ctx *)vctx;
    if (ctx->at_once < ctx->nthreads) {
        if (tid == 0u) {
            for (size_t i = 0u; i + 2u < ctx->n; i++) {
                if (ctx->bb_d != NULL) {
                    eig_gb2bd_sweep_f64(ctx, i, 0);
                } else {
                    eig_gb2bd_sweep_f32(ctx, i, 0);
                }
            }
        }
        return;
    }
    for (size_t i = (size_t)tid; i + 2u < ctx->n; i += (size_t)ctx->nthreads) {
        if (ctx->bb_d != NULL) {
            eig_gb2bd_sweep_f64(ctx, i, 1);
        } else {
            eig_gb2bd_sweep_f32(ctx, i, 1);
        }
    }
}

static bm_status eig_band2bidiag_f64(size_t n, size_t b, double *bb,
                                     size_t stride, double *d, double *e,
                                     int compuv, const size_t *sweep_off,
                                     double *vl, double *taul, double *vr,
                                     double *taur, uint32_t threads)
{
    const size_t n_sweeps = n > 2u ? n - 2u : 0u;
    const size_t max_pipe = (n / b) / 3u;
    uint32_t nt =
        (n >= 256u && max_pipe >= 2u)
            ? eig_clamp_threads(threads, max_pipe < 10u ? (uint32_t)max_pipe : 10u)
            : 1u;
    _Atomic uint32_t *done_k = NULL;
    if (nt > 1u) {
        done_k = (_Atomic uint32_t *)eig_alloc(n_sweeps * 16u *
                                               sizeof(_Atomic uint32_t));
        if (done_k == NULL) {
            return BM_ERR_MEMORY;
        }
        for (size_t i = 0u; i < n_sweeps; i++) {
            atomic_init(&done_k[i * 16u], 0u);
        }
    }
    eig_gb2bd_ctx ctx = {
        .n = n,
        .b = b,
        .stride = stride,
        .bb_d = bb,
        .sweep_off = sweep_off,
        .vl_d = vl,
        .taul_d = taul,
        .vr_d = vr,
        .taur_d = taur,
        .compuv = compuv,
        .done_k = done_k,
        .nthreads = nt,
        .at_once = 1u,
    };
    if (nt > 1u) {
        bm_sme_pool_run_report(eig_gb2bd_part, &ctx, nt, &ctx.at_once);
    } else {
        for (size_t i = 0u; i < n_sweeps; i++) {
            eig_gb2bd_sweep_f64(&ctx, i, 0);
        }
    }
    free(done_k);
    for (size_t r = 0u; r < n; r++) {
        d[r] = bb[r * stride + b];
    }
    for (size_t r = 0u; r + 1u < n; r++) {
        e[r] = bb[r * stride + b + 1u];
    }
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_eigen_band2bidiag_f32(uint32_t n, uint32_t b, float *bb, uint32_t stride,
                             double *d, double *e, int compuv,
                             const size_t *sweep_off, float *vl, float *taul,
                             float *vr, float *taur, uint32_t threads)
{
    const size_t n_sweeps = n > 2u ? (size_t)n - 2u : 0u;
    const size_t max_pipe = (n / b) / 3u;
    uint32_t nt =
        (n >= 256u && max_pipe >= 2u)
            ? eig_clamp_threads(threads, max_pipe < 10u ? (uint32_t)max_pipe : 10u)
            : 1u;
    _Atomic uint32_t *done_k = NULL;
    if (nt > 1u) {
        done_k = (_Atomic uint32_t *)eig_alloc(n_sweeps * 16u *
                                               sizeof(_Atomic uint32_t));
        if (done_k == NULL) {
            return BM_ERR_MEMORY;
        }
        for (size_t i = 0u; i < n_sweeps; i++) {
            atomic_init(&done_k[i * 16u], 0u);
        }
    }
    eig_gb2bd_ctx ctx = {
        .n = n,
        .b = b,
        .stride = stride,
        .bb_f = bb,
        .sweep_off = sweep_off,
        .vl_f = vl,
        .taul_f = taul,
        .vr_f = vr,
        .taur_f = taur,
        .compuv = compuv,
        .done_k = done_k,
        .nthreads = nt,
        .at_once = 1u,
    };
    if (nt > 1u) {
        bm_sme_pool_run_report(eig_gb2bd_part, &ctx, nt, &ctx.at_once);
    } else {
        for (size_t i = 0u; i < n_sweeps; i++) {
            eig_gb2bd_sweep_f32(&ctx, i, 0);
        }
    }
    free(done_k);
    for (size_t r = 0u; r < n; r++) {
        d[r] = (double)bb[r * stride + b];
    }
    for (size_t r = 0u; r + 1u < n; r++) {
        e[r] = (double)bb[r * stride + b + 1u];
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Direct 1-Stage GEBRD (Small m >= n, n <= 64) & 2-Stage GESVD (FP64 & FP32)
// ---------------------------------------------------------------------------

static bm_status eig_gesvd_small_f64(bm_eigen_job job, size_t m, size_t n,
                                     double *a, size_t lda, double *s,
                                     double *u, size_t ldu, double *vt,
                                     size_t ldvt, int exp_a)
{
    double *d = (double *)eig_alloc(n * sizeof(double));
    double *e = (double *)eig_alloc(n * sizeof(double));
    double *tauq = (double *)eig_alloc(n * sizeof(double));
    double *taup = (double *)eig_alloc(n * sizeof(double));
    double *v = (double *)eig_alloc(m * sizeof(double));
    double *ub = (job == BM_EIGEN_VECTORS)
                     ? (double *)eig_alloc(n * n * sizeof(double))
                     : NULL;
    double *vtb = (job == BM_EIGEN_VECTORS)
                      ? (double *)eig_alloc(n * n * sizeof(double))
                      : NULL;
    if (d == NULL || e == NULL || tauq == NULL || taup == NULL || v == NULL ||
        (job == BM_EIGEN_VECTORS && (ub == NULL || vtb == NULL))) {
        free(d);
        free(e);
        free(tauq);
        free(taup);
        free(v);
        free(ub);
        free(vtb);
        return BM_ERR_MEMORY;
    }

    // 1-stage Householder bidiagonalization (m >= n).
    for (size_t i = 0u; i < n; i++) {
        // Left reflector on column i, rows [i .. m-1].
        const size_t len_l = m - i;
        for (size_t r = 0u; r < len_l; r++) {
            v[r] = a[(i + r) * lda + i];
        }
        const double tq = eig_larfg_f64(len_l, &v[0], v + 1u);
        d[i] = v[0];
        tauq[i] = tq;
        v[0] = 1.0;
        for (size_t r = 1u; r < len_l; r++) {
            a[(i + r) * lda + i] = v[r];
        }
        if (tq != 0.0 && i + 1u < n) {
            for (size_t c = i + 1u; c < n; c++) {
                double dot = 0.0;
                for (size_t r = 0u; r < len_l; r++) {
                    dot += v[r] * a[(i + r) * lda + c];
                }
                const double sc = -tq * dot;
                for (size_t r = 0u; r < len_l; r++) {
                    a[(i + r) * lda + c] += sc * v[r];
                }
            }
        }
        // Right reflector on row i, cols [i+1 .. n-1].
        if (i + 1u < n) {
            const size_t len_r = n - (i + 1u);
            double *row_i = a + i * lda + (i + 1u);
            const double tp = eig_larfg_f64(len_r, &row_i[0], row_i + 1u);
            e[i] = row_i[0];
            taup[i] = tp;
            if (tp != 0.0 && i + 1u < m) {
                v[0] = 1.0;
                for (size_t c = 1u; c < len_r; c++) {
                    v[c] = row_i[c];
                }
                for (size_t r = i + 1u; r < m; r++) {
                    double *rr = a + r * lda + (i + 1u);
                    const double dot = eig_dot_f64(rr, v, len_r);
                    eig_axpy_f64(-tp * dot, v, rr, len_r);
                }
            }
        } else {
            taup[i] = 0.0;
        }
    }

    bm_status st = eig_bdsqr_f64(n, d, e, ub, n, vtb, n,
                                 job == BM_EIGEN_VECTORS, 0);
    if (st == BM_OK) {
        for (size_t i = 0u; i < n; i++) {
            s[i] = exp_a != 0 ? ldexp(d[i], exp_a) : d[i];
        }
        if (job == BM_EIGEN_VECTORS) {
            // Form U (m x n) = Q_L * [ub; 0].
            for (size_t r = 0u; r < n; r++) {
                memcpy(u + r * ldu, ub + r * n, n * sizeof(double));
            }
            for (size_t r = n; r < m; r++) {
                memset(u + r * ldu, 0, n * sizeof(double));
            }
            for (size_t ii = n; ii > 0u; ii--) {
                const size_t i = ii - 1u;
                const double tq = tauq[i];
                if (tq == 0.0) {
                    continue;
                }
                const size_t len_l = m - i;
                v[0] = 1.0;
                for (size_t r = 1u; r < len_l; r++) {
                    v[r] = a[(i + r) * lda + i];
                }
                for (size_t c = 0u; c < n; c++) {
                    double dot = 0.0;
                    for (size_t r = 0u; r < len_l; r++) {
                        dot += v[r] * u[(i + r) * ldu + c];
                    }
                    const double sc = -tq * dot;
                    for (size_t r = 0u; r < len_l; r++) {
                        u[(i + r) * ldu + c] += sc * v[r];
                    }
                }
            }

            // Form VT (n x n) = vtb * Q_R^T.
            for (size_t r = 0u; r < n; r++) {
                memcpy(vt + r * ldvt, vtb + r * n, n * sizeof(double));
            }
            for (size_t ii = n > 1u ? n - 1u : 0u; ii > 0u; ii--) {
                const size_t i = ii - 1u;
                const double tp = taup[i];
                if (tp == 0.0) {
                    continue;
                }
                const size_t len_r = n - (i + 1u);
                v[0] = 1.0;
                const double *row_i = a + i * lda + (i + 1u);
                for (size_t c = 1u; c < len_r; c++) {
                    v[c] = row_i[c];
                }
                for (size_t r = 0u; r < n; r++) {
                    double *vr = vt + r * ldvt + (i + 1u);
                    const double dot = eig_dot_f64(vr, v, len_r);
                    eig_axpy_f64(-tp * dot, v, vr, len_r);
                }
            }
        }
    }

    free(d);
    free(e);
    free(tauq);
    free(taup);
    free(v);
    free(ub);
    free(vtb);
    return st;
}

// Core tall-or-square (m >= n) exact FP64 GESVD on already-validated & scaled
// working copy A_work (m x ldw).
static bm_status eig_gesvd_tall_f64(bm_eigen_job job, size_t m, size_t n,
                                    double *aw, size_t ldw, double *s,
                                    double *u, size_t ldu, double *vt,
                                    size_t ldvt, int exp_a, uint32_t threads)
{
    if (n <= 64u && m <= 128u) {
        return eig_gesvd_small_f64(job, m, n, aw, ldw, s, u, ldu, vt, ldvt,
                                   exp_a);
    }

    // Tall-skinny QR-first path (m >= 1.6 * n): A = Q * R -> SVD(R) -> U = Q * U_R.
    if (m >= (n * 8u) / 5u && n >= 1u) {
        double *tau = (double *)eig_alloc(n * sizeof(double));
        double *r_mat = (double *)eig_calloc(n * n, sizeof(double));
        double *ur = (job == BM_EIGEN_VECTORS)
                         ? (double *)eig_alloc(n * n * sizeof(double))
                         : NULL;
        if (tau == NULL || r_mat == NULL ||
            (job == BM_EIGEN_VECTORS && ur == NULL)) {
            free(tau);
            free(r_mat);
            free(ur);
            return BM_ERR_MEMORY;
        }
        bm_status st = bm_cpu_qr_dgeqrf((uint32_t)m, (uint32_t)n, aw,
                                        (uint32_t)ldw, tau, threads);
        if (st == BM_OK) {
            for (size_t r = 0u; r < n; r++) {
                memcpy(r_mat + r * n + r, aw + r * ldw + r,
                       (n - r) * sizeof(double));
            }
            st = eig_gesvd_tall_f64(job, n, n, r_mat, n, s, ur, n, vt, ldvt,
                                    exp_a, threads);
        }
        if (st == BM_OK && job == BM_EIGEN_VECTORS) {
            for (size_t r = 0u; r < n; r++) {
                memcpy(u + r * ldu, ur + r * n, n * sizeof(double));
            }
            for (size_t r = n; r < m; r++) {
                memset(u + r * ldu, 0, n * sizeof(double));
            }
            st = bm_cpu_qr_dormqr(BM_QR_NO_TRANS, (uint32_t)m, (uint32_t)n,
                                  (uint32_t)n, aw, (uint32_t)ldw, tau, u,
                                  (uint32_t)ldu, threads);
        }
        free(tau);
        free(r_mat);
        free(ur);
        return st;
    }

    // Small square/near-square (n <= 64).
    if (n <= 64u) {
        return eig_gesvd_small_f64(job, m, n, aw, ldw, s, u, ldu, vt, ldvt,
                                   exp_a);
    }

    // 2-Stage Bidiagonalization (m >= n > 64):
    //   Stage 1: Full (m x n) -> Upper Band B (n x n, half-bandwidth nb).
    const size_t nb = eig_choose_nb(n);
    const size_t stride = 3u * nb + 1u;
    double *bb = (double *)eig_calloc(n * stride, sizeof(double));
    const size_t max_steps = (n + nb - 1u) / nb;
    eig_stage1_blk *sl_blks =
        (eig_stage1_blk *)eig_alloc(max_steps * sizeof(eig_stage1_blk));
    eig_stage1_blk *sr_blks =
        (eig_stage1_blk *)eig_alloc(max_steps * sizeof(eig_stage1_blk));
    const size_t sl_v_cap = m * n + m * nb;
    const size_t sr_v_cap = n * n + n * nb;
    const size_t s_t_cap = max_steps * nb * nb;
    double *sl_v = (job == BM_EIGEN_VECTORS)
                       ? (double *)eig_alloc(sl_v_cap * sizeof(double))
                       : NULL;
    double *sl_t = (job == BM_EIGEN_VECTORS)
                       ? (double *)eig_alloc(s_t_cap * sizeof(double))
                       : NULL;
    double *sr_v = (job == BM_EIGEN_VECTORS)
                       ? (double *)eig_alloc(sr_v_cap * sizeof(double))
                       : NULL;
    double *sr_t = (job == BM_EIGEN_VECTORS)
                       ? (double *)eig_alloc(s_t_cap * sizeof(double))
                       : NULL;
    double *v_cur = (double *)eig_alloc(m * nb * sizeof(double));
    double *t_cur = (double *)eig_alloc(nb * nb * sizeof(double));
    double *rl_cur = (double *)eig_alloc(nb * nb * sizeof(double));
    double *w1 = (double *)eig_alloc(m * nb * sizeof(double));
    double *w2 = (double *)eig_alloc(m * nb * sizeof(double));
    if (bb == NULL || sl_blks == NULL || sr_blks == NULL ||
        (job == BM_EIGEN_VECTORS &&
         (sl_v == NULL || sl_t == NULL || sr_v == NULL || sr_t == NULL)) ||
        v_cur == NULL || t_cur == NULL || rl_cur == NULL || w1 == NULL ||
        w2 == NULL) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(v_cur);
        free(t_cur);
        free(rl_cur);
        free(w1);
        free(w2);
        return BM_ERR_MEMORY;
    }

    size_t n_sl = 0u, sl_v_off = 0u, sl_t_off = 0u;
    size_t n_sr = 0u, sr_v_off = 0u, sr_t_off = 0u;
    bm_status st = BM_OK;

    for (size_t k = 0u; k < n && st == BM_OK; k += nb) {
        const size_t jb = n - k < nb ? n - k : nb;
        const size_t rows = m - k;

        // 1a. Left QR panel A[k..m-1, k..k+jb-1] (rows x jb).
        st = eig_panel_qr_f64(rows, jb, aw + k * ldw + k, ldw, rl_cur, jb,
                              v_cur, jb, t_cur, jb);
        if (st != BM_OK) {
            break;
        }
        // Copy upper-triangular R (jb x jb) into upper band bb.
        for (size_t r = 0u; r < jb; r++) {
            for (size_t c = r; c < jb; c++) {
                bb[(k + r) * stride + (c - r + nb)] = rl_cur[r * jb + c];
            }
        }
        if (job == BM_EIGEN_VECTORS) {
            sl_blks[n_sl].r0 = (uint32_t)k;
            sl_blks[n_sl].m_rows = (uint32_t)rows;
            sl_blks[n_sl].jb = (uint32_t)jb;
            sl_blks[n_sl].v_off = sl_v_off;
            sl_blks[n_sl].t_off = sl_t_off;
            memcpy(sl_v + sl_v_off, v_cur, rows * jb * sizeof(double));
            memcpy(sl_t + sl_t_off, t_cur, jb * jb * sizeof(double));
            sl_v_off += rows * jb;
            sl_t_off += jb * jb;
            n_sl++;
        }

        // 1b. Apply Q_L^T = I - V * T^T * V^T from left to A[k..m-1, k+jb..n-1].
        if (k + jb < n) {
            const size_t rem_c = n - (k + jb);
            double *tr_a = aw + k * ldw + (k + jb);
            st = eig_gemm_f64(1, 0, jb, rem_c, rows, v_cur, jb, tr_a, ldw, w1,
                              rem_c, 0, threads);
            if (st == BM_OK) {
                st = eig_gemm_f64(1, 0, jb, rem_c, jb, t_cur, jb, w1, rem_c, w2,
                                  rem_c, 0, threads);
            }
            if (st == BM_OK) {
                st = eig_gemm_f64(0, 0, rows, rem_c, jb, v_cur, jb, w2, rem_c,
                                  tr_a, ldw, 2, threads);
            }
            if (st != BM_OK) {
                break;
            }

            // 1c. Right LQ panel A[k..k+jb-1, k+jb..n-1] (jb x rem_c).
            const size_t jbr = jb < rem_c ? jb : rem_c;
            st = eig_panel_lq_f64(jb, rem_c, tr_a, ldw, rl_cur, jbr, v_cur, jbr,
                                  t_cur, jbr);
            if (st != BM_OK) {
                break;
            }
            // Copy lower-trapezoidal L (jb x jbr) into upper band bb at
            // cols [k+jb .. k+jb+jbr-1], rows [k .. k+jb-1].
            for (size_t r = 0u; r < jb; r++) {
                const size_t clim = r + 1u < jbr ? r + 1u : jbr;
                for (size_t c = 0u; c < clim; c++) {
                    const size_t gr = k + r;
                    const size_t gc = k + jb + c;
                    bb[gr * stride + (gc - gr + nb)] = rl_cur[r * jbr + c];
                }
            }
            if (job == BM_EIGEN_VECTORS) {
                sr_blks[n_sr].r0 = (uint32_t)(k + jb);
                sr_blks[n_sr].m_rows = (uint32_t)rem_c;
                sr_blks[n_sr].jb = (uint32_t)jbr;
                sr_blks[n_sr].v_off = sr_v_off;
                sr_blks[n_sr].t_off = sr_t_off;
                memcpy(sr_v + sr_v_off, v_cur, rem_c * jbr * sizeof(double));
                memcpy(sr_t + sr_t_off, t_cur, jbr * jbr * sizeof(double));
                sr_v_off += rem_c * jbr;
                sr_t_off += jbr * jbr;
                n_sr++;
            }

            // 1d. Apply Q_R = I - V * T * V^T from right to A[k+jb..m-1, k+jb..n-1].
            const size_t rem_r = m - (k + jb);
            if (rem_r > 0u) {
                double *a22 = aw + (k + jb) * ldw + (k + jb);
                st = eig_gemm_f64(0, 0, rem_r, jbr, rem_c, a22, ldw, v_cur, jbr,
                                  w1, jbr, 0, threads);
                if (st == BM_OK) {
                    st = eig_gemm_f64(0, 0, rem_r, jbr, jbr, w1, jbr, t_cur,
                                      jbr, w2, jbr, 0, threads);
                }
                if (st == BM_OK) {
                    st = eig_gemm_f64(0, 1, rem_r, rem_c, jbr, w2, jbr, v_cur,
                                      jbr, a22, ldw, 2, threads);
                }
            }
        }
    }

    free(v_cur);
    free(t_cur);
    free(rl_cur);
    free(w1);
    free(w2);
    if (st != BM_OK) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        return st;
    }

    // Stage 2: Upper Band (nb) -> Upper Bidiagonal (d, e).
    size_t *sweep_off = (size_t *)eig_alloc((n + 1u) * sizeof(size_t));
    double *d = (double *)eig_alloc(n * sizeof(double));
    double *e = (double *)eig_alloc(n * sizeof(double));
    if (sweep_off == NULL || d == NULL || e == NULL) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(sweep_off);
        free(d);
        free(e);
        return BM_ERR_MEMORY;
    }
    const size_t total_refs = eig_bulge_prefix_sums(n, nb, sweep_off);
    double *vl_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                         ? (double *)eig_alloc(total_refs * nb * sizeof(double))
                         : NULL;
    double *taul_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                           ? (double *)eig_alloc(total_refs * sizeof(double))
                           : NULL;
    double *vr_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                         ? (double *)eig_alloc(total_refs * nb * sizeof(double))
                         : NULL;
    double *taur_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                           ? (double *)eig_alloc(total_refs * sizeof(double))
                           : NULL;
    if (job == BM_EIGEN_VECTORS && total_refs > 0u &&
        (vl_raw == NULL || taul_raw == NULL || vr_raw == NULL ||
         taur_raw == NULL)) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(sweep_off);
        free(d);
        free(e);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        return BM_ERR_MEMORY;
    }

    st = eig_band2bidiag_f64(n, nb, bb, stride, d, e, job == BM_EIGEN_VECTORS,
                             sweep_off, vl_raw, taul_raw, vr_raw, taur_raw,
                             threads);
    free(bb);
    if (st != BM_OK) {
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(sweep_off);
        free(d);
        free(e);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        return st;
    }

    // Stage 3: Bidiagonal Divide-and-Conquer (BDSDC).
    double *ub = (job == BM_EIGEN_VECTORS)
                     ? (double *)eig_alloc(n * n * sizeof(double))
                     : NULL;
    double *vtb = (job == BM_EIGEN_VECTORS)
                      ? (double *)eig_alloc(n * n * sizeof(double))
                      : NULL;
    if (job == BM_EIGEN_VECTORS && (ub == NULL || vtb == NULL)) {
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(sweep_off);
        free(d);
        free(e);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        free(ub);
        free(vtb);
        return BM_ERR_MEMORY;
    }

    st = eig_bdsdc_driver(n, d, e, ub, vtb, NULL, NULL, n, n,
                          job == BM_EIGEN_VECTORS, threads, NULL, NULL);
    free(e);
    if (st == BM_OK) {
        for (size_t i = 0u; i < n; i++) {
            s[i] = exp_a != 0 ? ldexp(d[i], exp_a) : d[i];
        }
    }
    free(d);
    if (st != BM_OK || job == BM_EIGEN_VALUES_ONLY) {
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(sweep_off);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        free(ub);
        free(vtb);
        return st;
    }

    // Stage 4: Blocked Level-3 Back-Transform for U (m x n) and V -> VT (n x n).
    const size_t g_blk = nb >= 16u ? 16u : nb;
    eig_wy_blk *bulge_blks = NULL;
    size_t n_bulge = 0u, bv_tot = 0u, bt_tot = 0u;
    st = eig_plan_bulge_wy(n, nb, g_blk, &bulge_blks, &n_bulge, &bv_tot,
                           &bt_tot);
    double *bv = (st == BM_OK)
                     ? (double *)eig_alloc((bv_tot > 0u ? bv_tot : 1u) *
                                           sizeof(double))
                     : NULL;
    double *bt = (st == BM_OK)
                     ? (double *)eig_alloc((bt_tot > 0u ? bt_tot : 1u) *
                                           sizeof(double))
                     : NULL;
    if (st == BM_OK && (bv == NULL || bt == NULL)) {
        st = BM_ERR_MEMORY;
    }

    // 4a. Back-transform U = Q_L1 * Q_L2 * [ub; 0]
    if (st == BM_OK) {
        if (n_bulge > 0u) {
            const uint32_t bth =
                n_bulge >= 16u ? eig_clamp_threads(threads, 10u) : 1u;
            eig_wy_build_ctx bctx = {
                .n = n,
                .b = nb,
                .g = g_blk,
                .n_blks = n_bulge,
                .blks = bulge_blks,
                .sweep_off = sweep_off,
                .v_raw_d = vl_raw,
                .tau_raw_d = taul_raw,
                .v_blks_d = bv,
                .t_blks_d = bt,
                .nthreads = bth,
            };
            if (bth > 1u) {
                bm_sme_pool_run(eig_wy_build_part, &bctx, bth);
            } else {
                eig_wy_build_part(&bctx, 0u);
            }
        }
        st = eig_run_backtr_f64(m, n, 0u, n, ub, n, u, ldu, bulge_blks, n_bulge,
                                bv, bt, sl_blks, n_sl, sl_v, sl_t, threads);
    }

    // 4b. Back-transform V = Q_R1 * Q_R2 * vtb^T, then transpose V -> VT!
    if (st == BM_OK) {
        // Transpose vtb -> ub (reuse ub buffer as V_bd!).
        for (size_t r = 0u; r < n; r++) {
            for (size_t c = 0u; c < n; c++) {
                ub[c * n + r] = vtb[r * n + c];
            }
        }
        if (n_bulge > 0u) {
            const uint32_t bth =
                n_bulge >= 16u ? eig_clamp_threads(threads, 10u) : 1u;
            eig_wy_build_ctx bctx = {
                .n = n,
                .b = nb,
                .g = g_blk,
                .n_blks = n_bulge,
                .blks = bulge_blks,
                .sweep_off = sweep_off,
                .v_raw_d = vr_raw,
                .tau_raw_d = taur_raw,
                .v_blks_d = bv,
                .t_blks_d = bt,
                .nthreads = bth,
            };
            if (bth > 1u) {
                bm_sme_pool_run(eig_wy_build_part, &bctx, bth);
            } else {
                eig_wy_build_part(&bctx, 0u);
            }
        }
        st = eig_run_backtr_f64(n, n, 0u, n, ub, n, vtb, n, bulge_blks, n_bulge,
                                bv, bt, sr_blks, n_sr, sr_v, sr_t, threads);
        if (st == BM_OK) {
            for (size_t r = 0u; r < n; r++) {
                for (size_t c = 0u; c < n; c++) {
                    vt[c * ldvt + r] = vtb[r * n + c];
                }
            }
        }
    }

    free(bulge_blks);
    free(bv);
    free(bt);
    free(sl_blks);
    free(sr_blks);
    free(sl_v);
    free(sl_t);
    free(sr_v);
    free(sr_t);
    free(sweep_off);
    free(vl_raw);
    free(taul_raw);
    free(vr_raw);
    free(taur_raw);
    free(ub);
    free(vtb);
    return st;
}

bm_status bm_cpu_eigen_dgesvd(bm_eigen_job job, uint32_t m, uint32_t n,
                              double *a, uint32_t lda, double *s, double *u,
                              uint32_t ldu, double *vt, uint32_t ldvt,
                              uint32_t threads)
{
    if ((job != BM_EIGEN_VALUES_ONLY && job != BM_EIGEN_VECTORS) || m == 0u ||
        n == 0u || a == NULL || s == NULL || lda < n) {
        return BM_ERR_ARG;
    }
    const uint32_t k = m < n ? m : n;
    if (job == BM_EIGEN_VECTORS &&
        (u == NULL || vt == NULL || ldu < k || ldvt < n)) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !eig_check_mat_overflow(m, n, lda, sizeof(double)) ||
        (job == BM_EIGEN_VECTORS &&
         (!eig_check_mat_overflow(m, k, ldu, sizeof(double)) ||
          !eig_check_mat_overflow(k, n, ldvt, sizeof(double))))) {
        return BM_ERR_RANGE;
    }

    double anrm = 0.0;
    for (size_t r = 0u; r < m; r++) {
        const double *ar = a + r * (size_t)lda;
        for (size_t c = 0u; c < n; c++) {
            const double v = ar[c];
            if (!isfinite(v)) {
                return BM_ERR_NONFINITE;
            }
            const double av = fabs(v);
            if (av > anrm) {
                anrm = av;
            }
        }
    }

    if (anrm == 0.0) {
        memset(s, 0, (size_t)k * sizeof(double));
        if (job == BM_EIGEN_VECTORS) {
            for (size_t r = 0u; r < m; r++) {
                memset(u + r * (size_t)ldu, 0, (size_t)k * sizeof(double));
                if (r < k) {
                    u[r * (size_t)ldu + r] = 1.0;
                }
            }
            for (size_t r = 0u; r < k; r++) {
                memset(vt + r * (size_t)ldvt, 0, (size_t)n * sizeof(double));
                vt[r * (size_t)ldvt + r] = 1.0;
            }
        }
        return BM_OK;
    }

    int exp_a = 0;
    double scale = 1.0;
    if (anrm < 1e-60 || anrm > 1e60) {
        exp_a = ilogb(anrm);
        scale = ldexp(1.0, -exp_a);
    }

    if (m >= n) {
        const size_t ldw = pad_stride_f64(n);
        double *aw = (double *)eig_alloc((size_t)m * ldw * sizeof(double));
        if (aw == NULL) {
            return BM_ERR_MEMORY;
        }
        for (size_t r = 0u; r < m; r++) {
            const double *src = a + r * (size_t)lda;
            double *dst = aw + r * ldw;
            for (size_t c = 0u; c < n; c++) {
                dst[c] = src[c] * scale;
            }
        }
        bm_status st = eig_gesvd_tall_f64(job, m, n, aw, ldw, s, u, ldu, vt,
                                          ldvt, exp_a, threads);
        free(aw);
        return st;
    }

    // Wide matrix (m < n): transpose A -> AT (n x m), factor AT = UT * S * VTT,
    // then U = VTT^T (m x m) and VT = UT^T (m x n).
    const size_t ldw = pad_stride_f64(m);
    double *at = (double *)eig_alloc((size_t)n * ldw * sizeof(double));
    double *ut = (job == BM_EIGEN_VECTORS)
                     ? (double *)eig_alloc((size_t)n * (size_t)m * sizeof(double))
                     : NULL;
    double *vtt = (job == BM_EIGEN_VECTORS)
                      ? (double *)eig_alloc((size_t)m * (size_t)m * sizeof(double))
                      : NULL;
    if (at == NULL || (job == BM_EIGEN_VECTORS && (ut == NULL || vtt == NULL))) {
        free(at);
        free(ut);
        free(vtt);
        return BM_ERR_MEMORY;
    }
    for (size_t r = 0u; r < m; r++) {
        const double *ar = a + r * (size_t)lda;
        for (size_t c = 0u; c < n; c++) {
            at[c * ldw + r] = ar[c] * scale;
        }
    }
    bm_status st = eig_gesvd_tall_f64(job, n, m, at, ldw, s, ut, m, vtt, m,
                                      exp_a, threads);
    if (st == BM_OK && job == BM_EIGEN_VECTORS) {
        for (size_t r = 0u; r < m; r++) {
            for (size_t c = 0u; c < m; c++) {
                u[c * (size_t)ldu + r] = vtt[r * (size_t)m + c];
            }
        }
        for (size_t r = 0u; r < n; r++) {
            for (size_t c = 0u; c < m; c++) {
                vt[c * (size_t)ldvt + r] = ut[r * (size_t)m + c];
            }
        }
    }
    free(at);
    free(ut);
    free(vtt);
    return st;
}

// Core tall-or-square (m >= n) exact FP32 GESVD.
static bm_status eig_gesvd_tall_f32(bm_eigen_job job, size_t m, size_t n,
                                    float *aw, size_t ldw, float *s, float *u,
                                    size_t ldu, float *vt, size_t ldvt,
                                    int exp_a, uint32_t threads)
{
    if (n <= 64u && m <= 128u) {
        double *ad = (double *)eig_alloc(m * n * sizeof(double));
        double *sd = (double *)eig_alloc(n * sizeof(double));
        double *ud = (job == BM_EIGEN_VECTORS)
                         ? (double *)eig_alloc(m * n * sizeof(double))
                         : NULL;
        double *vtd = (job == BM_EIGEN_VECTORS)
                          ? (double *)eig_alloc(n * n * sizeof(double))
                          : NULL;
        if (ad == NULL || sd == NULL ||
            (job == BM_EIGEN_VECTORS && (ud == NULL || vtd == NULL))) {
            free(ad);
            free(sd);
            free(ud);
            free(vtd);
            return BM_ERR_MEMORY;
        }
        for (size_t r = 0u; r < m; r++) {
            for (size_t c = 0u; c < n; c++) {
                ad[r * n + c] = (double)aw[r * ldw + c];
            }
        }
        bm_status st = eig_gesvd_small_f64(job, m, n, ad, n, sd, ud, n, vtd, n,
                                           exp_a);
        if (st == BM_OK) {
            for (size_t i = 0u; i < n; i++) {
                s[i] = (float)sd[i];
            }
            if (job == BM_EIGEN_VECTORS) {
                for (size_t r = 0u; r < m; r++) {
                    for (size_t c = 0u; c < n; c++) {
                        u[r * ldu + c] = (float)ud[r * n + c];
                    }
                }
                for (size_t r = 0u; r < n; r++) {
                    for (size_t c = 0u; c < n; c++) {
                        vt[r * ldvt + c] = (float)vtd[r * n + c];
                    }
                }
            }
        }
        free(ad);
        free(sd);
        free(ud);
        free(vtd);
        return st;
    }

    if (m >= (n * 8u) / 5u && n >= 1u) {
        float *tau = (float *)eig_alloc(n * sizeof(float));
        float *r_mat = (float *)eig_calloc(n * n, sizeof(float));
        float *ur = (job == BM_EIGEN_VECTORS)
                        ? (float *)eig_alloc(n * n * sizeof(float))
                        : NULL;
        if (tau == NULL || r_mat == NULL ||
            (job == BM_EIGEN_VECTORS && ur == NULL)) {
            free(tau);
            free(r_mat);
            free(ur);
            return BM_ERR_MEMORY;
        }
        bm_status st = bm_cpu_qr_sgeqrf((uint32_t)m, (uint32_t)n, aw,
                                        (uint32_t)ldw, tau, threads);
        if (st == BM_OK) {
            for (size_t r = 0u; r < n; r++) {
                memcpy(r_mat + r * n + r, aw + r * ldw + r,
                       (n - r) * sizeof(float));
            }
            st = eig_gesvd_tall_f32(job, n, n, r_mat, n, s, ur, n, vt, ldvt,
                                    exp_a, threads);
        }
        if (st == BM_OK && job == BM_EIGEN_VECTORS) {
            for (size_t r = 0u; r < n; r++) {
                memcpy(u + r * ldu, ur + r * n, n * sizeof(float));
            }
            for (size_t r = n; r < m; r++) {
                memset(u + r * ldu, 0, n * sizeof(float));
            }
            st = bm_cpu_qr_sormqr(BM_QR_NO_TRANS, (uint32_t)m, (uint32_t)n,
                                  (uint32_t)n, aw, (uint32_t)ldw, tau, u,
                                  (uint32_t)ldu, threads);
        }
        free(tau);
        free(r_mat);
        free(ur);
        return st;
    }

    if (n <= 64u) {
        double *ad = (double *)eig_alloc(m * n * sizeof(double));
        double *sd = (double *)eig_alloc(n * sizeof(double));
        double *ud = (job == BM_EIGEN_VECTORS)
                         ? (double *)eig_alloc(m * n * sizeof(double))
                         : NULL;
        double *vtd = (job == BM_EIGEN_VECTORS)
                          ? (double *)eig_alloc(n * n * sizeof(double))
                          : NULL;
        if (ad == NULL || sd == NULL ||
            (job == BM_EIGEN_VECTORS && (ud == NULL || vtd == NULL))) {
            free(ad);
            free(sd);
            free(ud);
            free(vtd);
            return BM_ERR_MEMORY;
        }
        for (size_t r = 0u; r < m; r++) {
            for (size_t c = 0u; c < n; c++) {
                ad[r * n + c] = (double)aw[r * ldw + c];
            }
        }
        bm_status st = eig_gesvd_small_f64(job, m, n, ad, n, sd, ud, n, vtd, n,
                                           exp_a);
        if (st == BM_OK) {
            for (size_t i = 0u; i < n; i++) {
                s[i] = (float)sd[i];
            }
            if (job == BM_EIGEN_VECTORS) {
                for (size_t r = 0u; r < m; r++) {
                    for (size_t c = 0u; c < n; c++) {
                        u[r * ldu + c] = (float)ud[r * n + c];
                    }
                }
                for (size_t r = 0u; r < n; r++) {
                    for (size_t c = 0u; c < n; c++) {
                        vt[r * ldvt + c] = (float)vtd[r * n + c];
                    }
                }
            }
        }
        free(ad);
        free(sd);
        free(ud);
        free(vtd);
        return st;
    }

    // 2-Stage Bidiagonalization (FP32, m >= n > 64)
    const size_t nb = eig_choose_nb(n);
    const size_t stride = 3u * nb + 1u;
    float *bb = (float *)eig_calloc(n * stride, sizeof(float));
    const size_t max_steps = (n + nb - 1u) / nb;
    eig_stage1_blk *sl_blks =
        (eig_stage1_blk *)eig_alloc(max_steps * sizeof(eig_stage1_blk));
    eig_stage1_blk *sr_blks =
        (eig_stage1_blk *)eig_alloc(max_steps * sizeof(eig_stage1_blk));
    const size_t sl_v_cap = m * n + m * nb;
    const size_t sr_v_cap = n * n + n * nb;
    const size_t s_t_cap = max_steps * nb * nb;
    float *sl_v = (job == BM_EIGEN_VECTORS)
                      ? (float *)eig_alloc(sl_v_cap * sizeof(float))
                      : NULL;
    float *sl_t = (job == BM_EIGEN_VECTORS)
                      ? (float *)eig_alloc(s_t_cap * sizeof(float))
                      : NULL;
    float *sr_v = (job == BM_EIGEN_VECTORS)
                      ? (float *)eig_alloc(sr_v_cap * sizeof(float))
                      : NULL;
    float *sr_t = (job == BM_EIGEN_VECTORS)
                      ? (float *)eig_alloc(s_t_cap * sizeof(float))
                      : NULL;
    float *v_cur = (float *)eig_alloc(m * nb * sizeof(float));
    float *t_cur = (float *)eig_alloc(nb * nb * sizeof(float));
    float *rl_cur = (float *)eig_alloc(nb * nb * sizeof(float));
    float *w1 = (float *)eig_alloc(m * nb * sizeof(float));
    float *w2 = (float *)eig_alloc(m * nb * sizeof(float));
    if (bb == NULL || sl_blks == NULL || sr_blks == NULL ||
        (job == BM_EIGEN_VECTORS &&
         (sl_v == NULL || sl_t == NULL || sr_v == NULL || sr_t == NULL)) ||
        v_cur == NULL || t_cur == NULL || rl_cur == NULL || w1 == NULL ||
        w2 == NULL) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(v_cur);
        free(t_cur);
        free(rl_cur);
        free(w1);
        free(w2);
        return BM_ERR_MEMORY;
    }

    size_t n_sl = 0u, sl_v_off = 0u, sl_t_off = 0u;
    size_t n_sr = 0u, sr_v_off = 0u, sr_t_off = 0u;
    bm_status st = BM_OK;

    for (size_t k = 0u; k < n && st == BM_OK; k += nb) {
        const size_t jb = n - k < nb ? n - k : nb;
        const size_t rows = m - k;

        st = bm_cpu_eigen_qr_panel_f32(rows, jb, aw + k * ldw + k, ldw, rl_cur,
                                       jb, v_cur, jb, t_cur, jb);
        if (st != BM_OK) {
            break;
        }
        for (size_t r = 0u; r < jb; r++) {
            for (size_t c = r; c < jb; c++) {
                bb[(k + r) * stride + (c - r + nb)] = rl_cur[r * jb + c];
            }
        }
        if (job == BM_EIGEN_VECTORS) {
            sl_blks[n_sl].r0 = (uint32_t)k;
            sl_blks[n_sl].m_rows = (uint32_t)rows;
            sl_blks[n_sl].jb = (uint32_t)jb;
            sl_blks[n_sl].v_off = sl_v_off;
            sl_blks[n_sl].t_off = sl_t_off;
            memcpy(sl_v + sl_v_off, v_cur, rows * jb * sizeof(float));
            memcpy(sl_t + sl_t_off, t_cur, jb * jb * sizeof(float));
            sl_v_off += rows * jb;
            sl_t_off += jb * jb;
            n_sl++;
        }

        if (k + jb < n) {
            const size_t rem_c = n - (k + jb);
            float *tr_a = aw + k * ldw + (k + jb);
            st = bm_cpu_eigen_gemm_f32(1, 0, jb, rem_c, rows, v_cur, jb, tr_a,
                                       ldw, w1, rem_c, 0, threads);
            if (st == BM_OK) {
                st = bm_cpu_eigen_gemm_f32(1, 0, jb, rem_c, jb, t_cur, jb, w1,
                                           rem_c, w2, rem_c, 0, threads);
            }
            if (st == BM_OK) {
                st = bm_cpu_eigen_gemm_f32(0, 0, rows, rem_c, jb, v_cur, jb, w2,
                                           rem_c, tr_a, ldw, 2, threads);
            }
            if (st != BM_OK) {
                break;
            }

            const size_t jbr = jb < rem_c ? jb : rem_c;
            st = bm_cpu_eigen_lq_panel_f32(jb, rem_c, tr_a, ldw, rl_cur, jbr,
                                           v_cur, jbr, t_cur, jbr);
            if (st != BM_OK) {
                break;
            }
            for (size_t r = 0u; r < jb; r++) {
                const size_t clim = r + 1u < jbr ? r + 1u : jbr;
                for (size_t c = 0u; c < clim; c++) {
                    const size_t gr = k + r;
                    const size_t gc = k + jb + c;
                    bb[gr * stride + (gc - gr + nb)] = rl_cur[r * jbr + c];
                }
            }
            if (job == BM_EIGEN_VECTORS) {
                sr_blks[n_sr].r0 = (uint32_t)(k + jb);
                sr_blks[n_sr].m_rows = (uint32_t)rem_c;
                sr_blks[n_sr].jb = (uint32_t)jbr;
                sr_blks[n_sr].v_off = sr_v_off;
                sr_blks[n_sr].t_off = sr_t_off;
                memcpy(sr_v + sr_v_off, v_cur, rem_c * jbr * sizeof(float));
                memcpy(sr_t + sr_t_off, t_cur, jbr * jbr * sizeof(float));
                sr_v_off += rem_c * jbr;
                sr_t_off += jbr * jbr;
                n_sr++;
            }

            const size_t rem_r = m - (k + jb);
            if (rem_r > 0u) {
                float *a22 = aw + (k + jb) * ldw + (k + jb);
                st = bm_cpu_eigen_gemm_f32(0, 0, rem_r, jbr, rem_c, a22, ldw,
                                           v_cur, jbr, w1, jbr, 0, threads);
                if (st == BM_OK) {
                    st = bm_cpu_eigen_gemm_f32(0, 0, rem_r, jbr, jbr, w1, jbr,
                                               t_cur, jbr, w2, jbr, 0, threads);
                }
                if (st == BM_OK) {
                    st = bm_cpu_eigen_gemm_f32(0, 1, rem_r, rem_c, jbr, w2, jbr,
                                               v_cur, jbr, a22, ldw, 2,
                                               threads);
                }
            }
        }
    }

    free(v_cur);
    free(t_cur);
    free(rl_cur);
    free(w1);
    free(w2);
    if (st != BM_OK) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        return st;
    }

    size_t *sweep_off = (size_t *)eig_alloc((n + 1u) * sizeof(size_t));
    double *d = (double *)eig_alloc(n * sizeof(double));
    double *e = (double *)eig_alloc(n * sizeof(double));
    if (sweep_off == NULL || d == NULL || e == NULL) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(sweep_off);
        free(d);
        free(e);
        return BM_ERR_MEMORY;
    }
    const size_t total_refs = eig_bulge_prefix_sums(n, nb, sweep_off);
    float *vl_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                        ? (float *)eig_alloc(total_refs * nb * sizeof(float))
                        : NULL;
    float *taul_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                          ? (float *)eig_alloc(total_refs * sizeof(float))
                          : NULL;
    float *vr_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                        ? (float *)eig_alloc(total_refs * nb * sizeof(float))
                        : NULL;
    float *taur_raw = (job == BM_EIGEN_VECTORS && total_refs > 0u)
                          ? (float *)eig_alloc(total_refs * sizeof(float))
                          : NULL;
    if (job == BM_EIGEN_VECTORS && total_refs > 0u &&
        (vl_raw == NULL || taul_raw == NULL || vr_raw == NULL ||
         taur_raw == NULL)) {
        free(bb);
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(sweep_off);
        free(d);
        free(e);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        return BM_ERR_MEMORY;
    }

    st = bm_cpu_eigen_band2bidiag_f32((uint32_t)n, (uint32_t)nb, bb,
                                      (uint32_t)stride, d, e,
                                      job == BM_EIGEN_VECTORS, sweep_off,
                                      vl_raw, taul_raw, vr_raw, taur_raw,
                                      threads);
    free(bb);
    if (st != BM_OK) {
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(sweep_off);
        free(d);
        free(e);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        return st;
    }

    float *ub = (job == BM_EIGEN_VECTORS)
                    ? (float *)eig_alloc(n * n * sizeof(float))
                    : NULL;
    float *vtb = (job == BM_EIGEN_VECTORS)
                     ? (float *)eig_alloc(n * n * sizeof(float))
                     : NULL;
    if (job == BM_EIGEN_VECTORS && (ub == NULL || vtb == NULL)) {
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(sweep_off);
        free(d);
        free(e);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        free(ub);
        free(vtb);
        return BM_ERR_MEMORY;
    }

    st = eig_bdsdc_driver(n, d, e, NULL, NULL, ub, vtb, n, n,
                          job == BM_EIGEN_VECTORS, threads, NULL, NULL);
    free(e);
    if (st == BM_OK) {
        for (size_t i = 0u; i < n; i++) {
            s[i] = (float)(exp_a != 0 ? ldexp(d[i], exp_a) : d[i]);
        }
    }
    free(d);
    if (st != BM_OK || job == BM_EIGEN_VALUES_ONLY) {
        free(sl_blks);
        free(sr_blks);
        free(sl_v);
        free(sl_t);
        free(sr_v);
        free(sr_t);
        free(sweep_off);
        free(vl_raw);
        free(taul_raw);
        free(vr_raw);
        free(taur_raw);
        free(ub);
        free(vtb);
        return st;
    }

    const size_t g_blk = nb >= 32u ? 32u : nb;
    void *blks_v = NULL;
    size_t n_bulge = 0u, bv_tot = 0u, bt_tot = 0u;
    float *bv = NULL, *bt = NULL;
    st = bm_cpu_eigen_build_bulge_wy_f32((uint32_t)n, (uint32_t)nb,
                                         (uint32_t)g_blk, sweep_off, vl_raw,
                                         taul_raw, &blks_v, &n_bulge, &bv,
                                         &bv_tot, &bt, &bt_tot, threads);
    if (st == BM_OK) {
        st = eig_run_backtr_f32(m, n, 0u, n, ub, n, u, ldu,
                                (const eig_wy_blk *)blks_v, n_bulge, bv, bt,
                                sl_blks, n_sl, sl_v, sl_t, threads);
    }
    free(blks_v);
    free(bv);
    free(bt);
    blks_v = NULL;
    bv = NULL;
    bt = NULL;

    if (st == BM_OK) {
        for (size_t r = 0u; r < n; r++) {
            for (size_t c = 0u; c < n; c++) {
                ub[c * n + r] = vtb[r * n + c];
            }
        }
        st = bm_cpu_eigen_build_bulge_wy_f32((uint32_t)n, (uint32_t)nb,
                                             (uint32_t)g_blk, sweep_off, vr_raw,
                                             taur_raw, &blks_v, &n_bulge, &bv,
                                             &bv_tot, &bt, &bt_tot, threads);
        if (st == BM_OK) {
            st = eig_run_backtr_f32(n, n, 0u, n, ub, n, vtb, n,
                                    (const eig_wy_blk *)blks_v, n_bulge, bv, bt,
                                    sr_blks, n_sr, sr_v, sr_t, threads);
        }
        if (st == BM_OK) {
            for (size_t r = 0u; r < n; r++) {
                for (size_t c = 0u; c < n; c++) {
                    vt[c * ldvt + r] = vtb[r * n + c];
                }
            }
        }
    }

    free(blks_v);
    free(bv);
    free(bt);
    free(sl_blks);
    free(sr_blks);
    free(sl_v);
    free(sl_t);
    free(sr_v);
    free(sr_t);
    free(sweep_off);
    free(vl_raw);
    free(taul_raw);
    free(vr_raw);
    free(taur_raw);
    free(ub);
    free(vtb);
    return st;
}

bm_status bm_cpu_eigen_sgesvd(bm_eigen_job job, uint32_t m, uint32_t n,
                              float *a, uint32_t lda, float *s, float *u,
                              uint32_t ldu, float *vt, uint32_t ldvt,
                              uint32_t threads)
{
    if ((job != BM_EIGEN_VALUES_ONLY && job != BM_EIGEN_VECTORS) || m == 0u ||
        n == 0u || a == NULL || s == NULL || lda < n) {
        return BM_ERR_ARG;
    }
    const uint32_t k = m < n ? m : n;
    if (job == BM_EIGEN_VECTORS &&
        (u == NULL || vt == NULL || ldu < k || ldvt < n)) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !eig_check_mat_overflow(m, n, lda, sizeof(float)) ||
        (job == BM_EIGEN_VECTORS &&
         (!eig_check_mat_overflow(m, k, ldu, sizeof(float)) ||
          !eig_check_mat_overflow(k, n, ldvt, sizeof(float))))) {
        return BM_ERR_RANGE;
    }

    float anrm = 0.0f;
    for (size_t r = 0u; r < m; r++) {
        const float *ar = a + r * (size_t)lda;
        for (size_t c = 0u; c < n; c++) {
            const float v = ar[c];
            if (!isfinite(v)) {
                return BM_ERR_NONFINITE;
            }
            const float av = fabsf(v);
            if (av > anrm) {
                anrm = av;
            }
        }
    }

    if (anrm == 0.0f) {
        memset(s, 0, (size_t)k * sizeof(float));
        if (job == BM_EIGEN_VECTORS) {
            for (size_t r = 0u; r < m; r++) {
                memset(u + r * (size_t)ldu, 0, (size_t)k * sizeof(float));
                if (r < k) {
                    u[r * (size_t)ldu + r] = 1.0f;
                }
            }
            for (size_t r = 0u; r < k; r++) {
                memset(vt + r * (size_t)ldvt, 0, (size_t)n * sizeof(float));
                vt[r * (size_t)ldvt + r] = 1.0f;
            }
        }
        return BM_OK;
    }

    int exp_a = 0;
    float scale = 1.0f;
    if (anrm < 1e-4f || anrm > 1e4f) {
        exp_a = ilogbf(anrm);
        scale = ldexpf(1.0f, -exp_a);
    }

    if (m >= n) {
        const size_t ldw = pad_stride_f32(n);
        float *aw = (float *)eig_alloc((size_t)m * ldw * sizeof(float));
        if (aw == NULL) {
            return BM_ERR_MEMORY;
        }
        for (size_t r = 0u; r < m; r++) {
            const float *src = a + r * (size_t)lda;
            float *dst = aw + r * ldw;
            for (size_t c = 0u; c < n; c++) {
                dst[c] = src[c] * scale;
            }
        }
        bm_status st = eig_gesvd_tall_f32(job, m, n, aw, ldw, s, u, ldu, vt,
                                          ldvt, exp_a, threads);
        free(aw);
        return st;
    }

    const size_t ldw = pad_stride_f32(m);
    float *at = (float *)eig_alloc((size_t)n * ldw * sizeof(float));
    float *ut = (job == BM_EIGEN_VECTORS)
                    ? (float *)eig_alloc((size_t)n * (size_t)m * sizeof(float))
                    : NULL;
    float *vtt = (job == BM_EIGEN_VECTORS)
                     ? (float *)eig_alloc((size_t)m * (size_t)m * sizeof(float))
                     : NULL;
    if (at == NULL || (job == BM_EIGEN_VECTORS && (ut == NULL || vtt == NULL))) {
        free(at);
        free(ut);
        free(vtt);
        return BM_ERR_MEMORY;
    }
    for (size_t r = 0u; r < m; r++) {
        const float *ar = a + r * (size_t)lda;
        for (size_t c = 0u; c < n; c++) {
            at[c * ldw + r] = ar[c] * scale;
        }
    }
    bm_status st = eig_gesvd_tall_f32(job, n, m, at, ldw, s, ut, m, vtt, m,
                                      exp_a, threads);
    if (st == BM_OK && job == BM_EIGEN_VECTORS) {
        for (size_t r = 0u; r < m; r++) {
            for (size_t c = 0u; c < m; c++) {
                u[c * (size_t)ldu + r] = vtt[r * (size_t)m + c];
            }
        }
        for (size_t r = 0u; r < n; r++) {
            for (size_t c = 0u; c < m; c++) {
                vt[c * (size_t)ldvt + r] = ut[r * (size_t)m + c];
            }
        }
    }
    free(at);
    free(ut);
    free(vtt);
    return st;
}

// ---------------------------------------------------------------------------
// Deterministic Halko-Martinsson-Tropp Randomized SVD (RSVD, FP64 & FP32)
// ---------------------------------------------------------------------------

static inline uint64_t eig_splitmix64(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void eig_fill_omega_f64(double *omega, size_t n, size_t ell,
                               uint64_t seed)
{
    const double two_pi = 6.283185307179586476925286766559;
    const size_t total = n * ell;
    for (size_t i = 0u; i < total; i += 2u) {
        const uint64_t r0 = eig_splitmix64(seed + (uint64_t)i * 2u + 1u);
        const uint64_t r1 = eig_splitmix64(seed + (uint64_t)i * 2u + 2u);
        double u1 = ((double)(r0 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(r1 >> 11)) * (1.0 / 9007199254740992.0);
        double rad = sqrt(-2.0 * log(u1));
        double ang = two_pi * u2;
        omega[i] = rad * cos(ang);
        if (i + 1u < total) {
            omega[i + 1u] = rad * sin(ang);
        }
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_eigen_fill_omega_f32(float *omega, size_t n, size_t ell, uint64_t seed)
{
    const double two_pi = 6.283185307179586476925286766559;
    const size_t total = n * ell;
    for (size_t i = 0u; i < total; i += 2u) {
        const uint64_t r0 = eig_splitmix64(seed + (uint64_t)i * 2u + 1u);
        const uint64_t r1 = eig_splitmix64(seed + (uint64_t)i * 2u + 2u);
        double u1 = ((double)(r0 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(r1 >> 11)) * (1.0 / 9007199254740992.0);
        double rad = sqrt(-2.0 * log(u1));
        double ang = two_pi * u2;
        omega[i] = (float)(rad * cos(ang));
        if (i + 1u < total) {
            omega[i + 1u] = (float)(rad * sin(ang));
        }
    }
}

// Forms thin orthonormal Q (rows x cols) in place from Y (rows x cols, rows >= cols)
// via GEQRF + ORMQR on identity prefix.
static bm_status eig_thin_ortho_f64(size_t rows, size_t cols, double *y,
                                    double *tau, double *q_out,
                                    uint32_t threads)
{
    bm_status st = bm_cpu_qr_dgeqrf((uint32_t)rows, (uint32_t)cols, y,
                                    (uint32_t)cols, tau, threads);
    if (st != BM_OK) {
        return st;
    }
    memset(q_out, 0, rows * cols * sizeof(double));
    for (size_t i = 0u; i < cols; i++) {
        q_out[i * cols + i] = 1.0;
    }
    return bm_cpu_qr_dormqr(BM_QR_NO_TRANS, (uint32_t)rows, (uint32_t)cols,
                            (uint32_t)cols, y, (uint32_t)cols, tau, q_out,
                            (uint32_t)cols, threads);
}

static bm_status eig_thin_ortho_f32(size_t rows, size_t cols, float *y,
                                    float *tau, float *q_out, uint32_t threads)
{
    bm_status st = bm_cpu_qr_sgeqrf((uint32_t)rows, (uint32_t)cols, y,
                                    (uint32_t)cols, tau, threads);
    if (st != BM_OK) {
        return st;
    }
    memset(q_out, 0, rows * cols * sizeof(float));
    for (size_t i = 0u; i < cols; i++) {
        q_out[i * cols + i] = 1.0f;
    }
    return bm_cpu_qr_sormqr(BM_QR_NO_TRANS, (uint32_t)rows, (uint32_t)cols,
                            (uint32_t)cols, y, (uint32_t)cols, tau, q_out,
                            (uint32_t)cols, threads);
}

bm_status bm_cpu_eigen_drsvd(uint32_t m, uint32_t n, uint32_t rank,
                             uint32_t oversample, uint32_t power_iters,
                             uint64_t seed, const double *a, uint32_t lda,
                             double *u, uint32_t ldu, double *s, double *vt,
                             uint32_t ldvt, uint32_t threads)
{
    if (m == 0u || n == 0u || rank == 0u || a == NULL || u == NULL ||
        s == NULL || vt == NULL || lda < n || ldu < rank || ldvt < n) {
        return BM_ERR_ARG;
    }
    const uint32_t k_min = m < n ? m : n;
    if (rank > k_min) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !eig_check_mat_overflow(m, n, lda, sizeof(double)) ||
        !eig_check_mat_overflow(m, rank, ldu, sizeof(double)) ||
        !eig_check_mat_overflow(rank, n, ldvt, sizeof(double))) {
        return BM_ERR_RANGE;
    }

    const uint64_t ell64 = (uint64_t)rank + (uint64_t)oversample;
    const size_t ell = ell64 < (uint64_t)k_min ? (size_t)ell64 : (size_t)k_min;

    // Validate finiteness and check extreme scaling without modifying const A.
    double anrm = 0.0;
    for (size_t r = 0u; r < m; r++) {
        const double *ar = a + r * (size_t)lda;
        for (size_t c = 0u; c < n; c++) {
            const double v = ar[c];
            if (!isfinite(v)) {
                return BM_ERR_NONFINITE;
            }
            const double av = fabs(v);
            if (av > anrm) {
                anrm = av;
            }
        }
    }
    if (anrm == 0.0) {
        memset(s, 0, (size_t)rank * sizeof(double));
        for (size_t r = 0u; r < m; r++) {
            memset(u + r * (size_t)ldu, 0, (size_t)rank * sizeof(double));
            if (r < rank) {
                u[r * (size_t)ldu + r] = 1.0;
            }
        }
        for (size_t r = 0u; r < rank; r++) {
            memset(vt + r * (size_t)ldvt, 0, (size_t)n * sizeof(double));
            vt[r * (size_t)ldvt + r] = 1.0;
        }
        return BM_OK;
    }

    int exp_a = 0;
    double scale = 1.0;
    if (anrm < 1e-60 || anrm > 1e60) {
        exp_a = ilogb(anrm);
        scale = ldexp(1.0, -exp_a);
    }

    const size_t mn_max = m > n ? m : n;
    double *omega = (double *)eig_alloc((size_t)n * ell * sizeof(double));
    double *y = (double *)eig_alloc((size_t)m * ell * sizeof(double));
    double *q = (double *)eig_alloc((size_t)m * ell * sizeof(double));
    double *z = (double *)eig_alloc((size_t)n * ell * sizeof(double));
    double *z_orth = (double *)eig_alloc((size_t)n * ell * sizeof(double));
    double *tau = (double *)eig_alloc(ell * sizeof(double));
    double *bt_u = (double *)eig_alloc((size_t)n * ell * sizeof(double));
    double *bt_vt = (double *)eig_alloc(ell * ell * sizeof(double));
    double *bt_s = (double *)eig_alloc(ell * sizeof(double));
    double *u_small = (double *)eig_alloc(ell * (size_t)rank * sizeof(double));
    if (omega == NULL || y == NULL || q == NULL || z == NULL ||
        z_orth == NULL || tau == NULL || bt_u == NULL || bt_vt == NULL ||
        bt_s == NULL || u_small == NULL || mn_max == 0u) {
        free(omega);
        free(y);
        free(q);
        free(z);
        free(z_orth);
        free(tau);
        free(bt_u);
        free(bt_vt);
        free(bt_s);
        free(u_small);
        return BM_ERR_MEMORY;
    }

    // 1. Deterministic Gaussian Omega (n x ell), pre-scaled if A is extreme.
    eig_fill_omega_f64(omega, n, ell, seed);
    if (exp_a != 0) {
        eig_scal_f64(scale, omega, (size_t)n * ell);
    }

    // 2. Sketch Y = A * Omega (m x ell), then Q = thin QR(Y).
    bm_status st = eig_gemm_f64(0, 0, m, ell, n, a, lda, omega, ell, y, ell, 0,
                                threads);
    if (st == BM_OK) {
        st = eig_thin_ortho_f64(m, ell, y, tau, q, threads);
    }

    // 3. Stabilized subspace power iterations.
    for (uint32_t it = 0u; it < power_iters && st == BM_OK; it++) {
        if (exp_a != 0) {
            eig_scal_f64(scale, q, (size_t)m * ell);
        }
        st = eig_gemm_f64(1, 0, n, ell, m, a, lda, q, ell, z, ell, 0, threads);
        if (st == BM_OK) {
            st = eig_thin_ortho_f64(n, ell, z, tau, z_orth, threads);
        }
        if (st == BM_OK) {
            if (exp_a != 0) {
                eig_scal_f64(scale, z_orth, (size_t)n * ell);
            }
            st = eig_gemm_f64(0, 0, m, ell, n, a, lda, z_orth, ell, y, ell, 0,
                              threads);
        }
        if (st == BM_OK) {
            st = eig_thin_ortho_f64(m, ell, y, tau, q, threads);
        }
    }

    // 4. Project B^T = A^T * Q (n x ell), then exact SVD B^T = V * S * U_tilde^T.
    if (st == BM_OK) {
        if (exp_a != 0) {
            // Keep unscaled Q in y for final U = Q * U_tilde!
            memcpy(y, q, (size_t)m * ell * sizeof(double));
            eig_scal_f64(scale, q, (size_t)m * ell);
            st = eig_gemm_f64(1, 0, n, ell, m, a, lda, q, ell, z, ell, 0,
                              threads);
            memcpy(q, y, (size_t)m * ell * sizeof(double));
        } else {
            st = eig_gemm_f64(1, 0, n, ell, m, a, lda, q, ell, z, ell, 0,
                              threads);
        }
    }
    if (st == BM_OK) {
        st = bm_cpu_eigen_dgesvd(BM_EIGEN_VECTORS, n, (uint32_t)ell, z,
                                 (uint32_t)ell, bt_s, bt_u, (uint32_t)ell,
                                 bt_vt, (uint32_t)ell, threads);
    }

    // 5. Truncate to top rank:
    //    B^T = bt_u (n x ell) * diag(bt_s) * bt_vt (ell x ell)
    //    => B = bt_vt^T * diag(bt_s) * bt_u^T
    //    => U_tilde = bt_vt^T (ell x ell), so U[:, 0..r-1] = Q * (bt_vt[0..r-1, :])^T
    //       and VT[0..r-1, :] = (bt_u[:, 0..r-1])^T!
    if (st == BM_OK) {
        for (size_t i = 0u; i < rank; i++) {
            s[i] = exp_a != 0 ? ldexp(bt_s[i], exp_a) : bt_s[i];
        }
        for (size_t j = 0u; j < ell; j++) {
            for (size_t r = 0u; r < rank; r++) {
                u_small[j * (size_t)rank + r] = bt_vt[r * ell + j];
            }
        }
        st = eig_gemm_f64(0, 0, m, rank, ell, q, ell, u_small, rank, u, ldu, 0,
                          threads);
        if (st == BM_OK) {
            for (size_t c = 0u; c < n; c++) {
                const double *vr = bt_u + c * ell;
                for (size_t r = 0u; r < rank; r++) {
                    vt[r * (size_t)ldvt + c] = vr[r];
                }
            }
        }
    }

    free(omega);
    free(y);
    free(q);
    free(z);
    free(z_orth);
    free(tau);
    free(bt_u);
    free(bt_vt);
    free(bt_s);
    free(u_small);
    return st;
}

bm_status bm_cpu_eigen_srsvd(uint32_t m, uint32_t n, uint32_t rank,
                             uint32_t oversample, uint32_t power_iters,
                             uint64_t seed, const float *a, uint32_t lda,
                             float *u, uint32_t ldu, float *s, float *vt,
                             uint32_t ldvt, uint32_t threads)
{
    if (m == 0u || n == 0u || rank == 0u || a == NULL || u == NULL ||
        s == NULL || vt == NULL || lda < n || ldu < rank || ldvt < n) {
        return BM_ERR_ARG;
    }
    const uint32_t k_min = m < n ? m : n;
    if (rank > k_min) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS ||
        !eig_check_mat_overflow(m, n, lda, sizeof(float)) ||
        !eig_check_mat_overflow(m, rank, ldu, sizeof(float)) ||
        !eig_check_mat_overflow(rank, n, ldvt, sizeof(float))) {
        return BM_ERR_RANGE;
    }

    const uint64_t ell64 = (uint64_t)rank + (uint64_t)oversample;
    const size_t ell = ell64 < (uint64_t)k_min ? (size_t)ell64 : (size_t)k_min;

    float anrm = 0.0f;
    for (size_t r = 0u; r < m; r++) {
        const float *ar = a + r * (size_t)lda;
        for (size_t c = 0u; c < n; c++) {
            const float v = ar[c];
            if (!isfinite(v)) {
                return BM_ERR_NONFINITE;
            }
            const float av = fabsf(v);
            if (av > anrm) {
                anrm = av;
            }
        }
    }
    if (anrm == 0.0f) {
        memset(s, 0, (size_t)rank * sizeof(float));
        for (size_t r = 0u; r < m; r++) {
            memset(u + r * (size_t)ldu, 0, (size_t)rank * sizeof(float));
            if (r < rank) {
                u[r * (size_t)ldu + r] = 1.0f;
            }
        }
        for (size_t r = 0u; r < rank; r++) {
            memset(vt + r * (size_t)ldvt, 0, (size_t)n * sizeof(float));
            vt[r * (size_t)ldvt + r] = 1.0f;
        }
        return BM_OK;
    }

    int exp_a = 0;
    float scale = 1.0f;
    if (anrm < 1e-4f || anrm > 1e4f) {
        exp_a = ilogbf(anrm);
        scale = ldexpf(1.0f, -exp_a);
    }

    float *omega = (float *)eig_alloc((size_t)n * ell * sizeof(float));
    float *y = (float *)eig_alloc((size_t)m * ell * sizeof(float));
    float *q = (float *)eig_alloc((size_t)m * ell * sizeof(float));
    float *z = (float *)eig_alloc((size_t)n * ell * sizeof(float));
    float *z_orth = (float *)eig_alloc((size_t)n * ell * sizeof(float));
    float *tau = (float *)eig_alloc(ell * sizeof(float));
    float *bt_u = (float *)eig_alloc((size_t)n * ell * sizeof(float));
    float *bt_vt = (float *)eig_alloc(ell * ell * sizeof(float));
    float *bt_s = (float *)eig_alloc(ell * sizeof(float));
    float *u_small = (float *)eig_alloc(ell * (size_t)rank * sizeof(float));
    if (omega == NULL || y == NULL || q == NULL || z == NULL ||
        z_orth == NULL || tau == NULL || bt_u == NULL || bt_vt == NULL ||
        bt_s == NULL || u_small == NULL) {
        free(omega);
        free(y);
        free(q);
        free(z);
        free(z_orth);
        free(tau);
        free(bt_u);
        free(bt_vt);
        free(bt_s);
        free(u_small);
        return BM_ERR_MEMORY;
    }

    bm_cpu_eigen_fill_omega_f32(omega, n, ell, seed);
    if (exp_a != 0) {
        eig_scal_f32(scale, omega, (size_t)n * ell);
    }

    bm_status st = bm_cpu_eigen_gemm_f32(0, 0, m, ell, n, a, lda, omega, ell, y,
                                         ell, 0, threads);
    if (st == BM_OK) {
        st = eig_thin_ortho_f32(m, ell, y, tau, q, threads);
    }

    for (uint32_t it = 0u; it < power_iters && st == BM_OK; it++) {
        if (exp_a != 0) {
            eig_scal_f32(scale, q, (size_t)m * ell);
        }
        st = bm_cpu_eigen_gemm_f32(1, 0, n, ell, m, a, lda, q, ell, z, ell, 0,
                                   threads);
        if (st == BM_OK) {
            st = eig_thin_ortho_f32(n, ell, z, tau, z_orth, threads);
        }
        if (st == BM_OK) {
            if (exp_a != 0) {
                eig_scal_f32(scale, z_orth, (size_t)n * ell);
            }
            st = bm_cpu_eigen_gemm_f32(0, 0, m, ell, n, a, lda, z_orth, ell, y,
                                       ell, 0, threads);
        }
        if (st == BM_OK) {
            st = eig_thin_ortho_f32(m, ell, y, tau, q, threads);
        }
    }

    if (st == BM_OK) {
        if (exp_a != 0) {
            memcpy(y, q, (size_t)m * ell * sizeof(float));
            eig_scal_f32(scale, q, (size_t)m * ell);
            st = bm_cpu_eigen_gemm_f32(1, 0, n, ell, m, a, lda, q, ell, z, ell,
                                       0, threads);
            memcpy(q, y, (size_t)m * ell * sizeof(float));
        } else {
            st = bm_cpu_eigen_gemm_f32(1, 0, n, ell, m, a, lda, q, ell, z, ell,
                                       0, threads);
        }
    }
    if (st == BM_OK) {
        st = bm_cpu_eigen_sgesvd(BM_EIGEN_VECTORS, n, (uint32_t)ell, z,
                                 (uint32_t)ell, bt_s, bt_u, (uint32_t)ell,
                                 bt_vt, (uint32_t)ell, threads);
    }

    if (st == BM_OK) {
        for (size_t i = 0u; i < rank; i++) {
            s[i] = exp_a != 0 ? ldexpf(bt_s[i], exp_a) : bt_s[i];
        }
        for (size_t j = 0u; j < ell; j++) {
            for (size_t r = 0u; r < rank; r++) {
                u_small[j * (size_t)rank + r] = bt_vt[r * ell + j];
            }
        }
        st = bm_cpu_eigen_gemm_f32(0, 0, m, rank, ell, q, ell, u_small, rank, u,
                                   ldu, 0, threads);
        if (st == BM_OK) {
            for (size_t c = 0u; c < n; c++) {
                const float *vr = bt_u + c * ell;
                for (size_t r = 0u; r < rank; r++) {
                    vt[r * (size_t)ldvt + c] = vr[r];
                }
            }
        }
    }

    free(omega);
    free(y);
    free(q);
    free(z);
    free(z_orth);
    free(tau);
    free(bt_u);
    free(bt_vt);
    free(bt_s);
    free(u_small);
    return st;
}
