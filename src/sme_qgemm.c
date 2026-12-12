// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/qgemm.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define QGEMM_TILE 16u
#define QGEMM_SQUARE 32u
#define QGEMM_KCMAX 4096u
#define QGEMM_PANEL_HALFS 2097152u
#define QGEMM_A_PASS_HALFS 33554432u
#define QGEMM_C_ACC_MAX_FLOATS 16777216u
#define QGEMM_C_ACC_PART_FLOATS 1048576u
#define QGEMM_PACK_AHEAD_HALFS 128u
#define QGEMM_MAX_HELPERS 8u
#define QGEMM_MAX_DYN_BLOCKS 256u
#define QGEMM_MAX_DYN_STRIPS 64u
#define QGEMM_RAMP0_COLS 128u

typedef struct {
    _Alignas(128) _Atomic size_t v;
} padded_atomic_size;

static inline float16_t u16_to_f16(uint16_t bits)
{
    float16_t v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static inline uint16_t f16_to_u16(float16_t v)
{
    uint16_t bits;
    memcpy(&bits, &v, sizeof bits);
    return bits;
}

static inline uint8_t load_zp(const uint8_t *zeros, size_t row, size_t grp,
                              size_t ng)
{
    if (zeros == NULL) {
        return 0u;
    }
    const size_t idx = row * ng + grp;
    const uint8_t byte = zeros[idx >> 1];
    return (idx & 1u) != 0 ? (uint8_t)((byte >> 4) & 0x0Fu)
                           : (uint8_t)(byte & 0x0Fu);
}

static void *alloc_aligned64(size_t bytes)
{
    void *ptr = NULL;
    size_t sz = bytes > 0 ? bytes : 64u;
    if (posix_memalign(&ptr, 64u, sz) != 0) {
        return NULL;
    }
    return ptr;
}

static int mul_overflow_size(size_t a, size_t b, size_t *out)
{
    if (a != 0 && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

int bm_qgemm_group_size_valid(uint32_t group_size)
{
    return group_size == 32u || group_size == 64u || group_size == 128u;
}

size_t bm_qgemm_w_bytes(size_t n, size_t k)
{
    if ((k & 1u) != 0) {
        return 0;
    }
    size_t out = 0;
    if (mul_overflow_size(n, k / 2u, &out)) {
        return 0;
    }
    return out;
}

size_t bm_qgemm_scales_count(size_t n, size_t k, uint32_t group_size)
{
    if (!bm_qgemm_group_size_valid(group_size) || (k % group_size) != 0) {
        return 0;
    }
    size_t out = 0;
    if (mul_overflow_size(n, k / group_size, &out)) {
        return 0;
    }
    return out;
}

size_t bm_qgemm_zeros_bytes(size_t n, size_t k, uint32_t group_size)
{
    size_t sc = bm_qgemm_scales_count(n, k, group_size);
    if (sc == 0) {
        return 0;
    }
    return (sc / 2u) + (sc & 1u);
}

bm_status bm_qgemm_quantize_w4a16(uint32_t n, uint32_t k, uint32_t group_size,
                                  const float *w_f32, uint8_t *w_u4,
                                  uint16_t *scales_f16, uint8_t *zeros_u4)
{
    if (!bm_qgemm_group_size_valid(group_size) || (k % group_size) != 0) {
        return BM_ERR_ARG;
    }
    if (n == 0 || k == 0) {
        return BM_OK;
    }
    if (w_f32 == NULL || w_u4 == NULL || scales_f16 == NULL) {
        return BM_ERR_ARG;
    }
    const size_t ng = (size_t)k / group_size;
    size_t sc_count = 0;
    if (mul_overflow_size((size_t)n, ng, &sc_count)) {
        return BM_ERR_RANGE;
    }
    if (zeros_u4 != NULL) {
        memset(zeros_u4, 0, (sc_count / 2u) + (sc_count & 1u));
    }
    for (size_t r = 0; r < (size_t)n; r++) {
        const float *wrow = w_f32 + r * k;
        uint8_t *qrow = w_u4 + r * (k / 2u);
        uint16_t *srow = scales_f16 + r * ng;
        for (size_t g = 0; g < ng; g++) {
            const size_t k0 = g * group_size;
            float min_v = wrow[k0];
            float max_v = wrow[k0];
            for (uint32_t j = 1; j < group_size; j++) {
                float v = wrow[k0 + j];
                if (v < min_v) {
                    min_v = v;
                }
                if (v > max_v) {
                    max_v = v;
                }
            }
            float scale_f = 0.0f;
            int zp = 0;
            if (zeros_u4 != NULL) {
                if (min_v >= 0.0f) {
                    scale_f = max_v / 15.0f;
                    zp = 0;
                } else if (max_v <= 0.0f) {
                    scale_f = (-min_v) / 15.0f;
                    zp = 15;
                } else {
                    scale_f = (max_v - min_v) / 15.0f;
                    if (scale_f > 0.0f) {
                        long zl = lrintf(-min_v / scale_f);
                        if (zl < 0) {
                            zl = 0;
                        } else if (zl > 15) {
                            zl = 15;
                        }
                        zp = (int)zl;
                    }
                }
                const size_t zidx = r * ng + g;
                if ((zidx & 1u) != 0) {
                    zeros_u4[zidx >> 1] |= (uint8_t)((zp & 0x0F) << 4);
                } else {
                    zeros_u4[zidx >> 1] |= (uint8_t)(zp & 0x0F);
                }
            } else {
                float hi = max_v > 0.0f ? max_v : 0.0f;
                scale_f = hi / 15.0f;
                zp = 0;
            }
            float16_t s16 = (float16_t)scale_f;
            float s_eff = (float)s16;
            srow[g] = f16_to_u16(s16);
            for (uint32_t j = 0; j < group_size; j += 2u) {
                int q0 = zp;
                int q1 = zp;
                if (s_eff > 0.0f) {
                    long l0 = lrintf(wrow[k0 + j] / s_eff) + zp;
                    long l1 = lrintf(wrow[k0 + j + 1u] / s_eff) + zp;
                    q0 = l0 < 0 ? 0 : (l0 > 15 ? 15 : (int)l0);
                    q1 = l1 < 0 ? 0 : (l1 > 15 ? 15 : (int)l1);
                }
                qrow[(k0 + j) >> 1] =
                    (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
    return BM_OK;
}

bm_status bm_qgemm_dequantize_w4a16(uint32_t n, uint32_t k, uint32_t group_size,
                                    const uint8_t *w_u4,
                                    const uint16_t *scales_f16,
                                    const uint8_t *zeros_u4, uint16_t *w_f16)
{
    if (!bm_qgemm_group_size_valid(group_size) || (k % group_size) != 0) {
        return BM_ERR_ARG;
    }
    if (n == 0 || k == 0) {
        return BM_OK;
    }
    if (w_u4 == NULL || scales_f16 == NULL || w_f16 == NULL) {
        return BM_ERR_ARG;
    }
    const size_t ng = (size_t)k / group_size;
    for (size_t r = 0; r < (size_t)n; r++) {
        const uint8_t *qrow = w_u4 + r * (k / 2u);
        const uint16_t *srow = scales_f16 + r * ng;
        uint16_t *orow = w_f16 + r * k;
        for (size_t g = 0; g < ng; g++) {
            const float16_t s16 = u16_to_f16(srow[g]);
            const int zp = (int)load_zp(zeros_u4, r, g, ng);
            const size_t k0 = g * group_size;
            for (uint32_t j = 0; j < group_size; j += 2u) {
                const uint8_t byte = qrow[(k0 + j) >> 1];
                const int q0 = (int)(byte & 0x0Fu);
                const int q1 = (int)((byte >> 4) & 0x0Fu);
                orow[k0 + j] = f16_to_u16(s16 * (float16_t)(q0 - zp));
                orow[k0 + j + 1u] = f16_to_u16(s16 * (float16_t)(q1 - zp));
            }
        }
    }
    return BM_OK;
}

static uint32_t perf_core_count(void)
{
    static _Atomic uint32_t cached;
    uint32_t cores = atomic_load_explicit(&cached, memory_order_relaxed);
    if (cores != 0) {
        return cores;
    }
    int raw = 0;
    size_t size = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &size, NULL, 0) != 0 ||
        raw < 1) {
        cores = 2u;
    } else {
        cores = raw < BM_SME_MAX_THREADS ? (uint32_t)raw : BM_SME_MAX_THREADS;
    }
    atomic_store_explicit(&cached, cores, memory_order_relaxed);
    return cores;
}

// ============================================================================
// Normal-mode NEON decode (M = 1..4, or fallback without SME2)
// ============================================================================

typedef struct neon_decode_job {
    size_t m, n, k, gs, ng;
    const float16_t *a;
    const uint8_t *w;
    const uint16_t *scales;
    const uint8_t *zeros;
    float16_t *c;
    uint32_t parts;
} neon_decode_job;

static void neon_gemv_m1_range(const neon_decode_job *job, size_t n0, size_t n1)
{
    const size_t k = job->k;
    const size_t gs = job->gs;
    const size_t ng = job->ng;
    const float16_t *a = job->a;
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t hi64 = vdupq_n_u8(0x64u);

    size_t row = n0;
    for (; row + 4u <= n1; row += 4u) {
        const uint8_t *w0 = job->w + (row + 0u) * (k / 2u);
        const uint8_t *w1 = job->w + (row + 1u) * (k / 2u);
        const uint8_t *w2 = job->w + (row + 2u) * (k / 2u);
        const uint8_t *w3 = job->w + (row + 3u) * (k / 2u);
        const uint16_t *s0p = job->scales + (row + 0u) * ng;
        const uint16_t *s1p = job->scales + (row + 1u) * ng;
        const uint16_t *s2p = job->scales + (row + 2u) * ng;
        const uint16_t *s3p = job->scales + (row + 3u) * ng;

        float32x4_t a0 = vdupq_n_f32(0.0f), a0b = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f), a1b = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a2b = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f), a3b = vdupq_n_f32(0.0f);

        for (size_t g = 0; g < ng; g++) {
            const float16x8_t sc0 = vdupq_n_f16(u16_to_f16(s0p[g]));
            const float16x8_t sc1 = vdupq_n_f16(u16_to_f16(s1p[g]));
            const float16x8_t sc2 = vdupq_n_f16(u16_to_f16(s2p[g]));
            const float16x8_t sc3 = vdupq_n_f16(u16_to_f16(s3p[g]));
            const float16x8_t bs0 = vdupq_n_f16(
                (float16_t)(-(1024 + (int)load_zp(job->zeros, row + 0u, g, ng))));
            const float16x8_t bs1 = vdupq_n_f16(
                (float16_t)(-(1024 + (int)load_zp(job->zeros, row + 1u, g, ng))));
            const float16x8_t bs2 = vdupq_n_f16(
                (float16_t)(-(1024 + (int)load_zp(job->zeros, row + 2u, g, ng))));
            const float16x8_t bs3 = vdupq_n_f16(
                (float16_t)(-(1024 + (int)load_zp(job->zeros, row + 3u, g, ng))));

            const size_t k0 = g * gs;
            const size_t k1 = k0 + gs;
            for (size_t p = k0; p < k1; p += 32u) {
                const float16x8x2_t al = vld2q_f16(a + p);
                const float16x8x2_t ah = vld2q_f16(a + p + 16u);
                const size_t bo = p >> 1;

#define NEON_M1_ROW(wp, sc, bs, c0, c1)                                        \
    do {                                                                       \
        const uint8x16_t raw = vld1q_u8((wp) + bo);                            \
        const uint8x16_t lo = vandq_u8(raw, mask0f);                           \
        const uint8x16_t hi = vshrq_n_u8(raw, 4);                              \
        const float16x8_t wl0 = vmulq_f16(                                     \
            vaddq_f16(vreinterpretq_f16_u8(vzip1q_u8(lo, hi64)), (bs)), (sc)); \
        const float16x8_t wl1 = vmulq_f16(                                     \
            vaddq_f16(vreinterpretq_f16_u8(vzip2q_u8(lo, hi64)), (bs)), (sc)); \
        const float16x8_t wh0 = vmulq_f16(                                     \
            vaddq_f16(vreinterpretq_f16_u8(vzip1q_u8(hi, hi64)), (bs)), (sc)); \
        const float16x8_t wh1 = vmulq_f16(                                     \
            vaddq_f16(vreinterpretq_f16_u8(vzip2q_u8(hi, hi64)), (bs)), (sc)); \
        (c0) = vfmlalq_low_f16((c0), al.val[0], wl0);                          \
        (c1) = vfmlalq_high_f16((c1), al.val[0], wl0);                         \
        (c0) = vfmlalq_low_f16((c0), al.val[1], wh0);                          \
        (c1) = vfmlalq_high_f16((c1), al.val[1], wh0);                         \
        (c0) = vfmlalq_low_f16((c0), ah.val[0], wl1);                          \
        (c1) = vfmlalq_high_f16((c1), ah.val[0], wl1);                         \
        (c0) = vfmlalq_low_f16((c0), ah.val[1], wh1);                          \
        (c1) = vfmlalq_high_f16((c1), ah.val[1], wh1);                         \
    } while (0)

                NEON_M1_ROW(w0, sc0, bs0, a0, a0b);
                NEON_M1_ROW(w1, sc1, bs1, a1, a1b);
                NEON_M1_ROW(w2, sc2, bs2, a2, a2b);
                NEON_M1_ROW(w3, sc3, bs3, a3, a3b);
#undef NEON_M1_ROW
            }
        }
        job->c[row + 0u] = (float16_t)vaddvq_f32(vaddq_f32(a0, a0b));
        job->c[row + 1u] = (float16_t)vaddvq_f32(vaddq_f32(a1, a1b));
        job->c[row + 2u] = (float16_t)vaddvq_f32(vaddq_f32(a2, a2b));
        job->c[row + 3u] = (float16_t)vaddvq_f32(vaddq_f32(a3, a3b));
    }

    for (; row < n1; row++) {
        const uint8_t *wp = job->w + row * (k / 2u);
        const uint16_t *sp = job->scales + row * ng;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        for (size_t g = 0; g < ng; g++) {
            const float16x8_t sc = vdupq_n_f16(u16_to_f16(sp[g]));
            const float16x8_t bs = vdupq_n_f16(
                (float16_t)(-(1024 + (int)load_zp(job->zeros, row, g, ng))));
            const size_t k0 = g * gs;
            const size_t k1 = k0 + gs;
            for (size_t p = k0; p < k1; p += 32u) {
                const float16x8x2_t al = vld2q_f16(a + p);
                const float16x8x2_t ah = vld2q_f16(a + p + 16u);
                const uint8x16_t raw = vld1q_u8(wp + (p >> 1));
                const uint8x16_t lo = vandq_u8(raw, mask0f);
                const uint8x16_t hi = vshrq_n_u8(raw, 4);
                const float16x8_t wl0 = vmulq_f16(
                    vaddq_f16(vreinterpretq_f16_u8(vzip1q_u8(lo, hi64)), bs),
                    sc);
                const float16x8_t wl1 = vmulq_f16(
                    vaddq_f16(vreinterpretq_f16_u8(vzip2q_u8(lo, hi64)), bs),
                    sc);
                const float16x8_t wh0 = vmulq_f16(
                    vaddq_f16(vreinterpretq_f16_u8(vzip1q_u8(hi, hi64)), bs),
                    sc);
                const float16x8_t wh1 = vmulq_f16(
                    vaddq_f16(vreinterpretq_f16_u8(vzip2q_u8(hi, hi64)), bs),
                    sc);
                acc0 = vfmlalq_low_f16(acc0, al.val[0], wl0);
                acc1 = vfmlalq_high_f16(acc1, al.val[0], wl0);
                acc0 = vfmlalq_low_f16(acc0, al.val[1], wh0);
                acc1 = vfmlalq_high_f16(acc1, al.val[1], wh0);
                acc0 = vfmlalq_low_f16(acc0, ah.val[0], wl1);
                acc1 = vfmlalq_high_f16(acc1, ah.val[0], wl1);
                acc0 = vfmlalq_low_f16(acc0, ah.val[1], wh1);
                acc1 = vfmlalq_high_f16(acc1, ah.val[1], wh1);
            }
        }
        job->c[row] = (float16_t)vaddvq_f32(vaddq_f32(acc0, acc1));
    }
}

static void neon_gemv_mbatch_range(const neon_decode_job *job, size_t n0,
                                   size_t n1)
{
    const size_t m = job->m;
    const size_t n = job->n;
    const size_t k = job->k;
    const size_t gs = job->gs;
    const size_t ng = job->ng;
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t hi64 = vdupq_n_u8(0x64u);

    for (size_t m0 = 0; m0 < m; m0 += 4u) {
        const size_t mb = m - m0 < 4u ? m - m0 : 4u;
        for (size_t row = n0; row < n1; row++) {
            const uint8_t *wp = job->w + row * (k / 2u);
            const uint16_t *sp = job->scales + row * ng;
            float32x4_t accA[4];
            float32x4_t accB[4];
            for (size_t b = 0; b < mb; b++) {
                accA[b] = vdupq_n_f32(0.0f);
                accB[b] = vdupq_n_f32(0.0f);
            }
            for (size_t g = 0; g < ng; g++) {
                const float16x8_t sc = vdupq_n_f16(u16_to_f16(sp[g]));
                const float16x8_t bs = vdupq_n_f16(
                    (float16_t)(-(1024 + (int)load_zp(job->zeros, row, g, ng))));
                const size_t k0 = g * gs;
                const size_t k1 = k0 + gs;
                for (size_t p = k0; p < k1; p += 32u) {
                    const uint8x16_t raw = vld1q_u8(wp + (p >> 1));
                    const uint8x16_t lo = vandq_u8(raw, mask0f);
                    const uint8x16_t hi = vshrq_n_u8(raw, 4);
                    const float16x8_t wl0 = vmulq_f16(
                        vaddq_f16(vreinterpretq_f16_u8(vzip1q_u8(lo, hi64)), bs),
                        sc);
                    const float16x8_t wl1 = vmulq_f16(
                        vaddq_f16(vreinterpretq_f16_u8(vzip2q_u8(lo, hi64)), bs),
                        sc);
                    const float16x8_t wh0 = vmulq_f16(
                        vaddq_f16(vreinterpretq_f16_u8(vzip1q_u8(hi, hi64)), bs),
                        sc);
                    const float16x8_t wh1 = vmulq_f16(
                        vaddq_f16(vreinterpretq_f16_u8(vzip2q_u8(hi, hi64)), bs),
                        sc);
                    for (size_t b = 0; b < mb; b++) {
                        const float16_t *am = job->a + (m0 + b) * k + p;
                        const float16x8x2_t al = vld2q_f16(am);
                        const float16x8x2_t ah = vld2q_f16(am + 16u);
                        accA[b] = vfmlalq_low_f16(accA[b], al.val[0], wl0);
                        accB[b] = vfmlalq_high_f16(accB[b], al.val[0], wl0);
                        accA[b] = vfmlalq_low_f16(accA[b], al.val[1], wh0);
                        accB[b] = vfmlalq_high_f16(accB[b], al.val[1], wh0);
                        accA[b] = vfmlalq_low_f16(accA[b], ah.val[0], wl1);
                        accB[b] = vfmlalq_high_f16(accB[b], ah.val[0], wl1);
                        accA[b] = vfmlalq_low_f16(accA[b], ah.val[1], wh1);
                        accB[b] = vfmlalq_high_f16(accB[b], ah.val[1], wh1);
                    }
                }
            }
            for (size_t b = 0; b < mb; b++) {
                job->c[(m0 + b) * n + row] =
                    (float16_t)vaddvq_f32(vaddq_f32(accA[b], accB[b]));
            }
        }
    }
}

static void neon_decode_part(void *ctx, uint32_t index)
{
    const neon_decode_job *job = ctx;
    const size_t n4 = (job->n + 3u) / 4u;
    const size_t n0 = ((size_t)index * n4 / job->parts) * 4u;
    const size_t n1_raw = ((size_t)(index + 1u) * n4 / job->parts) * 4u;
    const size_t n1 = n1_raw < job->n ? n1_raw : job->n;
    if (n0 >= n1) {
        return;
    }
    if (job->m == 1u) {
        neon_gemv_m1_range(job, n0, n1);
    } else {
        neon_gemv_mbatch_range(job, n0, n1);
    }
}

// ============================================================================
// NEON on-the-fly W4A16 -> SME2 FMOPA B-panel packer (32-col blocks)
// ============================================================================

static inline void neon_trn4x4_u32_32(uint32x4_t r0, uint32x4_t r1,
                                     uint32x4_t r2, uint32x4_t r3,
                                     uint16_t *out, size_t g)
{
    const uint32x4_t t0 = vtrn1q_u32(r0, r1);
    const uint32x4_t t1 = vtrn2q_u32(r0, r1);
    const uint32x4_t t2 = vtrn1q_u32(r2, r3);
    const uint32x4_t t3 = vtrn2q_u32(r2, r3);
    const uint32x4_t c0 = vreinterpretq_u32_u64(
        vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    const uint32x4_t c1 = vreinterpretq_u32_u64(
        vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    const uint32x4_t c2 = vreinterpretq_u32_u64(
        vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    const uint32x4_t c3 = vreinterpretq_u32_u64(
        vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    vst1q_u16(out + 0u * (2u * QGEMM_SQUARE) + 2u * g,
              vreinterpretq_u16_u32(c0));
    vst1q_u16(out + 1u * (2u * QGEMM_SQUARE) + 2u * g,
              vreinterpretq_u16_u32(c1));
    vst1q_u16(out + 2u * (2u * QGEMM_SQUARE) + 2u * g,
              vreinterpretq_u16_u32(c2));
    vst1q_u16(out + 3u * (2u * QGEMM_SQUARE) + 2u * g,
              vreinterpretq_u16_u32(c3));
}

// Dequantizes rows [jc, jc + nc) of W_q across k-slice [p0, p0 + kc) (where p0
// and kc are multiples of group_size >= 32) directly into SME2 32-column FMOPA
// panel layout: each 32-col block j0 occupies kc * 32 halfs, with k-pair q at
// offset q * 64 holding [w(col, 2q), w(col, 2q+1)] for col in 0..31.
static void pack_b_q4_neon(const uint8_t *w, const uint16_t *scales,
                           const uint8_t *zeros, size_t n, size_t k, size_t gs,
                           size_t ng, size_t jc, size_t nc, size_t p0,
                           size_t kc, uint16_t *out)
{
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t hi64 = vdupq_n_u8(0x64u);
    const size_t w_stride = k / 2u;

    for (size_t j = 0; j < nc; j += QGEMM_SQUARE) {
        const size_t col0 = jc + j;
        const size_t width = nc - j < QGEMM_SQUARE ? nc - j : QGEMM_SQUARE;
        uint16_t *blk_out = out + j * kc;

        for (size_t g_off = 0; g_off < kc; g_off += gs) {
            const size_t k_start = p0 + g_off;
            const size_t grp = k_start / gs;
            const size_t step_k = kc - g_off < gs ? kc - g_off : gs;

            size_t r4 = 0;
            for (; r4 + 4u <= width; r4 += 4u) {
                const size_t rr0 = col0 + r4;
                const float16x8_t sc0 =
                    vdupq_n_f16(u16_to_f16(scales[(rr0 + 0u) * ng + grp]));
                const float16x8_t sc1 =
                    vdupq_n_f16(u16_to_f16(scales[(rr0 + 1u) * ng + grp]));
                const float16x8_t sc2 =
                    vdupq_n_f16(u16_to_f16(scales[(rr0 + 2u) * ng + grp]));
                const float16x8_t sc3 =
                    vdupq_n_f16(u16_to_f16(scales[(rr0 + 3u) * ng + grp]));
                const float16x8_t bs0 = vdupq_n_f16((float16_t)(
                    -(1024 + (int)load_zp(zeros, rr0 + 0u, grp, ng))));
                const float16x8_t bs1 = vdupq_n_f16((float16_t)(
                    -(1024 + (int)load_zp(zeros, rr0 + 1u, grp, ng))));
                const float16x8_t bs2 = vdupq_n_f16((float16_t)(
                    -(1024 + (int)load_zp(zeros, rr0 + 2u, grp, ng))));
                const float16x8_t bs3 = vdupq_n_f16((float16_t)(
                    -(1024 + (int)load_zp(zeros, rr0 + 3u, grp, ng))));

                const uint8_t *w0 = w + (rr0 + 0u) * w_stride;
                const uint8_t *w1 = w + (rr0 + 1u) * w_stride;
                const uint8_t *w2 = w + (rr0 + 2u) * w_stride;
                const uint8_t *w3 = w + (rr0 + 3u) * w_stride;

                for (size_t dk = 0; dk < step_k; dk += 32u) {
                    const size_t bo = (k_start + dk) >> 1;
                    uint16_t *dst =
                        blk_out + ((g_off + dk) / 2u) * (2u * QGEMM_SQUARE);

#define UNPACK_ROW32(wp, sc, bs, p0v, p1v, p2v, p3v)                           \
    const uint8x16_t raw_##wp = vld1q_u8((wp) + bo);                           \
    const uint8x16_t lo_##wp = vandq_u8(raw_##wp, mask0f);                     \
    const uint8x16_t hi_##wp = vshrq_n_u8(raw_##wp, 4);                        \
    const float16x8_t fl0_##wp = vmulq_f16(                                    \
        vaddq_f16(vreinterpretq_f16_u8(vzip1q_u8(lo_##wp, hi64)), (bs)),       \
        (sc));                                                                 \
    const float16x8_t fh0_##wp = vmulq_f16(                                    \
        vaddq_f16(vreinterpretq_f16_u8(vzip1q_u8(hi_##wp, hi64)), (bs)),       \
        (sc));                                                                 \
    const float16x8_t fl1_##wp = vmulq_f16(                                    \
        vaddq_f16(vreinterpretq_f16_u8(vzip2q_u8(lo_##wp, hi64)), (bs)),       \
        (sc));                                                                 \
    const float16x8_t fh1_##wp = vmulq_f16(                                    \
        vaddq_f16(vreinterpretq_f16_u8(vzip2q_u8(hi_##wp, hi64)), (bs)),       \
        (sc));                                                                 \
    const uint32x4_t p0v =                                                     \
        vreinterpretq_u32_f16(vzip1q_f16(fl0_##wp, fh0_##wp));                 \
    const uint32x4_t p1v =                                                     \
        vreinterpretq_u32_f16(vzip2q_f16(fl0_##wp, fh0_##wp));                 \
    const uint32x4_t p2v =                                                     \
        vreinterpretq_u32_f16(vzip1q_f16(fl1_##wp, fh1_##wp));                 \
    const uint32x4_t p3v =                                                     \
        vreinterpretq_u32_f16(vzip2q_f16(fl1_##wp, fh1_##wp));

                    UNPACK_ROW32(w0, sc0, bs0, r0a, r0b, r0c, r0d);
                    UNPACK_ROW32(w1, sc1, bs1, r1a, r1b, r1c, r1d);
                    UNPACK_ROW32(w2, sc2, bs2, r2a, r2b, r2c, r2d);
                    UNPACK_ROW32(w3, sc3, bs3, r3a, r3b, r3c, r3d);
#undef UNPACK_ROW32

                    neon_trn4x4_u32_32(r0a, r1a, r2a, r3a, dst, r4);
                    neon_trn4x4_u32_32(r0b, r1b, r2b, r3b,
                                       dst + 4u * (2u * QGEMM_SQUARE), r4);
                    neon_trn4x4_u32_32(r0c, r1c, r2c, r3c,
                                       dst + 8u * (2u * QGEMM_SQUARE), r4);
                    neon_trn4x4_u32_32(r0d, r1d, r2d, r3d,
                                       dst + 12u * (2u * QGEMM_SQUARE), r4);
                }
            }

            // Partial tail columns (< 32) zero-padded to 32 columns.
            if (r4 < QGEMM_SQUARE) {
                for (size_t dk = 0; dk < step_k; dk += 2u) {
                    uint16_t *dst =
                        blk_out + ((g_off + dk) / 2u) * (2u * QGEMM_SQUARE);
                    for (size_t r = r4; r < width; r++) {
                        const size_t rr = col0 + r;
                        const float16_t s16 = u16_to_f16(scales[rr * ng + grp]);
                        const int zp = (int)load_zp(zeros, rr, grp, ng);
                        const uint8_t byte =
                            w[rr * w_stride + ((k_start + dk) >> 1)];
                        const int q0 = (int)(byte & 0x0Fu);
                        const int q1 = (int)((byte >> 4) & 0x0Fu);
                        dst[2u * r] = f16_to_u16(s16 * (float16_t)(q0 - zp));
                        dst[2u * r + 1u] =
                            f16_to_u16(s16 * (float16_t)(q1 - zp));
                    }
                    for (size_t r = width; r < QGEMM_SQUARE; r++) {
                        dst[2u * r] = 0u;
                        dst[2u * r + 1u] = 0u;
                    }
                }
            }
        }
    }
    (void)n;
}

// ============================================================================
// SME2 A-packing and widening FMOPA kernels (streaming mode only inside)
// ============================================================================

__arm_locally_streaming __arm_new("za")
static void pack_a_pairs(const uint16_t *a, size_t lda, uint32_t rows,
                         size_t p0, size_t kcp_even, uint32_t width,
                         uint16_t *out)
{
    const svbool_t all = svptrue_b32();
    for (uint32_t g = 0; g < width; g += QGEMM_TILE) {
        for (size_t q = 0; q < kcp_even; q += QGEMM_TILE) {
            const svbool_t cols = svwhilelt_b32_u64(q, kcp_even);
            for (uint32_t r = 0; r < QGEMM_TILE; r++) {
                const uint32_t row = g + r;
                if (row < rows) {
                    svld1_hor_za32(0, r, cols,
                                   a + (size_t)row * lda + p0 + 2u * q);
                } else {
                    svld1_hor_za32(0, r, svpfalse_b(), a);
                }
            }
            const size_t steps =
                kcp_even - q < QGEMM_TILE ? kcp_even - q : QGEMM_TILE;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za32(0, c, all,
                               out + (q + c) * (2u * width) + 2u * g);
            }
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void pack_a_32(const uint16_t *a, size_t lda, size_t p0, size_t kcp32,
                      uint16_t *out)
{
    const svbool_t all = svptrue_b32();
    const uint16_t *base = a + p0;
    for (size_t q = 0; q < kcp32; q += QGEMM_SQUARE) {
        const int pf = 2u * q + QGEMM_PACK_AHEAD_HALFS < 2u * kcp32;
        for (uint32_t r = 0; r < QGEMM_TILE; r++) {
            const uint16_t *row = base + (size_t)r * lda + 2u * q;
            if (pf) {
                __builtin_prefetch(row + QGEMM_PACK_AHEAD_HALFS);
            }
            svld1_hor_za32(0, r, all, row);
            svld1_hor_za32(1, r, all, row + 2u * QGEMM_TILE);
        }
        for (uint32_t r = 0; r < QGEMM_TILE; r++) {
            const uint16_t *row =
                base + (size_t)(r + QGEMM_TILE) * lda + 2u * q;
            if (pf) {
                __builtin_prefetch(row + QGEMM_PACK_AHEAD_HALFS);
            }
            svld1_hor_za32(2, r, all, row);
            svld1_hor_za32(3, r, all, row + 2u * QGEMM_TILE);
        }
        uint16_t *dst0 = out + q * (2u * QGEMM_SQUARE);
        for (uint32_t c = 0; c < QGEMM_TILE; c++) {
            svst1_ver_za32(0, c, all, dst0 + c * (2u * QGEMM_SQUARE));
            svst1_ver_za32(2, c, all,
                           dst0 + c * (2u * QGEMM_SQUARE) + 2u * QGEMM_TILE);
        }
        uint16_t *dst1 = out + (q + QGEMM_TILE) * (2u * QGEMM_SQUARE);
        for (uint32_t c = 0; c < QGEMM_TILE; c++) {
            svst1_ver_za32(1, c, all, dst1 + c * (2u * QGEMM_SQUARE));
            svst1_ver_za32(3, c, all,
                           dst1 + c * (2u * QGEMM_SQUARE) + 2u * QGEMM_TILE);
        }
    }
}

static inline void pack_a_block(const uint16_t *a, size_t lda, uint32_t rows,
                                size_t p0, size_t kc, uint16_t *out)
{
    if (rows == QGEMM_SQUARE) {
        const size_t kcp32 = (kc / 2u) & ~(size_t)(QGEMM_SQUARE - 1u);
        if (kcp32 > 0) {
            pack_a_32(a, lda, p0, kcp32, out);
        }
        const size_t done = 2u * kcp32;
        if (kc > done) {
            pack_a_pairs(a, lda, QGEMM_SQUARE, p0 + done, (kc - done) / 2u,
                         QGEMM_SQUARE, out + done * QGEMM_SQUARE);
        }
    } else {
        pack_a_pairs(a, lda, rows, p0, kc / 2u, QGEMM_SQUARE, out);
    }
}

#define QGEMM_SQUARE_STEP(zn0, zn1, zm0, zm1)                                  \
    do {                                                                       \
        svmopa_za32_f16_m(0, all16, all16, zn0, zm0);                          \
        svmopa_za32_f16_m(1, all16, all16, zn0, zm1);                          \
        svmopa_za32_f16_m(2, all16, all16, zn1, zm0);                          \
        svmopa_za32_f16_m(3, all16, all16, zn1, zm1);                          \
    } while (0)

#define QGEMM_SQUARE_PAIR(zn, zm)                                              \
    do {                                                                       \
        QGEMM_SQUARE_STEP(svreinterpret_f16_u16(svget4(zn, 0)),                \
                          svreinterpret_f16_u16(svget4(zn, 1)),                \
                          svreinterpret_f16_u16(svget4(zm, 0)),                \
                          svreinterpret_f16_u16(svget4(zm, 1)));               \
        QGEMM_SQUARE_STEP(svreinterpret_f16_u16(svget4(zn, 2)),                \
                          svreinterpret_f16_u16(svget4(zn, 3)),                \
                          svreinterpret_f16_u16(svget4(zm, 2)),                \
                          svreinterpret_f16_u16(svget4(zm, 3)));               \
    } while (0)

static inline __attribute__((always_inline)) void
square_block(const uint16_t *ap, const uint16_t *bp, float *c_f32,
             size_t ldc_f32, uint16_t *c_f16, size_t ldc_f16, uint32_t rows,
             size_t cols, size_t kcp, int load_acc, int store_f16)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svbool_t all32 = svptrue_b32();
    const svbool_t left = svwhilelt_b32_u64(0, cols);
    const svbool_t right = svwhilelt_b32_u64(QGEMM_TILE, cols);
    if (load_acc) {
        if (rows < QGEMM_SQUARE) {
            svzero_za();
        }
        const uint32_t top_rows = rows < QGEMM_TILE ? rows : QGEMM_TILE;
        const float *row = c_f32;
        for (uint32_t r = 0; r < top_rows; r++) {
            svld1_hor_za32(0, r, left, row);
            svld1_hor_za32(1, r, right, row + QGEMM_TILE);
            row += ldc_f32;
        }
        for (uint32_t r = 0; r + QGEMM_TILE < rows; r++) {
            svld1_hor_za32(2, r, left, row);
            svld1_hor_za32(3, r, right, row + QGEMM_TILE);
            row += ldc_f32;
        }
    } else {
        svzero_za();
    }
    const svcount_t full16 = svptrue_c16();
    size_t q = 0;
    if (kcp >= 4u) {
        svuint16x4_t zn0 = svld1_u16_x4(full16, ap);
        svuint16x4_t zm0 = svld1_u16_x4(full16, bp);
        for (; q + 6u <= kcp; q += 4u) {
            const svuint16x4_t zn1 =
                svld1_u16_x4(full16, ap + (q + 2u) * (2u * QGEMM_SQUARE));
            const svuint16x4_t zm1 =
                svld1_u16_x4(full16, bp + (q + 2u) * (2u * QGEMM_SQUARE));
            QGEMM_SQUARE_PAIR(zn0, zm0);
            zn0 = svld1_u16_x4(full16, ap + (q + 4u) * (2u * QGEMM_SQUARE));
            zm0 = svld1_u16_x4(full16, bp + (q + 4u) * (2u * QGEMM_SQUARE));
            QGEMM_SQUARE_PAIR(zn1, zm1);
        }
        QGEMM_SQUARE_PAIR(zn0, zm0);
        q += 2u;
    }
    for (; q < kcp; q++) {
        const svuint16x2_t zn =
            svld1_u16_x2(full16, ap + q * (2u * QGEMM_SQUARE));
        const svuint16x2_t zm =
            svld1_u16_x2(full16, bp + q * (2u * QGEMM_SQUARE));
        QGEMM_SQUARE_STEP(svreinterpret_f16_u16(svget2(zn, 0)),
                          svreinterpret_f16_u16(svget2(zn, 1)),
                          svreinterpret_f16_u16(svget2(zm, 0)),
                          svreinterpret_f16_u16(svget2(zm, 1)));
    }
    const uint32_t top_rows = rows < QGEMM_TILE ? rows : QGEMM_TILE;
    if (store_f16) {
        const svfloat32_t none = svundef_f32();
        uint16_t *row = c_f16;
        if (cols >= QGEMM_SQUARE && rows == QGEMM_SQUARE) {
            for (uint32_t r = 0; r < QGEMM_TILE; r += 4u) {
                const svfloat32x2_t z0 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 0, r + 0u),
                              svread_hor_za32_f32_m(none, all32, 1, r + 0u));
                const svfloat32x2_t z1 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 0, r + 1u),
                              svread_hor_za32_f32_m(none, all32, 1, r + 1u));
                const svfloat32x2_t z2 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 0, r + 2u),
                              svread_hor_za32_f32_m(none, all32, 1, r + 2u));
                const svfloat32x2_t z3 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 0, r + 3u),
                              svread_hor_za32_f32_m(none, all32, 1, r + 3u));
                svst1_u16(all16, row + 0u * ldc_f16,
                          svreinterpret_u16_f16(svcvt_f16_f32_x2(z0)));
                svst1_u16(all16, row + 1u * ldc_f16,
                          svreinterpret_u16_f16(svcvt_f16_f32_x2(z1)));
                svst1_u16(all16, row + 2u * ldc_f16,
                          svreinterpret_u16_f16(svcvt_f16_f32_x2(z2)));
                svst1_u16(all16, row + 3u * ldc_f16,
                          svreinterpret_u16_f16(svcvt_f16_f32_x2(z3)));
                row += 4u * ldc_f16;
            }
            for (uint32_t r = 0; r < QGEMM_TILE; r += 4u) {
                const svfloat32x2_t z0 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 2, r + 0u),
                              svread_hor_za32_f32_m(none, all32, 3, r + 0u));
                const svfloat32x2_t z1 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 2, r + 1u),
                              svread_hor_za32_f32_m(none, all32, 3, r + 1u));
                const svfloat32x2_t z2 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 2, r + 2u),
                              svread_hor_za32_f32_m(none, all32, 3, r + 2u));
                const svfloat32x2_t z3 =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 2, r + 3u),
                              svread_hor_za32_f32_m(none, all32, 3, r + 3u));
                svst1_u16(all16, row + 0u * ldc_f16,
                          svreinterpret_u16_f16(svcvt_f16_f32_x2(z0)));
                svst1_u16(all16, row + 1u * ldc_f16,
                          svreinterpret_u16_f16(svcvt_f16_f32_x2(z1)));
                svst1_u16(all16, row + 2u * ldc_f16,
                          svreinterpret_u16_f16(svcvt_f16_f32_x2(z2)));
                svst1_u16(all16, row + 3u * ldc_f16,
                          svreinterpret_u16_f16(svcvt_f16_f32_x2(z3)));
                row += 4u * ldc_f16;
            }
        } else {
            const svbool_t cols16 = svwhilelt_b16_u64(0, cols);
            for (uint32_t r = 0; r < top_rows; r++) {
                const svfloat32x2_t z =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 0, r),
                              svread_hor_za32_f32_m(none, all32, 1, r));
                svst1_u16(cols16, row,
                          svreinterpret_u16_f16(svcvt_f16_f32_x2(z)));
                row += ldc_f16;
            }
            for (uint32_t r = 0; r + QGEMM_TILE < rows; r++) {
                const svfloat32x2_t z =
                    svcreate2(svread_hor_za32_f32_m(none, all32, 2, r),
                              svread_hor_za32_f32_m(none, all32, 3, r));
                svst1_u16(cols16, row,
                          svreinterpret_u16_f16(svcvt_f16_f32_x2(z)));
                row += ldc_f16;
            }
        }
    } else {
        float *row = c_f32;
        for (uint32_t r = 0; r < top_rows; r++) {
            svst1_hor_za32(0, r, left, row);
            svst1_hor_za32(1, r, right, row + QGEMM_TILE);
            row += ldc_f32;
        }
        for (uint32_t r = 0; r + QGEMM_TILE < rows; r++) {
            svst1_hor_za32(2, r, left, row);
            svst1_hor_za32(3, r, right, row + QGEMM_TILE);
            row += ldc_f32;
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void square_panel(const uint16_t *ap, const uint16_t *bp, float *c_f32,
                         size_t ldc_f32, uint16_t *c_f16, size_t ldc_f16,
                         uint32_t rows, size_t cols, size_t kc, int load_acc,
                         int store_f16)
{
    const size_t kcp = kc / 2u;
    for (size_t j = 0; j < cols; j += QGEMM_SQUARE) {
        square_block(ap, bp + j * kc, c_f32 != NULL ? c_f32 + j : NULL, ldc_f32,
                     c_f16 + j, ldc_f16, rows, cols - j, kcp, load_acc,
                     store_f16);
    }
}

// ============================================================================
// Lock-free 2-slot multi-helper SME2 prefill orchestration
// ============================================================================

typedef struct qgemm_sme_job {
    size_t m, n, k, gs, ng;
    const uint16_t *a;
    const uint8_t *w;
    const uint16_t *scales;
    const uint8_t *zeros;
    uint16_t *c;
    float *c_acc;
    float *c_acc_parts;
    size_t c_acc_part_floats;
    size_t c_acc_chunk_rows;
    size_t kc;
    size_t nc;
    size_t nc0;
    size_t strips;
    size_t panels;
    size_t blocks;
    size_t panel_halfs;
    uint16_t *shared_panel;
    uint16_t *a_pass_base;
    size_t a_pass_stride;
    uint16_t *local_packs;
    size_t local_pack_halfs;
    uint32_t engines;
    uint32_t helpers;
    uint32_t total_tasks;
    uint32_t at_once;
    int split_cols;
    int use_dyn;
    padded_atomic_size helper_done[QGEMM_MAX_HELPERS];
    padded_atomic_size engine_done[2];
    _Atomic uint8_t a_state[QGEMM_MAX_DYN_BLOCKS];
    _Atomic uint64_t strip_claim[QGEMM_MAX_DYN_STRIPS];
} qgemm_sme_job;

static inline void wait_ge_size(_Atomic size_t *addr, size_t want)
{
    while (atomic_load_explicit(addr, memory_order_acquire) < want) {
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
        __asm__ volatile("yield");
        continue;
#endif
#endif
        uint64_t val;
        __asm__ volatile("ldaxr %0, [%1]\n\t"
                         "cmp %0, %2\n\t"
                         "b.hs 1f\n\t"
                         "wfe\n\t"
                         "1:\n\t"
                         "clrex"
                         : "=&r"(val)
                         : "r"(addr), "r"((uint64_t)want)
                         : "cc", "memory");
    }
}

static inline int claim_lo(_Atomic uint64_t *range, size_t *blk)
{
    uint64_t cur = atomic_load_explicit(range, memory_order_relaxed);
    for (;;) {
        const uint32_t lo = (uint32_t)cur;
        const uint32_t hi = (uint32_t)(cur >> 32);
        if (lo >= hi) {
            return 0;
        }
        const uint64_t next = (uint64_t)(lo + 1u) | ((uint64_t)hi << 32);
        if (atomic_compare_exchange_weak_explicit(
                range, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            *blk = lo;
            return 1;
        }
    }
}

static inline int claim_hi(_Atomic uint64_t *range, size_t *blk)
{
    uint64_t cur = atomic_load_explicit(range, memory_order_relaxed);
    for (;;) {
        const uint32_t lo = (uint32_t)cur;
        const uint32_t hi = (uint32_t)(cur >> 32);
        if (lo >= hi) {
            return 0;
        }
        const uint64_t next = (uint64_t)lo | ((uint64_t)(hi - 1u) << 32);
        if (atomic_compare_exchange_weak_explicit(
                range, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            *blk = hi - 1u;
            return 1;
        }
    }
}

static inline int try_claim_a(_Atomic uint8_t *a_state, size_t b)
{
    uint8_t zero = 0;
    return atomic_load_explicit(&a_state[b], memory_order_relaxed) == 0 &&
           atomic_compare_exchange_strong_explicit(
               &a_state[b], &zero, 1, memory_order_relaxed,
               memory_order_relaxed);
}

static void panel_at(const qgemm_sme_job *job, size_t t, size_t *p0, size_t *kc,
                     size_t *jc, size_t *nc)
{
    const size_t pass = t / job->strips;
    const size_t strip = t - pass * job->strips;
    *p0 = pass * job->kc;
    *kc = job->k - *p0 < job->kc ? job->k - *p0 : job->kc;
    if (job->nc0 != 0) {
        if (strip == 0) {
            *jc = 0;
            *nc = job->nc0;
        } else {
            *jc = job->nc0 + (strip - 1u) * job->nc;
            *nc = job->n - *jc < job->nc ? job->n - *jc : job->nc;
        }
    } else {
        *jc = strip * job->nc;
        *nc = job->n - *jc < job->nc ? job->n - *jc : job->nc;
    }
}

static void helper_slice(size_t nc, uint32_t h, uint32_t total, size_t *lo_out,
                         size_t *hi_out)
{
    const size_t nblks = (nc + QGEMM_SQUARE - 1u) / QGEMM_SQUARE;
    size_t lo = ((size_t)h * nblks / total) * QGEMM_SQUARE;
    size_t hi = ((size_t)(h + 1u) * nblks / total) * QGEMM_SQUARE;
    if (lo > nc) {
        lo = nc;
    }
    if (hi > nc) {
        hi = nc;
    }
    *lo_out = lo;
    *hi_out = hi;
}

static void sme_rect_local(const qgemm_sme_job *job, uint32_t part, size_t r0,
                           size_t r1, size_t c0, size_t c1)
{
    if (r0 >= r1 || c0 >= c1) {
        return;
    }
    const size_t n = job->n, k = job->k;
    uint16_t *ap = job->local_packs + (size_t)part * job->local_pack_halfs;
    uint16_t *panel = ap + job->kc * QGEMM_SQUARE;

    if (k > job->kc && job->c_acc == NULL) {
        float *c_part = job->c_acc_parts + job->c_acc_part_floats * part;
        const size_t chunk = job->c_acc_chunk_rows;
        for (size_t jc = c0; jc < c1; jc += job->nc) {
            const size_t nc = c1 - jc < job->nc ? c1 - jc : job->nc;
            for (size_t rb = r0; rb < r1; rb += chunk) {
                const size_t rb_end = r1 - rb < chunk ? r1 : rb + chunk;
                for (size_t p0 = 0; p0 < k; p0 += job->kc) {
                    const size_t kc = k - p0 < job->kc ? k - p0 : job->kc;
                    pack_b_q4_neon(job->w, job->scales, job->zeros, n, k,
                                   job->gs, job->ng, jc, nc, p0, kc, panel);
                    for (size_t i0 = rb; i0 < rb_end; i0 += QGEMM_SQUARE) {
                        const uint32_t rows =
                            (uint32_t)(rb_end - i0 < QGEMM_SQUARE
                                           ? rb_end - i0
                                           : QGEMM_SQUARE);
                        pack_a_block(job->a + i0 * k, k, rows, p0, kc, ap);
                        square_panel(ap, panel, c_part + (i0 - rb) * nc, nc,
                                     job->c + i0 * n + jc, n, rows, nc, kc,
                                     p0 > 0, p0 + kc == k);
                    }
                }
            }
        }
        return;
    }

    uint16_t *apass = (!job->use_dyn && job->a_pass_base != NULL)
                          ? job->a_pass_base + job->a_pass_stride * part
                          : NULL;
    for (size_t p0 = 0; p0 < k; p0 += job->kc) {
        const size_t kc = k - p0 < job->kc ? k - p0 : job->kc;
        if (apass != NULL) {
            for (size_t i0 = r0; i0 < r1; i0 += QGEMM_SQUARE) {
                const uint32_t rows =
                    (uint32_t)(r1 - i0 < QGEMM_SQUARE ? r1 - i0 : QGEMM_SQUARE);
                pack_a_block(job->a + i0 * k, k, rows, p0, kc,
                             apass + (i0 - r0) * kc);
            }
        }
        for (size_t jc = c0; jc < c1; jc += job->nc) {
            const size_t nc = c1 - jc < job->nc ? c1 - jc : job->nc;
            pack_b_q4_neon(job->w, job->scales, job->zeros, n, k, job->gs,
                           job->ng, jc, nc, p0, kc, panel);
            for (size_t i0 = r0; i0 < r1; i0 += QGEMM_SQUARE) {
                const uint32_t rows =
                    (uint32_t)(r1 - i0 < QGEMM_SQUARE ? r1 - i0 : QGEMM_SQUARE);
                const uint16_t *ab =
                    apass != NULL ? apass + (i0 - r0) * kc : ap;
                if (apass == NULL) {
                    pack_a_block(job->a + i0 * k, k, rows, p0, kc, ap);
                }
                float *cf =
                    job->c_acc != NULL ? job->c_acc + i0 * n + jc : NULL;
                square_panel(ab, panel, cf, n, job->c + i0 * n + jc, n, rows,
                             nc, kc, p0 > 0, p0 + kc == k);
            }
        }
    }
}

static void sme_ring_helper(qgemm_sme_job *job, uint32_t h)
{
    for (size_t t = 0; t < job->panels; t++) {
        if (t >= 2u) {
            for (uint32_t e = 0; e < job->engines; e++) {
                wait_ge_size(&job->engine_done[e].v, t - 1u);
            }
        }
        size_t p0, kc, jc, nc;
        panel_at(job, t, &p0, &kc, &jc, &nc);
        size_t lo = 0, hi = 0;
        helper_slice(nc, h, job->helpers, &lo, &hi);
        if (lo < hi) {
            uint16_t *slot =
                job->shared_panel + (t & 1u) * job->panel_halfs + lo * kc;
            pack_b_q4_neon(job->w, job->scales, job->zeros, job->n, job->k,
                           job->gs, job->ng, jc + lo, hi - lo, p0, kc, slot);
        }
        atomic_store_explicit(&job->helper_done[h].v, t + 1u,
                              memory_order_release);
    }
}

static int helpers_ready_for(const qgemm_sme_job *job, size_t want)
{
    for (uint32_t h = 0; h < job->helpers; h++) {
        if (atomic_load_explicit(&job->helper_done[h].v, memory_order_acquire) <
            want) {
            return 0;
        }
    }
    return 1;
}

static void wait_helpers_for(qgemm_sme_job *job, size_t want)
{
    for (uint32_t h = 0; h < job->helpers; h++) {
        wait_ge_size(&job->helper_done[h].v, want);
    }
}

static void sme_ring_engine_dyn(qgemm_sme_job *job, uint32_t part)
{
    const size_t n = job->n, k = job->k;
    uint16_t *sapass = job->a_pass_base;

    // Overlap initial A packing with panel 0 B-dequantization.
    if (part == 0) {
        for (size_t b = 0; b < job->blocks && !helpers_ready_for(job, 1u);
             b++) {
            if (try_claim_a(job->a_state, b)) {
                const size_t i0 = b * QGEMM_SQUARE;
                const uint32_t rows = (uint32_t)(job->m - i0 < QGEMM_SQUARE
                                                     ? job->m - i0
                                                     : QGEMM_SQUARE);
                pack_a_block(job->a + i0 * k, k, rows, 0, k,
                             sapass + b * QGEMM_SQUARE * k);
                atomic_store_explicit(&job->a_state[b], 2u,
                                      memory_order_release);
            }
        }
    } else {
        for (size_t idx = job->blocks; idx > 0 && !helpers_ready_for(job, 1u);
             idx--) {
            const size_t b = idx - 1u;
            if (try_claim_a(job->a_state, b)) {
                const size_t i0 = b * QGEMM_SQUARE;
                const uint32_t rows = (uint32_t)(job->m - i0 < QGEMM_SQUARE
                                                     ? job->m - i0
                                                     : QGEMM_SQUARE);
                pack_a_block(job->a + i0 * k, k, rows, 0, k,
                             sapass + b * QGEMM_SQUARE * k);
                atomic_store_explicit(&job->a_state[b], 2u,
                                      memory_order_release);
            }
        }
    }

    for (size_t t = 0; t < job->panels; t++) {
        wait_helpers_for(job, t + 1u);
        size_t p0, kc, jc, nc;
        panel_at(job, t, &p0, &kc, &jc, &nc);
        const uint16_t *panel = job->shared_panel + (t & 1u) * job->panel_halfs;
        size_t b = 0;
        while (part == 0 ? claim_lo(&job->strip_claim[t], &b)
                         : claim_hi(&job->strip_claim[t], &b)) {
            const size_t i0 = b * QGEMM_SQUARE;
            const uint32_t rows = (uint32_t)(job->m - i0 < QGEMM_SQUARE
                                                 ? job->m - i0
                                                 : QGEMM_SQUARE);
            if (atomic_load_explicit(&job->a_state[b], memory_order_acquire) !=
                2u) {
                if (try_claim_a(job->a_state, b)) {
                    pack_a_block(job->a + i0 * k, k, rows, 0, kc,
                                 sapass + b * QGEMM_SQUARE * k);
                    atomic_store_explicit(&job->a_state[b], 2u,
                                          memory_order_release);
                } else {
                    while (atomic_load_explicit(&job->a_state[b],
                                                memory_order_acquire) != 2u) {
                        __asm__ volatile("yield");
                    }
                }
            }
            square_panel(sapass + b * QGEMM_SQUARE * k, panel, NULL, 0,
                         job->c + i0 * n + jc, n, rows, nc, kc, 0, 1);
        }
        atomic_store_explicit(&job->engine_done[part].v, t + 1u,
                              memory_order_release);
    }
}

static void sme_ring_engine_static(qgemm_sme_job *job, uint32_t part, size_t r0,
                                   size_t r1)
{
    const size_t n = job->n, k = job->k;
    uint16_t *ap = job->local_packs + (size_t)part * job->local_pack_halfs;
    uint16_t *apass = (!job->use_dyn && job->a_pass_base != NULL)
                          ? job->a_pass_base + job->a_pass_stride * part
                          : NULL;
    size_t packed_p0 = SIZE_MAX;
    for (size_t t = 0; t < job->panels; t++) {
        size_t p0, kc, jc, nc;
        panel_at(job, t, &p0, &kc, &jc, &nc);
        if (apass != NULL && packed_p0 != p0) {
            for (size_t i0 = r0; i0 < r1; i0 += QGEMM_SQUARE) {
                const uint32_t rows =
                    (uint32_t)(r1 - i0 < QGEMM_SQUARE ? r1 - i0 : QGEMM_SQUARE);
                pack_a_block(job->a + i0 * k, k, rows, p0, kc,
                             apass + (i0 - r0) * kc);
            }
            packed_p0 = p0;
        }
        wait_helpers_for(job, t + 1u);
        const uint16_t *panel = job->shared_panel + (t & 1u) * job->panel_halfs;
        for (size_t i0 = r0; i0 < r1; i0 += QGEMM_SQUARE) {
            const uint32_t rows =
                (uint32_t)(r1 - i0 < QGEMM_SQUARE ? r1 - i0 : QGEMM_SQUARE);
            const uint16_t *ab = apass != NULL ? apass + (i0 - r0) * kc : ap;
            if (apass == NULL) {
                pack_a_block(job->a + i0 * k, k, rows, p0, kc, ap);
            }
            float *cf = job->c_acc != NULL ? job->c_acc + i0 * n + jc : NULL;
            square_panel(ab, panel, cf, n, job->c + i0 * n + jc, n, rows, nc,
                         kc, p0 > 0, p0 + kc == k);
        }
        atomic_store_explicit(&job->engine_done[part].v, t + 1u,
                              memory_order_release);
    }
}

static void sme_ring_engine_cols(qgemm_sme_job *job, uint32_t part)
{
    // Both engines share the packed B ring buffer across panels, each taking
    // half the columns of each panel (or engine 0 even panels, engine 1 odd).
    const size_t n = job->n, k = job->k;
    uint16_t *ap = job->local_packs + (size_t)part * job->local_pack_halfs;
    size_t packed_p0 = SIZE_MAX;
    for (size_t t = 0; t < job->panels; t++) {
        size_t p0, kc, jc, nc;
        panel_at(job, t, &p0, &kc, &jc, &nc);
        if (packed_p0 != p0) {
            pack_a_block(job->a, k, (uint32_t)job->m, p0, kc, ap);
            packed_p0 = p0;
        }
        wait_helpers_for(job, t + 1u);
        const size_t strip = t % job->strips;
        if ((strip % job->engines) == part) {
            const uint16_t *panel =
                job->shared_panel + (t & 1u) * job->panel_halfs;
            float *cf = job->c_acc != NULL ? job->c_acc + jc : NULL;
            square_panel(ap, panel, cf, n, job->c + jc, n, (uint32_t)job->m, nc,
                         kc, p0 > 0, p0 + kc == k);
        }
        atomic_store_explicit(&job->engine_done[part].v, t + 1u,
                              memory_order_release);
    }
}

static void sme_worker(void *ctx, uint32_t index)
{
    qgemm_sme_job *job = ctx;
    const int ring_active =
        job->helpers > 0 && job->at_once == job->total_tasks;
    if (ring_active) {
        if (index >= job->engines) {
            sme_ring_helper(job, index - job->engines);
            return;
        }
        if (job->split_cols) {
            sme_ring_engine_cols(job, index);
            return;
        }
        if (job->use_dyn) {
            sme_ring_engine_dyn(job, index);
            return;
        }
        const size_t blks = job->blocks;
        const size_t r0 = ((size_t)index * blks / job->engines) * QGEMM_SQUARE;
        const size_t r1_raw =
            ((size_t)(index + 1u) * blks / job->engines) * QGEMM_SQUARE;
        const size_t r1 = r1_raw < job->m ? r1_raw : job->m;
        sme_ring_engine_static(job, index, r0, r1);
        return;
    }

    // Fallback or no-helper execution: helpers exit immediately, engines run
    // completely independent disjoint slices without any cross-thread waits.
    if (index >= job->engines) {
        return;
    }
    if (job->split_cols) {
        const size_t nblks = (job->n + QGEMM_SQUARE - 1u) / QGEMM_SQUARE;
        const size_t c0 = ((size_t)index * nblks / job->engines) * QGEMM_SQUARE;
        const size_t c1_raw =
            ((size_t)(index + 1u) * nblks / job->engines) * QGEMM_SQUARE;
        const size_t c1 = c1_raw < job->n ? c1_raw : job->n;
        sme_rect_local(job, index, 0, job->m, c0, c1);
    } else {
        const size_t blks = job->blocks;
        const size_t r0 = ((size_t)index * blks / job->engines) * QGEMM_SQUARE;
        const size_t r1_raw =
            ((size_t)(index + 1u) * blks / job->engines) * QGEMM_SQUARE;
        const size_t r1 = r1_raw < job->m ? r1_raw : job->m;
        sme_rect_local(job, index, r0, r1, 0, job->n);
    }
}

uint32_t bm_sme_qgemm_w4a16_default_threads(uint32_t m, uint32_t n, uint32_t k)
{
    const uint32_t cores = perf_core_count();
    if (m <= 4u) {
        uint32_t max_n = (n + 7u) / 8u;
        if (max_n < 1u) {
            max_n = 1u;
        }
        return cores < max_n ? cores : max_n;
    }
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    if (flops < 2.0e6) {
        return 1u;
    }
    if (m <= 64u && cores >= 10u && n >= 256u) {
        return 10u;
    }
    if (cores >= 6u && n >= 256u) {
        return 6u;
    }
    if (cores >= 4u && n >= 128u) {
        return 4u;
    }
    return cores >= 2u ? 2u : 1u;
}

bm_status bm_sme_qgemm_w4a16(uint32_t m, uint32_t n, uint32_t k,
                             uint32_t group_size, const uint16_t *a_f16,
                             const uint8_t *w_u4, const uint16_t *scales_f16,
                             const uint8_t *zeros_u4, uint16_t *c_f16,
                             uint32_t threads)
{
    if (!bm_qgemm_group_size_valid(group_size) || (k % group_size) != 0) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (m == 0 || n == 0) {
        return BM_OK;
    }
    size_t mn = 0, c_bytes = 0;
    if (mul_overflow_size((size_t)m, (size_t)n, &mn) ||
        mul_overflow_size(mn, sizeof(uint16_t), &c_bytes)) {
        return BM_ERR_RANGE;
    }
    if (k == 0) {
        if (c_f16 == NULL) {
            return BM_ERR_ARG;
        }
        memset(c_f16, 0, c_bytes);
        return BM_OK;
    }
    if (a_f16 == NULL || w_u4 == NULL || scales_f16 == NULL || c_f16 == NULL) {
        return BM_ERR_ARG;
    }
    size_t mk = 0, a_bytes = 0;
    if (mul_overflow_size((size_t)m, (size_t)k, &mk) ||
        mul_overflow_size(mk, sizeof(uint16_t), &a_bytes) ||
        bm_qgemm_w_bytes(n, k) == 0 ||
        bm_qgemm_scales_count(n, k, group_size) == 0) {
        return BM_ERR_RANGE;
    }

    const uint32_t eff_threads =
        threads == 0 ? bm_sme_qgemm_w4a16_default_threads(m, n, k) : threads;
    const size_t ng = (size_t)k / group_size;

    // Decode (m <= 4) or non-SME CPUs: normal-mode multi-threaded NEON.
    if (m <= 4u || !bm_sme_f16_present()) {
        uint32_t parts = eff_threads;
        const size_t max_parts = ((size_t)n + 3u) / 4u;
        if (parts > max_parts) {
            parts = (uint32_t)(max_parts > 0 ? max_parts : 1u);
        }
        if ((double)m * (double)n * (double)k < 65536.0) {
            parts = 1u;
        }
        neon_decode_job djob = {
            .m = m,
            .n = n,
            .k = k,
            .gs = group_size,
            .ng = ng,
            .a = (const float16_t *)a_f16,
            .w = w_u4,
            .scales = scales_f16,
            .zeros = zeros_u4,
            .c = (float16_t *)c_f16,
            .parts = parts,
        };
        if (parts <= 1u) {
            neon_decode_part(&djob, 0);
        } else {
            bm_sme_pool_run(neon_decode_part, &djob, parts);
        }
        return BM_OK;
    }

    // Prefill (m >= 5): SME2 widening FMOPA with parallel NEON B-dequant.
    qgemm_sme_job job = {0};
    job.m = m;
    job.n = n;
    job.k = k;
    job.gs = group_size;
    job.ng = ng;
    job.a = a_f16;
    job.w = w_u4;
    job.scales = scales_f16;
    job.zeros = zeros_u4;
    job.c = c_f16;
    job.blocks = ((size_t)m + QGEMM_SQUARE - 1u) / QGEMM_SQUARE;

    size_t kc = k < QGEMM_KCMAX ? (size_t)k : QGEMM_KCMAX;
    kc = (kc / group_size) * group_size;
    if (kc < group_size) {
        kc = group_size;
    }
    job.kc = kc;

    size_t nc = QGEMM_PANEL_HALFS / kc;
    nc = (nc / QGEMM_SQUARE) * QGEMM_SQUARE;
    if (nc < QGEMM_SQUARE) {
        nc = QGEMM_SQUARE;
    }
    if (nc > 512u) {
        nc = 512u;
    }
    if (nc > n) {
        nc = ((size_t)n + QGEMM_SQUARE - 1u) / QGEMM_SQUARE * QGEMM_SQUARE;
    }
    // For skinny m <= 32 split across 2 engines by columns, cap nc to 256 so
    // both engines always have multiple panels to pipeline.
    if (m <= QGEMM_SQUARE && n >= 256u && nc > 256u) {
        nc = 256u;
    }
    job.nc = nc;
    job.split_cols = (m <= QGEMM_SQUARE);

    const uint32_t engines =
        (eff_threads >= 2u &&
         ((!job.split_cols && job.blocks >= 2u) ||
          (job.split_cols && n > QGEMM_SQUARE)))
            ? 2u
            : 1u;
    job.engines = engines;

    const int huge_multipass = (k > kc) && (mn > QGEMM_C_ACC_MAX_FLOATS);
    uint32_t helpers = 0;
    if (!huge_multipass && eff_threads >= engines + 1u &&
        n >= 2u * QGEMM_SQUARE && 2.0 * (double)m * (double)n * (double)k >= 1.0e7) {
        helpers = eff_threads - engines;
        if (helpers > QGEMM_MAX_HELPERS) {
            helpers = QGEMM_MAX_HELPERS;
        }
        const size_t max_h = (nc + QGEMM_SQUARE - 1u) / QGEMM_SQUARE;
        if (helpers > max_h) {
            helpers = (uint32_t)max_h;
        }
    }
    job.helpers = helpers;
    job.total_tasks = engines + helpers;

    if (helpers > 0 && !job.split_cols && n >= 3u * QGEMM_RAMP0_COLS &&
        nc > QGEMM_RAMP0_COLS &&
        (n + nc - 1u) / nc >= 3u) {
        job.nc0 = QGEMM_RAMP0_COLS;
        job.strips = 1u + (n - job.nc0 + nc - 1u) / nc;
    } else {
        job.nc0 = 0;
        job.strips = (n + nc - 1u) / nc;
    }
    job.panels = (((size_t)k + kc - 1u) / kc) * job.strips;
    job.panel_halfs = kc * nc;

    const size_t max_part_blocks =
        (job.blocks + engines - 1u) / engines;
    const size_t a_pass_per_part = max_part_blocks * QGEMM_SQUARE * kc;
    const size_t a_pass_total = job.blocks * QGEMM_SQUARE * kc;

    if (!job.split_cols && helpers > 0 && engines == 2u && k <= kc &&
        job.blocks <= QGEMM_MAX_DYN_BLOCKS &&
        job.strips <= QGEMM_MAX_DYN_STRIPS &&
        a_pass_total <= QGEMM_A_PASS_HALFS) {
        job.use_dyn = 1;
        for (size_t b = 0; b < job.blocks; b++) {
            atomic_init(&job.a_state[b], 0);
        }
        for (size_t s = 0; s < job.strips; s++) {
            atomic_init(&job.strip_claim[s], (uint64_t)job.blocks << 32);
        }
    }

    job.local_pack_halfs = kc * QGEMM_SQUARE + job.panel_halfs;
    job.local_packs = alloc_aligned64(
        (size_t)engines * job.local_pack_halfs * sizeof(uint16_t));
    if (job.local_packs == NULL) {
        return BM_ERR_MEMORY;
    }

    if (helpers > 0) {
        job.shared_panel =
            alloc_aligned64(2u * job.panel_halfs * sizeof(uint16_t));
        if (job.shared_panel == NULL) {
            free(job.local_packs);
            return BM_ERR_MEMORY;
        }
    }

    if (!job.split_cols && !huge_multipass) {
        if (job.use_dyn) {
            job.a_pass_base =
                alloc_aligned64(a_pass_total * sizeof(uint16_t));
            if (job.a_pass_base == NULL) {
                job.use_dyn = 0;
            }
        } else if (job.strips >= 2u &&
                   (size_t)engines * a_pass_per_part <= QGEMM_A_PASS_HALFS) {
            job.a_pass_stride = a_pass_per_part;
            job.a_pass_base = alloc_aligned64((size_t)engines * a_pass_per_part *
                                              sizeof(uint16_t));
        }
    }

    if (k > kc) {
        if (!huge_multipass) {
            job.c_acc = alloc_aligned64(mn * sizeof(float));
            if (job.c_acc == NULL) {
                free(job.a_pass_base);
                free(job.shared_panel);
                free(job.local_packs);
                return BM_ERR_MEMORY;
            }
        } else {
            size_t chunk_rows = (QGEMM_C_ACC_PART_FLOATS / nc) &
                                ~(size_t)(QGEMM_SQUARE - 1u);
            if (chunk_rows < QGEMM_SQUARE) {
                chunk_rows = QGEMM_SQUARE;
            }
            job.c_acc_chunk_rows = chunk_rows;
            job.c_acc_part_floats = chunk_rows * nc;
            job.c_acc_parts = alloc_aligned64(
                (size_t)engines * job.c_acc_part_floats * sizeof(float));
            if (job.c_acc_parts == NULL) {
                free(job.a_pass_base);
                free(job.shared_panel);
                free(job.local_packs);
                return BM_ERR_MEMORY;
            }
        }
    }

    for (uint32_t h = 0; h < QGEMM_MAX_HELPERS; h++) {
        atomic_init(&job.helper_done[h].v, 0);
    }
    for (uint32_t e = 0; e < 2u; e++) {
        atomic_init(&job.engine_done[e].v, 0);
    }

    if (job.total_tasks <= 1u) {
        job.at_once = 1u;
        sme_worker(&job, 0);
    } else {
        bm_sme_pool_run_report(sme_worker, &job, job.total_tasks, &job.at_once);
    }

    free(job.c_acc_parts);
    free(job.c_acc);
    free(job.a_pass_base);
    free(job.shared_panel);
    free(job.local_packs);
    return BM_OK;
}
