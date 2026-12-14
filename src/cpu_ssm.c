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

#include <baremetal/sme.h>
#include <baremetal/ssm.h>

#include "sme_pool.h"

#define SSM_SME_TILE 16u
#define SSM_SME_SQ 32u
#define SSM_FACT_CS_LIMIT 20.0f
#define SSM_FACT_DA_LIMIT -16.0f
#define SSM_FACT_X_LIMIT 1.0e18f
#define SSM_CONV_C_TILE 256u
#define SSM_GROUP_CHUNK_STRIP 8u

// ============================================================================
// Helpers: P-Core Count, Alignment, Overflow, Aliasing, FP16, NEON Math
// ============================================================================

static uint32_t ssm_pcores(void)
{
    static _Atomic uint32_t cached;
    uint32_t c = atomic_load_explicit(&cached, memory_order_relaxed);
    if (c != 0u) {
        return c;
    }
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        c = 2u;
    } else {
        c = raw < BM_SME_MAX_THREADS ? (uint32_t)raw : BM_SME_MAX_THREADS;
    }
    atomic_store_explicit(&cached, c, memory_order_relaxed);
    return c;
}

static int mul_size_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline size_t ssm_elem_bytes(bm_ssm_dtype dt)
{
    return dt == BM_SSM_F16 ? sizeof(uint16_t) : sizeof(float);
}

static inline size_t align128(size_t n)
{
    return (n + 127u) & ~(size_t)127u;
}

static void *alloc128(size_t bytes)
{
    void *p = NULL;
    size_t sz = bytes > 0u ? align128(bytes) : 128u;
    if (posix_memalign(&p, 128u, sz) != 0) {
        return NULL;
    }
    return p;
}

static int ranges_overlap(const void *a, size_t ab, const void *b, size_t bb)
{
    if (a == NULL || b == NULL || ab == 0u || bb == 0u) {
        return 0;
    }
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    return a0 < b0 + bb && b0 < a0 + ab;
}

static inline float f16_to_f32(uint16_t bits)
{
    __fp16 h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static inline uint16_t f32_to_f16(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t bits = 0u;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

static inline float load1_f32(const void *p, size_t idx, bm_ssm_dtype dt)
{
    if (dt == BM_SSM_F32) {
        return ((const float *)p)[idx];
    }
    return f16_to_f32(((const uint16_t *)p)[idx]);
}

static inline void store1_f32(void *p, size_t idx, float v, bm_ssm_dtype dt)
{
    if (dt == BM_SSM_F32) {
        ((float *)p)[idx] = v;
    } else {
        ((uint16_t *)p)[idx] = f32_to_f16(v);
    }
}

static inline float32x4_t load4_f32(const void *p, size_t idx, bm_ssm_dtype dt)
{
    if (dt == BM_SSM_F32) {
        return vld1q_f32((const float *)p + idx);
    }
    return vcvt_f32_f16(vld1_f16((const float16_t *)p + idx));
}

static inline void store4_f32(void *p, size_t idx, float32x4_t v,
                              bm_ssm_dtype dt)
{
    if (dt == BM_SSM_F32) {
        vst1q_f32((float *)p + idx, v);
    } else {
        vst1_f16((float16_t *)p + idx, vcvt_f16_f32(v));
    }
}

static inline float32x4_t neon_expf4(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-104.0f);
    const float32x4_t hi = vdupq_n_f32(88.72283935546875f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);

    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);

    float32x4_t n = vrndnq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, n, ln2_hi), n, ln2_lo);

    const float32x4_t c1 = vdupq_n_f32(1.0f);
    const float32x4_t c2 = vdupq_n_f32(0.5f);
    const float32x4_t c3 = vdupq_n_f32(0.1666666716337204f);
    const float32x4_t c4 = vdupq_n_f32(0.0416666641831398f);
    const float32x4_t c5 = vdupq_n_f32(0.0083333672955632f);
    const float32x4_t c6 = vdupq_n_f32(0.0013889660825953f);

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t poly = vfmaq_f32(vfmaq_f32(c4, r, c5), r2, c6);
    poly = vfmaq_f32(vfmaq_f32(c2, r, c3), r2, poly);
    poly = vfmaq_f32(vfmaq_f32(c1, r, c1), r2, poly);

    int32x4_t ni = vcvtq_s32_f32(n);
    int32x4_t n1 = vshrq_n_s32(ni, 1);
    int32x4_t n2 = vsubq_s32(ni, n1);
    float32x4_t s1 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
    return vmulq_f32(vmulq_f32(poly, s1), s2);
}

static inline float32x4_t neon_siluf4(float32x4_t z)
{
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t e = neon_expf4(vnegq_f32(vabsq_f32(z)));
    float32x4_t denom = vaddq_f32(one, e);
    float32x4_t ypos = vdivq_f32(z, denom);
    float32x4_t yneg = vdivq_f32(vmulq_f32(z, e), denom);
    return vbslq_f32(vcgeq_f32(z, zero), ypos, yneg);
}

static inline float silu_scalar(float z)
{
    float e = expf(-fabsf(z));
    return z >= 0.0f ? (z / (1.0f + e)) : ((z * e) / (1.0f + e));
}

static inline float dt_proc_scalar(float dt_v, float bias_v, uint32_t flags,
                                   float dt_min, float dt_max)
{
    float v = dt_v + bias_v;
    if ((flags & BM_SSM_DT_SOFTPLUS) != 0u) {
        v = (v > 20.0f) ? v : log1pf(expf(v));
    }
    if (dt_max > dt_min) {
        if (v < dt_min) {
            v = dt_min;
        }
        if (v > dt_max) {
            v = dt_max;
        }
    }
    return v;
}

// ============================================================================
// Public Descriptor Validation
// ============================================================================

bm_status bm_ssm_ssd_desc_check(const bm_ssm_ssd_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_SSM_F32 && desc->dtype != BM_SSM_F16) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->seq_len == 0u || desc->nheads == 0u ||
        desc->headdim == 0u || desc->headdim > BM_SSM_MAX_HEADDIM ||
        desc->dstate == 0u || desc->dstate > BM_SSM_MAX_DSTATE ||
        desc->ngroups == 0u || (desc->nheads % desc->ngroups) != 0u ||
        desc->chunk_size > BM_SSM_MAX_CHUNK_SIZE) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~(uint32_t)BM_SSM_DT_SOFTPLUS) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->dt_min) || !isfinite(desc->dt_max) ||
        desc->dt_max < desc->dt_min) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)desc->batch * (uint64_t)desc->nheads > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    const size_t eb = ssm_elem_bytes(desc->dtype);
    size_t t = 0u;
    // x / y / z: [B, L, H, P] * eb
    if (mul_size_ovf(desc->batch, desc->seq_len, &t) ||
        mul_size_ovf(t, desc->nheads, &t) ||
        mul_size_ovf(t, desc->headdim, &t) || mul_size_ovf(t, eb, &t)) {
        return BM_ERR_RANGE;
    }
    // dt: [B, L, H] * 4
    if (mul_size_ovf(desc->batch, desc->seq_len, &t) ||
        mul_size_ovf(t, desc->nheads, &t) ||
        mul_size_ovf(t, sizeof(float), &t)) {
        return BM_ERR_RANGE;
    }
    // b / c: [B, L, G, N] * eb
    if (mul_size_ovf(desc->batch, desc->seq_len, &t) ||
        mul_size_ovf(t, desc->ngroups, &t) ||
        mul_size_ovf(t, desc->dstate, &t) || mul_size_ovf(t, eb, &t)) {
        return BM_ERR_RANGE;
    }
    // state_in / state_out: [B, H, P, N] * 4
    if (mul_size_ovf(desc->batch, desc->nheads, &t) ||
        mul_size_ovf(t, desc->headdim, &t) ||
        mul_size_ovf(t, desc->dstate, &t) ||
        mul_size_ovf(t, sizeof(float), &t)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_ssm_conv1d_desc_check(const bm_ssm_conv1d_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_SSM_F32 && desc->dtype != BM_SSM_F16) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->seq_len == 0u || desc->channels == 0u ||
        desc->d_conv < BM_SSM_MIN_DCONV || desc->d_conv > BM_SSM_MAX_DCONV) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~(uint32_t)BM_SSM_CONV_SILU) != 0u) {
        return BM_ERR_ARG;
    }
    const size_t eb = ssm_elem_bytes(desc->dtype);
    size_t t = 0u;
    if (mul_size_ovf(desc->batch, desc->seq_len, &t) ||
        mul_size_ovf(t, desc->channels, &t) || mul_size_ovf(t, eb, &t)) {
        return BM_ERR_RANGE;
    }
    if (mul_size_ovf(desc->channels, desc->d_conv, &t) ||
        mul_size_ovf(t, eb, &t)) {
        return BM_ERR_RANGE;
    }
    if (mul_size_ovf(desc->batch, desc->channels, &t) ||
        mul_size_ovf(t, desc->d_conv - 1u, &t) || mul_size_ovf(t, eb, &t)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status validate_ssd_ptrs(const bm_ssm_ssd_desc *desc, const void *x,
                                   const float *dt, const float *a,
                                   const void *b, const void *c, const float *d,
                                   const float *dt_bias, const void *z,
                                   const float *state_in, void *y,
                                   float *state_out, uint32_t threads)
{
    bm_status st = bm_ssm_ssd_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (x == NULL || dt == NULL || a == NULL || b == NULL || c == NULL ||
        y == NULL) {
        return BM_ERR_ARG;
    }
    const size_t eb = ssm_elem_bytes(desc->dtype);
    const size_t xy_bytes = (size_t)desc->batch * desc->seq_len * desc->nheads *
                            desc->headdim * eb;
    const size_t dt_bytes =
        (size_t)desc->batch * desc->seq_len * desc->nheads * sizeof(float);
    const size_t h_bytes = (size_t)desc->nheads * sizeof(float);
    const size_t bc_bytes = (size_t)desc->batch * desc->seq_len *
                            desc->ngroups * desc->dstate * eb;
    const size_t st_bytes = (size_t)desc->batch * desc->nheads * desc->headdim *
                            desc->dstate * sizeof(float);

    if (ranges_overlap(y, xy_bytes, x, xy_bytes) ||
        ranges_overlap(y, xy_bytes, dt, dt_bytes) ||
        ranges_overlap(y, xy_bytes, a, h_bytes) ||
        ranges_overlap(y, xy_bytes, b, bc_bytes) ||
        ranges_overlap(y, xy_bytes, c, bc_bytes) ||
        ranges_overlap(y, xy_bytes, d, h_bytes) ||
        ranges_overlap(y, xy_bytes, dt_bias, h_bytes) ||
        ranges_overlap(y, xy_bytes, z, xy_bytes) ||
        ranges_overlap(y, xy_bytes, state_in, st_bytes) ||
        ranges_overlap(y, xy_bytes, state_out, st_bytes)) {
        return BM_ERR_ARG;
    }
    if (state_out != NULL) {
        if (ranges_overlap(state_out, st_bytes, x, xy_bytes) ||
            ranges_overlap(state_out, st_bytes, dt, dt_bytes) ||
            ranges_overlap(state_out, st_bytes, a, h_bytes) ||
            ranges_overlap(state_out, st_bytes, b, bc_bytes) ||
            ranges_overlap(state_out, st_bytes, c, bc_bytes) ||
            ranges_overlap(state_out, st_bytes, d, h_bytes) ||
            ranges_overlap(state_out, st_bytes, dt_bias, h_bytes) ||
            ranges_overlap(state_out, st_bytes, z, xy_bytes)) {
            return BM_ERR_ARG;
        }
        if (state_in != NULL && state_out != state_in &&
            ranges_overlap(state_out, st_bytes, state_in, st_bytes)) {
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

static bm_status validate_conv1d_ptrs(const bm_ssm_conv1d_desc *desc,
                                      const void *x, const void *weight,
                                      const void *bias, const void *state_in,
                                      void *y, void *state_out,
                                      uint32_t threads)
{
    bm_status st = bm_ssm_conv1d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (x == NULL || weight == NULL || y == NULL) {
        return BM_ERR_ARG;
    }
    const size_t eb = ssm_elem_bytes(desc->dtype);
    const size_t xy_bytes =
        (size_t)desc->batch * desc->seq_len * desc->channels * eb;
    const size_t w_bytes = (size_t)desc->channels * desc->d_conv * eb;
    const size_t b_bytes = (size_t)desc->channels * eb;
    const size_t st_bytes =
        (size_t)desc->batch * desc->channels * (desc->d_conv - 1u) * eb;

    if (ranges_overlap(y, xy_bytes, x, xy_bytes) ||
        ranges_overlap(y, xy_bytes, weight, w_bytes) ||
        ranges_overlap(y, xy_bytes, bias, b_bytes) ||
        ranges_overlap(y, xy_bytes, state_in, st_bytes) ||
        ranges_overlap(y, xy_bytes, state_out, st_bytes)) {
        return BM_ERR_ARG;
    }
    if (state_out != NULL) {
        if (ranges_overlap(state_out, st_bytes, x, xy_bytes) ||
            ranges_overlap(state_out, st_bytes, weight, w_bytes) ||
            ranges_overlap(state_out, st_bytes, bias, b_bytes)) {
            return BM_ERR_ARG;
        }
        if (state_in != NULL && state_out != state_in &&
            ranges_overlap(state_out, st_bytes, state_in, st_bytes)) {
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

// ============================================================================
// Pure Zero-Call Streaming SME2 FMOPA Microkernels (0 SVE outside streaming)
// ============================================================================

#define SSM_SQ_STEP(a0, a1, b0, b1)                                            \
    do {                                                                       \
        svmopa_za32_f32_m(0, all, all, a0, b0);                                \
        svmopa_za32_f32_m(1, all, all, a0, b1);                                \
        svmopa_za32_f32_m(2, all, all, a1, b0);                                \
        svmopa_za32_f32_m(3, all, all, a1, b1);                                \
    } while (0)

static inline __attribute__((always_inline)) void
fmopa_32x32(const float *ap, const float *bp, float *C, uint32_t ldc,
            uint32_t K, int accum) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    if (accum) {
        for (uint32_t r = 0u; r < SSM_SME_TILE; r++) {
            svld1_hor_za32(0, r, all, C + (size_t)r * ldc);
            svld1_hor_za32(1, r, all, C + (size_t)r * ldc + SSM_SME_TILE);
            svld1_hor_za32(2, r, all, C + (size_t)(r + SSM_SME_TILE) * ldc);
            svld1_hor_za32(3, r, all,
                           C + (size_t)(r + SSM_SME_TILE) * ldc + SSM_SME_TILE);
        }
    } else {
        svzero_za();
    }
    uint32_t p = 0u;
    if (K >= 4u) {
        svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
        svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
        for (; p + 6u <= K; p += 4u) {
            svfloat32x4_t zn1 = svld1_f32_x4(full, ap + (size_t)(p + 2u) * 32u);
            svfloat32x4_t zm1 = svld1_f32_x4(full, bp + (size_t)(p + 2u) * 32u);
            SSM_SQ_STEP(svget4(zn0, 0), svget4(zn0, 1), svget4(zm0, 0),
                        svget4(zm0, 1));
            SSM_SQ_STEP(svget4(zn0, 2), svget4(zn0, 3), svget4(zm0, 2),
                        svget4(zm0, 3));
            zn0 = svld1_f32_x4(full, ap + (size_t)(p + 4u) * 32u);
            zm0 = svld1_f32_x4(full, bp + (size_t)(p + 4u) * 32u);
            SSM_SQ_STEP(svget4(zn1, 0), svget4(zn1, 1), svget4(zm1, 0),
                        svget4(zm1, 1));
            SSM_SQ_STEP(svget4(zn1, 2), svget4(zn1, 3), svget4(zm1, 2),
                        svget4(zm1, 3));
        }
        SSM_SQ_STEP(svget4(zn0, 0), svget4(zn0, 1), svget4(zm0, 0),
                    svget4(zm0, 1));
        SSM_SQ_STEP(svget4(zn0, 2), svget4(zn0, 3), svget4(zm0, 2),
                    svget4(zm0, 3));
        p += 2u;
    }
    for (; p + 2u <= K; p += 2u) {
        svfloat32x4_t zn = svld1_f32_x4(full, ap + (size_t)p * 32u);
        svfloat32x4_t zm = svld1_f32_x4(full, bp + (size_t)p * 32u);
        SSM_SQ_STEP(svget4(zn, 0), svget4(zn, 1), svget4(zm, 0), svget4(zm, 1));
        SSM_SQ_STEP(svget4(zn, 2), svget4(zn, 3), svget4(zm, 2), svget4(zm, 3));
    }
    for (; p < K; p++) {
        svfloat32x2_t zn = svld1_f32_x2(full, ap + (size_t)p * 32u);
        svfloat32x2_t zm = svld1_f32_x2(full, bp + (size_t)p * 32u);
        SSM_SQ_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0), svget2(zm, 1));
    }
    for (uint32_t r = 0u; r < SSM_SME_TILE; r++) {
        svst1_hor_za32(0, r, all, C + (size_t)r * ldc);
        svst1_hor_za32(1, r, all, C + (size_t)r * ldc + SSM_SME_TILE);
        svst1_hor_za32(2, r, all, C + (size_t)(r + SSM_SME_TILE) * ldc);
        svst1_hor_za32(3, r, all,
                       C + (size_t)(r + SSM_SME_TILE) * ldc + SSM_SME_TILE);
    }
}

static inline __attribute__((always_inline)) void
pack_a32(const float *A, uint32_t lda, uint32_t K, float *ap) __arm_streaming
    __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    uint32_t k0 = 0u;
    for (; k0 + 32u <= K; k0 += 32u) {
        for (uint32_t r = 0u; r < SSM_SME_TILE; r++) {
            svld1_hor_za32(0, r, all, A + (size_t)r * lda + k0);
            svld1_hor_za32(1, r, all, A + (size_t)r * lda + k0 + SSM_SME_TILE);
        }
        for (uint32_t r = 0u; r < SSM_SME_TILE; r++) {
            svld1_hor_za32(2, r, all,
                           A + (size_t)(r + SSM_SME_TILE) * lda + k0);
            svld1_hor_za32(3, r, all,
                           A + (size_t)(r + SSM_SME_TILE) * lda + k0 +
                               SSM_SME_TILE);
        }
        for (uint32_t c = 0u; c < SSM_SME_TILE; c++) {
            svst1_ver_za32(0, c, all, ap + (size_t)(k0 + c) * 32u);
            svst1_ver_za32(2, c, all,
                           ap + (size_t)(k0 + c) * 32u + SSM_SME_TILE);
        }
        for (uint32_t c = 0u; c < SSM_SME_TILE; c++) {
            svst1_ver_za32(1, c, all,
                           ap + (size_t)(k0 + SSM_SME_TILE + c) * 32u);
            svst1_ver_za32(3, c, all,
                           ap + (size_t)(k0 + SSM_SME_TILE + c) * 32u +
                               SSM_SME_TILE);
        }
    }
    for (; k0 < K; k0 += SSM_SME_TILE) {
        const svbool_t cols = svwhilelt_b32_u64(k0, K);
        const uint32_t steps =
            K - k0 < SSM_SME_TILE ? (K - k0) : SSM_SME_TILE;
        for (uint32_t r = 0u; r < SSM_SME_TILE; r++) {
            svld1_hor_za32(0, r, cols, A + (size_t)r * lda + k0);
            svld1_hor_za32(1, r, cols,
                           A + (size_t)(r + SSM_SME_TILE) * lda + k0);
        }
        for (uint32_t c = 0u; c < steps; c++) {
            svst1_ver_za32(0, c, all, ap + (size_t)(k0 + c) * 32u);
            svst1_ver_za32(1, c, all,
                           ap + (size_t)(k0 + c) * 32u + SSM_SME_TILE);
        }
    }
}

// Packs C_raw [Qp, Np] -> C_pack [Qp/32, Np, 32],
//       B_raw [Qp, Np] -> B_pack [Np/32, Qp, 32],
// computes lower-triangular CB_raw [Qp, Qp] = C_raw @ B_raw^T,
// and packs tril(CB_raw) -> CB_pack [Qp/32, Qp, 32].
// All dimensions Qp, Np are multiples of 32. Zero external calls inside!
__arm_locally_streaming __arm_new("za")
static void sme_group_prep_chunk(uint32_t Qp, uint32_t Np, const float *C_raw,
                                 const float *B_raw, float *C_pack,
                                 float *B_pack, float *CB_raw, float *CB_pack,
                                 float *tmp_strip)
{
    const svcount_t full = svptrue_c32();
    for (uint32_t q0 = 0u; q0 < Qp; q0 += SSM_SME_SQ) {
        pack_a32(C_raw + (size_t)q0 * Np, Np, Np,
                 C_pack + (size_t)(q0 / SSM_SME_SQ) * Np * SSM_SME_SQ);
    }
    for (uint32_t n0 = 0u; n0 < Np; n0 += SSM_SME_SQ) {
        float *bs = B_pack + (size_t)(n0 / SSM_SME_SQ) * Qp * SSM_SME_SQ;
        for (uint32_t q = 0u; q < Qp; q++) {
            svst1_f32_x2(full, bs + (size_t)q * SSM_SME_SQ,
                         svld1_f32_x2(full, B_raw + (size_t)q * Np + n0));
        }
    }
    for (uint32_t j0 = 0u; j0 < Qp; j0 += SSM_SME_SQ) {
        pack_a32(B_raw + (size_t)j0 * Np, Np, Np, tmp_strip);
        for (uint32_t i0 = j0; i0 < Qp; i0 += SSM_SME_SQ) {
            fmopa_32x32(C_pack + (size_t)(i0 / SSM_SME_SQ) * Np * SSM_SME_SQ,
                        tmp_strip, CB_raw + (size_t)i0 * Qp + j0, Qp, Np, 0);
        }
    }
    for (uint32_t i0 = 0u; i0 < Qp; i0 += SSM_SME_SQ) {
        for (uint32_t r = 0u; r < SSM_SME_SQ; r++) {
            float *row = CB_raw + (size_t)(i0 + r) * Qp + i0;
            for (uint32_t c = r + 1u; c < SSM_SME_SQ; c++) {
                row[c] = 0.0f;
            }
        }
        pack_a32(CB_raw + (size_t)i0 * Qp, Qp, i0 + SSM_SME_SQ,
                 CB_pack + (size_t)(i0 / SSM_SME_SQ) * Qp * SSM_SME_SQ);
    }
}

// Factorized zero-exp single-entry streaming pass for one chunk of one head:
//   Y_unscaled = C_pack @ H_prev^T + tril(CB_pack) @ X_hat_pack
//   H_prev     = cdec * (H_prev + X_hat_pack^T_as_A @ B_pack)
// X_hat_pack [Pp/32, Qp, 32] serves identically as B-pack of X_hat and A-pack
// of X_hat^T. Qp, Pp, Np are multiples of 32.
__arm_locally_streaming __arm_new("za")
static void sme_head_chunk_factorized(uint32_t Qp, uint32_t Pp, uint32_t Np,
                                      const float *C_pack, const float *B_pack,
                                      const float *CB_pack,
                                      const float *X_hat_pack, float cdec,
                                      float *H_prev, float *Y_unscaled,
                                      float *h_strip)
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    for (uint32_t p0 = 0u; p0 < Pp; p0 += SSM_SME_SQ) {
        pack_a32(H_prev + (size_t)p0 * Np, Np, Np, h_strip);
        const float *xh = X_hat_pack + (size_t)(p0 / SSM_SME_SQ) * Qp * SSM_SME_SQ;
        for (uint32_t q0 = 0u; q0 < Qp; q0 += SSM_SME_SQ) {
            float *yc = Y_unscaled + (size_t)q0 * Pp + p0;
            fmopa_32x32(C_pack + (size_t)(q0 / SSM_SME_SQ) * Np * SSM_SME_SQ,
                        h_strip, yc, Pp, Np, 0);
            fmopa_32x32(CB_pack + (size_t)(q0 / SSM_SME_SQ) * Qp * SSM_SME_SQ,
                        xh, yc, Pp, q0 + SSM_SME_SQ, 1);
        }
    }
    const svfloat32_t vdec = svdup_f32(cdec);
    for (uint32_t p0 = 0u; p0 < Pp; p0 += SSM_SME_SQ) {
        const float *xh = X_hat_pack + (size_t)(p0 / SSM_SME_SQ) * Qp * SSM_SME_SQ;
        for (uint32_t n0 = 0u; n0 < Np; n0 += SSM_SME_SQ) {
            float *hc = H_prev + (size_t)p0 * Np + n0;
            fmopa_32x32(xh, B_pack + (size_t)(n0 / SSM_SME_SQ) * Qp * SSM_SME_SQ,
                        hc, Np, Qp, 1);
            for (uint32_t r = 0u; r < SSM_SME_SQ; r++) {
                svfloat32x2_t hv = svld1_f32_x2(full, hc + (size_t)r * Np);
                svst1_f32_x2(full, hc + (size_t)r * Np,
                             svcreate2(svmul_f32_x(all, svget2(hv, 0), vdec),
                                       svmul_f32_x(all, svget2(hv, 1), vdec)));
            }
        }
    }
}

// Overflow-safe exact segsum SME2 pass for chunks with |cs| > 20 or large
// negative decay:
//   Y_off  = C_pack @ H_prev^T
//   Y_diag = M_c @ X_dt_pack
//   H_prev = cdec * H_prev + X_sc_pack @ B_pack
__arm_locally_streaming __arm_new("za")
static void sme_head_chunk_segsum(uint32_t Qp, uint32_t Pp, uint32_t Np,
                                  const float *C_pack, const float *B_pack,
                                  const float *M_c, const float *X_dt_pack,
                                  const float *X_sc_pack, float cdec,
                                  float *H_prev, float *Y_off, float *Y_diag,
                                  float *tmp_strip)
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    // 1. Y_off = C_pack @ H_prev^T
    for (uint32_t p0 = 0u; p0 < Pp; p0 += SSM_SME_SQ) {
        pack_a32(H_prev + (size_t)p0 * Np, Np, Np, tmp_strip);
        for (uint32_t q0 = 0u; q0 < Qp; q0 += SSM_SME_SQ) {
            fmopa_32x32(C_pack + (size_t)(q0 / SSM_SME_SQ) * Np * SSM_SME_SQ,
                        tmp_strip, Y_off + (size_t)q0 * Pp + p0, Pp, Np, 0);
        }
    }
    // 2. Y_diag = M_c @ X_dt_pack (M_c is lower-triangular)
    for (uint32_t q0 = 0u; q0 < Qp; q0 += SSM_SME_SQ) {
        const uint32_t keff = q0 + SSM_SME_SQ;
        pack_a32(M_c + (size_t)q0 * Qp, Qp, keff, tmp_strip);
        for (uint32_t p0 = 0u; p0 < Pp; p0 += SSM_SME_SQ) {
            fmopa_32x32(tmp_strip,
                        X_dt_pack + (size_t)(p0 / SSM_SME_SQ) * Qp * SSM_SME_SQ,
                        Y_diag + (size_t)q0 * Pp + p0, Pp, keff, 0);
        }
    }
    // 3. H_prev = cdec * H_prev + X_sc_pack @ B_pack
    const svfloat32_t vdec = svdup_f32(cdec);
    for (uint32_t p0 = 0u; p0 < Pp; p0 += SSM_SME_SQ) {
        const float *xsc =
            X_sc_pack + (size_t)(p0 / SSM_SME_SQ) * Qp * SSM_SME_SQ;
        for (uint32_t n0 = 0u; n0 < Np; n0 += SSM_SME_SQ) {
            float *hc = H_prev + (size_t)p0 * Np + n0;
            for (uint32_t r = 0u; r < SSM_SME_SQ; r++) {
                svfloat32x2_t hv = svld1_f32_x2(full, hc + (size_t)r * Np);
                svst1_f32_x2(full, hc + (size_t)r * Np,
                             svcreate2(svmul_f32_x(all, svget2(hv, 0), vdec),
                                       svmul_f32_x(all, svget2(hv, 1), vdec)));
            }
            fmopa_32x32(xsc,
                        B_pack + (size_t)(n0 / SSM_SME_SQ) * Qp * SSM_SME_SQ,
                        hc, Np, Qp, 1);
        }
    }
}

// ============================================================================
// Normal-Mode NEON Sequential Recurrence (for L < 16 or non-SME fallback)
// ============================================================================

static void ssd_head_seq_neon(const bm_ssm_ssd_desc *desc, uint32_t b_idx,
                              uint32_t h_idx, const void *x, const float *dt,
                              const float *a, const void *b, const void *c,
                              const float *d, const float *dt_bias,
                              const void *z, const float *state_in, void *y,
                              float *state_out, float *h_buf)
{
    const uint32_t L = desc->seq_len;
    const uint32_t H = desc->nheads;
    const uint32_t P = desc->headdim;
    const uint32_t N = desc->dstate;
    const uint32_t G = desc->ngroups;
    const uint32_t g_idx = h_idx / (H / G);
    const bm_ssm_dtype dtype = desc->dtype;
    const float ah = a[h_idx];
    const float dh = d != NULL ? d[h_idx] : 0.0f;
    const float bh_bias = dt_bias != NULL ? dt_bias[h_idx] : 0.0f;
    const size_t bh_global = (size_t)b_idx * H + h_idx;

    if (state_in != NULL) {
        memcpy(h_buf, state_in + bh_global * P * N,
               (size_t)P * N * sizeof(float));
    } else {
        memset(h_buf, 0, (size_t)P * N * sizeof(float));
    }

    float b_loc[BM_SSM_MAX_DSTATE];
    float c_loc[BM_SSM_MAX_DSTATE];

    for (uint32_t t = 0u; t < L; t++) {
        const size_t dt_off = ((size_t)b_idx * L + t) * H + h_idx;
        const float delta = dt_proc_scalar(dt[dt_off], bh_bias, desc->flags,
                                           desc->dt_min, desc->dt_max);
        const float decay = expf(delta * ah);
        const float32x4_t vdec = vdupq_n_f32(decay);

        const size_t bc_off = (((size_t)b_idx * L + t) * G + g_idx) * N;
        uint32_t n = 0u;
        for (; n + 4u <= N; n += 4u) {
            vst1q_f32(b_loc + n, load4_f32(b, bc_off + n, dtype));
            vst1q_f32(c_loc + n, load4_f32(c, bc_off + n, dtype));
        }
        for (; n < N; n++) {
            b_loc[n] = load1_f32(b, bc_off + n, dtype);
            c_loc[n] = load1_f32(c, bc_off + n, dtype);
        }

        const size_t xy_base = (((size_t)b_idx * L + t) * H + h_idx) * P;
        for (uint32_t p = 0u; p < P; p++) {
            const float xp = load1_f32(x, xy_base + p, dtype);
            const float dxp = delta * xp;
            const float32x4_t vdx = vdupq_n_f32(dxp);
            float *hp = h_buf + (size_t)p * N;
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 8u <= N; k += 8u) {
                float32x4_t s0 = vfmaq_f32(vmulq_f32(vdec, vld1q_f32(hp + k)),
                                           vdx, vld1q_f32(b_loc + k));
                float32x4_t s1 =
                    vfmaq_f32(vmulq_f32(vdec, vld1q_f32(hp + k + 4u)), vdx,
                              vld1q_f32(b_loc + k + 4u));
                vst1q_f32(hp + k, s0);
                vst1q_f32(hp + k + 4u, s1);
                a0 = vfmaq_f32(a0, s0, vld1q_f32(c_loc + k));
                a1 = vfmaq_f32(a1, s1, vld1q_f32(c_loc + k + 4u));
            }
            for (; k + 4u <= N; k += 4u) {
                float32x4_t s0 = vfmaq_f32(vmulq_f32(vdec, vld1q_f32(hp + k)),
                                           vdx, vld1q_f32(b_loc + k));
                vst1q_f32(hp + k, s0);
                a0 = vfmaq_f32(a0, s0, vld1q_f32(c_loc + k));
            }
            float acc = vaddvq_f32(vaddq_f32(a0, a1));
            for (; k < N; k++) {
                float s = fmaf(decay, hp[k], dxp * b_loc[k]);
                hp[k] = s;
                acc = fmaf(s, c_loc[k], acc);
            }
            if (d != NULL) {
                acc = fmaf(dh, xp, acc);
            }
            if (z != NULL) {
                acc *= silu_scalar(load1_f32(z, xy_base + p, dtype));
            }
            store1_f32(y, xy_base + p, acc, dtype);
        }
    }

    if (state_out != NULL) {
        memcpy(state_out + bh_global * P * N, h_buf,
               (size_t)P * N * sizeof(float));
    }
}

// ============================================================================
// Dual-SME2 + NEON Chunked SSD Driver (supports arbitrary B,L,H,P,N,G,Q
// and arbitrary contiguous head-slice [bh_begin, bh_end) for BM_SSM_HETERO)
// ============================================================================

static void gather_bc_chunk_padded(const void *B_in, const void *C_in,
                                   bm_ssm_dtype dtype, uint32_t b_idx,
                                   uint32_t g_idx, uint32_t L, uint32_t G,
                                   uint32_t N, uint32_t t0, uint32_t Qc,
                                   uint32_t Qp, uint32_t Np, float *B_raw,
                                   float *C_raw)
{
    for (uint32_t i = 0u; i < Qc; i++) {
        const size_t src = (((size_t)b_idx * L + (t0 + i)) * G + g_idx) * N;
        float *bd = B_raw + (size_t)i * Np;
        float *cd = C_raw + (size_t)i * Np;
        uint32_t n = 0u;
        for (; n + 4u <= N; n += 4u) {
            vst1q_f32(bd + n, load4_f32(B_in, src + n, dtype));
            vst1q_f32(cd + n, load4_f32(C_in, src + n, dtype));
        }
        for (; n < N; n++) {
            bd[n] = load1_f32(B_in, src + n, dtype);
            cd[n] = load1_f32(C_in, src + n, dtype);
        }
        for (uint32_t np = N; np < Np; np++) {
            bd[np] = 0.0f;
            cd[np] = 0.0f;
        }
    }
    if (Qc < Qp) {
        memset(B_raw + (size_t)Qc * Np, 0,
               (size_t)(Qp - Qc) * Np * sizeof(float));
        memset(C_raw + (size_t)Qc * Np, 0,
               (size_t)(Qp - Qc) * Np * sizeof(float));
    }
}

static void load_state_padded(const float *state_in, size_t bh_global,
                              uint32_t P, uint32_t N, uint32_t Pp, uint32_t Np,
                              float *H_pad)
{
    if (state_in == NULL) {
        memset(H_pad, 0, (size_t)Pp * Np * sizeof(float));
        return;
    }
    const float *src = state_in + bh_global * P * N;
    if (P == Pp && N == Np) {
        memcpy(H_pad, src, (size_t)P * N * sizeof(float));
        return;
    }
    for (uint32_t p = 0u; p < P; p++) {
        memcpy(H_pad + (size_t)p * Np, src + (size_t)p * N, N * sizeof(float));
        for (uint32_t n = N; n < Np; n++) {
            H_pad[(size_t)p * Np + n] = 0.0f;
        }
    }
    if (P < Pp) {
        memset(H_pad + (size_t)P * Np, 0,
               (size_t)(Pp - P) * Np * sizeof(float));
    }
}

static void store_state_padded(float *state_out, size_t bh_global, uint32_t P,
                               uint32_t N, uint32_t Np, const float *H_pad)
{
    if (state_out == NULL) {
        return;
    }
    float *dst = state_out + bh_global * P * N;
    if (N == Np) {
        memcpy(dst, H_pad, (size_t)P * N * sizeof(float));
        return;
    }
    for (uint32_t p = 0u; p < P; p++) {
        memcpy(dst + (size_t)p * N, H_pad + (size_t)p * Np, N * sizeof(float));
    }
}

static void run_head_chunk_cpu(const bm_ssm_ssd_desc *desc, uint32_t b_idx,
                               uint32_t h_idx, uint32_t t0, uint32_t Qc,
                               uint32_t Qp, uint32_t Pp, uint32_t Np,
                               const void *x, const float *dt, const float *a,
                               const float *d, const float *dt_bias,
                               const void *z, void *y, const float *C_pack,
                               const float *B_pack, const float *CB_raw,
                               const float *CB_pack, float *H_pad,
                               float *x_pack0, float *x_pack1, float *y_tmp0,
                               float *y_tmp1, float *m_tmp, float *strip_tmp)
{
    const uint32_t L = desc->seq_len;
    const uint32_t H = desc->nheads;
    const uint32_t P = desc->headdim;
    const bm_ssm_dtype dtype = desc->dtype;
    const float ah = a[h_idx];
    const float dh = d != NULL ? d[h_idx] : 0.0f;
    const float bh_bias = dt_bias != NULL ? dt_bias[h_idx] : 0.0f;

    float dtv[BM_SSM_MAX_CHUNK_SIZE];
    float da[BM_SSM_MAX_CHUNK_SIZE];
    float cs[BM_SSM_MAX_CHUNK_SIZE];
    float epos[BM_SSM_MAX_CHUNK_SIZE];
    float eneg_dt[BM_SSM_MAX_CHUNK_SIZE];

    float s = 0.0f;
    float min_cs = 0.0f;
    float max_cs = 0.0f;
    float min_da = 0.0f;
    for (uint32_t i = 0u; i < Qc; i++) {
        const size_t dto = ((size_t)b_idx * L + (t0 + i)) * H + h_idx;
        const float dv = dt_proc_scalar(dt[dto], bh_bias, desc->flags,
                                        desc->dt_min, desc->dt_max);
        const float dav = dv * ah;
        dtv[i] = dv;
        da[i] = dav;
        s += dav;
        cs[i] = s;
        if (s < min_cs) {
            min_cs = s;
        }
        if (s > max_cs) {
            max_cs = s;
        }
        if (dav < min_da) {
            min_da = dav;
        }
    }
    for (uint32_t i = Qc; i < Qp; i++) {
        dtv[i] = 0.0f;
        da[i] = 0.0f;
        cs[i] = s;
    }

    int use_factorized = (min_cs >= -SSM_FACT_CS_LIMIT &&
                          max_cs <= SSM_FACT_CS_LIMIT &&
                          min_da >= SSM_FACT_DA_LIMIT);

    // Check max |x| only for FP32 when factorized is candidate (FP16 max is
    // 65504, so 65504 * exp(20) = 3.2e13 << 3.4e38 is always overflow-free).
    if (use_factorized && dtype == BM_SSM_F32) {
        const float *xf = (const float *)x;
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (uint32_t q = 0u; q < Qc; q++) {
            const float *xr =
                xf + (((size_t)b_idx * L + (t0 + q)) * H + h_idx) * P;
            uint32_t p = 0u;
            for (; p + 4u <= P; p += 4u) {
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xr + p)));
            }
            for (; p < P; p++) {
                float ax = fabsf(xr[p]);
                if (ax > SSM_FACT_X_LIMIT) {
                    use_factorized = 0;
                    break;
                }
            }
            if (!use_factorized) {
                break;
            }
        }
        if (use_factorized && vmaxvq_f32(vmax) > SSM_FACT_X_LIMIT) {
            use_factorized = 0;
        }
    }

    for (uint32_t i = 0u; i < Qp; i += 4u) {
        vst1q_f32(epos + i, neon_expf4(vld1q_f32(cs + i)));
    }
    const float cdec = epos[Qc - 1u];

    if (use_factorized) {
        for (uint32_t i = 0u; i < Qp; i += 4u) {
            vst1q_f32(eneg_dt + i,
                      vdivq_f32(vld1q_f32(dtv + i), vld1q_f32(epos + i)));
        }
        // Pack X_hat[p0/32][q*32 + pp] directly in NEON
        for (uint32_t p0 = 0u; p0 < Pp; p0 += SSM_SME_SQ) {
            float *strip =
                x_pack0 + (size_t)(p0 / SSM_SME_SQ) * Qp * SSM_SME_SQ;
            const uint32_t plen = P > p0 ? (P - p0 < SSM_SME_SQ ? P - p0 : SSM_SME_SQ) : 0u;
            for (uint32_t q = 0u; q < Qc; q++) {
                const size_t xbase =
                    (((size_t)b_idx * L + (t0 + q)) * H + h_idx) * P + p0;
                const float32x4_t vs = vdupq_n_f32(eneg_dt[q]);
                float *dst = strip + (size_t)q * SSM_SME_SQ;
                uint32_t pp = 0u;
                for (; pp + 4u <= plen; pp += 4u) {
                    vst1q_f32(dst + pp,
                              vmulq_f32(load4_f32(x, xbase + pp, dtype), vs));
                }
                for (; pp < plen; pp++) {
                    dst[pp] = load1_f32(x, xbase + pp, dtype) * eneg_dt[q];
                }
                for (; pp < SSM_SME_SQ; pp++) {
                    dst[pp] = 0.0f;
                }
            }
            if (Qc < Qp) {
                memset(strip + (size_t)Qc * SSM_SME_SQ, 0,
                       (size_t)(Qp - Qc) * SSM_SME_SQ * sizeof(float));
            }
        }

        sme_head_chunk_factorized(Qp, Pp, Np, C_pack, B_pack, CB_pack, x_pack0,
                                  cdec, H_pad, y_tmp0, strip_tmp);

        const float32x4_t vdh = vdupq_n_f32(dh);
        for (uint32_t i = 0u; i < Qc; i++) {
            const size_t ybase =
                (((size_t)b_idx * L + (t0 + i)) * H + h_idx) * P;
            const float *yr = y_tmp0 + (size_t)i * Pp;
            const float ea = epos[i];
            const float32x4_t vea = vdupq_n_f32(ea);
            uint32_t p = 0u;
            for (; p + 4u <= P; p += 4u) {
                float32x4_t v = vmulq_f32(vld1q_f32(yr + p), vea);
                if (d != NULL) {
                    v = vfmaq_f32(v, vdh, load4_f32(x, ybase + p, dtype));
                }
                if (z != NULL) {
                    v = vmulq_f32(v, neon_siluf4(load4_f32(z, ybase + p, dtype)));
                }
                store4_f32(y, ybase + p, v, dtype);
            }
            for (; p < P; p++) {
                float v = yr[p] * ea;
                if (d != NULL) {
                    v = fmaf(dh, load1_f32(x, ybase + p, dtype), v);
                }
                if (z != NULL) {
                    v *= silu_scalar(load1_f32(z, ybase + p, dtype));
                }
                store1_f32(y, ybase + p, v, dtype);
            }
        }
        return;
    }

    // Overflow-safe exact backwards segsum path (handles dA = -20, -100, etc.)
    float ts[BM_SSM_MAX_CHUNK_SIZE];
    float bsum = 0.0f;
    for (uint32_t jj = Qc; jj > 0u; jj--) {
        const uint32_t j = jj - 1u;
        if (j + 1u < Qc) {
            bsum += da[j + 1u];
            if (bsum < -104.0f) {
                bsum = -104.0f;
            }
        }
        ts[j] = expf(bsum) * dtv[j];
    }
    for (uint32_t j = Qc; j < Qp; j++) {
        ts[j] = 0.0f;
    }

    // Build M_c[i, j] = CB_raw[i, j] * exp(segsum(i, j)) via exact backwards sum
    for (uint32_t i = 0u; i < Qc; i++) {
        float *mr = m_tmp + (size_t)i * Qp;
        const float *cbr = CB_raw + (size_t)i * Qp;
        float rsum = 0.0f;
        mr[i] = cbr[i]; // exp(0) == 1.0f exactly
        for (uint32_t jj = i; jj > 0u; jj--) {
            const uint32_t j = jj - 1u;
            rsum += da[j + 1u];
            if (rsum < -104.0f) {
                rsum = -104.0f;
                mr[j] = 0.0f;
            } else {
                mr[j] = cbr[j] * expf(rsum);
            }
        }
        uint32_t kend = (i + SSM_SME_SQ) & ~(SSM_SME_SQ - 1u);
        if (kend > Qp) {
            kend = Qp;
        }
        for (uint32_t j = i + 1u; j < kend; j++) {
            mr[j] = 0.0f;
        }
    }
    if (Qc < Qp) {
        memset(m_tmp + (size_t)Qc * Qp, 0,
               (size_t)(Qp - Qc) * Qp * sizeof(float));
    }

    // Pack X_dt (x_pack0) and X_sc (x_pack1)
    for (uint32_t p0 = 0u; p0 < Pp; p0 += SSM_SME_SQ) {
        float *s_dt = x_pack0 + (size_t)(p0 / SSM_SME_SQ) * Qp * SSM_SME_SQ;
        float *s_sc = x_pack1 + (size_t)(p0 / SSM_SME_SQ) * Qp * SSM_SME_SQ;
        const uint32_t plen = P > p0 ? (P - p0 < SSM_SME_SQ ? P - p0 : SSM_SME_SQ) : 0u;
        for (uint32_t q = 0u; q < Qc; q++) {
            const size_t xbase =
                (((size_t)b_idx * L + (t0 + q)) * H + h_idx) * P + p0;
            const float32x4_t vdt = vdupq_n_f32(dtv[q]);
            const float32x4_t vts = vdupq_n_f32(ts[q]);
            float *ddt = s_dt + (size_t)q * SSM_SME_SQ;
            float *dsc = s_sc + (size_t)q * SSM_SME_SQ;
            uint32_t pp = 0u;
            for (; pp + 4u <= plen; pp += 4u) {
                float32x4_t xv = load4_f32(x, xbase + pp, dtype);
                vst1q_f32(ddt + pp, vmulq_f32(xv, vdt));
                vst1q_f32(dsc + pp, vmulq_f32(xv, vts));
            }
            for (; pp < plen; pp++) {
                float xv = load1_f32(x, xbase + pp, dtype);
                ddt[pp] = xv * dtv[q];
                dsc[pp] = xv * ts[q];
            }
            for (; pp < SSM_SME_SQ; pp++) {
                ddt[pp] = 0.0f;
                dsc[pp] = 0.0f;
            }
        }
        if (Qc < Qp) {
            memset(s_dt + (size_t)Qc * SSM_SME_SQ, 0,
                   (size_t)(Qp - Qc) * SSM_SME_SQ * sizeof(float));
            memset(s_sc + (size_t)Qc * SSM_SME_SQ, 0,
                   (size_t)(Qp - Qc) * SSM_SME_SQ * sizeof(float));
        }
    }

    sme_head_chunk_segsum(Qp, Pp, Np, C_pack, B_pack, m_tmp, x_pack0, x_pack1,
                          cdec, H_pad, y_tmp0, y_tmp1, strip_tmp);

    const float32x4_t vdh = vdupq_n_f32(dh);
    for (uint32_t i = 0u; i < Qc; i++) {
        const size_t ybase = (((size_t)b_idx * L + (t0 + i)) * H + h_idx) * P;
        const float *yoff = y_tmp0 + (size_t)i * Pp;
        const float *ydg = y_tmp1 + (size_t)i * Pp;
        const float ea = epos[i];
        const float32x4_t vea = vdupq_n_f32(ea);
        uint32_t p = 0u;
        for (; p + 4u <= P; p += 4u) {
            float32x4_t v =
                vfmaq_f32(vld1q_f32(ydg + p), vea, vld1q_f32(yoff + p));
            if (d != NULL) {
                v = vfmaq_f32(v, vdh, load4_f32(x, ybase + p, dtype));
            }
            if (z != NULL) {
                v = vmulq_f32(v, neon_siluf4(load4_f32(z, ybase + p, dtype)));
            }
            store4_f32(y, ybase + p, v, dtype);
        }
        for (; p < P; p++) {
            float v = fmaf(ea, yoff[p], ydg[p]);
            if (d != NULL) {
                v = fmaf(dh, load1_f32(x, ybase + p, dtype), v);
            }
            if (z != NULL) {
                v *= silu_scalar(load1_f32(z, ybase + p, dtype));
            }
            store1_f32(y, ybase + p, v, dtype);
        }
    }
}

// Job context for Case A (parallel by (b, g) groups, 100% L2-resident!)
typedef struct ssd_group_job {
    const bm_ssm_ssd_desc *desc;
    const void *x;
    const float *dt;
    const float *a;
    const void *b;
    const void *c;
    const float *d;
    const float *dt_bias;
    const void *z;
    const float *state_in;
    void *y;
    float *state_out;
    uint32_t bh_begin;
    uint32_t bh_end;
    uint32_t bg_begin;
    uint32_t bg_count;
    uint32_t Q;
    uint32_t Qp;
    uint32_t Pp;
    uint32_t Np;
    uint32_t parts;
    uint8_t *scratch_base;
    size_t worker_stride;
} ssd_group_job;

static void ssd_group_worker(void *ctx, uint32_t tid)
{
    ssd_group_job *job = ctx;
    const bm_ssm_ssd_desc *desc = job->desc;
    const uint32_t L = desc->seq_len;
    const uint32_t H = desc->nheads;
    const uint32_t P = desc->headdim;
    const uint32_t N = desc->dstate;
    const uint32_t G = desc->ngroups;
    const uint32_t Hg = H / G;
    const uint32_t Q = job->Q;
    const uint32_t Qp = job->Qp;
    const uint32_t Pp = job->Pp;
    const uint32_t Np = job->Np;
    const uint32_t K = (L + Q - 1u) / Q;

    const uint32_t g0 =
        job->bg_begin + (uint32_t)(((uint64_t)tid * job->bg_count) / job->parts);
    const uint32_t g1 =
        job->bg_begin +
        (uint32_t)(((uint64_t)(tid + 1u) * job->bg_count) / job->parts);

    uint8_t *ptr = job->scratch_base + (size_t)tid * job->worker_stride;
    float *H_grp = (float *)ptr;
    ptr += align128((size_t)Hg * Pp * Np * sizeof(float));
    float *C_raw = (float *)ptr;
    ptr += align128((size_t)Qp * Np * sizeof(float));
    float *B_raw = (float *)ptr;
    ptr += align128((size_t)Qp * Np * sizeof(float));
    float *C_pack = (float *)ptr;
    ptr += align128((size_t)Qp * Np * sizeof(float));
    float *B_pack = (float *)ptr;
    ptr += align128((size_t)Qp * Np * sizeof(float));
    float *CB_raw = (float *)ptr;
    ptr += align128((size_t)Qp * Qp * sizeof(float));
    float *CB_pack = (float *)ptr;
    ptr += align128((size_t)Qp * Qp * sizeof(float));
    float *x_pack0 = (float *)ptr;
    ptr += align128((size_t)Qp * Pp * sizeof(float));
    float *x_pack1 = (float *)ptr;
    ptr += align128((size_t)Qp * Pp * sizeof(float));
    float *y_tmp0 = (float *)ptr;
    ptr += align128((size_t)Qp * Pp * sizeof(float));
    float *y_tmp1 = (float *)ptr;
    ptr += align128((size_t)Qp * Pp * sizeof(float));
    float *m_tmp = (float *)ptr;
    ptr += align128((size_t)Qp * Qp * sizeof(float));
    float *strip_tmp = (float *)ptr;

    for (uint32_t bg = g0; bg < g1; bg++) {
        const uint32_t b_idx = bg / G;
        const uint32_t g_idx = bg - b_idx * G;
        const uint32_t h_lo_all = b_idx * H + g_idx * Hg;
        const uint32_t h_hi_all = h_lo_all + Hg;
        const uint32_t h_lo =
            h_lo_all > job->bh_begin ? h_lo_all : job->bh_begin;
        const uint32_t h_hi = h_hi_all < job->bh_end ? h_hi_all : job->bh_end;
        if (h_lo >= h_hi) {
            continue;
        }
        const uint32_t hh_cnt = h_hi - h_lo;
        for (uint32_t hh = 0u; hh < hh_cnt; hh++) {
            load_state_padded(job->state_in, (size_t)(h_lo + hh), P, N, Pp, Np,
                              H_grp + (size_t)hh * Pp * Np);
        }
        for (uint32_t c = 0u; c < K; c++) {
            const uint32_t t0 = c * Q;
            const uint32_t Qc = L - t0 < Q ? (L - t0) : Q;
            gather_bc_chunk_padded(job->b, job->c, desc->dtype, b_idx, g_idx, L,
                                   G, N, t0, Qc, Qp, Np, B_raw, C_raw);
            sme_group_prep_chunk(Qp, Np, C_raw, B_raw, C_pack, B_pack, CB_raw,
                                 CB_pack, strip_tmp);
            for (uint32_t hh = 0u; hh < hh_cnt; hh++) {
                const uint32_t bh = h_lo + hh;
                const uint32_t h_idx = bh - b_idx * H;
                run_head_chunk_cpu(
                    desc, b_idx, h_idx, t0, Qc, Qp, Pp, Np, job->x, job->dt,
                    job->a, job->d, job->dt_bias, job->z, job->y, C_pack,
                    B_pack, CB_raw, CB_pack, H_grp + (size_t)hh * Pp * Np,
                    x_pack0, x_pack1, y_tmp0, y_tmp1, m_tmp, strip_tmp);
            }
        }
        if (job->state_out != NULL) {
            for (uint32_t hh = 0u; hh < hh_cnt; hh++) {
                store_state_padded(job->state_out, (size_t)(h_lo + hh), P, N,
                                   Np, H_grp + (size_t)hh * Pp * Np);
            }
        }
    }
}

// Job contexts for Case B (few groups, e.g., G=1 Mamba-2 2.7B: strip-batched
// L2-resident group prep parallel over chunks + head pass parallel over heads!)
typedef struct ssd_strip_bc_job {
    const bm_ssm_ssd_desc *desc;
    const void *b;
    const void *c;
    uint32_t b_idx;
    uint32_t g_idx;
    uint32_t c_begin;
    uint32_t c_count;
    uint32_t Q;
    uint32_t Qp;
    uint32_t Np;
    uint32_t parts;
    float *C_pack_strip;
    float *B_pack_strip;
    float *CB_raw_strip;
    float *CB_pack_strip;
    uint8_t *worker_scratch;
    size_t worker_stride;
} ssd_strip_bc_job;

static void ssd_strip_bc_worker(void *ctx, uint32_t tid)
{
    ssd_strip_bc_job *job = ctx;
    const bm_ssm_ssd_desc *desc = job->desc;
    const uint32_t Q = job->Q;
    const uint32_t Qp = job->Qp;
    const uint32_t Np = job->Np;
    const uint32_t c0 =
        (uint32_t)(((uint64_t)tid * job->c_count) / job->parts);
    const uint32_t c1 =
        (uint32_t)(((uint64_t)(tid + 1u) * job->c_count) / job->parts);

    uint8_t *ptr = job->worker_scratch + (size_t)tid * job->worker_stride;
    float *C_raw = (float *)ptr;
    ptr += align128((size_t)Qp * Np * sizeof(float));
    float *B_raw = (float *)ptr;
    ptr += align128((size_t)Qp * Np * sizeof(float));
    float *strip_tmp = (float *)ptr;

    for (uint32_t ci = c0; ci < c1; ci++) {
        const uint32_t c = job->c_begin + ci;
        const uint32_t t0 = c * Q;
        const uint32_t Qc =
            desc->seq_len - t0 < Q ? (desc->seq_len - t0) : Q;
        gather_bc_chunk_padded(job->b, job->c, desc->dtype, job->b_idx,
                               job->g_idx, desc->seq_len, desc->ngroups,
                               desc->dstate, t0, Qc, Qp, Np, B_raw, C_raw);
        sme_group_prep_chunk(Qp, Np, C_raw, B_raw,
                             job->C_pack_strip + (size_t)ci * Qp * Np,
                             job->B_pack_strip + (size_t)ci * Qp * Np,
                             job->CB_raw_strip + (size_t)ci * Qp * Qp,
                             job->CB_pack_strip + (size_t)ci * Qp * Qp,
                             strip_tmp);
    }
}

typedef struct ssd_strip_head_job {
    const bm_ssm_ssd_desc *desc;
    const void *x;
    const float *dt;
    const float *a;
    const float *d;
    const float *dt_bias;
    const void *z;
    void *y;
    uint32_t b_idx;
    uint32_t h_lo;
    uint32_t h_cnt;
    uint32_t c_begin;
    uint32_t c_count;
    uint32_t Q;
    uint32_t Qp;
    uint32_t Pp;
    uint32_t Np;
    uint32_t parts;
    const float *C_pack_strip;
    const float *B_pack_strip;
    const float *CB_raw_strip;
    const float *CB_pack_strip;
    float *H_grp;
    uint8_t *worker_scratch;
    size_t worker_stride;
} ssd_strip_head_job;

static void ssd_strip_head_worker(void *ctx, uint32_t tid)
{
    ssd_strip_head_job *job = ctx;
    const bm_ssm_ssd_desc *desc = job->desc;
    const uint32_t H = desc->nheads;
    const uint32_t Q = job->Q;
    const uint32_t Qp = job->Qp;
    const uint32_t Pp = job->Pp;
    const uint32_t Np = job->Np;
    const uint32_t hh0 =
        (uint32_t)(((uint64_t)tid * job->h_cnt) / job->parts);
    const uint32_t hh1 =
        (uint32_t)(((uint64_t)(tid + 1u) * job->h_cnt) / job->parts);

    uint8_t *ptr = job->worker_scratch + (size_t)tid * job->worker_stride;
    float *x_pack0 = (float *)ptr;
    ptr += align128((size_t)Qp * Pp * sizeof(float));
    float *x_pack1 = (float *)ptr;
    ptr += align128((size_t)Qp * Pp * sizeof(float));
    float *y_tmp0 = (float *)ptr;
    ptr += align128((size_t)Qp * Pp * sizeof(float));
    float *y_tmp1 = (float *)ptr;
    ptr += align128((size_t)Qp * Pp * sizeof(float));
    float *m_tmp = (float *)ptr;
    ptr += align128((size_t)Qp * Qp * sizeof(float));
    float *strip_tmp = (float *)ptr;

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        const uint32_t bh = job->h_lo + hh;
        const uint32_t h_idx = bh - job->b_idx * H;
        float *Hp = job->H_grp + (size_t)hh * Pp * Np;
        for (uint32_t ci = 0u; ci < job->c_count; ci++) {
            const uint32_t c = job->c_begin + ci;
            const uint32_t t0 = c * Q;
            const uint32_t Qc =
                desc->seq_len - t0 < Q ? (desc->seq_len - t0) : Q;
            run_head_chunk_cpu(
                desc, job->b_idx, h_idx, t0, Qc, Qp, Pp, Np, job->x, job->dt,
                job->a, job->d, job->dt_bias, job->z, job->y,
                job->C_pack_strip + (size_t)ci * Qp * Np,
                job->B_pack_strip + (size_t)ci * Qp * Np,
                job->CB_raw_strip + (size_t)ci * Qp * Qp,
                job->CB_pack_strip + (size_t)ci * Qp * Qp, Hp, x_pack0, x_pack1,
                y_tmp0, y_tmp1, m_tmp, strip_tmp);
        }
    }
}

// Job context for direct sequential NEON fallback
typedef struct ssd_seq_job {
    const bm_ssm_ssd_desc *desc;
    const void *x;
    const float *dt;
    const float *a;
    const void *b;
    const void *c;
    const float *d;
    const float *dt_bias;
    const void *z;
    const float *state_in;
    void *y;
    float *state_out;
    uint32_t bh_begin;
    uint32_t bh_count;
    uint32_t parts;
    float *h_scratch;
    size_t h_stride;
} ssd_seq_job;

static void ssd_seq_worker(void *ctx, uint32_t tid)
{
    ssd_seq_job *job = ctx;
    const uint32_t H = job->desc->nheads;
    const uint32_t i0 =
        (uint32_t)(((uint64_t)tid * job->bh_count) / job->parts);
    const uint32_t i1 =
        (uint32_t)(((uint64_t)(tid + 1u) * job->bh_count) / job->parts);
    float *h_buf = job->h_scratch + (size_t)tid * job->h_stride;
    for (uint32_t i = i0; i < i1; i++) {
        const uint32_t bh = job->bh_begin + i;
        const uint32_t b_idx = bh / H;
        const uint32_t h_idx = bh - b_idx * H;
        ssd_head_seq_neon(job->desc, b_idx, h_idx, job->x, job->dt, job->a,
                          job->b, job->c, job->d, job->dt_bias, job->z,
                          job->state_in, job->y, job->state_out, h_buf);
    }
}

// Hidden internal slice entry point used by both bm_cpu_ssm_ssd and
// BM_SSM_HETERO (src/gpu_ssm.m) to process contiguous heads [bh_begin, bh_end).
__attribute__((visibility("hidden"))) bm_status
bm_cpu_ssm_ssd_slice(const bm_ssm_ssd_desc *desc, const void *x,
                     const float *dt, const float *a, const void *b,
                     const void *c, const float *d, const float *dt_bias,
                     const void *z, const float *state_in, void *y,
                     float *state_out, uint32_t bh_begin, uint32_t bh_end,
                     uint32_t threads)
{
    if (bh_begin >= bh_end) {
        return BM_OK;
    }
    const uint32_t bh_count = bh_end - bh_begin;
    const uint32_t L = desc->seq_len;
    const uint32_t H = desc->nheads;
    const uint32_t P = desc->headdim;
    const uint32_t N = desc->dstate;
    const uint32_t G = desc->ngroups;
    const uint32_t Hg = H / G;

    const uint32_t max_t = threads > 0u ? threads : ssm_pcores();
    // For short sequences (L < 16) or when SME2 is unavailable, run direct
    // sequential NEON recurrence.
    if (L < 16u || !bm_sme_present()) {
        uint32_t parts = max_t < bh_count ? max_t : bh_count;
        if ((uint64_t)bh_count * L * P * N < 65536ull) {
            parts = 1u;
        }
        const size_t h_stride = align128((size_t)P * N * sizeof(float)) / sizeof(float);
        float *h_sc = alloc128((size_t)parts * h_stride * sizeof(float));
        if (h_sc == NULL) {
            return BM_ERR_MEMORY;
        }
        ssd_seq_job job = {
            .desc = desc,
            .x = x,
            .dt = dt,
            .a = a,
            .b = b,
            .c = c,
            .d = d,
            .dt_bias = dt_bias,
            .z = z,
            .state_in = state_in,
            .y = y,
            .state_out = state_out,
            .bh_begin = bh_begin,
            .bh_count = bh_count,
            .parts = parts,
            .h_scratch = h_sc,
            .h_stride = h_stride,
        };
        if (parts <= 1u) {
            ssd_seq_worker(&job, 0u);
        } else {
            bm_sme_pool_run(ssd_seq_worker, &job, parts);
        }
        free(h_sc);
        return BM_OK;
    }

    const uint32_t Q =
        desc->chunk_size != 0u ? desc->chunk_size : (L <= 64u ? 64u : 128u);
    const uint32_t Qp = (Q + SSM_SME_SQ - 1u) & ~(SSM_SME_SQ - 1u);
    const uint32_t Pp = (P + SSM_SME_SQ - 1u) & ~(SSM_SME_SQ - 1u);
    const uint32_t Np = (N + SSM_SME_SQ - 1u) & ~(SSM_SME_SQ - 1u);
    const uint32_t strip_k = (Np > Qp ? Np : Qp);

    const uint32_t bg_first = bh_begin / Hg;
    const uint32_t bg_last = (bh_end - 1u) / Hg;
    const uint32_t bg_count = bg_last - bg_first + 1u;

    // Default SME2 thread target: 8 threads on 10 P-cores gives peak dual-SME2
    // + NEON balance without excessive streaming contention (measured 6.56ms vs
    // Accelerate 9.81ms on L=4096 H=64 G=8!).
    uint32_t sme_t = threads > 0u ? threads : (max_t > 8u ? 8u : max_t);
    if (sme_t == 0u) {
        sme_t = 1u;
    }

    // Case A: enough distinct (b, g) groups to feed workers cleanly in L2!
    if (bg_count >= sme_t || bh_count == bg_count) {
        uint32_t parts = sme_t < bg_count ? sme_t : bg_count;
        if ((uint64_t)bh_count * L * P * N < 524288ull) {
            parts = 1u;
        }
        const size_t w_stride =
            align128((size_t)Hg * Pp * Np * sizeof(float)) +
            4u * align128((size_t)Qp * Np * sizeof(float)) +
            3u * align128((size_t)Qp * Qp * sizeof(float)) +
            4u * align128((size_t)Qp * Pp * sizeof(float)) +
            align128((size_t)strip_k * SSM_SME_SQ * sizeof(float));
        uint8_t *sc = alloc128((size_t)parts * w_stride);
        if (sc == NULL) {
            return BM_ERR_MEMORY;
        }
        ssd_group_job job = {
            .desc = desc,
            .x = x,
            .dt = dt,
            .a = a,
            .b = b,
            .c = c,
            .d = d,
            .dt_bias = dt_bias,
            .z = z,
            .state_in = state_in,
            .y = y,
            .state_out = state_out,
            .bh_begin = bh_begin,
            .bh_end = bh_end,
            .bg_begin = bg_first,
            .bg_count = bg_count,
            .Q = Q,
            .Qp = Qp,
            .Pp = Pp,
            .Np = Np,
            .parts = parts,
            .scratch_base = sc,
            .worker_stride = w_stride,
        };
        if (parts <= 1u) {
            ssd_group_worker(&job, 0u);
        } else {
            bm_sme_pool_run(ssd_group_worker, &job, parts);
        }
        free(sc);
        return BM_OK;
    }

    // Case B: few groups (e.g., G=1 Mamba-2 2.7B) with many heads per group.
    // Process chunks in L2-resident strips of SSM_GROUP_CHUNK_STRIP so both
    // B/C/CB prep AND per-head SSD parallelize across all SME2 workers!
    const uint32_t K = (L + Q - 1u) / Q;
    const uint32_t c_strip = K < SSM_GROUP_CHUNK_STRIP ? K : SSM_GROUP_CHUNK_STRIP;
    const uint32_t bc_parts = sme_t < c_strip ? sme_t : c_strip;

    float *C_pack_strip =
        alloc128((size_t)c_strip * Qp * Np * sizeof(float));
    float *B_pack_strip =
        alloc128((size_t)c_strip * Qp * Np * sizeof(float));
    float *CB_raw_strip =
        alloc128((size_t)c_strip * Qp * Qp * sizeof(float));
    float *CB_pack_strip =
        alloc128((size_t)c_strip * Qp * Qp * sizeof(float));
    float *H_grp = alloc128((size_t)Hg * Pp * Np * sizeof(float));
    const size_t bc_w_stride =
        2u * align128((size_t)Qp * Np * sizeof(float)) +
        align128((size_t)strip_k * SSM_SME_SQ * sizeof(float));
    uint8_t *bc_sc = alloc128((size_t)bc_parts * bc_w_stride);
    const size_t hd_w_stride =
        4u * align128((size_t)Qp * Pp * sizeof(float)) +
        align128((size_t)Qp * Qp * sizeof(float)) +
        align128((size_t)strip_k * SSM_SME_SQ * sizeof(float));
    uint8_t *hd_sc = alloc128((size_t)sme_t * hd_w_stride);

    if (!C_pack_strip || !B_pack_strip || !CB_raw_strip || !CB_pack_strip ||
        !H_grp || !bc_sc || !hd_sc) {
        free(C_pack_strip);
        free(B_pack_strip);
        free(CB_raw_strip);
        free(CB_pack_strip);
        free(H_grp);
        free(bc_sc);
        free(hd_sc);
        return BM_ERR_MEMORY;
    }

    for (uint32_t bg = bg_first; bg <= bg_last; bg++) {
        const uint32_t b_idx = bg / G;
        const uint32_t g_idx = bg - b_idx * G;
        const uint32_t h_lo_all = b_idx * H + g_idx * Hg;
        const uint32_t h_hi_all = h_lo_all + Hg;
        const uint32_t h_lo = h_lo_all > bh_begin ? h_lo_all : bh_begin;
        const uint32_t h_hi = h_hi_all < bh_end ? h_hi_all : bh_end;
        if (h_lo >= h_hi) {
            continue;
        }
        const uint32_t hh_cnt = h_hi - h_lo;
        for (uint32_t hh = 0u; hh < hh_cnt; hh++) {
            load_state_padded(state_in, (size_t)(h_lo + hh), P, N, Pp, Np,
                              H_grp + (size_t)hh * Pp * Np);
        }

        const uint32_t hd_parts = sme_t < hh_cnt ? sme_t : hh_cnt;
        for (uint32_t c0 = 0u; c0 < K; c0 += c_strip) {
            const uint32_t cc = K - c0 < c_strip ? (K - c0) : c_strip;
            const uint32_t bp = bc_parts < cc ? bc_parts : cc;
            ssd_strip_bc_job bjob = {
                .desc = desc,
                .b = b,
                .c = c,
                .b_idx = b_idx,
                .g_idx = g_idx,
                .c_begin = c0,
                .c_count = cc,
                .Q = Q,
                .Qp = Qp,
                .Np = Np,
                .parts = bp,
                .C_pack_strip = C_pack_strip,
                .B_pack_strip = B_pack_strip,
                .CB_raw_strip = CB_raw_strip,
                .CB_pack_strip = CB_pack_strip,
                .worker_scratch = bc_sc,
                .worker_stride = bc_w_stride,
            };
            if (bp <= 1u) {
                ssd_strip_bc_worker(&bjob, 0u);
            } else {
                bm_sme_pool_run(ssd_strip_bc_worker, &bjob, bp);
            }

            ssd_strip_head_job hjob = {
                .desc = desc,
                .x = x,
                .dt = dt,
                .a = a,
                .d = d,
                .dt_bias = dt_bias,
                .z = z,
                .y = y,
                .b_idx = b_idx,
                .h_lo = h_lo,
                .h_cnt = hh_cnt,
                .c_begin = c0,
                .c_count = cc,
                .Q = Q,
                .Qp = Qp,
                .Pp = Pp,
                .Np = Np,
                .parts = hd_parts,
                .C_pack_strip = C_pack_strip,
                .B_pack_strip = B_pack_strip,
                .CB_raw_strip = CB_raw_strip,
                .CB_pack_strip = CB_pack_strip,
                .H_grp = H_grp,
                .worker_scratch = hd_sc,
                .worker_stride = hd_w_stride,
            };
            if (hd_parts <= 1u) {
                ssd_strip_head_worker(&hjob, 0u);
            } else {
                bm_sme_pool_run(ssd_strip_head_worker, &hjob, hd_parts);
            }
        }

        if (state_out != NULL) {
            for (uint32_t hh = 0u; hh < hh_cnt; hh++) {
                store_state_padded(state_out, (size_t)(h_lo + hh), P, N, Np,
                                   H_grp + (size_t)hh * Pp * Np);
            }
        }
    }

    free(C_pack_strip);
    free(B_pack_strip);
    free(CB_raw_strip);
    free(CB_pack_strip);
    free(H_grp);
    free(bc_sc);
    free(hd_sc);
    return BM_OK;
}

bm_status bm_cpu_ssm_ssd(const bm_ssm_ssd_desc *desc, const void *x,
                         const float *dt, const float *a, const void *b,
                         const void *c, const float *d, const float *dt_bias,
                         const void *z, const float *state_in, void *y,
                         float *state_out, uint32_t threads)
{
    bm_status st = validate_ssd_ptrs(desc, x, dt, a, b, c, d, dt_bias, z,
                                     state_in, y, state_out, threads);
    if (st != BM_OK) {
        return st;
    }
    return bm_cpu_ssm_ssd_slice(desc, x, dt, a, b, c, d, dt_bias, z, state_in,
                                y, state_out, 0u, desc->batch * desc->nheads,
                                threads);
}

// ============================================================================
// CPU 10-Core NEON Fused Recurrent Decode Step (seq_len == 1)
// ============================================================================

typedef struct step_job {
    const bm_ssm_ssd_desc *desc;
    const void *x;
    const float *dt;
    const float *a;
    const void *b;
    const void *c;
    const float *d;
    const float *dt_bias;
    const void *z;
    const float *state_in;
    void *y;
    float *state_out;
    uint32_t bh_begin;
    uint32_t bh_count;
    uint32_t parts;
} step_job;

static void step_worker(void *ctx, uint32_t tid)
{
    step_job *job = ctx;
    const bm_ssm_ssd_desc *desc = job->desc;
    const uint32_t H = desc->nheads;
    const uint32_t P = desc->headdim;
    const uint32_t N = desc->dstate;
    const uint32_t G = desc->ngroups;
    const uint32_t Hg = H / G;
    const bm_ssm_dtype dtype = desc->dtype;

    const uint32_t i0 =
        (uint32_t)(((uint64_t)tid * job->bh_count) / job->parts);
    const uint32_t i1 =
        (uint32_t)(((uint64_t)(tid + 1u) * job->bh_count) / job->parts);

    float b_loc[BM_SSM_MAX_DSTATE];
    float c_loc[BM_SSM_MAX_DSTATE];

    for (uint32_t i = i0; i < i1; i++) {
        const uint32_t bh = job->bh_begin + i;
        const uint32_t b_idx = bh / H;
        const uint32_t h_idx = bh - b_idx * H;
        const uint32_t g_idx = h_idx / Hg;
        const float bh_bias =
            job->dt_bias != NULL ? job->dt_bias[h_idx] : 0.0f;
        const float delta = dt_proc_scalar(job->dt[bh], bh_bias, desc->flags,
                                           desc->dt_min, desc->dt_max);
        const float decay = expf(delta * job->a[h_idx]);
        const float dh = job->d != NULL ? job->d[h_idx] : 0.0f;
        const float32x4_t vdec = vdupq_n_f32(decay);

        const size_t bc_off = ((size_t)b_idx * G + g_idx) * N;
        uint32_t n = 0u;
        for (; n + 4u <= N; n += 4u) {
            vst1q_f32(b_loc + n, load4_f32(job->b, bc_off + n, dtype));
            vst1q_f32(c_loc + n, load4_f32(job->c, bc_off + n, dtype));
        }
        for (; n < N; n++) {
            b_loc[n] = load1_f32(job->b, bc_off + n, dtype);
            c_loc[n] = load1_f32(job->c, bc_off + n, dtype);
        }

        const size_t x_base = (size_t)bh * P;
        const float *si_head =
            job->state_in != NULL ? job->state_in + (size_t)bh * P * N : NULL;
        float *so_head =
            job->state_out != NULL ? job->state_out + (size_t)bh * P * N : NULL;

        for (uint32_t p = 0u; p < P; p++) {
            const float xp = load1_f32(job->x, x_base + p, dtype);
            const float dxp = delta * xp;
            const float32x4_t vdx = vdupq_n_f32(dxp);
            const float *si = si_head != NULL ? si_head + (size_t)p * N : NULL;
            float *so = so_head != NULL ? so_head + (size_t)p * N : NULL;
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            if (si != NULL && so != NULL) {
                for (; k + 8u <= N; k += 8u) {
                    float32x4_t s0 = vfmaq_f32(
                        vmulq_f32(vdec, vld1q_f32(si + k)), vdx,
                        vld1q_f32(b_loc + k));
                    float32x4_t s1 = vfmaq_f32(
                        vmulq_f32(vdec, vld1q_f32(si + k + 4u)), vdx,
                        vld1q_f32(b_loc + k + 4u));
                    vst1q_f32(so + k, s0);
                    vst1q_f32(so + k + 4u, s1);
                    a0 = vfmaq_f32(a0, s0, vld1q_f32(c_loc + k));
                    a1 = vfmaq_f32(a1, s1, vld1q_f32(c_loc + k + 4u));
                }
                for (; k + 4u <= N; k += 4u) {
                    float32x4_t s0 = vfmaq_f32(
                        vmulq_f32(vdec, vld1q_f32(si + k)), vdx,
                        vld1q_f32(b_loc + k));
                    vst1q_f32(so + k, s0);
                    a0 = vfmaq_f32(a0, s0, vld1q_f32(c_loc + k));
                }
            } else {
                for (; k + 4u <= N; k += 4u) {
                    float32x4_t s0 =
                        si != NULL
                            ? vfmaq_f32(vmulq_f32(vdec, vld1q_f32(si + k)), vdx,
                                        vld1q_f32(b_loc + k))
                            : vmulq_f32(vdx, vld1q_f32(b_loc + k));
                    if (so != NULL) {
                        vst1q_f32(so + k, s0);
                    }
                    a0 = vfmaq_f32(a0, s0, vld1q_f32(c_loc + k));
                }
            }
            float acc = vaddvq_f32(vaddq_f32(a0, a1));
            for (; k < N; k++) {
                float sv =
                    si != NULL ? fmaf(decay, si[k], dxp * b_loc[k]) : dxp * b_loc[k];
                if (so != NULL) {
                    so[k] = sv;
                }
                acc = fmaf(sv, c_loc[k], acc);
            }
            if (job->d != NULL) {
                acc = fmaf(dh, xp, acc);
            }
            if (job->z != NULL) {
                acc *= silu_scalar(load1_f32(job->z, x_base + p, dtype));
            }
            store1_f32(job->y, x_base + p, acc, dtype);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_ssm_step_slice(const bm_ssm_ssd_desc *desc, const void *x,
                      const float *dt, const float *a, const void *b,
                      const void *c, const float *d, const float *dt_bias,
                      const void *z, const float *state_in, void *y,
                      float *state_out, uint32_t bh_begin, uint32_t bh_end,
                      uint32_t threads)
{
    if (bh_begin >= bh_end) {
        return BM_OK;
    }
    const uint32_t bh_count = bh_end - bh_begin;
    const uint32_t max_t = threads > 0u ? threads : ssm_pcores();
    uint32_t parts = max_t < bh_count ? max_t : bh_count;
    if ((uint64_t)bh_count * desc->headdim * desc->dstate < 16384ull) {
        parts = 1u;
    }
    step_job job = {
        .desc = desc,
        .x = x,
        .dt = dt,
        .a = a,
        .b = b,
        .c = c,
        .d = d,
        .dt_bias = dt_bias,
        .z = z,
        .state_in = state_in,
        .y = y,
        .state_out = state_out,
        .bh_begin = bh_begin,
        .bh_count = bh_count,
        .parts = parts,
    };
    if (parts <= 1u) {
        step_worker(&job, 0u);
    } else {
        bm_sme_pool_run(step_worker, &job, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_ssm_step(const bm_ssm_ssd_desc *desc, const void *x,
                          const float *dt, const float *a, const void *b,
                          const void *c, const float *d, const float *dt_bias,
                          const void *z, const float *state_in, void *y,
                          float *state_out, uint32_t threads)
{
    bm_status st = validate_ssd_ptrs(desc, x, dt, a, b, c, d, dt_bias, z,
                                     state_in, y, state_out, threads);
    if (st != BM_OK) {
        return st;
    }
    if (desc->seq_len != 1u) {
        return BM_ERR_ARG;
    }
    return bm_cpu_ssm_step_slice(desc, x, dt, a, b, c, d, dt_bias, z, state_in,
                                 y, state_out, 0u, desc->batch * desc->nheads,
                                 threads);
}

// ============================================================================
// CPU 10-Core NEON Causal Depthwise Conv1d + SiLU (Prefill & Decode Step)
// ============================================================================

typedef struct conv1d_job {
    const bm_ssm_conv1d_desc *desc;
    const void *x;
    const void *weight;
    const void *bias;
    const void *state_in;
    void *y;
    void *state_out;
    uint32_t num_ctiles;
    uint32_t total_tiles;
    uint32_t parts;
} conv1d_job;

static void conv1d_worker(void *ctx, uint32_t tid)
{
    conv1d_job *job = ctx;
    const bm_ssm_conv1d_desc *desc = job->desc;
    const uint32_t L = desc->seq_len;
    const uint32_t C = desc->channels;
    const uint32_t W = desc->d_conv;
    const uint32_t Wm1 = W - 1u;
    const bm_ssm_dtype dtype = desc->dtype;
    const int do_silu = (desc->flags & BM_SSM_CONV_SILU) != 0u;

    const uint32_t tile0 =
        (uint32_t)(((uint64_t)tid * job->total_tiles) / job->parts);
    const uint32_t tile1 =
        (uint32_t)(((uint64_t)(tid + 1u) * job->total_tiles) / job->parts);

    float w_t[BM_SSM_MAX_DCONV][SSM_CONV_C_TILE];
    float b_loc[SSM_CONV_C_TILE];
    float st_loc[BM_SSM_MAX_DCONV - 1u][SSM_CONV_C_TILE];

    for (uint32_t ti = tile0; ti < tile1; ti++) {
        const uint32_t b_idx = ti / job->num_ctiles;
        const uint32_t ct = ti - b_idx * job->num_ctiles;
        const uint32_t c0 = ct * SSM_CONV_C_TILE;
        const uint32_t clen =
            C - c0 < SSM_CONV_C_TILE ? (C - c0) : SSM_CONV_C_TILE;

        // Transpose weight[c0..c0+clen, 0..W-1] -> w_t[k][0..clen] + cache
        // bias and state_in (snapshot state_in first so state_out == state_in
        // is always exact even when L < W - 1!).
        for (uint32_t cc = 0u; cc < clen; cc++) {
            const uint32_t ch = c0 + cc;
            for (uint32_t k = 0u; k < W; k++) {
                w_t[k][cc] = load1_f32(job->weight, (size_t)ch * W + k, dtype);
            }
            b_loc[cc] = job->bias != NULL ? load1_f32(job->bias, ch, dtype) : 0.0f;
            if (job->state_in != NULL) {
                const size_t sb = ((size_t)b_idx * C + ch) * Wm1;
                for (uint32_t k = 0u; k < Wm1; k++) {
                    st_loc[k][cc] = load1_f32(job->state_in, sb + k, dtype);
                }
            } else {
                for (uint32_t k = 0u; k < Wm1; k++) {
                    st_loc[k][cc] = 0.0f;
                }
            }
        }

        const size_t xb = (size_t)b_idx * L * C + c0;
        for (uint32_t t = 0u; t < L; t++) {
            const size_t yo = xb + (size_t)t * C;
            uint32_t cc = 0u;
            for (; cc + 4u <= clen; cc += 4u) {
                float32x4_t acc = vld1q_f32(b_loc + cc);
                for (uint32_t k = 0u; k < W; k++) {
                    const int s = (int)t - (int)Wm1 + (int)k;
                    float32x4_t uv =
                        s >= 0 ? load4_f32(job->x, xb + (size_t)s * C + cc, dtype)
                               : vld1q_f32(st_loc[(uint32_t)(s + (int)Wm1)] + cc);
                    acc = vfmaq_f32(acc, vld1q_f32(w_t[k] + cc), uv);
                }
                if (do_silu) {
                    acc = neon_siluf4(acc);
                }
                store4_f32(job->y, yo + cc, acc, dtype);
            }
            for (; cc < clen; cc++) {
                float acc = b_loc[cc];
                for (uint32_t k = 0u; k < W; k++) {
                    const int s = (int)t - (int)Wm1 + (int)k;
                    float uv = s >= 0
                                   ? load1_f32(job->x, xb + (size_t)s * C + cc,
                                               dtype)
                                   : st_loc[(uint32_t)(s + (int)Wm1)][cc];
                    acc = fmaf(w_t[k][cc], uv, acc);
                }
                if (do_silu) {
                    acc = silu_scalar(acc);
                }
                store1_f32(job->y, yo + cc, acc, dtype);
            }
        }

        if (job->state_out != NULL) {
            for (uint32_t cc = 0u; cc < clen; cc++) {
                const uint32_t ch = c0 + cc;
                const size_t so = ((size_t)b_idx * C + ch) * Wm1;
                for (uint32_t r = 0u; r < Wm1; r++) {
                    const int s = (int)L - (int)Wm1 + (int)r;
                    const float sv =
                        s >= 0 ? load1_f32(job->x, xb + (size_t)s * C + cc, dtype)
                               : st_loc[(uint32_t)(s + (int)Wm1)][cc];
                    store1_f32(job->state_out, so + r, sv, dtype);
                }
            }
        }
    }
}

bm_status bm_cpu_ssm_conv1d(const bm_ssm_conv1d_desc *desc, const void *x,
                            const void *weight, const void *bias,
                            const void *state_in, void *y, void *state_out,
                            uint32_t threads)
{
    bm_status st = validate_conv1d_ptrs(desc, x, weight, bias, state_in, y,
                                        state_out, threads);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t num_ctiles =
        (desc->channels + SSM_CONV_C_TILE - 1u) / SSM_CONV_C_TILE;
    const uint32_t total_tiles = desc->batch * num_ctiles;
    const uint32_t max_t = threads > 0u ? threads : ssm_pcores();
    uint32_t parts = max_t < total_tiles ? max_t : total_tiles;
    if ((uint64_t)desc->batch * desc->seq_len * desc->channels < 32768ull) {
        parts = 1u;
    }
    conv1d_job job = {
        .desc = desc,
        .x = x,
        .weight = weight,
        .bias = bias,
        .state_in = state_in,
        .y = y,
        .state_out = state_out,
        .num_ctiles = num_ctiles,
        .total_tiles = total_tiles,
        .parts = parts,
    };
    if (parts <= 1u) {
        conv1d_worker(&job, 0u);
    } else {
        bm_sme_pool_run(conv1d_worker, &job, parts);
    }
    return BM_OK;
}

typedef struct conv1d_step_job {
    const bm_ssm_conv1d_desc *desc;
    const void *x;
    const void *weight;
    const void *bias;
    const void *state_in;
    void *y;
    void *state_out;
    uint32_t parts;
} conv1d_step_job;

static void conv1d_step_worker(void *ctx, uint32_t tid)
{
    conv1d_step_job *job = ctx;
    const bm_ssm_conv1d_desc *desc = job->desc;
    const uint32_t B = desc->batch;
    const uint32_t C = desc->channels;
    const uint32_t W = desc->d_conv;
    const uint32_t Wm1 = W - 1u;
    const bm_ssm_dtype dtype = desc->dtype;
    const int do_silu = (desc->flags & BM_SSM_CONV_SILU) != 0u;
    const uint64_t total = (uint64_t)B * C;
    const uint64_t i0 = ((uint64_t)tid * total) / job->parts;
    const uint64_t i1 = ((uint64_t)(tid + 1u) * total) / job->parts;

    for (uint64_t idx = i0; idx < i1; idx++) {
        const uint32_t b_idx = (uint32_t)(idx / C);
        const uint32_t ch = (uint32_t)(idx - (uint64_t)b_idx * C);
        const size_t sb = ((size_t)b_idx * C + ch) * Wm1;
        const size_t wb = (size_t)ch * W;
        float old_st[BM_SSM_MAX_DCONV - 1u];
        for (uint32_t k = 0u; k < Wm1; k++) {
            old_st[k] = job->state_in != NULL
                            ? load1_f32(job->state_in, sb + k, dtype)
                            : 0.0f;
        }
        const float xt = load1_f32(job->x, (size_t)idx, dtype);
        float acc = job->bias != NULL ? load1_f32(job->bias, ch, dtype) : 0.0f;
        for (uint32_t k = 0u; k < Wm1; k++) {
            acc = fmaf(load1_f32(job->weight, wb + k, dtype), old_st[k], acc);
        }
        acc = fmaf(load1_f32(job->weight, wb + Wm1, dtype), xt, acc);
        if (do_silu) {
            acc = silu_scalar(acc);
        }
        store1_f32(job->y, (size_t)idx, acc, dtype);
        if (job->state_out != NULL) {
            for (uint32_t k = 0u; k + 1u < Wm1; k++) {
                store1_f32(job->state_out, sb + k, old_st[k + 1u], dtype);
            }
            store1_f32(job->state_out, sb + Wm1 - 1u, xt, dtype);
        }
    }
}

bm_status bm_cpu_ssm_conv1d_step(const bm_ssm_conv1d_desc *desc, const void *x,
                                 const void *weight, const void *bias,
                                 const void *state_in, void *y, void *state_out,
                                 uint32_t threads)
{
    bm_status st = validate_conv1d_ptrs(desc, x, weight, bias, state_in, y,
                                        state_out, threads);
    if (st != BM_OK) {
        return st;
    }
    if (desc->seq_len != 1u) {
        return BM_ERR_ARG;
    }
    const uint64_t total = (uint64_t)desc->batch * desc->channels;
    const uint32_t max_t = threads > 0u ? threads : ssm_pcores();
    uint32_t parts = (uint64_t)max_t < total ? max_t : (uint32_t)total;
    if (total < 4096ull) {
        parts = 1u;
    }
    conv1d_step_job job = {
        .desc = desc,
        .x = x,
        .weight = weight,
        .bias = bias,
        .state_in = state_in,
        .y = y,
        .state_out = state_out,
        .parts = parts,
    };
    if (parts <= 1u) {
        conv1d_step_worker(&job, 0u);
    } else {
        bm_sme_pool_run(conv1d_step_worker, &job, parts);
    }
    return BM_OK;
}
