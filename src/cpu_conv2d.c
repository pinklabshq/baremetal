// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/conv2d.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define CONV_SME_TILE 16u
#define CONV_SME_SQ 32u
#define CONV_SME_KC 1024u
#define CONV_IM2COL_STRIP 512u
#define CONV_MAX_THREADS 16u

static pthread_once_t g_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_pcores = 1u;

static void detect_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > CONV_MAX_THREADS) {
        cores = CONV_MAX_THREADS;
    }
    g_pcores = cores;
}

static uint32_t get_pcores(void)
{
    pthread_once(&g_pcores_once, detect_pcores);
    return g_pcores;
}

static int mul_size_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static void *alloc_aligned(size_t bytes)
{
    size_t n = bytes > 0u ? bytes : 128u;
    n = (n + 127u) & ~(size_t)127u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, n) != 0) {
        return NULL;
    }
    return p;
}

static bm_status ensure_buf(float **ptr, size_t *cap_elems, size_t need_elems)
{
    if (need_elems <= *cap_elems) {
        return BM_OK;
    }
    size_t bytes = 0u;
    if (mul_size_ovf(need_elems, sizeof(float), &bytes)) {
        return BM_ERR_RANGE;
    }
    float *p = alloc_aligned(bytes);
    if (p == NULL) {
        return BM_ERR_MEMORY;
    }
    free(*ptr);
    *ptr = p;
    *cap_elems = need_elems;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public descriptor validation and algorithm selection
// ---------------------------------------------------------------------------

bm_status bm_conv2d_desc_check(const bm_conv2d_desc *desc, uint32_t *ho_out,
                               uint32_t *wo_out)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n == 0u || desc->hi == 0u || desc->wi == 0u || desc->ci == 0u ||
        desc->co == 0u || desc->kh == 0u || desc->kw == 0u || desc->sh == 0u ||
        desc->sw == 0u || desc->dh == 0u || desc->dw == 0u ||
        desc->groups == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->ci % desc->groups != 0u || desc->co % desc->groups != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_CONV2D_F32 && desc->dtype != BM_CONV2D_F16) {
        return BM_ERR_ARG;
    }
    if (desc->act < BM_CONV2D_ACT_NONE || desc->act > BM_CONV2D_ACT_GELU) {
        return BM_ERR_ARG;
    }
    if (desc->has_bias != 0 && desc->has_bias != 1) {
        return BM_ERR_ARG;
    }

    uint64_t ekh = (uint64_t)(desc->kh - 1u) * (uint64_t)desc->dh + 1ull;
    uint64_t ekw = (uint64_t)(desc->kw - 1u) * (uint64_t)desc->dw + 1ull;
    uint64_t phi = (uint64_t)desc->hi + 2ull * (uint64_t)desc->ph;
    uint64_t pwi = (uint64_t)desc->wi + 2ull * (uint64_t)desc->pw;
    if (phi < ekh || pwi < ekw) {
        return BM_ERR_ARG;
    }

    uint64_t ho64 = (phi - ekh) / (uint64_t)desc->sh + 1ull;
    uint64_t wo64 = (pwi - ekw) / (uint64_t)desc->sw + 1ull;
    if (ho64 == 0ull || wo64 == 0ull || ho64 > UINT32_MAX ||
        wo64 > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)desc->n * ho64 > UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    size_t eb = desc->dtype == BM_CONV2D_F32 ? 4u : 2u;
    size_t tmp = 0u;
    // Input: n * hi * wi * ci * eb
    if (mul_size_ovf(desc->n, desc->hi, &tmp) ||
        mul_size_ovf(tmp, desc->wi, &tmp) ||
        mul_size_ovf(tmp, desc->ci, &tmp) || mul_size_ovf(tmp, eb, &tmp)) {
        return BM_ERR_RANGE;
    }
    // Weight: co * kh * kw * (ci / groups) * eb
    size_t ci_g = desc->ci / desc->groups;
    if (mul_size_ovf(desc->co, desc->kh, &tmp) ||
        mul_size_ovf(tmp, desc->kw, &tmp) || mul_size_ovf(tmp, ci_g, &tmp) ||
        mul_size_ovf(tmp, eb, &tmp)) {
        return BM_ERR_RANGE;
    }
    // Output: n * ho * wo * co * eb
    if (mul_size_ovf(desc->n, (size_t)ho64, &tmp) ||
        mul_size_ovf(tmp, (size_t)wo64, &tmp) ||
        mul_size_ovf(tmp, desc->co, &tmp) || mul_size_ovf(tmp, eb, &tmp)) {
        return BM_ERR_RANGE;
    }
    // Bias: co * eb
    if (mul_size_ovf(desc->co, eb, &tmp)) {
        return BM_ERR_RANGE;
    }

    if (ho_out != NULL) {
        *ho_out = (uint32_t)ho64;
    }
    if (wo_out != NULL) {
        *wo_out = (uint32_t)wo64;
    }
    return BM_OK;
}

bm_conv2d_algo bm_conv2d_select_algo(const bm_conv2d_desc *desc)
{
    uint32_t ho = 0u, wo = 0u;
    if (bm_conv2d_desc_check(desc, &ho, &wo) != BM_OK) {
        return BM_CONV2D_ALGO_IMPLICIT_GEMM;
    }
    if (desc->kh == 1u && desc->kw == 1u && desc->sh == 1u && desc->sw == 1u &&
        desc->ph == 0u && desc->pw == 0u && desc->groups == 1u) {
        return BM_CONV2D_ALGO_DIRECT_1X1;
    }
    if (desc->groups == desc->ci && desc->ci == desc->co &&
        (desc->groups > 1u || desc->kh > 1u || desc->kw > 1u)) {
        return BM_CONV2D_ALGO_DEPTHWISE;
    }
    if (desc->kh == 3u && desc->kw == 3u && desc->sh == 1u && desc->sw == 1u &&
        desc->dh == 1u && desc->dw == 1u && desc->groups == 1u &&
        desc->ci >= 16u && desc->co >= 16u && ho >= 4u && wo >= 4u) {
        return BM_CONV2D_ALGO_WINOGRAD_2X2;
    }
    return BM_CONV2D_ALGO_IMPLICIT_GEMM;
}

// ---------------------------------------------------------------------------
// Normal-mode FP16 conversions and overflow-free NEON / scalar activations
// ---------------------------------------------------------------------------

static inline float f16_u16_to_f32(uint16_t bits)
{
    float16_t h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static inline uint16_t f32_to_f16_u16(float v)
{
    float16_t h = (float16_t)v;
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

static inline float32x4_t load4_as_f32(const void *base, size_t idx,
                                       bm_conv2d_dtype dtype)
{
    if (dtype == BM_CONV2D_F32) {
        return vld1q_f32((const float *)base + idx);
    }
    float16x4_t h = vld1_f16((const float16_t *)base + idx);
    return vcvt_f32_f16(h);
}

static inline void store4_from_f32(void *base, size_t idx, float32x4_t v,
                                   bm_conv2d_dtype dtype)
{
    if (dtype == BM_CONV2D_F32) {
        vst1q_f32((float *)base + idx, v);
    } else {
        vst1_f16((float16_t *)base + idx, vcvt_f16_f32(v));
    }
}

static inline float load1_as_f32(const void *base, size_t idx,
                                 bm_conv2d_dtype dtype)
{
    if (dtype == BM_CONV2D_F32) {
        return ((const float *)base)[idx];
    }
    return f16_u16_to_f32(((const uint16_t *)base)[idx]);
}

static inline void store1_from_f32(void *base, size_t idx, float v,
                                   bm_conv2d_dtype dtype)
{
    if (dtype == BM_CONV2D_F32) {
        ((float *)base)[idx] = v;
    } else {
        ((uint16_t *)base)[idx] = f32_to_f16_u16(v);
    }
}

// Cody-Waite range reduction + degree-6 Estrin polynomial (<= 1 ULP).
static inline float32x4_t neon_expf4(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-104.0f);
    const float32x4_t hi = vdupq_n_f32(88.72283935546875f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);

    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);

    float32x4_t n = vrndnq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r = vfmsq_f32(x, n, ln2_hi);
    r = vfmsq_f32(r, n, ln2_lo);

    const float32x4_t c1 = vdupq_n_f32(1.0f);
    const float32x4_t c2 = vdupq_n_f32(0.5f);
    const float32x4_t c3 = vdupq_n_f32(0.1666666716337204f);
    const float32x4_t c4 = vdupq_n_f32(0.0416666641831398f);
    const float32x4_t c5 = vdupq_n_f32(0.0083333672955632f);
    const float32x4_t c6 = vdupq_n_f32(0.0013889660825953f);

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p01 = vfmaq_f32(c1, r, c1);
    float32x4_t p23 = vfmaq_f32(c2, r, c3);
    float32x4_t p45 = vfmaq_f32(c4, r, c5);
    float32x4_t poly = vfmaq_f32(p45, r2, c6);
    poly = vfmaq_f32(p23, r2, poly);
    poly = vfmaq_f32(p01, r2, poly);

    int32x4_t ni = vcvtq_s32_f32(n);
    int32x4_t n1 = vshrq_n_s32(ni, 1);
    int32x4_t n2 = vsubq_s32(ni, n1);
    float32x4_t s1 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
    return vmulq_f32(vmulq_f32(poly, s1), s2);
}

static inline float32x4_t apply_act4(float32x4_t x, bm_conv2d_act act)
{
    if (act == BM_CONV2D_ACT_NONE) {
        return x;
    }
    if (act == BM_CONV2D_ACT_RELU) {
        return vmaxq_f32(x, vdupq_n_f32(0.0f));
    }
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    if (act == BM_CONV2D_ACT_SILU) {
        float32x4_t e = neon_expf4(vnegq_f32(vabsq_f32(x)));
        float32x4_t denom = vaddq_f32(one, e);
        float32x4_t ypos = vdivq_f32(x, denom);
        float32x4_t yneg = vdivq_f32(vmulq_f32(x, e), denom);
        return vbslq_f32(vcgeq_f32(x, zero), ypos, yneg);
    }
    // GELU: 0.5 * x * (1 + tanh(u)) = x / (1 + exp(-2*u))
    const float32x4_t k_sqrt2pi = vdupq_n_f32(0.7978845608028654f);
    const float32x4_t k_c = vdupq_n_f32(0.044715f);
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t u = vmulq_f32(k_sqrt2pi, vfmaq_f32(x, k_c, vmulq_f32(x2, x)));
    float32x4_t neg2absu = vmulq_f32(vdupq_n_f32(-2.0f), vabsq_f32(u));
    float32x4_t e = neon_expf4(neg2absu);
    float32x4_t denom = vaddq_f32(one, e);
    float32x4_t ypos = vdivq_f32(x, denom);
    float32x4_t yneg = vdivq_f32(vmulq_f32(x, e), denom);
    return vbslq_f32(vcgeq_f32(u, zero), ypos, yneg);
}

static inline float apply_act1(float x, bm_conv2d_act act)
{
    if (act == BM_CONV2D_ACT_NONE) {
        return x;
    }
    if (act == BM_CONV2D_ACT_RELU) {
        return x > 0.0f ? x : 0.0f;
    }
    if (act == BM_CONV2D_ACT_SILU) {
        float e = expf(-fabsf(x));
        return x >= 0.0f ? x / (1.0f + e) : (x * e) / (1.0f + e);
    }
    float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    float e = expf(-2.0f * fabsf(u));
    return u >= 0.0f ? x / (1.0f + e) : (x * e) / (1.0f + e);
}

// ---------------------------------------------------------------------------
// Streaming SME2 FMOPA micro-kernel with pre-packed 32-column B panels
// ---------------------------------------------------------------------------

#define CONV_SQ_STEP(a0, a1, b0, b1)                                           \
    do {                                                                       \
        svmopa_za32_f32_m(0, all, all, a0, b0);                                \
        svmopa_za32_f32_m(1, all, all, a0, b1);                                \
        svmopa_za32_f32_m(2, all, all, a1, b0);                                \
        svmopa_za32_f32_m(3, all, all, a1, b1);                                \
    } while (0)

#define CONV_SQ_PAIR(zn, zm)                                                   \
    do {                                                                       \
        CONV_SQ_STEP(svget4(zn, 0), svget4(zn, 1), svget4(zm, 0),              \
                     svget4(zm, 1));                                           \
        CONV_SQ_STEP(svget4(zn, 2), svget4(zn, 3), svget4(zm, 2),              \
                     svget4(zm, 3));                                           \
    } while (0)

static inline __attribute__((always_inline)) void
pack_a_stream(const float *a, size_t lda, uint32_t rows, size_t p0, size_t kc,
              float *out) __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const float *base = a + p0;
    size_t q = 0u;
    if (rows == CONV_SME_SQ) {
        size_t kc32 = kc & ~(size_t)(CONV_SME_SQ - 1u);
        for (; q < kc32; q += CONV_SME_SQ) {
            for (uint32_t r = 0u; r < CONV_SME_TILE; r++) {
                const float *row = base + (size_t)r * lda + q;
                svld1_hor_za32(0, r, all, row);
                svld1_hor_za32(1, r, all, row + CONV_SME_TILE);
            }
            for (uint32_t r = 0u; r < CONV_SME_TILE; r++) {
                const float *row = base + (size_t)(r + CONV_SME_TILE) * lda + q;
                svld1_hor_za32(2, r, all, row);
                svld1_hor_za32(3, r, all, row + CONV_SME_TILE);
            }
            float *d0 = out + q * CONV_SME_SQ;
            for (uint32_t c = 0u; c < CONV_SME_TILE; c++) {
                svst1_ver_za32(0, c, all, d0 + c * CONV_SME_SQ);
                svst1_ver_za32(2, c, all, d0 + c * CONV_SME_SQ + CONV_SME_TILE);
            }
            float *d1 = out + (q + CONV_SME_TILE) * CONV_SME_SQ;
            for (uint32_t c = 0u; c < CONV_SME_TILE; c++) {
                svst1_ver_za32(1, c, all, d1 + c * CONV_SME_SQ);
                svst1_ver_za32(3, c, all, d1 + c * CONV_SME_SQ + CONV_SME_TILE);
            }
        }
    }
    for (; q < kc; q += CONV_SME_TILE) {
        const svbool_t cols = svwhilelt_b32_u64(q, kc);
        const size_t steps = kc - q < CONV_SME_TILE ? kc - q : CONV_SME_TILE;
        for (uint32_t g = 0u; g < CONV_SME_SQ; g += CONV_SME_TILE) {
            for (uint32_t r = 0u; r < CONV_SME_TILE; r++) {
                uint32_t row = g + r;
                if (row < rows) {
                    svld1_hor_za32(0, r, cols, base + (size_t)row * lda + q);
                } else {
                    svld1_hor_za32(0, r, svpfalse_b(), base);
                }
            }
            for (uint32_t c = 0u; c < steps; c++) {
                svst1_ver_za32(0, c, all, out + (q + c) * CONV_SME_SQ + g);
            }
        }
    }
}

static inline __attribute__((always_inline)) void
square_block_stream(const float *ap, const float *bp, float *c, size_t ldc,
                    uint32_t rows, size_t cols, size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svbool_t left = svwhilelt_b32_u64(0u, cols);
    const svbool_t right = svwhilelt_b32_u64(CONV_SME_TILE, cols);
    if (accumulate) {
        if (rows < CONV_SME_SQ) {
            svzero_za();
        }
        uint32_t top = rows < CONV_SME_TILE ? rows : CONV_SME_TILE;
        const float *row = c;
        for (uint32_t r = 0u; r < top; r++) {
            svld1_hor_za32(0, r, left, row);
            svld1_hor_za32(1, r, right, row + CONV_SME_TILE);
            row += ldc;
        }
        for (uint32_t r = 0u; r + CONV_SME_TILE < rows; r++) {
            svld1_hor_za32(2, r, left, row);
            svld1_hor_za32(3, r, right, row + CONV_SME_TILE);
            row += ldc;
        }
    } else {
        svzero_za();
    }

    const svcount_t full = svptrue_c32();
    size_t p = 0u;
    if (kc >= 4u) {
        svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
        svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
        for (; p + 6u <= kc; p += 4u) {
            svfloat32x4_t zn1 =
                svld1_f32_x4(full, ap + (p + 2u) * CONV_SME_SQ);
            svfloat32x4_t zm1 =
                svld1_f32_x4(full, bp + (p + 2u) * CONV_SME_SQ);
            CONV_SQ_PAIR(zn0, zm0);
            zn0 = svld1_f32_x4(full, ap + (p + 4u) * CONV_SME_SQ);
            zm0 = svld1_f32_x4(full, bp + (p + 4u) * CONV_SME_SQ);
            CONV_SQ_PAIR(zn1, zm1);
        }
        CONV_SQ_PAIR(zn0, zm0);
        p += 2u;
    }
    for (; p < kc; p++) {
        svfloat32x2_t zn = svld1_f32_x2(full, ap + p * CONV_SME_SQ);
        svfloat32x2_t zm = svld1_f32_x2(full, bp + p * CONV_SME_SQ);
        CONV_SQ_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
                     svget2(zm, 1));
    }

    uint32_t top = rows < CONV_SME_TILE ? rows : CONV_SME_TILE;
    float *row = c;
    for (uint32_t r = 0u; r < top; r++) {
        svst1_hor_za32(0, r, left, row);
        svst1_hor_za32(1, r, right, row + CONV_SME_TILE);
        row += ldc;
    }
    for (uint32_t r = 0u; r + CONV_SME_TILE < rows; r++) {
        svst1_hor_za32(2, r, left, row);
        svst1_hor_za32(3, r, right, row + CONV_SME_TILE);
        row += ldc;
    }
}

// Multiplies slices [s_begin, s_end): M[a] = V[a] * U_pack[a] inside ONE
// single streaming-mode entry. U_pack[a] is pre-packed as [nb][K][32] where
// nb = ceil(N / 32). a_pack holds at least min(K, CONV_SME_KC) * 32 floats.
__arm_locally_streaming __arm_new("za")
static void sme_gemm_packed_b_slices(const float *V, const float *U_pack,
                                     float *M_out, float *a_pack,
                                     uint32_t s_begin, uint32_t s_end, size_t M,
                                     size_t N, size_t K)
{
    const size_t nb = (N + CONV_SME_SQ - 1u) / CONV_SME_SQ;
    const size_t v_slice = M * K;
    const size_t u_slice = nb * K * CONV_SME_SQ;
    const size_t m_slice = M * N;
    for (uint32_t s = s_begin; s < s_end; s++) {
        const float *A = V + (size_t)s * v_slice;
        const float *Bp = U_pack + (size_t)s * u_slice;
        float *C = M_out + (size_t)s * m_slice;
        for (size_t p0 = 0u; p0 < K; p0 += CONV_SME_KC) {
            size_t kc = K - p0 < CONV_SME_KC ? K - p0 : CONV_SME_KC;
            int acc = p0 > 0u ? 1 : 0;
            for (size_t i0 = 0u; i0 < M; i0 += CONV_SME_SQ) {
                uint32_t rows =
                    (uint32_t)(M - i0 < CONV_SME_SQ ? M - i0 : CONV_SME_SQ);
                pack_a_stream(A + i0 * K, K, rows, p0, kc, a_pack);
                for (size_t jb = 0u; jb < nb; jb++) {
                    size_t j0 = jb * CONV_SME_SQ;
                    size_t cols =
                        N - j0 < CONV_SME_SQ ? N - j0 : CONV_SME_SQ;
                    const float *bblk =
                        Bp + (jb * K + p0) * CONV_SME_SQ;
                    square_block_stream(a_pack, bblk, C + i0 * N + j0, N, rows,
                                        cols, kc, acc);
                }
            }
        }
    }
}

// Single-slice pre-packed-B SME2 GEMM over a row sub-range [m0, m1) of A/C.
__arm_locally_streaming __arm_new("za")
static void sme_gemm_packed_b_rows(const float *A, const float *Bp, float *C,
                                   float *a_pack, size_t m0, size_t m1,
                                   size_t N, size_t K)
{
    const size_t nb = (N + CONV_SME_SQ - 1u) / CONV_SME_SQ;
    for (size_t p0 = 0u; p0 < K; p0 += CONV_SME_KC) {
        size_t kc = K - p0 < CONV_SME_KC ? K - p0 : CONV_SME_KC;
        int acc = p0 > 0u ? 1 : 0;
        for (size_t i0 = m0; i0 < m1; i0 += CONV_SME_SQ) {
            uint32_t rows =
                (uint32_t)(m1 - i0 < CONV_SME_SQ ? m1 - i0 : CONV_SME_SQ);
            pack_a_stream(A + i0 * K, K, rows, p0, kc, a_pack);
            for (size_t jb = 0u; jb < nb; jb++) {
                size_t j0 = jb * CONV_SME_SQ;
                size_t cols = N - j0 < CONV_SME_SQ ? N - j0 : CONV_SME_SQ;
                const float *bblk = Bp + (jb * K + p0) * CONV_SME_SQ;
                square_block_stream(a_pack, bblk, C + i0 * N + j0, N, rows,
                                    cols, kc, acc);
            }
        }
    }
}

// Normal-mode NEON fallback when SME2 is absent.
static void neon_gemm_packed_b(const float *A, const float *Bp, float *C,
                               size_t m0, size_t m1, size_t N, size_t K)
{
    const size_t nb = (N + CONV_SME_SQ - 1u) / CONV_SME_SQ;
    for (size_t i = m0; i < m1; i++) {
        const float *ar = A + i * K;
        float *cr = C + i * N;
        for (size_t jb = 0u; jb < nb; jb++) {
            size_t j0 = jb * CONV_SME_SQ;
            size_t cols = N - j0 < CONV_SME_SQ ? N - j0 : CONV_SME_SQ;
            const float *bblk = Bp + jb * K * CONV_SME_SQ;
            float acc[CONV_SME_SQ];
            memset(acc, 0, sizeof acc);
            for (size_t k = 0u; k < K; k++) {
                float32x4_t av = vdupq_n_f32(ar[k]);
                const float *bk = bblk + k * CONV_SME_SQ;
                for (size_t c = 0u; c < CONV_SME_SQ; c += 4u) {
                    float32x4_t s = vld1q_f32(acc + c);
                    s = vfmaq_f32(s, av, vld1q_f32(bk + c));
                    vst1q_f32(acc + c, s);
                }
            }
            memcpy(cr + j0, acc, cols * sizeof(float));
        }
    }
}

// ---------------------------------------------------------------------------
// Weight packing helpers (normal-mode C / NEON)
// ---------------------------------------------------------------------------

// Packs OHWI weights [Co, Kh, Kw, Ci_g] for one group (or whole Co when g=1)
// into SME2 32-column panel layout [nb][KK][32] where KK = Kh * Kw * Ci_g.
static void pack_weights_gemm(const void *w_ohwi, bm_conv2d_dtype dtype,
                              uint32_t co_base, uint32_t co_g, size_t kk,
                              float *dst)
{
    const size_t nb = ((size_t)co_g + CONV_SME_SQ - 1u) / CONV_SME_SQ;
    memset(dst, 0, nb * kk * CONV_SME_SQ * sizeof(float));
    for (uint32_t co = 0u; co < co_g; co++) {
        size_t jb = co / CONV_SME_SQ;
        size_t lc = co % CONV_SME_SQ;
        float *panel = dst + jb * kk * CONV_SME_SQ + lc;
        size_t src_base = (size_t)(co_base + co) * kk;
        if (dtype == BM_CONV2D_F32) {
            const float *src = (const float *)w_ohwi + src_base;
            for (size_t k = 0u; k < kk; k++) {
                panel[k * CONV_SME_SQ] = src[k];
            }
        } else {
            const uint16_t *src = (const uint16_t *)w_ohwi + src_base;
            for (size_t k = 0u; k < kk; k++) {
                panel[k * CONV_SME_SQ] = f16_u16_to_f32(src[k]);
            }
        }
    }
}

// Packs depthwise OHWI weights [C, Kh, Kw, 1] into [Kh * Kw, C] float32.
static void pack_weights_dw(const void *w_ohwi, bm_conv2d_dtype dtype,
                            uint32_t c_cnt, uint32_t kh, uint32_t kw,
                            float *dst)
{
    size_t k2 = (size_t)kh * kw;
    for (uint32_t c = 0u; c < c_cnt; c++) {
        size_t sbase = (size_t)c * k2;
        for (size_t k = 0u; k < k2; k++) {
            dst[k * c_cnt + c] = load1_as_f32(w_ohwi, sbase + k, dtype);
        }
    }
}

// Winograd F(2x2, 3x3) filter transform: OHWI [Co, 3, 3, Ci] ->
// pre-packed SME2 panels U_pack[16][nb][Ci][32].
static void pack_weights_wino2(const void *w_ohwi, bm_conv2d_dtype dtype,
                               uint32_t ci, uint32_t co, float *u_pack)
{
    const size_t nb = ((size_t)co + CONV_SME_SQ - 1u) / CONV_SME_SQ;
    const size_t slice_el = nb * ci * CONV_SME_SQ;
    memset(u_pack, 0, 16u * slice_el * sizeof(float));
    for (uint32_t o = 0u; o < co; o++) {
        size_t jb = o / CONV_SME_SQ;
        size_t lc = o % CONV_SME_SQ;
        size_t joff = jb * ci * CONV_SME_SQ;
        for (uint32_t i = 0u; i < ci; i++) {
            float g[3][3];
            for (uint32_t r = 0u; r < 3u; r++) {
                for (uint32_t c = 0u; c < 3u; c++) {
                    size_t idx = (((size_t)o * 3u + r) * 3u + c) * ci + i;
                    g[r][c] = load1_as_f32(w_ohwi, idx, dtype);
                }
            }
            float t[4][3];
            for (uint32_t c = 0u; c < 3u; c++) {
                float s = g[0][c] + g[2][c];
                t[0][c] = g[0][c];
                t[1][c] = 0.5f * (s + g[1][c]);
                t[2][c] = 0.5f * (s - g[1][c]);
                t[3][c] = g[2][c];
            }
            size_t off = joff + (size_t)i * CONV_SME_SQ + lc;
            for (uint32_t r = 0u; r < 4u; r++) {
                float s = t[r][0] + t[r][2];
                u_pack[(r * 4u + 0u) * slice_el + off] = t[r][0];
                u_pack[(r * 4u + 1u) * slice_el + off] = 0.5f * (s + t[r][1]);
                u_pack[(r * 4u + 2u) * slice_el + off] = 0.5f * (s - t[r][1]);
                u_pack[(r * 4u + 3u) * slice_el + off] = t[r][2];
            }
        }
    }
}

// Winograd F(4x4, 3x3) filter transform: OHWI [Co, 3, 3, Ci] ->
// pre-packed SME2 panels U_pack[36][nb][Ci][32].
static void pack_weights_wino4(const void *w_ohwi, bm_conv2d_dtype dtype,
                               uint32_t ci, uint32_t co, float *u_pack)
{
    const size_t nb = ((size_t)co + CONV_SME_SQ - 1u) / CONV_SME_SQ;
    const size_t slice_el = nb * ci * CONV_SME_SQ;
    memset(u_pack, 0, 36u * slice_el * sizeof(float));
    for (uint32_t o = 0u; o < co; o++) {
        size_t jb = o / CONV_SME_SQ;
        size_t lc = o % CONV_SME_SQ;
        size_t joff = jb * ci * CONV_SME_SQ;
        for (uint32_t i = 0u; i < ci; i++) {
            float g[3][3];
            for (uint32_t r = 0u; r < 3u; r++) {
                for (uint32_t c = 0u; c < 3u; c++) {
                    size_t idx = (((size_t)o * 3u + r) * 3u + c) * ci + i;
                    g[r][c] = load1_as_f32(w_ohwi, idx, dtype);
                }
            }
            float t[6][3];
            for (uint32_t c = 0u; c < 3u; c++) {
                float g0 = g[0][c], g1 = g[1][c], g2 = g[2][c];
                float t0 = -g0 - g2;
                float t1 = (1.0f / 24.0f) * g0 + (1.0f / 6.0f) * g2;
                float t2 = (1.0f / 12.0f) * g1;
                t[0][c] = 0.25f * g0;
                t[1][c] = (1.0f / 6.0f) * (t0 - g1);
                t[2][c] = (1.0f / 6.0f) * (t0 + g1);
                t[3][c] = t1 + t2;
                t[4][c] = t1 - t2;
                t[5][c] = g2;
            }
            size_t off = joff + (size_t)i * CONV_SME_SQ + lc;
            for (uint32_t r = 0u; r < 6u; r++) {
                float g0 = t[r][0], g1 = t[r][1], g2 = t[r][2];
                float s0 = -g0 - g2;
                float s1 = (1.0f / 24.0f) * g0 + (1.0f / 6.0f) * g2;
                float s2 = (1.0f / 12.0f) * g1;
                u_pack[(r * 6u + 0u) * slice_el + off] = 0.25f * g0;
                u_pack[(r * 6u + 1u) * slice_el + off] =
                    (1.0f / 6.0f) * (s0 - g1);
                u_pack[(r * 6u + 2u) * slice_el + off] =
                    (1.0f / 6.0f) * (s0 + g1);
                u_pack[(r * 6u + 3u) * slice_el + off] = s1 + s2;
                u_pack[(r * 6u + 4u) * slice_el + off] = s1 - s2;
                u_pack[(r * 6u + 5u) * slice_el + off] = g2;
            }
        }
    }
}

static void convert_bias_f32(const void *bias, bm_conv2d_dtype dtype,
                             uint32_t co, float *dst)
{
    if (dtype == BM_CONV2D_F32) {
        memcpy(dst, bias, (size_t)co * sizeof(float));
    } else {
        const uint16_t *src = (const uint16_t *)bias;
        for (uint32_t c = 0u; c < co; c++) {
            dst[c] = f16_u16_to_f32(src[c]);
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Plan Structure
// ---------------------------------------------------------------------------

typedef enum cpu_exec_path {
    CPU_PATH_DIRECT_1X1 = 0,
    CPU_PATH_DEPTHWISE = 1,
    CPU_PATH_WINO2 = 2,
    CPU_PATH_WINO4 = 3,
    CPU_PATH_IM2COL = 4,
} cpu_exec_path;

struct bm_cpu_conv2d {
    bm_conv2d_desc desc;
    uint32_t ho;
    uint32_t wo;
    uint32_t threads;
    bm_conv2d_algo forced_algo;
    cpu_exec_path path;
    int has_sme;

    pthread_mutex_t lock;

    // Cached weights & bias (from bm_cpu_conv2d_set_weights)
    int has_cached_w;
    const void *cached_w_ptr;
    const void *cached_b_ptr;
    float *w_pack;
    size_t w_pack_cap;
    float *b_f32;
    size_t b_f32_cap;

    // Dynamic weights & bias scratch (when caller passes uncached pointer)
    float *dyn_w_pack;
    size_t dyn_w_cap;
    float *dyn_b_f32;
    size_t dyn_b_cap;

    // Execution scratch buffers
    float *v_buf;
    size_t v_cap;
    float *m_buf;
    size_t m_cap;
    float *a_pack[2];
    size_t a_pack_cap[2];
    uint32_t *ty_list;
    size_t ty_cap;
};

static inline void copy_f32_block(float *dst, const float *src, uint32_t cn)
{
    if (cn == 32u) {
        vst1q_f32(dst + 0u, vld1q_f32(src + 0u));
        vst1q_f32(dst + 4u, vld1q_f32(src + 4u));
        vst1q_f32(dst + 8u, vld1q_f32(src + 8u));
        vst1q_f32(dst + 12u, vld1q_f32(src + 12u));
        vst1q_f32(dst + 16u, vld1q_f32(src + 16u));
        vst1q_f32(dst + 20u, vld1q_f32(src + 20u));
        vst1q_f32(dst + 24u, vld1q_f32(src + 24u));
        vst1q_f32(dst + 28u, vld1q_f32(src + 28u));
    } else {
        memcpy(dst, src, (size_t)cn * sizeof(float));
    }
}

static cpu_exec_path pick_cpu_path(const bm_conv2d_desc *d, uint32_t ho,
                                   uint32_t wo, bm_conv2d_algo algo)
{
    bm_conv2d_algo a =
        algo == BM_CONV2D_ALGO_AUTO ? bm_conv2d_select_algo(d) : algo;
    if (a == BM_CONV2D_ALGO_DIRECT_1X1) {
        return CPU_PATH_DIRECT_1X1;
    }
    if (a == BM_CONV2D_ALGO_DEPTHWISE) {
        return CPU_PATH_DEPTHWISE;
    }
    if (a == BM_CONV2D_ALGO_WINOGRAD_2X2) {
        // Explicit WINOGRAD_2X2 forces F(2x2, 3x3) (exact powers of 2).
        // Under AUTO, promote medium/large shapes to strict-FP32 F(4x4, 3x3).
        if (algo == BM_CONV2D_ALGO_AUTO && ho >= 24u && wo >= 24u &&
            d->ci >= 64u && d->co >= 64u) {
            return CPU_PATH_WINO4;
        }
        return CPU_PATH_WINO2;
    }
    return CPU_PATH_IM2COL;
}

static size_t packed_w_elems(const bm_conv2d_desc *d, cpu_exec_path path)
{
    if (path == CPU_PATH_DEPTHWISE) {
        return (size_t)d->kh * d->kw * d->ci;
    }
    if (path == CPU_PATH_WINO2 || path == CPU_PATH_WINO4) {
        size_t slices = path == CPU_PATH_WINO4 ? 36u : 16u;
        size_t nb = ((size_t)d->co + CONV_SME_SQ - 1u) / CONV_SME_SQ;
        return slices * nb * d->ci * CONV_SME_SQ;
    }
    // DIRECT_1X1 or IM2COL (per-group packed panels)
    size_t ci_g = d->ci / d->groups;
    size_t co_g = d->co / d->groups;
    size_t kk = (size_t)d->kh * d->kw * ci_g;
    size_t nb = (co_g + CONV_SME_SQ - 1u) / CONV_SME_SQ;
    return (size_t)d->groups * nb * kk * CONV_SME_SQ;
}

static void pack_weights_for_path(const bm_conv2d_desc *d, cpu_exec_path path,
                                  const void *weight, float *dst)
{
    if (path == CPU_PATH_DEPTHWISE) {
        pack_weights_dw(weight, d->dtype, d->ci, d->kh, d->kw, dst);
        return;
    }
    if (path == CPU_PATH_WINO2) {
        pack_weights_wino2(weight, d->dtype, d->ci, d->co, dst);
        return;
    }
    if (path == CPU_PATH_WINO4) {
        pack_weights_wino4(weight, d->dtype, d->ci, d->co, dst);
        return;
    }
    size_t ci_g = d->ci / d->groups;
    uint32_t co_g = d->co / d->groups;
    size_t kk = (size_t)d->kh * d->kw * ci_g;
    size_t nb = ((size_t)co_g + CONV_SME_SQ - 1u) / CONV_SME_SQ;
    size_t grp_stride = nb * kk * CONV_SME_SQ;
    for (uint32_t g = 0u; g < d->groups; g++) {
        pack_weights_gemm(weight, d->dtype, g * co_g, co_g, kk,
                          dst + (size_t)g * grp_stride);
    }
}

static uint32_t choose_neon_parts(uint32_t req_threads, uint32_t items,
                                  size_t work_elems)
{
    if (items <= 1u || req_threads == 1u) {
        return 1u;
    }
    uint32_t p = req_threads == 0u ? get_pcores() : req_threads;
    if (p > CONV_MAX_THREADS) {
        p = CONV_MAX_THREADS;
    }
    if (req_threads == 0u) {
        if (work_elems < 16384u) {
            p = 1u;
        } else if (work_elems < 131072u && p > 4u) {
            p = 4u;
        }
    }
    if (p > items) {
        p = items;
    }
    return p > 0u ? p : 1u;
}

static uint32_t choose_sme_parts(uint32_t req_threads, uint32_t max_parts)
{
    if (req_threads == 1u || max_parts <= 1u) {
        return 1u;
    }
    return max_parts < 2u ? max_parts : 2u;
}

// ---------------------------------------------------------------------------
// Path 1: Normal-mode 10-core NEON Depthwise Convolution
// ---------------------------------------------------------------------------

typedef struct dw_job {
    const bm_conv2d_desc *d;
    uint32_t ho, wo;
    const void *in;
    const float *w_dw;
    const float *bias;
    void *out;
    uint32_t row_start, row_count;
    uint32_t nparts;
} dw_job;

static void dw_neon_part(void *vc, uint32_t idx)
{
    const dw_job *j = vc;
    const bm_conv2d_desc *d = j->d;
    const uint32_t hi = d->hi, wi = d->wi, c_cnt = d->ci;
    const uint32_t ho = j->ho, wo = j->wo;
    const uint32_t kh = d->kh, kw = d->kw;
    const uint32_t sh = d->sh, sw = d->sw;
    const uint32_t ph = d->ph, pw = d->pw;
    const uint32_t dh = d->dh, dw = d->dw;
    const bm_conv2d_dtype dt = d->dtype;
    const bm_conv2d_act act = d->act;
    const float *bias = j->bias;
    const float *w_dw = j->w_dw;

    uint32_t r0 = j->row_start + (j->row_count * idx) / j->nparts;
    uint32_t r1 = j->row_start + (j->row_count * (idx + 1u)) / j->nparts;

    for (uint32_t gr = r0; gr < r1; gr++) {
        uint32_t n = gr / ho;
        uint32_t y = gr - n * ho;
        int iy0 = (int)(y * sh) - (int)ph;
        for (uint32_t x = 0u; x < wo; x++) {
            int ix0 = (int)(x * sw) - (int)pw;
            size_t obase = (((size_t)n * ho + y) * wo + x) * c_cnt;

            uint32_t c = 0u;
            // 16-channel vectorized NEON loop (4 float32x4_t accumulators)
            for (; c + 16u <= c_cnt; c += 16u) {
                float32x4_t a0 =
                    bias ? vld1q_f32(bias + c) : vdupq_n_f32(0.0f);
                float32x4_t a1 =
                    bias ? vld1q_f32(bias + c + 4u) : vdupq_n_f32(0.0f);
                float32x4_t a2 =
                    bias ? vld1q_f32(bias + c + 8u) : vdupq_n_f32(0.0f);
                float32x4_t a3 =
                    bias ? vld1q_f32(bias + c + 12u) : vdupq_n_f32(0.0f);
                for (uint32_t ky = 0u; ky < kh; ky++) {
                    int iy = iy0 + (int)(ky * dh);
                    if (iy < 0 || iy >= (int)hi) {
                        continue;
                    }
                    size_t row_off = ((size_t)n * hi + (size_t)iy) * wi;
                    for (uint32_t kx = 0u; kx < kw; kx++) {
                        int ix = ix0 + (int)(kx * dw);
                        if (ix < 0 || ix >= (int)wi) {
                            continue;
                        }
                        size_t ib = (row_off + (size_t)ix) * c_cnt + c;
                        const float *wp =
                            w_dw + (size_t)(ky * kw + kx) * c_cnt + c;
                        if (dt == BM_CONV2D_F32) {
                            const float *ip = (const float *)j->in + ib;
                            a0 = vfmaq_f32(a0, vld1q_f32(ip), vld1q_f32(wp));
                            a1 = vfmaq_f32(a1, vld1q_f32(ip + 4u),
                                           vld1q_f32(wp + 4u));
                            a2 = vfmaq_f32(a2, vld1q_f32(ip + 8u),
                                           vld1q_f32(wp + 8u));
                            a3 = vfmaq_f32(a3, vld1q_f32(ip + 12u),
                                           vld1q_f32(wp + 12u));
                        } else {
                            const float16_t *ip = (const float16_t *)j->in + ib;
                            float16x8_t h0 = vld1q_f16(ip);
                            float16x8_t h1 = vld1q_f16(ip + 8u);
                            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)),
                                           vld1q_f32(wp));
                            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h0)),
                                           vld1q_f32(wp + 4u));
                            a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h1)),
                                           vld1q_f32(wp + 8u));
                            a3 = vfmaq_f32(a3, vcvt_f32_f16(vget_high_f16(h1)),
                                           vld1q_f32(wp + 12u));
                        }
                    }
                }
                a0 = apply_act4(a0, act);
                a1 = apply_act4(a1, act);
                a2 = apply_act4(a2, act);
                a3 = apply_act4(a3, act);
                store4_from_f32(j->out, obase + c, a0, dt);
                store4_from_f32(j->out, obase + c + 4u, a1, dt);
                store4_from_f32(j->out, obase + c + 8u, a2, dt);
                store4_from_f32(j->out, obase + c + 12u, a3, dt);
            }
            for (; c + 4u <= c_cnt; c += 4u) {
                float32x4_t a0 =
                    bias ? vld1q_f32(bias + c) : vdupq_n_f32(0.0f);
                for (uint32_t ky = 0u; ky < kh; ky++) {
                    int iy = iy0 + (int)(ky * dh);
                    if (iy < 0 || iy >= (int)hi) {
                        continue;
                    }
                    size_t row_off = ((size_t)n * hi + (size_t)iy) * wi;
                    for (uint32_t kx = 0u; kx < kw; kx++) {
                        int ix = ix0 + (int)(kx * dw);
                        if (ix < 0 || ix >= (int)wi) {
                            continue;
                        }
                        size_t ib = (row_off + (size_t)ix) * c_cnt + c;
                        const float *wp =
                            w_dw + (size_t)(ky * kw + kx) * c_cnt + c;
                        a0 = vfmaq_f32(a0, load4_as_f32(j->in, ib, dt),
                                       vld1q_f32(wp));
                    }
                }
                store4_from_f32(j->out, obase + c, apply_act4(a0, act), dt);
            }
            for (; c < c_cnt; c++) {
                float acc = bias ? bias[c] : 0.0f;
                for (uint32_t ky = 0u; ky < kh; ky++) {
                    int iy = iy0 + (int)(ky * dh);
                    if (iy < 0 || iy >= (int)hi) {
                        continue;
                    }
                    size_t row_off = ((size_t)n * hi + (size_t)iy) * wi;
                    for (uint32_t kx = 0u; kx < kw; kx++) {
                        int ix = ix0 + (int)(kx * dw);
                        if (ix < 0 || ix >= (int)wi) {
                            continue;
                        }
                        size_t ib = (row_off + (size_t)ix) * c_cnt + c;
                        acc = fmaf(load1_as_f32(j->in, ib, dt),
                                   w_dw[(size_t)(ky * kw + kx) * c_cnt + c],
                                   acc);
                    }
                }
                store1_from_f32(j->out, obase + c, apply_act1(acc, act), dt);
            }
        }
    }
}

static bm_status run_cpu_depthwise(bm_cpu_conv2d *plan, const void *input,
                                   const float *w_dw, const float *bias,
                                   void *output, uint32_t row_start,
                                   uint32_t row_count)
{
    size_t work =
        (size_t)row_count * plan->wo * plan->desc.ci * plan->desc.kh *
        plan->desc.kw;
    uint32_t nparts = choose_neon_parts(plan->threads, row_count, work);
    dw_job job = {
        .d = &plan->desc,
        .ho = plan->ho,
        .wo = plan->wo,
        .in = input,
        .w_dw = w_dw,
        .bias = bias,
        .out = output,
        .row_start = row_start,
        .row_count = row_count,
        .nparts = nparts,
    };
    if (nparts <= 1u) {
        dw_neon_part(&job, 0u);
    } else {
        bm_sme_pool_run(dw_neon_part, &job, nparts);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Path 2 & 3: Winograd F(2x2, 3x3) and F(4x4, 3x3) + Pre-packed-B SME2 FMOPA
// ---------------------------------------------------------------------------

typedef struct wino_job {
    const bm_conv2d_desc *d;
    uint32_t ho, wo;
    uint32_t th, tw;
    const uint32_t *ty_list; // packed (n * th + ty) entries
    uint32_t active_ty;
    uint32_t P;
    uint32_t row_start, row_end;
    int is_f4;
    int has_sme;
    const void *in;
    const float *u_pack;
    const float *bias;
    float *v_buf;
    float *m_buf;
    float *a_pack[2];
    void *out;
    uint32_t nparts;
    uint32_t sme_parts;
} wino_job;

static void wino2_in_part(void *vc, uint32_t idx)
{
    const wino_job *j = vc;
    const bm_conv2d_desc *d = j->d;
    const uint32_t hi = d->hi, wi = d->wi, ci = d->ci;
    const uint32_t ph = d->ph, pw = d->pw, th = j->th, tw = j->tw;
    const bm_conv2d_dtype dt = d->dtype;
    const size_t sst = (size_t)j->P * ci;
    uint32_t t0 = (j->active_ty * idx) / j->nparts;
    uint32_t t1 = (j->active_ty * (idx + 1u)) / j->nparts;

    float loc[16 * 32] __attribute__((aligned(64)));

    for (uint32_t ti = t0; ti < t1; ti++) {
        uint32_t nty = j->ty_list[ti];
        uint32_t n = nty / th;
        uint32_t ty = nty - n * th;
        int y0 = (int)(ty * 2u) - (int)ph;
        for (uint32_t tx = 0u; tx < tw; tx++) {
            uint32_t p = ti * tw + tx;
            int x0 = (int)(tx * 2u) - (int)pw;
            size_t base_off[4][4];
            int valid[4][4];
            for (uint32_t r = 0u; r < 4u; r++) {
                int yi = y0 + (int)r;
                for (uint32_t s = 0u; s < 4u; s++) {
                    int xi = x0 + (int)s;
                    if (yi >= 0 && yi < (int)hi && xi >= 0 && xi < (int)wi) {
                        valid[r][s] = 1;
                        base_off[r][s] =
                            (((size_t)n * hi + (size_t)yi) * wi + (size_t)xi) *
                            ci;
                    } else {
                        valid[r][s] = 0;
                        base_off[r][s] = 0u;
                    }
                }
            }
            size_t poff = (size_t)p * ci;
            for (uint32_t cb = 0u; cb < ci; cb += 32u) {
                uint32_t cn = cb + 32u <= ci ? 32u : (ci - cb);
                uint32_t ch = 0u;
                for (; ch + 4u <= cn; ch += 4u) {
                    float32x4_t d4[4][4], tr[4][4];
                    for (uint32_t r = 0u; r < 4u; r++) {
                        for (uint32_t s = 0u; s < 4u; s++) {
                            d4[r][s] =
                                valid[r][s]
                                    ? load4_as_f32(j->in,
                                                   base_off[r][s] + cb + ch, dt)
                                    : vdupq_n_f32(0.0f);
                        }
                    }
                    for (uint32_t s = 0u; s < 4u; s++) {
                        tr[0][s] = vsubq_f32(d4[0][s], d4[2][s]);
                        tr[1][s] = vaddq_f32(d4[1][s], d4[2][s]);
                        tr[2][s] = vsubq_f32(d4[2][s], d4[1][s]);
                        tr[3][s] = vsubq_f32(d4[1][s], d4[3][s]);
                    }
                    for (uint32_t r = 0u; r < 4u; r++) {
                        vst1q_f32(loc + (r * 4u + 0u) * 32u + ch,
                                  vsubq_f32(tr[r][0], tr[r][2]));
                        vst1q_f32(loc + (r * 4u + 1u) * 32u + ch,
                                  vaddq_f32(tr[r][1], tr[r][2]));
                        vst1q_f32(loc + (r * 4u + 2u) * 32u + ch,
                                  vsubq_f32(tr[r][2], tr[r][1]));
                        vst1q_f32(loc + (r * 4u + 3u) * 32u + ch,
                                  vsubq_f32(tr[r][1], tr[r][3]));
                    }
                }
                for (; ch < cn; ch++) {
                    float d1[4][4], tr[4][4];
                    for (uint32_t r = 0u; r < 4u; r++) {
                        for (uint32_t s = 0u; s < 4u; s++) {
                            d1[r][s] =
                                valid[r][s]
                                    ? load1_as_f32(j->in,
                                                   base_off[r][s] + cb + ch, dt)
                                    : 0.0f;
                        }
                    }
                    for (uint32_t s = 0u; s < 4u; s++) {
                        tr[0][s] = d1[0][s] - d1[2][s];
                        tr[1][s] = d1[1][s] + d1[2][s];
                        tr[2][s] = d1[2][s] - d1[1][s];
                        tr[3][s] = d1[1][s] - d1[3][s];
                    }
                    for (uint32_t r = 0u; r < 4u; r++) {
                        loc[(r * 4u + 0u) * 32u + ch] = tr[r][0] - tr[r][2];
                        loc[(r * 4u + 1u) * 32u + ch] = tr[r][1] + tr[r][2];
                        loc[(r * 4u + 2u) * 32u + ch] = tr[r][2] - tr[r][1];
                        loc[(r * 4u + 3u) * 32u + ch] = tr[r][1] - tr[r][3];
                    }
                }
                for (uint32_t a = 0u; a < 16u; a++) {
                    copy_f32_block(j->v_buf + (size_t)a * sst + poff + cb,
                                   loc + a * 32u, cn);
                }
            }
        }
    }
}

static void wino4_in_part(void *vc, uint32_t idx)
{
    const wino_job *j = vc;
    const bm_conv2d_desc *d = j->d;
    const uint32_t hi = d->hi, wi = d->wi, ci = d->ci;
    const uint32_t ph = d->ph, pw = d->pw, th = j->th, tw = j->tw;
    const bm_conv2d_dtype dt = d->dtype;
    const size_t sst = (size_t)j->P * ci;
    uint32_t t0 = (j->active_ty * idx) / j->nparts;
    uint32_t t1 = (j->active_ty * (idx + 1u)) / j->nparts;

    const float32x4_t v4 = vdupq_n_f32(4.0f);
    const float32x4_t vm5 = vdupq_n_f32(-5.0f);
    const float32x4_t vm4 = vdupq_n_f32(-4.0f);
    const float32x4_t v2 = vdupq_n_f32(2.0f);
    float loc[36 * 32] __attribute__((aligned(64)));

    for (uint32_t ti = t0; ti < t1; ti++) {
        uint32_t nty = j->ty_list[ti];
        uint32_t n = nty / th;
        uint32_t ty = nty - n * th;
        int y0 = (int)(ty * 4u) - (int)ph;
        for (uint32_t tx = 0u; tx < tw; tx++) {
            uint32_t p = ti * tw + tx;
            int x0 = (int)(tx * 4u) - (int)pw;
            size_t base_off[6][6];
            int valid[6][6];
            for (uint32_t r = 0u; r < 6u; r++) {
                int yi = y0 + (int)r;
                for (uint32_t s = 0u; s < 6u; s++) {
                    int xi = x0 + (int)s;
                    if (yi >= 0 && yi < (int)hi && xi >= 0 && xi < (int)wi) {
                        valid[r][s] = 1;
                        base_off[r][s] =
                            (((size_t)n * hi + (size_t)yi) * wi + (size_t)xi) *
                            ci;
                    } else {
                        valid[r][s] = 0;
                        base_off[r][s] = 0u;
                    }
                }
            }
            size_t poff = (size_t)p * ci;
            for (uint32_t cb = 0u; cb < ci; cb += 32u) {
                uint32_t cn = cb + 32u <= ci ? 32u : (ci - cb);
                uint32_t ch = 0u;
                for (; ch + 4u <= cn; ch += 4u) {
                    float32x4_t tr[6][6];
                    for (uint32_t s = 0u; s < 6u; s++) {
                        float32x4_t d0 =
                            valid[0][s]
                                ? load4_as_f32(j->in, base_off[0][s] + cb + ch,
                                               dt)
                                : vdupq_n_f32(0.0f);
                        float32x4_t d1 =
                            valid[1][s]
                                ? load4_as_f32(j->in, base_off[1][s] + cb + ch,
                                               dt)
                                : vdupq_n_f32(0.0f);
                        float32x4_t d2 =
                            valid[2][s]
                                ? load4_as_f32(j->in, base_off[2][s] + cb + ch,
                                               dt)
                                : vdupq_n_f32(0.0f);
                        float32x4_t d3 =
                            valid[3][s]
                                ? load4_as_f32(j->in, base_off[3][s] + cb + ch,
                                               dt)
                                : vdupq_n_f32(0.0f);
                        float32x4_t d4 =
                            valid[4][s]
                                ? load4_as_f32(j->in, base_off[4][s] + cb + ch,
                                               dt)
                                : vdupq_n_f32(0.0f);
                        float32x4_t d5 =
                            valid[5][s]
                                ? load4_as_f32(j->in, base_off[5][s] + cb + ch,
                                               dt)
                                : vdupq_n_f32(0.0f);
                        tr[0][s] = vfmaq_f32(vfmaq_f32(d4, d0, v4), d2, vm5);
                        float32x4_t a = vfmaq_f32(d4, d2, vm4);
                        float32x4_t b = vfmaq_f32(d3, d1, vm4);
                        tr[1][s] = vaddq_f32(a, b);
                        tr[2][s] = vsubq_f32(a, b);
                        float32x4_t cv = vsubq_f32(d4, d2);
                        float32x4_t ev = vmulq_f32(vsubq_f32(d3, d1), v2);
                        tr[3][s] = vaddq_f32(cv, ev);
                        tr[4][s] = vsubq_f32(cv, ev);
                        tr[5][s] = vfmaq_f32(vfmaq_f32(d5, d1, v4), d3, vm5);
                    }
                    for (uint32_t r = 0u; r < 6u; r++) {
                        float32x4_t d0 = tr[r][0], d1 = tr[r][1], d2 = tr[r][2];
                        float32x4_t d3 = tr[r][3], d4 = tr[r][4], d5 = tr[r][5];
                        vst1q_f32(loc + (r * 6u + 0u) * 32u + ch,
                                  vfmaq_f32(vfmaq_f32(d4, d0, v4), d2, vm5));
                        float32x4_t a = vfmaq_f32(d4, d2, vm4);
                        float32x4_t b = vfmaq_f32(d3, d1, vm4);
                        vst1q_f32(loc + (r * 6u + 1u) * 32u + ch,
                                  vaddq_f32(a, b));
                        vst1q_f32(loc + (r * 6u + 2u) * 32u + ch,
                                  vsubq_f32(a, b));
                        float32x4_t cv = vsubq_f32(d4, d2);
                        float32x4_t ev = vmulq_f32(vsubq_f32(d3, d1), v2);
                        vst1q_f32(loc + (r * 6u + 3u) * 32u + ch,
                                  vaddq_f32(cv, ev));
                        vst1q_f32(loc + (r * 6u + 4u) * 32u + ch,
                                  vsubq_f32(cv, ev));
                        vst1q_f32(loc + (r * 6u + 5u) * 32u + ch,
                                  vfmaq_f32(vfmaq_f32(d5, d1, v4), d3, vm5));
                    }
                }
                for (; ch < cn; ch++) {
                    float tr[6][6];
                    for (uint32_t s = 0u; s < 6u; s++) {
                        float d0 = valid[0][s]
                                       ? load1_as_f32(j->in,
                                                      base_off[0][s] + cb + ch,
                                                      dt)
                                       : 0.0f;
                        float d1 = valid[1][s]
                                       ? load1_as_f32(j->in,
                                                      base_off[1][s] + cb + ch,
                                                      dt)
                                       : 0.0f;
                        float d2 = valid[2][s]
                                       ? load1_as_f32(j->in,
                                                      base_off[2][s] + cb + ch,
                                                      dt)
                                       : 0.0f;
                        float d3 = valid[3][s]
                                       ? load1_as_f32(j->in,
                                                      base_off[3][s] + cb + ch,
                                                      dt)
                                       : 0.0f;
                        float d4 = valid[4][s]
                                       ? load1_as_f32(j->in,
                                                      base_off[4][s] + cb + ch,
                                                      dt)
                                       : 0.0f;
                        float d5 = valid[5][s]
                                       ? load1_as_f32(j->in,
                                                      base_off[5][s] + cb + ch,
                                                      dt)
                                       : 0.0f;
                        tr[0][s] = 4.0f * d0 - 5.0f * d2 + d4;
                        float a = -4.0f * d2 + d4, b = -4.0f * d1 + d3;
                        tr[1][s] = a + b;
                        tr[2][s] = a - b;
                        float cv = d4 - d2, ev = 2.0f * (d3 - d1);
                        tr[3][s] = cv + ev;
                        tr[4][s] = cv - ev;
                        tr[5][s] = 4.0f * d1 - 5.0f * d3 + d5;
                    }
                    for (uint32_t r = 0u; r < 6u; r++) {
                        float d0 = tr[r][0], d1 = tr[r][1], d2 = tr[r][2];
                        float d3 = tr[r][3], d4 = tr[r][4], d5 = tr[r][5];
                        loc[(r * 6u + 0u) * 32u + ch] =
                            4.0f * d0 - 5.0f * d2 + d4;
                        float a = -4.0f * d2 + d4, b = -4.0f * d1 + d3;
                        loc[(r * 6u + 1u) * 32u + ch] = a + b;
                        loc[(r * 6u + 2u) * 32u + ch] = a - b;
                        float cv = d4 - d2, ev = 2.0f * (d3 - d1);
                        loc[(r * 6u + 3u) * 32u + ch] = cv + ev;
                        loc[(r * 6u + 4u) * 32u + ch] = cv - ev;
                        loc[(r * 6u + 5u) * 32u + ch] =
                            4.0f * d1 - 5.0f * d3 + d5;
                    }
                }
                for (uint32_t a = 0u; a < 36u; a++) {
                    copy_f32_block(j->v_buf + (size_t)a * sst + poff + cb,
                                   loc + a * 32u, cn);
                }
            }
        }
    }
}

static void wino_gemm_part(void *vc, uint32_t eng)
{
    const wino_job *j = vc;
    uint32_t slices = j->is_f4 ? 36u : 16u;
    uint32_t s0 = (slices * eng) / j->sme_parts;
    uint32_t s1 = (slices * (eng + 1u)) / j->sme_parts;
    if (j->has_sme) {
        sme_gemm_packed_b_slices(j->v_buf, j->u_pack, j->m_buf, j->a_pack[eng],
                                 s0, s1, j->P, j->d->co, j->d->ci);
    } else {
        size_t nb = ((size_t)j->d->co + CONV_SME_SQ - 1u) / CONV_SME_SQ;
        size_t vs = (size_t)j->P * j->d->ci;
        size_t us = nb * j->d->ci * CONV_SME_SQ;
        size_t ms = (size_t)j->P * j->d->co;
        for (uint32_t s = s0; s < s1; s++) {
            neon_gemm_packed_b(j->v_buf + s * vs, j->u_pack + s * us,
                               j->m_buf + s * ms, 0u, j->P, j->d->co, j->d->ci);
        }
    }
}

static void wino2_out_part(void *vc, uint32_t idx)
{
    const wino_job *j = vc;
    const bm_conv2d_desc *d = j->d;
    const uint32_t ho = j->ho, wo = j->wo, co = d->co;
    const uint32_t th = j->th, tw = j->tw;
    const bm_conv2d_dtype dt = d->dtype;
    const bm_conv2d_act act = d->act;
    const float *bias = j->bias;
    const size_t sst = (size_t)j->P * co;
    uint32_t t0 = (j->active_ty * idx) / j->nparts;
    uint32_t t1 = (j->active_ty * (idx + 1u)) / j->nparts;

    float loc[16 * 32] __attribute__((aligned(64)));

    for (uint32_t ti = t0; ti < t1; ti++) {
        uint32_t nty = j->ty_list[ti];
        uint32_t n = nty / th;
        uint32_t ty = nty - n * th;
        uint32_t y0 = ty * 2u;
        uint32_t gr0 = n * ho + y0;
        uint32_t gr1 = gr0 + 1u;
        int w0 = y0 < ho && gr0 >= j->row_start && gr0 < j->row_end;
        int w1 = (y0 + 1u) < ho && gr1 >= j->row_start && gr1 < j->row_end;
        if (!w0 && !w1) {
            continue;
        }
        for (uint32_t tx = 0u; tx < tw; tx++) {
            uint32_t p = ti * tw + tx;
            uint32_t x0 = tx * 2u;
            size_t poff = (size_t)p * co;
            for (uint32_t cb = 0u; cb < co; cb += 32u) {
                uint32_t cn = cb + 32u <= co ? 32u : (co - cb);
                for (uint32_t a = 0u; a < 16u; a++) {
                    copy_f32_block(loc + a * 32u,
                                   j->m_buf + (size_t)a * sst + poff + cb, cn);
                }
                uint32_t ch = 0u;
                for (; ch + 4u <= cn; ch += 4u) {
                    float32x4_t bv =
                        bias ? vld1q_f32(bias + cb + ch) : vdupq_n_f32(0.0f);
                    float32x4_t tr[2][4];
                    for (uint32_t s = 0u; s < 4u; s++) {
                        float32x4_t m0 =
                            vld1q_f32(loc + (0u * 4u + s) * 32u + ch);
                        float32x4_t m1 =
                            vld1q_f32(loc + (1u * 4u + s) * 32u + ch);
                        float32x4_t m2 =
                            vld1q_f32(loc + (2u * 4u + s) * 32u + ch);
                        float32x4_t m3 =
                            vld1q_f32(loc + (3u * 4u + s) * 32u + ch);
                        tr[0][s] = vaddq_f32(vaddq_f32(m0, m1), m2);
                        tr[1][s] = vsubq_f32(vsubq_f32(m1, m2), m3);
                    }
                    if (w0) {
                        size_t rb =
                            (((size_t)n * ho + y0) * wo + x0) * co + cb + ch;
                        float32x4_t o0 = vaddq_f32(
                            vaddq_f32(vaddq_f32(tr[0][0], tr[0][1]), tr[0][2]),
                            bv);
                        store4_from_f32(j->out, rb, apply_act4(o0, act), dt);
                        if (x0 + 1u < wo) {
                            float32x4_t o1 = vaddq_f32(
                                vsubq_f32(vsubq_f32(tr[0][1], tr[0][2]),
                                          tr[0][3]),
                                bv);
                            store4_from_f32(j->out, rb + co,
                                            apply_act4(o1, act), dt);
                        }
                    }
                    if (w1) {
                        size_t rb =
                            (((size_t)n * ho + y0 + 1u) * wo + x0) * co + cb +
                            ch;
                        float32x4_t o0 = vaddq_f32(
                            vaddq_f32(vaddq_f32(tr[1][0], tr[1][1]), tr[1][2]),
                            bv);
                        store4_from_f32(j->out, rb, apply_act4(o0, act), dt);
                        if (x0 + 1u < wo) {
                            float32x4_t o1 = vaddq_f32(
                                vsubq_f32(vsubq_f32(tr[1][1], tr[1][2]),
                                          tr[1][3]),
                                bv);
                            store4_from_f32(j->out, rb + co,
                                            apply_act4(o1, act), dt);
                        }
                    }
                }
                for (; ch < cn; ch++) {
                    float bv = bias ? bias[cb + ch] : 0.0f;
                    float tr[2][4];
                    for (uint32_t s = 0u; s < 4u; s++) {
                        float m0 = loc[(0u * 4u + s) * 32u + ch];
                        float m1 = loc[(1u * 4u + s) * 32u + ch];
                        float m2 = loc[(2u * 4u + s) * 32u + ch];
                        float m3 = loc[(3u * 4u + s) * 32u + ch];
                        tr[0][s] = m0 + m1 + m2;
                        tr[1][s] = m1 - m2 - m3;
                    }
                    if (w0) {
                        size_t rb =
                            (((size_t)n * ho + y0) * wo + x0) * co + cb + ch;
                        store1_from_f32(
                            j->out, rb,
                            apply_act1(tr[0][0] + tr[0][1] + tr[0][2] + bv,
                                       act),
                            dt);
                        if (x0 + 1u < wo) {
                            store1_from_f32(
                                j->out, rb + co,
                                apply_act1(tr[0][1] - tr[0][2] - tr[0][3] + bv,
                                           act),
                                dt);
                        }
                    }
                    if (w1) {
                        size_t rb =
                            (((size_t)n * ho + y0 + 1u) * wo + x0) * co + cb +
                            ch;
                        store1_from_f32(
                            j->out, rb,
                            apply_act1(tr[1][0] + tr[1][1] + tr[1][2] + bv,
                                       act),
                            dt);
                        if (x0 + 1u < wo) {
                            store1_from_f32(
                                j->out, rb + co,
                                apply_act1(tr[1][1] - tr[1][2] - tr[1][3] + bv,
                                           act),
                                dt);
                        }
                    }
                }
            }
        }
    }
}

static void wino4_out_part(void *vc, uint32_t idx)
{
    const wino_job *j = vc;
    const bm_conv2d_desc *d = j->d;
    const uint32_t ho = j->ho, wo = j->wo, co = d->co;
    const uint32_t th = j->th, tw = j->tw;
    const bm_conv2d_dtype dt = d->dtype;
    const bm_conv2d_act act = d->act;
    const float *bias = j->bias;
    const size_t sst = (size_t)j->P * co;
    uint32_t t0 = (j->active_ty * idx) / j->nparts;
    uint32_t t1 = (j->active_ty * (idx + 1u)) / j->nparts;

    const float32x4_t v2 = vdupq_n_f32(2.0f);
    const float32x4_t v4 = vdupq_n_f32(4.0f);
    const float32x4_t v8 = vdupq_n_f32(8.0f);
    float loc[36 * 32] __attribute__((aligned(64)));

    for (uint32_t ti = t0; ti < t1; ti++) {
        uint32_t nty = j->ty_list[ti];
        uint32_t n = nty / th;
        uint32_t ty = nty - n * th;
        uint32_t y0 = ty * 4u;
        int wr[4];
        int any = 0;
        for (uint32_t r = 0u; r < 4u; r++) {
            uint32_t gr = n * ho + y0 + r;
            wr[r] = (y0 + r < ho) && gr >= j->row_start && gr < j->row_end;
            any |= wr[r];
        }
        if (!any) {
            continue;
        }
        for (uint32_t tx = 0u; tx < tw; tx++) {
            uint32_t p = ti * tw + tx;
            uint32_t x0 = tx * 4u;
            size_t poff = (size_t)p * co;
            for (uint32_t cb = 0u; cb < co; cb += 32u) {
                uint32_t cn = cb + 32u <= co ? 32u : (co - cb);
                for (uint32_t a = 0u; a < 36u; a++) {
                    copy_f32_block(loc + a * 32u,
                                   j->m_buf + (size_t)a * sst + poff + cb, cn);
                }
                uint32_t ch = 0u;
                for (; ch + 4u <= cn; ch += 4u) {
                    float32x4_t bv =
                        bias ? vld1q_f32(bias + cb + ch) : vdupq_n_f32(0.0f);
                    float32x4_t tr[4][6];
                    for (uint32_t s = 0u; s < 6u; s++) {
                        float32x4_t m0 =
                            vld1q_f32(loc + (0u * 6u + s) * 32u + ch);
                        float32x4_t m1 =
                            vld1q_f32(loc + (1u * 6u + s) * 32u + ch);
                        float32x4_t m2 =
                            vld1q_f32(loc + (2u * 6u + s) * 32u + ch);
                        float32x4_t m3 =
                            vld1q_f32(loc + (3u * 6u + s) * 32u + ch);
                        float32x4_t m4 =
                            vld1q_f32(loc + (4u * 6u + s) * 32u + ch);
                        float32x4_t m5 =
                            vld1q_f32(loc + (5u * 6u + s) * 32u + ch);
                        float32x4_t p12 = vaddq_f32(m1, m2);
                        float32x4_t d12 = vsubq_f32(m1, m2);
                        float32x4_t p34 = vaddq_f32(m3, m4);
                        float32x4_t d34 = vsubq_f32(m3, m4);
                        tr[0][s] = vaddq_f32(vaddq_f32(m0, p12), p34);
                        tr[1][s] = vfmaq_f32(d12, d34, v2);
                        tr[2][s] = vfmaq_f32(p12, p34, v4);
                        tr[3][s] = vaddq_f32(vfmaq_f32(d12, d34, v8), m5);
                    }
                    for (uint32_t r = 0u; r < 4u; r++) {
                        if (!wr[r]) {
                            continue;
                        }
                        float32x4_t m0 = tr[r][0], m1 = tr[r][1], m2 = tr[r][2];
                        float32x4_t m3 = tr[r][3], m4 = tr[r][4], m5 = tr[r][5];
                        float32x4_t p12 = vaddq_f32(m1, m2);
                        float32x4_t d12 = vsubq_f32(m1, m2);
                        float32x4_t p34 = vaddq_f32(m3, m4);
                        float32x4_t d34 = vsubq_f32(m3, m4);
                        size_t rb =
                            (((size_t)n * ho + y0 + r) * wo + x0) * co + cb +
                            ch;
                        if (x0 + 0u < wo) {
                            float32x4_t o = vaddq_f32(
                                vaddq_f32(vaddq_f32(m0, p12), p34), bv);
                            store4_from_f32(j->out, rb, apply_act4(o, act), dt);
                        }
                        if (x0 + 1u < wo) {
                            float32x4_t o =
                                vaddq_f32(vfmaq_f32(d12, d34, v2), bv);
                            store4_from_f32(j->out, rb + co, apply_act4(o, act),
                                            dt);
                        }
                        if (x0 + 2u < wo) {
                            float32x4_t o =
                                vaddq_f32(vfmaq_f32(p12, p34, v4), bv);
                            store4_from_f32(j->out, rb + 2u * co,
                                            apply_act4(o, act), dt);
                        }
                        if (x0 + 3u < wo) {
                            float32x4_t o = vaddq_f32(
                                vaddq_f32(vfmaq_f32(d12, d34, v8), m5), bv);
                            store4_from_f32(j->out, rb + 3u * co,
                                            apply_act4(o, act), dt);
                        }
                    }
                }
                for (; ch < cn; ch++) {
                    float bv = bias ? bias[cb + ch] : 0.0f;
                    float tr[4][6];
                    for (uint32_t s = 0u; s < 6u; s++) {
                        float m0 = loc[(0u * 6u + s) * 32u + ch];
                        float m1 = loc[(1u * 6u + s) * 32u + ch];
                        float m2 = loc[(2u * 6u + s) * 32u + ch];
                        float m3 = loc[(3u * 6u + s) * 32u + ch];
                        float m4 = loc[(4u * 6u + s) * 32u + ch];
                        float m5 = loc[(5u * 6u + s) * 32u + ch];
                        float p12 = m1 + m2, d12 = m1 - m2;
                        float p34 = m3 + m4, d34 = m3 - m4;
                        tr[0][s] = m0 + p12 + p34;
                        tr[1][s] = d12 + 2.0f * d34;
                        tr[2][s] = p12 + 4.0f * p34;
                        tr[3][s] = d12 + 8.0f * d34 + m5;
                    }
                    for (uint32_t r = 0u; r < 4u; r++) {
                        if (!wr[r]) {
                            continue;
                        }
                        float m0 = tr[r][0], m1 = tr[r][1], m2 = tr[r][2];
                        float m3 = tr[r][3], m4 = tr[r][4], m5 = tr[r][5];
                        float p12 = m1 + m2, d12 = m1 - m2;
                        float p34 = m3 + m4, d34 = m3 - m4;
                        size_t rb =
                            (((size_t)n * ho + y0 + r) * wo + x0) * co + cb +
                            ch;
                        if (x0 + 0u < wo) {
                            store1_from_f32(
                                j->out, rb,
                                apply_act1(m0 + p12 + p34 + bv, act), dt);
                        }
                        if (x0 + 1u < wo) {
                            store1_from_f32(
                                j->out, rb + co,
                                apply_act1(d12 + 2.0f * d34 + bv, act), dt);
                        }
                        if (x0 + 2u < wo) {
                            store1_from_f32(
                                j->out, rb + 2u * co,
                                apply_act1(p12 + 4.0f * p34 + bv, act), dt);
                        }
                        if (x0 + 3u < wo) {
                            store1_from_f32(
                                j->out, rb + 3u * co,
                                apply_act1(d12 + 8.0f * d34 + m5 + bv, act),
                                dt);
                        }
                    }
                }
            }
        }
    }
}

static bm_status run_cpu_winograd(bm_cpu_conv2d *plan, const void *input,
                                  const float *u_pack, const float *bias,
                                  void *output, uint32_t row_start,
                                  uint32_t row_count)
{
    const bm_conv2d_desc *d = &plan->desc;
    int is_f4 = plan->path == CPU_PATH_WINO4;
    uint32_t mt = is_f4 ? 4u : 2u;
    uint32_t slices = is_f4 ? 36u : 16u;
    uint32_t th = (plan->ho + mt - 1u) / mt;
    uint32_t tw = (plan->wo + mt - 1u) / mt;
    uint32_t row_end = row_start + row_count;

    // Collect only the (n, ty) tile rows overlapping [row_start, row_end).
    size_t max_ty = (size_t)d->n * th;
    if (max_ty > plan->ty_cap) {
        uint32_t *nl = malloc(max_ty * sizeof(uint32_t));
        if (nl == NULL) {
            return BM_ERR_MEMORY;
        }
        free(plan->ty_list);
        plan->ty_list = nl;
        plan->ty_cap = max_ty;
    }
    uint32_t active_ty = 0u;
    uint32_t n0 = row_start / plan->ho;
    uint32_t n1 = (row_end - 1u) / plan->ho;
    for (uint32_t n = n0; n <= n1; n++) {
        uint32_t lo = n == n0 ? (row_start - n * plan->ho) : 0u;
        uint32_t hi = n == n1 ? (row_end - 1u - n * plan->ho) : (plan->ho - 1u);
        uint32_t ty0 = lo / mt;
        uint32_t ty1 = hi / mt;
        for (uint32_t ty = ty0; ty <= ty1; ty++) {
            plan->ty_list[active_ty++] = n * th + ty;
        }
    }
    uint32_t P = active_ty * tw;

    size_t v_el = (size_t)slices * P * d->ci;
    size_t m_el = (size_t)slices * P * d->co;
    size_t ap_el =
        (size_t)(d->ci < CONV_SME_KC ? d->ci : CONV_SME_KC) * CONV_SME_SQ;
    bm_status st = ensure_buf(&plan->v_buf, &plan->v_cap, v_el);
    if (st == BM_OK) {
        st = ensure_buf(&plan->m_buf, &plan->m_cap, m_el);
    }
    if (st == BM_OK) {
        st = ensure_buf(&plan->a_pack[0], &plan->a_pack_cap[0], ap_el);
    }
    if (st == BM_OK) {
        st = ensure_buf(&plan->a_pack[1], &plan->a_pack_cap[1], ap_el);
    }
    if (st != BM_OK) {
        return st;
    }

    uint32_t nparts = choose_neon_parts(plan->threads, active_ty, v_el);
    uint32_t sme_parts = choose_sme_parts(plan->threads, 2u);

    wino_job job = {
        .d = d,
        .ho = plan->ho,
        .wo = plan->wo,
        .th = th,
        .tw = tw,
        .ty_list = plan->ty_list,
        .active_ty = active_ty,
        .P = P,
        .row_start = row_start,
        .row_end = row_end,
        .is_f4 = is_f4,
        .has_sme = plan->has_sme,
        .in = input,
        .u_pack = u_pack,
        .bias = bias,
        .v_buf = plan->v_buf,
        .m_buf = plan->m_buf,
        .a_pack = {plan->a_pack[0], plan->a_pack[1]},
        .out = output,
        .nparts = nparts,
        .sme_parts = sme_parts,
    };

    if (nparts <= 1u) {
        if (is_f4) {
            wino4_in_part(&job, 0u);
        } else {
            wino2_in_part(&job, 0u);
        }
    } else {
        bm_sme_pool_run(is_f4 ? wino4_in_part : wino2_in_part, &job, nparts);
    }

    if (sme_parts <= 1u) {
        wino_gemm_part(&job, 0u);
    } else {
        bm_sme_pool_run(wino_gemm_part, &job, sme_parts);
    }

    if (nparts <= 1u) {
        if (is_f4) {
            wino4_out_part(&job, 0u);
        } else {
            wino2_out_part(&job, 0u);
        }
    } else {
        bm_sme_pool_run(is_f4 ? wino4_out_part : wino2_out_part, &job, nparts);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Path 4 & 5: DIRECT_1X1 and Cache-Blocked IM2COL + Pre-packed-B SME2 FMOPA
// ---------------------------------------------------------------------------

typedef struct gemm_conv_job {
    const bm_conv2d_desc *d;
    uint32_t ho, wo;
    uint32_t g;
    uint32_t ci_g, co_g;
    size_t kk;
    uint32_t pos_base; // global spatial position index = row * wo + x
    uint32_t m_cur;
    const void *in;
    const float *bp;
    const float *bias_g;
    float *col_buf;
    float *out_f32;
    float *a_pack[2];
    void *out;
    int has_sme;
    int is_1x1;
    uint32_t nparts;
    uint32_t sme_parts;
} gemm_conv_job;

static void im2col_pack_part(void *vc, uint32_t idx)
{
    const gemm_conv_job *j = vc;
    const bm_conv2d_desc *d = j->d;
    const uint32_t hi = d->hi, wi = d->wi, ci = d->ci;
    const uint32_t ho = j->ho, wo = j->wo;
    const uint32_t kh = d->kh, kw = d->kw;
    const uint32_t sh = d->sh, sw = d->sw;
    const uint32_t ph = d->ph, pw = d->pw;
    const uint32_t dh = d->dh, dw = d->dw;
    const uint32_t ci_g = j->ci_g;
    const uint32_t c_base = j->g * ci_g;
    const bm_conv2d_dtype dt = d->dtype;

    uint32_t m0 = (j->m_cur * idx) / j->nparts;
    uint32_t m1 = (j->m_cur * (idx + 1u)) / j->nparts;

    if (j->is_1x1) {
        for (uint32_t m = m0; m < m1; m++) {
            size_t pos = (size_t)j->pos_base + m;
            float *dst = j->col_buf + (size_t)m * ci_g;
            if (dt == BM_CONV2D_F32) {
                memcpy(dst, (const float *)j->in + pos * ci,
                       (size_t)ci_g * sizeof(float));
            } else {
                const uint16_t *src = (const uint16_t *)j->in + pos * ci;
                uint32_t c = 0u;
                for (; c + 8u <= ci_g; c += 8u) {
                    float16x8_t h = vld1q_f16((const float16_t *)(src + c));
                    vst1q_f32(dst + c, vcvt_f32_f16(vget_low_f16(h)));
                    vst1q_f32(dst + c + 4u, vcvt_f32_f16(vget_high_f16(h)));
                }
                for (; c < ci_g; c++) {
                    dst[c] = f16_u16_to_f32(src[c]);
                }
            }
        }
        return;
    }

    for (uint32_t m = m0; m < m1; m++) {
        uint32_t pos = j->pos_base + m;
        uint32_t row = pos / wo;
        uint32_t x = pos - row * wo;
        uint32_t n = row / ho;
        uint32_t y = row - n * ho;
        int iy0 = (int)(y * sh) - (int)ph;
        int ix0 = (int)(x * sw) - (int)pw;
        float *dst = j->col_buf + (size_t)m * j->kk;
        size_t col = 0u;
        for (uint32_t ky = 0u; ky < kh; ky++) {
            int iy = iy0 + (int)(ky * dh);
            for (uint32_t kx = 0u; kx < kw; kx++) {
                int ix = ix0 + (int)(kx * dw);
                if (iy >= 0 && iy < (int)hi && ix >= 0 && ix < (int)wi) {
                    size_t ib =
                        (((size_t)n * hi + (size_t)iy) * wi + (size_t)ix) * ci +
                        c_base;
                    if (dt == BM_CONV2D_F32) {
                        memcpy(dst + col, (const float *)j->in + ib,
                               (size_t)ci_g * sizeof(float));
                    } else {
                        const uint16_t *src = (const uint16_t *)j->in + ib;
                        uint32_t c = 0u;
                        for (; c + 8u <= ci_g; c += 8u) {
                            float16x8_t h =
                                vld1q_f16((const float16_t *)(src + c));
                            vst1q_f32(dst + col + c,
                                      vcvt_f32_f16(vget_low_f16(h)));
                            vst1q_f32(dst + col + c + 4u,
                                      vcvt_f32_f16(vget_high_f16(h)));
                        }
                        for (; c < ci_g; c++) {
                            dst[col + c] = f16_u16_to_f32(src[c]);
                        }
                    }
                } else {
                    memset(dst + col, 0, (size_t)ci_g * sizeof(float));
                }
                col += ci_g;
            }
        }
    }
}

static void gemm_conv_mul_part(void *vc, uint32_t eng)
{
    const gemm_conv_job *j = vc;
    size_t m0 = ((size_t)j->m_cur * eng) / j->sme_parts;
    size_t m1 = ((size_t)j->m_cur * (eng + 1u)) / j->sme_parts;
    if (m0 >= m1) {
        return;
    }
    if (j->has_sme) {
        sme_gemm_packed_b_rows(j->col_buf, j->bp, j->out_f32, j->a_pack[eng],
                               m0, m1, j->co_g, j->kk);
    } else {
        neon_gemm_packed_b(j->col_buf, j->bp, j->out_f32, m0, m1, j->co_g,
                           j->kk);
    }
}

static void gemm_conv_epilogue_part(void *vc, uint32_t idx)
{
    const gemm_conv_job *j = vc;
    const bm_conv2d_desc *d = j->d;
    const uint32_t co = d->co;
    const uint32_t co_g = j->co_g;
    const uint32_t o_base = j->g * co_g;
    const bm_conv2d_dtype dt = d->dtype;
    const bm_conv2d_act act = d->act;
    const float *bias = j->bias_g;

    uint32_t m0 = (j->m_cur * idx) / j->nparts;
    uint32_t m1 = (j->m_cur * (idx + 1u)) / j->nparts;

    for (uint32_t m = m0; m < m1; m++) {
        const float *src = j->out_f32 + (size_t)m * co_g;
        size_t ob = ((size_t)j->pos_base + m) * co + o_base;
        uint32_t c = 0u;
        for (; c + 4u <= co_g; c += 4u) {
            float32x4_t v = vld1q_f32(src + c);
            if (bias != NULL) {
                v = vaddq_f32(v, vld1q_f32(bias + c));
            }
            v = apply_act4(v, act);
            store4_from_f32(j->out, ob + c, v, dt);
        }
        for (; c < co_g; c++) {
            float v = src[c] + (bias ? bias[c] : 0.0f);
            store1_from_f32(j->out, ob + c, apply_act1(v, act), dt);
        }
    }
}

static bm_status run_cpu_gemm_conv(bm_cpu_conv2d *plan, const void *input,
                                   const float *w_pack, const float *bias,
                                   void *output, uint32_t row_start,
                                   uint32_t row_count)
{
    const bm_conv2d_desc *d = &plan->desc;
    const uint32_t ci_g = d->ci / d->groups;
    const uint32_t co_g = d->co / d->groups;
    const size_t kk = (size_t)d->kh * d->kw * ci_g;
    const size_t nb = ((size_t)co_g + CONV_SME_SQ - 1u) / CONV_SME_SQ;
    const size_t grp_stride = nb * kk * CONV_SME_SQ;
    const uint32_t total_pos = row_count * plan->wo;
    const uint32_t pos0 = row_start * plan->wo;
    const int is_1x1 = plan->path == CPU_PATH_DIRECT_1X1;

    // Direct 1x1 F32 with no bias/act and groups==1 writes straight to output!
    const int direct_in = is_1x1 && d->dtype == BM_CONV2D_F32;
    const int direct_out = is_1x1 && d->dtype == BM_CONV2D_F32 &&
                           !d->has_bias && d->act == BM_CONV2D_ACT_NONE;

    uint32_t strip = CONV_IM2COL_STRIP;
    if (is_1x1 && direct_in && direct_out) {
        strip = total_pos;
    } else if (strip > total_pos) {
        strip = total_pos;
    }

    size_t ap_el =
        (size_t)(kk < CONV_SME_KC ? kk : CONV_SME_KC) * CONV_SME_SQ;
    bm_status st = BM_OK;
    if (!direct_in) {
        st = ensure_buf(&plan->v_buf, &plan->v_cap, (size_t)strip * kk);
    }
    if (st == BM_OK && !direct_out) {
        st = ensure_buf(&plan->m_buf, &plan->m_cap, (size_t)strip * co_g);
    }
    if (st == BM_OK) {
        st = ensure_buf(&plan->a_pack[0], &plan->a_pack_cap[0], ap_el);
    }
    if (st == BM_OK) {
        st = ensure_buf(&plan->a_pack[1], &plan->a_pack_cap[1], ap_el);
    }
    if (st != BM_OK) {
        return st;
    }

    for (uint32_t g = 0u; g < d->groups; g++) {
        const float *bp = w_pack + (size_t)g * grp_stride;
        const float *bias_g = bias ? bias + (size_t)g * co_g : NULL;
        for (uint32_t off = 0u; off < total_pos; off += strip) {
            uint32_t m_cur =
                total_pos - off < strip ? (total_pos - off) : strip;
            uint32_t pos_base = pos0 + off;
            uint32_t nparts =
                choose_neon_parts(plan->threads, m_cur, (size_t)m_cur * kk);
            uint32_t sme_parts =
                (m_cur >= 32u && (size_t)m_cur * co_g * kk >= 65536u)
                    ? choose_sme_parts(plan->threads, 2u)
                    : 1u;

            float *a_ptr =
                direct_in
                    ? (float *)((const float *)input + (size_t)pos_base * d->ci)
                    : plan->v_buf;
            float *c_ptr =
                direct_out
                    ? ((float *)output + (size_t)pos_base * d->co)
                    : plan->m_buf;

            gemm_conv_job job = {
                .d = d,
                .ho = plan->ho,
                .wo = plan->wo,
                .g = g,
                .ci_g = ci_g,
                .co_g = co_g,
                .kk = kk,
                .pos_base = pos_base,
                .m_cur = m_cur,
                .in = input,
                .bp = bp,
                .bias_g = bias_g,
                .col_buf = a_ptr,
                .out_f32 = c_ptr,
                .a_pack = {plan->a_pack[0], plan->a_pack[1]},
                .out = output,
                .has_sme = plan->has_sme,
                .is_1x1 = is_1x1,
                .nparts = nparts,
                .sme_parts = sme_parts,
            };

            if (!direct_in) {
                if (nparts <= 1u) {
                    im2col_pack_part(&job, 0u);
                } else {
                    bm_sme_pool_run(im2col_pack_part, &job, nparts);
                }
            }

            if (sme_parts <= 1u) {
                gemm_conv_mul_part(&job, 0u);
            } else {
                bm_sme_pool_run(gemm_conv_mul_part, &job, sme_parts);
            }

            if (!direct_out) {
                uint32_t eparts = choose_neon_parts(plan->threads, m_cur,
                                                    (size_t)m_cur * co_g);
                job.nparts = eparts;
                if (eparts <= 1u) {
                    gemm_conv_epilogue_part(&job, 0u);
                } else {
                    bm_sme_pool_run(gemm_conv_epilogue_part, &job, eparts);
                }
            }
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public CPU API
// ---------------------------------------------------------------------------

bm_status bm_cpu_conv2d_create(const bm_conv2d_desc *desc, uint32_t threads,
                               bm_cpu_conv2d **out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > CONV_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint32_t ho = 0u, wo = 0u;
    bm_status st = bm_conv2d_desc_check(desc, &ho, &wo);
    if (st != BM_OK) {
        return st;
    }
    bm_cpu_conv2d *plan = calloc(1u, sizeof *plan);
    if (plan == NULL) {
        return BM_ERR_MEMORY;
    }
    if (pthread_mutex_init(&plan->lock, NULL) != 0) {
        free(plan);
        return BM_ERR_MEMORY;
    }
    plan->desc = *desc;
    plan->ho = ho;
    plan->wo = wo;
    plan->threads = threads;
    plan->forced_algo = BM_CONV2D_ALGO_AUTO;
    plan->path = pick_cpu_path(desc, ho, wo, BM_CONV2D_ALGO_AUTO);
    plan->has_sme = bm_sme_present();
    *out = plan;
    return BM_OK;
}

void bm_cpu_conv2d_free(bm_cpu_conv2d *plan)
{
    if (plan == NULL) {
        return;
    }
    pthread_mutex_destroy(&plan->lock);
    free(plan->w_pack);
    free(plan->b_f32);
    free(plan->dyn_w_pack);
    free(plan->dyn_b_f32);
    free(plan->v_buf);
    free(plan->m_buf);
    free(plan->a_pack[0]);
    free(plan->a_pack[1]);
    free(plan->ty_list);
    free(plan);
}

static int algo_compatible(const bm_conv2d_desc *d, bm_conv2d_algo algo)
{
    switch (algo) {
    case BM_CONV2D_ALGO_AUTO:
    case BM_CONV2D_ALGO_IMPLICIT_GEMM:
        return 1;
    case BM_CONV2D_ALGO_DIRECT_1X1:
        return d->kh == 1u && d->kw == 1u && d->sh == 1u && d->sw == 1u &&
               d->ph == 0u && d->pw == 0u && d->groups == 1u;
    case BM_CONV2D_ALGO_DEPTHWISE:
        return d->groups == d->ci && d->ci == d->co;
    case BM_CONV2D_ALGO_WINOGRAD_2X2:
        return d->kh == 3u && d->kw == 3u && d->sh == 1u && d->sw == 1u &&
               d->dh == 1u && d->dw == 1u && d->groups == 1u;
    default:
        return 0;
    }
}

bm_status bm_cpu_conv2d_set_algo(bm_cpu_conv2d *plan, bm_conv2d_algo algo)
{
    if (plan == NULL || !algo_compatible(&plan->desc, algo)) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&plan->lock);
    cpu_exec_path new_path = pick_cpu_path(&plan->desc, plan->ho, plan->wo, algo);
    plan->forced_algo = algo;
    if (new_path != plan->path) {
        plan->path = new_path;
        plan->has_cached_w = 0;
        plan->cached_w_ptr = NULL;
        plan->cached_b_ptr = NULL;
    }
    pthread_mutex_unlock(&plan->lock);
    return BM_OK;
}

bm_status bm_cpu_conv2d_set_weights(bm_cpu_conv2d *plan, const void *weight,
                                    const void *bias)
{
    if (plan == NULL || weight == NULL) {
        return BM_ERR_ARG;
    }
    if (plan->desc.has_bias && bias == NULL) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&plan->lock);
    size_t need = packed_w_elems(&plan->desc, plan->path);
    bm_status st = ensure_buf(&plan->w_pack, &plan->w_pack_cap, need);
    if (st == BM_OK && plan->desc.has_bias) {
        st = ensure_buf(&plan->b_f32, &plan->b_f32_cap, plan->desc.co);
    }
    if (st == BM_OK) {
        pack_weights_for_path(&plan->desc, plan->path, weight, plan->w_pack);
        if (plan->desc.has_bias) {
            convert_bias_f32(bias, plan->desc.dtype, plan->desc.co,
                             plan->b_f32);
        }
        plan->has_cached_w = 1;
        plan->cached_w_ptr = weight;
        plan->cached_b_ptr = bias;
    }
    pthread_mutex_unlock(&plan->lock);
    return st;
}

bm_status bm_cpu_conv2d_run_rows(bm_cpu_conv2d *plan, const void *input,
                                 const void *weight, const void *bias,
                                 void *output, uint32_t row_start,
                                 uint32_t row_count)
{
    if (plan == NULL || input == NULL || output == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t total_rows = (uint64_t)plan->desc.n * (uint64_t)plan->ho;
    if ((uint64_t)row_start + (uint64_t)row_count > total_rows) {
        return BM_ERR_RANGE;
    }

    pthread_mutex_lock(&plan->lock);
    if (weight == NULL && !plan->has_cached_w) {
        pthread_mutex_unlock(&plan->lock);
        return BM_ERR_ARG;
    }
    if (plan->desc.has_bias && bias == NULL && !plan->has_cached_w) {
        pthread_mutex_unlock(&plan->lock);
        return BM_ERR_ARG;
    }
    if (row_count == 0u) {
        pthread_mutex_unlock(&plan->lock);
        return BM_OK;
    }

    const float *use_w = NULL;
    if (plan->has_cached_w &&
        (weight == NULL || weight == plan->cached_w_ptr)) {
        use_w = plan->w_pack;
    } else {
        size_t need = packed_w_elems(&plan->desc, plan->path);
        bm_status st = ensure_buf(&plan->dyn_w_pack, &plan->dyn_w_cap, need);
        if (st != BM_OK) {
            pthread_mutex_unlock(&plan->lock);
            return st;
        }
        pack_weights_for_path(&plan->desc, plan->path, weight,
                              plan->dyn_w_pack);
        use_w = plan->dyn_w_pack;
    }

    const float *use_b = NULL;
    if (plan->desc.has_bias) {
        if (plan->has_cached_w &&
            (bias == NULL || bias == plan->cached_b_ptr)) {
            use_b = plan->b_f32;
        } else if (plan->desc.dtype == BM_CONV2D_F32) {
            use_b = (const float *)bias;
        } else {
            bm_status st =
                ensure_buf(&plan->dyn_b_f32, &plan->dyn_b_cap, plan->desc.co);
            if (st != BM_OK) {
                pthread_mutex_unlock(&plan->lock);
                return st;
            }
            convert_bias_f32(bias, plan->desc.dtype, plan->desc.co,
                             plan->dyn_b_f32);
            use_b = plan->dyn_b_f32;
        }
    }

    bm_status st = BM_OK;
    if (plan->path == CPU_PATH_DEPTHWISE) {
        st = run_cpu_depthwise(plan, input, use_w, use_b, output, row_start,
                               row_count);
    } else if (plan->path == CPU_PATH_WINO2 || plan->path == CPU_PATH_WINO4) {
        st = run_cpu_winograd(plan, input, use_w, use_b, output, row_start,
                              row_count);
    } else {
        st = run_cpu_gemm_conv(plan, input, use_w, use_b, output, row_start,
                               row_count);
    }
    pthread_mutex_unlock(&plan->lock);
    return st;
}

bm_status bm_cpu_conv2d_run(bm_cpu_conv2d *plan, const void *input,
                            const void *weight, const void *bias, void *output)
{
    if (plan == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_conv2d_run_rows(plan, input, weight, bias, output, 0u,
                                  plan->desc.n * plan->ho);
}
