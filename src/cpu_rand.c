// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/rand.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON counter-based PRNG, Quasi-Monte Carlo,
// single-pass Gumbel-Max Categorical sampling, and zero-materialization
// GBM Monte Carlo engine. Zero SVE/SME instructions, zero heap caches.

#define RAND_PHILOX_M0 0xD2511F53u
#define RAND_PHILOX_M1 0xCD9E8D57u
#define RAND_PHILOX_W0 0x9E3779B9u
#define RAND_PHILOX_W1 0xBB67AE85u
#define RAND_TAG_SOBOL 0x534F424Cu
#define RAND_TAG_GUMBEL 0x474D424Cu
#define RAND_TAG_GBM 0x47424D30u
#define RAND_PI 3.14159265358979323846264338327950288
#define RAND_SQRT1_2 0.70710678118654752440084436210484904
#define RAND_SQRT2PI 2.50662827463100050241576528481104525
#define RAND_NT_MIN_BYTES ((size_t)16u << 20)

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define RAND_SANITIZED 1
#else
#define RAND_SANITIZED 0
#endif
#else
#define RAND_SANITIZED 0
#endif

static pthread_once_t g_rand_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_rand_pcores = 1u;

static void detect_pcores(void)
{
    uint32_t c = 0u;
    size_t sz = sizeof c;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &c, &sz, NULL, 0) != 0 ||
        c == 0u) {
        c = 1u;
    }
    if (c > BM_RAND_MAX_THREADS) {
        c = BM_RAND_MAX_THREADS;
    }
    g_rand_pcores = c;
}

static uint32_t get_pcores(void)
{
    pthread_once(&g_rand_pcores_once, detect_pcores);
    return g_rand_pcores;
}

static uint32_t choose_threads(uint32_t req, uint64_t work, uint64_t min_par,
                               uint64_t min_chunk)
{
    if (req == 1u || work < min_par) {
        return 1u;
    }
    uint32_t nt = (req == 0u) ? get_pcores() : req;
    if (nt > BM_RAND_MAX_THREADS) {
        nt = BM_RAND_MAX_THREADS;
    }
    uint64_t max_parts = (work + min_chunk - 1ull) / min_chunk;
    if ((uint64_t)nt > max_parts) {
        nt = (uint32_t)max_parts;
    }
    return nt < 1u ? 1u : nt;
}

static inline uint32_t f32_to_bits(float v)
{
    uint32_t b;
    memcpy(&b, &v, sizeof b);
    return b;
}

static inline float bits_to_f32(uint32_t b)
{
    float v;
    memcpy(&v, &b, sizeof v);
    return v;
}

static inline uint16_t f32_to_f16_bits(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t b;
    memcpy(&b, &h, sizeof b);
    return b;
}

static inline float f16_bits_to_f32(uint16_t b)
{
    __fp16 h;
    memcpy(&h, &b, sizeof h);
    return (float)h;
}

static inline uint16_t f16_nextdown(uint16_t bits)
{
    // Returns largest IEEE-754 binary16 strictly less than bits (finite).
    if ((bits & 0x7FFFu) == 0u) {
        return 0x8001u; // -min_subnormal
    }
    if ((bits & 0x8000u) == 0u) {
        return (uint16_t)(bits - 1u);
    }
    return (uint16_t)(bits + 1u);
}

static inline uint16_t f16_nextup(uint16_t bits)
{
    // Returns smallest IEEE-754 binary16 strictly greater than bits (finite).
    if ((bits & 0x7FFFu) == 0u) {
        return 0x0001u; // +min_subnormal
    }
    if ((bits & 0x8000u) == 0u) {
        return (uint16_t)(bits + 1u);
    }
    return (uint16_t)(bits - 1u);
}

static size_t dtype_bytes(bm_rand_dtype dt)
{
    switch (dt) {
    case BM_RAND_U32:
    case BM_RAND_F32:
        return 4u;
    case BM_RAND_F16:
        return 2u;
    case BM_RAND_F64:
        return 8u;
    }
    return 0u;
}

static int valid_dtype(bm_rand_dtype dt)
{
    return dt == BM_RAND_U32 || dt == BM_RAND_F32 || dt == BM_RAND_F16 ||
           dt == BM_RAND_F64;
}

static int ranges_overlap(const void *a, size_t a_bytes, const void *b,
                          size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua < ub) {
        return ub - ua < a_bytes;
    }
    return ua - ub < b_bytes;
}

// ---------------------------------------------------------------------------
// Public Descriptor & Contract Validation
// ---------------------------------------------------------------------------

bm_status bm_rand_uniform_desc_check(const bm_rand_uniform_desc *desc)
{
    if (desc == NULL || !valid_dtype(desc->dtype) || desc->count == 0ull) {
        return BM_ERR_ARG;
    }
    if (desc->count > UINT64_MAX - desc->offset) {
        return BM_ERR_ARG;
    }
    const size_t eb = dtype_bytes(desc->dtype);
    if (desc->count > (uint64_t)(SIZE_MAX / eb)) {
        return BM_ERR_ARG;
    }
    if (desc->dtype == BM_RAND_U32) {
        if (desc->flags != 0u) {
            return BM_ERR_ARG;
        }
        return BM_OK;
    }
    if ((desc->flags & ~BM_RAND_UNIFORM_OPEN) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->low) || !isfinite(desc->high) ||
        !(desc->low < desc->high) || !isfinite(desc->high - desc->low)) {
        return BM_ERR_ARG;
    }
    if (desc->dtype == BM_RAND_F32 || desc->dtype == BM_RAND_F16) {
        float lo = (float)desc->low;
        float hi = (float)desc->high;
        if (!isfinite(lo) || !isfinite(hi) || !(lo < hi) ||
            !isfinite(hi - lo)) {
            return BM_ERR_ARG;
        }
        if (desc->dtype == BM_RAND_F16) {
            float loh = f16_bits_to_f32(f32_to_f16_bits(lo));
            float hih = f16_bits_to_f32(f32_to_f16_bits(hi));
            if (!isfinite(loh) || !isfinite(hih) || !(loh < hih)) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

bm_status bm_rand_normal_desc_check(const bm_rand_normal_desc *desc)
{
    if (desc == NULL || desc->count == 0ull) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_RAND_F32 && desc->dtype != BM_RAND_F16 &&
        desc->dtype != BM_RAND_F64) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_RAND_NORMAL_TRUNCATED) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->count > UINT64_MAX - desc->offset) {
        return BM_ERR_ARG;
    }
    const size_t eb = dtype_bytes(desc->dtype);
    if (desc->count > (uint64_t)(SIZE_MAX / eb)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->mean) || !isfinite(desc->stddev) ||
        !(desc->stddev > 0.0)) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_RAND_F64) {
        if (!isfinite((float)desc->mean) || !isfinite((float)desc->stddev) ||
            !((float)desc->stddev > 0.0f)) {
            return BM_ERR_ARG;
        }
    }
    if ((desc->flags & BM_RAND_NORMAL_TRUNCATED) != 0u) {
        if (!isfinite(desc->trunc_lo) || !isfinite(desc->trunc_hi) ||
            !(desc->trunc_lo < desc->trunc_hi)) {
            return BM_ERR_ARG;
        }
        if (desc->dtype != BM_RAND_F64) {
            float tlo = (float)desc->trunc_lo;
            float thi = (float)desc->trunc_hi;
            if (!isfinite(tlo) || !isfinite(thi) || !(tlo < thi)) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

bm_status bm_rand_sobol_desc_check(const bm_rand_sobol_desc *desc)
{
    if (desc == NULL || !valid_dtype(desc->dtype) || desc->n_points == 0ull ||
        desc->dim == 0u || desc->dim > BM_RAND_SOBOL_MAX_DIM) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~(BM_RAND_SOBOL_SCRAMBLE | BM_RAND_SOBOL_NORMAL)) !=
        0u) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & BM_RAND_SOBOL_NORMAL) != 0u &&
        desc->dtype == BM_RAND_U32) {
        return BM_ERR_ARG;
    }
    const uint64_t lim = 1ull << 32;
    if (desc->offset >= lim || desc->n_points > lim - desc->offset) {
        return BM_ERR_ARG;
    }
    const size_t eb = dtype_bytes(desc->dtype);
    if (desc->n_points > (uint64_t)(SIZE_MAX / ((size_t)desc->dim * eb))) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_rand_categorical_desc_check(const bm_rand_categorical_desc *desc)
{
    if (desc == NULL || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->logit_dtype != BM_RAND_F32 && desc->logit_dtype != BM_RAND_F16) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->vocab == 0u ||
        desc->vocab > BM_RAND_CATEGORICAL_MAX_VOCAB ||
        desc->num_samples == 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->temperature) || !(desc->temperature > 0.0f) ||
        !isfinite((float)(1.0 / (double)desc->temperature))) {
        return BM_ERR_ARG;
    }
    const size_t eb = dtype_bytes(desc->logit_dtype);
    if ((uint64_t)desc->batch > (uint64_t)(SIZE_MAX / ((size_t)desc->vocab * eb))) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)desc->batch >
        (uint64_t)(SIZE_MAX / ((size_t)desc->num_samples * sizeof(uint32_t)))) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_rand_gbm_option_check(const bm_rand_gbm_option *opt)
{
    if (opt == NULL || opt->pad0 != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(opt->s0) || !(opt->s0 > 0.0f) || !isfinite(opt->strike) ||
        !(opt->strike >= 0.0f) || !isfinite(opt->rate) ||
        !isfinite(opt->sigma) || !(opt->sigma >= 0.0f) ||
        !isfinite(opt->maturity) || !(opt->maturity > 0.0f)) {
        return BM_ERR_ARG;
    }
    if (opt->is_put > 1u || opt->is_asian > 1u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_rand_mc_gbm_desc_check(const bm_rand_mc_gbm_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~(BM_RAND_MC_ANTITHETIC | BM_RAND_MC_SOBOL)) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n_options == 0u || desc->n_options > BM_RAND_MC_MAX_OPTIONS ||
        desc->n_paths == 0u || desc->n_steps == 0u ||
        desc->n_steps > BM_RAND_MC_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & BM_RAND_MC_ANTITHETIC) != 0u &&
        (desc->n_paths < 2u || (desc->n_paths & 1u) != 0u)) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & BM_RAND_MC_SOBOL) != 0u) {
        if (desc->n_steps > BM_RAND_SOBOL_MAX_DIM) {
            return BM_ERR_ARG;
        }
        const uint64_t n_eff = (desc->flags & BM_RAND_MC_ANTITHETIC) != 0u
                                   ? (uint64_t)(desc->n_paths >> 1)
                                   : (uint64_t)desc->n_paths;
        const uint64_t lim = 1ull << 32;
        if (desc->offset >= lim || n_eff > lim - desc->offset) {
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared Parameter Helpers (used by both CPU and Metal GPU)
// ---------------------------------------------------------------------------

__attribute__((visibility("hidden"))) void
bm_rand_uniform_bounds_f32(double low, double high, uint32_t flags,
                           float *lo_out, float *span_out, float *lo_clamp_out,
                           float *hi_clamp_out)
{
    const float lo = (float)low;
    const float hi = (float)high;
    const float span = (float)(high - low);
    float hi_cl = nextafterf(hi, lo);
    float lo_cl = lo;
    if ((flags & BM_RAND_UNIFORM_OPEN) != 0u) {
        lo_cl = nextafterf(lo, hi);
        if (!(lo_cl <= hi_cl)) {
            lo_cl = lo;
            hi_cl = hi;
        }
    }
    *lo_out = lo;
    *span_out = span;
    *lo_clamp_out = lo_cl;
    *hi_clamp_out = hi_cl;
}

__attribute__((visibility("hidden"))) void
bm_rand_uniform_bounds_f16(double low, double high, uint32_t flags,
                           uint16_t *lo_clamp_out, uint16_t *hi_clamp_out)
{
    uint16_t lo_b = f32_to_f16_bits((float)low);
    uint16_t hi_b = f32_to_f16_bits((float)high);
    uint16_t hi_cl = f16_nextdown(hi_b);
    uint16_t lo_cl = lo_b;
    if ((flags & BM_RAND_UNIFORM_OPEN) != 0u) {
        uint16_t lo_n = f16_nextup(lo_b);
        if (f16_bits_to_f32(lo_n) <= f16_bits_to_f32(hi_cl)) {
            lo_cl = lo_n;
        }
    }
    *lo_clamp_out = lo_cl;
    *hi_clamp_out = hi_cl;
}

__attribute__((visibility("hidden"))) void
bm_rand_trunc_params(double mean, double stddev, double trunc_lo,
                     double trunc_hi, float *pa_out, float *span_out,
                     float *sign_out, float *lo_out, float *hi_out)
{
    const double a = (trunc_lo - mean) / stddev;
    const double b = (trunc_hi - mean) / stddev;
    double lo_s = a;
    double hi_s = b;
    float sgn = 1.0f;
    if (a > 0.0 && b > 0.0) {
        lo_s = -b;
        hi_s = -a;
        sgn = -1.0f;
    }
    const double pa = 0.5 * erfc(-lo_s * RAND_SQRT1_2);
    const double pb = 0.5 * erfc(-hi_s * RAND_SQRT1_2);
    *pa_out = (float)pa;
    *span_out = (float)(pb - pa);
    *sign_out = sgn;
    *lo_out = (float)trunc_lo;
    *hi_out = (float)trunc_hi;
}

// ---------------------------------------------------------------------------
// Exact Salmon et al. (SC11) Philox-4x32-10 Bijection (Scalar & 4-Way NEON)
// ---------------------------------------------------------------------------

void bm_rand_philox4x32_10(const uint32_t ctr[4], const uint32_t key[2],
                           uint32_t out[4])
{
    uint32_t c0 = ctr[0], c1 = ctr[1], c2 = ctr[2], c3 = ctr[3];
    uint32_t k0 = key[0], k1 = key[1];
    for (int s = 0; s < 10; s++) {
        uint64_t p0 = (uint64_t)RAND_PHILOX_M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)RAND_PHILOX_M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += RAND_PHILOX_W0;
        k1 += RAND_PHILOX_W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

typedef struct philox_keys_v {
    uint32x4_t k0[10];
    uint32x4_t k1[10];
    uint32_t sk0[10];
    uint32_t sk1[10];
} philox_keys_v;

static inline void philox_keys_init(philox_keys_v *pk, uint64_t seed)
{
    uint32_t k0 = (uint32_t)seed;
    uint32_t k1 = (uint32_t)(seed >> 32);
    for (int s = 0; s < 10; s++) {
        pk->sk0[s] = k0;
        pk->sk1[s] = k1;
        pk->k0[s] = vdupq_n_u32(k0);
        pk->k1[s] = vdupq_n_u32(k1);
        k0 += RAND_PHILOX_W0;
        k1 += RAND_PHILOX_W1;
    }
}

#define PHILOX_SCALAR_STEP(C0, C1, C2, C3, K0, K1)                             \
    do {                                                                       \
        uint64_t _p0 = (uint64_t)RAND_PHILOX_M0 * (uint64_t)(C0);              \
        uint64_t _p1 = (uint64_t)RAND_PHILOX_M1 * (uint64_t)(C2);              \
        (C0) = (uint32_t)(_p1 >> 32) ^ (C1) ^ (K0);                            \
        (C1) = (uint32_t)_p1;                                                  \
        (C2) = (uint32_t)(_p0 >> 32) ^ (C3) ^ (K1);                            \
        (C3) = (uint32_t)_p0;                                                  \
    } while (0)

#define PHILOX_NEON_STEP(C0, C1, C2, C3, K0, K1)                               \
    do {                                                                       \
        uint64x2_t _p0l = vmull_u32(vget_low_u32(C0), vm0);                    \
        uint64x2_t _p0h = vmull_high_u32(C0, vm0q);                            \
        uint32x4_t _l0 = vuzp1q_u32(vreinterpretq_u32_u64(_p0l),               \
                                    vreinterpretq_u32_u64(_p0h));              \
        uint32x4_t _h0 = vuzp2q_u32(vreinterpretq_u32_u64(_p0l),               \
                                    vreinterpretq_u32_u64(_p0h));              \
        uint64x2_t _p1l = vmull_u32(vget_low_u32(C2), vm1);                    \
        uint64x2_t _p1h = vmull_high_u32(C2, vm1q);                            \
        uint32x4_t _l1 = vuzp1q_u32(vreinterpretq_u32_u64(_p1l),               \
                                    vreinterpretq_u32_u64(_p1h));              \
        uint32x4_t _h1 = vuzp2q_u32(vreinterpretq_u32_u64(_p1l),               \
                                    vreinterpretq_u32_u64(_p1h));              \
        uint32x4_t _n0 = veorq_u32(veorq_u32(_h1, C1), K0);                    \
        uint32x4_t _n2 = veorq_u32(veorq_u32(_h0, C3), K1);                    \
        C0 = _n0;                                                              \
        C1 = _l1;                                                              \
        C2 = _n2;                                                              \
        C3 = _l0;                                                              \
    } while (0)

static inline void philox4x32_neon4(uint32x4_t *c0, uint32x4_t *c1,
                                    uint32x4_t *c2, uint32x4_t *c3,
                                    const philox_keys_v *pk)
{
    const uint32x2_t vm0 = vdup_n_u32(RAND_PHILOX_M0);
    const uint32x4_t vm0q = vdupq_n_u32(RAND_PHILOX_M0);
    const uint32x2_t vm1 = vdup_n_u32(RAND_PHILOX_M1);
    const uint32x4_t vm1q = vdupq_n_u32(RAND_PHILOX_M1);
    uint32x4_t a0 = *c0, a1 = *c1, a2 = *c2, a3 = *c3;
    for (int s = 0; s < 10; s++) {
        PHILOX_NEON_STEP(a0, a1, a2, a3, pk->k0[s], pk->k1[s]);
    }
    *c0 = a0;
    *c1 = a1;
    *c2 = a2;
    *c3 = a3;
}

static inline void philox4x32_neon8(uint32x4_t *a0, uint32x4_t *a1,
                                    uint32x4_t *a2, uint32x4_t *a3,
                                    uint32x4_t *b0, uint32x4_t *b1,
                                    uint32x4_t *b2, uint32x4_t *b3,
                                    const philox_keys_v *pk)
{
    const uint32x2_t vm0 = vdup_n_u32(RAND_PHILOX_M0);
    const uint32x4_t vm0q = vdupq_n_u32(RAND_PHILOX_M0);
    const uint32x2_t vm1 = vdup_n_u32(RAND_PHILOX_M1);
    const uint32x4_t vm1q = vdupq_n_u32(RAND_PHILOX_M1);
    uint32x4_t x0 = *a0, x1 = *a1, x2 = *a2, x3 = *a3;
    uint32x4_t y0 = *b0, y1 = *b1, y2 = *b2, y3 = *b3;
    for (int s = 0; s < 10; s++) {
        PHILOX_NEON_STEP(x0, x1, x2, x3, pk->k0[s], pk->k1[s]);
        PHILOX_NEON_STEP(y0, y1, y2, y3, pk->k0[s], pk->k1[s]);
    }
    *a0 = x0;
    *a1 = x1;
    *a2 = x2;
    *a3 = x3;
    *b0 = y0;
    *b1 = y1;
    *b2 = y2;
    *b3 = y3;
}

// ---------------------------------------------------------------------------
// Bit-Exact Shared FP32 Math Primitives (Scalar + NEON == Metal GPU)
// ---------------------------------------------------------------------------

static inline float rand_u_open_f32_s(uint32_t u)
{
    return fmaf((float)(u >> 9), 0x1.0p-23f, 0x1.0p-24f);
}

static inline float32x4_t rand_u_open_f32_v(uint32x4_t u)
{
    return vfmaq_f32(vdupq_n_f32(0x1.0p-24f),
                     vcvtq_f32_u32(vshrq_n_u32(u, 9)),
                     vdupq_n_f32(0x1.0p-23f));
}

static inline float rand_log_f32_s(float x)
{
    uint32_t xi = f32_to_bits(x);
    uint32_t tmp = xi - 0x3f3504f3u;
    int32_t e = (int32_t)tmp >> 23;
    float m = bits_to_f32((tmp & 0x007fffffu) + 0x3f3504f3u);

    float r = m - 1.0f;
    float r2 = r * r;
    float r4 = r2 * r2;
    float r8 = r4 * r4;

    float p0 = fmaf(0x1.555548p-2f, r, -0x1.fffffep-2f);
    float p1 = fmaf(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);
    float p2 = fmaf(0x1.22463ep-3f, r, -0x1.548f8cp-3f);
    float p3 = fmaf(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);
    float poly = r2 * fmaf(r8, -0x1.4a4e3cp-4f,
                           fmaf(r4, fmaf(r2, p3, p2), fmaf(r2, p1, p0)));

    float ef = (float)e;
    float lo = fmaf(ef, 1.428606765330187045e-6f, poly);
    return fmaf(ef, 0.693145751953125f, r + lo);
}

static inline float32x4_t rand_log_f32_v(float32x4_t x)
{
    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t tmp = vsubq_u32(xi, vdupq_n_u32(0x3f3504f3u));
    int32x4_t e = vshrq_n_s32(vreinterpretq_s32_u32(tmp), 23);
    float32x4_t m = vreinterpretq_f32_u32(
        vaddq_u32(vandq_u32(tmp, vdupq_n_u32(0x007fffffu)),
                  vdupq_n_u32(0x3f3504f3u)));

    float32x4_t r = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t r4 = vmulq_f32(r2, r2);
    float32x4_t r8 = vmulq_f32(r4, r4);

    float32x4_t p0 = vfmaq_f32(vdupq_n_f32(-0x1.fffffep-2f),
                               vdupq_n_f32(0x1.555548p-2f), r);
    float32x4_t p1 = vfmaq_f32(vdupq_n_f32(-0x1.0001f8p-2f),
                               vdupq_n_f32(0x1.99a7b6p-3f), r);
    float32x4_t p2 = vfmaq_f32(vdupq_n_f32(-0x1.548f8cp-3f),
                               vdupq_n_f32(0x1.22463ep-3f), r);
    float32x4_t p3 = vfmaq_f32(vdupq_n_f32(-0x1.0bb94cp-3f),
                               vdupq_n_f32(0x1.088b42p-3f), r);
    float32x4_t poly = vmulq_f32(
        r2, vfmaq_f32(vfmaq_f32(vfmaq_f32(p0, r2, p1), r4,
                                vfmaq_f32(p2, r2, p3)),
                      r8, vdupq_n_f32(-0x1.4a4e3cp-4f)));

    float32x4_t ef = vcvtq_f32_s32(e);
    float32x4_t lo = vfmaq_f32(poly, ef, vdupq_n_f32(1.428606765330187045e-6f));
    return vfmaq_f32(vaddq_f32(r, lo), ef, vdupq_n_f32(0.693145751953125f));
}

static inline void rand_sincospi2_f32_s(float u, float *sn, float *cs)
{
    float u4 = u * 4.0f;
    float qf = rintf(u4);
    uint32_t q = (uint32_t)(int32_t)qf;
    float t = u4 - qf;
    float t2 = t * t;
    float t4 = t2 * t2;

    float s01 = fmaf(t2, -0x1.4abbcep-1f, 0x1.921fb6p+0f);
    float s23 = fmaf(t2, -0x1.32ca9ep-8f, 0x1.466bbap-4f);
    float sr = t * fmaf(t4, fmaf(t4, 0x1.4bc87ap-13f, s23), s01);

    float c01 = fmaf(t2, 0x1.03c1f0p-2f, -0x1.3bd3ccp+0f);
    float c23 = fmaf(t2, 0x1.e1ece8p-11f, -0x1.55d3c2p-6f);
    float cr = fmaf(t2, fmaf(t4, fmaf(t4, -0x1.a20280p-16f, c23), c01), 1.0f);

    int sw = (q & 1u) != 0u;
    uint32_t s_neg = (q & 2u) << 30;
    uint32_t c_neg = ((q + 1u) & 2u) << 30;
    *sn = bits_to_f32(f32_to_bits(sw ? cr : sr) ^ s_neg);
    *cs = bits_to_f32(f32_to_bits(sw ? sr : cr) ^ c_neg);
}

static inline void rand_sincospi2_f32_v(float32x4_t u, float32x4_t *sn,
                                        float32x4_t *cs)
{
    float32x4_t u4 = vmulq_f32(u, vdupq_n_f32(4.0f));
    float32x4_t qf = vrndnq_f32(u4);
    uint32x4_t q = vreinterpretq_u32_s32(vcvtq_s32_f32(qf));
    float32x4_t t = vsubq_f32(u4, qf);
    float32x4_t t2 = vmulq_f32(t, t);
    float32x4_t t4 = vmulq_f32(t2, t2);

    float32x4_t s01 =
        vfmaq_f32(vdupq_n_f32(0x1.921fb6p+0f), vdupq_n_f32(-0x1.4abbcep-1f), t2);
    float32x4_t s23 =
        vfmaq_f32(vdupq_n_f32(0x1.466bbap-4f), vdupq_n_f32(-0x1.32ca9ep-8f), t2);
    float32x4_t sr = vmulq_f32(
        t, vfmaq_f32(s01, t4,
                     vfmaq_f32(s23, t4, vdupq_n_f32(0x1.4bc87ap-13f))));

    float32x4_t c01 = vfmaq_f32(vdupq_n_f32(-0x1.3bd3ccp+0f),
                                vdupq_n_f32(0x1.03c1f0p-2f), t2);
    float32x4_t c23 = vfmaq_f32(vdupq_n_f32(-0x1.55d3c2p-6f),
                                vdupq_n_f32(0x1.e1ece8p-11f), t2);
    float32x4_t cr = vfmaq_f32(
        vdupq_n_f32(1.0f), t2,
        vfmaq_f32(c01, t4, vfmaq_f32(c23, t4, vdupq_n_f32(-0x1.a20280p-16f))));

    uint32x4_t sw = vtstq_u32(q, vdupq_n_u32(1u));
    uint32x4_t s_neg = vshlq_n_u32(vandq_u32(q, vdupq_n_u32(2u)), 30);
    uint32x4_t c_neg = vshlq_n_u32(
        vandq_u32(vaddq_u32(q, vdupq_n_u32(1u)), vdupq_n_u32(2u)), 30);
    float32x4_t s = vbslq_f32(sw, cr, sr);
    float32x4_t c = vbslq_f32(sw, sr, cr);
    *sn = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(s), s_neg));
    *cs = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(c), c_neg));
}

static inline float rand_norminv_f32_s(float p)
{
    const float q = (p < 0.5f) ? p : (1.0f - p);
    const float x = fmaf(2.0f, p, -1.0f);
    const float prod = 4.0f * (q * (1.0f - q));
    const float w = -rand_log_f32_s(prod);
    if (w < 5.0f) {
        const float t = w - 2.5f;
        float acc = -0x1.a8af9ap-27f;
        acc = fmaf(acc, t, 0x1.1ae062p-25f);
        acc = fmaf(acc, t, 0x1.616078p-21f);
        acc = fmaf(acc, t, -0x1.48b1b8p-18f);
        acc = fmaf(acc, t, -0x1.d6b5f2p-18f);
        acc = fmaf(acc, t, 0x1.43c9f6p-12f);
        acc = fmaf(acc, t, -0x1.d06dacp-10f);
        acc = fmaf(acc, t, -0x1.832b1ep-8f);
        acc = fmaf(acc, t, 0x1.652c5cp-2f);
        acc = fmaf(acc, t, 0x1.0fc8bcp+1f);
        return x * acc;
    }
    const float s = sqrtf(w);
    float mag;
    if (s < 6.0f) {
        const float t = s - 4.0f;
        float acc = 0x1.149aa8p-22f;
        acc = fmaf(acc, t, 0x1.5dc430p-22f);
        acc = fmaf(acc, t, -0x1.b6d3dep-18f);
        acc = fmaf(acc, t, 0x1.003b5ep-16f);
        acc = fmaf(acc, t, -0x1.3cb620p-17f);
        acc = fmaf(acc, t, -0x1.326e04p-14f);
        acc = fmaf(acc, t, 0x1.6436aep-11f);
        acc = fmaf(acc, t, -0x1.01bc12p-8f);
        acc = fmaf(acc, t, 0x1.1f0704p-6f);
        acc = fmaf(acc, t, 0x1.5b8998p+0f);
        mag = s * acc;
    } else {
        // Extreme tail fallback (truncated normal intervals beyond 5.5 sigma)
        const float rq = sqrtf(-2.0f * rand_log_f32_s(q));
        float num = -7.784894002430293e-3f;
        num = fmaf(num, rq, -3.223964580411365e-1f);
        num = fmaf(num, rq, -2.400758277161838e+0f);
        num = fmaf(num, rq, -2.549732539343734e+0f);
        num = fmaf(num, rq, 4.374664141464968e+0f);
        num = fmaf(num, rq, 2.938163982698783e+0f);
        float den = 7.784695709041462e-3f;
        den = fmaf(den, rq, 3.224671290700398e-1f);
        den = fmaf(den, rq, 2.445134137142996e+0f);
        den = fmaf(den, rq, 3.754408661907416e+0f);
        den = fmaf(den, rq, 1.0f);
        mag = -(num / den);
    }
    return (p < 0.5f) ? -mag : mag;
}

static inline double rand_norminv_f64(double p)
{
    static const double a[6] = {
        -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
        1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[5] = {
        -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
        6.680131188771972e+01,  -1.328068155288572e+01};
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00};
    static const double d[4] = {
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
        3.754408661907416e+00};

    double z;
    if (p < 0.02425) {
        double q = sqrt(-2.0 * log(p));
        z = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q +
             c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p <= 1.0 - 0.02425) {
        double q = p - 0.5;
        double r = q * q;
        z = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r +
             a[5]) *
            q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r +
             1.0);
    } else {
        double q = sqrt(-2.0 * log(1.0 - p));
        z = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q +
              c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    // One Halley refinement achieves <= 1 ULP in float64
    double e = 0.5 * erfc(-z * RAND_SQRT1_2) - p;
    double u = e * RAND_SQRT2PI * exp(0.5 * z * z);
    z -= u / (1.0 + 0.5 * z * u);
    return z;
}

static inline float64x2_t rand_exp_f64_v(float64x2_t x)
{
    float64x2_t xf =
        vminq_f64(vmaxq_f64(x, vdupq_n_f64(-700.0)), vdupq_n_f64(700.0));
    float64x2_t kd = vrndnq_f64(vmulq_f64(xf, vdupq_n_f64(0x1.71547652b82fep+0)));
    float64x2_t r = vfmsq_f64(xf, kd, vdupq_n_f64(0x1.62e42fefa39efp-1));
    r = vfmsq_f64(r, kd, vdupq_n_f64(0x1.abc9e3b39803fp-56));
    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(1.0), vdupq_n_f64(1.0), r);
    float64x2_t p23 =
        vfmaq_f64(vdupq_n_f64(0.5), vdupq_n_f64(0x1.5555555555555p-3), r);
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(0x1.5555555555555p-5),
                                vdupq_n_f64(0x1.1111111111111p-7), r);
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(0x1.6c16c16c16c17p-10),
                                vdupq_n_f64(0x1.a01a01a01a01ap-13), r);
    float64x2_t p89 = vfmaq_f64(vdupq_n_f64(0x1.a01a01a01a01ap-16),
                                vdupq_n_f64(0x1.71de3a556c734p-19), r);
    float64x2_t p1011 = vfmaq_f64(vdupq_n_f64(0x1.27e4fb7789f5cp-22),
                                  vdupq_n_f64(0x1.ae64567f544e4p-26), r);
    float64x2_t hi = vfmaq_f64(p89, r2, p1011);
    float64x2_t mid = vfmaq_f64(p45, r2, p67);
    float64x2_t poly =
        vfmaq_f64(vfmaq_f64(p01, r2, p23), r4, vfmaq_f64(mid, r4, hi));
    int64x2_t ki = vcvtq_s64_f64(kd);
    float64x2_t sc = vreinterpretq_f64_s64(
        vshlq_n_s64(vaddq_s64(ki, vdupq_n_s64(1023)), 52));
    return vmulq_f64(poly, sc);
}

// ---------------------------------------------------------------------------
// 4x4 Interleaving Store (Non-Temporal STNP for Large Write-Only Arrays)
// ---------------------------------------------------------------------------

static inline void store_4x4_u32(uint32_t *dst, uint32x4_t a, uint32x4_t b,
                                 uint32x4_t c, uint32x4_t d, int use_nt)
{
#if !RAND_SANITIZED
    if (use_nt && (((uintptr_t)dst & 15u) == 0u)) {
        uint32x4_t t0 = vtrn1q_u32(a, b);
        uint32x4_t t1 = vtrn2q_u32(a, b);
        uint32x4_t t2 = vtrn1q_u32(c, d);
        uint32x4_t t3 = vtrn2q_u32(c, d);
        uint64x2_t u0 = vreinterpretq_u64_u32(t0);
        uint64x2_t u1 = vreinterpretq_u64_u32(t1);
        uint64x2_t u2 = vreinterpretq_u64_u32(t2);
        uint64x2_t u3 = vreinterpretq_u64_u32(t3);
        uint32x4_t r0 = vreinterpretq_u32_u64(vtrn1q_u64(u0, u2));
        uint32x4_t r1 = vreinterpretq_u32_u64(vtrn1q_u64(u1, u3));
        uint32x4_t r2 = vreinterpretq_u32_u64(vtrn2q_u64(u0, u2));
        uint32x4_t r3 = vreinterpretq_u32_u64(vtrn2q_u64(u1, u3));
        __asm__ volatile("stnp %q0, %q1, [%2]\n\t"
                         "stnp %q3, %q4, [%2, #32]"
                         :
                         : "w"(r0), "w"(r1), "r"(dst), "w"(r2), "w"(r3)
                         : "memory");
        return;
    }
#else
    (void)use_nt;
#endif
    uint32x4x4_t q = {{a, b, c, d}};
    vst4q_u32(dst, q);
}

static inline void store_4x4_f32(float *dst, float32x4_t a, float32x4_t b,
                                 float32x4_t c, float32x4_t d, int use_nt)
{
    store_4x4_u32((uint32_t *)dst, vreinterpretq_u32_f32(a),
                  vreinterpretq_u32_f32(b), vreinterpretq_u32_f32(c),
                  vreinterpretq_u32_f32(d), use_nt);
}

static inline void store_4x4_f16(uint16_t *dst, float32x4_t a, float32x4_t b,
                                 float32x4_t c, float32x4_t d,
                                 float16x4_t v_lo, float16x4_t v_hi, int clamp)
{
    float16x4_t h0 = vcvt_f16_f32(a);
    float16x4_t h1 = vcvt_f16_f32(b);
    float16x4_t h2 = vcvt_f16_f32(c);
    float16x4_t h3 = vcvt_f16_f32(d);
    if (clamp) {
        h0 = vmin_f16(vmax_f16(h0, v_lo), v_hi);
        h1 = vmin_f16(vmax_f16(h1, v_lo), v_hi);
        h2 = vmin_f16(vmax_f16(h2, v_lo), v_hi);
        h3 = vmin_f16(vmax_f16(h3, v_lo), v_hi);
    }
    uint16x4x4_t q = {{vreinterpret_u16_f16(h0), vreinterpret_u16_f16(h1),
                       vreinterpret_u16_f16(h2), vreinterpret_u16_f16(h3)}};
    vst4_u16(dst, q);
}

// ---------------------------------------------------------------------------
// 1. Philox-4x32-10 Uniform Generator (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct cpu_uniform_job {
    const bm_rand_uniform_desc *desc;
    void *out;
    uint64_t base_start;
    uint64_t total_count;
    uint32_t parts;
    int use_nt;
    philox_keys_v pk;
    float lo_f;
    float span_f;
    float lo_cl_f;
    float hi_cl_f;
    uint16_t lo_cl_h;
    uint16_t hi_cl_h;
    int is_std_01;
} cpu_uniform_job;

static inline float uniform_map_f32_s(uint32_t u, const cpu_uniform_job *j)
{
    if ((j->desc->flags & BM_RAND_UNIFORM_OPEN) != 0u) {
        float uo = rand_u_open_f32_s(u);
        if (j->is_std_01) {
            return uo;
        }
        float v = fmaf(uo, j->span_f, j->lo_f);
        if (v < j->lo_cl_f) {
            v = j->lo_cl_f;
        }
        if (v > j->hi_cl_f) {
            v = j->hi_cl_f;
        }
        return v;
    }
    float u01 = (float)(u >> 8) * 0x1.0p-24f;
    if (j->is_std_01) {
        return u01;
    }
    float v = fmaf(u01, j->span_f, j->lo_f);
    if (v > j->hi_cl_f) {
        v = j->hi_cl_f;
    }
    return v;
}

static inline float32x4_t uniform_map_f32_v(uint32x4_t u,
                                            const cpu_uniform_job *j)
{
    if ((j->desc->flags & BM_RAND_UNIFORM_OPEN) != 0u) {
        float32x4_t uo = rand_u_open_f32_v(u);
        if (j->is_std_01) {
            return uo;
        }
        float32x4_t v =
            vfmaq_f32(vdupq_n_f32(j->lo_f), uo, vdupq_n_f32(j->span_f));
        return vminq_f32(vmaxq_f32(v, vdupq_n_f32(j->lo_cl_f)),
                         vdupq_n_f32(j->hi_cl_f));
    }
    float32x4_t u01 =
        vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(u, 8)), vdupq_n_f32(0x1.0p-24f));
    if (j->is_std_01) {
        return u01;
    }
    float32x4_t v =
        vfmaq_f32(vdupq_n_f32(j->lo_f), u01, vdupq_n_f32(j->span_f));
    return vminq_f32(v, vdupq_n_f32(j->hi_cl_f));
}

static inline uint16_t uniform_map_f16_s(uint32_t u, const cpu_uniform_job *j)
{
    float v = uniform_map_f32_s(u, j);
    uint16_t b = f32_to_f16_bits(v);
    float vf = f16_bits_to_f32(b);
    float lo_v = f16_bits_to_f32(j->lo_cl_h);
    float hi_v = f16_bits_to_f32(j->hi_cl_h);
    if (vf < lo_v) {
        b = j->lo_cl_h;
    }
    if (vf > hi_v) {
        b = j->hi_cl_h;
    }
    return b;
}

static inline double uniform_map_f64_s(uint32_t u0, uint32_t u1,
                                       const bm_rand_uniform_desc *d)
{
    const uint64_t r53 =
        ((uint64_t)(u0 >> 5) << 26) | (uint64_t)(u1 >> 6); // 53 bits in [0,2^53)
    double u;
    if ((d->flags & BM_RAND_UNIFORM_OPEN) != 0u) {
        // Exact 53-bit midpoint in [2^-53, 1 - 2^-53]
        u = ((double)(r53 >> 1) + 0.5) * 0x1.0p-52;
    } else {
        u = (double)r53 * 0x1.0p-53;
    }
    if (d->low == 0.0 && d->high == 1.0) {
        return u;
    }
    double v = fma(u, d->high - d->low, d->low);
    if ((d->flags & BM_RAND_UNIFORM_OPEN) != 0u) {
        double lo_n = nextafter(d->low, d->high);
        if (v < lo_n) {
            v = lo_n;
        }
    }
    double hi_p = nextafter(d->high, d->low);
    if (v > hi_p) {
        v = hi_p;
    }
    return v;
}

static inline void load_blk4_ctr(uint64_t blk, uint32x4_t *c0, uint32x4_t *c1)
{
    uint32_t a0[4] = {(uint32_t)blk, (uint32_t)(blk + 1ull),
                      (uint32_t)(blk + 2ull), (uint32_t)(blk + 3ull)};
    uint32_t a1[4] = {(uint32_t)(blk >> 32), (uint32_t)((blk + 1ull) >> 32),
                      (uint32_t)((blk + 2ull) >> 32),
                      (uint32_t)((blk + 3ull) >> 32)};
    *c0 = vld1q_u32(a0);
    *c1 = vld1q_u32(a1);
}

static __attribute__((noinline)) uint64_t
uniform_f32_01_hybrid_loop(float *dst, uint64_t off0, uint64_t i, uint64_t p1,
                           const philox_keys_v *pk, int use_nt)
{
    const uint32x2_t vm0 = vdup_n_u32(RAND_PHILOX_M0);
    const uint32x4_t vm0q = vdupq_n_u32(RAND_PHILOX_M0);
    const uint32x2_t vm1 = vdup_n_u32(RAND_PHILOX_M1);
    const uint32x4_t vm1q = vdupq_n_u32(RAND_PHILOX_M1);
    const uint32x4_t vzero = vdupq_n_u32(0u);
    const float32x4_t sc = vdupq_n_f32(0x1.0p-24f);
    for (; i + 32ull <= p1; i += 32ull) {
        const uint64_t blk = (off0 + i) >> 2;
        uint32x4_t n0, n1, n2 = vzero, n3 = vzero;
        load_blk4_ctr(blk, &n0, &n1);
        const uint64_t k4 = blk + 4ull, k5 = blk + 5ull;
        const uint64_t k6 = blk + 6ull, k7 = blk + 7ull;
        uint32_t a0 = (uint32_t)k4, a1 = (uint32_t)(k4 >> 32), a2 = 0u, a3 = 0u;
        uint32_t b0 = (uint32_t)k5, b1 = (uint32_t)(k5 >> 32), b2 = 0u, b3 = 0u;
        uint32_t c0 = (uint32_t)k6, c1 = (uint32_t)(k6 >> 32), c2 = 0u, c3 = 0u;
        uint32_t d0 = (uint32_t)k7, d1 = (uint32_t)(k7 >> 32), d2 = 0u, d3 = 0u;
        for (int s = 0; s < 10; s++) {
            PHILOX_NEON_STEP(n0, n1, n2, n3, pk->k0[s], pk->k1[s]);
            const uint32_t sk0 = pk->sk0[s], sk1 = pk->sk1[s];
            PHILOX_SCALAR_STEP(a0, a1, a2, a3, sk0, sk1);
            PHILOX_SCALAR_STEP(b0, b1, b2, b3, sk0, sk1);
            PHILOX_SCALAR_STEP(c0, c1, c2, c3, sk0, sk1);
            PHILOX_SCALAR_STEP(d0, d1, d2, d3, sk0, sk1);
        }
        store_4x4_f32(dst + i,
                      vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(n0, 8)), sc),
                      vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(n1, 8)), sc),
                      vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(n2, 8)), sc),
                      vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(n3, 8)), sc), use_nt);
        uint32_t s0[4] = {a0, a1, a2, a3};
        uint32_t s1[4] = {b0, b1, b2, b3};
        uint32_t s2[4] = {c0, c1, c2, c3};
        uint32_t s3[4] = {d0, d1, d2, d3};
        float32x4_t f0 =
            vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(vld1q_u32(s0), 8)), sc);
        float32x4_t f1 =
            vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(vld1q_u32(s1), 8)), sc);
        float32x4_t f2 =
            vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(vld1q_u32(s2), 8)), sc);
        float32x4_t f3 =
            vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(vld1q_u32(s3), 8)), sc);
#if !RAND_SANITIZED
        if (use_nt && (((uintptr_t)(dst + i + 16ull) & 15u) == 0u)) {
            __asm__ volatile("stnp %q0, %q1, [%4]\n\t"
                             "stnp %q2, %q3, [%4, #32]\n\t"
                             :
                             : "w"(f0), "w"(f1), "w"(f2), "w"(f3),
                               "r"(dst + i + 16ull)
                             : "memory");
            continue;
        }
#endif
        vst1q_f32(dst + i + 16ull, f0);
        vst1q_f32(dst + i + 20ull, f1);
        vst1q_f32(dst + i + 24ull, f2);
        vst1q_f32(dst + i + 28ull, f3);
    }
    return i;
}

static void uniform_part(void *ctx, uint32_t idx)
{
    const cpu_uniform_job *j = (const cpu_uniform_job *)ctx;
    const bm_rand_uniform_desc *d = j->desc;
    const uint64_t total = j->total_count;
    // Align internal part boundaries to 32 elements (128 B for F32/U32)
    uint64_t p0 = (total * (uint64_t)idx) / (uint64_t)j->parts;
    uint64_t p1 = (total * (uint64_t)(idx + 1u)) / (uint64_t)j->parts;
    if (idx > 0u) {
        p0 &= ~31ull;
    }
    if (idx + 1u < j->parts) {
        p1 &= ~31ull;
    }
    if (p0 >= p1) {
        return;
    }

    const uint32_t key[2] = {(uint32_t)d->seed, (uint32_t)(d->seed >> 32)};
    const uint64_t off0 = d->offset + j->base_start;

    if (d->dtype == BM_RAND_F64) {
        double *dst = (double *)j->out + j->base_start;
        uint64_t i = p0;
        if (((off0 + i) & 1ull) != 0ull && i < p1) {
            uint64_t blk = (off0 + i) >> 1;
            uint32_t ctr[4] = {(uint32_t)blk, (uint32_t)(blk >> 32), 0u, 0u};
            uint32_t raw[4];
            bm_rand_philox4x32_10(ctr, key, raw);
            dst[i++] = uniform_map_f64_s(raw[2], raw[3], d);
        }
        const uint32x4_t vzero = vdupq_n_u32(0u);
        for (; i + 8ull <= p1; i += 8ull) {
            uint64_t blk = (off0 + i) >> 1;
            uint32x4_t c0, c1, c2 = vzero, c3 = vzero;
            load_blk4_ctr(blk, &c0, &c1);
            philox4x32_neon4(&c0, &c1, &c2, &c3, &j->pk);
            uint32_t w0[4], w1[4], w2[4], w3[4];
            vst1q_u32(w0, c0);
            vst1q_u32(w1, c1);
            vst1q_u32(w2, c2);
            vst1q_u32(w3, c3);
            for (int k = 0; k < 4; k++) {
                dst[i + (uint64_t)(2 * k)] = uniform_map_f64_s(w0[k], w1[k], d);
                dst[i + (uint64_t)(2 * k + 1)] =
                    uniform_map_f64_s(w2[k], w3[k], d);
            }
        }
        for (; i < p1; i++) {
            uint64_t g = off0 + i;
            uint64_t blk = g >> 1;
            uint32_t ctr[4] = {(uint32_t)blk, (uint32_t)(blk >> 32), 0u, 0u};
            uint32_t raw[4];
            bm_rand_philox4x32_10(ctr, key, raw);
            dst[i] = (g & 1ull) ? uniform_map_f64_s(raw[2], raw[3], d)
                                : uniform_map_f64_s(raw[0], raw[1], d);
        }
        return;
    }

    uint64_t i = p0;
    // Scalar head until (off0 + i) % 4 == 0
    while (i < p1 && ((off0 + i) & 3ull) != 0ull) {
        uint64_t g = off0 + i;
        uint64_t blk = g >> 2;
        uint32_t ctr[4] = {(uint32_t)blk, (uint32_t)(blk >> 32), 0u, 0u};
        uint32_t raw[4];
        bm_rand_philox4x32_10(ctr, key, raw);
        uint32_t u = raw[g & 3ull];
        if (d->dtype == BM_RAND_U32) {
            ((uint32_t *)j->out)[j->base_start + i] = u;
        } else if (d->dtype == BM_RAND_F32) {
            ((float *)j->out)[j->base_start + i] = uniform_map_f32_s(u, j);
        } else {
            ((uint16_t *)j->out)[j->base_start + i] = uniform_map_f16_s(u, j);
        }
        i++;
    }

    const uint32x4_t vzero = vdupq_n_u32(0u);
    if (d->dtype == BM_RAND_U32) {
        uint32_t *dst = (uint32_t *)j->out + j->base_start;
        for (; i + 32ull <= p1; i += 32ull) {
            uint64_t blk = (off0 + i) >> 2;
            uint32x4_t a0, a1, a2 = vzero, a3 = vzero;
            uint32x4_t b0, b1, b2 = vzero, b3 = vzero;
            load_blk4_ctr(blk, &a0, &a1);
            load_blk4_ctr(blk + 4ull, &b0, &b1);
            philox4x32_neon8(&a0, &a1, &a2, &a3, &b0, &b1, &b2, &b3, &j->pk);
            store_4x4_u32(dst + i, a0, a1, a2, a3, j->use_nt);
            store_4x4_u32(dst + i + 16ull, b0, b1, b2, b3, j->use_nt);
        }
        for (; i + 16ull <= p1; i += 16ull) {
            uint64_t blk = (off0 + i) >> 2;
            uint32x4_t a0, a1, a2 = vzero, a3 = vzero;
            load_blk4_ctr(blk, &a0, &a1);
            philox4x32_neon4(&a0, &a1, &a2, &a3, &j->pk);
            store_4x4_u32(dst + i, a0, a1, a2, a3, j->use_nt);
        }
    } else if (d->dtype == BM_RAND_F32) {
        float *dst = (float *)j->out + j->base_start;
        if (j->is_std_01 && (d->flags & BM_RAND_UNIFORM_OPEN) == 0u) {
            i = uniform_f32_01_hybrid_loop(dst, off0, i, p1, &j->pk, j->use_nt);
        } else {
            for (; i + 32ull <= p1; i += 32ull) {
                uint64_t blk = (off0 + i) >> 2;
                uint32x4_t a0, a1, a2 = vzero, a3 = vzero;
                uint32x4_t b0, b1, b2 = vzero, b3 = vzero;
                load_blk4_ctr(blk, &a0, &a1);
                load_blk4_ctr(blk + 4ull, &b0, &b1);
                philox4x32_neon8(&a0, &a1, &a2, &a3, &b0, &b1, &b2, &b3,
                                 &j->pk);
                store_4x4_f32(dst + i, uniform_map_f32_v(a0, j),
                              uniform_map_f32_v(a1, j),
                              uniform_map_f32_v(a2, j),
                              uniform_map_f32_v(a3, j), j->use_nt);
                store_4x4_f32(dst + i + 16ull, uniform_map_f32_v(b0, j),
                              uniform_map_f32_v(b1, j),
                              uniform_map_f32_v(b2, j),
                              uniform_map_f32_v(b3, j), j->use_nt);
            }
        }
        for (; i + 16ull <= p1; i += 16ull) {
            uint64_t blk = (off0 + i) >> 2;
            uint32x4_t a0, a1, a2 = vzero, a3 = vzero;
            load_blk4_ctr(blk, &a0, &a1);
            philox4x32_neon4(&a0, &a1, &a2, &a3, &j->pk);
            store_4x4_f32(dst + i, uniform_map_f32_v(a0, j),
                          uniform_map_f32_v(a1, j), uniform_map_f32_v(a2, j),
                          uniform_map_f32_v(a3, j), j->use_nt);
        }
    } else {
        uint16_t *dst = (uint16_t *)j->out + j->base_start;
        float16x4_t v_lo = vreinterpret_f16_u16(vdup_n_u16(j->lo_cl_h));
        float16x4_t v_hi = vreinterpret_f16_u16(vdup_n_u16(j->hi_cl_h));
        for (; i + 16ull <= p1; i += 16ull) {
            uint64_t blk = (off0 + i) >> 2;
            uint32x4_t a0, a1, a2 = vzero, a3 = vzero;
            load_blk4_ctr(blk, &a0, &a1);
            philox4x32_neon4(&a0, &a1, &a2, &a3, &j->pk);
            store_4x4_f16(dst + i, uniform_map_f32_v(a0, j),
                          uniform_map_f32_v(a1, j), uniform_map_f32_v(a2, j),
                          uniform_map_f32_v(a3, j), v_lo, v_hi, 1);
        }
    }

    // Scalar tail
    while (i < p1) {
        uint64_t g = off0 + i;
        uint64_t blk = g >> 2;
        uint32_t ctr[4] = {(uint32_t)blk, (uint32_t)(blk >> 32), 0u, 0u};
        uint32_t raw[4];
        bm_rand_philox4x32_10(ctr, key, raw);
        uint32_t k0 = (uint32_t)(g & 3ull);
        for (uint32_t k = k0; k < 4u && i < p1; k++, i++) {
            uint32_t u = raw[k];
            if (d->dtype == BM_RAND_U32) {
                ((uint32_t *)j->out)[j->base_start + i] = u;
            } else if (d->dtype == BM_RAND_F32) {
                ((float *)j->out)[j->base_start + i] = uniform_map_f32_s(u, j);
            } else {
                ((uint16_t *)j->out)[j->base_start + i] =
                    uniform_map_f16_s(u, j);
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_rand_uniform_slice(const bm_rand_uniform_desc *desc, void *out,
                          uint64_t start, uint64_t count, uint32_t threads)
{
    bm_status st = bm_rand_uniform_desc_check(desc);
    if (st != BM_OK || out == NULL || start > desc->count ||
        count > desc->count - start) {
        return BM_ERR_ARG;
    }
    if (count == 0ull) {
        return BM_OK;
    }

    cpu_uniform_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.out = out;
    job.base_start = start;
    job.total_count = count;
    job.use_nt = ((size_t)count * dtype_bytes(desc->dtype) >= RAND_NT_MIN_BYTES);
    philox_keys_init(&job.pk, desc->seed);
    if (desc->dtype != BM_RAND_U32) {
        job.is_std_01 = (desc->low == 0.0 && desc->high == 1.0);
        bm_rand_uniform_bounds_f32(desc->low, desc->high, desc->flags,
                                   &job.lo_f, &job.span_f, &job.lo_cl_f,
                                   &job.hi_cl_f);
        if (desc->dtype == BM_RAND_F16) {
            bm_rand_uniform_bounds_f16(desc->low, desc->high, desc->flags,
                                       &job.lo_cl_h, &job.hi_cl_h);
        }
    }

    const uint32_t nt = choose_threads(threads, count, 16384ull, 4096ull);
    job.parts = nt;
    if (nt == 1u) {
        uniform_part(&job, 0u);
    } else {
        bm_sme_pool_run(uniform_part, &job, nt);
    }
    return BM_OK;
}

bm_status bm_cpu_rand_uniform(const bm_rand_uniform_desc *desc, void *out,
                              uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_rand_uniform_slice(desc, out, 0ull, desc->count, threads);
}

// ---------------------------------------------------------------------------
// 2. Fused Philox-4x32-10 + Box-Muller / Truncated Normal (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct cpu_normal_job {
    const bm_rand_normal_desc *desc;
    void *out;
    uint64_t base_start;
    uint64_t total_count;
    uint32_t parts;
    int use_nt;
    philox_keys_v pk;
    float mean_f;
    float std_f;
    int std_01;
    // Truncated normal params
    float pa_f;
    float pspan_f;
    float tsgn_f;
    float tlo_f;
    float thi_f;
    double pa_d;
    double pspan_d;
    double tsgn_d;
} cpu_normal_job;

static inline void box_muller_pair_f32_s(uint32_t u0, uint32_t u1,
                                         const cpu_normal_job *j, float *z0,
                                         float *z1)
{
    float a = rand_u_open_f32_s(u0);
    float b = rand_u_open_f32_s(u1);
    float rad = sqrtf(-2.0f * rand_log_f32_s(a));
    float sn, cs;
    rand_sincospi2_f32_s(b, &sn, &cs);
    float r0 = rad * cs;
    float r1 = rad * sn;
    if (!j->std_01) {
        r0 = fmaf(r0, j->std_f, j->mean_f);
        r1 = fmaf(r1, j->std_f, j->mean_f);
    }
    *z0 = r0;
    *z1 = r1;
}

static inline void box_muller_pair_f32_v(uint32x4_t u0, uint32x4_t u1,
                                         const cpu_normal_job *j,
                                         float32x4_t *z0, float32x4_t *z1)
{
    float32x4_t a = rand_u_open_f32_v(u0);
    float32x4_t b = rand_u_open_f32_v(u1);
    float32x4_t rad =
        vsqrtq_f32(vmulq_f32(vdupq_n_f32(-2.0f), rand_log_f32_v(a)));
    float32x4_t sn, cs;
    rand_sincospi2_f32_v(b, &sn, &cs);
    float32x4_t r0 = vmulq_f32(rad, cs);
    float32x4_t r1 = vmulq_f32(rad, sn);
    if (!j->std_01) {
        float32x4_t vm = vdupq_n_f32(j->mean_f);
        float32x4_t vs = vdupq_n_f32(j->std_f);
        r0 = vfmaq_f32(vm, r0, vs);
        r1 = vfmaq_f32(vm, r1, vs);
    }
    *z0 = r0;
    *z1 = r1;
}

static inline float trunc_normal_f32_s(uint32_t u, const cpu_normal_job *j)
{
    float uo = rand_u_open_f32_s(u);
    float x;
    if (j->pspan_f > 1e-35f) {
        float p = fmaf(uo, j->pspan_f, j->pa_f);
        if (p < 0x1.0p-120f) {
            p = 0x1.0p-120f;
        }
        if (p > 0x1.fffffep-1f) {
            p = 0x1.fffffep-1f;
        }
        float z = j->tsgn_f * rand_norminv_f32_s(p);
        x = fmaf(z, j->std_f, j->mean_f);
    } else {
        x = fmaf(uo, j->thi_f - j->tlo_f, j->tlo_f);
    }
    if (x < j->tlo_f) {
        x = j->tlo_f;
    }
    if (x > j->thi_f) {
        x = j->thi_f;
    }
    return x;
}

static inline double trunc_normal_f64_s(uint32_t u0, uint32_t u1,
                                        const cpu_normal_job *j)
{
    const bm_rand_normal_desc *d = j->desc;
    const uint64_t r53 = ((uint64_t)(u0 >> 5) << 26) | (uint64_t)(u1 >> 6);
    const double uo = ((double)(r53 >> 1) + 0.5) * 0x1.0p-52;
    double x;
    if (j->pspan_d > 1e-300) {
        double p = fma(uo, j->pspan_d, j->pa_d);
        if (p < 1e-300) {
            p = 1e-300;
        }
        if (p > 1.0 - 0x1.0p-53) {
            p = 1.0 - 0x1.0p-53;
        }
        double z = j->tsgn_d * rand_norminv_f64(p);
        x = fma(z, d->stddev, d->mean);
    } else {
        x = fma(uo, d->trunc_hi - d->trunc_lo, d->trunc_lo);
    }
    if (x < d->trunc_lo) {
        x = d->trunc_lo;
    }
    if (x > d->trunc_hi) {
        x = d->trunc_hi;
    }
    return x;
}

static inline void box_muller_pair_f64_s(const uint32_t raw[4],
                                         const bm_rand_normal_desc *d,
                                         double *z0, double *z1)
{
    const uint64_t r0 =
        ((uint64_t)(raw[0] >> 5) << 26) | (uint64_t)(raw[1] >> 6);
    const uint64_t r1 =
        ((uint64_t)(raw[2] >> 5) << 26) | (uint64_t)(raw[3] >> 6);
    const double u0 = ((double)(r0 >> 1) + 0.5) * 0x1.0p-52;
    const double u1 = ((double)(r1 >> 1) + 0.5) * 0x1.0p-52;
    const double rad = sqrt(-2.0 * log(u0));
    const double ang = 2.0 * RAND_PI * u1;
    double a = rad * cos(ang);
    double b = rad * sin(ang);
    if (!(d->mean == 0.0 && d->stddev == 1.0)) {
        a = fma(a, d->stddev, d->mean);
        b = fma(b, d->stddev, d->mean);
    }
    *z0 = a;
    *z1 = b;
}

static inline void bm_interleaved2_std01_v(uint32x4_t u0a, uint32x4_t u1a,
                                           uint32x4_t u0b, uint32x4_t u1b,
                                           float32x4_t *z0, float32x4_t *z1,
                                           float32x4_t *z2, float32x4_t *z3)
{
    float32x4_t aa = rand_u_open_f32_v(u0a);
    float32x4_t ab = rand_u_open_f32_v(u0b);
    float32x4_t ba = rand_u_open_f32_v(u1a);
    float32x4_t bb = rand_u_open_f32_v(u1b);

    float32x4_t la = rand_log_f32_v(aa);
    float32x4_t lb = rand_log_f32_v(ab);
    const float32x4_t m2 = vdupq_n_f32(-2.0f);
    float32x4_t rada = vsqrtq_f32(vmulq_f32(m2, la));
    float32x4_t radb = vsqrtq_f32(vmulq_f32(m2, lb));

    float32x4_t sina, cosa, sinb, cosb;
    rand_sincospi2_f32_v(ba, &sina, &cosa);
    rand_sincospi2_f32_v(bb, &sinb, &cosb);

    *z0 = vmulq_f32(rada, cosa);
    *z1 = vmulq_f32(rada, sina);
    *z2 = vmulq_f32(radb, cosb);
    *z3 = vmulq_f32(radb, sinb);
}

static __attribute__((noinline)) uint64_t
normal_bm_f32_hybrid_loop(float *dst, uint64_t off0, uint64_t i, uint64_t p1,
                          const philox_keys_v *pk, int std_01, float mean_f,
                          float std_f, int use_nt)
{
    const uint32x2_t vm0 = vdup_n_u32(RAND_PHILOX_M0);
    const uint32x4_t vm0q = vdupq_n_u32(RAND_PHILOX_M0);
    const uint32x2_t vm1 = vdup_n_u32(RAND_PHILOX_M1);
    const uint32x4_t vm1q = vdupq_n_u32(RAND_PHILOX_M1);
    const uint32x4_t vzero = vdupq_n_u32(0u);
    const float32x4_t vm = vdupq_n_f32(mean_f);
    const float32x4_t vs = vdupq_n_f32(std_f);

    if (std_01) {
        for (; i + 32ull <= p1; i += 32ull) {
            const uint64_t blk = (off0 + i) >> 2;
            uint32x4_t n0, n1, n2 = vzero, n3 = vzero;
            load_blk4_ctr(blk, &n0, &n1);
            const uint64_t k4 = blk + 4ull, k5 = blk + 5ull;
            const uint64_t k6 = blk + 6ull, k7 = blk + 7ull;
            uint32_t a0 = (uint32_t)k4, a1 = (uint32_t)(k4 >> 32), a2 = 0u,
                     a3 = 0u;
            uint32_t b0 = (uint32_t)k5, b1 = (uint32_t)(k5 >> 32), b2 = 0u,
                     b3 = 0u;
            uint32_t c0 = (uint32_t)k6, c1 = (uint32_t)(k6 >> 32), c2 = 0u,
                     c3 = 0u;
            uint32_t d0 = (uint32_t)k7, d1 = (uint32_t)(k7 >> 32), d2 = 0u,
                     d3 = 0u;
            for (int s = 0; s < 10; s++) {
                PHILOX_NEON_STEP(n0, n1, n2, n3, pk->k0[s], pk->k1[s]);
                const uint32_t sk0 = pk->sk0[s], sk1 = pk->sk1[s];
                PHILOX_SCALAR_STEP(a0, a1, a2, a3, sk0, sk1);
                PHILOX_SCALAR_STEP(b0, b1, b2, b3, sk0, sk1);
                PHILOX_SCALAR_STEP(c0, c1, c2, c3, sk0, sk1);
                PHILOX_SCALAR_STEP(d0, d1, d2, d3, sk0, sk1);
            }
            float32x4_t z0, z1, z2, z3;
            bm_interleaved2_std01_v(n0, n1, n2, n3, &z0, &z1, &z2, &z3);
            store_4x4_f32(dst + i, z0, z1, z2, z3, use_nt);

            uint32_t r0[4] = {a0, b0, c0, d0};
            uint32_t r1[4] = {a1, b1, c1, d1};
            uint32_t r2[4] = {a2, b2, c2, d2};
            uint32_t r3[4] = {a3, b3, c3, d3};
            bm_interleaved2_std01_v(vld1q_u32(r0), vld1q_u32(r1), vld1q_u32(r2),
                                    vld1q_u32(r3), &z0, &z1, &z2, &z3);
            store_4x4_f32(dst + i + 16ull, z0, z1, z2, z3, use_nt);
        }
    } else {
        for (; i + 32ull <= p1; i += 32ull) {
            const uint64_t blk = (off0 + i) >> 2;
            uint32x4_t n0, n1, n2 = vzero, n3 = vzero;
            load_blk4_ctr(blk, &n0, &n1);
            const uint64_t k4 = blk + 4ull, k5 = blk + 5ull;
            const uint64_t k6 = blk + 6ull, k7 = blk + 7ull;
            uint32_t a0 = (uint32_t)k4, a1 = (uint32_t)(k4 >> 32), a2 = 0u,
                     a3 = 0u;
            uint32_t b0 = (uint32_t)k5, b1 = (uint32_t)(k5 >> 32), b2 = 0u,
                     b3 = 0u;
            uint32_t c0 = (uint32_t)k6, c1 = (uint32_t)(k6 >> 32), c2 = 0u,
                     c3 = 0u;
            uint32_t d0 = (uint32_t)k7, d1 = (uint32_t)(k7 >> 32), d2 = 0u,
                     d3 = 0u;
            for (int s = 0; s < 10; s++) {
                PHILOX_NEON_STEP(n0, n1, n2, n3, pk->k0[s], pk->k1[s]);
                const uint32_t sk0 = pk->sk0[s], sk1 = pk->sk1[s];
                PHILOX_SCALAR_STEP(a0, a1, a2, a3, sk0, sk1);
                PHILOX_SCALAR_STEP(b0, b1, b2, b3, sk0, sk1);
                PHILOX_SCALAR_STEP(c0, c1, c2, c3, sk0, sk1);
                PHILOX_SCALAR_STEP(d0, d1, d2, d3, sk0, sk1);
            }
            float32x4_t z0, z1, z2, z3;
            bm_interleaved2_std01_v(n0, n1, n2, n3, &z0, &z1, &z2, &z3);
            z0 = vfmaq_f32(vm, z0, vs);
            z1 = vfmaq_f32(vm, z1, vs);
            z2 = vfmaq_f32(vm, z2, vs);
            z3 = vfmaq_f32(vm, z3, vs);
            store_4x4_f32(dst + i, z0, z1, z2, z3, use_nt);

            uint32_t r0[4] = {a0, b0, c0, d0};
            uint32_t r1[4] = {a1, b1, c1, d1};
            uint32_t r2[4] = {a2, b2, c2, d2};
            uint32_t r3[4] = {a3, b3, c3, d3};
            bm_interleaved2_std01_v(vld1q_u32(r0), vld1q_u32(r1), vld1q_u32(r2),
                                    vld1q_u32(r3), &z0, &z1, &z2, &z3);
            z0 = vfmaq_f32(vm, z0, vs);
            z1 = vfmaq_f32(vm, z1, vs);
            z2 = vfmaq_f32(vm, z2, vs);
            z3 = vfmaq_f32(vm, z3, vs);
            store_4x4_f32(dst + i + 16ull, z0, z1, z2, z3, use_nt);
        }
    }
    return i;
}

static void normal_part(void *ctx, uint32_t idx)
{
    const cpu_normal_job *j = (const cpu_normal_job *)ctx;
    const bm_rand_normal_desc *d = j->desc;
    const uint64_t total = j->total_count;
    uint64_t p0 = (total * (uint64_t)idx) / (uint64_t)j->parts;
    uint64_t p1 = (total * (uint64_t)(idx + 1u)) / (uint64_t)j->parts;
    if (idx > 0u) {
        p0 &= ~31ull;
    }
    if (idx + 1u < j->parts) {
        p1 &= ~31ull;
    }
    if (p0 >= p1) {
        return;
    }

    const uint32_t key[2] = {(uint32_t)d->seed, (uint32_t)(d->seed >> 32)};
    const uint64_t off0 = d->offset + j->base_start;
    const int is_trunc = (d->flags & BM_RAND_NORMAL_TRUNCATED) != 0u;

    if (d->dtype == BM_RAND_F64) {
        double *dst = (double *)j->out + j->base_start;
        uint64_t i = p0;
        while (i < p1) {
            uint64_t g = off0 + i;
            uint64_t blk = g >> 1;
            uint32_t ctr[4] = {(uint32_t)blk, (uint32_t)(blk >> 32), 0u, 0u};
            uint32_t raw[4];
            bm_rand_philox4x32_10(ctr, key, raw);
            if (is_trunc) {
                if ((g & 1ull) == 0ull) {
                    dst[i++] = trunc_normal_f64_s(raw[0], raw[1], j);
                    if (i < p1) {
                        dst[i++] = trunc_normal_f64_s(raw[2], raw[3], j);
                    }
                } else {
                    dst[i++] = trunc_normal_f64_s(raw[2], raw[3], j);
                }
            } else {
                double z0, z1;
                box_muller_pair_f64_s(raw, d, &z0, &z1);
                if ((g & 1ull) == 0ull) {
                    dst[i++] = z0;
                    if (i < p1) {
                        dst[i++] = z1;
                    }
                } else {
                    dst[i++] = z1;
                }
            }
        }
        return;
    }

    uint64_t i = p0;
    // Scalar head until (off0 + i) % 4 == 0
    while (i < p1 && ((off0 + i) & 3ull) != 0ull) {
        uint64_t g = off0 + i;
        uint64_t blk = g >> 2;
        uint32_t ctr[4] = {(uint32_t)blk, (uint32_t)(blk >> 32), 0u, 0u};
        uint32_t raw[4];
        bm_rand_philox4x32_10(ctr, key, raw);
        float z[4];
        if (is_trunc) {
            for (int k = 0; k < 4; k++) {
                z[k] = trunc_normal_f32_s(raw[k], j);
            }
        } else {
            box_muller_pair_f32_s(raw[0], raw[1], j, &z[0], &z[1]);
            box_muller_pair_f32_s(raw[2], raw[3], j, &z[2], &z[3]);
        }
        float val = z[g & 3ull];
        if (d->dtype == BM_RAND_F32) {
            ((float *)j->out)[j->base_start + i] = val;
        } else {
            ((uint16_t *)j->out)[j->base_start + i] = f32_to_f16_bits(val);
        }
        i++;
    }

    const uint32x4_t vzero = vdupq_n_u32(0u);
    if (!is_trunc) {
        if (d->dtype == BM_RAND_F32) {
            float *dst = (float *)j->out + j->base_start;
            i = normal_bm_f32_hybrid_loop(dst, off0, i, p1, &j->pk, j->std_01,
                                          j->mean_f, j->std_f, j->use_nt);
            for (; i + 16ull <= p1; i += 16ull) {
                uint64_t blk = (off0 + i) >> 2;
                uint32x4_t a0, a1, a2 = vzero, a3 = vzero;
                load_blk4_ctr(blk, &a0, &a1);
                philox4x32_neon4(&a0, &a1, &a2, &a3, &j->pk);
                float32x4_t z0, z1, z2, z3;
                box_muller_pair_f32_v(a0, a1, j, &z0, &z1);
                box_muller_pair_f32_v(a2, a3, j, &z2, &z3);
                store_4x4_f32(dst + i, z0, z1, z2, z3, j->use_nt);
            }
        } else {
            uint16_t *dst = (uint16_t *)j->out + j->base_start;
            float16x4_t dummy = vdup_n_f16((__fp16)0.0f);
            for (; i + 16ull <= p1; i += 16ull) {
                uint64_t blk = (off0 + i) >> 2;
                uint32x4_t a0, a1, a2 = vzero, a3 = vzero;
                load_blk4_ctr(blk, &a0, &a1);
                philox4x32_neon4(&a0, &a1, &a2, &a3, &j->pk);
                float32x4_t z0, z1, z2, z3;
                box_muller_pair_f32_v(a0, a1, j, &z0, &z1);
                box_muller_pair_f32_v(a2, a3, j, &z2, &z3);
                store_4x4_f16(dst + i, z0, z1, z2, z3, dummy, dummy, 0);
            }
        }
    } else {
        // Truncated normal: 4-way NEON Philox + exact shared inverse-CDF
        for (; i + 16ull <= p1; i += 16ull) {
            uint64_t blk = (off0 + i) >> 2;
            uint32x4_t a0, a1, a2 = vzero, a3 = vzero;
            load_blk4_ctr(blk, &a0, &a1);
            philox4x32_neon4(&a0, &a1, &a2, &a3, &j->pk);
            uint32_t w0[4], w1[4], w2[4], w3[4];
            vst1q_u32(w0, a0);
            vst1q_u32(w1, a1);
            vst1q_u32(w2, a2);
            vst1q_u32(w3, a3);
            if (d->dtype == BM_RAND_F32) {
                float *dst = (float *)j->out + j->base_start + i;
                for (int k = 0; k < 4; k++) {
                    dst[4 * k + 0] = trunc_normal_f32_s(w0[k], j);
                    dst[4 * k + 1] = trunc_normal_f32_s(w1[k], j);
                    dst[4 * k + 2] = trunc_normal_f32_s(w2[k], j);
                    dst[4 * k + 3] = trunc_normal_f32_s(w3[k], j);
                }
            } else {
                uint16_t *dst = (uint16_t *)j->out + j->base_start + i;
                for (int k = 0; k < 4; k++) {
                    dst[4 * k + 0] =
                        f32_to_f16_bits(trunc_normal_f32_s(w0[k], j));
                    dst[4 * k + 1] =
                        f32_to_f16_bits(trunc_normal_f32_s(w1[k], j));
                    dst[4 * k + 2] =
                        f32_to_f16_bits(trunc_normal_f32_s(w2[k], j));
                    dst[4 * k + 3] =
                        f32_to_f16_bits(trunc_normal_f32_s(w3[k], j));
                }
            }
        }
    }

    // Scalar tail
    while (i < p1) {
        uint64_t g = off0 + i;
        uint64_t blk = g >> 2;
        uint32_t ctr[4] = {(uint32_t)blk, (uint32_t)(blk >> 32), 0u, 0u};
        uint32_t raw[4];
        bm_rand_philox4x32_10(ctr, key, raw);
        float z[4];
        if (is_trunc) {
            for (int k = 0; k < 4; k++) {
                z[k] = trunc_normal_f32_s(raw[k], j);
            }
        } else {
            box_muller_pair_f32_s(raw[0], raw[1], j, &z[0], &z[1]);
            box_muller_pair_f32_s(raw[2], raw[3], j, &z[2], &z[3]);
        }
        uint32_t k0 = (uint32_t)(g & 3ull);
        for (uint32_t k = k0; k < 4u && i < p1; k++, i++) {
            if (d->dtype == BM_RAND_F32) {
                ((float *)j->out)[j->base_start + i] = z[k];
            } else {
                ((uint16_t *)j->out)[j->base_start + i] = f32_to_f16_bits(z[k]);
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_rand_normal_slice(const bm_rand_normal_desc *desc, void *out,
                         uint64_t start, uint64_t count, uint32_t threads)
{
    bm_status st = bm_rand_normal_desc_check(desc);
    if (st != BM_OK || out == NULL || start > desc->count ||
        count > desc->count - start) {
        return BM_ERR_ARG;
    }
    if (count == 0ull) {
        return BM_OK;
    }

    cpu_normal_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.out = out;
    job.base_start = start;
    job.total_count = count;
    job.use_nt = ((size_t)count * dtype_bytes(desc->dtype) >= RAND_NT_MIN_BYTES);
    philox_keys_init(&job.pk, desc->seed);
    job.mean_f = (float)desc->mean;
    job.std_f = (float)desc->stddev;
    job.std_01 = (job.mean_f == 0.0f && job.std_f == 1.0f);

    if ((desc->flags & BM_RAND_NORMAL_TRUNCATED) != 0u) {
        bm_rand_trunc_params(desc->mean, desc->stddev, desc->trunc_lo,
                             desc->trunc_hi, &job.pa_f, &job.pspan_f,
                             &job.tsgn_f, &job.tlo_f, &job.thi_f);
        double a = (desc->trunc_lo - desc->mean) / desc->stddev;
        double b = (desc->trunc_hi - desc->mean) / desc->stddev;
        if (a > 0.0 && b > 0.0) {
            double ta = -b, tb = -a;
            job.pa_d = 0.5 * erfc(-ta * RAND_SQRT1_2);
            job.pspan_d = 0.5 * erfc(-tb * RAND_SQRT1_2) - job.pa_d;
            job.tsgn_d = -1.0;
        } else {
            job.pa_d = 0.5 * erfc(-a * RAND_SQRT1_2);
            job.pspan_d = 0.5 * erfc(-b * RAND_SQRT1_2) - job.pa_d;
            job.tsgn_d = 1.0;
        }
    }

    const uint32_t nt = choose_threads(threads, count, 8192ull, 2048ull);
    job.parts = nt;
    if (nt == 1u) {
        normal_part(&job, 0u);
    } else {
        bm_sme_pool_run(normal_part, &job, nt);
    }
    return BM_OK;
}

bm_status bm_cpu_rand_normal(const bm_rand_normal_desc *desc, void *out,
                             uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_rand_normal_slice(desc, out, 0ull, desc->count, threads);
}

// ---------------------------------------------------------------------------
// 3. Joe & Kuo (2008/2010) 64-Dim Sobol QMC (Direct O(1) Gray-Code Skip-Ahead)
// ---------------------------------------------------------------------------

typedef struct sobol_init_row {
    uint8_t s;
    uint16_t a;
    uint16_t m[9];
} sobol_init_row;

// Canonical Joe & Kuo (new-joe-kuo-6.21201) parameters for dimensions 2..64
// (dimension 1 is the standard van der Corput base-2 sequence V[0][b]=1<<(31-b)).
static const sobol_init_row k_sobol_init[63] = {
    {1, 0, {1}},
    {2, 1, {1, 3}},
    {3, 1, {1, 3, 1}},
    {3, 2, {1, 1, 1}},
    {4, 1, {1, 1, 3, 3}},
    {4, 4, {1, 3, 5, 13}},
    {5, 2, {1, 1, 5, 5, 17}},
    {5, 4, {1, 1, 5, 5, 5}},
    {5, 7, {1, 1, 7, 11, 19}},
    {5, 11, {1, 1, 5, 1, 1}},
    {5, 13, {1, 1, 1, 3, 11}},
    {5, 14, {1, 3, 5, 5, 31}},
    {6, 1, {1, 3, 3, 9, 7, 49}},
    {6, 13, {1, 1, 1, 15, 21, 21}},
    {6, 16, {1, 3, 1, 13, 27, 49}},
    {6, 19, {1, 1, 1, 15, 7, 5}},
    {6, 22, {1, 3, 1, 15, 13, 25}},
    {6, 25, {1, 1, 5, 5, 19, 61}},
    {7, 1, {1, 3, 7, 11, 23, 15, 103}},
    {7, 4, {1, 3, 7, 13, 13, 15, 69}},
    {7, 7, {1, 1, 3, 13, 7, 35, 63}},
    {7, 8, {1, 3, 5, 9, 1, 25, 53}},
    {7, 14, {1, 3, 1, 13, 9, 35, 107}},
    {7, 19, {1, 3, 1, 5, 27, 61, 31}},
    {7, 21, {1, 1, 5, 11, 19, 41, 61}},
    {7, 28, {1, 3, 5, 3, 3, 13, 69}},
    {7, 31, {1, 1, 7, 13, 1, 19, 1}},
    {7, 32, {1, 3, 7, 5, 13, 19, 59}},
    {7, 37, {1, 1, 3, 9, 25, 29, 41}},
    {7, 41, {1, 3, 5, 13, 23, 1, 55}},
    {7, 42, {1, 3, 7, 3, 13, 59, 17}},
    {7, 50, {1, 3, 1, 3, 5, 53, 69}},
    {7, 55, {1, 1, 5, 5, 23, 33, 13}},
    {7, 56, {1, 1, 7, 7, 1, 61, 123}},
    {7, 59, {1, 1, 7, 9, 13, 61, 49}},
    {7, 62, {1, 3, 3, 5, 3, 55, 33}},
    {8, 14, {1, 3, 1, 15, 31, 13, 49, 245}},
    {8, 21, {1, 3, 5, 15, 31, 59, 63, 97}},
    {8, 22, {1, 3, 1, 11, 11, 11, 77, 249}},
    {8, 38, {1, 3, 1, 11, 27, 43, 71, 9}},
    {8, 47, {1, 1, 7, 15, 21, 11, 81, 45}},
    {8, 49, {1, 3, 7, 3, 25, 31, 65, 79}},
    {8, 50, {1, 3, 1, 1, 19, 11, 3, 205}},
    {8, 52, {1, 1, 5, 9, 19, 21, 29, 157}},
    {8, 56, {1, 3, 7, 11, 1, 33, 89, 185}},
    {8, 67, {1, 3, 3, 3, 15, 9, 79, 71}},
    {8, 70, {1, 3, 7, 11, 15, 39, 119, 27}},
    {8, 84, {1, 1, 3, 1, 11, 31, 97, 225}},
    {8, 97, {1, 1, 1, 3, 23, 43, 57, 177}},
    {8, 103, {1, 3, 7, 7, 17, 17, 37, 71}},
    {8, 115, {1, 3, 1, 5, 27, 63, 123, 213}},
    {8, 122, {1, 1, 3, 5, 11, 43, 53, 133}},
    {9, 8, {1, 3, 5, 5, 29, 17, 47, 173, 479}},
    {9, 13, {1, 3, 3, 11, 3, 1, 109, 9, 69}},
    {9, 16, {1, 1, 1, 5, 17, 39, 23, 5, 343}},
    {9, 22, {1, 3, 1, 5, 25, 15, 31, 103, 499}},
    {9, 25, {1, 1, 1, 11, 11, 17, 63, 105, 183}},
    {9, 44, {1, 1, 5, 11, 9, 29, 97, 231, 363}},
    {9, 47, {1, 1, 5, 15, 19, 45, 41, 7, 383}},
    {9, 52, {1, 3, 7, 7, 31, 19, 83, 137, 221}},
    {9, 55, {1, 1, 1, 3, 23, 15, 111, 223, 83}},
    {9, 59, {1, 1, 5, 13, 31, 15, 55, 25, 161}},
    {9, 62, {1, 1, 3, 13, 25, 47, 39, 87, 257}},
};

static pthread_once_t g_sobol_once = PTHREAD_ONCE_INIT;
static uint32_t g_sobol_v[BM_RAND_SOBOL_MAX_DIM][32];
static uint32_t g_sobol_vt[32][BM_RAND_SOBOL_MAX_DIM];

static void init_sobol_tables(void)
{
    for (uint32_t b = 0u; b < 32u; b++) {
        uint32_t v = 1u << (31u - b);
        g_sobol_v[0][b] = v;
        g_sobol_vt[b][0] = v;
    }
    for (uint32_t d = 1u; d < BM_RAND_SOBOL_MAX_DIM; d++) {
        const sobol_init_row *row = &k_sobol_init[d - 1u];
        const uint32_t s = row->s;
        const uint32_t a = row->a;
        uint32_t m[32];
        for (uint32_t k = 0u; k < s; k++) {
            m[k] = row->m[k];
        }
        for (uint32_t k = s; k < 32u; k++) {
            uint32_t v = (m[k - s] << s) ^ m[k - s];
            for (uint32_t j = 1u; j < s; j++) {
                if (((a >> (s - 1u - j)) & 1u) != 0u) {
                    v ^= (m[k - j] << j);
                }
            }
            m[k] = v;
        }
        for (uint32_t b = 0u; b < 32u; b++) {
            uint32_t v = m[b] << (31u - b);
            g_sobol_v[d][b] = v;
            g_sobol_vt[b][d] = v;
        }
    }
}

__attribute__((visibility("hidden"))) const uint32_t (*bm_rand_sobol_table(
    void))[32]
{
    pthread_once(&g_sobol_once, init_sobol_tables);
    return g_sobol_v;
}

static void sobol_compute_shifts(uint32_t shifts[BM_RAND_SOBOL_MAX_DIM],
                                 uint32_t dim, uint64_t seed, uint32_t stream)
{
    const uint32_t key[2] = {(uint32_t)seed, (uint32_t)(seed >> 32)};
    for (uint32_t d = 0u; d < dim; d += 4u) {
        uint32_t ctr[4] = {d >> 2, stream, RAND_TAG_SOBOL,
                           stream == 0u ? 0u : 1u};
        uint32_t raw[4];
        bm_rand_philox4x32_10(ctr, key, raw);
        for (uint32_t k = 0u; k < 4u && d + k < dim; k++) {
            shifts[d + k] = raw[k];
        }
    }
}

static inline uint32_t sobol_gray_point(uint32_t idx, uint32_t d)
{
    uint32_t g = idx ^ (idx >> 1);
    uint32_t x = 0u;
    while (g != 0u) {
        uint32_t b = (uint32_t)__builtin_ctz(g);
        x ^= g_sobol_v[d][b];
        g &= g - 1u;
    }
    return x;
}

typedef struct cpu_sobol_job {
    const bm_rand_sobol_desc *desc;
    void *out;
    uint64_t pt_start;
    uint64_t pt_count;
    uint32_t parts;
    uint32_t shifts[BM_RAND_SOBOL_MAX_DIM];
} cpu_sobol_job;

static void sobol_part(void *ctx, uint32_t idx)
{
    const cpu_sobol_job *j = (const cpu_sobol_job *)ctx;
    const bm_rand_sobol_desc *desc = j->desc;
    const uint32_t dim = desc->dim;
    const uint64_t p0 = (j->pt_count * (uint64_t)idx) / (uint64_t)j->parts;
    const uint64_t p1 =
        (j->pt_count * (uint64_t)(idx + 1u)) / (uint64_t)j->parts;
    if (p0 >= p1) {
        return;
    }

    const int is_scr = (desc->flags & BM_RAND_SOBOL_SCRAMBLE) != 0u;
    const int is_norm = (desc->flags & BM_RAND_SOBOL_NORMAL) != 0u;

    // Initialize state at exact O(1) Gray-code skip-ahead index i0, then step
    // consecutive points via single XOR with V[ctz(i + 1)][d] (bit-exact!).
    uint32_t state[BM_RAND_SOBOL_MAX_DIM];
    uint32_t i_cur = (uint32_t)(desc->offset + j->pt_start + p0);
    for (uint32_t d = 0u; d < dim; d++) {
        uint32_t x = sobol_gray_point(i_cur, d);
        if (is_scr) {
            x ^= j->shifts[d];
        }
        state[d] = x;
    }

    const uint16_t f16_max_u01 = 0x3BFFu; // 1.0 - 2^-11

    for (uint64_t p = p0; p < p1; p++) {
        const size_t base = (size_t)(j->pt_start + p) * (size_t)dim;
        if (desc->dtype == BM_RAND_U32) {
            memcpy((uint32_t *)j->out + base, state,
                   (size_t)dim * sizeof(uint32_t));
        } else if (desc->dtype == BM_RAND_F32) {
            float *dst = (float *)j->out + base;
            if (!is_norm) {
                uint32_t d = 0u;
                for (; d + 4u <= dim; d += 4u) {
                    uint32x4_t sv = vld1q_u32(state + d);
                    float32x4_t fv = vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(sv, 8)),
                                               vdupq_n_f32(0x1.0p-24f));
                    vst1q_f32(dst + d, fv);
                }
                for (; d < dim; d++) {
                    dst[d] = (float)(state[d] >> 8) * 0x1.0p-24f;
                }
            } else {
                for (uint32_t d = 0u; d < dim; d++) {
                    dst[d] = rand_norminv_f32_s(rand_u_open_f32_s(state[d]));
                }
            }
        } else if (desc->dtype == BM_RAND_F16) {
            uint16_t *dst = (uint16_t *)j->out + base;
            if (!is_norm) {
                for (uint32_t d = 0u; d < dim; d++) {
                    uint16_t h =
                        f32_to_f16_bits((float)(state[d] >> 8) * 0x1.0p-24f);
                    if (h >= 0x3C00u) {
                        h = f16_max_u01;
                    }
                    dst[d] = h;
                }
            } else {
                for (uint32_t d = 0u; d < dim; d++) {
                    dst[d] = f32_to_f16_bits(
                        rand_norminv_f32_s(rand_u_open_f32_s(state[d])));
                }
            }
        } else {
            double *dst = (double *)j->out + base;
            if (!is_norm) {
                for (uint32_t d = 0u; d < dim; d++) {
                    dst[d] = (double)state[d] * 0x1.0p-32;
                }
            } else {
                for (uint32_t d = 0u; d < dim; d++) {
                    double uo = ((double)state[d] + 0.5) * 0x1.0p-32;
                    dst[d] = rand_norminv_f64(uo);
                }
            }
        }

        if (p + 1ull < p1) {
            i_cur++;
            const uint32_t b = (uint32_t)__builtin_ctz(i_cur);
            const uint32_t *vr = g_sobol_vt[b];
            uint32_t d = 0u;
            for (; d + 4u <= dim; d += 4u) {
                vst1q_u32(state + d,
                          veorq_u32(vld1q_u32(state + d), vld1q_u32(vr + d)));
            }
            for (; d < dim; d++) {
                state[d] ^= vr[d];
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_rand_sobol_slice(const bm_rand_sobol_desc *desc, void *out,
                        uint64_t pt_start, uint64_t pt_count, uint32_t threads)
{
    bm_status st = bm_rand_sobol_desc_check(desc);
    if (st != BM_OK || out == NULL || pt_start > desc->n_points ||
        pt_count > desc->n_points - pt_start) {
        return BM_ERR_ARG;
    }
    if (pt_count == 0ull) {
        return BM_OK;
    }
    pthread_once(&g_sobol_once, init_sobol_tables);

    cpu_sobol_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.out = out;
    job.pt_start = pt_start;
    job.pt_count = pt_count;
    if ((desc->flags & BM_RAND_SOBOL_SCRAMBLE) != 0u) {
        sobol_compute_shifts(job.shifts, desc->dim, desc->seed, 0u);
    }

    const uint64_t total_elems = pt_count * (uint64_t)desc->dim;
    const uint32_t nt =
        choose_threads(threads, total_elems, 16384ull, 4096ull);
    job.parts = (uint32_t)((uint64_t)nt < pt_count ? nt : pt_count);
    if (job.parts <= 1u) {
        job.parts = 1u;
        sobol_part(&job, 0u);
    } else {
        bm_sme_pool_run(sobol_part, &job, job.parts);
    }
    return BM_OK;
}

bm_status bm_cpu_rand_sobol(const bm_rand_sobol_desc *desc, void *out,
                            uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_rand_sobol_slice(desc, out, 0ull, desc->n_points, threads);
}

// ---------------------------------------------------------------------------
// 4. Single-Pass Gumbel-Max Categorical Sampling (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct cpu_cat_job {
    const bm_rand_categorical_desc *desc;
    const void *logits;
    uint32_t *out;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t parts;
    philox_keys_v pk;
    float inv_temp;
    int is_temp_one;
} cpu_cat_job;

static inline float32x4_t gumbel_noise_f32_v(uint32x4_t u)
{
    float32x4_t uo = rand_u_open_f32_v(u);
    float32x4_t e = vnegq_f32(rand_log_f32_v(uo));
    return vnegq_f32(rand_log_f32_v(e));
}

static inline float gumbel_noise_f32_s(uint32_t u)
{
    float uo = rand_u_open_f32_s(u);
    float e = -rand_log_f32_s(uo);
    return -rand_log_f32_s(e);
}

static inline void argmax_update_v(float32x4_t score, uint32x4_t idx_v,
                                   float32x4_t *best_s, uint32x4_t *best_i)
{
    uint32x4_t gt = vcgtq_f32(score, *best_s);
    uint32x4_t eq = vceqq_f32(score, *best_s);
    uint32x4_t lt_i = vcltq_u32(idx_v, *best_i);
    uint32x4_t take = vorrq_u32(gt, vandq_u32(eq, lt_i));
    *best_s = vbslq_f32(take, score, *best_s);
    *best_i = vbslq_u32(take, idx_v, *best_i);
}

static inline void argmax_reduce4(float32x4_t bs, uint32x4_t bi, float *out_s,
                                  uint32_t *out_i)
{
    float sv[4];
    uint32_t iv[4];
    vst1q_f32(sv, bs);
    vst1q_u32(iv, bi);
    float best_s = sv[0];
    uint32_t best_i = iv[0];
    for (int k = 1; k < 4; k++) {
        if (sv[k] > best_s || (sv[k] == best_s && iv[k] < best_i)) {
            best_s = sv[k];
            best_i = iv[k];
        }
    }
    *out_s = best_s;
    *out_i = best_i;
}

static uint32_t gumbel_argmax_row(const cpu_cat_job *j, uint32_t b, uint32_t k)
{
    const bm_rand_categorical_desc *d = j->desc;
    const uint32_t V = d->vocab;
    const uint64_t row_id =
        d->offset + (uint64_t)b * (uint64_t)d->num_samples + (uint64_t)k;
    const uint32x4_t vc1 = vdupq_n_u32((uint32_t)row_id);
    const uint32x4_t vc2 = vdupq_n_u32((uint32_t)(row_id >> 32));
    const uint32x4_t vc3 = vdupq_n_u32(RAND_TAG_GUMBEL);
    const float32x4_t v_invt = vdupq_n_f32(j->inv_temp);
    const uint32_t key[2] = {(uint32_t)d->seed, (uint32_t)(d->seed >> 32)};
    const int is_f16 = (d->logit_dtype == BM_RAND_F16);

    float32x4_t bs0 = vdupq_n_f32(-INFINITY);
    float32x4_t bs1 = vdupq_n_f32(-INFINITY);
    float32x4_t bs2 = vdupq_n_f32(-INFINITY);
    float32x4_t bs3 = vdupq_n_f32(-INFINITY);
    uint32x4_t bi0 = vdupq_n_u32(0u);
    uint32x4_t bi1 = vdupq_n_u32(0u);
    uint32x4_t bi2 = vdupq_n_u32(0u);
    uint32x4_t bi3 = vdupq_n_u32(0u);

    const uint32x4_t step4 = vdupq_n_u32(4u);
    const uint32x4_t step16 = vdupq_n_u32(16u);
    uint32_t v = 0u;

    if (!is_f16) {
        const float *row = (const float *)j->logits + (size_t)b * (size_t)V;
        uint32_t init_blk[4] = {0u, 1u, 2u, 3u};
        uint32x4_t vblk = vld1q_u32(init_blk);
        uint32_t idx0_a[4] = {0u, 4u, 8u, 12u};
        uint32x4_t vi0 = vld1q_u32(idx0_a);
        uint32x4_t vi1 = vaddq_u32(vi0, vdupq_n_u32(1u));
        uint32x4_t vi2 = vaddq_u32(vi0, vdupq_n_u32(2u));
        uint32x4_t vi3 = vaddq_u32(vi0, vdupq_n_u32(3u));

        for (; v + 16u <= V; v += 16u) {
            float32x4x4_t lv = vld4q_f32(row + v);
            uint32x4_t c0 = vblk, c1 = vc1, c2 = vc2, c3 = vc3;
            philox4x32_neon4(&c0, &c1, &c2, &c3, &j->pk);
            float32x4_t g0 = gumbel_noise_f32_v(c0);
            float32x4_t g1 = gumbel_noise_f32_v(c1);
            float32x4_t g2 = gumbel_noise_f32_v(c2);
            float32x4_t g3 = gumbel_noise_f32_v(c3);
            float32x4_t sc0 = j->is_temp_one ? vaddq_f32(lv.val[0], g0)
                                           : vfmaq_f32(g0, lv.val[0], v_invt);
            float32x4_t sc1 = j->is_temp_one ? vaddq_f32(lv.val[1], g1)
                                           : vfmaq_f32(g1, lv.val[1], v_invt);
            float32x4_t sc2 = j->is_temp_one ? vaddq_f32(lv.val[2], g2)
                                           : vfmaq_f32(g2, lv.val[2], v_invt);
            float32x4_t sc3 = j->is_temp_one ? vaddq_f32(lv.val[3], g3)
                                           : vfmaq_f32(g3, lv.val[3], v_invt);
            argmax_update_v(sc0, vi0, &bs0, &bi0);
            argmax_update_v(sc1, vi1, &bs1, &bi1);
            argmax_update_v(sc2, vi2, &bs2, &bi2);
            argmax_update_v(sc3, vi3, &bs3, &bi3);
            vblk = vaddq_u32(vblk, step4);
            vi0 = vaddq_u32(vi0, step16);
            vi1 = vaddq_u32(vi1, step16);
            vi2 = vaddq_u32(vi2, step16);
            vi3 = vaddq_u32(vi3, step16);
        }
    } else {
        const uint16_t *row =
            (const uint16_t *)j->logits + (size_t)b * (size_t)V;
        uint32_t init_blk[4] = {0u, 1u, 2u, 3u};
        uint32x4_t vblk = vld1q_u32(init_blk);
        uint32_t idx0_a[4] = {0u, 4u, 8u, 12u};
        uint32x4_t vi0 = vld1q_u32(idx0_a);
        uint32x4_t vi1 = vaddq_u32(vi0, vdupq_n_u32(1u));
        uint32x4_t vi2 = vaddq_u32(vi0, vdupq_n_u32(2u));
        uint32x4_t vi3 = vaddq_u32(vi0, vdupq_n_u32(3u));

        for (; v + 16u <= V; v += 16u) {
            uint16x4x4_t lh = vld4_u16(row + v);
            float32x4_t l0 = vcvt_f32_f16(vreinterpret_f16_u16(lh.val[0]));
            float32x4_t l1 = vcvt_f32_f16(vreinterpret_f16_u16(lh.val[1]));
            float32x4_t l2 = vcvt_f32_f16(vreinterpret_f16_u16(lh.val[2]));
            float32x4_t l3 = vcvt_f32_f16(vreinterpret_f16_u16(lh.val[3]));
            uint32x4_t c0 = vblk, c1 = vc1, c2 = vc2, c3 = vc3;
            philox4x32_neon4(&c0, &c1, &c2, &c3, &j->pk);
            float32x4_t g0 = gumbel_noise_f32_v(c0);
            float32x4_t g1 = gumbel_noise_f32_v(c1);
            float32x4_t g2 = gumbel_noise_f32_v(c2);
            float32x4_t g3 = gumbel_noise_f32_v(c3);
            float32x4_t sc0 = j->is_temp_one ? vaddq_f32(l0, g0)
                                           : vfmaq_f32(g0, l0, v_invt);
            float32x4_t sc1 = j->is_temp_one ? vaddq_f32(l1, g1)
                                           : vfmaq_f32(g1, l1, v_invt);
            float32x4_t sc2 = j->is_temp_one ? vaddq_f32(l2, g2)
                                           : vfmaq_f32(g2, l2, v_invt);
            float32x4_t sc3 = j->is_temp_one ? vaddq_f32(l3, g3)
                                           : vfmaq_f32(g3, l3, v_invt);
            argmax_update_v(sc0, vi0, &bs0, &bi0);
            argmax_update_v(sc1, vi1, &bs1, &bi1);
            argmax_update_v(sc2, vi2, &bs2, &bi2);
            argmax_update_v(sc3, vi3, &bs3, &bi3);
            vblk = vaddq_u32(vblk, step4);
            vi0 = vaddq_u32(vi0, step16);
            vi1 = vaddq_u32(vi1, step16);
            vi2 = vaddq_u32(vi2, step16);
            vi3 = vaddq_u32(vi3, step16);
        }
    }

    argmax_update_v(bs1, bi1, &bs0, &bi0);
    argmax_update_v(bs3, bi3, &bs2, &bi2);
    argmax_update_v(bs2, bi2, &bs0, &bi0);
    float best_s;
    uint32_t best_i;
    argmax_reduce4(bs0, bi0, &best_s, &best_i);

    // Scalar tail
    while (v < V) {
        uint32_t blk = v >> 2;
        uint32_t ctr[4] = {blk, (uint32_t)row_id, (uint32_t)(row_id >> 32),
                           RAND_TAG_GUMBEL};
        uint32_t raw[4];
        bm_rand_philox4x32_10(ctr, key, raw);
        for (uint32_t m = 0u; m < 4u && v < V; m++, v++) {
            float lg =
                is_f16
                    ? f16_bits_to_f32(((const uint16_t *)j->logits)[(size_t)b * V + v])
                    : ((const float *)j->logits)[(size_t)b * V + v];
            float g = gumbel_noise_f32_s(raw[m]);
            float sc = j->is_temp_one ? (lg + g) : fmaf(lg, j->inv_temp, g);
            if (sc > best_s || (sc == best_s && v < best_i)) {
                best_s = sc;
                best_i = v;
            }
        }
    }
    return best_i;
}

static void cat_part(void *ctx, uint32_t idx)
{
    const cpu_cat_job *j = (const cpu_cat_job *)ctx;
    const uint32_t K = j->desc->num_samples;
    const uint64_t total_jobs = (uint64_t)j->b_count * (uint64_t)K;
    const uint64_t t0 = (total_jobs * (uint64_t)idx) / (uint64_t)j->parts;
    const uint64_t t1 = (total_jobs * (uint64_t)(idx + 1u)) / (uint64_t)j->parts;
    for (uint64_t t = t0; t < t1; t++) {
        uint32_t b = j->b_start + (uint32_t)(t / (uint64_t)K);
        uint32_t k = (uint32_t)(t % (uint64_t)K);
        j->out[(size_t)b * (size_t)K + (size_t)k] = gumbel_argmax_row(j, b, k);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_rand_categorical_slice(const bm_rand_categorical_desc *desc,
                              const void *logits, uint32_t *out,
                              uint32_t b_start, uint32_t b_count,
                              uint32_t threads)
{
    bm_status st = bm_rand_categorical_desc_check(desc);
    if (st != BM_OK || logits == NULL || out == NULL ||
        b_start > desc->batch || b_count > desc->batch - b_start) {
        return BM_ERR_ARG;
    }
    const size_t l_bytes =
        (size_t)desc->batch * (size_t)desc->vocab * dtype_bytes(desc->logit_dtype);
    const size_t o_bytes =
        (size_t)desc->batch * (size_t)desc->num_samples * sizeof(uint32_t);
    if (ranges_overlap(logits, l_bytes, out, o_bytes)) {
        return BM_ERR_ARG;
    }
    if (b_count == 0u) {
        return BM_OK;
    }

    cpu_cat_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.logits = logits;
    job.out = out;
    job.b_start = b_start;
    job.b_count = b_count;
    philox_keys_init(&job.pk, desc->seed);
    job.inv_temp = (float)(1.0 / (double)desc->temperature);
    job.is_temp_one = (desc->temperature == 1.0f);

    const uint64_t total_jobs = (uint64_t)b_count * (uint64_t)desc->num_samples;
    const uint64_t work = total_jobs * (uint64_t)desc->vocab;
    uint32_t nt = choose_threads(threads, work, 16384ull, 4096ull);
    if ((uint64_t)nt > total_jobs) {
        nt = (uint32_t)total_jobs;
    }
    job.parts = nt < 1u ? 1u : nt;
    if (job.parts == 1u) {
        cat_part(&job, 0u);
    } else {
        bm_sme_pool_run(cat_part, &job, job.parts);
    }
    return BM_OK;
}

bm_status bm_cpu_rand_categorical(const bm_rand_categorical_desc *desc,
                                  const void *logits, uint32_t *out,
                                  uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_rand_categorical_slice(desc, logits, out, 0u, desc->batch,
                                         threads);
}

// ---------------------------------------------------------------------------
// 5. Fused Zero-Materialization GBM Monte Carlo Pricing (10-Core NEON, FP64)
// ---------------------------------------------------------------------------

typedef struct chan_acc_f64 {
    uint64_t n;
    double mean;
    double m2;
    double pad[5]; // 64-byte cacheline padding
} chan_acc_f64;

static inline void chan_push(chan_acc_f64 *a, double x)
{
    a->n++;
    double delta = x - a->mean;
    a->mean += delta / (double)a->n;
    double delta2 = x - a->mean;
    a->m2 += delta * delta2;
}

static inline void chan_merge(chan_acc_f64 *dst, const chan_acc_f64 *src)
{
    if (src->n == 0ull) {
        return;
    }
    if (dst->n == 0ull) {
        dst->n = src->n;
        dst->mean = src->mean;
        dst->m2 = src->m2;
        return;
    }
    const double na = (double)dst->n;
    const double nb = (double)src->n;
    const double nab = na + nb;
    const double delta = src->mean - dst->mean;
    dst->mean += delta * (nb / nab);
    dst->m2 += src->m2 + delta * delta * (na * nb / nab);
    dst->n += src->n;
}

static void gbm_eval_range_opt(const bm_rand_mc_gbm_desc *desc,
                               const bm_rand_gbm_option *opt, uint32_t opt_idx,
                               const philox_keys_v *pk, uint32_t pair_start,
                               uint32_t pair_end, chan_acc_f64 *acc_out)
{
    const int is_anti = (desc->flags & BM_RAND_MC_ANTITHETIC) != 0u;
    const int is_sobol = (desc->flags & BM_RAND_MC_SOBOL) != 0u;
    const uint32_t n_steps = desc->n_steps;
    const double s0 = (double)opt->s0;
    const double strike = (double)opt->strike;
    const double r = (double)opt->rate;
    const double sigma = (double)opt->sigma;
    const double T = (double)opt->maturity;
    const double dt = T / (double)n_steps;
    const double drift = (r - 0.5 * sigma * sigma) * dt;
    const double vol = sigma * sqrt(dt);
    const double disc = exp(-r * T);
    const double inv_steps = 1.0 / (double)n_steps;
    const double exp_drift = exp(drift);
    const uint32_t key[2] = {(uint32_t)desc->seed, (uint32_t)(desc->seed >> 32)};
    const cpu_normal_job std01_job = {.std_01 = 1};

    uint32_t sobol_shifts[BM_RAND_SOBOL_MAX_DIM];
    if (is_sobol) {
        if (desc->seed != 0ull) {
            sobol_compute_shifts(sobol_shifts, n_steps, desc->seed,
                                 opt_idx + 1u);
        } else {
            memset(sobol_shifts, 0, sizeof sobol_shifts);
        }
    }

    chan_acc_f64 acc = {0ull, 0.0, 0.0, {0}};
    uint32_t p = pair_start;

    if (!is_sobol) {
        // 4-path parallel NEON Philox + Box-Muller + exact FP64 path evolution
        const uint32x4_t vc3 = vdupq_n_u32(RAND_TAG_GBM);
        const float64x2_t v_vol_d = vdupq_n_f64(vol);
        const float64x2_t v_ed_d = vdupq_n_f64(exp_drift);
        const float64x2_t v_neg80_d = vdupq_n_f64(-80.0);
        const float64x2_t v_pos80_d = vdupq_n_f64(80.0);
        const float64x2_t v_one_d = vdupq_n_f64(1.0);

        for (; p + 4u <= pair_end; p += 4u) {
            const uint64_t gp = desc->offset + (uint64_t)p;
            uint32x4_t vc1, vc2;
            load_blk4_ctr(gp, &vc1, &vc2);

            if (!opt->is_asian) {
                float64x2_t sz_lo = vdupq_n_f64(0.0);
                float64x2_t sz_hi = vdupq_n_f64(0.0);
                uint32_t sb = 0u;
                for (uint32_t s = 0u; s < n_steps; s += 4u, sb++) {
                    uint32x4_t c0 = vdupq_n_u32(sb | (opt_idx << 16));
                    uint32x4_t c1 = vc1, c2 = vc2, c3 = vc3;
                    philox4x32_neon4(&c0, &c1, &c2, &c3, pk);
                    float32x4_t zv[4];
                    box_muller_pair_f32_v(c0, c1, &std01_job, &zv[0], &zv[1]);
                    if (s + 2u < n_steps) {
                        box_muller_pair_f32_v(c2, c3, &std01_job, &zv[2],
                                              &zv[3]);
                    }
                    const uint32_t rem =
                        (n_steps - s < 4u) ? (n_steps - s) : 4u;
                    for (uint32_t m = 0u; m < rem; m++) {
                        sz_lo = vaddq_f64(sz_lo, vcvt_f64_f32(vget_low_f32(zv[m])));
                        sz_hi = vaddq_f64(sz_hi, vcvt_high_f64_f32(zv[m]));
                    }
                }
                double sz[4];
                vst1q_f64(sz, sz_lo);
                vst1q_f64(sz + 2, sz_hi);
                const double total_drift = (double)n_steps * drift;
                for (int k = 0; k < 4; k++) {
                    double vz = vol * sz[k];
                    double st_p = s0 * exp(total_drift + vz);
                    double pay_p =
                        opt->is_put
                            ? disc * (strike > st_p ? strike - st_p : 0.0)
                            : disc * (st_p > strike ? st_p - strike : 0.0);
                    if (is_anti) {
                        double st_m = s0 * exp(total_drift - vz);
                        double pay_m =
                            opt->is_put
                                ? disc * (strike > st_m ? strike - st_m : 0.0)
                                : disc * (st_m > strike ? st_m - strike : 0.0);
                        chan_push(&acc, 0.5 * (pay_p + pay_m));
                    } else {
                        chan_push(&acc, pay_p);
                    }
                }
            } else {
                // Discrete Arithmetic Asian: exact FP64 2x2 NEON path evolution
                float64x2_t sp0 = vdupq_n_f64(s0), sp1 = vdupq_n_f64(s0);
                float64x2_t sm0 = vdupq_n_f64(s0), sm1 = vdupq_n_f64(s0);
                float64x2_t sum_p0 = vdupq_n_f64(0.0), sum_p1 = vdupq_n_f64(0.0);
                float64x2_t sum_m0 = vdupq_n_f64(0.0), sum_m1 = vdupq_n_f64(0.0);
                uint32_t sb = 0u;
                for (uint32_t s = 0u; s < n_steps; s += 4u, sb++) {
                    uint32x4_t c0 = vdupq_n_u32(sb | (opt_idx << 16));
                    uint32x4_t c1 = vc1, c2 = vc2, c3 = vc3;
                    philox4x32_neon4(&c0, &c1, &c2, &c3, pk);
                    float32x4_t zv[4];
                    box_muller_pair_f32_v(c0, c1, &std01_job, &zv[0], &zv[1]);
                    if (s + 2u < n_steps) {
                        box_muller_pair_f32_v(c2, c3, &std01_job, &zv[2],
                                              &zv[3]);
                    }
                    const uint32_t rem =
                        (n_steps - s < 4u) ? (n_steps - s) : 4u;
                    for (uint32_t m = 0u; m < rem; m++) {
                        float64x2_t z_lo = vcvt_f64_f32(vget_low_f32(zv[m]));
                        float64x2_t z_hi = vcvt_high_f64_f32(zv[m]);
                        float64x2_t vz0 = vminq_f64(
                            vmaxq_f64(vmulq_f64(v_vol_d, z_lo), v_neg80_d),
                            v_pos80_d);
                        float64x2_t vz1 = vminq_f64(
                            vmaxq_f64(vmulq_f64(v_vol_d, z_hi), v_neg80_d),
                            v_pos80_d);
                        float64x2_t ev0 = rand_exp_f64_v(vz0);
                        float64x2_t ev1 = rand_exp_f64_v(vz1);
                        sp0 = vmulq_f64(sp0, vmulq_f64(v_ed_d, ev0));
                        sp1 = vmulq_f64(sp1, vmulq_f64(v_ed_d, ev1));
                        sum_p0 = vaddq_f64(sum_p0, sp0);
                        sum_p1 = vaddq_f64(sum_p1, sp1);
                        if (is_anti) {
                            sm0 = vmulq_f64(
                                sm0, vmulq_f64(v_ed_d, vdivq_f64(v_one_d, ev0)));
                            sm1 = vmulq_f64(
                                sm1, vmulq_f64(v_ed_d, vdivq_f64(v_one_d, ev1)));
                            sum_m0 = vaddq_f64(sum_m0, sm0);
                            sum_m1 = vaddq_f64(sum_m1, sm1);
                        }
                    }
                }
                double ap[4], am[4];
                vst1q_f64(ap, sum_p0);
                vst1q_f64(ap + 2, sum_p1);
                if (is_anti) {
                    vst1q_f64(am, sum_m0);
                    vst1q_f64(am + 2, sum_m1);
                }
                for (int k = 0; k < 4; k++) {
                    double avg_p = ap[k] * inv_steps;
                    double pay_p =
                        opt->is_put
                            ? disc * (strike > avg_p ? strike - avg_p : 0.0)
                            : disc * (avg_p > strike ? avg_p - strike : 0.0);
                    if (is_anti) {
                        double avg_m = am[k] * inv_steps;
                        double pay_m =
                            opt->is_put
                                ? disc * (strike > avg_m ? strike - avg_m : 0.0)
                                : disc *
                                      (avg_m > strike ? avg_m - strike : 0.0);
                        chan_push(&acc, 0.5 * (pay_p + pay_m));
                    } else {
                        chan_push(&acc, pay_p);
                    }
                }
            }
        }
    }

    // Scalar loop for Sobol QMC paths or Philox tail
    uint32_t sobol_state[BM_RAND_SOBOL_MAX_DIM];
    uint32_t sobol_i = (uint32_t)(desc->offset + (uint64_t)p);
    if (is_sobol && p < pair_end) {
        for (uint32_t d = 0u; d < n_steps; d++) {
            sobol_state[d] = sobol_gray_point(sobol_i, d) ^ sobol_shifts[d];
        }
    }

    for (; p < pair_end; p++) {
        double sum_z = 0.0;
        double sp = s0, sm = s0, sump = 0.0, summ = 0.0;
        if (is_sobol) {
            for (uint32_t s = 0u; s < n_steps; s++) {
                double z = (double)rand_norminv_f32_s(
                    rand_u_open_f32_s(sobol_state[s]));
                if (!opt->is_asian) {
                    sum_z += z;
                } else {
                    double vz = vol * z;
                    if (vz < -80.0) {
                        vz = -80.0;
                    }
                    if (vz > 80.0) {
                        vz = 80.0;
                    }
                    double ev = exp(vz);
                    sp *= exp_drift * ev;
                    sump += sp;
                    if (is_anti) {
                        sm *= exp_drift / ev;
                        summ += sm;
                    }
                }
            }
            if (p + 1u < pair_end) {
                sobol_i++;
                uint32_t b = (uint32_t)__builtin_ctz(sobol_i);
                const uint32_t *vr = g_sobol_vt[b];
                for (uint32_t d = 0u; d < n_steps; d++) {
                    sobol_state[d] ^= vr[d];
                }
            }
        } else {
            const uint64_t gp = desc->offset + (uint64_t)p;
            uint32_t sb = 0u;
            for (uint32_t s = 0u; s < n_steps; s += 4u, sb++) {
                uint32_t ctr[4] = {sb | (opt_idx << 16), (uint32_t)gp,
                                   (uint32_t)(gp >> 32), RAND_TAG_GBM};
                uint32_t raw[4];
                bm_rand_philox4x32_10(ctr, key, raw);
                float zv[4];
                box_muller_pair_f32_s(raw[0], raw[1], &std01_job, &zv[0],
                                      &zv[1]);
                if (s + 2u < n_steps) {
                    box_muller_pair_f32_s(raw[2], raw[3], &std01_job, &zv[2],
                                          &zv[3]);
                }
                const uint32_t rem = (n_steps - s < 4u) ? (n_steps - s) : 4u;
                for (uint32_t m = 0u; m < rem; m++) {
                    double z = (double)zv[m];
                    if (!opt->is_asian) {
                        sum_z += z;
                    } else {
                        double vz = vol * z;
                        if (vz < -80.0) {
                            vz = -80.0;
                        }
                        if (vz > 80.0) {
                            vz = 80.0;
                        }
                        double ev = exp(vz);
                        sp *= exp_drift * ev;
                        sump += sp;
                        if (is_anti) {
                            sm *= exp_drift / ev;
                            summ += sm;
                        }
                    }
                }
            }
        }

        double val_p, val_m;
        if (!opt->is_asian) {
            double total_drift = (double)n_steps * drift;
            val_p = s0 * exp(total_drift + vol * sum_z);
            val_m = s0 * exp(total_drift - vol * sum_z);
        } else {
            val_p = sump * inv_steps;
            val_m = summ * inv_steps;
        }
        double pay_p = opt->is_put
                           ? disc * (strike > val_p ? strike - val_p : 0.0)
                           : disc * (val_p > strike ? val_p - strike : 0.0);
        if (is_anti) {
            double pay_m = opt->is_put
                               ? disc * (strike > val_m ? strike - val_m : 0.0)
                               : disc * (val_m > strike ? val_m - strike : 0.0);
            chan_push(&acc, 0.5 * (pay_p + pay_m));
        } else {
            chan_push(&acc, pay_p);
        }
    }

    *acc_out = acc;
}

typedef struct cpu_mc_opt_job {
    const bm_rand_mc_gbm_desc *desc;
    const bm_rand_gbm_option *options;
    uint32_t opt_idx;
    uint32_t pair_start;
    uint32_t pair_count;
    uint32_t parts;
    philox_keys_v pk;
    chan_acc_f64 acc[BM_RAND_MAX_THREADS];
} cpu_mc_opt_job;

static void mc_path_part(void *ctx, uint32_t idx)
{
    cpu_mc_opt_job *j = (cpu_mc_opt_job *)ctx;
    const uint32_t p0 =
        j->pair_start +
        (uint32_t)(((uint64_t)j->pair_count * (uint64_t)idx) / j->parts);
    const uint32_t p1 =
        j->pair_start +
        (uint32_t)(((uint64_t)j->pair_count * (uint64_t)(idx + 1u)) / j->parts);
    gbm_eval_range_opt(j->desc, &j->options[j->opt_idx], j->opt_idx, &j->pk,
                       p0, p1, &j->acc[idx]);
}

typedef struct cpu_mc_batch_job {
    const bm_rand_mc_gbm_desc *desc;
    const bm_rand_gbm_option *options;
    uint32_t pair_start;
    uint32_t pair_count;
    uint32_t parts;
    philox_keys_v pk;
    double *mean_out;
    double *m2_out;
    uint64_t *cnt_out;
} cpu_mc_batch_job;

static void mc_batch_part(void *ctx, uint32_t idx)
{
    const cpu_mc_batch_job *j = (const cpu_mc_batch_job *)ctx;
    const uint32_t o0 =
        (uint32_t)(((uint64_t)j->desc->n_options * (uint64_t)idx) / j->parts);
    const uint32_t o1 =
        (uint32_t)(((uint64_t)j->desc->n_options * (uint64_t)(idx + 1u)) /
                   j->parts);
    for (uint32_t o = o0; o < o1; o++) {
        chan_acc_f64 acc;
        gbm_eval_range_opt(j->desc, &j->options[o], o, &j->pk, j->pair_start,
                           j->pair_start + j->pair_count, &acc);
        j->mean_out[o] = acc.mean;
        j->m2_out[o] = acc.m2;
        j->cnt_out[o] = acc.n;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_rand_mc_gbm_paths(const bm_rand_mc_gbm_desc *desc,
                         const bm_rand_gbm_option *options, uint32_t pair_start,
                         uint32_t pair_count, double *mean_out, double *m2_out,
                         uint64_t *cnt_out, uint32_t threads)
{
    bm_status st = bm_rand_mc_gbm_desc_check(desc);
    if (st != BM_OK || options == NULL || mean_out == NULL || m2_out == NULL ||
        cnt_out == NULL) {
        return BM_ERR_ARG;
    }
    for (uint32_t o = 0u; o < desc->n_options; o++) {
        st = bm_rand_gbm_option_check(&options[o]);
        if (st != BM_OK) {
            return st;
        }
    }
    if ((desc->flags & BM_RAND_MC_SOBOL) != 0u) {
        pthread_once(&g_sobol_once, init_sobol_tables);
    }

    philox_keys_v pk;
    philox_keys_init(&pk, desc->seed);

    const uint64_t total_steps = (uint64_t)desc->n_options *
                                 (uint64_t)pair_count * (uint64_t)desc->n_steps;
    const uint32_t nt = choose_threads(threads, total_steps, 4096ull, 1024ull);

    if (nt <= 1u) {
        for (uint32_t o = 0u; o < desc->n_options; o++) {
            chan_acc_f64 acc;
            gbm_eval_range_opt(desc, &options[o], o, &pk, pair_start,
                               pair_start + pair_count, &acc);
            mean_out[o] = acc.mean;
            m2_out[o] = acc.m2;
            cnt_out[o] = acc.n;
        }
        return BM_OK;
    }

    if (desc->n_options >= nt * 2u) {
        cpu_mc_batch_job bjob;
        bjob.desc = desc;
        bjob.options = options;
        bjob.pair_start = pair_start;
        bjob.pair_count = pair_count;
        bjob.parts = nt;
        bjob.pk = pk;
        bjob.mean_out = mean_out;
        bjob.m2_out = m2_out;
        bjob.cnt_out = cnt_out;
        bm_sme_pool_run(mc_batch_part, &bjob, nt);
        return BM_OK;
    }

    cpu_mc_opt_job ojob;
    ojob.desc = desc;
    ojob.options = options;
    ojob.pair_start = pair_start;
    ojob.pair_count = pair_count;
    ojob.parts = (pair_count < nt) ? (pair_count > 0u ? pair_count : 1u) : nt;
    ojob.pk = pk;

    for (uint32_t o = 0u; o < desc->n_options; o++) {
        ojob.opt_idx = o;
        memset(ojob.acc, 0, sizeof ojob.acc);
        if (ojob.parts <= 1u) {
            mc_path_part(&ojob, 0u);
        } else {
            bm_sme_pool_run(mc_path_part, &ojob, ojob.parts);
        }
        chan_acc_f64 merged = {0ull, 0.0, 0.0, {0}};
        for (uint32_t t = 0u; t < ojob.parts; t++) {
            chan_merge(&merged, &ojob.acc[t]);
        }
        mean_out[o] = merged.mean;
        m2_out[o] = merged.m2;
        cnt_out[o] = merged.n;
    }
    return BM_OK;
}

bm_status bm_cpu_rand_mc_gbm(const bm_rand_mc_gbm_desc *desc,
                             const bm_rand_gbm_option *options,
                             double *price_out, double *stderr_out,
                             uint32_t threads)
{
    bm_status st = bm_rand_mc_gbm_desc_check(desc);
    if (st != BM_OK || options == NULL || price_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t opt_bytes =
        (size_t)desc->n_options * sizeof(bm_rand_gbm_option);
    const size_t out_bytes = (size_t)desc->n_options * sizeof(double);
    if (ranges_overlap(price_out, out_bytes, options, opt_bytes)) {
        return BM_ERR_ARG;
    }
    if (stderr_out != NULL &&
        (ranges_overlap(stderr_out, out_bytes, options, opt_bytes) ||
         ranges_overlap(stderr_out, out_bytes, price_out, out_bytes))) {
        return BM_ERR_ARG;
    }

    const int is_anti = (desc->flags & BM_RAND_MC_ANTITHETIC) != 0u;
    const uint32_t pair_count =
        is_anti ? (desc->n_paths >> 1) : desc->n_paths;

    double stack_m2[64];
    uint64_t stack_cnt[64];
    double *m2 = stack_m2;
    uint64_t *cnt = stack_cnt;
    if (desc->n_options > 64u) {
        m2 = (double *)malloc((size_t)desc->n_options * sizeof(double));
        cnt = (uint64_t *)malloc((size_t)desc->n_options * sizeof(uint64_t));
        if (m2 == NULL || cnt == NULL) {
            free(m2);
            free(cnt);
            return BM_ERR_MEMORY;
        }
    }

    st = bm_cpu_rand_mc_gbm_paths(desc, options, 0u, pair_count, price_out, m2,
                                  cnt, threads);
    if (st == BM_OK && stderr_out != NULL) {
        for (uint32_t o = 0u; o < desc->n_options; o++) {
            if (cnt[o] > 1ull) {
                double var = m2[o] / (double)(cnt[o] - 1ull);
                stderr_out[o] = sqrt(var / (double)cnt[o]);
            } else {
                stderr_out[o] = 0.0;
            }
        }
    }

    if (m2 != stack_m2) {
        free(m2);
        free(cnt);
    }
    return st;
}
