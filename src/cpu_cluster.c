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

#include <baremetal/cluster.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define CL_TILE32 16u
#define CL_MR32 32u
#define CL_NR32 32u
#define CL_MC32 128u
#define CL_TILE64 8u
#define CL_MR64 16u
#define CL_NR64 32u
#define CL_MC64 64u
#define CL_KC_MAX 1024u
#define CL_K_TILE_F32 256u
#define CL_K_TILE_F64 256u
#define CL_SCRATCH_CAP_BYTES ((size_t)32u << 20)
#define CL_SCRATCH_SLOTS 2
#define CL_LOG_2PI 1.83787706640934548356065947281123528
#define CL_GMM_DIRECT_THRESH 4096.0
#define CL_PHILOX_M0 0xD2511F53u
#define CL_PHILOX_M1 0xCD9E8D57u
#define CL_PHILOX_W0 0x9E3779B9u
#define CL_PHILOX_W1 0xBB67AE85u

// ---------------------------------------------------------------------------
// Core Detection, Alignment, & Bounded Thread-Safe Scratch Pool (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_cl_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_cl_pcores = 2u;

static void cl_detect_pcores(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        g_cl_pcores = 2u;
        return;
    }
    uint32_t c = (uint32_t)raw;
    if (c > BM_CLUSTER_MAX_THREADS) {
        c = BM_CLUSTER_MAX_THREADS;
    }
    g_cl_pcores = c;
}

static uint32_t cl_pcores(void)
{
    pthread_once(&g_cl_pcores_once, cl_detect_pcores);
    return g_cl_pcores;
}

// Launching pcores/2 + 1 threads spans both P-core SME2 clusters on M4 Pro.
static uint32_t cl_sme_span_threads(uint32_t requested)
{
    const uint32_t pc = cl_pcores();
    if (requested == 1u) {
        return 1u;
    }
    if (requested > 0u) {
        return requested < pc ? requested : pc;
    }
    const uint32_t span = (pc >= 2u) ? (pc / 2u + 1u) : 1u;
    return span <= pc ? span : pc;
}

static uint32_t cl_neon_threads(uint32_t requested)
{
    const uint32_t pc = cl_pcores();
    if (requested == 0u) {
        return pc;
    }
    return requested < pc ? requested : pc;
}

static inline size_t cl_align_up(size_t x, size_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static inline size_t cl_dtype_bytes(bm_cluster_dtype dt)
{
    return dt == BM_CLUSTER_F64 ? sizeof(double) : sizeof(float);
}

static int cl_valid_dtype(bm_cluster_dtype dt)
{
    return dt == BM_CLUSTER_F32 || dt == BM_CLUSTER_F64;
}

static int cl_mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int cl_ranges_overlap(const void *a, size_t a_bytes, const void *b,
                             size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

typedef struct cl_scratch_slot {
    void *ptr;
    size_t bytes;
} cl_scratch_slot;

static pthread_mutex_t g_cl_scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static cl_scratch_slot g_cl_scratch[CL_SCRATCH_SLOTS];

static void *cl_scratch_acquire(size_t need, size_t *out_bytes)
{
    const size_t cap = cl_align_up(need > 0u ? need : 128u, 128u);
    if (cap <= CL_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_cl_scratch_mu) == 0) {
        int best = -1;
        for (int i = 0; i < CL_SCRATCH_SLOTS; i++) {
            if (g_cl_scratch[i].ptr != NULL && g_cl_scratch[i].bytes >= cap) {
                if (best < 0 ||
                    g_cl_scratch[i].bytes < g_cl_scratch[best].bytes) {
                    best = i;
                }
            }
        }
        if (best >= 0) {
            void *p = g_cl_scratch[best].ptr;
            *out_bytes = g_cl_scratch[best].bytes;
            g_cl_scratch[best].ptr = NULL;
            g_cl_scratch[best].bytes = 0u;
            pthread_mutex_unlock(&g_cl_scratch_mu);
            return p;
        }
        pthread_mutex_unlock(&g_cl_scratch_mu);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 128u, cap) != 0) {
        *out_bytes = 0u;
        return NULL;
    }
    *out_bytes = cap;
    return raw;
}

static void cl_scratch_release(void *ptr, size_t bytes)
{
    if (ptr == NULL) {
        return;
    }
    void *evict = ptr;
    if (bytes <= CL_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_cl_scratch_mu) == 0) {
        size_t total = 0u;
        int empty = -1;
        int smallest = 0;
        for (int i = 0; i < CL_SCRATCH_SLOTS; i++) {
            total += g_cl_scratch[i].bytes;
            if (g_cl_scratch[i].ptr == NULL && empty < 0) {
                empty = i;
            }
            if (g_cl_scratch[i].bytes < g_cl_scratch[smallest].bytes) {
                smallest = i;
            }
        }
        if (empty >= 0 && total + bytes <= CL_SCRATCH_CAP_BYTES) {
            g_cl_scratch[empty].ptr = ptr;
            g_cl_scratch[empty].bytes = bytes;
            evict = NULL;
        } else if (empty < 0 && bytes > g_cl_scratch[smallest].bytes &&
                   (total - g_cl_scratch[smallest].bytes + bytes) <=
                       CL_SCRATCH_CAP_BYTES) {
            evict = g_cl_scratch[smallest].ptr;
            g_cl_scratch[smallest].ptr = ptr;
            g_cl_scratch[smallest].bytes = bytes;
        }
        pthread_mutex_unlock(&g_cl_scratch_mu);
    }
    free(evict);
}

__attribute__((destructor)) static void cl_scratch_fini(void)
{
    pthread_mutex_lock(&g_cl_scratch_mu);
    for (int i = 0; i < CL_SCRATCH_SLOTS; i++) {
        free(g_cl_scratch[i].ptr);
        g_cl_scratch[i].ptr = NULL;
        g_cl_scratch[i].bytes = 0u;
    }
    pthread_mutex_unlock(&g_cl_scratch_mu);
}

// ---------------------------------------------------------------------------
// Parameter Validation
// ---------------------------------------------------------------------------

bm_status bm_cluster_kmeans_params_check(const bm_cluster_kmeans_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (!cl_valid_dtype(params->dtype)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->tol) || params->tol < 0.0) {
        return BM_ERR_ARG;
    }
    if (params->threads > BM_CLUSTER_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~BM_CLUSTER_KM_FIXED_ITERS) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status
bm_cluster_kmeans_pp_params_check(const bm_cluster_kmeans_pp_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (!cl_valid_dtype(params->dtype)) {
        return BM_ERR_ARG;
    }
    if (params->n_local_trials > BM_CLUSTER_KMPP_MAX_TRIALS) {
        return BM_ERR_ARG;
    }
    if (params->threads > BM_CLUSTER_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_cluster_gmm_params_check(const bm_cluster_gmm_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (!cl_valid_dtype(params->dtype)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->tol) || params->tol < 0.0) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->reg_covar) || params->reg_covar < 0.0) {
        return BM_ERR_ARG;
    }
    if (params->reg_covar > 0.0 &&
        params->reg_covar < BM_CLUSTER_GMM_MIN_REG_COVAR) {
        return BM_ERR_ARG;
    }
    if (params->threads > BM_CLUSTER_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~BM_CLUSTER_GMM_FIXED_ITERS) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_cluster_logreg_params_check(const bm_cluster_logreg_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (!cl_valid_dtype(params->dtype)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->lambda) || params->lambda < 0.0) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->tol) || params->tol < 0.0) {
        return BM_ERR_ARG;
    }
    if (params->lbfgs_m > BM_CLUSTER_LOGREG_MAX_LBFGS_M) {
        return BM_ERR_ARG;
    }
    if (params->threads > BM_CLUSTER_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    const uint32_t valid_flags =
        BM_CLUSTER_LOGREG_NO_INTERCEPT | BM_CLUSTER_LOGREG_FIXED_ITERS;
    if ((params->flags & ~valid_flags) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Deterministic Philox-4x32-10 PRNG (Zero rand() Calls)
// ---------------------------------------------------------------------------

static inline uint64_t cl_philox_u64(uint64_t seed, uint64_t step)
{
    uint32_t c0 = (uint32_t)step;
    uint32_t c1 = (uint32_t)(step >> 32);
    uint32_t c2 = 0x4B4D5050u;
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t)seed;
    uint32_t k1 = (uint32_t)(seed >> 32);
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = (uint64_t)CL_PHILOX_M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)CL_PHILOX_M1 * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += CL_PHILOX_W0;
        k1 += CL_PHILOX_W1;
    }
    return ((uint64_t)c1 << 32) | (uint64_t)c0;
}

static inline double cl_philox_uniform(uint64_t seed, uint64_t step)
{
    const uint64_t r = cl_philox_u64(seed, step);
    return (double)(r >> 11) * 0x1.0p-53;
}

// ---------------------------------------------------------------------------
// Normal-Mode ARM64 NEON Math, Norms, Direct L2, & Panel Packers
// ---------------------------------------------------------------------------

static inline float32x4_t cl_neon_expf4(float32x4_t x)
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

static inline float cl_neon_norm2_f32(const float *v, uint32_t d)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 16u <= d; j += 16u) {
        float32x4_t v0 = vld1q_f32(v + j);
        float32x4_t v1 = vld1q_f32(v + j + 4u);
        float32x4_t v2 = vld1q_f32(v + j + 8u);
        float32x4_t v3 = vld1q_f32(v + j + 12u);
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
        a2 = vfmaq_f32(a2, v2, v2);
        a3 = vfmaq_f32(a3, v3, v3);
    }
    for (; j + 4u <= d; j += 4u) {
        float32x4_t v0 = vld1q_f32(v + j);
        a0 = vfmaq_f32(a0, v0, v0);
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; j < d; j++) {
        s = fmaf(v[j], v[j], s);
    }
    return s;
}

static inline double cl_neon_norm2_f64(const double *v, uint32_t d)
{
    float64x2_t a0 = vdupq_n_f64(0.0);
    float64x2_t a1 = vdupq_n_f64(0.0);
    float64x2_t a2 = vdupq_n_f64(0.0);
    float64x2_t a3 = vdupq_n_f64(0.0);
    uint32_t j = 0u;
    for (; j + 8u <= d; j += 8u) {
        float64x2_t v0 = vld1q_f64(v + j);
        float64x2_t v1 = vld1q_f64(v + j + 2u);
        float64x2_t v2 = vld1q_f64(v + j + 4u);
        float64x2_t v3 = vld1q_f64(v + j + 6u);
        a0 = vfmaq_f64(a0, v0, v0);
        a1 = vfmaq_f64(a1, v1, v1);
        a2 = vfmaq_f64(a2, v2, v2);
        a3 = vfmaq_f64(a3, v3, v3);
    }
    for (; j + 2u <= d; j += 2u) {
        float64x2_t v0 = vld1q_f64(v + j);
        a0 = vfmaq_f64(a0, v0, v0);
    }
    double s = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
    for (; j < d; j++) {
        s = fma(v[j], v[j], s);
    }
    return s;
}

static inline float cl_neon_l2_direct_f32(const float *a, const float *b,
                                          uint32_t d)
{
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 16u <= d; j += 16u) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + j), vld1q_f32(b + j));
        float32x4_t d1 =
            vsubq_f32(vld1q_f32(a + j + 4u), vld1q_f32(b + j + 4u));
        float32x4_t d2 =
            vsubq_f32(vld1q_f32(a + j + 8u), vld1q_f32(b + j + 8u));
        float32x4_t d3 =
            vsubq_f32(vld1q_f32(a + j + 12u), vld1q_f32(b + j + 12u));
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
        s2 = vfmaq_f32(s2, d2, d2);
        s3 = vfmaq_f32(s3, d3, d3);
    }
    for (; j + 4u <= d; j += 4u) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + j), vld1q_f32(b + j));
        s0 = vfmaq_f32(s0, d0, d0);
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; j < d; j++) {
        float df = a[j] - b[j];
        s = fmaf(df, df, s);
    }
    return s <= 0.0f ? 0.0f : s;
}

static inline double cl_neon_l2_direct_f64(const double *a, const double *b,
                                           uint32_t d)
{
    float64x2_t s0 = vdupq_n_f64(0.0);
    float64x2_t s1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0);
    float64x2_t s3 = vdupq_n_f64(0.0);
    uint32_t j = 0u;
    for (; j + 8u <= d; j += 8u) {
        float64x2_t d0 = vsubq_f64(vld1q_f64(a + j), vld1q_f64(b + j));
        float64x2_t d1 =
            vsubq_f64(vld1q_f64(a + j + 2u), vld1q_f64(b + j + 2u));
        float64x2_t d2 =
            vsubq_f64(vld1q_f64(a + j + 4u), vld1q_f64(b + j + 4u));
        float64x2_t d3 =
            vsubq_f64(vld1q_f64(a + j + 6u), vld1q_f64(b + j + 6u));
        s0 = vfmaq_f64(s0, d0, d0);
        s1 = vfmaq_f64(s1, d1, d1);
        s2 = vfmaq_f64(s2, d2, d2);
        s3 = vfmaq_f64(s3, d3, d3);
    }
    for (; j + 2u <= d; j += 2u) {
        float64x2_t d0 = vsubq_f64(vld1q_f64(a + j), vld1q_f64(b + j));
        s0 = vfmaq_f64(s0, d0, d0);
    }
    double s = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
    for (; j < d; j++) {
        double df = a[j] - b[j];
        s = fma(df, df, s);
    }
    return s <= 0.0 ? 0.0 : s;
}

static inline void cl_trn4x4_f32(float32x4_t r0, float32x4_t r1, float32x4_t r2,
                                 float32x4_t r3, float *out, size_t width,
                                 size_t g)
{
    const float32x4_t t0 = vtrn1q_f32(r0, r1);
    const float32x4_t t1 = vtrn2q_f32(r0, r1);
    const float32x4_t t2 = vtrn1q_f32(r2, r3);
    const float32x4_t t3 = vtrn2q_f32(r2, r3);
    const float32x4_t c0 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t c1 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    const float32x4_t c2 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t c3 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    vst1q_f32(out + 0u * width + g, c0);
    vst1q_f32(out + 1u * width + g, c1);
    vst1q_f32(out + 2u * width + g, c2);
    vst1q_f32(out + 3u * width + g, c3);
}

// Packs row-major [rows, kc] (stride ld) into transposed width-wide panel
// [kc, width] for SME2 FMOPA.S (width == 32). Zero-pads trailing rows.
static void cl_pack_trans_blk_f32(const float *src, size_t ld, size_t rows,
                                  size_t kc, float *dst)
{
    const size_t w = CL_MR32;
    size_t q = 0u;
    if (rows == w) {
        for (; q + 4u <= kc; q += 4u) {
            float *d0 = dst + q * w;
            for (size_t g = 0u; g < w; g += 4u) {
                const float *s0 = src + (g + 0u) * ld + q;
                const float *s1 = src + (g + 1u) * ld + q;
                const float *s2 = src + (g + 2u) * ld + q;
                const float *s3 = src + (g + 3u) * ld + q;
                cl_trn4x4_f32(vld1q_f32(s0), vld1q_f32(s1), vld1q_f32(s2),
                              vld1q_f32(s3), d0, w, g);
            }
        }
        for (; q < kc; q++) {
            float *d0 = dst + q * w;
            for (size_t r = 0u; r < w; r++) {
                d0[r] = src[r * ld + q];
            }
        }
        return;
    }
    for (; q + 4u <= kc; q += 4u) {
        float *d0 = dst + q * w;
        size_t g = 0u;
        for (; g + 4u <= rows; g += 4u) {
            const float *s0 = src + (g + 0u) * ld + q;
            const float *s1 = src + (g + 1u) * ld + q;
            const float *s2 = src + (g + 2u) * ld + q;
            const float *s3 = src + (g + 3u) * ld + q;
            cl_trn4x4_f32(vld1q_f32(s0), vld1q_f32(s1), vld1q_f32(s2),
                          vld1q_f32(s3), d0, w, g);
        }
        for (size_t c = 0u; c < 4u; c++) {
            float *dr = d0 + c * w;
            for (size_t r = g; r < rows; r++) {
                dr[r] = src[r * ld + q + c];
            }
            for (size_t r = rows; r < w; r++) {
                dr[r] = 0.0f;
            }
        }
    }
    for (; q < kc; q++) {
        float *d0 = dst + q * w;
        for (size_t r = 0u; r < rows; r++) {
            d0[r] = src[r * ld + q];
        }
        for (size_t r = rows; r < w; r++) {
            d0[r] = 0.0f;
        }
    }
}

// Packs row-major [rows, kc] into transposed [kc, width] for SME2 FMOPA.D
// (width == 16 for A, width == 32 for B^T).
static void cl_pack_trans_blk_f64(const double *src, size_t ld, size_t rows,
                                  size_t kc, size_t w, double *dst)
{
    size_t q = 0u;
    if (rows == w) {
        for (; q + 2u <= kc; q += 2u) {
            double *d0 = dst + q * w;
            for (size_t g = 0u; g < w; g += 2u) {
                float64x2_t r0 = vld1q_f64(src + (g + 0u) * ld + q);
                float64x2_t r1 = vld1q_f64(src + (g + 1u) * ld + q);
                vst1q_f64(d0 + 0u * w + g, vtrn1q_f64(r0, r1));
                vst1q_f64(d0 + 1u * w + g, vtrn2q_f64(r0, r1));
            }
        }
        for (; q < kc; q++) {
            double *d0 = dst + q * w;
            for (size_t r = 0u; r < w; r++) {
                d0[r] = src[r * ld + q];
            }
        }
        return;
    }
    for (; q + 2u <= kc; q += 2u) {
        double *d0 = dst + q * w;
        size_t g = 0u;
        for (; g + 2u <= rows; g += 2u) {
            float64x2_t r0 = vld1q_f64(src + (g + 0u) * ld + q);
            float64x2_t r1 = vld1q_f64(src + (g + 1u) * ld + q);
            vst1q_f64(d0 + 0u * w + g, vtrn1q_f64(r0, r1));
            vst1q_f64(d0 + 1u * w + g, vtrn2q_f64(r0, r1));
        }
        for (size_t c = 0u; c < 2u; c++) {
            double *dr = d0 + c * w;
            for (size_t r = g; r < rows; r++) {
                dr[r] = src[r * ld + q + c];
            }
            for (size_t r = rows; r < w; r++) {
                dr[r] = 0.0;
            }
        }
    }
    for (; q < kc; q++) {
        double *d0 = dst + q * w;
        for (size_t r = 0u; r < rows; r++) {
            d0[r] = src[r * ld + q];
        }
        for (size_t r = rows; r < w; r++) {
            d0[r] = 0.0;
        }
    }
}

// ---------------------------------------------------------------------------
// Strict Streaming-Mode SME2 FMOPA Kernels (0 SVE Outside Streaming Mode)
// ---------------------------------------------------------------------------

static inline __attribute__((always_inline)) void
cl_sme_sq_f32_blk(const float *ap, const float *bp, float *c, size_t ldc,
                  uint32_t rows, size_t cols, size_t kc, int load_acc)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const svbool_t on0 = svwhilelt_b32_u64(0u, cols);
    const svbool_t on1 = svwhilelt_b32_u64(CL_TILE32, cols);

    if (load_acc) {
        if (rows < CL_MR32) {
            svzero_za();
        }
        const uint32_t top = rows < CL_TILE32 ? rows : CL_TILE32;
        for (uint32_t r = 0u; r < top; r++) {
            const float *row = c + (size_t)r * ldc;
            svld1_hor_za32(0, r, on0, row);
            svld1_hor_za32(1, r, on1, row + CL_TILE32);
        }
        for (uint32_t r = CL_TILE32; r < rows; r++) {
            const float *row = c + (size_t)r * ldc;
            svld1_hor_za32(2, r - CL_TILE32, on0, row);
            svld1_hor_za32(3, r - CL_TILE32, on1, row + CL_TILE32);
        }
    } else {
        svzero_za();
    }

    size_t q = 0u;
    if (kc >= 2u) {
        svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
        svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
        for (; q + 4u <= kc; q += 4u) {
            const svfloat32x4_t zn1 = svld1_f32_x4(full, ap + (q + 2u) * CL_MR32);
            const svfloat32x4_t zm1 = svld1_f32_x4(full, bp + (q + 2u) * CL_NR32);
            svmopa_za32_f32_m(0, all, all, svget4(zn0, 0), svget4(zm0, 0));
            svmopa_za32_f32_m(1, all, all, svget4(zn0, 0), svget4(zm0, 1));
            svmopa_za32_f32_m(2, all, all, svget4(zn0, 1), svget4(zm0, 0));
            svmopa_za32_f32_m(3, all, all, svget4(zn0, 1), svget4(zm0, 1));
            svmopa_za32_f32_m(0, all, all, svget4(zn0, 2), svget4(zm0, 2));
            svmopa_za32_f32_m(1, all, all, svget4(zn0, 2), svget4(zm0, 3));
            svmopa_za32_f32_m(2, all, all, svget4(zn0, 3), svget4(zm0, 2));
            svmopa_za32_f32_m(3, all, all, svget4(zn0, 3), svget4(zm0, 3));
            if (q + 6u <= kc) {
                zn0 = svld1_f32_x4(full, ap + (q + 4u) * CL_MR32);
                zm0 = svld1_f32_x4(full, bp + (q + 4u) * CL_NR32);
            }
            svmopa_za32_f32_m(0, all, all, svget4(zn1, 0), svget4(zm1, 0));
            svmopa_za32_f32_m(1, all, all, svget4(zn1, 0), svget4(zm1, 1));
            svmopa_za32_f32_m(2, all, all, svget4(zn1, 1), svget4(zm1, 0));
            svmopa_za32_f32_m(3, all, all, svget4(zn1, 1), svget4(zm1, 1));
            svmopa_za32_f32_m(0, all, all, svget4(zn1, 2), svget4(zm1, 2));
            svmopa_za32_f32_m(1, all, all, svget4(zn1, 2), svget4(zm1, 3));
            svmopa_za32_f32_m(2, all, all, svget4(zn1, 3), svget4(zm1, 2));
            svmopa_za32_f32_m(3, all, all, svget4(zn1, 3), svget4(zm1, 3));
        }
        if (q + 2u <= kc) {
            zn0 = svld1_f32_x4(full, ap + q * CL_MR32);
            zm0 = svld1_f32_x4(full, bp + q * CL_NR32);
            svmopa_za32_f32_m(0, all, all, svget4(zn0, 0), svget4(zm0, 0));
            svmopa_za32_f32_m(1, all, all, svget4(zn0, 0), svget4(zm0, 1));
            svmopa_za32_f32_m(2, all, all, svget4(zn0, 1), svget4(zm0, 0));
            svmopa_za32_f32_m(3, all, all, svget4(zn0, 1), svget4(zm0, 1));
            svmopa_za32_f32_m(0, all, all, svget4(zn0, 2), svget4(zm0, 2));
            svmopa_za32_f32_m(1, all, all, svget4(zn0, 2), svget4(zm0, 3));
            svmopa_za32_f32_m(2, all, all, svget4(zn0, 3), svget4(zm0, 2));
            svmopa_za32_f32_m(3, all, all, svget4(zn0, 3), svget4(zm0, 3));
            q += 2u;
        }
    }
    for (; q < kc; q++) {
        const svfloat32x2_t a0 = svld1_f32_x2(full, ap + q * CL_MR32);
        const svfloat32x2_t b0 = svld1_f32_x2(full, bp + q * CL_NR32);
        svmopa_za32_f32_m(0, all, all, svget2(a0, 0), svget2(b0, 0));
        svmopa_za32_f32_m(1, all, all, svget2(a0, 0), svget2(b0, 1));
        svmopa_za32_f32_m(2, all, all, svget2(a0, 1), svget2(b0, 0));
        svmopa_za32_f32_m(3, all, all, svget2(a0, 1), svget2(b0, 1));
    }

    const uint32_t top = rows < CL_TILE32 ? rows : CL_TILE32;
    for (uint32_t r = 0u; r < top; r++) {
        float *row = c + (size_t)r * ldc;
        svst1_hor_za32(0, r, on0, row);
        svst1_hor_za32(1, r, on1, row + CL_TILE32);
    }
    for (uint32_t r = CL_TILE32; r < rows; r++) {
        float *row = c + (size_t)r * ldc;
        svst1_hor_za32(2, r - CL_TILE32, on0, row);
        svst1_hor_za32(3, r - CL_TILE32, on1, row + CL_TILE32);
    }
}

__arm_locally_streaming __arm_new("za") static void
cl_sme_strip_f32(const float *ap, const float *bp, float *c, size_t ldc,
                 uint32_t rows, size_t cols, size_t kc, int load_acc)
{
    for (size_t j = 0u; j < cols; j += CL_NR32) {
        cl_sme_sq_f32_blk(ap, bp + j * kc, c + j, ldc, rows, cols - j, kc,
                          load_acc);
    }
}

__arm_locally_streaming __arm_new("za") static void
cl_sme_panel_f32(const float *ap, const float *bp, float *c, size_t ldc,
                 uint32_t rows, size_t cols, size_t kc, int load_acc)
{
    for (size_t j = 0u; j < cols; j += CL_NR32) {
        const float *bj = bp + j * kc;
        for (uint32_t m = 0u; m < rows; m += CL_MR32) {
            const uint32_t mr = rows - m < CL_MR32 ? (rows - m) : CL_MR32;
            cl_sme_sq_f32_blk(ap + (size_t)m * kc, bj, c + (size_t)m * ldc + j,
                              ldc, mr, cols - j, kc, load_acc);
        }
    }
}

// 8-tile 2x4 FP64 FMOPA.D block (16 rows x 32 cols = 98.8% M4 Pro ceiling).
static inline __attribute__((always_inline)) void
cl_sme_rect_f64_blk(const double *ap, const double *bp, double *c, size_t ldc,
                    uint32_t rows, size_t cols, size_t kc, int load_acc)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b64();
    const svcount_t full = svptrue_c64();
    const svbool_t on0 = svwhilelt_b64_u64(0u, cols);
    const svbool_t on1 = svwhilelt_b64_u64(CL_TILE64, cols);
    const svbool_t on2 = svwhilelt_b64_u64(2u * CL_TILE64, cols);
    const svbool_t on3 = svwhilelt_b64_u64(3u * CL_TILE64, cols);

    if (load_acc) {
        if (rows < CL_MR64) {
            svzero_za();
        }
        const uint32_t top = rows < CL_TILE64 ? rows : CL_TILE64;
        for (uint32_t r = 0u; r < top; r++) {
            const double *row = c + (size_t)r * ldc;
            svld1_hor_za64(0, r, on0, row);
            svld1_hor_za64(1, r, on1, row + CL_TILE64);
            svld1_hor_za64(2, r, on2, row + 2u * CL_TILE64);
            svld1_hor_za64(3, r, on3, row + 3u * CL_TILE64);
        }
        for (uint32_t r = CL_TILE64; r < rows; r++) {
            const double *row = c + (size_t)r * ldc;
            svld1_hor_za64(4, r - CL_TILE64, on0, row);
            svld1_hor_za64(5, r - CL_TILE64, on1, row + CL_TILE64);
            svld1_hor_za64(6, r - CL_TILE64, on2, row + 2u * CL_TILE64);
            svld1_hor_za64(7, r - CL_TILE64, on3, row + 3u * CL_TILE64);
        }
    } else {
        svzero_za();
    }

    size_t q = 0u;
    if (kc >= 2u) {
        svfloat64x4_t a01 = svld1_f64_x4(full, ap);
        svfloat64x4_t b0 = svld1_f64_x4(full, bp);
        svfloat64x4_t b1 = svld1_f64_x4(full, bp + CL_NR64);
        for (; q + 4u <= kc; q += 2u) {
            const svfloat64x4_t na01 =
                svld1_f64_x4(full, ap + (q + 2u) * CL_MR64);
            const svfloat64x4_t nb0 =
                svld1_f64_x4(full, bp + (q + 2u) * CL_NR64);
            const svfloat64x4_t nb1 =
                svld1_f64_x4(full, bp + (q + 3u) * CL_NR64);
            const svfloat64_t a0t = svget4(a01, 0);
            const svfloat64_t a0b = svget4(a01, 1);
            svmopa_za64_f64_m(0, all, all, a0t, svget4(b0, 0));
            svmopa_za64_f64_m(1, all, all, a0t, svget4(b0, 1));
            svmopa_za64_f64_m(2, all, all, a0t, svget4(b0, 2));
            svmopa_za64_f64_m(3, all, all, a0t, svget4(b0, 3));
            svmopa_za64_f64_m(4, all, all, a0b, svget4(b0, 0));
            svmopa_za64_f64_m(5, all, all, a0b, svget4(b0, 1));
            svmopa_za64_f64_m(6, all, all, a0b, svget4(b0, 2));
            svmopa_za64_f64_m(7, all, all, a0b, svget4(b0, 3));
            const svfloat64_t a1t = svget4(a01, 2);
            const svfloat64_t a1b = svget4(a01, 3);
            svmopa_za64_f64_m(0, all, all, a1t, svget4(b1, 0));
            svmopa_za64_f64_m(1, all, all, a1t, svget4(b1, 1));
            svmopa_za64_f64_m(2, all, all, a1t, svget4(b1, 2));
            svmopa_za64_f64_m(3, all, all, a1t, svget4(b1, 3));
            svmopa_za64_f64_m(4, all, all, a1b, svget4(b1, 0));
            svmopa_za64_f64_m(5, all, all, a1b, svget4(b1, 1));
            svmopa_za64_f64_m(6, all, all, a1b, svget4(b1, 2));
            svmopa_za64_f64_m(7, all, all, a1b, svget4(b1, 3));
            a01 = na01;
            b0 = nb0;
            b1 = nb1;
        }
        {
            const svfloat64_t a0t = svget4(a01, 0);
            const svfloat64_t a0b = svget4(a01, 1);
            svmopa_za64_f64_m(0, all, all, a0t, svget4(b0, 0));
            svmopa_za64_f64_m(1, all, all, a0t, svget4(b0, 1));
            svmopa_za64_f64_m(2, all, all, a0t, svget4(b0, 2));
            svmopa_za64_f64_m(3, all, all, a0t, svget4(b0, 3));
            svmopa_za64_f64_m(4, all, all, a0b, svget4(b0, 0));
            svmopa_za64_f64_m(5, all, all, a0b, svget4(b0, 1));
            svmopa_za64_f64_m(6, all, all, a0b, svget4(b0, 2));
            svmopa_za64_f64_m(7, all, all, a0b, svget4(b0, 3));
            const svfloat64_t a1t = svget4(a01, 2);
            const svfloat64_t a1b = svget4(a01, 3);
            svmopa_za64_f64_m(0, all, all, a1t, svget4(b1, 0));
            svmopa_za64_f64_m(1, all, all, a1t, svget4(b1, 1));
            svmopa_za64_f64_m(2, all, all, a1t, svget4(b1, 2));
            svmopa_za64_f64_m(3, all, all, a1t, svget4(b1, 3));
            svmopa_za64_f64_m(4, all, all, a1b, svget4(b1, 0));
            svmopa_za64_f64_m(5, all, all, a1b, svget4(b1, 1));
            svmopa_za64_f64_m(6, all, all, a1b, svget4(b1, 2));
            svmopa_za64_f64_m(7, all, all, a1b, svget4(b1, 3));
            q += 2u;
        }
    }
    for (; q < kc; q++) {
        const svfloat64x2_t a0 = svld1_f64_x2(full, ap + q * CL_MR64);
        const svfloat64x4_t b0 = svld1_f64_x4(full, bp + q * CL_NR64);
        const svfloat64_t at = svget2(a0, 0);
        const svfloat64_t ab = svget2(a0, 1);
        svmopa_za64_f64_m(0, all, all, at, svget4(b0, 0));
        svmopa_za64_f64_m(1, all, all, at, svget4(b0, 1));
        svmopa_za64_f64_m(2, all, all, at, svget4(b0, 2));
        svmopa_za64_f64_m(3, all, all, at, svget4(b0, 3));
        svmopa_za64_f64_m(4, all, all, ab, svget4(b0, 0));
        svmopa_za64_f64_m(5, all, all, ab, svget4(b0, 1));
        svmopa_za64_f64_m(6, all, all, ab, svget4(b0, 2));
        svmopa_za64_f64_m(7, all, all, ab, svget4(b0, 3));
    }

    const uint32_t top = rows < CL_TILE64 ? rows : CL_TILE64;
    for (uint32_t r = 0u; r < top; r++) {
        double *row = c + (size_t)r * ldc;
        svst1_hor_za64(0, r, on0, row);
        svst1_hor_za64(1, r, on1, row + CL_TILE64);
        svst1_hor_za64(2, r, on2, row + 2u * CL_TILE64);
        svst1_hor_za64(3, r, on3, row + 3u * CL_TILE64);
    }
    for (uint32_t r = CL_TILE64; r < rows; r++) {
        double *row = c + (size_t)r * ldc;
        svst1_hor_za64(4, r - CL_TILE64, on0, row);
        svst1_hor_za64(5, r - CL_TILE64, on1, row + CL_TILE64);
        svst1_hor_za64(6, r - CL_TILE64, on2, row + 2u * CL_TILE64);
        svst1_hor_za64(7, r - CL_TILE64, on3, row + 3u * CL_TILE64);
    }
}

__arm_locally_streaming __arm_new("za") static void
cl_sme_panel_f64(const double *ap, const double *bp, double *c, size_t ldc,
                 uint32_t rows, size_t cols, size_t kc, int load_acc)
{
    for (size_t j = 0u; j < cols; j += CL_NR64) {
        const double *bj = bp + j * kc;
        for (uint32_t m = 0u; m < rows; m += CL_MR64) {
            const uint32_t mr = rows - m < CL_MR64 ? (rows - m) : CL_MR64;
            cl_sme_rect_f64_blk(ap + (size_t)m * kc, bj,
                                c + (size_t)m * ldc + j, ldc, mr, cols - j, kc,
                                load_acc);
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-Materialization Dual-SME2 + NEON K-Means Assign & Lloyd's EM
// ---------------------------------------------------------------------------

typedef struct cl_km_f32_job {
    const float *x;
    const float *c;
    const float *c_pack;
    const float *x_norm2;
    const float *c_norm2;
    uint32_t *labels;
    float *min_dist;
    uint32_t n_start;
    uint32_t n_count;
    uint32_t k;
    uint32_t d;
    uint32_t k_pad;
    uint32_t k_tile;
    uint32_t parts;
    int do_accum;
    int use_sme;
    float err_eps;
    float *thr_work;
    size_t thr_work_floats;
    double *thr_sums;
    uint64_t *thr_cnts;
    double *thr_inertia;
    double *thr_far_dist;
    uint32_t *thr_far_idx;
    _Alignas(128) _Atomic uint32_t next_blk;
} cl_km_f32_job;

static void cl_km_direct_row_f32(const float *xr, const float *c, uint32_t k,
                                 uint32_t d, float *best_d_out,
                                 uint32_t *best_k_out)
{
    float bd = INFINITY;
    uint32_t bk = 0u;
    for (uint32_t j = 0u; j < k; j++) {
        const float dist = cl_neon_l2_direct_f32(xr, c + (size_t)j * d, d);
        if (dist < bd) {
            bd = dist;
            bk = j;
        }
    }
    *best_d_out = bd == 0.0f ? 0.0f : bd;
    *best_k_out = bk;
}

static void cl_km_scan_row_f32(const float *dots, const float *c_norm2,
                               uint32_t k0, uint32_t kt, float xn2,
                               float err_eps, float *best_d_io,
                               uint32_t *best_k_io, float *lb1_io,
                               uint32_t *k1_io, float *lb2_io)
{
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vxn2 = vdupq_n_f32(xn2);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t veps = vdupq_n_f32(err_eps);
    const uint32x4_t vstep = vdupq_n_u32(4u);

    float32x4_t vbd = vdupq_n_f32(INFINITY);
    uint32x4_t vbk = vdupq_n_u32(UINT32_MAX);
    float32x4_t vlb1 = vdupq_n_f32(INFINITY);
    uint32x4_t vk1 = vdupq_n_u32(UINT32_MAX);
    float32x4_t vlb2 = vdupq_n_f32(INFINITY);

    const uint32_t init_idx[4] = {k0, k0 + 1u, k0 + 2u, k0 + 3u};
    uint32x4_t vk = vld1q_u32(init_idx);

    uint32_t j = 0u;
    for (; j + 4u <= kt; j += 4u) {
        const float32x4_t vcn2 = vld1q_f32(c_norm2 + k0 + j);
        const float32x4_t vdot = vld1q_f32(dots + j);
        const float32x4_t vsum = vaddq_f32(vxn2, vcn2);
        const float32x4_t vd =
            vmaxq_f32(vzero, vfmsq_f32(vsum, vtwo, vdot));
        const float32x4_t verr = vmulq_f32(veps, vsum);
        const float32x4_t vlb = vsubq_f32(vd, verr);

        const uint32x4_t mb = vcltq_f32(vd, vbd);
        vbd = vbslq_f32(mb, vd, vbd);
        vbk = vbslq_u32(mb, vk, vbk);

        const uint32x4_t ml = vcltq_f32(vlb, vlb1);
        vlb2 = vbslq_f32(ml, vlb1, vminq_f32(vlb2, vlb));
        vlb1 = vbslq_f32(ml, vlb, vlb1);
        vk1 = vbslq_u32(ml, vk, vk1);

        vk = vaddq_u32(vk, vstep);
    }

    float bd_a[4], lb1_a[4], lb2_a[4];
    uint32_t bk_a[4], k1_a[4];
    vst1q_f32(bd_a, vbd);
    vst1q_u32(bk_a, vbk);
    vst1q_f32(lb1_a, vlb1);
    vst1q_u32(k1_a, vk1);
    vst1q_f32(lb2_a, vlb2);

    float bd = *best_d_io;
    uint32_t bk = *best_k_io;
    float lb1 = *lb1_io;
    uint32_t k1 = *k1_io;
    float lb2 = *lb2_io;

    for (int u = 0; u < 4; u++) {
        if (bk_a[u] != UINT32_MAX) {
            if (bd_a[u] < bd || (bd_a[u] == bd && bk_a[u] < bk)) {
                bd = bd_a[u];
                bk = bk_a[u];
            }
            if (lb1_a[u] < lb1) {
                lb2 = lb1 < lb2 ? lb1 : lb2;
                lb1 = lb1_a[u];
                k1 = k1_a[u];
            } else if (lb1_a[u] < lb2) {
                lb2 = lb1_a[u];
            }
            if (lb2_a[u] < lb2) {
                lb2 = lb2_a[u];
            }
        }
    }

    for (; j < kt; j++) {
        const uint32_t kj = k0 + j;
        const float s = xn2 + c_norm2[kj];
        float d = fmaf(-2.0f, dots[j], s);
        if (d < 0.0f) {
            d = 0.0f;
        }
        const float lb = d - err_eps * s;
        if (d < bd || (d == bd && kj < bk)) {
            bd = d;
            bk = kj;
        }
        if (lb < lb1) {
            lb2 = lb1;
            lb1 = lb;
            k1 = kj;
        } else if (lb < lb2) {
            lb2 = lb;
        }
    }

    *best_d_io = bd;
    *best_k_io = bk;
    *lb1_io = lb1;
    *k1_io = k1;
    *lb2_io = lb2;
}

static void cl_km_f32_worker(void *vctx, uint32_t tid)
{
    cl_km_f32_job *j = (cl_km_f32_job *)vctx;
    const uint32_t k = j->k;
    const uint32_t d = j->d;
    const uint32_t n_count = j->n_count;
    const uint32_t nblks = (n_count + CL_MC32 - 1u) / CL_MC32;
    const uint32_t kt = j->k_tile;
    const size_t s_ld = cl_align_up(kt, 32u) + 8u;
    const uint32_t kc_step = d < CL_KC_MAX ? d : CL_KC_MAX;

    float *wbuf =
        j->use_sme ? (j->thr_work + (size_t)tid * j->thr_work_floats) : NULL;
    float *xp = wbuf;
    float *s_tile = j->use_sme ? (xp + (size_t)CL_MC32 * kc_step) : NULL;
    double *loc_sum =
        j->do_accum ? (j->thr_sums + (size_t)tid * k * d) : NULL;
    uint64_t *loc_cnt = j->do_accum ? (j->thr_cnts + (size_t)tid * k) : NULL;

    double inertia = 0.0;
    double far_d = -1.0;
    uint32_t far_i = 0u;

    for (;;) {
        const uint32_t blk = atomic_fetch_add_explicit(&j->next_blk, 1u,
                                                       memory_order_relaxed);
        if (blk >= nblks) {
            break;
        }
        const uint32_t r_off = blk * CL_MC32;
        const uint32_t rows =
            n_count - r_off < CL_MC32 ? (n_count - r_off) : CL_MC32;
        const uint32_t g_r0 = j->n_start + r_off;
        const float *xb = j->x + (size_t)g_r0 * d;

        float bd[CL_MC32], lb1[CL_MC32], lb2[CL_MC32], xn2[CL_MC32];
        uint32_t bk[CL_MC32], k1[CL_MC32];

        if (!j->use_sme) {
            for (uint32_t r = 0u; r < rows; r++) {
                cl_km_direct_row_f32(xb + (size_t)r * d, j->c, k, d, &bd[r],
                                     &bk[r]);
            }
        } else {
            for (uint32_t r = 0u; r < rows; r++) {
                xn2[r] = (j->x_norm2 != NULL)
                             ? j->x_norm2[g_r0 + r]
                             : cl_neon_norm2_f32(xb + (size_t)r * d, d);
                bd[r] = INFINITY;
                bk[r] = UINT32_MAX;
                lb1[r] = INFINITY;
                k1[r] = UINT32_MAX;
                lb2[r] = INFINITY;
            }

            if (d <= kc_step) {
                for (uint32_t m = 0u; m < rows; m += CL_MR32) {
                    const uint32_t mr =
                        rows - m < CL_MR32 ? (rows - m) : CL_MR32;
                    cl_pack_trans_blk_f32(xb + (size_t)m * d, d, mr, d,
                                          xp + (size_t)m * d);
                }
                for (uint32_t k0 = 0u; k0 < k; k0 += kt) {
                    const uint32_t kc_cols = k - k0 < kt ? (k - k0) : kt;
                    const float *bp = j->c_pack + (size_t)k0 * d;
                    cl_sme_panel_f32(xp, bp, s_tile, s_ld, rows, kc_cols, d, 0);
                    for (uint32_t r = 0u; r < rows; r++) {
                        cl_km_scan_row_f32(s_tile + (size_t)r * s_ld,
                                           j->c_norm2, k0, kc_cols, xn2[r],
                                           j->err_eps, &bd[r], &bk[r], &lb1[r],
                                           &k1[r], &lb2[r]);
                    }
                }
            } else {
                for (uint32_t k0 = 0u; k0 < k; k0 += kt) {
                    const uint32_t kc_cols = k - k0 < kt ? (k - k0) : kt;
                    for (uint32_t p0 = 0u; p0 < d; p0 += kc_step) {
                        const uint32_t kc =
                            d - p0 < kc_step ? (d - p0) : kc_step;
                        for (uint32_t m = 0u; m < rows; m += CL_MR32) {
                            const uint32_t mr =
                                rows - m < CL_MR32 ? (rows - m) : CL_MR32;
                            cl_pack_trans_blk_f32(xb + (size_t)m * d + p0, d,
                                                  mr, kc, xp + (size_t)m * kc);
                        }
                        const float *bp =
                            j->c_pack + (size_t)p0 * j->k_pad + (size_t)k0 * kc;
                        cl_sme_panel_f32(xp, bp, s_tile, s_ld, rows, kc_cols,
                                         kc, p0 != 0u);
                    }
                    for (uint32_t r = 0u; r < rows; r++) {
                        cl_km_scan_row_f32(s_tile + (size_t)r * s_ld,
                                           j->c_norm2, k0, kc_cols, xn2[r],
                                           j->err_eps, &bd[r], &bk[r], &lb1[r],
                                           &k1[r], &lb2[r]);
                    }
                }
            }

            // Mathematically verified cancellation & tie-break refinement.
            for (uint32_t r = 0u; r < rows; r++) {
                const float berr =
                    j->err_eps * (xn2[r] + j->c_norm2[bk[r]]);
                if (bk[r] != k1[r] || lb2[r] <= bd[r] + berr) {
                    cl_km_direct_row_f32(xb + (size_t)r * d, j->c, k, d,
                                         &bd[r], &bk[r]);
                } else if (bd[r] < 64.0f * berr) {
                    bd[r] = cl_neon_l2_direct_f32(
                        xb + (size_t)r * d, j->c + (size_t)bk[r] * d, d);
                }
            }
        }

        for (uint32_t r = 0u; r < rows; r++) {
            const uint32_t gi = g_r0 + r;
            const uint32_t lbl = bk[r];
            const float dist = bd[r] == 0.0f ? 0.0f : bd[r];
            if (j->labels != NULL) {
                j->labels[gi] = lbl;
            }
            if (j->min_dist != NULL) {
                j->min_dist[gi] = dist;
            }
            const double dd = (double)dist;
            inertia += dd;
            if (dd > far_d || (dd == far_d && gi < far_i)) {
                far_d = dd;
                far_i = gi;
            }
            if (loc_sum != NULL) {
                loc_cnt[lbl]++;
                double *dst = loc_sum + (size_t)lbl * d;
                const float *xr = xb + (size_t)r * d;
                uint32_t q = 0u;
                for (; q + 4u <= d; q += 4u) {
                    float32x4_t xv = vld1q_f32(xr + q);
                    float64x2_t d0 = vaddq_f64(vld1q_f64(dst + q),
                                               vcvt_f64_f32(vget_low_f32(xv)));
                    float64x2_t d1 = vaddq_f64(vld1q_f64(dst + q + 2u),
                                               vcvt_f64_f32(vget_high_f32(xv)));
                    vst1q_f64(dst + q, d0);
                    vst1q_f64(dst + q + 2u, d1);
                }
                for (; q < d; q++) {
                    dst[q] += (double)xr[q];
                }
            }
        }
    }

    j->thr_inertia[tid] = inertia;
    j->thr_far_dist[tid] = far_d;
    j->thr_far_idx[tid] = far_i;
}

typedef struct cl_pack_c_f32_job {
    const float *c;
    float *c_pack;
    float *c_norm2;
    uint32_t k;
    uint32_t d;
    uint32_t k_pad;
    uint32_t parts;
} cl_pack_c_f32_job;

static void cl_pack_c_f32_worker(void *vctx, uint32_t tid)
{
    cl_pack_c_f32_job *j = (cl_pack_c_f32_job *)vctx;
    const uint32_t nblks = j->k_pad / CL_NR32;
    const uint32_t b0 = (uint32_t)(((uint64_t)nblks * tid) / j->parts);
    const uint32_t b1 = (uint32_t)(((uint64_t)nblks * (tid + 1u)) / j->parts);
    const uint32_t kc_step = j->d < CL_KC_MAX ? j->d : CL_KC_MAX;
    for (uint32_t b = b0; b < b1; b++) {
        const uint32_t k0 = b * CL_NR32;
        const uint32_t rows = j->k - k0 < CL_NR32 ? (j->k - k0) : CL_NR32;
        for (uint32_t r = 0u; r < rows; r++) {
            j->c_norm2[k0 + r] =
                cl_neon_norm2_f32(j->c + (size_t)(k0 + r) * j->d, j->d);
        }
        if (j->d <= kc_step) {
            cl_pack_trans_blk_f32(j->c + (size_t)k0 * j->d, j->d, rows, j->d,
                                  j->c_pack + (size_t)k0 * j->d);
        } else {
            for (uint32_t p0 = 0u; p0 < j->d; p0 += kc_step) {
                const uint32_t kc =
                    j->d - p0 < kc_step ? (j->d - p0) : kc_step;
                float *dst = j->c_pack + (size_t)p0 * j->k_pad +
                             (size_t)k0 * kc;
                cl_pack_trans_blk_f32(j->c + (size_t)k0 * j->d + p0, j->d,
                                      rows, kc, dst);
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cluster_kmeans_slice_f32(
    uint32_t n_start, uint32_t n_count, uint32_t k, uint32_t d, const float *x,
    const float *c, const float *x_norm2_pre, uint32_t *labels, float *min_dist,
    double *sum_out, uint64_t *cnt_out, double *inertia_out,
    double *far_dist_out, uint32_t *far_idx_out, uint32_t threads)
{
    if (n_count == 0u) {
        if (inertia_out != NULL) {
            *inertia_out = 0.0;
        }
        if (far_dist_out != NULL) {
            *far_dist_out = -1.0;
        }
        if (far_idx_out != NULL) {
            *far_idx_out = 0u;
        }
        return BM_OK;
    }

    const int has_sme = bm_sme_present() && k >= 8u && d >= 8u && n_count >= 16u;
    const uint32_t k_pad = (uint32_t)cl_align_up(k, CL_NR32);
    const uint32_t k_tile = k < CL_K_TILE_F32 ? k : CL_K_TILE_F32;
    const uint32_t kc_step = d < CL_KC_MAX ? d : CL_KC_MAX;
    const size_t s_ld = cl_align_up(k_tile, 32u) + 8u;

    const double work_flops = 2.0 * (double)n_count * (double)k * (double)d;
    uint32_t parts = 1u;
    if (threads != 1u && work_flops >= 1.5e6 && n_count >= 64u) {
        parts = cl_neon_threads(threads);
        const uint32_t max_b = (n_count + CL_MC32 - 1u) / CL_MC32;
        if (parts > max_b) {
            parts = max_b;
        }
    }
    if (parts < 1u) {
        parts = 1u;
    }

    const int want_accum = (sum_out != NULL && cnt_out != NULL);
    const size_t kd_bytes = (size_t)k * d * sizeof(double);
    const int fused_accum =
        want_accum && ((size_t)parts * kd_bytes <= (32u << 20));

    const size_t c_pack_bytes =
        has_sme ? cl_align_up((size_t)k_pad * d * sizeof(float), 128u) : 0u;
    const size_t cn2_bytes =
        has_sme ? cl_align_up((size_t)k_pad * sizeof(float), 128u) : 0u;
    const size_t thr_work_floats =
        cl_align_up((size_t)CL_MC32 * kc_step + (size_t)CL_MC32 * s_ld, 32u);
    const size_t thr_work_bytes =
        has_sme ? cl_align_up((size_t)parts * thr_work_floats * sizeof(float),
                              128u)
                : 0u;
    const size_t thr_sum_bytes =
        fused_accum ? cl_align_up((size_t)parts * kd_bytes, 128u) : 0u;
    const size_t thr_cnt_bytes =
        fused_accum
            ? cl_align_up((size_t)parts * k * sizeof(uint64_t), 128u)
            : 0u;
    const size_t meta_bytes =
        cl_align_up((size_t)parts * (2u * sizeof(double) + sizeof(uint32_t)),
                    128u);
    const size_t total_bytes = c_pack_bytes + cn2_bytes + thr_work_bytes +
                               thr_sum_bytes + thr_cnt_bytes + meta_bytes;

    size_t scratch_bytes = 0u;
    uint8_t *scratch = (uint8_t *)cl_scratch_acquire(total_bytes, &scratch_bytes);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }

    size_t off = 0u;
    float *c_pack = has_sme ? (float *)(scratch + off) : NULL;
    off += c_pack_bytes;
    float *c_norm2 = has_sme ? (float *)(scratch + off) : NULL;
    off += cn2_bytes;
    float *thr_work = has_sme ? (float *)(scratch + off) : NULL;
    off += thr_work_bytes;
    double *thr_sums = fused_accum ? (double *)(scratch + off) : NULL;
    off += thr_sum_bytes;
    uint64_t *thr_cnts = fused_accum ? (uint64_t *)(scratch + off) : NULL;
    off += thr_cnt_bytes;
    double *thr_inertia = (double *)(scratch + off);
    double *thr_far_dist = thr_inertia + parts;
    uint32_t *thr_far_idx = (uint32_t *)(thr_far_dist + parts);

    if (fused_accum) {
        memset(thr_sums, 0, (size_t)parts * kd_bytes);
        memset(thr_cnts, 0, (size_t)parts * k * sizeof(uint64_t));
    }

    if (has_sme) {
        uint32_t p_parts = 1u;
        if (parts > 1u && (size_t)k * d >= 16384u) {
            p_parts = k_pad / CL_NR32;
            if (p_parts > cl_pcores()) {
                p_parts = cl_pcores();
            }
            if (threads > 0u && p_parts > threads) {
                p_parts = threads;
            }
        }
        cl_pack_c_f32_job pj = {.c = c,
                                .c_pack = c_pack,
                                .c_norm2 = c_norm2,
                                .k = k,
                                .d = d,
                                .k_pad = k_pad,
                                .parts = p_parts};
        if (p_parts <= 1u) {
            cl_pack_c_f32_worker(&pj, 0u);
        } else {
            bm_sme_pool_run(cl_pack_c_f32_worker, &pj, p_parts);
        }
    }

    cl_km_f32_job job = {
        .x = x,
        .c = c,
        .c_pack = c_pack,
        .x_norm2 = x_norm2_pre,
        .c_norm2 = c_norm2,
        .labels = labels,
        .min_dist = min_dist,
        .n_start = n_start,
        .n_count = n_count,
        .k = k,
        .d = d,
        .k_pad = k_pad,
        .k_tile = k_tile,
        .parts = parts,
        .do_accum = fused_accum,
        .use_sme = has_sme,
        .err_eps = 4.0f * (float)(d + 4u) * 5.9604644775390625e-8f,
        .thr_work = thr_work,
        .thr_work_floats = thr_work_floats,
        .thr_sums = thr_sums,
        .thr_cnts = thr_cnts,
        .thr_inertia = thr_inertia,
        .thr_far_dist = thr_far_dist,
        .thr_far_idx = thr_far_idx,
    };
    atomic_init(&job.next_blk, 0u);

    if (parts == 1u) {
        cl_km_f32_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cl_km_f32_worker, &job, parts);
    }

    double tot_inertia = 0.0;
    double best_far_d = -1.0;
    uint32_t best_far_i = n_start;
    for (uint32_t t = 0u; t < parts; t++) {
        tot_inertia += thr_inertia[t];
        if (thr_far_dist[t] > best_far_d ||
            (thr_far_dist[t] == best_far_d && thr_far_idx[t] < best_far_i)) {
            best_far_d = thr_far_dist[t];
            best_far_i = thr_far_idx[t];
        }
    }

    if (want_accum) {
        memset(sum_out, 0, kd_bytes);
        memset(cnt_out, 0, (size_t)k * sizeof(uint64_t));
        if (fused_accum) {
            const size_t kd = (size_t)k * d;
            for (uint32_t t = 0u; t < parts; t++) {
                const uint64_t *tc = thr_cnts + (size_t)t * k;
                const double *ts = thr_sums + (size_t)t * kd;
                for (uint32_t j = 0u; j < k; j++) {
                    cnt_out[j] += tc[j];
                }
                for (size_t q = 0u; q < kd; q++) {
                    sum_out[q] += ts[q];
                }
            }
        } else if (labels != NULL) {
            for (uint32_t r = 0u; r < n_count; r++) {
                const uint32_t gi = n_start + r;
                const uint32_t lbl = labels[gi];
                cnt_out[lbl]++;
                double *dst = sum_out + (size_t)lbl * d;
                const float *xr = x + (size_t)gi * d;
                for (uint32_t q = 0u; q < d; q++) {
                    dst[q] += (double)xr[q];
                }
            }
        }
    }

    if (inertia_out != NULL) {
        *inertia_out = tot_inertia;
    }
    if (far_dist_out != NULL) {
        *far_dist_out = best_far_d;
    }
    if (far_idx_out != NULL) {
        *far_idx_out = best_far_i;
    }

    cl_scratch_release(scratch, scratch_bytes);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// FP64 Dual-SME2 FMOPA.D + NEON K-Means Assign & Lloyd's Accumulator
// ---------------------------------------------------------------------------

typedef struct cl_km_f64_job {
    const double *x;
    const double *c;
    const double *c_pack;
    const double *x_norm2;
    const double *c_norm2;
    uint32_t *labels;
    double *min_dist;
    uint32_t n_start;
    uint32_t n_count;
    uint32_t k;
    uint32_t d;
    uint32_t k_pad;
    uint32_t k_tile;
    uint32_t parts;
    int do_accum;
    int use_sme;
    double err_eps;
    double *thr_work;
    size_t thr_work_doubles;
    double *thr_sums;
    uint64_t *thr_cnts;
    double *thr_inertia;
    double *thr_far_dist;
    uint32_t *thr_far_idx;
    _Alignas(128) _Atomic uint32_t next_blk;
} cl_km_f64_job;

static void cl_km_direct_row_f64(const double *xr, const double *c, uint32_t k,
                                 uint32_t d, double *best_d_out,
                                 uint32_t *best_k_out)
{
    double bd = INFINITY;
    uint32_t bk = 0u;
    for (uint32_t j = 0u; j < k; j++) {
        const double dist = cl_neon_l2_direct_f64(xr, c + (size_t)j * d, d);
        if (dist < bd) {
            bd = dist;
            bk = j;
        }
    }
    *best_d_out = bd == 0.0 ? 0.0 : bd;
    *best_k_out = bk;
}

static void cl_km_scan_row_f64(const double *dots, const double *c_norm2,
                               uint32_t k0, uint32_t kt, double xn2,
                               double err_eps, double *best_d_io,
                               uint32_t *best_k_io, double *lb1_io,
                               uint32_t *k1_io, double *lb2_io)
{
    const float64x2_t vzero = vdupq_n_f64(0.0);
    const float64x2_t vxn2 = vdupq_n_f64(xn2);
    const float64x2_t vtwo = vdupq_n_f64(2.0);
    const float64x2_t veps = vdupq_n_f64(err_eps);
    const uint64x2_t vstep4 = vdupq_n_u64(4u);

    float64x2_t vbd0 = vdupq_n_f64(INFINITY), vbd1 = vdupq_n_f64(INFINITY);
    uint64x2_t vbk0 = vdupq_n_u64(UINT64_MAX), vbk1 = vdupq_n_u64(UINT64_MAX);
    float64x2_t vlb1_0 = vdupq_n_f64(INFINITY), vlb1_1 = vdupq_n_f64(INFINITY);
    uint64x2_t vk1_0 = vdupq_n_u64(UINT64_MAX), vk1_1 = vdupq_n_u64(UINT64_MAX);
    float64x2_t vlb2_0 = vdupq_n_f64(INFINITY), vlb2_1 = vdupq_n_f64(INFINITY);

    const uint64_t init0[2] = {k0, (uint64_t)k0 + 1u};
    const uint64_t init1[2] = {(uint64_t)k0 + 2u, (uint64_t)k0 + 3u};
    uint64x2_t vk0 = vld1q_u64(init0);
    uint64x2_t vk1 = vld1q_u64(init1);

    uint32_t j = 0u;
    for (; j + 4u <= kt; j += 4u) {
        const float64x2_t c0 = vld1q_f64(c_norm2 + k0 + j);
        const float64x2_t d0 = vld1q_f64(dots + j);
        const float64x2_t c1 = vld1q_f64(c_norm2 + k0 + j + 2u);
        const float64x2_t d1 = vld1q_f64(dots + j + 2u);

        const float64x2_t s0 = vaddq_f64(vxn2, c0);
        const float64x2_t s1 = vaddq_f64(vxn2, c1);
        const float64x2_t vd0 = vmaxq_f64(vzero, vfmsq_f64(s0, vtwo, d0));
        const float64x2_t vd1 = vmaxq_f64(vzero, vfmsq_f64(s1, vtwo, d1));
        const float64x2_t vlb0 = vfmsq_f64(vd0, veps, s0);
        const float64x2_t vlb1 = vfmsq_f64(vd1, veps, s1);

        const uint64x2_t mb0 = vcltq_f64(vd0, vbd0);
        vbd0 = vbslq_f64(mb0, vd0, vbd0);
        vbk0 = vbslq_u64(mb0, vk0, vbk0);
        const uint64x2_t mb1 = vcltq_f64(vd1, vbd1);
        vbd1 = vbslq_f64(mb1, vd1, vbd1);
        vbk1 = vbslq_u64(mb1, vk1, vbk1);

        const uint64x2_t ml0 = vcltq_f64(vlb0, vlb1_0);
        vlb2_0 = vbslq_f64(ml0, vlb1_0, vminq_f64(vlb2_0, vlb0));
        vlb1_0 = vbslq_f64(ml0, vlb0, vlb1_0);
        vk1_0 = vbslq_u64(ml0, vk0, vk1_0);
        const uint64x2_t ml1 = vcltq_f64(vlb1, vlb1_1);
        vlb2_1 = vbslq_f64(ml1, vlb1_1, vminq_f64(vlb2_1, vlb1));
        vlb1_1 = vbslq_f64(ml1, vlb1, vlb1_1);
        vk1_1 = vbslq_u64(ml1, vk1, vk1_1);

        vk0 = vaddq_u64(vk0, vstep4);
        vk1 = vaddq_u64(vk1, vstep4);
    }

    double bd_a[4], lb1_a[4], lb2_a[4];
    uint64_t bk_a[4], k1_a[4];
    vst1q_f64(bd_a, vbd0);
    vst1q_f64(bd_a + 2, vbd1);
    vst1q_u64(bk_a, vbk0);
    vst1q_u64(bk_a + 2, vbk1);
    vst1q_f64(lb1_a, vlb1_0);
    vst1q_f64(lb1_a + 2, vlb1_1);
    vst1q_u64(k1_a, vk1_0);
    vst1q_u64(k1_a + 2, vk1_1);
    vst1q_f64(lb2_a, vlb2_0);
    vst1q_f64(lb2_a + 2, vlb2_1);

    double bd = *best_d_io;
    uint32_t bk = *best_k_io;
    double lb1 = *lb1_io;
    uint32_t k1 = *k1_io;
    double lb2 = *lb2_io;

    for (int u = 0; u < 4; u++) {
        if (bk_a[u] != UINT64_MAX) {
            const uint32_t bku = (uint32_t)bk_a[u];
            const uint32_t k1u = (uint32_t)k1_a[u];
            if (bd_a[u] < bd || (bd_a[u] == bd && bku < bk)) {
                bd = bd_a[u];
                bk = bku;
            }
            if (lb1_a[u] < lb1) {
                lb2 = lb1 < lb2 ? lb1 : lb2;
                lb1 = lb1_a[u];
                k1 = k1u;
            } else if (lb1_a[u] < lb2) {
                lb2 = lb1_a[u];
            }
            if (lb2_a[u] < lb2) {
                lb2 = lb2_a[u];
            }
        }
    }

    for (; j < kt; j++) {
        const uint32_t kj = k0 + j;
        const double s = xn2 + c_norm2[kj];
        double d = fma(-2.0, dots[j], s);
        if (d < 0.0) {
            d = 0.0;
        }
        const double lb = d - err_eps * s;
        if (d < bd || (d == bd && kj < bk)) {
            bd = d;
            bk = kj;
        }
        if (lb < lb1) {
            lb2 = lb1;
            lb1 = lb;
            k1 = kj;
        } else if (lb < lb2) {
            lb2 = lb;
        }
    }

    *best_d_io = bd;
    *best_k_io = bk;
    *lb1_io = lb1;
    *k1_io = k1;
    *lb2_io = lb2;
}

static void cl_km_f64_worker(void *vctx, uint32_t tid)
{
    cl_km_f64_job *j = (cl_km_f64_job *)vctx;
    const uint32_t k = j->k;
    const uint32_t d = j->d;
    const uint32_t n_count = j->n_count;
    const uint32_t nblks = (n_count + CL_MC64 - 1u) / CL_MC64;
    const uint32_t kt = j->k_tile;
    const size_t s_ld = cl_align_up(kt, 16u) + 4u;
    const uint32_t kc_step = d < CL_KC_MAX ? d : CL_KC_MAX;

    double *wbuf =
        j->use_sme ? (j->thr_work + (size_t)tid * j->thr_work_doubles) : NULL;
    double *xp = wbuf;
    double *s_tile = j->use_sme ? (xp + (size_t)CL_MC64 * kc_step) : NULL;
    double *loc_sum =
        j->do_accum ? (j->thr_sums + (size_t)tid * k * d) : NULL;
    uint64_t *loc_cnt = j->do_accum ? (j->thr_cnts + (size_t)tid * k) : NULL;

    double inertia = 0.0;
    double far_d = -1.0;
    uint32_t far_i = 0u;

    for (;;) {
        const uint32_t blk = atomic_fetch_add_explicit(&j->next_blk, 1u,
                                                       memory_order_relaxed);
        if (blk >= nblks) {
            break;
        }
        const uint32_t r_off = blk * CL_MC64;
        const uint32_t rows =
            n_count - r_off < CL_MC64 ? (n_count - r_off) : CL_MC64;
        const uint32_t g_r0 = j->n_start + r_off;
        const double *xb = j->x + (size_t)g_r0 * d;

        double bd[CL_MC64], lb1[CL_MC64], lb2[CL_MC64], xn2[CL_MC64];
        uint32_t bk[CL_MC64], k1[CL_MC64];

        if (!j->use_sme) {
            for (uint32_t r = 0u; r < rows; r++) {
                cl_km_direct_row_f64(xb + (size_t)r * d, j->c, k, d, &bd[r],
                                     &bk[r]);
            }
        } else {
            for (uint32_t r = 0u; r < rows; r++) {
                xn2[r] = (j->x_norm2 != NULL)
                             ? j->x_norm2[g_r0 + r]
                             : cl_neon_norm2_f64(xb + (size_t)r * d, d);
                bd[r] = INFINITY;
                bk[r] = UINT32_MAX;
                lb1[r] = INFINITY;
                k1[r] = UINT32_MAX;
                lb2[r] = INFINITY;
            }

            if (d <= kc_step) {
                for (uint32_t m = 0u; m < rows; m += CL_MR64) {
                    const uint32_t mr =
                        rows - m < CL_MR64 ? (rows - m) : CL_MR64;
                    cl_pack_trans_blk_f64(xb + (size_t)m * d, d, mr, d,
                                          CL_MR64, xp + (size_t)m * d);
                }
                for (uint32_t k0 = 0u; k0 < k; k0 += kt) {
                    const uint32_t kc_cols = k - k0 < kt ? (k - k0) : kt;
                    const double *bp = j->c_pack + (size_t)k0 * d;
                    cl_sme_panel_f64(xp, bp, s_tile, s_ld, rows, kc_cols, d, 0);
                    for (uint32_t r = 0u; r < rows; r++) {
                        cl_km_scan_row_f64(s_tile + (size_t)r * s_ld,
                                           j->c_norm2, k0, kc_cols, xn2[r],
                                           j->err_eps, &bd[r], &bk[r], &lb1[r],
                                           &k1[r], &lb2[r]);
                    }
                }
            } else {
                for (uint32_t k0 = 0u; k0 < k; k0 += kt) {
                    const uint32_t kc_cols = k - k0 < kt ? (k - k0) : kt;
                    for (uint32_t p0 = 0u; p0 < d; p0 += kc_step) {
                        const uint32_t kc =
                            d - p0 < kc_step ? (d - p0) : kc_step;
                        for (uint32_t m = 0u; m < rows; m += CL_MR64) {
                            const uint32_t mr =
                                rows - m < CL_MR64 ? (rows - m) : CL_MR64;
                            cl_pack_trans_blk_f64(xb + (size_t)m * d + p0, d,
                                                  mr, kc, CL_MR64,
                                                  xp + (size_t)m * kc);
                        }
                        const double *bp =
                            j->c_pack + (size_t)p0 * j->k_pad + (size_t)k0 * kc;
                        cl_sme_panel_f64(xp, bp, s_tile, s_ld, rows, kc_cols,
                                         kc, p0 != 0u);
                    }
                    for (uint32_t r = 0u; r < rows; r++) {
                        cl_km_scan_row_f64(s_tile + (size_t)r * s_ld,
                                           j->c_norm2, k0, kc_cols, xn2[r],
                                           j->err_eps, &bd[r], &bk[r], &lb1[r],
                                           &k1[r], &lb2[r]);
                    }
                }
            }

            for (uint32_t r = 0u; r < rows; r++) {
                const double berr =
                    j->err_eps * (xn2[r] + j->c_norm2[bk[r]]);
                if (bk[r] != k1[r] || lb2[r] <= bd[r] + berr) {
                    cl_km_direct_row_f64(xb + (size_t)r * d, j->c, k, d,
                                         &bd[r], &bk[r]);
                } else if (bd[r] < 64.0 * berr) {
                    bd[r] = cl_neon_l2_direct_f64(
                        xb + (size_t)r * d, j->c + (size_t)bk[r] * d, d);
                }
            }
        }

        for (uint32_t r = 0u; r < rows; r++) {
            const uint32_t gi = g_r0 + r;
            const uint32_t lbl = bk[r];
            const double dist = bd[r] == 0.0 ? 0.0 : bd[r];
            if (j->labels != NULL) {
                j->labels[gi] = lbl;
            }
            if (j->min_dist != NULL) {
                j->min_dist[gi] = dist;
            }
            inertia += dist;
            if (dist > far_d || (dist == far_d && gi < far_i)) {
                far_d = dist;
                far_i = gi;
            }
            if (loc_sum != NULL) {
                loc_cnt[lbl]++;
                double *dst = loc_sum + (size_t)lbl * d;
                const double *xr = xb + (size_t)r * d;
                uint32_t q = 0u;
                for (; q + 4u <= d; q += 4u) {
                    vst1q_f64(dst + q,
                              vaddq_f64(vld1q_f64(dst + q), vld1q_f64(xr + q)));
                    vst1q_f64(dst + q + 2u,
                              vaddq_f64(vld1q_f64(dst + q + 2u),
                                        vld1q_f64(xr + q + 2u)));
                }
                for (; q < d; q++) {
                    dst[q] += xr[q];
                }
            }
        }
    }

    j->thr_inertia[tid] = inertia;
    j->thr_far_dist[tid] = far_d;
    j->thr_far_idx[tid] = far_i;
}

typedef struct cl_pack_c_f64_job {
    const double *c;
    double *c_pack;
    double *c_norm2;
    uint32_t k;
    uint32_t d;
    uint32_t k_pad;
    uint32_t parts;
} cl_pack_c_f64_job;

static void cl_pack_c_f64_worker(void *vctx, uint32_t tid)
{
    cl_pack_c_f64_job *j = (cl_pack_c_f64_job *)vctx;
    const uint32_t nblks = j->k_pad / CL_NR64;
    const uint32_t b0 = (uint32_t)(((uint64_t)nblks * tid) / j->parts);
    const uint32_t b1 = (uint32_t)(((uint64_t)nblks * (tid + 1u)) / j->parts);
    const uint32_t kc_step = j->d < CL_KC_MAX ? j->d : CL_KC_MAX;
    for (uint32_t b = b0; b < b1; b++) {
        const uint32_t k0 = b * CL_NR64;
        const uint32_t rows = j->k - k0 < CL_NR64 ? (j->k - k0) : CL_NR64;
        for (uint32_t r = 0u; r < rows; r++) {
            j->c_norm2[k0 + r] =
                cl_neon_norm2_f64(j->c + (size_t)(k0 + r) * j->d, j->d);
        }
        if (j->d <= kc_step) {
            cl_pack_trans_blk_f64(j->c + (size_t)k0 * j->d, j->d, rows, j->d,
                                  CL_NR64, j->c_pack + (size_t)k0 * j->d);
        } else {
            for (uint32_t p0 = 0u; p0 < j->d; p0 += kc_step) {
                const uint32_t kc =
                    j->d - p0 < kc_step ? (j->d - p0) : kc_step;
                double *dst = j->c_pack + (size_t)p0 * j->k_pad +
                              (size_t)k0 * kc;
                cl_pack_trans_blk_f64(j->c + (size_t)k0 * j->d + p0, j->d,
                                      rows, kc, CL_NR64, dst);
            }
        }
    }
}

static bm_status cl_kmeans_slice_f64(
    uint32_t n_start, uint32_t n_count, uint32_t k, uint32_t d, const double *x,
    const double *c, const double *x_norm2_pre, uint32_t *labels,
    double *min_dist, double *sum_out, uint64_t *cnt_out, double *inertia_out,
    double *far_dist_out, uint32_t *far_idx_out, uint32_t threads)
{
    if (n_count == 0u) {
        if (inertia_out != NULL) {
            *inertia_out = 0.0;
        }
        return BM_OK;
    }

    const int has_sme =
        bm_sme_f64_present() && k >= 8u && d >= 8u && n_count >= 16u;
    const uint32_t k_pad = (uint32_t)cl_align_up(k, CL_NR64);
    const uint32_t k_tile = k < CL_K_TILE_F64 ? k : CL_K_TILE_F64;
    const uint32_t kc_step = d < CL_KC_MAX ? d : CL_KC_MAX;
    const size_t s_ld = cl_align_up(k_tile, 16u) + 4u;

    const double work_flops = 2.0 * (double)n_count * (double)k * (double)d;
    uint32_t parts = 1u;
    if (threads != 1u && work_flops >= 5.0e5 && n_count >= 32u) {
        parts = cl_neon_threads(threads);
        const uint32_t max_b = (n_count + CL_MC64 - 1u) / CL_MC64;
        if (parts > max_b) {
            parts = max_b;
        }
    }
    if (parts < 1u) {
        parts = 1u;
    }

    const int want_accum = (sum_out != NULL && cnt_out != NULL);
    const size_t kd_bytes = (size_t)k * d * sizeof(double);
    const int fused_accum =
        want_accum && ((size_t)parts * kd_bytes <= (32u << 20));

    const size_t c_pack_bytes =
        has_sme ? cl_align_up((size_t)k_pad * d * sizeof(double), 128u) : 0u;
    const size_t cn2_bytes =
        has_sme ? cl_align_up((size_t)k_pad * sizeof(double), 128u) : 0u;
    const size_t thr_work_doubles =
        cl_align_up((size_t)CL_MC64 * kc_step + (size_t)CL_MC64 * s_ld, 16u);
    const size_t thr_work_bytes =
        has_sme ? cl_align_up((size_t)parts * thr_work_doubles * sizeof(double),
                              128u)
                : 0u;
    const size_t thr_sum_bytes =
        fused_accum ? cl_align_up((size_t)parts * kd_bytes, 128u) : 0u;
    const size_t thr_cnt_bytes =
        fused_accum
            ? cl_align_up((size_t)parts * k * sizeof(uint64_t), 128u)
            : 0u;
    const size_t meta_bytes =
        cl_align_up((size_t)parts * (2u * sizeof(double) + sizeof(uint32_t)),
                    128u);
    const size_t total_bytes = c_pack_bytes + cn2_bytes + thr_work_bytes +
                               thr_sum_bytes + thr_cnt_bytes + meta_bytes;

    size_t scratch_bytes = 0u;
    uint8_t *scratch = (uint8_t *)cl_scratch_acquire(total_bytes, &scratch_bytes);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }

    size_t off = 0u;
    double *c_pack = has_sme ? (double *)(scratch + off) : NULL;
    off += c_pack_bytes;
    double *c_norm2 = has_sme ? (double *)(scratch + off) : NULL;
    off += cn2_bytes;
    double *thr_work = has_sme ? (double *)(scratch + off) : NULL;
    off += thr_work_bytes;
    double *thr_sums = fused_accum ? (double *)(scratch + off) : NULL;
    off += thr_sum_bytes;
    uint64_t *thr_cnts = fused_accum ? (uint64_t *)(scratch + off) : NULL;
    off += thr_cnt_bytes;
    double *thr_inertia = (double *)(scratch + off);
    double *thr_far_dist = thr_inertia + parts;
    uint32_t *thr_far_idx = (uint32_t *)(thr_far_dist + parts);

    if (fused_accum) {
        memset(thr_sums, 0, (size_t)parts * kd_bytes);
        memset(thr_cnts, 0, (size_t)parts * k * sizeof(uint64_t));
    }

    if (has_sme) {
        uint32_t p_parts = 1u;
        if (parts > 1u && (size_t)k * d >= 8192u) {
            p_parts = k_pad / CL_NR64;
            if (p_parts > cl_pcores()) {
                p_parts = cl_pcores();
            }
            if (threads > 0u && p_parts > threads) {
                p_parts = threads;
            }
        }
        cl_pack_c_f64_job pj = {.c = c,
                                .c_pack = c_pack,
                                .c_norm2 = c_norm2,
                                .k = k,
                                .d = d,
                                .k_pad = k_pad,
                                .parts = p_parts};
        if (p_parts <= 1u) {
            cl_pack_c_f64_worker(&pj, 0u);
        } else {
            bm_sme_pool_run(cl_pack_c_f64_worker, &pj, p_parts);
        }
    }

    cl_km_f64_job job = {
        .x = x,
        .c = c,
        .c_pack = c_pack,
        .x_norm2 = x_norm2_pre,
        .c_norm2 = c_norm2,
        .labels = labels,
        .min_dist = min_dist,
        .n_start = n_start,
        .n_count = n_count,
        .k = k,
        .d = d,
        .k_pad = k_pad,
        .k_tile = k_tile,
        .parts = parts,
        .do_accum = fused_accum,
        .use_sme = has_sme,
        .err_eps = 4.0 * (double)(d + 4u) * 1.1102230246251565e-16,
        .thr_work = thr_work,
        .thr_work_doubles = thr_work_doubles,
        .thr_sums = thr_sums,
        .thr_cnts = thr_cnts,
        .thr_inertia = thr_inertia,
        .thr_far_dist = thr_far_dist,
        .thr_far_idx = thr_far_idx,
    };
    atomic_init(&job.next_blk, 0u);

    if (parts == 1u) {
        cl_km_f64_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cl_km_f64_worker, &job, parts);
    }

    double tot_inertia = 0.0;
    double best_far_d = -1.0;
    uint32_t best_far_i = n_start;
    for (uint32_t t = 0u; t < parts; t++) {
        tot_inertia += thr_inertia[t];
        if (thr_far_dist[t] > best_far_d ||
            (thr_far_dist[t] == best_far_d && thr_far_idx[t] < best_far_i)) {
            best_far_d = thr_far_dist[t];
            best_far_i = thr_far_idx[t];
        }
    }

    if (want_accum) {
        memset(sum_out, 0, kd_bytes);
        memset(cnt_out, 0, (size_t)k * sizeof(uint64_t));
        if (fused_accum) {
            const size_t kd = (size_t)k * d;
            for (uint32_t t = 0u; t < parts; t++) {
                const uint64_t *tc = thr_cnts + (size_t)t * k;
                const double *ts = thr_sums + (size_t)t * kd;
                for (uint32_t j = 0u; j < k; j++) {
                    cnt_out[j] += tc[j];
                }
                for (size_t q = 0u; q < kd; q++) {
                    sum_out[q] += ts[q];
                }
            }
        } else if (labels != NULL) {
            for (uint32_t r = 0u; r < n_count; r++) {
                const uint32_t gi = n_start + r;
                const uint32_t lbl = labels[gi];
                cnt_out[lbl]++;
                double *dst = sum_out + (size_t)lbl * d;
                const double *xr = x + (size_t)gi * d;
                for (uint32_t q = 0u; q < d; q++) {
                    dst[q] += xr[q];
                }
            }
        }
    }

    if (inertia_out != NULL) {
        *inertia_out = tot_inertia;
    }
    if (far_dist_out != NULL) {
        *far_dist_out = best_far_d;
    }
    if (far_idx_out != NULL) {
        *far_idx_out = best_far_i;
    }

    cl_scratch_release(scratch, scratch_bytes);
    return BM_OK;
}

typedef struct cl_pre_xn2_job {
    const void *x;
    void *xn2;
    uint32_t n;
    uint32_t d;
    uint32_t parts;
    bm_cluster_dtype dt;
} cl_pre_xn2_job;

static void cl_pre_xn2_worker(void *vctx, uint32_t tid)
{
    cl_pre_xn2_job *j = (cl_pre_xn2_job *)vctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->n * tid) / j->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->n * (tid + 1u)) / j->parts);
    if (j->dt == BM_CLUSTER_F64) {
        const double *x = (const double *)j->x;
        double *o = (double *)j->xn2;
        for (uint32_t r = r0; r < r1; r++) {
            o[r] = cl_neon_norm2_f64(x + (size_t)r * j->d, j->d);
        }
    } else {
        const float *x = (const float *)j->x;
        float *o = (float *)j->xn2;
        for (uint32_t r = r0; r < r1; r++) {
            o[r] = cl_neon_norm2_f32(x + (size_t)r * j->d, j->d);
        }
    }
}

bm_status bm_cpu_cluster_kmeans_assign(uint32_t n, uint32_t k, uint32_t d,
                                       const void *x, const void *centroids,
                                       uint32_t *labels, void *min_dist_sq,
                                       const bm_cluster_kmeans_params *params,
                                       bm_cluster_kmeans_info *info)
{
    bm_status st = bm_cluster_kmeans_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || k == 0u || d == 0u || x == NULL || centroids == NULL ||
        labels == NULL) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const size_t eb = cl_dtype_bytes(dt);
    size_t x_bytes = 0u, c_bytes = 0u, l_bytes = 0u, m_bytes = 0u;
    if (cl_mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        cl_mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        cl_mul_sz_ovf((size_t)k, (size_t)d, &c_bytes) ||
        cl_mul_sz_ovf(c_bytes, eb, &c_bytes) ||
        cl_mul_sz_ovf((size_t)n, sizeof(uint32_t), &l_bytes) ||
        cl_mul_sz_ovf((size_t)n, eb, &m_bytes)) {
        return BM_ERR_RANGE;
    }
    if (cl_ranges_overlap(labels, l_bytes, x, x_bytes) ||
        cl_ranges_overlap(labels, l_bytes, centroids, c_bytes) ||
        (min_dist_sq != NULL &&
         (cl_ranges_overlap(min_dist_sq, m_bytes, x, x_bytes) ||
          cl_ranges_overlap(min_dist_sq, m_bytes, centroids, c_bytes) ||
          cl_ranges_overlap(min_dist_sq, m_bytes, labels, l_bytes)))) {
        return BM_ERR_ARG;
    }

    double inertia = 0.0;
    if (dt == BM_CLUSTER_F64) {
        st = cl_kmeans_slice_f64(0u, n, k, d, (const double *)x,
                                 (const double *)centroids, NULL, labels,
                                 (double *)min_dist_sq, NULL, NULL, &inertia,
                                 NULL, NULL, threads);
    } else {
        st = bm_cpu_cluster_kmeans_slice_f32(
            0u, n, k, d, (const float *)x, (const float *)centroids, NULL,
            labels, (float *)min_dist_sq, NULL, NULL, &inertia, NULL, NULL,
            threads);
    }
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->iters = 1u;
        info->inertia = inertia;
        info->converged = 1;
    }
    return BM_OK;
}

bm_status bm_cpu_cluster_kmeans_fit(uint32_t n, uint32_t k, uint32_t d,
                                    const void *x, const void *c_init,
                                    void *c_out, uint32_t *labels,
                                    void *min_dist_sq,
                                    const bm_cluster_kmeans_params *params,
                                    bm_cluster_kmeans_info *info)
{
    bm_status st = bm_cluster_kmeans_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || k == 0u || d == 0u || x == NULL || c_init == NULL ||
        c_out == NULL) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 100u;
    const double tol =
        (params != NULL && params->tol > 0.0) ? params->tol : 1e-4;
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const int fixed_iters =
        params != NULL && ((params->flags & BM_CLUSTER_KM_FIXED_ITERS) != 0u);
    const size_t eb = cl_dtype_bytes(dt);

    size_t x_bytes = 0u, c_bytes = 0u, l_bytes = 0u, m_bytes = 0u;
    if (cl_mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        cl_mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        cl_mul_sz_ovf((size_t)k, (size_t)d, &c_bytes) ||
        cl_mul_sz_ovf(c_bytes, eb, &c_bytes) ||
        cl_mul_sz_ovf((size_t)n, sizeof(uint32_t), &l_bytes) ||
        cl_mul_sz_ovf((size_t)n, eb, &m_bytes)) {
        return BM_ERR_RANGE;
    }
    if (cl_ranges_overlap(c_out, c_bytes, x, x_bytes) ||
        (c_init != c_out && cl_ranges_overlap(c_out, c_bytes, c_init, c_bytes))) {
        return BM_ERR_ARG;
    }
    if (labels != NULL &&
        (cl_ranges_overlap(labels, l_bytes, x, x_bytes) ||
         cl_ranges_overlap(labels, l_bytes, c_init, c_bytes) ||
         cl_ranges_overlap(labels, l_bytes, c_out, c_bytes))) {
        return BM_ERR_ARG;
    }
    if (min_dist_sq != NULL &&
        (cl_ranges_overlap(min_dist_sq, m_bytes, x, x_bytes) ||
         cl_ranges_overlap(min_dist_sq, m_bytes, c_init, c_bytes) ||
         cl_ranges_overlap(min_dist_sq, m_bytes, c_out, c_bytes) ||
         (labels != NULL &&
          cl_ranges_overlap(min_dist_sq, m_bytes, labels, l_bytes)))) {
        return BM_ERR_ARG;
    }

    if (c_out != c_init) {
        memcpy(c_out, c_init, c_bytes);
    }

    // Allocate precomputed x_norm2, temporary labels/min_dist if caller passed
    // NULL, and double [K, D] sum + uint64 [K] counts.
    void *xn2 = NULL;
    uint32_t *lbl_buf = labels;
    void *md_buf = min_dist_sq;
    double *sums = NULL;
    uint64_t *cnts = NULL;
    uint8_t *used_far = NULL;

    if (posix_memalign(&xn2, 128u, cl_align_up(m_bytes, 128u)) != 0 ||
        posix_memalign((void **)&sums, 128u,
                       cl_align_up((size_t)k * d * sizeof(double), 128u)) !=
            0 ||
        posix_memalign((void **)&cnts, 128u,
                       cl_align_up((size_t)k * sizeof(uint64_t), 128u)) != 0) {
        free(xn2);
        free(sums);
        free(cnts);
        return BM_ERR_MEMORY;
    }
    if (lbl_buf == NULL) {
        lbl_buf = (uint32_t *)malloc(l_bytes);
    }
    if (md_buf == NULL) {
        md_buf = malloc(m_bytes);
    }
    if (lbl_buf == NULL || md_buf == NULL) {
        if (lbl_buf != labels) {
            free(lbl_buf);
        }
        if (md_buf != min_dist_sq) {
            free(md_buf);
        }
        free(xn2);
        free(sums);
        free(cnts);
        return BM_ERR_MEMORY;
    }

    uint32_t n_parts =
        (threads == 1u || x_bytes < 65536u) ? 1u : cl_neon_threads(threads);
    if (n_parts > n) {
        n_parts = n;
    }
    cl_pre_xn2_job xj = {
        .x = x, .xn2 = xn2, .n = n, .d = d, .parts = n_parts, .dt = dt};
    if (n_parts <= 1u) {
        cl_pre_xn2_worker(&xj, 0u);
    } else {
        bm_sme_pool_run(cl_pre_xn2_worker, &xj, n_parts);
    }

    const double tol_sq = tol * tol;
    uint32_t iters_done = 0u;
    uint32_t empty_total = 0u;
    double last_inertia = 0.0;
    double max_shift_sq = 0.0;
    int converged = 0;

    for (uint32_t it = 0u; it < max_iters; it++) {
        double far_d = -1.0;
        uint32_t far_i = 0u;
        if (dt == BM_CLUSTER_F64) {
            st = cl_kmeans_slice_f64(0u, n, k, d, (const double *)x,
                                     (const double *)c_out, (const double *)xn2,
                                     lbl_buf, (double *)md_buf, sums, cnts,
                                     &last_inertia, &far_d, &far_i, threads);
        } else {
            st = bm_cpu_cluster_kmeans_slice_f32(
                0u, n, k, d, (const float *)x, (const float *)c_out,
                (const float *)xn2, lbl_buf, (float *)md_buf, sums, cnts,
                &last_inertia, &far_d, &far_i, threads);
        }
        if (st != BM_OK) {
            break;
        }

        // Count empty clusters for deterministic farthest-point recovery.
        uint32_t n_empty = 0u;
        for (uint32_t j = 0u; j < k; j++) {
            if (cnts[j] == 0u) {
                n_empty++;
            }
        }
        if (n_empty > 1u && used_far == NULL) {
            used_far = (uint8_t *)calloc(n, 1u);
            if (used_far == NULL) {
                st = BM_ERR_MEMORY;
                break;
            }
        } else if (n_empty > 1u) {
            memset(used_far, 0, n);
        }

        max_shift_sq = 0.0;
        uint32_t empty_seen = 0u;
        for (uint32_t j = 0u; j < k; j++) {
            double shift_sq = 0.0;
            if (cnts[j] > 0u) {
                const double inv_cnt = 1.0 / (double)cnts[j];
                const double *sj = sums + (size_t)j * d;
                if (dt == BM_CLUSTER_F64) {
                    double *cj = (double *)c_out + (size_t)j * d;
                    for (uint32_t q = 0u; q < d; q++) {
                        const double nv = sj[q] * inv_cnt;
                        const double df = nv - cj[q];
                        shift_sq = fma(df, df, shift_sq);
                        cj[q] = nv;
                    }
                } else {
                    float *cj = (float *)c_out + (size_t)j * d;
                    for (uint32_t q = 0u; q < d; q++) {
                        const float nv = (float)(sj[q] * inv_cnt);
                        const double df = (double)nv - (double)cj[q];
                        shift_sq = fma(df, df, shift_sq);
                        cj[q] = nv;
                    }
                }
            } else {
                empty_total++;
                uint32_t pick = 0u;
                if (empty_seen == 0u) {
                    pick = far_i;
                } else {
                    double best_d = -1.0;
                    for (uint32_t r = 0u; r < n; r++) {
                        if (used_far[r]) {
                            continue;
                        }
                        const double rv =
                            (dt == BM_CLUSTER_F64)
                                ? ((const double *)md_buf)[r]
                                : (double)((const float *)md_buf)[r];
                        if (rv > best_d) {
                            best_d = rv;
                            pick = r;
                        }
                    }
                    if (best_d < 0.0) {
                        pick = j % n;
                    }
                }
                if (used_far != NULL) {
                    used_far[pick] = 1u;
                }
                empty_seen++;
                if (dt == BM_CLUSTER_F64) {
                    double *cj = (double *)c_out + (size_t)j * d;
                    const double *xp = (const double *)x + (size_t)pick * d;
                    for (uint32_t q = 0u; q < d; q++) {
                        const double df = xp[q] - cj[q];
                        shift_sq = fma(df, df, shift_sq);
                        cj[q] = xp[q];
                    }
                } else {
                    float *cj = (float *)c_out + (size_t)j * d;
                    const float *xp = (const float *)x + (size_t)pick * d;
                    for (uint32_t q = 0u; q < d; q++) {
                        const double df = (double)xp[q] - (double)cj[q];
                        shift_sq = fma(df, df, shift_sq);
                        cj[q] = xp[q];
                    }
                }
            }
            if (shift_sq > max_shift_sq) {
                max_shift_sq = shift_sq;
            }
        }

        iters_done = it + 1u;
        if (!fixed_iters && max_shift_sq <= tol_sq) {
            converged = 1;
            break;
        }
    }

    // Final assignment pass so labels, min_dist_sq, and inertia strictly match
    // final c_out (skipped free if centroids did not move on the last update).
    if (st == BM_OK && max_shift_sq > 0.0) {
        if (dt == BM_CLUSTER_F64) {
            st = cl_kmeans_slice_f64(0u, n, k, d, (const double *)x,
                                     (const double *)c_out, (const double *)xn2,
                                     lbl_buf, (double *)md_buf, NULL, NULL,
                                     &last_inertia, NULL, NULL, threads);
        } else {
            st = bm_cpu_cluster_kmeans_slice_f32(
                0u, n, k, d, (const float *)x, (const float *)c_out,
                (const float *)xn2, lbl_buf, (float *)md_buf, NULL, NULL,
                &last_inertia, NULL, NULL, threads);
        }
    }

    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->iters = iters_done;
        info->empty_recovered = empty_total;
        info->inertia = last_inertia;
        info->max_shift = sqrt(max_shift_sq);
        info->converged = converged;
    }

    free(used_far);
    if (lbl_buf != labels) {
        free(lbl_buf);
    }
    if (md_buf != min_dist_sq) {
        free(md_buf);
    }
    free(xn2);
    free(sums);
    free(cnts);
    return st;
}

// ---------------------------------------------------------------------------
// Deterministic Seeded / Greedy K-Means++ (O(N * D) Incremental Updates)
// ---------------------------------------------------------------------------

typedef struct cl_kmpp_upd_job {
    const void *x;
    const void *center;
    double *min_d2;
    uint32_t n;
    uint32_t d;
    uint32_t parts;
    int is_first;
    bm_cluster_dtype dt;
    double *thr_sum;
} cl_kmpp_upd_job;

static void cl_kmpp_upd_worker(void *vctx, uint32_t tid)
{
    cl_kmpp_upd_job *j = (cl_kmpp_upd_job *)vctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->n * tid) / j->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->n * (tid + 1u)) / j->parts);
    double sum = 0.0;
    if (j->dt == BM_CLUSTER_F64) {
        const double *x = (const double *)j->x;
        const double *c = (const double *)j->center;
        if (j->is_first) {
            for (uint32_t r = r0; r < r1; r++) {
                const double dist =
                    cl_neon_l2_direct_f64(x + (size_t)r * j->d, c, j->d);
                j->min_d2[r] = dist;
                sum += dist;
            }
        } else {
            for (uint32_t r = r0; r < r1; r++) {
                const double dist =
                    cl_neon_l2_direct_f64(x + (size_t)r * j->d, c, j->d);
                const double md = dist < j->min_d2[r] ? dist : j->min_d2[r];
                j->min_d2[r] = md;
                sum += md;
            }
        }
    } else {
        const float *x = (const float *)j->x;
        const float *c = (const float *)j->center;
        if (j->is_first) {
            for (uint32_t r = r0; r < r1; r++) {
                const double dist = (double)cl_neon_l2_direct_f32(
                    x + (size_t)r * j->d, c, j->d);
                j->min_d2[r] = dist;
                sum += dist;
            }
        } else {
            for (uint32_t r = r0; r < r1; r++) {
                const double dist = (double)cl_neon_l2_direct_f32(
                    x + (size_t)r * j->d, c, j->d);
                const double md = dist < j->min_d2[r] ? dist : j->min_d2[r];
                j->min_d2[r] = md;
                sum += md;
            }
        }
    }
    j->thr_sum[tid] = sum;
}

typedef struct cl_kmpp_trial_job {
    const void *x;
    const double *min_d2;
    const uint32_t *cands;
    uint32_t n;
    uint32_t d;
    uint32_t n_trials;
    uint32_t parts;
    bm_cluster_dtype dt;
    double *thr_pots; // [parts, n_trials]
} cl_kmpp_trial_job;

static void cl_kmpp_trial_worker(void *vctx, uint32_t tid)
{
    cl_kmpp_trial_job *j = (cl_kmpp_trial_job *)vctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->n * tid) / j->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->n * (tid + 1u)) / j->parts);
    const uint32_t nt = j->n_trials;
    double *pots = j->thr_pots + (size_t)tid * nt;
    for (uint32_t t = 0u; t < nt; t++) {
        pots[t] = 0.0;
    }
    if (j->dt == BM_CLUSTER_F64) {
        const double *x = (const double *)j->x;
        for (uint32_t r = r0; r < r1; r++) {
            const double *xr = x + (size_t)r * j->d;
            const double cur = j->min_d2[r];
            for (uint32_t t = 0u; t < nt; t++) {
                const double *ct = x + (size_t)j->cands[t] * j->d;
                const double dist = cl_neon_l2_direct_f64(xr, ct, j->d);
                pots[t] += (dist < cur) ? dist : cur;
            }
        }
    } else {
        const float *x = (const float *)j->x;
        for (uint32_t r = r0; r < r1; r++) {
            const float *xr = x + (size_t)r * j->d;
            const double cur = j->min_d2[r];
            for (uint32_t t = 0u; t < nt; t++) {
                const float *ct = x + (size_t)j->cands[t] * j->d;
                const double dist = (double)cl_neon_l2_direct_f32(xr, ct, j->d);
                pots[t] += (dist < cur) ? dist : cur;
            }
        }
    }
}

static uint32_t cl_kmpp_sample_index(const double *min_d2, const uint8_t *chosen,
                                     uint32_t n, double target)
{
    double acc = 0.0;
    uint32_t last_pos = n - 1u;
    for (uint32_t i = 0u; i < n; i++) {
        const double v = min_d2[i];
        if (v > 0.0) {
            last_pos = i;
        }
        acc += v;
        if (acc > target) {
            return i;
        }
    }
    if (!chosen[last_pos]) {
        return last_pos;
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (!chosen[i]) {
            return i;
        }
    }
    return n - 1u;
}

bm_status bm_cpu_cluster_kmeans_pp(uint32_t n, uint32_t k, uint32_t d,
                                   const void *x, void *centroids_out,
                                   uint32_t *chosen_indices,
                                   const bm_cluster_kmeans_pp_params *params,
                                   bm_cluster_kmeans_info *info)
{
    bm_status st = bm_cluster_kmeans_pp_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || k == 0u || k > n || d == 0u || x == NULL ||
        centroids_out == NULL) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const uint64_t seed = params != NULL ? params->seed : 0ull;
    const uint32_t n_trials =
        (params != NULL && params->n_local_trials > 0u)
            ? params->n_local_trials
            : 1u;
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const size_t eb = cl_dtype_bytes(dt);

    size_t x_bytes = 0u, c_bytes = 0u, idx_bytes = 0u;
    if (cl_mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        cl_mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        cl_mul_sz_ovf((size_t)k, (size_t)d, &c_bytes) ||
        cl_mul_sz_ovf(c_bytes, eb, &c_bytes) ||
        cl_mul_sz_ovf((size_t)k, sizeof(uint32_t), &idx_bytes)) {
        return BM_ERR_RANGE;
    }
    if (cl_ranges_overlap(centroids_out, c_bytes, x, x_bytes) ||
        (chosen_indices != NULL &&
         (cl_ranges_overlap(chosen_indices, idx_bytes, x, x_bytes) ||
          cl_ranges_overlap(chosen_indices, idx_bytes, centroids_out,
                            c_bytes)))) {
        return BM_ERR_ARG;
    }

    double *min_d2 = NULL;
    uint8_t *chosen = (uint8_t *)calloc(n, 1u);
    if (chosen == NULL ||
        posix_memalign((void **)&min_d2, 128u,
                       cl_align_up((size_t)n * sizeof(double), 128u)) != 0) {
        free(chosen);
        free(min_d2);
        return BM_ERR_MEMORY;
    }

    uint32_t parts =
        (threads == 1u || x_bytes < 65536u) ? 1u : cl_neon_threads(threads);
    if (parts > n) {
        parts = n;
    }
    double thr_sum[BM_CLUSTER_MAX_THREADS];
    double thr_pots[BM_CLUSTER_MAX_THREADS * BM_CLUSTER_KMPP_MAX_TRIALS];
    uint32_t cands[BM_CLUSTER_KMPP_MAX_TRIALS];

    const size_t row_bytes = (size_t)d * eb;
    const uint32_t idx0 = (uint32_t)(cl_philox_u64(seed, 0ull) % (uint64_t)n);
    chosen[idx0] = 1u;
    memcpy(centroids_out, (const uint8_t *)x + (size_t)idx0 * row_bytes,
           row_bytes);
    if (chosen_indices != NULL) {
        chosen_indices[0] = idx0;
    }

    cl_kmpp_upd_job uj = {.x = x,
                          .center = centroids_out,
                          .min_d2 = min_d2,
                          .n = n,
                          .d = d,
                          .parts = parts,
                          .is_first = 1,
                          .dt = dt,
                          .thr_sum = thr_sum};
    if (parts <= 1u) {
        cl_kmpp_upd_worker(&uj, 0u);
    } else {
        bm_sme_pool_run(cl_kmpp_upd_worker, &uj, parts);
    }
    double total_d2 = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        total_d2 += thr_sum[t];
    }

    uint64_t rng_step = 1ull;
    for (uint32_t c_idx = 1u; c_idx < k; c_idx++) {
        uint32_t best_pick = 0u;
        if (total_d2 <= 0.0) {
            for (uint32_t i = 0u; i < n; i++) {
                if (!chosen[i]) {
                    best_pick = i;
                    break;
                }
            }
            rng_step += n_trials;
        } else if (n_trials == 1u) {
            const double target =
                cl_philox_uniform(seed, rng_step++) * total_d2;
            best_pick = cl_kmpp_sample_index(min_d2, chosen, n, target);
        } else {
            for (uint32_t t = 0u; t < n_trials; t++) {
                const double target =
                    cl_philox_uniform(seed, rng_step++) * total_d2;
                cands[t] = cl_kmpp_sample_index(min_d2, chosen, n, target);
            }
            cl_kmpp_trial_job tj = {.x = x,
                                    .min_d2 = min_d2,
                                    .cands = cands,
                                    .n = n,
                                    .d = d,
                                    .n_trials = n_trials,
                                    .parts = parts,
                                    .dt = dt,
                                    .thr_pots = thr_pots};
            if (parts <= 1u) {
                cl_kmpp_trial_worker(&tj, 0u);
            } else {
                bm_sme_pool_run(cl_kmpp_trial_worker, &tj, parts);
            }
            double best_pot = INFINITY;
            best_pick = cands[0];
            for (uint32_t t = 0u; t < n_trials; t++) {
                double pot = 0.0;
                for (uint32_t p = 0u; p < parts; p++) {
                    pot += thr_pots[(size_t)p * n_trials + t];
                }
                if (pot < best_pot) {
                    best_pot = pot;
                    best_pick = cands[t];
                }
            }
        }

        chosen[best_pick] = 1u;
        void *dst_c = (uint8_t *)centroids_out + (size_t)c_idx * row_bytes;
        memcpy(dst_c, (const uint8_t *)x + (size_t)best_pick * row_bytes,
               row_bytes);
        if (chosen_indices != NULL) {
            chosen_indices[c_idx] = best_pick;
        }

        uj.center = dst_c;
        uj.is_first = 0;
        if (parts <= 1u) {
            cl_kmpp_upd_worker(&uj, 0u);
        } else {
            bm_sme_pool_run(cl_kmpp_upd_worker, &uj, parts);
        }
        total_d2 = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            total_d2 += thr_sum[t];
        }
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->iters = k;
        info->inertia = total_d2;
        info->converged = 1;
    }

    free(chosen);
    free(min_d2);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Zero-Materialization Dual-SME2 + NEON Diagonal GMM EM
// ---------------------------------------------------------------------------

typedef struct cl_gmm_f32_job {
    const float *x;
    const float *mu;
    const float *inv_var;
    const float *log_const; // log(w_k) - 0.5 * sum_d log(2*pi*var_{k,d})
    const float *mu_g;
    const float *w_pack; // packed [K, 2*D] = [B, A]
    const float *c_quad; // log(w_k) - 0.5 * sum_d (log(2*pi*var) + mu_s^2*inv_v)
    uint32_t n_start;
    uint32_t n_count;
    uint32_t k;
    uint32_t d;
    uint32_t k_pad;
    uint32_t d_pad;
    uint32_t k_tile;
    uint32_t parts;
    int use_sme;
    float *thr_work;
    size_t thr_work_floats;
    double *thr_ll;
    double *thr_nk;
    double *thr_s1;
    double *thr_s2;
    _Alignas(128) _Atomic uint32_t next_blk;
} cl_gmm_f32_job;

static void cl_gmm_f32_direct_block(const cl_gmm_f32_job *j, uint32_t g_r0,
                                    uint32_t rows, double *loc_ll,
                                    double *loc_nk, double *loc_s1,
                                    double *loc_s2, float *lp_tmp)
{
    const uint32_t k = j->k;
    const uint32_t d = j->d;
    for (uint32_t r = 0u; r < rows; r++) {
        const float *xr = j->x + (size_t)(g_r0 + r) * d;
        float mx = -INFINITY;
        for (uint32_t c = 0u; c < k; c++) {
            const float *mc = j->mu + (size_t)c * d;
            const float *iv = j->inv_var + (size_t)c * d;
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            uint32_t q = 0u;
            for (; q + 8u <= d; q += 8u) {
                float32x4_t df0 = vsubq_f32(vld1q_f32(xr + q), vld1q_f32(mc + q));
                float32x4_t df1 = vsubq_f32(vld1q_f32(xr + q + 4u),
                                            vld1q_f32(mc + q + 4u));
                a0 = vfmaq_f32(a0, vmulq_f32(df0, df0), vld1q_f32(iv + q));
                a1 = vfmaq_f32(a1, vmulq_f32(df1, df1), vld1q_f32(iv + q + 4u));
            }
            for (; q + 4u <= d; q += 4u) {
                float32x4_t df0 = vsubq_f32(vld1q_f32(xr + q), vld1q_f32(mc + q));
                a0 = vfmaq_f32(a0, vmulq_f32(df0, df0), vld1q_f32(iv + q));
            }
            float quad = vaddvq_f32(vaddq_f32(a0, a1));
            for (; q < d; q++) {
                float df = xr[q] - mc[q];
                quad = fmaf(df * df, iv[q], quad);
            }
            const float lp = fmaf(-0.5f, quad, j->log_const[c]);
            lp_tmp[c] = lp;
            if (lp > mx) {
                mx = lp;
            }
        }
        double sum_e = 0.0;
        uint32_t c = 0u;
        const float32x4_t vmx = vdupq_n_f32(mx);
        for (; c + 4u <= k; c += 4u) {
            float32x4_t ev = cl_neon_expf4(vsubq_f32(vld1q_f32(lp_tmp + c), vmx));
            vst1q_f32(lp_tmp + c, ev);
            sum_e += (double)vgetq_lane_f32(ev, 0) +
                     (double)vgetq_lane_f32(ev, 1) +
                     (double)vgetq_lane_f32(ev, 2) +
                     (double)vgetq_lane_f32(ev, 3);
        }
        for (; c < k; c++) {
            const float ev = expf(lp_tmp[c] - mx);
            lp_tmp[c] = ev;
            sum_e += (double)ev;
        }
        *loc_ll += (double)mx + log(sum_e);
        const double inv_s = 1.0 / sum_e;
        for (c = 0u; c < k; c++) {
            const double resp = (double)lp_tmp[c] * inv_s;
            loc_nk[c] += resp;
            const float *mc = j->mu + (size_t)c * d;
            double *s1 = loc_s1 + (size_t)c * d;
            double *s2 = loc_s2 + (size_t)c * d;
            const float64x2_t vr = vdupq_n_f64(resp);
            uint32_t q = 0u;
            for (; q + 4u <= d; q += 4u) {
                float32x4_t xv = vld1q_f32(xr + q);
                float32x4_t df = vsubq_f32(xv, vld1q_f32(mc + q));
                float64x2_t x0 = vcvt_f64_f32(vget_low_f32(xv));
                float64x2_t x1 = vcvt_f64_f32(vget_high_f32(xv));
                float64x2_t d0 = vcvt_f64_f32(vget_low_f32(df));
                float64x2_t d1 = vcvt_f64_f32(vget_high_f32(df));
                vst1q_f64(s1 + q, vfmaq_f64(vld1q_f64(s1 + q), vr, x0));
                vst1q_f64(s1 + q + 2u,
                          vfmaq_f64(vld1q_f64(s1 + q + 2u), vr, x1));
                vst1q_f64(s2 + q,
                          vfmaq_f64(vld1q_f64(s2 + q), vr, vmulq_f64(d0, d0)));
                vst1q_f64(s2 + q + 2u,
                          vfmaq_f64(vld1q_f64(s2 + q + 2u), vr,
                                    vmulq_f64(d1, d1)));
            }
            for (; q < d; q++) {
                const double xv = (double)xr[q];
                const double df = xv - (double)mc[q];
                s1[q] = fma(resp, xv, s1[q]);
                s2[q] = fma(resp, df * df, s2[q]);
            }
        }
    }
}

// Packs row-major [rows, cols] (stride ld) directly into NR32-wide panels
// without transposing: panel b covers cols [b*32, (b+1)*32), layout [rows, 32].
static void cl_pack_notrans_f32(const float *src, size_t ld, uint32_t rows,
                                uint32_t cols, float *dst)
{
    for (uint32_t j0 = 0u; j0 < cols; j0 += CL_NR32) {
        const uint32_t w = cols - j0 < CL_NR32 ? (cols - j0) : CL_NR32;
        float *p = dst + (size_t)j0 * rows;
        if (w == CL_NR32) {
            for (uint32_t r = 0u; r < rows; r++) {
                const float *sr = src + (size_t)r * ld + j0;
                float *dr = p + (size_t)r * CL_NR32;
                for (uint32_t u = 0u; u < CL_NR32; u += 4u) {
                    vst1q_f32(dr + u, vld1q_f32(sr + u));
                }
            }
        } else {
            for (uint32_t r = 0u; r < rows; r++) {
                const float *sr = src + (size_t)r * ld + j0;
                float *dr = p + (size_t)r * CL_NR32;
                memcpy(dr, sr, (size_t)w * sizeof(float));
                memset(dr + w, 0, (size_t)(CL_NR32 - w) * sizeof(float));
            }
        }
    }
}

static void cl_gmm_f32_worker(void *vctx, uint32_t tid)
{
    cl_gmm_f32_job *j = (cl_gmm_f32_job *)vctx;
    const uint32_t k = j->k;
    const uint32_t d = j->d;
    const uint32_t n_count = j->n_count;
    const uint32_t nblks = (n_count + CL_MR32 - 1u) / CL_MR32;
    const uint32_t kt = j->k_tile;
    const size_t l_ld = cl_align_up(kt, 32u) + 8u;
    const uint32_t d2 = 2u * d;
    const uint32_t kc_step = d2 < CL_KC_MAX ? d2 : CL_KC_MAX;

    float *wbuf = j->thr_work + (size_t)tid * j->thr_work_floats;
    double *loc_nk = j->thr_nk + (size_t)tid * k;
    double *loc_s1 = j->thr_s1 + (size_t)tid * k * d;
    double *loc_s2 = j->thr_s2 + (size_t)tid * k * d;
    double loc_ll = 0.0;

    if (!j->use_sme) {
        for (;;) {
            const uint32_t blk = atomic_fetch_add_explicit(
                &j->next_blk, 1u, memory_order_relaxed);
            if (blk >= nblks) {
                break;
            }
            const uint32_t r_off = blk * CL_MR32;
            const uint32_t rows =
                n_count - r_off < CL_MR32 ? (n_count - r_off) : CL_MR32;
            cl_gmm_f32_direct_block(j, j->n_start + r_off, rows, &loc_ll,
                                    loc_nk, loc_s1, loc_s2, wbuf);
        }
        j->thr_ll[tid] = loc_ll;
        return;
    }

    // SME2 zero-materialization fused E+M layout inside per-thread scratch:
    //   xs_row [32 * 2*D]    : shifted X' and X'^2 row-major [rows, 2*D]
    //   xa_pack [32 * kc]    : transposed [kc, 32] for E-step FMOPA
    //   l_tile [32 * l_ld]   : E-step log-densities -> normalized R [32, kt]
    //   r_pack [k_pad * 32]  : R^T panel [32, 32] blocks for M-step FMOPA
    //   xs_pack [d_pad * 32] : X' panel for M-step FMOPA
    //   x2_pack [d_pad * 32] : X'^2 panel for M-step FMOPA
    //   s1_f32 [k * d]       : float32 accumulator flushed to double every 16 blks
    //   s2_f32 [k * d]
    size_t off = 0u;
    float *xs_row = wbuf + off;
    off += cl_align_up((size_t)CL_MR32 * d2, 32u);
    float *xa_pack = wbuf + off;
    off += cl_align_up((size_t)CL_MR32 * kc_step, 32u);
    float *l_tile = wbuf + off;
    off += cl_align_up((size_t)CL_MR32 * l_ld, 32u);
    float *r_pack = wbuf + off;
    off += cl_align_up((size_t)cl_align_up(kt, CL_MR32) * CL_MR32, 32u);
    float *xs_pack = wbuf + off;
    off += cl_align_up((size_t)j->d_pad * CL_MR32, 32u);
    float *x2_pack = wbuf + off;
    off += cl_align_up((size_t)j->d_pad * CL_MR32, 32u);
    float *s1_f32 = wbuf + off;
    off += cl_align_up((size_t)k * d, 32u);
    float *s2_f32 = wbuf + off;

    uint32_t flush_cnt = 0u;
    const size_t kd = (size_t)k * d;

    for (;;) {
        const uint32_t blk = atomic_fetch_add_explicit(&j->next_blk, 1u,
                                                       memory_order_relaxed);
        if (blk >= nblks) {
            break;
        }
        const uint32_t r_off = blk * CL_MR32;
        const uint32_t rows =
            n_count - r_off < CL_MR32 ? (n_count - r_off) : CL_MR32;
        const uint32_t g_r0 = j->n_start + r_off;
        const float *xb = j->x + (size_t)g_r0 * d;

        // Build shifted X' and X'^2 in L1 once per 32-row block.
        for (uint32_t r = 0u; r < rows; r++) {
            const float *xr = xb + (size_t)r * d;
            float *d1 = xs_row + (size_t)r * d2;
            float *d2p = d1 + d;
            uint32_t q = 0u;
            for (; q + 4u <= d; q += 4u) {
                float32x4_t xv =
                    vsubq_f32(vld1q_f32(xr + q), vld1q_f32(j->mu_g + q));
                vst1q_f32(d1 + q, xv);
                vst1q_f32(d2p + q, vmulq_f32(xv, xv));
            }
            for (; q < d; q++) {
                float xv = xr[q] - j->mu_g[q];
                d1[q] = xv;
                d2p[q] = xv * xv;
            }
        }

        // Pack X' and X'^2 for M-step FMOPA (no transpose needed!).
        cl_pack_notrans_f32(xs_row, d2, rows, d, xs_pack);
        cl_pack_notrans_f32(xs_row + d, d2, rows, d, x2_pack);

        const int single_pass = (k <= kt);
        float row_mx[CL_MR32];
        double row_sum[CL_MR32];
        if (!single_pass) {
            for (uint32_t r = 0u; r < rows; r++) {
                row_mx[r] = -INFINITY;
                row_sum[r] = 0.0;
            }
            // Pass 1: online LogSumExp across K tiles (zero [N, K] memory!).
            for (uint32_t k0 = 0u; k0 < k; k0 += kt) {
                const uint32_t kc_cols = k - k0 < kt ? (k - k0) : kt;
                for (uint32_t p0 = 0u; p0 < d2; p0 += kc_step) {
                    const uint32_t kc =
                        d2 - p0 < kc_step ? (d2 - p0) : kc_step;
                    cl_pack_trans_blk_f32(xs_row + p0, d2, rows, kc, xa_pack);
                    const float *bp =
                        j->w_pack + (size_t)p0 * j->k_pad + (size_t)k0 * kc;
                    cl_sme_strip_f32(xa_pack, bp, l_tile, l_ld, rows, kc_cols,
                                     kc, p0 != 0u);
                }
                for (uint32_t r = 0u; r < rows; r++) {
                    float *lr = l_tile + (size_t)r * l_ld;
                    float mx = row_mx[r];
                    for (uint32_t c = 0u; c < kc_cols; c++) {
                        const float v = lr[c] + j->c_quad[k0 + c];
                        lr[c] = v;
                        if (v > mx) {
                            mx = v;
                        }
                    }
                    double s = row_sum[r];
                    if (mx > row_mx[r] && s > 0.0) {
                        s *= exp((double)row_mx[r] - (double)mx);
                    }
                    row_mx[r] = mx;
                    const float32x4_t vmx = vdupq_n_f32(mx);
                    uint32_t c = 0u;
                    for (; c + 4u <= kc_cols; c += 4u) {
                        float32x4_t ev =
                            cl_neon_expf4(vsubq_f32(vld1q_f32(lr + c), vmx));
                        s += (double)vgetq_lane_f32(ev, 0) +
                             (double)vgetq_lane_f32(ev, 1) +
                             (double)vgetq_lane_f32(ev, 2) +
                             (double)vgetq_lane_f32(ev, 3);
                    }
                    for (; c < kc_cols; c++) {
                        s += (double)expf(lr[c] - mx);
                    }
                    row_sum[r] = s;
                }
            }
            for (uint32_t r = 0u; r < rows; r++) {
                loc_ll += (double)row_mx[r] + log(row_sum[r]);
            }
        }

        // Single-pass (k <= kt) or Pass 2 (k > kt): compute R_tile + M-step.
        const int load_acc = (flush_cnt != 0u);
        for (uint32_t k0 = 0u; k0 < k; k0 += kt) {
            const uint32_t kc_cols = k - k0 < kt ? (k - k0) : kt;
            if (d2 <= kc_step) {
                if (k0 == 0u) {
                    cl_pack_trans_blk_f32(xs_row, d2, rows, d2, xa_pack);
                }
                const float *bp = j->w_pack + (size_t)k0 * d2;
                cl_sme_strip_f32(xa_pack, bp, l_tile, l_ld, rows, kc_cols, d2,
                                 0);
            } else {
                for (uint32_t p0 = 0u; p0 < d2; p0 += kc_step) {
                    const uint32_t kc =
                        d2 - p0 < kc_step ? (d2 - p0) : kc_step;
                    cl_pack_trans_blk_f32(xs_row + p0, d2, rows, kc, xa_pack);
                    const float *bp =
                        j->w_pack + (size_t)p0 * j->k_pad + (size_t)k0 * kc;
                    cl_sme_strip_f32(xa_pack, bp, l_tile, l_ld, rows, kc_cols,
                                     kc, p0 != 0u);
                }
            }

            // Normalize responsibilities R[rows, kc_cols] in L1.
            for (uint32_t r = 0u; r < rows; r++) {
                float *lr = l_tile + (size_t)r * l_ld;
                float mx;
                double s;
                if (single_pass) {
                    mx = -INFINITY;
                    uint32_t c = 0u;
                    float32x4_t vmx = vdupq_n_f32(-INFINITY);
                    for (; c + 4u <= kc_cols; c += 4u) {
                        float32x4_t v = vaddq_f32(vld1q_f32(lr + c),
                                                  vld1q_f32(j->c_quad + k0 + c));
                        vst1q_f32(lr + c, v);
                        vmx = vmaxq_f32(vmx, v);
                    }
                    mx = vmaxvq_f32(vmx);
                    for (; c < kc_cols; c++) {
                        const float v = lr[c] + j->c_quad[k0 + c];
                        lr[c] = v;
                        if (v > mx) {
                            mx = v;
                        }
                    }
                    s = 0.0;
                    const float32x4_t vmx_s = vdupq_n_f32(mx);
                    c = 0u;
                    for (; c + 4u <= kc_cols; c += 4u) {
                        float32x4_t ev =
                            cl_neon_expf4(vsubq_f32(vld1q_f32(lr + c), vmx_s));
                        vst1q_f32(lr + c, ev);
                        s += (double)vgetq_lane_f32(ev, 0) +
                             (double)vgetq_lane_f32(ev, 1) +
                             (double)vgetq_lane_f32(ev, 2) +
                             (double)vgetq_lane_f32(ev, 3);
                    }
                    for (; c < kc_cols; c++) {
                        const float ev = expf(lr[c] - mx);
                        lr[c] = ev;
                        s += (double)ev;
                    }
                    loc_ll += (double)mx + log(s);
                } else {
                    mx = row_mx[r];
                    s = row_sum[r];
                    const float32x4_t vmx_s = vdupq_n_f32(mx);
                    uint32_t c = 0u;
                    for (; c + 4u <= kc_cols; c += 4u) {
                        float32x4_t v = vaddq_f32(vld1q_f32(lr + c),
                                                  vld1q_f32(j->c_quad + k0 + c));
                        vst1q_f32(lr + c, cl_neon_expf4(vsubq_f32(v, vmx_s)));
                    }
                    for (; c < kc_cols; c++) {
                        lr[c] = expf(lr[c] + j->c_quad[k0 + c] - mx);
                    }
                }
                const float inv_s = (float)(1.0 / s);
                const float32x4_t vinv = vdupq_n_f32(inv_s);
                uint32_t c = 0u;
                for (; c + 4u <= kc_cols; c += 4u) {
                    float32x4_t rv = vmulq_f32(vld1q_f32(lr + c), vinv);
                    vst1q_f32(lr + c, rv);
                    loc_nk[k0 + c + 0u] += (double)vgetq_lane_f32(rv, 0);
                    loc_nk[k0 + c + 1u] += (double)vgetq_lane_f32(rv, 1);
                    loc_nk[k0 + c + 2u] += (double)vgetq_lane_f32(rv, 2);
                    loc_nk[k0 + c + 3u] += (double)vgetq_lane_f32(rv, 3);
                }
                for (; c < kc_cols; c++) {
                    const float rv = lr[c] * inv_s;
                    lr[c] = rv;
                    loc_nk[k0 + c] += (double)rv;
                }
            }

            // M-step via SME2 FMOPA: sum1[k0..k0+kc_cols, D] += R^T * X'
            //                        sum2[k0..k0+kc_cols, D] += R^T * X'^2
            cl_pack_notrans_f32(l_tile, l_ld, rows, kc_cols, r_pack);
            for (uint32_t kb = 0u; kb < kc_cols; kb += CL_MR32) {
                const uint32_t kr =
                    kc_cols - kb < CL_MR32 ? (kc_cols - kb) : CL_MR32;
                const float *ap = r_pack + (size_t)kb * rows;
                cl_sme_strip_f32(ap, xs_pack, s1_f32 + (size_t)(k0 + kb) * d, d,
                                 kr, d, rows, load_acc);
                cl_sme_strip_f32(ap, x2_pack, s2_f32 + (size_t)(k0 + kb) * d, d,
                                 kr, d, rows, load_acc);
            }
        }

        flush_cnt++;
        if (flush_cnt == 16u) {
            for (size_t q = 0u; q < kd; q++) {
                loc_s1[q] += (double)s1_f32[q];
                loc_s2[q] += (double)s2_f32[q];
            }
            flush_cnt = 0u;
        }
    }

    if (flush_cnt > 0u) {
        for (size_t q = 0u; q < kd; q++) {
            loc_s1[q] += (double)s1_f32[q];
            loc_s2[q] += (double)s2_f32[q];
        }
    }
    j->thr_ll[tid] = loc_ll;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cluster_gmm_slice_f32(uint32_t n_start, uint32_t n_count, uint32_t k,
                             uint32_t d, const float *x, const float *weights,
                             const float *means, const float *vars,
                             double reg_covar, double *ll_out, double *nk_out,
                             double *s1_out, double *s2_out, float *mu_g_out,
                             int *used_direct_out, uint32_t threads)
{
    if (n_count == 0u) {
        *ll_out = 0.0;
        memset(nk_out, 0, (size_t)k * sizeof(double));
        memset(s1_out, 0, (size_t)k * d * sizeof(double));
        memset(s2_out, 0, (size_t)k * d * sizeof(double));
        if (used_direct_out != NULL) {
            *used_direct_out = 0;
        }
        return BM_OK;
    }

    const size_t kd = (size_t)k * d;
    float *mu_g = mu_g_out;
    float *inv_var = (float *)malloc(kd * sizeof(float));
    float *log_const = (float *)malloc((size_t)k * sizeof(float));
    float *c_quad = (float *)malloc((size_t)k * sizeof(float));
    if (inv_var == NULL || log_const == NULL || c_quad == NULL) {
        free(inv_var);
        free(log_const);
        free(c_quad);
        return BM_ERR_MEMORY;
    }

    // Global mean shift for cancellation immunity.
    for (uint32_t q = 0u; q < d; q++) {
        double sm = 0.0;
        for (uint32_t c = 0u; c < k; c++) {
            sm += (double)means[(size_t)c * d + q];
        }
        mu_g[q] = (float)(sm / (double)k);
    }

    double max_q = 0.0;
    for (uint32_t c = 0u; c < k; c++) {
        const double lw = log((double)weights[c] > 1e-30 ? (double)weights[c]
                                                         : 1e-30);
        double log_det = 0.0;
        double quad_mu = 0.0;
        for (uint32_t q = 0u; q < d; q++) {
            double v = (double)vars[(size_t)c * d + q];
            if (v < reg_covar) {
                v = reg_covar;
            }
            const double iv = 1.0 / v;
            inv_var[(size_t)c * d + q] = (float)iv;
            log_det += CL_LOG_2PI + log(v);
            const double ms = (double)means[(size_t)c * d + q] - (double)mu_g[q];
            const double mq = ms * ms * iv;
            if (mq > max_q) {
                max_q = mq;
            }
            quad_mu += mq;
        }
        log_const[c] = (float)(lw - 0.5 * log_det);
        c_quad[c] = (float)(lw - 0.5 * (log_det + quad_mu));
    }

    const int use_sme = (max_q <= CL_GMM_DIRECT_THRESH) && bm_sme_present() &&
                        k >= 8u && d >= 8u && n_count >= 16u;
    if (used_direct_out != NULL) {
        *used_direct_out = !use_sme;
    }

    const uint32_t k_pad = (uint32_t)cl_align_up(k, CL_NR32);
    const uint32_t d_pad = (uint32_t)cl_align_up(d, CL_NR32);
    const uint32_t kt = k < CL_K_TILE_F32 ? k : CL_K_TILE_F32;
    const size_t l_ld = cl_align_up(kt, 32u) + 8u;
    const uint32_t d2 = 2u * d;
    const uint32_t kc_step = d2 < CL_KC_MAX ? d2 : CL_KC_MAX;

    const double work_flops = 8.0 * (double)n_count * (double)k * (double)d;
    uint32_t parts = 1u;
    if (threads != 1u && work_flops >= 1.5e6 && n_count >= 64u) {
        parts = use_sme ? cl_sme_span_threads(threads) : cl_neon_threads(threads);
        const uint32_t max_b = (n_count + CL_MR32 - 1u) / CL_MR32;
        if (parts > max_b) {
            parts = max_b;
        }
    }
    if (parts < 1u) {
        parts = 1u;
    }

    const size_t w_pack_bytes =
        use_sme ? cl_align_up((size_t)k_pad * d2 * sizeof(float), 128u) : 0u;
    size_t thr_work_floats = cl_align_up(k, 32u);
    if (use_sme) {
        thr_work_floats =
            cl_align_up((size_t)CL_MR32 * d2, 32u) +
            cl_align_up((size_t)CL_MR32 * kc_step, 32u) +
            cl_align_up((size_t)CL_MR32 * l_ld, 32u) +
            cl_align_up((size_t)cl_align_up(kt, CL_MR32) * CL_MR32, 32u) +
            2u * cl_align_up((size_t)d_pad * CL_MR32, 32u) +
            2u * cl_align_up(kd, 32u);
    }
    const size_t thr_work_bytes =
        cl_align_up((size_t)parts * thr_work_floats * sizeof(float), 128u);
    const size_t thr_ll_bytes =
        cl_align_up((size_t)parts * sizeof(double), 128u);
    const size_t thr_nk_bytes =
        cl_align_up((size_t)parts * k * sizeof(double), 128u);
    const size_t thr_s_bytes =
        cl_align_up((size_t)parts * kd * sizeof(double), 128u);
    const size_t total_bytes =
        w_pack_bytes + thr_work_bytes + thr_ll_bytes + thr_nk_bytes +
        2u * thr_s_bytes;

    size_t scratch_bytes = 0u;
    uint8_t *scratch = (uint8_t *)cl_scratch_acquire(total_bytes, &scratch_bytes);
    if (scratch == NULL) {
        free(inv_var);
        free(log_const);
        free(c_quad);
        return BM_ERR_MEMORY;
    }

    size_t off = 0u;
    float *w_pack = use_sme ? (float *)(scratch + off) : NULL;
    off += w_pack_bytes;
    float *thr_work = (float *)(scratch + off);
    off += thr_work_bytes;
    double *thr_ll = (double *)(scratch + off);
    off += thr_ll_bytes;
    double *thr_nk = (double *)(scratch + off);
    off += thr_nk_bytes;
    double *thr_s1 = (double *)(scratch + off);
    off += thr_s_bytes;
    double *thr_s2 = (double *)(scratch + off);

    memset(thr_nk, 0, (size_t)parts * k * sizeof(double));
    memset(thr_s1, 0, (size_t)parts * kd * sizeof(double));
    memset(thr_s2, 0, (size_t)parts * kd * sizeof(double));

    if (use_sme) {
        float *w_aug = (float *)malloc((size_t)k * d2 * sizeof(float));
        if (w_aug == NULL) {
            cl_scratch_release(scratch, scratch_bytes);
            free(inv_var);
            free(log_const);
            free(c_quad);
            return BM_ERR_MEMORY;
        }
        for (uint32_t c = 0u; c < k; c++) {
            float *wb = w_aug + (size_t)c * d2;
            float *wa = wb + d;
            const float *mc = means + (size_t)c * d;
            const float *iv = inv_var + (size_t)c * d;
            for (uint32_t q = 0u; q < d; q++) {
                const float ms = mc[q] - mu_g[q];
                wb[q] = ms * iv[q];
                wa[q] = -0.5f * iv[q];
            }
        }
        for (uint32_t k0 = 0u; k0 < k; k0 += CL_NR32) {
            const uint32_t rows = k - k0 < CL_NR32 ? (k - k0) : CL_NR32;
            if (d2 <= kc_step) {
                cl_pack_trans_blk_f32(w_aug + (size_t)k0 * d2, d2, rows, d2,
                                      w_pack + (size_t)k0 * d2);
            } else {
                for (uint32_t p0 = 0u; p0 < d2; p0 += kc_step) {
                    const uint32_t kc =
                        d2 - p0 < kc_step ? (d2 - p0) : kc_step;
                    cl_pack_trans_blk_f32(
                        w_aug + (size_t)k0 * d2 + p0, d2, rows, kc,
                        w_pack + (size_t)p0 * k_pad + (size_t)k0 * kc);
                }
            }
        }
        free(w_aug);
    }

    cl_gmm_f32_job job = {
        .x = x,
        .mu = means,
        .inv_var = inv_var,
        .log_const = log_const,
        .mu_g = mu_g,
        .w_pack = w_pack,
        .c_quad = c_quad,
        .n_start = n_start,
        .n_count = n_count,
        .k = k,
        .d = d,
        .k_pad = k_pad,
        .d_pad = d_pad,
        .k_tile = kt,
        .parts = parts,
        .use_sme = use_sme,
        .thr_work = thr_work,
        .thr_work_floats = thr_work_floats,
        .thr_ll = thr_ll,
        .thr_nk = thr_nk,
        .thr_s1 = thr_s1,
        .thr_s2 = thr_s2,
    };
    atomic_init(&job.next_blk, 0u);

    if (parts == 1u) {
        cl_gmm_f32_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cl_gmm_f32_worker, &job, parts);
    }

    double tot_ll = 0.0;
    memset(nk_out, 0, (size_t)k * sizeof(double));
    memset(s1_out, 0, kd * sizeof(double));
    memset(s2_out, 0, kd * sizeof(double));
    for (uint32_t t = 0u; t < parts; t++) {
        tot_ll += thr_ll[t];
        const double *tnk = thr_nk + (size_t)t * k;
        const double *ts1 = thr_s1 + (size_t)t * kd;
        const double *ts2 = thr_s2 + (size_t)t * kd;
        for (uint32_t c = 0u; c < k; c++) {
            nk_out[c] += tnk[c];
        }
        for (size_t q = 0u; q < kd; q++) {
            s1_out[q] += ts1[q];
            s2_out[q] += ts2[q];
        }
    }
    *ll_out = tot_ll;

    cl_scratch_release(scratch, scratch_bytes);
    free(inv_var);
    free(log_const);
    free(c_quad);
    return BM_OK;
}

typedef struct cl_gmm_f64_job {
    const double *x;
    const double *mu;
    const double *inv_var;
    const double *log_const;
    uint32_t n;
    uint32_t k;
    uint32_t d;
    uint32_t parts;
    double *thr_ll;
    double *thr_nk;
    double *thr_s1;
    double *thr_s2;
    double *thr_lp;
} cl_gmm_f64_job;

static void cl_gmm_f64_worker(void *vctx, uint32_t tid)
{
    cl_gmm_f64_job *j = (cl_gmm_f64_job *)vctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->n * tid) / j->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->n * (tid + 1u)) / j->parts);
    const uint32_t k = j->k;
    const uint32_t d = j->d;
    double *loc_nk = j->thr_nk + (size_t)tid * k;
    double *loc_s1 = j->thr_s1 + (size_t)tid * k * d;
    double *loc_s2 = j->thr_s2 + (size_t)tid * k * d;
    double *lp = j->thr_lp + (size_t)tid * k;
    double loc_ll = 0.0;

    for (uint32_t r = r0; r < r1; r++) {
        const double *xr = j->x + (size_t)r * d;
        double mx = -INFINITY;
        for (uint32_t c = 0u; c < k; c++) {
            const double *mc = j->mu + (size_t)c * d;
            const double *iv = j->inv_var + (size_t)c * d;
            float64x2_t a0 = vdupq_n_f64(0.0);
            float64x2_t a1 = vdupq_n_f64(0.0);
            uint32_t q = 0u;
            for (; q + 4u <= d; q += 4u) {
                float64x2_t d0 = vsubq_f64(vld1q_f64(xr + q), vld1q_f64(mc + q));
                float64x2_t d1 = vsubq_f64(vld1q_f64(xr + q + 2u),
                                           vld1q_f64(mc + q + 2u));
                a0 = vfmaq_f64(a0, vmulq_f64(d0, d0), vld1q_f64(iv + q));
                a1 = vfmaq_f64(a1, vmulq_f64(d1, d1), vld1q_f64(iv + q + 2u));
            }
            for (; q + 2u <= d; q += 2u) {
                float64x2_t d0 = vsubq_f64(vld1q_f64(xr + q), vld1q_f64(mc + q));
                a0 = vfmaq_f64(a0, vmulq_f64(d0, d0), vld1q_f64(iv + q));
            }
            double quad = vaddvq_f64(vaddq_f64(a0, a1));
            for (; q < d; q++) {
                const double df = xr[q] - mc[q];
                quad = fma(df * df, iv[q], quad);
            }
            const double v = fma(-0.5, quad, j->log_const[c]);
            lp[c] = v;
            if (v > mx) {
                mx = v;
            }
        }
        double se = 0.0;
        for (uint32_t c = 0u; c < k; c++) {
            const double ev = exp(lp[c] - mx);
            lp[c] = ev;
            se += ev;
        }
        loc_ll += mx + log(se);
        const double inv_s = 1.0 / se;
        for (uint32_t c = 0u; c < k; c++) {
            const double resp = lp[c] * inv_s;
            loc_nk[c] += resp;
            const double *mc = j->mu + (size_t)c * d;
            double *s1 = loc_s1 + (size_t)c * d;
            double *s2 = loc_s2 + (size_t)c * d;
            const float64x2_t vr = vdupq_n_f64(resp);
            uint32_t q = 0u;
            for (; q + 2u <= d; q += 2u) {
                float64x2_t xv = vld1q_f64(xr + q);
                float64x2_t df = vsubq_f64(xv, vld1q_f64(mc + q));
                vst1q_f64(s1 + q, vfmaq_f64(vld1q_f64(s1 + q), vr, xv));
                vst1q_f64(s2 + q,
                          vfmaq_f64(vld1q_f64(s2 + q), vr, vmulq_f64(df, df)));
            }
            for (; q < d; q++) {
                const double df = xr[q] - mc[q];
                s1[q] = fma(resp, xr[q], s1[q]);
                s2[q] = fma(resp, df * df, s2[q]);
            }
        }
    }
    j->thr_ll[tid] = loc_ll;
}

bm_status bm_cpu_cluster_gmm_em(uint32_t n, uint32_t k, uint32_t d,
                                const void *x, const void *weights_init,
                                const void *means_init, const void *vars_init,
                                void *weights_out, void *means_out,
                                void *vars_out,
                                const bm_cluster_gmm_params *params,
                                bm_cluster_gmm_info *info)
{
    bm_status st = bm_cluster_gmm_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || k == 0u || d == 0u || x == NULL || weights_init == NULL ||
        means_init == NULL || vars_init == NULL || weights_out == NULL ||
        means_out == NULL || vars_out == NULL) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 10u;
    const double tol =
        (params != NULL && params->tol > 0.0) ? params->tol : 1e-4;
    const double reg_covar =
        (params != NULL && params->reg_covar > 0.0)
            ? params->reg_covar
            : BM_CLUSTER_GMM_MIN_REG_COVAR;
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const int fixed_iters =
        params != NULL && ((params->flags & BM_CLUSTER_GMM_FIXED_ITERS) != 0u);
    const size_t eb = cl_dtype_bytes(dt);

    size_t x_bytes = 0u, w_bytes = 0u, kd_bytes = 0u;
    if (cl_mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        cl_mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        cl_mul_sz_ovf((size_t)k, eb, &w_bytes) ||
        cl_mul_sz_ovf((size_t)k, (size_t)d, &kd_bytes) ||
        cl_mul_sz_ovf(kd_bytes, eb, &kd_bytes)) {
        return BM_ERR_RANGE;
    }
    // Outputs must not overlap x, each other, or mismatched inputs.
    if (cl_ranges_overlap(weights_out, w_bytes, x, x_bytes) ||
        cl_ranges_overlap(means_out, kd_bytes, x, x_bytes) ||
        cl_ranges_overlap(vars_out, kd_bytes, x, x_bytes) ||
        cl_ranges_overlap(weights_out, w_bytes, means_out, kd_bytes) ||
        cl_ranges_overlap(weights_out, w_bytes, vars_out, kd_bytes) ||
        cl_ranges_overlap(means_out, kd_bytes, vars_out, kd_bytes) ||
        (weights_out != weights_init &&
         cl_ranges_overlap(weights_out, w_bytes, weights_init, w_bytes)) ||
        (means_out != means_init &&
         cl_ranges_overlap(means_out, kd_bytes, means_init, kd_bytes)) ||
        (vars_out != vars_init &&
         cl_ranges_overlap(vars_out, kd_bytes, vars_init, kd_bytes)) ||
        cl_ranges_overlap(weights_out, w_bytes, means_init, kd_bytes) ||
        cl_ranges_overlap(weights_out, w_bytes, vars_init, kd_bytes) ||
        cl_ranges_overlap(means_out, kd_bytes, weights_init, w_bytes) ||
        cl_ranges_overlap(means_out, kd_bytes, vars_init, kd_bytes) ||
        cl_ranges_overlap(vars_out, kd_bytes, weights_init, w_bytes) ||
        cl_ranges_overlap(vars_out, kd_bytes, means_init, kd_bytes)) {
        return BM_ERR_ARG;
    }

    // Validate positivity and finiteness of initial weights and variances.
    const size_t kd = (size_t)k * d;
    if (dt == BM_CLUSTER_F64) {
        const double *wi = (const double *)weights_init;
        const double *vi = (const double *)vars_init;
        for (uint32_t c = 0u; c < k; c++) {
            if (!isfinite(wi[c]) || wi[c] <= 0.0) {
                return BM_ERR_ARG;
            }
        }
        for (size_t q = 0u; q < kd; q++) {
            if (!isfinite(vi[q]) || vi[q] <= 0.0) {
                return BM_ERR_ARG;
            }
        }
    } else {
        const float *wi = (const float *)weights_init;
        const float *vi = (const float *)vars_init;
        for (uint32_t c = 0u; c < k; c++) {
            if (!isfinite(wi[c]) || wi[c] <= 0.0f) {
                return BM_ERR_ARG;
            }
        }
        for (size_t q = 0u; q < kd; q++) {
            if (!isfinite(vi[q]) || vi[q] <= 0.0f) {
                return BM_ERR_ARG;
            }
        }
    }

    if (weights_out != weights_init) {
        memcpy(weights_out, weights_init, w_bytes);
    }
    if (means_out != means_init) {
        memcpy(means_out, means_init, kd_bytes);
    }
    if (vars_out != vars_init) {
        memcpy(vars_out, vars_init, kd_bytes);
    }

    double *nk = (double *)malloc((size_t)k * sizeof(double));
    double *s1 = (double *)malloc(kd * sizeof(double));
    double *s2 = (double *)malloc(kd * sizeof(double));
    float *mu_g = (float *)malloc((size_t)d * sizeof(float));
    if (nk == NULL || s1 == NULL || s2 == NULL || mu_g == NULL) {
        free(nk);
        free(s1);
        free(s2);
        free(mu_g);
        return BM_ERR_MEMORY;
    }

    double prev_ll = 0.0;
    double last_ll = 0.0;
    double ll_change = 0.0;
    uint32_t iters_done = 0u;
    int converged = 0;

    if (dt == BM_CLUSTER_F32) {
        float *wo = (float *)weights_out;
        float *mo = (float *)means_out;
        float *vo = (float *)vars_out;
        for (uint32_t it = 0u; it < max_iters; it++) {
            int used_direct = 0;
            st = bm_cpu_cluster_gmm_slice_f32(
                0u, n, k, d, (const float *)x, wo, mo, vo, reg_covar, &last_ll,
                nk, s1, s2, mu_g, &used_direct, threads);
            if (st != BM_OK) {
                break;
            }
            // M-step update in float64.
            double w_sum = 0.0;
            for (uint32_t c = 0u; c < k; c++) {
                const double nkc = nk[c];
                const double wc = nkc > 1e-12 ? (nkc / (double)n) : 1e-12;
                wo[c] = (float)wc;
                w_sum += wc;
                float *mc = mo + (size_t)c * d;
                float *vc = vo + (size_t)c * d;
                const double *s1c = s1 + (size_t)c * d;
                const double *s2c = s2 + (size_t)c * d;
                if (nkc > 1e-12) {
                    const double inv_nk = 1.0 / nkc;
                    for (uint32_t q = 0u; q < d; q++) {
                        double new_mu, new_var;
                        if (used_direct) {
                            const double old_mu = (double)mc[q];
                            new_mu = s1c[q] * inv_nk;
                            const double dm = new_mu - old_mu;
                            new_var = s2c[q] * inv_nk - dm * dm;
                        } else {
                            const double ms = s1c[q] * inv_nk;
                            new_mu = ms + (double)mu_g[q];
                            new_var = s2c[q] * inv_nk - ms * ms;
                        }
                        if (new_var < reg_covar) {
                            new_var = reg_covar;
                        }
                        mc[q] = (float)new_mu;
                        vc[q] = (float)new_var;
                    }
                } else {
                    for (uint32_t q = 0u; q < d; q++) {
                        vc[q] = (float)reg_covar;
                    }
                }
            }
            if (w_sum > 0.0) {
                for (uint32_t c = 0u; c < k; c++) {
                    wo[c] = (float)((double)wo[c] / w_sum);
                }
            }
            iters_done = it + 1u;
            if (it > 0u) {
                ll_change = fabs(last_ll - prev_ll) / (double)n;
                if (!fixed_iters && ll_change <= tol) {
                    converged = 1;
                    break;
                }
            }
            prev_ll = last_ll;
        }
    } else {
        double *wo = (double *)weights_out;
        double *mo = (double *)means_out;
        double *vo = (double *)vars_out;
        double *inv_var = (double *)malloc(kd * sizeof(double));
        double *log_const = (double *)malloc((size_t)k * sizeof(double));
        uint32_t parts =
            (threads == 1u || (double)n * k * d < 2.0e5)
                ? 1u
                : cl_neon_threads(threads);
        if (parts > n) {
            parts = n;
        }
        double *thr_ll = (double *)malloc((size_t)parts * sizeof(double));
        double *thr_nk = (double *)malloc((size_t)parts * k * sizeof(double));
        double *thr_s1 = (double *)malloc((size_t)parts * kd * sizeof(double));
        double *thr_s2 = (double *)malloc((size_t)parts * kd * sizeof(double));
        double *thr_lp = (double *)malloc((size_t)parts * k * sizeof(double));
        if (!inv_var || !log_const || !thr_ll || !thr_nk || !thr_s1 ||
            !thr_s2 || !thr_lp) {
            free(inv_var);
            free(log_const);
            free(thr_ll);
            free(thr_nk);
            free(thr_s1);
            free(thr_s2);
            free(thr_lp);
            free(nk);
            free(s1);
            free(s2);
            free(mu_g);
            return BM_ERR_MEMORY;
        }
        for (uint32_t it = 0u; it < max_iters; it++) {
            for (uint32_t c = 0u; c < k; c++) {
                const double lw = log(wo[c] > 1e-300 ? wo[c] : 1e-300);
                double ld = 0.0;
                for (uint32_t q = 0u; q < d; q++) {
                    double v = vo[(size_t)c * d + q];
                    if (v < reg_covar) {
                        v = reg_covar;
                    }
                    inv_var[(size_t)c * d + q] = 1.0 / v;
                    ld += CL_LOG_2PI + log(v);
                }
                log_const[c] = lw - 0.5 * ld;
            }
            memset(thr_nk, 0, (size_t)parts * k * sizeof(double));
            memset(thr_s1, 0, (size_t)parts * kd * sizeof(double));
            memset(thr_s2, 0, (size_t)parts * kd * sizeof(double));
            cl_gmm_f64_job job = {.x = (const double *)x,
                                  .mu = mo,
                                  .inv_var = inv_var,
                                  .log_const = log_const,
                                  .n = n,
                                  .k = k,
                                  .d = d,
                                  .parts = parts,
                                  .thr_ll = thr_ll,
                                  .thr_nk = thr_nk,
                                  .thr_s1 = thr_s1,
                                  .thr_s2 = thr_s2,
                                  .thr_lp = thr_lp};
            if (parts == 1u) {
                cl_gmm_f64_worker(&job, 0u);
            } else {
                bm_sme_pool_run(cl_gmm_f64_worker, &job, parts);
            }
            last_ll = 0.0;
            memset(nk, 0, (size_t)k * sizeof(double));
            memset(s1, 0, kd * sizeof(double));
            memset(s2, 0, kd * sizeof(double));
            for (uint32_t t = 0u; t < parts; t++) {
                last_ll += thr_ll[t];
                for (uint32_t c = 0u; c < k; c++) {
                    nk[c] += thr_nk[(size_t)t * k + c];
                }
                for (size_t q = 0u; q < kd; q++) {
                    s1[q] += thr_s1[(size_t)t * kd + q];
                    s2[q] += thr_s2[(size_t)t * kd + q];
                }
            }
            double w_sum = 0.0;
            for (uint32_t c = 0u; c < k; c++) {
                const double nkc = nk[c];
                const double wc = nkc > 1e-12 ? (nkc / (double)n) : 1e-12;
                wo[c] = wc;
                w_sum += wc;
                double *mc = mo + (size_t)c * d;
                double *vc = vo + (size_t)c * d;
                const double *s1c = s1 + (size_t)c * d;
                const double *s2c = s2 + (size_t)c * d;
                if (nkc > 1e-12) {
                    const double inv_nk = 1.0 / nkc;
                    for (uint32_t q = 0u; q < d; q++) {
                        const double old_mu = mc[q];
                        const double new_mu = s1c[q] * inv_nk;
                        const double dm = new_mu - old_mu;
                        double new_var = s2c[q] * inv_nk - dm * dm;
                        if (new_var < reg_covar) {
                            new_var = reg_covar;
                        }
                        mc[q] = new_mu;
                        vc[q] = new_var;
                    }
                } else {
                    for (uint32_t q = 0u; q < d; q++) {
                        vc[q] = reg_covar;
                    }
                }
            }
            if (w_sum > 0.0) {
                for (uint32_t c = 0u; c < k; c++) {
                    wo[c] /= w_sum;
                }
            }
            iters_done = it + 1u;
            if (it > 0u) {
                ll_change = fabs(last_ll - prev_ll) / (double)n;
                if (!fixed_iters && ll_change <= tol) {
                    converged = 1;
                    break;
                }
            }
            prev_ll = last_ll;
        }
        free(inv_var);
        free(log_const);
        free(thr_ll);
        free(thr_nk);
        free(thr_s1);
        free(thr_s2);
        free(thr_lp);
    }

    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->iters = iters_done;
        info->log_likelihood = last_ll;
        info->ll_change = ll_change;
        info->converged = converged;
    }

    free(nk);
    free(s1);
    free(s2);
    free(mu_g);
    return st;
}

// ---------------------------------------------------------------------------
// Single-Pass Fused L2 Logistic Regression Gradient & L-BFGS Solver
// ---------------------------------------------------------------------------

static inline void cl_logreg_loss_resid(double z, double y, double *loss_i,
                                        double *resid_i)
{
    if (z >= 0.0) {
        const double e = exp(-z);
        *loss_i = fma(z, 1.0 - y, log1p(e));
        *resid_i = (1.0 / (1.0 + e)) - y;
    } else {
        const double e = exp(z);
        *loss_i = fma(-y, z, log1p(e));
        *resid_i = (e / (1.0 + e)) - y;
    }
}

typedef struct cl_lr_f32_job {
    const float *x;
    const float *y;
    const float *w;
    double b;
    uint32_t n_start;
    uint32_t n_count;
    uint32_t d;
    uint32_t parts;
    double *thr_loss;
    double *thr_gb;
    double *thr_gw;
} cl_lr_f32_job;

static void cl_lr_f32_worker(void *vctx, uint32_t tid)
{
    cl_lr_f32_job *j = (cl_lr_f32_job *)vctx;
    const uint32_t r0 =
        j->n_start + (uint32_t)(((uint64_t)j->n_count * tid) / j->parts);
    const uint32_t r1 =
        j->n_start + (uint32_t)(((uint64_t)j->n_count * (tid + 1u)) / j->parts);
    const uint32_t d = j->d;
    const float *w = j->w;
    double *gw = j->thr_gw + (size_t)tid * d;
    double loss_acc = 0.0;
    double gb_acc = 0.0;

    uint32_t r = r0;
    for (; r + 4u <= r1; r += 4u) {
        const float *x0 = j->x + (size_t)(r + 0u) * d;
        const float *x1 = j->x + (size_t)(r + 1u) * d;
        const float *x2 = j->x + (size_t)(r + 2u) * d;
        const float *x3 = j->x + (size_t)(r + 3u) * d;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        uint32_t q = 0u;
        for (; q + 4u <= d; q += 4u) {
            const float32x4_t wv = vld1q_f32(w + q);
            a0 = vfmaq_f32(a0, vld1q_f32(x0 + q), wv);
            a1 = vfmaq_f32(a1, vld1q_f32(x1 + q), wv);
            a2 = vfmaq_f32(a2, vld1q_f32(x2 + q), wv);
            a3 = vfmaq_f32(a3, vld1q_f32(x3 + q), wv);
        }
        double z0 = (double)vaddvq_f32(a0) + j->b;
        double z1 = (double)vaddvq_f32(a1) + j->b;
        double z2 = (double)vaddvq_f32(a2) + j->b;
        double z3 = (double)vaddvq_f32(a3) + j->b;
        for (; q < d; q++) {
            const double wq = (double)w[q];
            z0 = fma((double)x0[q], wq, z0);
            z1 = fma((double)x1[q], wq, z1);
            z2 = fma((double)x2[q], wq, z2);
            z3 = fma((double)x3[q], wq, z3);
        }
        double l0, l1, l2, l3, res0, res1, res2, res3;
        cl_logreg_loss_resid(z0, (double)j->y[r + 0u], &l0, &res0);
        cl_logreg_loss_resid(z1, (double)j->y[r + 1u], &l1, &res1);
        cl_logreg_loss_resid(z2, (double)j->y[r + 2u], &l2, &res2);
        cl_logreg_loss_resid(z3, (double)j->y[r + 3u], &l3, &res3);
        loss_acc += (l0 + l1) + (l2 + l3);
        gb_acc += (res0 + res1) + (res2 + res3);

        const float32x4_t vr0 = vdupq_n_f32((float)res0);
        const float32x4_t vr1 = vdupq_n_f32((float)res1);
        const float32x4_t vr2 = vdupq_n_f32((float)res2);
        const float32x4_t vr3 = vdupq_n_f32((float)res3);
        q = 0u;
        for (; q + 4u <= d; q += 4u) {
            float32x4_t acc = vmulq_f32(vld1q_f32(x0 + q), vr0);
            acc = vfmaq_f32(acc, vld1q_f32(x1 + q), vr1);
            acc = vfmaq_f32(acc, vld1q_f32(x2 + q), vr2);
            acc = vfmaq_f32(acc, vld1q_f32(x3 + q), vr3);
            vst1q_f64(gw + q,
                      vaddq_f64(vld1q_f64(gw + q),
                                vcvt_f64_f32(vget_low_f32(acc))));
            vst1q_f64(gw + q + 2u,
                      vaddq_f64(vld1q_f64(gw + q + 2u),
                                vcvt_f64_f32(vget_high_f32(acc))));
        }
        for (; q < d; q++) {
            gw[q] += res0 * (double)x0[q] + res1 * (double)x1[q] +
                     res2 * (double)x2[q] + res3 * (double)x3[q];
        }
    }
    for (; r < r1; r++) {
        const float *xr = j->x + (size_t)r * d;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        uint32_t q = 0u;
        for (; q + 4u <= d; q += 4u) {
            a0 = vfmaq_f32(a0, vld1q_f32(xr + q), vld1q_f32(w + q));
        }
        double z = (double)vaddvq_f32(a0) + j->b;
        for (; q < d; q++) {
            z = fma((double)xr[q], (double)w[q], z);
        }
        double li, ri;
        cl_logreg_loss_resid(z, (double)j->y[r], &li, &ri);
        loss_acc += li;
        gb_acc += ri;
        const float64x2_t vr = vdupq_n_f64(ri);
        q = 0u;
        for (; q + 4u <= d; q += 4u) {
            float32x4_t xv = vld1q_f32(xr + q);
            vst1q_f64(gw + q, vfmaq_f64(vld1q_f64(gw + q), vr,
                                        vcvt_f64_f32(vget_low_f32(xv))));
            vst1q_f64(gw + q + 2u,
                      vfmaq_f64(vld1q_f64(gw + q + 2u), vr,
                                vcvt_f64_f32(vget_high_f32(xv))));
        }
        for (; q < d; q++) {
            gw[q] = fma(ri, (double)xr[q], gw[q]);
        }
    }
    j->thr_loss[tid] = loss_acc;
    j->thr_gb[tid] = gb_acc;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cluster_logreg_slice_f32(uint32_t n_start, uint32_t n_count, uint32_t d,
                                const float *x, const float *y, const float *w,
                                double b, double *loss_sum_out,
                                double *gb_sum_out, double *gw_sum_out,
                                uint32_t threads)
{
    if (n_count == 0u) {
        *loss_sum_out = 0.0;
        *gb_sum_out = 0.0;
        memset(gw_sum_out, 0, (size_t)d * sizeof(double));
        return BM_OK;
    }
    uint32_t parts = (threads == 1u || (size_t)n_count * d < 32768u)
                         ? 1u
                         : cl_neon_threads(threads);
    if (parts > n_count) {
        parts = n_count;
    }
    const size_t gw_bytes =
        cl_align_up((size_t)parts * d * sizeof(double), 128u);
    const size_t meta_bytes =
        cl_align_up((size_t)parts * 2u * sizeof(double), 128u);
    size_t scratch_bytes = 0u;
    uint8_t *scratch =
        (uint8_t *)cl_scratch_acquire(gw_bytes + meta_bytes, &scratch_bytes);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }
    double *thr_gw = (double *)scratch;
    double *thr_loss = (double *)(scratch + gw_bytes);
    double *thr_gb = thr_loss + parts;
    memset(thr_gw, 0, (size_t)parts * d * sizeof(double));

    cl_lr_f32_job job = {.x = x,
                         .y = y,
                         .w = w,
                         .b = b,
                         .n_start = n_start,
                         .n_count = n_count,
                         .d = d,
                         .parts = parts,
                         .thr_loss = thr_loss,
                         .thr_gb = thr_gb,
                         .thr_gw = thr_gw};
    if (parts == 1u) {
        cl_lr_f32_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cl_lr_f32_worker, &job, parts);
    }

    double tot_loss = 0.0, tot_gb = 0.0;
    memset(gw_sum_out, 0, (size_t)d * sizeof(double));
    for (uint32_t t = 0u; t < parts; t++) {
        tot_loss += thr_loss[t];
        tot_gb += thr_gb[t];
        const double *tg = thr_gw + (size_t)t * d;
        for (uint32_t q = 0u; q < d; q++) {
            gw_sum_out[q] += tg[q];
        }
    }
    *loss_sum_out = tot_loss;
    *gb_sum_out = tot_gb;
    cl_scratch_release(scratch, scratch_bytes);
    return BM_OK;
}

typedef struct cl_lr_f64_job {
    const double *x;
    const double *y;
    const double *w;
    double b;
    uint32_t n;
    uint32_t d;
    uint32_t parts;
    double *thr_loss;
    double *thr_gb;
    double *thr_gw;
} cl_lr_f64_job;

static void cl_lr_f64_worker(void *vctx, uint32_t tid)
{
    cl_lr_f64_job *j = (cl_lr_f64_job *)vctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->n * tid) / j->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->n * (tid + 1u)) / j->parts);
    const uint32_t d = j->d;
    const double *w = j->w;
    double *gw = j->thr_gw + (size_t)tid * d;
    double loss_acc = 0.0;
    double gb_acc = 0.0;

    for (uint32_t r = r0; r < r1; r++) {
        const double *xr = j->x + (size_t)r * d;
        float64x2_t a0 = vdupq_n_f64(0.0);
        float64x2_t a1 = vdupq_n_f64(0.0);
        uint32_t q = 0u;
        for (; q + 4u <= d; q += 4u) {
            a0 = vfmaq_f64(a0, vld1q_f64(xr + q), vld1q_f64(w + q));
            a1 = vfmaq_f64(a1, vld1q_f64(xr + q + 2u), vld1q_f64(w + q + 2u));
        }
        for (; q + 2u <= d; q += 2u) {
            a0 = vfmaq_f64(a0, vld1q_f64(xr + q), vld1q_f64(w + q));
        }
        double z = vaddvq_f64(vaddq_f64(a0, a1)) + j->b;
        for (; q < d; q++) {
            z = fma(xr[q], w[q], z);
        }
        double li, ri;
        cl_logreg_loss_resid(z, j->y[r], &li, &ri);
        loss_acc += li;
        gb_acc += ri;
        const float64x2_t vr = vdupq_n_f64(ri);
        q = 0u;
        for (; q + 4u <= d; q += 4u) {
            vst1q_f64(gw + q, vfmaq_f64(vld1q_f64(gw + q), vr,
                                        vld1q_f64(xr + q)));
            vst1q_f64(gw + q + 2u, vfmaq_f64(vld1q_f64(gw + q + 2u), vr,
                                             vld1q_f64(xr + q + 2u)));
        }
        for (; q + 2u <= d; q += 2u) {
            vst1q_f64(gw + q, vfmaq_f64(vld1q_f64(gw + q), vr,
                                        vld1q_f64(xr + q)));
        }
        for (; q < d; q++) {
            gw[q] = fma(ri, xr[q], gw[q]);
        }
    }
    j->thr_loss[tid] = loss_acc;
    j->thr_gb[tid] = gb_acc;
}

bm_status bm_cpu_cluster_logreg_grad(uint32_t n, uint32_t d, const void *x,
                                     const void *y, const void *w, double b,
                                     void *grad_w_out, double *grad_b_out,
                                     double *loss_out,
                                     const bm_cluster_logreg_params *params,
                                     bm_cluster_logreg_info *info)
{
    bm_status st = bm_cluster_logreg_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || d == 0u || x == NULL || y == NULL || w == NULL ||
        grad_w_out == NULL || !isfinite(b)) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const double lambda = params != NULL ? params->lambda : 0.0;
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const int no_intercept =
        params != NULL &&
        ((params->flags & BM_CLUSTER_LOGREG_NO_INTERCEPT) != 0u);
    const double b_eff = no_intercept ? 0.0 : b;
    const size_t eb = cl_dtype_bytes(dt);

    size_t x_bytes = 0u, y_bytes = 0u, w_bytes = 0u;
    if (cl_mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        cl_mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        cl_mul_sz_ovf((size_t)n, eb, &y_bytes) ||
        cl_mul_sz_ovf((size_t)d, eb, &w_bytes)) {
        return BM_ERR_RANGE;
    }
    if (cl_ranges_overlap(grad_w_out, w_bytes, x, x_bytes) ||
        cl_ranges_overlap(grad_w_out, w_bytes, y, y_bytes) ||
        cl_ranges_overlap(grad_w_out, w_bytes, w, w_bytes)) {
        return BM_ERR_ARG;
    }

    double *gw_sum = (double *)malloc((size_t)d * sizeof(double));
    if (gw_sum == NULL) {
        return BM_ERR_MEMORY;
    }
    double loss_sum = 0.0, gb_sum = 0.0;

    if (dt == BM_CLUSTER_F32) {
        st = bm_cpu_cluster_logreg_slice_f32(
            0u, n, d, (const float *)x, (const float *)y, (const float *)w,
            b_eff, &loss_sum, &gb_sum, gw_sum, threads);
    } else {
        uint32_t parts = (threads == 1u || (size_t)n * d < 16384u)
                             ? 1u
                             : cl_neon_threads(threads);
        if (parts > n) {
            parts = n;
        }
        const size_t gw_bytes =
            cl_align_up((size_t)parts * d * sizeof(double), 128u);
        const size_t meta_bytes =
            cl_align_up((size_t)parts * 2u * sizeof(double), 128u);
        size_t scratch_bytes = 0u;
        uint8_t *scratch = (uint8_t *)cl_scratch_acquire(gw_bytes + meta_bytes,
                                                         &scratch_bytes);
        if (scratch == NULL) {
            free(gw_sum);
            return BM_ERR_MEMORY;
        }
        double *thr_gw = (double *)scratch;
        double *thr_loss = (double *)(scratch + gw_bytes);
        double *thr_gb = thr_loss + parts;
        memset(thr_gw, 0, (size_t)parts * d * sizeof(double));
        cl_lr_f64_job job = {.x = (const double *)x,
                             .y = (const double *)y,
                             .w = (const double *)w,
                             .b = b_eff,
                             .n = n,
                             .d = d,
                             .parts = parts,
                             .thr_loss = thr_loss,
                             .thr_gb = thr_gb,
                             .thr_gw = thr_gw};
        if (parts == 1u) {
            cl_lr_f64_worker(&job, 0u);
        } else {
            bm_sme_pool_run(cl_lr_f64_worker, &job, parts);
        }
        memset(gw_sum, 0, (size_t)d * sizeof(double));
        for (uint32_t t = 0u; t < parts; t++) {
            loss_sum += thr_loss[t];
            gb_sum += thr_gb[t];
            const double *tg = thr_gw + (size_t)t * d;
            for (uint32_t q = 0u; q < d; q++) {
                gw_sum[q] += tg[q];
            }
        }
        cl_scratch_release(scratch, scratch_bytes);
    }

    if (st != BM_OK) {
        free(gw_sum);
        return st;
    }

    const double inv_n = 1.0 / (double)n;
    double w_norm2 = 0.0;
    double g_inf = 0.0;
    if (dt == BM_CLUSTER_F32) {
        const float *wf = (const float *)w;
        float *gwf = (float *)grad_w_out;
        for (uint32_t q = 0u; q < d; q++) {
            const double wq = (double)wf[q];
            w_norm2 = fma(wq, wq, w_norm2);
            const double gq = fma(lambda, wq, gw_sum[q] * inv_n);
            gwf[q] = (float)gq;
            if (fabs(gq) > g_inf) {
                g_inf = fabs(gq);
            }
        }
    } else {
        const double *wd = (const double *)w;
        double *gwd = (double *)grad_w_out;
        for (uint32_t q = 0u; q < d; q++) {
            const double wq = wd[q];
            w_norm2 = fma(wq, wq, w_norm2);
            const double gq = fma(lambda, wq, gw_sum[q] * inv_n);
            gwd[q] = gq;
            if (fabs(gq) > g_inf) {
                g_inf = fabs(gq);
            }
        }
    }

    const double loss = loss_sum * inv_n + 0.5 * lambda * w_norm2;
    const double gb = no_intercept ? 0.0 : (gb_sum * inv_n);
    if (fabs(gb) > g_inf) {
        g_inf = fabs(gb);
    }
    if (grad_b_out != NULL) {
        *grad_b_out = gb;
    }
    if (loss_out != NULL) {
        *loss_out = loss;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->iters = 1u;
        info->evals = 1u;
        info->loss = loss;
        info->grad_b = gb;
        info->grad_norm_inf = g_inf;
        info->converged = 1;
    }

    free(gw_sum);
    return BM_OK;
}

// L-BFGS two-loop recursion solver on CPU (FP32 and FP64).
bm_status bm_cpu_cluster_logreg_fit(uint32_t n, uint32_t d, const void *x,
                                    const void *y, const void *w_init,
                                    double b_init, void *w_out, double *b_out,
                                    const bm_cluster_logreg_params *params,
                                    bm_cluster_logreg_info *info)
{
    bm_status st = bm_cluster_logreg_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || d == 0u || x == NULL || y == NULL || w_out == NULL ||
        !isfinite(b_init)) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const double tol =
        (params != NULL && params->tol > 0.0) ? params->tol : 1e-5;
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 100u;
    const uint32_t m_hist = (params != NULL && params->lbfgs_m > 0u)
                                ? params->lbfgs_m
                                : BM_CLUSTER_LOGREG_DEFAULT_LBFGS_M;
    const int no_intercept =
        params != NULL &&
        ((params->flags & BM_CLUSTER_LOGREG_NO_INTERCEPT) != 0u);
    const int fixed_iters =
        params != NULL &&
        ((params->flags & BM_CLUSTER_LOGREG_FIXED_ITERS) != 0u);
    if (!no_intercept && b_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t eb = cl_dtype_bytes(dt);
    size_t x_bytes = 0u, y_bytes = 0u, w_bytes = 0u;
    if (cl_mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        cl_mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        cl_mul_sz_ovf((size_t)n, eb, &y_bytes) ||
        cl_mul_sz_ovf((size_t)d, eb, &w_bytes)) {
        return BM_ERR_RANGE;
    }
    if (cl_ranges_overlap(w_out, w_bytes, x, x_bytes) ||
        cl_ranges_overlap(w_out, w_bytes, y, y_bytes) ||
        (w_init != NULL && w_init != w_out &&
         cl_ranges_overlap(w_out, w_bytes, w_init, w_bytes))) {
        return BM_ERR_ARG;
    }

    const size_t p_dim = (size_t)d + (no_intercept ? 0u : 1u);
    double *cur_p = (double *)calloc(p_dim, sizeof(double));
    double *cur_g = (double *)calloc(p_dim, sizeof(double));
    double *try_p = (double *)calloc(p_dim, sizeof(double));
    double *try_g = (double *)calloc(p_dim, sizeof(double));
    double *dir = (double *)calloc(p_dim, sizeof(double));
    double *q_vec = (double *)calloc(p_dim, sizeof(double));
    double *s_hist = (double *)calloc((size_t)m_hist * p_dim, sizeof(double));
    double *y_hist = (double *)calloc((size_t)m_hist * p_dim, sizeof(double));
    double *rho_h = (double *)calloc(m_hist, sizeof(double));
    double *alpha_h = (double *)calloc(m_hist, sizeof(double));
    float *wf_tmp =
        (dt == BM_CLUSTER_F32) ? (float *)malloc((size_t)d * sizeof(float))
                               : NULL;
    float *gf_tmp =
        (dt == BM_CLUSTER_F32) ? (float *)malloc((size_t)d * sizeof(float))
                               : NULL;

    if (!cur_p || !cur_g || !try_p || !try_g || !dir || !q_vec || !s_hist ||
        !y_hist || !rho_h || !alpha_h ||
        (dt == BM_CLUSTER_F32 && (!wf_tmp || !gf_tmp))) {
        free(cur_p);
        free(cur_g);
        free(try_p);
        free(try_g);
        free(dir);
        free(q_vec);
        free(s_hist);
        free(y_hist);
        free(rho_h);
        free(alpha_h);
        free(wf_tmp);
        free(gf_tmp);
        return BM_ERR_MEMORY;
    }

    if (w_init != NULL) {
        if (dt == BM_CLUSTER_F32) {
            const float *wi = (const float *)w_init;
            for (uint32_t q = 0u; q < d; q++) {
                cur_p[q] = (double)wi[q];
            }
        } else {
            memcpy(cur_p, w_init, (size_t)d * sizeof(double));
        }
    }
    if (!no_intercept) {
        cur_p[d] = b_init;
    }

    double cur_loss = 0.0;
    double cur_gb = 0.0;
    uint32_t evals = 0u;

    // Initial evaluation.
    if (dt == BM_CLUSTER_F32) {
        for (uint32_t q = 0u; q < d; q++) {
            wf_tmp[q] = (float)cur_p[q];
        }
        st = bm_cpu_cluster_logreg_grad(n, d, x, y, wf_tmp,
                                        no_intercept ? 0.0 : cur_p[d], gf_tmp,
                                        &cur_gb, &cur_loss, params, NULL);
        if (st == BM_OK) {
            for (uint32_t q = 0u; q < d; q++) {
                cur_g[q] = (double)gf_tmp[q];
            }
        }
    } else {
        st = bm_cpu_cluster_logreg_grad(n, d, x, y, cur_p,
                                        no_intercept ? 0.0 : cur_p[d], cur_g,
                                        &cur_gb, &cur_loss, params, NULL);
    }
    if (!no_intercept) {
        cur_g[d] = cur_gb;
    }
    evals++;

    uint32_t h_cnt = 0u;
    uint32_t h_head = 0u;
    uint32_t iters_done = 0u;
    int converged = 0;
    double g_inf = 0.0;

    for (size_t q = 0u; q < p_dim; q++) {
        if (fabs(cur_g[q]) > g_inf) {
            g_inf = fabs(cur_g[q]);
        }
    }

    if (st == BM_OK && !fixed_iters && g_inf <= tol) {
        converged = 1;
    }

    for (uint32_t it = 0u; st == BM_OK && !converged && it < max_iters; it++) {
        // Two-loop L-BFGS search direction.
        memcpy(q_vec, cur_g, p_dim * sizeof(double));
        for (uint32_t j = 0u; j < h_cnt; j++) {
            const uint32_t slot =
                (h_head + m_hist - 1u - j) % m_hist;
            const double *sk = s_hist + (size_t)slot * p_dim;
            const double *yk = y_hist + (size_t)slot * p_dim;
            double dot_sq = 0.0;
            for (size_t q = 0u; q < p_dim; q++) {
                dot_sq = fma(sk[q], q_vec[q], dot_sq);
            }
            const double a = rho_h[slot] * dot_sq;
            alpha_h[j] = a;
            for (size_t q = 0u; q < p_dim; q++) {
                q_vec[q] = fma(-a, yk[q], q_vec[q]);
            }
        }

        double gamma = 1.0;
        if (h_cnt > 0u) {
            const uint32_t last = (h_head + m_hist - 1u) % m_hist;
            const double *sk = s_hist + (size_t)last * p_dim;
            const double *yk = y_hist + (size_t)last * p_dim;
            double sy = 0.0, yy = 0.0;
            for (size_t q = 0u; q < p_dim; q++) {
                sy = fma(sk[q], yk[q], sy);
                yy = fma(yk[q], yk[q], yy);
            }
            if (yy > 1e-30 && sy > 0.0) {
                gamma = sy / yy;
            }
        }
        for (size_t q = 0u; q < p_dim; q++) {
            dir[q] = gamma * q_vec[q];
        }
        for (uint32_t j = h_cnt; j > 0u; j--) {
            const uint32_t idx = j - 1u;
            const uint32_t slot =
                (h_head + m_hist - 1u - idx) % m_hist;
            const double *sk = s_hist + (size_t)slot * p_dim;
            const double *yk = y_hist + (size_t)slot * p_dim;
            double dot_yr = 0.0;
            for (size_t q = 0u; q < p_dim; q++) {
                dot_yr = fma(yk[q], dir[q], dot_yr);
            }
            const double beta = rho_h[slot] * dot_yr;
            const double scale = alpha_h[idx] - beta;
            for (size_t q = 0u; q < p_dim; q++) {
                dir[q] = fma(scale, sk[q], dir[q]);
            }
        }
        double dg = 0.0;
        for (size_t q = 0u; q < p_dim; q++) {
            dir[q] = -dir[q];
            dg = fma(dir[q], cur_g[q], dg);
        }
        if (!(dg < 0.0)) {
            h_cnt = 0u;
            dg = 0.0;
            for (size_t q = 0u; q < p_dim; q++) {
                dir[q] = -cur_g[q];
                dg = fma(dir[q], cur_g[q], dg);
            }
        }

        // Armijo backtracking line search.
        double step = 1.0;
        if (h_cnt == 0u && g_inf > 1.0) {
            step = 1.0 / g_inf;
        }
        double try_loss = cur_loss;
        double try_gb = cur_gb;
        int accepted = 0;
        for (int ls = 0; ls < 24; ls++) {
            for (size_t q = 0u; q < p_dim; q++) {
                try_p[q] = cur_p[q] + step * dir[q];
            }
            if (dt == BM_CLUSTER_F32) {
                for (uint32_t q = 0u; q < d; q++) {
                    wf_tmp[q] = (float)try_p[q];
                }
                st = bm_cpu_cluster_logreg_grad(
                    n, d, x, y, wf_tmp, no_intercept ? 0.0 : try_p[d], gf_tmp,
                    &try_gb, &try_loss, params, NULL);
                if (st == BM_OK) {
                    for (uint32_t q = 0u; q < d; q++) {
                        try_g[q] = (double)gf_tmp[q];
                    }
                }
            } else {
                st = bm_cpu_cluster_logreg_grad(
                    n, d, x, y, try_p, no_intercept ? 0.0 : try_p[d], try_g,
                    &try_gb, &try_loss, params, NULL);
            }
            if (st != BM_OK) {
                break;
            }
            if (!no_intercept) {
                try_g[d] = try_gb;
            }
            evals++;
            if (isfinite(try_loss) &&
                try_loss <= cur_loss + 1e-4 * step * dg) {
                accepted = 1;
                break;
            }
            step *= 0.5;
        }
        if (st != BM_OK) {
            break;
        }
        iters_done = it + 1u;
        if (!accepted) {
            break;
        }

        // Record curvature pair (s_k, y_k) if positive curvature holds.
        double sy = 0.0;
        double *sk = s_hist + (size_t)h_head * p_dim;
        double *yk = y_hist + (size_t)h_head * p_dim;
        for (size_t q = 0u; q < p_dim; q++) {
            sk[q] = try_p[q] - cur_p[q];
            yk[q] = try_g[q] - cur_g[q];
            sy = fma(sk[q], yk[q], sy);
        }
        if (sy > 1e-18) {
            rho_h[h_head] = 1.0 / sy;
            h_head = (h_head + 1u) % m_hist;
            if (h_cnt < m_hist) {
                h_cnt++;
            }
        }

        memcpy(cur_p, try_p, p_dim * sizeof(double));
        memcpy(cur_g, try_g, p_dim * sizeof(double));
        cur_loss = try_loss;
        cur_gb = try_gb;

        g_inf = 0.0;
        for (size_t q = 0u; q < p_dim; q++) {
            if (fabs(cur_g[q]) > g_inf) {
                g_inf = fabs(cur_g[q]);
            }
        }
        if (!fixed_iters && g_inf <= tol) {
            converged = 1;
            break;
        }
    }

    if (st == BM_OK) {
        if (dt == BM_CLUSTER_F32) {
            float *wo = (float *)w_out;
            for (uint32_t q = 0u; q < d; q++) {
                wo[q] = (float)cur_p[q];
            }
        } else {
            memcpy(w_out, cur_p, (size_t)d * sizeof(double));
        }
        if (b_out != NULL) {
            *b_out = no_intercept ? 0.0 : cur_p[d];
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->iters = iters_done;
            info->evals = evals;
            info->loss = cur_loss;
            info->grad_b = cur_gb;
            info->grad_norm_inf = g_inf;
            info->converged = converged;
        }
    }

    free(cur_p);
    free(cur_g);
    free(try_p);
    free(try_g);
    free(dir);
    free(q_vec);
    free(s_hist);
    free(y_hist);
    free(rho_h);
    free(alpha_h);
    free(wf_tmp);
    free(gf_tmp);
    return st;
}

__attribute__((visibility("hidden"))) void
bm_cpu_cluster_kmpp_d2_slice_f32(uint32_t n_start, uint32_t n_count, uint32_t d,
                                 const float *x, const float *center,
                                 float *min_d2, int is_first, double *sum_out,
                                 uint32_t threads)
{
    if (n_count == 0u) {
        *sum_out = 0.0;
        return;
    }
    const uint32_t parts = (threads == 1u || (size_t)n_count * d < 32768u)
                               ? 1u
                               : cl_neon_threads(threads);
    const uint32_t use_p = parts > n_count ? n_count : parts;
    // Simple static split across P-cores using double local sums.
    double tot = 0.0;
    if (use_p <= 1u) {
        for (uint32_t i = 0u; i < n_count; i++) {
            const uint32_t gi = n_start + i;
            const float dist =
                cl_neon_l2_direct_f32(x + (size_t)gi * d, center, d);
            const float md =
                is_first ? dist : (dist < min_d2[gi] ? dist : min_d2[gi]);
            min_d2[gi] = md;
            tot += (double)md;
        }
        *sum_out = tot;
        return;
    }
    // Reuse cl_kmpp_upd_job style on float slice via small worker.
    double *tmp = (double *)malloc((size_t)n_count * sizeof(double));
    if (tmp == NULL) {
        for (uint32_t i = 0u; i < n_count; i++) {
            const uint32_t gi = n_start + i;
            const float dist =
                cl_neon_l2_direct_f32(x + (size_t)gi * d, center, d);
            const float md =
                is_first ? dist : (dist < min_d2[gi] ? dist : min_d2[gi]);
            min_d2[gi] = md;
            tot += (double)md;
        }
        *sum_out = tot;
        return;
    }
    if (!is_first) {
        for (uint32_t i = 0u; i < n_count; i++) {
            tmp[i] = (double)min_d2[n_start + i];
        }
    }
    double thr_sum[BM_CLUSTER_MAX_THREADS];
    cl_kmpp_upd_job uj = {.x = x + (size_t)n_start * d,
                          .center = center,
                          .min_d2 = tmp,
                          .n = n_count,
                          .d = d,
                          .parts = use_p,
                          .is_first = is_first,
                          .dt = BM_CLUSTER_F32,
                          .thr_sum = thr_sum};
    bm_sme_pool_run(cl_kmpp_upd_worker, &uj, use_p);
    for (uint32_t i = 0u; i < n_count; i++) {
        min_d2[n_start + i] = (float)tmp[i];
    }
    for (uint32_t t = 0u; t < use_p; t++) {
        tot += thr_sum[t];
    }
    free(tmp);
    *sum_out = tot;
}
