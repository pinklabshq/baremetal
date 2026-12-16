// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/seq.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON sequence dynamic programming and structured
// prediction engine (zero SVE instructions, zero Apple compute frameworks):
//   - Log-domain CTC loss & fused gradient with 4-wide NEON softmax and trellis
//   - Anti-diagonal wavefront Soft-DTW (gamma > 0) & hard DTW (gamma == 0)
//   - Linear-chain CRF forward-backward (underflow-guarded rescaled NEON FMA)
//     and exact Viterbi decoding with deterministic lowest-state tie-breaking
//   - Batched CTC prefix beam search with NEON top-M pruning and trie merging

#define SEQ_MAX_BYTES ((size_t)4u << 30)
#define SEQ_SCRATCH_SLOTS 4u
#define SEQ_SCRATCH_TOTAL_CAP (32u * 1024u * 1024u)

// ---------------------------------------------------------------------------
// Core Count, Overflow Helpers, & Bounded <= 32 MiB CPU Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_seq_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_seq_pcores = 1u;

static void detect_seq_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_SEQ_MAX_THREADS) {
        cores = BM_SEQ_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_seq_pcores = cores;
}

static uint32_t seq_pcores(void)
{
    pthread_once(&g_seq_pcores_once, detect_seq_pcores);
    return g_seq_pcores;
}

static uint32_t seq_resolve_threads(uint32_t requested, uint64_t work_items)
{
    uint32_t n = requested == 0u ? seq_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) {
        n = BM_SME_MAX_THREADS;
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

static inline size_t align128(size_t v)
{
    return (v + 127u) & ~(size_t)127u;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int check_bytes(size_t elems, size_t elem_sz, size_t *bytes_out)
{
    size_t b = 0u;
    if (mul_sz_ovf(elems, elem_sz, &b) || b > SEQ_MAX_BYTES) {
        return 0;
    }
    if (bytes_out != NULL) {
        *bytes_out = b;
    }
    return 1;
}

static inline int ptrs_overlap(const void *a, size_t alen, const void *b,
                               size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    return ua < ub + blen && ub < ua + alen;
}

typedef struct seq_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} seq_scratch_slot;

static pthread_mutex_t g_seq_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static seq_scratch_slot g_seq_scratch[SEQ_SCRATCH_SLOTS];
static size_t g_seq_scratch_total = 0u;

static void *seq_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 128u;
    }
    bytes = align128(bytes);
    *slot_out = -1;
    if (bytes <= SEQ_SCRATCH_TOTAL_CAP) {
        pthread_mutex_lock(&g_seq_scratch_lock);
        int best = -1;
        for (uint32_t i = 0u; i < SEQ_SCRATCH_SLOTS; i++) {
            if (!g_seq_scratch[i].in_use && g_seq_scratch[i].ptr != NULL &&
                g_seq_scratch[i].cap >= bytes) {
                if (best < 0 || g_seq_scratch[i].cap < g_seq_scratch[best].cap) {
                    best = (int)i;
                }
            }
        }
        if (best >= 0) {
            g_seq_scratch[best].in_use = 1;
            *slot_out = best;
            void *p = g_seq_scratch[best].ptr;
            pthread_mutex_unlock(&g_seq_scratch_lock);
            return p;
        }
        int target = -1;
        for (uint32_t i = 0u; i < SEQ_SCRATCH_SLOTS; i++) {
            if (!g_seq_scratch[i].in_use) {
                target = (int)i;
                break;
            }
        }
        if (target >= 0) {
            size_t want = bytes < 262144u ? 262144u : bytes;
            if (want > SEQ_SCRATCH_TOTAL_CAP) {
                want = bytes;
            }
            if (g_seq_scratch[target].ptr != NULL) {
                g_seq_scratch_total -= g_seq_scratch[target].cap;
                free(g_seq_scratch[target].ptr);
                g_seq_scratch[target].ptr = NULL;
                g_seq_scratch[target].cap = 0u;
            }
            for (uint32_t i = 0u;
                 i < SEQ_SCRATCH_SLOTS &&
                 g_seq_scratch_total + want > SEQ_SCRATCH_TOTAL_CAP;
                 i++) {
                if ((int)i != target && !g_seq_scratch[i].in_use &&
                    g_seq_scratch[i].ptr != NULL) {
                    g_seq_scratch_total -= g_seq_scratch[i].cap;
                    free(g_seq_scratch[i].ptr);
                    g_seq_scratch[i].ptr = NULL;
                    g_seq_scratch[i].cap = 0u;
                }
            }
            if (g_seq_scratch_total + want <= SEQ_SCRATCH_TOTAL_CAP) {
                void *p = NULL;
                if (posix_memalign(&p, 128u, want) == 0 && p != NULL) {
                    g_seq_scratch[target].ptr = p;
                    g_seq_scratch[target].cap = want;
                    g_seq_scratch[target].in_use = 1;
                    g_seq_scratch_total += want;
                    *slot_out = target;
                    pthread_mutex_unlock(&g_seq_scratch_lock);
                    return p;
                }
            }
        }
        pthread_mutex_unlock(&g_seq_scratch_lock);
    }
    void *p = NULL;
    if (posix_memalign(&p, 128u, bytes) != 0) {
        return NULL;
    }
    return p;
}

static void seq_scratch_return(void *ptr, int slot)
{
    if (ptr == NULL) {
        return;
    }
    if (slot >= 0 && (uint32_t)slot < SEQ_SCRATCH_SLOTS) {
        pthread_mutex_lock(&g_seq_scratch_lock);
        g_seq_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_seq_scratch_lock);
        return;
    }
    free(ptr);
}

__attribute__((destructor)) static void seq_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_seq_scratch_lock);
    for (uint32_t i = 0u; i < SEQ_SCRATCH_SLOTS; i++) {
        free(g_seq_scratch[i].ptr);
        g_seq_scratch[i].ptr = NULL;
        g_seq_scratch[i].cap = 0u;
        g_seq_scratch[i].in_use = 0;
    }
    g_seq_scratch_total = 0u;
    pthread_mutex_unlock(&g_seq_scratch_lock);
}

// ---------------------------------------------------------------------------
// Fast Pure-C11 ARM64 NEON Transcendentals (< 1 ULP, Zero UB)
// ---------------------------------------------------------------------------

static inline float32x4_t neon_exp_f32x4(float32x4_t x)
{
    const float32x4_t hi = vdupq_n_f32(88.3762626647949f);
    const float32x4_t lo = vdupq_n_f32(-87.3365447505531f);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.4286067653301870e-6f);

    uint32x4_t is_nan = vmvnq_u32(vceqq_f32(x, x));
    uint32x4_t under = vcleq_f32(x, lo);
    uint32x4_t over = vcgeq_f32(x, hi);

    float32x4_t xc = vmaxq_f32(vminq_f32(x, hi), lo);
    float32x4_t n = vrndnq_f32(vmulq_f32(xc, inv_ln2));
    float32x4_t r = vfmsq_f32(vfmsq_f32(xc, n, ln2_hi), n, ln2_lo);

    float32x4_t p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), r,
                              vdupq_n_f32(1.0f / 720.0f));
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);

    int32x4_t ni = vcvtq_s32_f32(n);
    int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(exp_bits));

    res = vbslq_f32(under, vdupq_n_f32(0.0f), res);
    res = vbslq_f32(over, vdupq_n_f32(INFINITY), res);
    res = vbslq_f32(is_nan, x, res);
    return res;
}

static inline float32x4_t neon_log_pos_f32x4(float32x4_t x)
{
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.4286067653301870e-6f);

    uint32x4_t u = vreinterpretq_u32_f32(x);
    int32x4_t e =
        vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(u, 23)), vdupq_n_s32(127));
    uint32x4_t mb =
        vorrq_u32(vandq_u32(u, vdupq_n_u32(0x007FFFFFu)), vdupq_n_u32(0x3F800000u));
    float32x4_t m = vreinterpretq_f32_u32(mb);

    uint32x4_t gt = vcgtq_f32(m, vdupq_n_f32(1.4142135623730951f));
    m = vbslq_f32(gt, vmulq_f32(m, vdupq_n_f32(0.5f)), m);
    e = vbslq_s32(gt, vaddq_s32(e, vdupq_n_s32(1)), e);

    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t t = vdivq_f32(vsubq_f32(m, one), vaddq_f32(m, one));
    float32x4_t t2 = vmulq_f32(t, t);

    float32x4_t p = vfmaq_f32(vdupq_n_f32(1.0f / 7.0f), t2,
                              vdupq_n_f32(1.0f / 9.0f));
    p = vfmaq_f32(vdupq_n_f32(1.0f / 5.0f), t2, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 3.0f), t2, p);
    p = vfmaq_f32(one, t2, p);

    float32x4_t log_m = vmulq_f32(vmulq_f32(vdupq_n_f32(2.0f), t), p);
    float32x4_t ef = vcvtq_f32_s32(e);
    return vfmaq_f32(vfmaq_f32(log_m, ef, ln2_lo), ef, ln2_hi);
}

static inline float32x4_t neon_logaddexp3_f32x4(float32x4_t a, float32x4_t b,
                                                float32x4_t c)
{
    float32x4_t m = vmaxq_f32(vmaxq_f32(a, b), c);
    uint32x4_t is_ninf = vcleq_f32(m, vdupq_n_f32(-1e30f));
    float32x4_t m_safe = vbslq_f32(is_ninf, vdupq_n_f32(0.0f), m);

    float32x4_t sa = neon_exp_f32x4(vsubq_f32(a, m_safe));
    float32x4_t sb = neon_exp_f32x4(vsubq_f32(b, m_safe));
    float32x4_t sc = neon_exp_f32x4(vsubq_f32(c, m_safe));
    float32x4_t sum = vaddq_f32(vaddq_f32(sa, sb), sc);
    sum = vmaxq_f32(sum, vdupq_n_f32(1.0f));
    float32x4_t res = vaddq_f32(m_safe, neon_log_pos_f32x4(sum));
    return vbslq_f32(is_ninf, vdupq_n_f32(-INFINITY), res);
}

static inline float32x4_t neon_min_gamma3_f32x4(float32x4_t a, float32x4_t b,
                                                float32x4_t c,
                                                float32x4_t gamma,
                                                float32x4_t inv_gamma)
{
    float32x4_t m = vminq_f32(vminq_f32(a, b), c);
    uint32x4_t is_pinf = vcgeq_f32(m, vdupq_n_f32(1e30f));
    float32x4_t m_safe = vbslq_f32(is_pinf, vdupq_n_f32(0.0f), m);

    float32x4_t sa = neon_exp_f32x4(vmulq_f32(vsubq_f32(m_safe, a), inv_gamma));
    float32x4_t sb = neon_exp_f32x4(vmulq_f32(vsubq_f32(m_safe, b), inv_gamma));
    float32x4_t sc = neon_exp_f32x4(vmulq_f32(vsubq_f32(m_safe, c), inv_gamma));
    float32x4_t sum = vaddq_f32(vaddq_f32(sa, sb), sc);
    sum = vmaxq_f32(sum, vdupq_n_f32(1.0f));
    float32x4_t res = vfmsq_f32(m_safe, gamma, neon_log_pos_f32x4(sum));
    return vbslq_f32(is_pinf, vdupq_n_f32(INFINITY), res);
}

static inline float seq_logaddexp2(float a, float b)
{
    if (isnan(a) || isnan(b)) {
        return NAN;
    }
    if (a == -INFINITY) {
        return b;
    }
    if (b == -INFINITY) {
        return a;
    }
    if (a == INFINITY || b == INFINITY) {
        return INFINITY;
    }
    float m = a > b ? a : b;
    float d = a > b ? (b - a) : (a - b);
    return m + log1pf(expf(d));
}

static inline float seq_logaddexp3(float a, float b, float c)
{
    if (isnan(a) || isnan(b) || isnan(c)) {
        return NAN;
    }
    float m = a > b ? a : b;
    if (c > m) {
        m = c;
    }
    if (m == -INFINITY) {
        return -INFINITY;
    }
    if (m == INFINITY) {
        return INFINITY;
    }
    float s = 0.0f;
    if (a != -INFINITY) {
        s += (a == m) ? 1.0f : expf(a - m);
    }
    if (b != -INFINITY) {
        s += (b == m) ? 1.0f : expf(b - m);
    }
    if (c != -INFINITY) {
        s += (c == m) ? 1.0f : expf(c - m);
    }
    return m + logf(s);
}

static inline float seq_min_gamma3(float a, float b, float c, float gamma,
                                   float inv_gamma)
{
    if (isnan(a) || isnan(b) || isnan(c)) {
        return NAN;
    }
    float m = a < b ? a : b;
    if (c < m) {
        m = c;
    }
    if (m >= 1e30f) {
        return INFINITY;
    }
    float s = 0.0f;
    if (a < 1e30f) {
        s += (a == m) ? 1.0f : expf((m - a) * inv_gamma);
    }
    if (b < 1e30f) {
        s += (b == m) ? 1.0f : expf((m - b) * inv_gamma);
    }
    if (c < 1e30f) {
        s += (c == m) ? 1.0f : expf((m - c) * inv_gamma);
    }
    return m - gamma * logf(s);
}

static inline uint64_t seq_mix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// ---------------------------------------------------------------------------
// Descriptor Validators
// ---------------------------------------------------------------------------

bm_status bm_seq_ctc_desc_check(const bm_seq_ctc_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->max_time == 0u || desc->vocab_size < 2u ||
        desc->blank_id >= desc->vocab_size) {
        return BM_ERR_ARG;
    }
    if (desc->max_target_len > (UINT32_MAX - 1u) / 2u) {
        return BM_ERR_RANGE;
    }
    size_t bt = 0u, btv = 0u, btv_bytes = 0u;
    if (mul_sz_ovf(desc->batch, desc->max_time, &bt) ||
        mul_sz_ovf(bt, desc->vocab_size, &btv) ||
        !check_bytes(btv, sizeof(float), &btv_bytes)) {
        return BM_ERR_RANGE;
    }
    size_t bl = 0u, bl_bytes = 0u;
    if (desc->max_target_len > 0u &&
        (mul_sz_ovf(desc->batch, desc->max_target_len, &bl) ||
         !check_bytes(bl, sizeof(int32_t), &bl_bytes))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_seq_soft_dtw_desc_check(const bm_seq_soft_dtw_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->len_x == 0u || desc->len_y == 0u ||
        desc->dim == 0u || !isfinite(desc->gamma) || desc->gamma < 0.0f) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)desc->len_x + (uint64_t)desc->len_y > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    size_t bn = 0u, bnd = 0u, bm = 0u, bmd = 0u, bnm = 0u, dummy = 0u;
    if (mul_sz_ovf(desc->batch, desc->len_x, &bn) ||
        mul_sz_ovf(bn, desc->dim, &bnd) ||
        !check_bytes(bnd, sizeof(float), &dummy) ||
        mul_sz_ovf(desc->batch, desc->len_y, &bm) ||
        mul_sz_ovf(bm, desc->dim, &bmd) ||
        !check_bytes(bmd, sizeof(float), &dummy) ||
        mul_sz_ovf(bn, desc->len_y, &bnm) ||
        !check_bytes(bnm, sizeof(float), &dummy)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_seq_crf_desc_check(const bm_seq_crf_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->max_time == 0u || desc->num_states == 0u) {
        return BM_ERR_ARG;
    }
    size_t bt = 0u, btk = 0u, kk = 0u, dummy = 0u;
    if (mul_sz_ovf(desc->batch, desc->max_time, &bt) ||
        mul_sz_ovf(bt, desc->num_states, &btk) ||
        !check_bytes(btk, sizeof(float), &dummy) ||
        mul_sz_ovf(desc->num_states, desc->num_states, &kk) ||
        !check_bytes(kk, sizeof(float), &dummy)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_seq_ctc_beam_desc_check(const bm_seq_ctc_beam_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->max_time == 0u || desc->vocab_size < 2u ||
        desc->blank_id >= desc->vocab_size || desc->beam_width == 0u ||
        desc->beam_width > BM_SEQ_MAX_BEAM_WIDTH || desc->top_k == 0u ||
        desc->top_k > desc->beam_width || desc->max_out_len == 0u ||
        desc->prune_top_m > desc->vocab_size) {
        return BM_ERR_ARG;
    }
    size_t bt = 0u, btv = 0u, bk = 0u, bkl = 0u, dummy = 0u;
    if (mul_sz_ovf(desc->batch, desc->max_time, &bt) ||
        mul_sz_ovf(bt, desc->vocab_size, &btv) ||
        !check_bytes(btv, sizeof(float), &dummy) ||
        mul_sz_ovf(desc->batch, desc->top_k, &bk) ||
        mul_sz_ovf(bk, desc->max_out_len, &bkl) ||
        !check_bytes(bkl, sizeof(int32_t), &dummy)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1. Exact Log-Domain CTC Loss & Fused Gradient (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct cpu_ctc_job {
    bm_seq_ctc_desc desc;
    const float *logits;
    const uint32_t *in_lens;
    const int32_t *targets;
    const uint32_t *target_lens;
    float *loss_out_slice;
    float *dlogits_out_full;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    bm_status err;
} cpu_ctc_job;

static float neon_row_max_f32(const float *row, uint32_t n)
{
    uint32_t i = 0u;
    float32x4_t m0 = vdupq_n_f32(-INFINITY);
    float32x4_t m1 = vdupq_n_f32(-INFINITY);
    for (; i + 8u <= n; i += 8u) {
        m0 = vmaxq_f32(m0, vld1q_f32(row + i));
        m1 = vmaxq_f32(m1, vld1q_f32(row + i + 4u));
    }
    m0 = vmaxq_f32(m0, m1);
    for (; i + 4u <= n; i += 4u) {
        m0 = vmaxq_f32(m0, vld1q_f32(row + i));
    }
    float mx = vmaxvq_f32(m0);
    for (; i < n; i++) {
        if (row[i] > mx || isnan(row[i])) {
            mx = row[i];
        }
    }
    return mx;
}

static float neon_softmax_row_f32(const float *src, float *dst, uint32_t n)
{
    const float mx = neon_row_max_f32(src, n);
    if (!isfinite(mx)) {
        if (dst != NULL) {
            memset(dst, 0, (size_t)n * sizeof(float));
        }
        return mx;
    }
    const float32x4_t vmx = vdupq_n_f32(mx);
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    if (dst != NULL) {
        for (; i + 8u <= n; i += 8u) {
            float32x4_t e0 = neon_exp_f32x4(vsubq_f32(vld1q_f32(src + i), vmx));
            float32x4_t e1 =
                neon_exp_f32x4(vsubq_f32(vld1q_f32(src + i + 4u), vmx));
            vst1q_f32(dst + i, e0);
            vst1q_f32(dst + i + 4u, e1);
            s0 = vaddq_f32(s0, e0);
            s1 = vaddq_f32(s1, e1);
        }
        s0 = vaddq_f32(s0, s1);
        for (; i + 4u <= n; i += 4u) {
            float32x4_t e0 = neon_exp_f32x4(vsubq_f32(vld1q_f32(src + i), vmx));
            vst1q_f32(dst + i, e0);
            s0 = vaddq_f32(s0, e0);
        }
        float sum = vaddvq_f32(s0);
        for (; i < n; i++) {
            float e = expf(src[i] - mx);
            dst[i] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        const float32x4_t vinv = vdupq_n_f32(inv);
        uint32_t j = 0u;
        for (; j + 8u <= n; j += 8u) {
            vst1q_f32(dst + j, vmulq_f32(vld1q_f32(dst + j), vinv));
            vst1q_f32(dst + j + 4u, vmulq_f32(vld1q_f32(dst + j + 4u), vinv));
        }
        for (; j + 4u <= n; j += 4u) {
            vst1q_f32(dst + j, vmulq_f32(vld1q_f32(dst + j), vinv));
        }
        for (; j < n; j++) {
            dst[j] *= inv;
        }
        return mx + logf(sum);
    }
    for (; i + 8u <= n; i += 8u) {
        s0 = vaddq_f32(s0, neon_exp_f32x4(vsubq_f32(vld1q_f32(src + i), vmx)));
        s1 = vaddq_f32(s1,
                       neon_exp_f32x4(vsubq_f32(vld1q_f32(src + i + 4u), vmx)));
    }
    s0 = vaddq_f32(s0, s1);
    for (; i + 4u <= n; i += 4u) {
        s0 = vaddq_f32(s0, neon_exp_f32x4(vsubq_f32(vld1q_f32(src + i), vmx)));
    }
    float sum = vaddvq_f32(s0);
    for (; i < n; i++) {
        sum += expf(src[i] - mx);
    }
    return mx + logf(sum);
}

static void cpu_ctc_worker(void *ctx, uint32_t tid)
{
    cpu_ctc_job *job = (cpu_ctc_job *)ctx;
    const uint32_t count = job->b_end - job->b_start;
    const uint32_t i0 = (uint32_t)(((uint64_t)count * tid) / job->parts);
    const uint32_t i1 = (uint32_t)(((uint64_t)count * (tid + 1u)) / job->parts);
    if (i0 >= i1) {
        return;
    }

    const uint32_t T = job->desc.max_time;
    const uint32_t V = job->desc.vocab_size;
    const uint32_t L_max = job->desc.max_target_len;
    const uint32_t blank = job->desc.blank_id;
    const int is_lp = job->desc.input_is_log_probs != 0u;
    const int zero_inf = job->desc.zero_infinity != 0u;
    const size_t tv = (size_t)T * V;

    const uint32_t S_max = 2u * L_max + 1u;
    const uint32_t S_pad = (S_max + 7u) & ~3u;
    const size_t alpha_need =
        job->dlogits_out_full != NULL ? (size_t)T * S_pad : 2u * (size_t)S_pad;
    const size_t emit_need = (size_t)T * (size_t)(L_max + 1u);
    const size_t total_f32 =
        alpha_need + emit_need + 5u * (size_t)S_pad + 32u;
    const size_t total_u32 = 3u * (size_t)S_pad + 16u;

    float *fbuf = (float *)malloc(total_f32 * sizeof(float));
    uint32_t *ubuf = (uint32_t *)malloc(total_u32 * sizeof(uint32_t));
    if (fbuf == NULL || ubuf == NULL) {
        free(fbuf);
        free(ubuf);
        job->err = BM_ERR_MEMORY;
        return;
    }

    float *alpha_all = fbuf;
    float *y_emit = alpha_all + alpha_need;
    float *ap_buf = y_emit + emit_need;
    float *beta_a = ap_buf + S_pad + 4u;
    float *beta_b = beta_a + S_pad + 4u;
    float *by_buf = beta_b + S_pad + 4u;
    float *y_s_row = by_buf + S_pad + 4u;

    uint32_t *fwd_skip = ubuf;
    uint32_t *bwd_skip = fwd_skip + S_pad;
    int32_t *ext_lbl = (int32_t *)(bwd_skip + S_pad);

    for (uint32_t idx = i0; idx < i1; idx++) {
        const uint32_t b = job->b_start + idx;
        const uint32_t T_b = job->in_lens != NULL ? job->in_lens[b] : T;
        const uint32_t L_b =
            job->target_lens != NULL ? job->target_lens[b] : L_max;
        const int32_t *tgt =
            L_max > 0u ? (job->targets + (size_t)b * L_max) : NULL;
        const float *log_b = job->logits + (size_t)b * tv;
        float *dlog_b = job->dlogits_out_full != NULL
                            ? (job->dlogits_out_full + (size_t)b * tv)
                            : NULL;

        uint32_t repeats = 0u;
        for (uint32_t l = 1u; l < L_b; l++) {
            if (tgt[l] == tgt[l - 1u]) {
                repeats++;
            }
        }
        if (T_b < L_b + repeats) {
            job->loss_out_slice[idx] = zero_inf ? 0.0f : INFINITY;
            if (dlog_b != NULL) {
                memset(dlog_b, 0, tv * sizeof(float));
            }
            continue;
        }
        if (T_b == 0u) {
            job->loss_out_slice[idx] = 0.0f;
            if (dlog_b != NULL) {
                memset(dlog_b, 0, tv * sizeof(float));
            }
            continue;
        }

        const uint32_t E = L_b + 1u;
        const uint32_t S = 2u * L_b + 1u;

        // Pass 1: fused log-softmax (when raw logits) + gather y_emit[T_b, L_b+1].
        for (uint32_t t = 0u; t < T_b; t++) {
            const float *src = log_b + (size_t)t * V;
            float *dst = dlog_b != NULL ? (dlog_b + (size_t)t * V) : NULL;
            float *ye = y_emit + (size_t)t * E;
            if (!is_lp) {
                float lse = neon_softmax_row_f32(src, dst, V);
                ye[0] = src[blank] - lse;
                for (uint32_t l = 0u; l < L_b; l++) {
                    ye[l + 1u] = src[tgt[l]] - lse;
                }
            } else {
                if (dst != NULL) {
                    memset(dst, 0, (size_t)V * sizeof(float));
                }
                ye[0] = src[blank];
                for (uint32_t l = 0u; l < L_b; l++) {
                    ye[l + 1u] = src[tgt[l]];
                }
            }
        }
        if (dlog_b != NULL && T_b < T) {
            memset(dlog_b + (size_t)T_b * V, 0,
                   (size_t)(T - T_b) * V * sizeof(float));
        }

        // Expanded label metadata & NEON skip masks.
        for (uint32_t s = 0u; s < S; s++) {
            if ((s & 1u) == 0u) {
                ext_lbl[s] = (int32_t)blank;
                fwd_skip[s] = 0u;
                bwd_skip[s] = 0u;
            } else {
                uint32_t l = s >> 1;
                ext_lbl[s] = tgt[l];
                fwd_skip[s] =
                    (l > 0u && tgt[l] != tgt[l - 1u]) ? 0xFFFFFFFFu : 0u;
                bwd_skip[s] =
                    (l + 1u < L_b && tgt[l + 1u] != tgt[l]) ? 0xFFFFFFFFu : 0u;
            }
        }
        for (uint32_t s = S; s < S + 4u; s++) {
            fwd_skip[s] = 0u;
            bwd_skip[s] = 0u;
        }

        // Pass 2: NEON forward alpha trellis.
        ap_buf[0] = -INFINITY;
        ap_buf[1] = -INFINITY;
        float *ap = ap_buf + 2u;
        {
            float *a0 = dlog_b != NULL ? alpha_all : ap;
            const float *ye0 = y_emit;
            a0[0] = ye0[0];
            if (S > 1u) {
                a0[1] = ye0[1];
            }
            for (uint32_t s = 2u; s < S; s++) {
                a0[s] = -INFINITY;
            }
            if (dlog_b != NULL) {
                memcpy(ap, a0, (size_t)S * sizeof(float));
            }
        }
        for (uint32_t s = S; s < S + 4u; s++) {
            ap[s] = -INFINITY;
        }

        const float32x4_t vninf = vdupq_n_f32(-INFINITY);
        for (uint32_t t = 1u; t < T_b; t++) {
            const float *ye = y_emit + (size_t)t * E;
            y_s_row[0] = ye[0];
            for (uint32_t l = 0u; l < L_b; l++) {
                y_s_row[2u * l + 1u] = ye[l + 1u];
                y_s_row[2u * l + 2u] = ye[0];
            }
            float *ac = dlog_b != NULL ? (alpha_all + (size_t)t * S_pad)
                                       : (alpha_all + (size_t)(t & 1u) * S_pad);
            uint32_t s = 0u;
            for (; s + 4u <= S; s += 4u) {
                float32x4_t a0 = vld1q_f32(ap + s);
                float32x4_t a1 = vld1q_f32(ap + (int32_t)s - 1);
                float32x4_t a2 = vld1q_f32(ap + (int32_t)s - 2);
                uint32x4_t msk = vld1q_u32(fwd_skip + s);
                a2 = vbslq_f32(msk, a2, vninf);
                float32x4_t lse = neon_logaddexp3_f32x4(a0, a1, a2);
                float32x4_t em = vld1q_f32(y_s_row + s);
                vst1q_f32(ac + s, vaddq_f32(lse, em));
            }
            for (; s < S; s++) {
                float a0 = ap[s];
                float a1 = ap[(int32_t)s - 1];
                float a2 = fwd_skip[s] ? ap[(int32_t)s - 2] : -INFINITY;
                ac[s] = seq_logaddexp3(a0, a1, a2) + y_s_row[s];
            }
            memcpy(ap, ac, (size_t)S * sizeof(float));
        }

        const float log_z =
            (S == 1u) ? ap[0] : seq_logaddexp2(ap[S - 1u], ap[S - 2u]);
        if (!isfinite(log_z)) {
            if (log_z == -INFINITY) {
                job->loss_out_slice[idx] = zero_inf ? 0.0f : INFINITY;
                if (dlog_b != NULL) {
                    memset(dlog_b, 0, tv * sizeof(float));
                }
            } else {
                job->loss_out_slice[idx] = -log_z;
            }
            continue;
        }
        job->loss_out_slice[idx] = -log_z;

        if (dlog_b == NULL) {
            continue;
        }

        // Pass 3: NEON backward beta (2 rows) + exact gradient subtraction.
        float *bcur = beta_a;
        float *bprv = beta_b;
        for (uint32_t s = 0u; s < S; s++) {
            bcur[s] = -INFINITY;
        }
        bcur[S - 1u] = 0.0f;
        if (S > 1u) {
            bcur[S - 2u] = 0.0f;
        }

        const float32x4_t vlogz = vdupq_n_f32(log_z);
        for (uint32_t tr = 0u; tr < T_b; tr++) {
            const uint32_t t = T_b - 1u - tr;
            const float *at = alpha_all + (size_t)t * S_pad;
            float *dl = dlog_b + (size_t)t * V;

            // Compute exp(alpha[t, s] + beta[t, s] - log_z) in 4-wide NEON.
            float blank_prob = 0.0f;
            uint32_t s = 0u;
            for (; s + 4u <= S; s += 4u) {
                float32x4_t ab =
                    vsubq_f32(vaddq_f32(vld1q_f32(at + s), vld1q_f32(bcur + s)),
                              vlogz);
                float32x4_t pr = neon_exp_f32x4(ab);
                float tmp[4];
                vst1q_f32(tmp, pr);
                for (uint32_t k = 0u; k < 4u; k++) {
                    uint32_t sk = s + k;
                    if ((sk & 1u) == 0u) {
                        blank_prob += tmp[k];
                    } else {
                        dl[ext_lbl[sk]] -= tmp[k];
                    }
                }
            }
            for (; s < S; s++) {
                float ab = at[s] + bcur[s] - log_z;
                float pr = ab <= -88.0f ? 0.0f : expf(ab);
                if ((s & 1u) == 0u) {
                    blank_prob += pr;
                } else {
                    dl[ext_lbl[s]] -= pr;
                }
            }
            dl[blank] -= blank_prob;

            if (t == 0u) {
                break;
            }

            // Prepare padded by[s] = bcur[s] + y_emit[t, s] for next step t-1.
            const float *ye = y_emit + (size_t)t * E;
            by_buf[0] = bcur[0] + ye[0];
            for (uint32_t l = 0u; l < L_b; l++) {
                by_buf[2u * l + 1u] = bcur[2u * l + 1u] + ye[l + 1u];
                by_buf[2u * l + 2u] = bcur[2u * l + 2u] + ye[0];
            }
            for (uint32_t k = S; k < S + 6u; k++) {
                by_buf[k] = -INFINITY;
            }

            s = 0u;
            for (; s + 4u <= S; s += 4u) {
                float32x4_t v0 = vld1q_f32(by_buf + s);
                float32x4_t v1 = vld1q_f32(by_buf + s + 1u);
                float32x4_t v2 = vld1q_f32(by_buf + s + 2u);
                uint32x4_t msk = vld1q_u32(bwd_skip + s);
                v2 = vbslq_f32(msk, v2, vninf);
                vst1q_f32(bprv + s, neon_logaddexp3_f32x4(v0, v1, v2));
            }
            for (; s < S; s++) {
                float v0 = by_buf[s];
                float v1 = by_buf[s + 1u];
                float v2 = bwd_skip[s] ? by_buf[s + 2u] : -INFINITY;
                bprv[s] = seq_logaddexp3(v0, v1, v2);
            }
            float *sw = bcur;
            bcur = bprv;
            bprv = sw;
        }
    }

    free(fbuf);
    free(ubuf);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_seq_ctc_loss_grad_f32_range(const bm_seq_ctc_desc *desc,
                                   const float *logits,
                                   const uint32_t *in_lens,
                                   const int32_t *targets,
                                   const uint32_t *target_lens,
                                   float *loss_out_slice,
                                   float *dlogits_out_full, uint32_t b_start,
                                   uint32_t b_end, uint32_t threads)
{
    bm_status st = bm_seq_ctc_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (logits == NULL || loss_out_slice == NULL ||
        (desc->max_target_len > 0u && targets == NULL)) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SEQ_MAX_THREADS || b_start > b_end ||
        b_end > desc->batch) {
        return BM_ERR_RANGE;
    }
    if (b_start == b_end) {
        return BM_OK;
    }
    // Validate active lengths & target symbols before touching outputs.
    for (uint32_t b = b_start; b < b_end; b++) {
        uint32_t T_b = in_lens != NULL ? in_lens[b] : desc->max_time;
        uint32_t L_b =
            target_lens != NULL ? target_lens[b] : desc->max_target_len;
        if (T_b > desc->max_time || L_b > desc->max_target_len) {
            return BM_ERR_RANGE;
        }
        if (L_b > 0u) {
            const int32_t *tb = targets + (size_t)b * desc->max_target_len;
            for (uint32_t l = 0u; l < L_b; l++) {
                if (tb[l] < 0 || (uint32_t)tb[l] >= desc->vocab_size ||
                    (uint32_t)tb[l] == desc->blank_id) {
                    return BM_ERR_RANGE;
                }
            }
        }
    }

    uint32_t parts = seq_resolve_threads(threads, (uint64_t)(b_end - b_start));
    cpu_ctc_job job;
    job.desc = *desc;
    job.logits = logits;
    job.in_lens = in_lens;
    job.targets = targets;
    job.target_lens = target_lens;
    job.loss_out_slice = loss_out_slice;
    job.dlogits_out_full = dlogits_out_full;
    job.b_start = b_start;
    job.b_end = b_end;
    job.parts = parts;
    job.err = BM_OK;

    if (parts <= 1u) {
        cpu_ctc_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cpu_ctc_worker, &job, parts);
    }
    return job.err;
}

bm_status bm_cpu_seq_ctc_loss_grad_f32(const bm_seq_ctc_desc *desc,
                                       const float *logits,
                                       const uint32_t *in_lens,
                                       const int32_t *targets,
                                       const uint32_t *target_lens,
                                       float *loss_out, float *dlogits_out,
                                       uint32_t threads)
{
    bm_status st = bm_seq_ctc_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (logits == NULL || loss_out == NULL ||
        (desc->max_target_len > 0u && targets == NULL)) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SEQ_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    const size_t log_bytes = (size_t)desc->batch * desc->max_time *
                             desc->vocab_size * sizeof(float);
    const size_t loss_bytes = (size_t)desc->batch * sizeof(float);
    const size_t tgt_bytes =
        (size_t)desc->batch * desc->max_target_len * sizeof(int32_t);
    const size_t len_bytes = (size_t)desc->batch * sizeof(uint32_t);

    if (ptrs_overlap(loss_out, loss_bytes, logits, log_bytes) ||
        ptrs_overlap(loss_out, loss_bytes, targets, tgt_bytes) ||
        ptrs_overlap(loss_out, loss_bytes, in_lens, len_bytes) ||
        ptrs_overlap(loss_out, loss_bytes, target_lens, len_bytes) ||
        (dlogits_out != NULL &&
         (ptrs_overlap(dlogits_out, log_bytes, logits, log_bytes) ||
          ptrs_overlap(dlogits_out, log_bytes, loss_out, loss_bytes) ||
          ptrs_overlap(dlogits_out, log_bytes, targets, tgt_bytes) ||
          ptrs_overlap(dlogits_out, log_bytes, in_lens, len_bytes) ||
          ptrs_overlap(dlogits_out, log_bytes, target_lens, len_bytes)))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_seq_ctc_loss_grad_f32_range(
        desc, logits, in_lens, targets, target_lens, loss_out, dlogits_out, 0u,
        desc->batch, threads);
}

// ---------------------------------------------------------------------------
// 2. Exact Anti-Diagonal Wavefront Soft-DTW & Hard DTW (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct cpu_sdtw_job {
    bm_seq_soft_dtw_desc desc;
    const float *x;
    const uint32_t *x_lens;
    const float *y;
    const uint32_t *y_lens;
    float *dist_out_slice;
    float *dx_out_full;
    float *dy_out_full;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    bm_status err;
} cpu_sdtw_job;

static inline uint32_t sdtw_diag_i0(uint32_t d, uint32_t M)
{
    return d < M ? 0u : (d - M + 1u);
}

static inline uint32_t sdtw_diag_len(uint32_t d, uint32_t N, uint32_t M)
{
    uint32_t i0 = d < M ? 0u : (d - M + 1u);
    uint32_t i1 = d < N ? d : (N - 1u);
    return i1 - i0 + 1u;
}

static inline size_t sdtw_diag_off(uint32_t d, uint32_t N, uint32_t M)
{
    uint32_t a = N < M ? N : M;
    uint32_t b = N < M ? M : N;
    if (d < a) {
        return ((size_t)d * (d + 1u)) >> 1;
    }
    if (d < b) {
        return (((size_t)a * (a + 1u)) >> 1) + (size_t)(d - a) * a;
    }
    uint32_t rem = (N + M - 1u) - d;
    return (size_t)N * M - (((size_t)rem * (rem + 1u)) >> 1);
}

static inline float neon_sq_dist_f32(const float *a, const float *b, uint32_t D)
{
    uint32_t d = 0u;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; d + 8u <= D; d += 8u) {
        float32x4_t x0 = vsubq_f32(vld1q_f32(a + d), vld1q_f32(b + d));
        float32x4_t x1 = vsubq_f32(vld1q_f32(a + d + 4u), vld1q_f32(b + d + 4u));
        acc0 = vfmaq_f32(acc0, x0, x0);
        acc1 = vfmaq_f32(acc1, x1, x1);
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; d + 4u <= D; d += 4u) {
        float32x4_t x0 = vsubq_f32(vld1q_f32(a + d), vld1q_f32(b + d));
        acc0 = vfmaq_f32(acc0, x0, x0);
    }
    float s = vaddvq_f32(acc0);
    for (; d < D; d++) {
        float diff = a[d] - b[d];
        s += diff * diff;
    }
    return s;
}

static void cpu_sdtw_worker(void *ctx, uint32_t tid)
{
    cpu_sdtw_job *job = (cpu_sdtw_job *)ctx;
    const uint32_t count = job->b_end - job->b_start;
    const uint32_t i0_b = (uint32_t)(((uint64_t)count * tid) / job->parts);
    const uint32_t i1_b =
        (uint32_t)(((uint64_t)count * (tid + 1u)) / job->parts);
    if (i0_b >= i1_b) {
        return;
    }

    const uint32_t N_max = job->desc.len_x;
    const uint32_t M_max = job->desc.len_y;
    const uint32_t D = job->desc.dim;
    const float gamma = job->desc.gamma;
    const int hard = (gamma == 0.0f);
    const float inv_gamma = hard ? 0.0f : (1.0f / gamma);
    const int need_bwd = (job->dx_out_full != NULL || job->dy_out_full != NULL);
    const uint32_t K_max = N_max < M_max ? N_max : M_max;
    const uint32_t K_pad = (K_max + 16u) & ~3u;
    const size_t NM_max = (size_t)N_max * M_max;

    // Allocate per-worker workspace once across all batch items owned by tid.
    float *R_diag = NULL;
    float *C_diag = NULL;
    float *E_row = NULL;
    uint8_t *dir_diag = NULL;
    float *d_ring = (float *)malloc(9u * (size_t)K_pad * sizeof(float));
    if (d_ring == NULL) {
        job->err = BM_ERR_MEMORY;
        return;
    }
    if (need_bwd) {
        if (!hard) {
            R_diag = (float *)malloc(NM_max * sizeof(float));
            C_diag = (float *)malloc(NM_max * sizeof(float));
            E_row = (float *)malloc(NM_max * sizeof(float));
            if (R_diag == NULL || C_diag == NULL || E_row == NULL) {
                free(d_ring);
                free(R_diag);
                free(C_diag);
                free(E_row);
                job->err = BM_ERR_MEMORY;
                return;
            }
        } else {
            dir_diag = (uint8_t *)malloc(NM_max);
            if (dir_diag == NULL) {
                free(d_ring);
                job->err = BM_ERR_MEMORY;
                return;
            }
        }
    }

    float *ring_r[3] = {d_ring + 2u, d_ring + K_pad + 2u,
                        d_ring + 2u * K_pad + 2u};
    float *ring_e[3] = {d_ring + 3u * K_pad + 2u, d_ring + 4u * K_pad + 2u,
                        d_ring + 5u * K_pad + 2u};
    float *ring_rn[2] = {d_ring + 6u * K_pad + 2u, d_ring + 7u * K_pad + 2u};
    float *ring_cn[2] = {d_ring + 8u * K_pad + 2u, NULL};
    float *cn_extra =
        need_bwd && !hard ? (float *)malloc((size_t)K_pad * sizeof(float)) : NULL;
    if (need_bwd && !hard && cn_extra == NULL) {
        free(d_ring);
        free(R_diag);
        free(C_diag);
        free(E_row);
        job->err = BM_ERR_MEMORY;
        return;
    }
    ring_cn[1] = cn_extra != NULL ? (cn_extra + 2u) : NULL;

    const float32x4_t vgam = vdupq_n_f32(gamma);
    const float32x4_t vigam = vdupq_n_f32(inv_gamma);
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    for (uint32_t idx = i0_b; idx < i1_b; idx++) {
        const uint32_t b = job->b_start + idx;
        const uint32_t N = job->x_lens != NULL ? job->x_lens[b] : N_max;
        const uint32_t M = job->y_lens != NULL ? job->y_lens[b] : M_max;
        const float *xb = job->x + (size_t)b * N_max * D;
        const float *yb = job->y + (size_t)b * M_max * D;
        const uint32_t n_diag = N + M - 1u;

        // Forward anti-diagonal wavefront DP.
        // Sentinel pads at [-1] and [len] hold +INFINITY.
        for (uint32_t r = 0u; r < 3u; r++) {
            ring_r[r][-1] = INFINITY;
            ring_r[r][-2] = INFINITY;
        }

        // d = 0: cell (0, 0).
        {
            float c00 = neon_sq_dist_f32(xb, yb, D);
            ring_r[0][0] = c00;
            for (uint32_t p = 1u; p <= 4u; p++) {
                ring_r[0][p] = INFINITY;
            }
            if (need_bwd) {
                if (!hard) {
                    C_diag[0] = c00;
                    R_diag[0] = c00;
                } else {
                    dir_diag[0] = 0u;
                }
            }
        }

        // Initialize slot 2 (used as d-2 when d == 1) to +INFINITY.
        for (uint32_t k = 0u; k <= (N < M ? N : M) + 4u; k++) {
            ring_r[2][k] = INFINITY;
        }

        for (uint32_t d = 1u; d < n_diag; d++) {
            const uint32_t i_start = sdtw_diag_i0(d, M);
            const uint32_t len = sdtw_diag_len(d, N, M);
            const uint32_t prev1_i0 = sdtw_diag_i0(d - 1u, M);
            const int32_t sh_up = (int32_t)i_start - (int32_t)prev1_i0 - 1;
            const int32_t sh_dg =
                d >= 2u
                    ? ((int32_t)i_start - (int32_t)sdtw_diag_i0(d - 2u, M) - 1)
                    : 0;

            float *rcur = ring_r[d % 3u];
            const float *rp1 = ring_r[(d - 1u) % 3u];
            const float *rp2 = d >= 2u ? ring_r[(d - 2u) % 3u] : ring_r[2];

            const size_t doff = need_bwd ? sdtw_diag_off(d, N, M) : 0u;
            float *cd_ptr = (need_bwd && !hard) ? (C_diag + doff) : NULL;
            float *rd_ptr = (need_bwd && !hard) ? (R_diag + doff) : NULL;
            uint8_t *dd_ptr = (need_bwd && hard) ? (dir_diag + doff) : NULL;

            if (!hard) {
                uint32_t k = 0u;
                for (; k + 4u <= len; k += 4u) {
                    float ctmp[4];
                    for (uint32_t u = 0u; u < 4u; u++) {
                        uint32_t ii = i_start + k + u;
                        uint32_t jj = d - ii;
                        ctmp[u] = neon_sq_dist_f32(xb + (size_t)ii * D,
                                                   yb + (size_t)jj * D, D);
                    }
                    float32x4_t vc = vld1q_f32(ctmp);
                    float32x4_t vu = vld1q_f32(rp1 + (int32_t)k + sh_up);
                    float32x4_t vl = vld1q_f32(rp1 + (int32_t)k + sh_up + 1);
                    float32x4_t vd =
                        d >= 2u ? vld1q_f32(rp2 + (int32_t)k + sh_dg)
                                : vdupq_n_f32(INFINITY);
                    float32x4_t vr = vaddq_f32(
                        vc, neon_min_gamma3_f32x4(vu, vl, vd, vgam, vigam));
                    vst1q_f32(rcur + k, vr);
                    if (need_bwd) {
                        vst1q_f32(cd_ptr + k, vc);
                        vst1q_f32(rd_ptr + k, vr);
                    }
                }
                for (; k < len; k++) {
                    uint32_t ii = i_start + k;
                    uint32_t jj = d - ii;
                    float c = neon_sq_dist_f32(xb + (size_t)ii * D,
                                               yb + (size_t)jj * D, D);
                    float vu = rp1[(int32_t)k + sh_up];
                    float vl = rp1[(int32_t)k + sh_up + 1];
                    float vd = d >= 2u ? rp2[(int32_t)k + sh_dg] : INFINITY;
                    float vr =
                        c + seq_min_gamma3(vu, vl, vd, gamma, inv_gamma);
                    rcur[k] = vr;
                    if (need_bwd) {
                        cd_ptr[k] = c;
                        rd_ptr[k] = vr;
                    }
                }
            } else {
                for (uint32_t k = 0u; k < len; k++) {
                    uint32_t ii = i_start + k;
                    uint32_t jj = d - ii;
                    float c = neon_sq_dist_f32(xb + (size_t)ii * D,
                                               yb + (size_t)jj * D, D);
                    float vd = d >= 2u ? rp2[(int32_t)k + sh_dg] : INFINITY;
                    float vu = rp1[(int32_t)k + sh_up];
                    float vl = rp1[(int32_t)k + sh_up + 1];
                    float best = vd;
                    uint8_t dir = 0u;
                    if (vu < best) {
                        best = vu;
                        dir = 1u;
                    }
                    if (vl < best) {
                        best = vl;
                        dir = 2u;
                    }
                    rcur[k] = c + best;
                    if (need_bwd) {
                        dd_ptr[k] = dir;
                    }
                }
            }
            rcur[-1] = INFINITY;
            for (uint32_t p = 0u; p < 4u; p++) {
                rcur[len + p] = INFINITY;
            }
        }

        job->dist_out_slice[idx] = ring_r[(n_diag - 1u) % 3u][0];
        if (!need_bwd) {
            continue;
        }

        float *dxb = job->dx_out_full != NULL
                         ? (job->dx_out_full + (size_t)b * N_max * D)
                         : NULL;
        float *dyb = job->dy_out_full != NULL
                         ? (job->dy_out_full + (size_t)b * M_max * D)
                         : NULL;
        if (dxb != NULL) {
            memset(dxb, 0, (size_t)N_max * D * sizeof(float));
        }
        if (dyb != NULL) {
            memset(dyb, 0, (size_t)M_max * D * sizeof(float));
        }

        if (hard) {
            // Exact backtrack on unique hard-DTW optimal path.
            uint32_t ii = N - 1u;
            uint32_t jj = M - 1u;
            for (;;) {
                const float *xi = xb + (size_t)ii * D;
                const float *yj = yb + (size_t)jj * D;
                float *dxi = dxb != NULL ? (dxb + (size_t)ii * D) : NULL;
                float *dyj = dyb != NULL ? (dyb + (size_t)jj * D) : NULL;
                uint32_t f = 0u;
                const float32x4_t vtwo = vdupq_n_f32(2.0f);
                for (; f + 4u <= D; f += 4u) {
                    float32x4_t diff =
                        vmulq_f32(vtwo, vsubq_f32(vld1q_f32(xi + f),
                                                  vld1q_f32(yj + f)));
                    if (dxi != NULL) {
                        vst1q_f32(dxi + f, vaddq_f32(vld1q_f32(dxi + f), diff));
                    }
                    if (dyj != NULL) {
                        vst1q_f32(dyj + f, vsubq_f32(vld1q_f32(dyj + f), diff));
                    }
                }
                for (; f < D; f++) {
                    float diff = 2.0f * (xi[f] - yj[f]);
                    if (dxi != NULL) {
                        dxi[f] += diff;
                    }
                    if (dyj != NULL) {
                        dyj[f] -= diff;
                    }
                }
                if (ii == 0u && jj == 0u) {
                    break;
                }
                uint32_t d = ii + jj;
                uint32_t k = ii - sdtw_diag_i0(d, M);
                uint8_t dir = dir_diag[sdtw_diag_off(d, N, M) + k];
                if (dir == 0u && ii > 0u && jj > 0u) {
                    ii--;
                    jj--;
                } else if (dir == 1u && ii > 0u) {
                    ii--;
                } else if (jj > 0u) {
                    jj--;
                } else if (ii > 0u) {
                    ii--;
                } else {
                    break;
                }
            }
            continue;
        }

        // Reverse anti-diagonal wavefront E[i, j] for gamma > 0.
        // Sentinels for R_next hold -INFINITY so exp((-inf - C - R)/gamma) == 0.
        for (uint32_t r = 0u; r < 3u; r++) {
            ring_e[r][-1] = 0.0f;
            ring_e[r][-2] = 0.0f;
        }
        for (uint32_t r = 0u; r < 2u; r++) {
            ring_rn[r][-1] = -INFINITY;
            ring_rn[r][-2] = -INFINITY;
            ring_cn[r][-1] = 0.0f;
            ring_cn[r][-2] = 0.0f;
        }

        // d = n_diag - 1: cell (N-1, M-1), E = 1.0f.
        {
            uint32_t dlast = n_diag - 1u;
            size_t doff = sdtw_diag_off(dlast, N, M);
            ring_e[dlast % 3u][0] = 1.0f;
            ring_rn[dlast & 1u][0] = R_diag[doff];
            ring_cn[dlast & 1u][0] = C_diag[doff];
            for (uint32_t p = 1u; p <= 4u; p++) {
                ring_e[dlast % 3u][p] = 0.0f;
                ring_rn[dlast & 1u][p] = -INFINITY;
                ring_cn[dlast & 1u][p] = 0.0f;
            }
            E_row[(size_t)(N - 1u) * M + (M - 1u)] = 1.0f;
        }

        // Initialize d+2 buffer for the first reverse step (n_diag - 2).
        for (uint32_t k = 0u; k <= (N < M ? N : M) + 4u; k++) {
            ring_e[(n_diag) % 3u][k] = 0.0f;
            ring_rn[(n_diag) & 1u][k] = -INFINITY;
            ring_cn[(n_diag) & 1u][k] = 0.0f;
        }

        for (uint32_t rev = 1u; rev < n_diag; rev++) {
            const uint32_t d = n_diag - 1u - rev;
            const uint32_t i_start = sdtw_diag_i0(d, M);
            const uint32_t len = sdtw_diag_len(d, N, M);
            const uint32_t n1_i0 = sdtw_diag_i0(d + 1u, M);
            const int32_t sh_rt = (int32_t)i_start - (int32_t)n1_i0;
            const int32_t sh_dn = sh_rt + 1;
            const int has_n2 = (d + 2u < n_diag);
            const int32_t sh_dg =
                has_n2 ? ((int32_t)i_start - (int32_t)sdtw_diag_i0(d + 2u, M) +
                          1)
                       : 0;

            float *ecur = ring_e[d % 3u];
            const float *en1 = ring_e[(d + 1u) % 3u];
            const float *en2 = ring_e[(d + 2u) % 3u];
            const float *rn1 = ring_rn[(d + 1u) & 1u];
            const float *cn1 = ring_cn[(d + 1u) & 1u];

            // For d+2, load directly into ring_rn[(d+2)&1] (note (d+2)&1 == d&1)!
            // Wait: ring_rn[d&1] STILL holds d+2 from two steps ago!
            const float *rn2 = ring_rn[d & 1u];
            const float *cn2 = ring_cn[d & 1u];

            const size_t doff = sdtw_diag_off(d, N, M);
            const float *rc_ptr = R_diag + doff;
            const float *cc_ptr = C_diag + doff;

            uint32_t k = 0u;
            for (; k + 4u <= len; k += 4u) {
                float32x4_t rcur = vld1q_f32(rc_ptr + k);

                float32x4_t a_rt = vmulq_f32(
                    vsubq_f32(vsubq_f32(vld1q_f32(rn1 + (int32_t)k + sh_rt),
                                        vld1q_f32(cn1 + (int32_t)k + sh_rt)),
                              rcur),
                    vigam);
                a_rt = vminq_f32(a_rt, vzero);
                float32x4_t w_rt = neon_exp_f32x4(a_rt);

                float32x4_t a_dn = vmulq_f32(
                    vsubq_f32(vsubq_f32(vld1q_f32(rn1 + (int32_t)k + sh_dn),
                                        vld1q_f32(cn1 + (int32_t)k + sh_dn)),
                              rcur),
                    vigam);
                a_dn = vminq_f32(a_dn, vzero);
                float32x4_t w_dn = neon_exp_f32x4(a_dn);

                float32x4_t acc =
                    vmulq_f32(vld1q_f32(en1 + (int32_t)k + sh_rt), w_rt);
                acc = vfmaq_f32(acc, vld1q_f32(en1 + (int32_t)k + sh_dn), w_dn);

                if (has_n2) {
                    float32x4_t a_dg = vmulq_f32(
                        vsubq_f32(vsubq_f32(vld1q_f32(rn2 + (int32_t)k + sh_dg),
                                            vld1q_f32(cn2 + (int32_t)k + sh_dg)),
                                  rcur),
                        vigam);
                    a_dg = vminq_f32(a_dg, vzero);
                    float32x4_t w_dg = neon_exp_f32x4(a_dg);
                    acc = vfmaq_f32(acc, vld1q_f32(en2 + (int32_t)k + sh_dg),
                                    w_dg);
                }

                vst1q_f32(ecur + k, acc);
                float etmp[4];
                vst1q_f32(etmp, acc);
                for (uint32_t u = 0u; u < 4u; u++) {
                    uint32_t ii = i_start + k + u;
                    uint32_t jj = d - ii;
                    E_row[(size_t)ii * M + jj] = etmp[u];
                }
            }
            for (; k < len; k++) {
                float rcur = rc_ptr[k];
                float acc = 0.0f;
                float e_rt = en1[(int32_t)k + sh_rt];
                if (e_rt != 0.0f) {
                    float a = (rn1[(int32_t)k + sh_rt] -
                               cn1[(int32_t)k + sh_rt] - rcur) *
                              inv_gamma;
                    if (a > 0.0f) {
                        a = 0.0f;
                    }
                    acc += e_rt * expf(a);
                }
                float e_dn = en1[(int32_t)k + sh_dn];
                if (e_dn != 0.0f) {
                    float a = (rn1[(int32_t)k + sh_dn] -
                               cn1[(int32_t)k + sh_dn] - rcur) *
                              inv_gamma;
                    if (a > 0.0f) {
                        a = 0.0f;
                    }
                    acc += e_dn * expf(a);
                }
                if (has_n2) {
                    float e_dg = en2[(int32_t)k + sh_dg];
                    if (e_dg != 0.0f) {
                        float a = (rn2[(int32_t)k + sh_dg] -
                                   cn2[(int32_t)k + sh_dg] - rcur) *
                                  inv_gamma;
                        if (a > 0.0f) {
                            a = 0.0f;
                        }
                        acc += e_dg * expf(a);
                    }
                }
                ecur[k] = acc;
                uint32_t ii = i_start + k;
                uint32_t jj = d - ii;
                E_row[(size_t)ii * M + jj] = acc;
            }
            ecur[-1] = 0.0f;
            for (uint32_t p = 0u; p < 4u; p++) {
                ecur[len + p] = 0.0f;
            }

            // Now overwrite ring_rn[d & 1] and ring_cn[d & 1] with diagonal d
            // (d+2 is no longer needed once d finishes!).
            float *rn_dst = ring_rn[d & 1u];
            float *cn_dst = ring_cn[d & 1u];
            memcpy(rn_dst, rc_ptr, (size_t)len * sizeof(float));
            memcpy(cn_dst, cc_ptr, (size_t)len * sizeof(float));
            rn_dst[-1] = -INFINITY;
            cn_dst[-1] = 0.0f;
            for (uint32_t p = 0u; p < 4u; p++) {
                rn_dst[len + p] = -INFINITY;
                cn_dst[len + p] = 0.0f;
            }
        }

        // Accumulate exact dX[i, d] = sum_j 2 * E[i, j] * (X[i, d] - Y[j, d])
        // and dY[j, d] = sum_i 2 * E[i, j] * (Y[j, d] - X[i, d]) with 4-wide NEON.
        if (dxb != NULL) {
            for (uint32_t i = 0u; i < N; i++) {
                const float *xi = xb + (size_t)i * D;
                const float *er = E_row + (size_t)i * M;
                float *dxi = dxb + (size_t)i * D;
                for (uint32_t j = 0u; j < M; j++) {
                    float e2 = 2.0f * er[j];
                    if (e2 == 0.0f) {
                        continue;
                    }
                    const float *yj = yb + (size_t)j * D;
                    const float32x4_t ve = vdupq_n_f32(e2);
                    uint32_t f = 0u;
                    for (; f + 4u <= D; f += 4u) {
                        float32x4_t diff =
                            vsubq_f32(vld1q_f32(xi + f), vld1q_f32(yj + f));
                        vst1q_f32(dxi + f,
                                  vfmaq_f32(vld1q_f32(dxi + f), ve, diff));
                    }
                    for (; f < D; f++) {
                        dxi[f] += e2 * (xi[f] - yj[f]);
                    }
                }
            }
        }
        if (dyb != NULL) {
            for (uint32_t i = 0u; i < N; i++) {
                const float *xi = xb + (size_t)i * D;
                const float *er = E_row + (size_t)i * M;
                for (uint32_t j = 0u; j < M; j++) {
                    float e2 = 2.0f * er[j];
                    if (e2 == 0.0f) {
                        continue;
                    }
                    const float *yj = yb + (size_t)j * D;
                    float *dyj = dyb + (size_t)j * D;
                    const float32x4_t ve = vdupq_n_f32(e2);
                    uint32_t f = 0u;
                    for (; f + 4u <= D; f += 4u) {
                        float32x4_t diff =
                            vsubq_f32(vld1q_f32(yj + f), vld1q_f32(xi + f));
                        vst1q_f32(dyj + f,
                                  vfmaq_f32(vld1q_f32(dyj + f), ve, diff));
                    }
                    for (; f < D; f++) {
                        dyj[f] += e2 * (yj[f] - xi[f]);
                    }
                }
            }
        }
    }

    free(cn_extra);
    free(d_ring);
    free(R_diag);
    free(C_diag);
    free(E_row);
    free(dir_diag);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_seq_soft_dtw_f32_range(const bm_seq_soft_dtw_desc *desc, const float *x,
                              const uint32_t *x_lens, const float *y,
                              const uint32_t *y_lens, float *dist_out_slice,
                              float *dx_out_full, float *dy_out_full,
                              uint32_t b_start, uint32_t b_end,
                              uint32_t threads)
{
    bm_status st = bm_seq_soft_dtw_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (x == NULL || y == NULL || dist_out_slice == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SEQ_MAX_THREADS || b_start > b_end ||
        b_end > desc->batch) {
        return BM_ERR_RANGE;
    }
    if (b_start == b_end) {
        return BM_OK;
    }
    for (uint32_t b = b_start; b < b_end; b++) {
        uint32_t nb = x_lens != NULL ? x_lens[b] : desc->len_x;
        uint32_t mb = y_lens != NULL ? y_lens[b] : desc->len_y;
        if (nb == 0u || nb > desc->len_x || mb == 0u || mb > desc->len_y) {
            return BM_ERR_RANGE;
        }
    }

    uint32_t parts = seq_resolve_threads(threads, (uint64_t)(b_end - b_start));
    cpu_sdtw_job job;
    job.desc = *desc;
    job.x = x;
    job.x_lens = x_lens;
    job.y = y;
    job.y_lens = y_lens;
    job.dist_out_slice = dist_out_slice;
    job.dx_out_full = dx_out_full;
    job.dy_out_full = dy_out_full;
    job.b_start = b_start;
    job.b_end = b_end;
    job.parts = parts;
    job.err = BM_OK;

    if (parts <= 1u) {
        cpu_sdtw_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cpu_sdtw_worker, &job, parts);
    }
    return job.err;
}

bm_status bm_cpu_seq_soft_dtw_f32(const bm_seq_soft_dtw_desc *desc,
                                  const float *x, const uint32_t *x_lens,
                                  const float *y, const uint32_t *y_lens,
                                  float *dist_out, float *dx_out, float *dy_out,
                                  uint32_t threads)
{
    bm_status st = bm_seq_soft_dtw_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (x == NULL || y == NULL || dist_out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SEQ_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    const size_t x_bytes =
        (size_t)desc->batch * desc->len_x * desc->dim * sizeof(float);
    const size_t y_bytes =
        (size_t)desc->batch * desc->len_y * desc->dim * sizeof(float);
    const size_t d_bytes = (size_t)desc->batch * sizeof(float);
    const size_t l_bytes = (size_t)desc->batch * sizeof(uint32_t);

    if (ptrs_overlap(dist_out, d_bytes, x, x_bytes) ||
        ptrs_overlap(dist_out, d_bytes, y, y_bytes) ||
        ptrs_overlap(dist_out, d_bytes, x_lens, l_bytes) ||
        ptrs_overlap(dist_out, d_bytes, y_lens, l_bytes) ||
        (dx_out != NULL &&
         (ptrs_overlap(dx_out, x_bytes, x, x_bytes) ||
          ptrs_overlap(dx_out, x_bytes, y, y_bytes) ||
          ptrs_overlap(dx_out, x_bytes, dist_out, d_bytes) ||
          ptrs_overlap(dx_out, x_bytes, x_lens, l_bytes) ||
          ptrs_overlap(dx_out, x_bytes, y_lens, l_bytes))) ||
        (dy_out != NULL &&
         (ptrs_overlap(dy_out, y_bytes, x, x_bytes) ||
          ptrs_overlap(dy_out, y_bytes, y, y_bytes) ||
          ptrs_overlap(dy_out, y_bytes, dist_out, d_bytes) ||
          ptrs_overlap(dy_out, y_bytes, x_lens, l_bytes) ||
          ptrs_overlap(dy_out, y_bytes, y_lens, l_bytes))) ||
        (dx_out != NULL && dy_out != NULL &&
         ptrs_overlap(dx_out, x_bytes, dy_out, y_bytes))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_seq_soft_dtw_f32_range(desc, x, x_lens, y, y_lens, dist_out,
                                         dx_out, dy_out, 0u, desc->batch,
                                         threads);
}

// ---------------------------------------------------------------------------
// 3A. Exact Batched Viterbi Decoding (10-Core NEON, Lowest-State Tie-Break)
// ---------------------------------------------------------------------------

typedef struct cpu_viterbi_job {
    bm_seq_crf_desc desc;
    const float *emit;
    const float *trans;
    const float *start_trans;
    const float *end_trans;
    const uint32_t *seq_lens;
    int32_t *path_out_full;
    float *best_score_out_slice;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    bm_status err;
} cpu_viterbi_job;

static void cpu_viterbi_worker(void *ctx, uint32_t tid)
{
    cpu_viterbi_job *job = (cpu_viterbi_job *)ctx;
    const uint32_t count = job->b_end - job->b_start;
    const uint32_t i0 = (uint32_t)(((uint64_t)count * tid) / job->parts);
    const uint32_t i1 = (uint32_t)(((uint64_t)count * (tid + 1u)) / job->parts);
    if (i0 >= i1) {
        return;
    }

    const uint32_t T = job->desc.max_time;
    const uint32_t K = job->desc.num_states;
    const size_t tk = (size_t)T * K;
    const float *A = job->trans;
    const float *st = job->start_trans;
    const float *et = job->end_trans;

    float *v_prev = (float *)malloc(2u * (size_t)K * sizeof(float));
    int32_t *bp = (int32_t *)malloc(tk * sizeof(int32_t));
    if (v_prev == NULL || bp == NULL) {
        free(v_prev);
        free(bp);
        job->err = BM_ERR_MEMORY;
        return;
    }
    float *v_cur = v_prev + K;

    for (uint32_t idx = i0; idx < i1; idx++) {
        const uint32_t b = job->b_start + idx;
        const uint32_t T_b = job->seq_lens != NULL ? job->seq_lens[b] : T;
        const float *eb = job->emit + (size_t)b * tk;
        int32_t *pb = job->path_out_full + (size_t)b * T;

        for (uint32_t k = 0u; k < K; k++) {
            v_prev[k] = eb[k] + (st != NULL ? st[k] : 0.0f);
        }

        for (uint32_t t = 1u; t < T_b; t++) {
            const float *em = eb + (size_t)t * K;
            int32_t *bpt = bp + (size_t)t * K;

            // Initialize from i = 0.
            {
                const float v0 = v_prev[0];
                const float *a0 = A;
                const float32x4_t vv0 = vdupq_n_f32(v0);
                const int32x4_t vz = vdupq_n_s32(0);
                uint32_t j = 0u;
                for (; j + 4u <= K; j += 4u) {
                    vst1q_f32(v_cur + j, vaddq_f32(vv0, vld1q_f32(a0 + j)));
                    vst1q_s32(bpt + j, vz);
                }
                for (; j < K; j++) {
                    v_cur[j] = v0 + a0[j];
                    bpt[j] = 0;
                }
            }

            // Sweep i = 1..K-1 with strict > (lowest-index tie-break).
            for (uint32_t i = 1u; i < K; i++) {
                const float vi = v_prev[i];
                const float *ai = A + (size_t)i * K;
                const float32x4_t vvi = vdupq_n_f32(vi);
                const int32x4_t vidx = vdupq_n_s32((int32_t)i);
                uint32_t j = 0u;
                for (; j + 4u <= K; j += 4u) {
                    float32x4_t cand = vaddq_f32(vvi, vld1q_f32(ai + j));
                    float32x4_t best = vld1q_f32(v_cur + j);
                    uint32x4_t gt = vcgtq_f32(cand, best);
                    vst1q_f32(v_cur + j, vbslq_f32(gt, cand, best));
                    vst1q_s32(bpt + j,
                              vbslq_s32(gt, vidx, vld1q_s32(bpt + j)));
                }
                for (; j < K; j++) {
                    float cand = vi + ai[j];
                    if (cand > v_cur[j]) {
                        v_cur[j] = cand;
                        bpt[j] = (int32_t)i;
                    }
                }
            }

            // Add emission scores.
            uint32_t j = 0u;
            for (; j + 4u <= K; j += 4u) {
                vst1q_f32(v_prev + j,
                          vaddq_f32(vld1q_f32(v_cur + j), vld1q_f32(em + j)));
            }
            for (; j < K; j++) {
                v_prev[j] = v_cur[j] + em[j];
            }
        }

        float best_sc = v_prev[0] + (et != NULL ? et[0] : 0.0f);
        int32_t best_k = 0;
        for (uint32_t k = 1u; k < K; k++) {
            float sc = v_prev[k] + (et != NULL ? et[k] : 0.0f);
            if (sc > best_sc) {
                best_sc = sc;
                best_k = (int32_t)k;
            }
        }
        job->best_score_out_slice[idx] = best_sc;

        pb[T_b - 1u] = best_k;
        for (uint32_t tr = 1u; tr < T_b; tr++) {
            uint32_t t = T_b - tr;
            pb[t - 1u] = bp[(size_t)t * K + (uint32_t)pb[t]];
        }
        for (uint32_t t = T_b; t < T; t++) {
            pb[t] = -1;
        }
    }

    free(v_prev);
    free(bp);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_seq_viterbi_f32_range(const bm_seq_crf_desc *desc, const float *emit,
                             const float *trans, const float *start_trans,
                             const float *end_trans, const uint32_t *seq_lens,
                             int32_t *path_out_full,
                             float *best_score_out_slice, uint32_t b_start,
                             uint32_t b_end, uint32_t threads)
{
    bm_status st = bm_seq_crf_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (emit == NULL || trans == NULL || path_out_full == NULL ||
        best_score_out_slice == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SEQ_MAX_THREADS || b_start > b_end ||
        b_end > desc->batch) {
        return BM_ERR_RANGE;
    }
    if (b_start == b_end) {
        return BM_OK;
    }
    for (uint32_t b = b_start; b < b_end; b++) {
        uint32_t tb = seq_lens != NULL ? seq_lens[b] : desc->max_time;
        if (tb == 0u || tb > desc->max_time) {
            return BM_ERR_RANGE;
        }
    }

    uint32_t parts = seq_resolve_threads(threads, (uint64_t)(b_end - b_start));
    cpu_viterbi_job job;
    job.desc = *desc;
    job.emit = emit;
    job.trans = trans;
    job.start_trans = start_trans;
    job.end_trans = end_trans;
    job.seq_lens = seq_lens;
    job.path_out_full = path_out_full;
    job.best_score_out_slice = best_score_out_slice;
    job.b_start = b_start;
    job.b_end = b_end;
    job.parts = parts;
    job.err = BM_OK;

    if (parts <= 1u) {
        cpu_viterbi_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cpu_viterbi_worker, &job, parts);
    }
    return job.err;
}

bm_status bm_cpu_seq_viterbi_f32(const bm_seq_crf_desc *desc, const float *emit,
                                 const float *trans, const float *start_trans,
                                 const float *end_trans,
                                 const uint32_t *seq_lens, int32_t *path_out,
                                 float *best_score_out, uint32_t threads)
{
    bm_status st = bm_seq_crf_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (emit == NULL || trans == NULL || path_out == NULL ||
        best_score_out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SEQ_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    const size_t e_bytes = (size_t)desc->batch * desc->max_time *
                           desc->num_states * sizeof(float);
    const size_t a_bytes =
        (size_t)desc->num_states * desc->num_states * sizeof(float);
    const size_t k_bytes = (size_t)desc->num_states * sizeof(float);
    const size_t l_bytes = (size_t)desc->batch * sizeof(uint32_t);
    const size_t p_bytes =
        (size_t)desc->batch * desc->max_time * sizeof(int32_t);
    const size_t s_bytes = (size_t)desc->batch * sizeof(float);

    if (ptrs_overlap(path_out, p_bytes, emit, e_bytes) ||
        ptrs_overlap(path_out, p_bytes, trans, a_bytes) ||
        ptrs_overlap(path_out, p_bytes, start_trans, k_bytes) ||
        ptrs_overlap(path_out, p_bytes, end_trans, k_bytes) ||
        ptrs_overlap(path_out, p_bytes, seq_lens, l_bytes) ||
        ptrs_overlap(path_out, p_bytes, best_score_out, s_bytes) ||
        ptrs_overlap(best_score_out, s_bytes, emit, e_bytes) ||
        ptrs_overlap(best_score_out, s_bytes, trans, a_bytes) ||
        ptrs_overlap(best_score_out, s_bytes, start_trans, k_bytes) ||
        ptrs_overlap(best_score_out, s_bytes, end_trans, k_bytes) ||
        ptrs_overlap(best_score_out, s_bytes, seq_lens, l_bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_seq_viterbi_f32_range(desc, emit, trans, start_trans,
                                        end_trans, seq_lens, path_out,
                                        best_score_out, 0u, desc->batch,
                                        threads);
}

// ---------------------------------------------------------------------------
// 3B. Exact Batched Linear-Chain CRF / HMM Forward-Backward (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct cpu_crf_job {
    bm_seq_crf_desc desc;
    const float *emit;
    const float *trans;
    const float *start_trans;
    const float *end_trans;
    const uint32_t *seq_lens;
    const float *col_max;
    const float *row_max;
    const float *a_col;
    const float *a_row_t;
    const float *a_exp_max;
    float a_max;
    int fast_tm;
    float *log_z_out_slice;
    float *node_marg_out_full;
    double *tm_per_thread; // [parts * K * K] when requested, else NULL
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    bm_status err;
} cpu_crf_job;

static float logsumexp_vec_f32(const float *v, uint32_t n)
{
    float mx = neon_row_max_f32(v, n);
    if (!isfinite(mx)) {
        return mx;
    }
    const float32x4_t vmx = vdupq_n_f32(mx);
    float32x4_t s0 = vdupq_n_f32(0.0f);
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        s0 = vaddq_f32(s0, neon_exp_f32x4(vsubq_f32(vld1q_f32(v + i), vmx)));
    }
    float s = vaddvq_f32(s0);
    for (; i < n; i++) {
        s += expf(v[i] - mx);
    }
    return mx + logf(s);
}

static void cpu_crf_worker(void *ctx, uint32_t tid)
{
    cpu_crf_job *job = (cpu_crf_job *)ctx;
    const uint32_t count = job->b_end - job->b_start;
    const uint32_t i0 = (uint32_t)(((uint64_t)count * tid) / job->parts);
    const uint32_t i1 = (uint32_t)(((uint64_t)count * (tid + 1u)) / job->parts);
    if (i0 >= i1) {
        return;
    }

    const uint32_t T = job->desc.max_time;
    const uint32_t K = job->desc.num_states;
    const size_t tk = (size_t)T * K;
    const size_t kk = (size_t)K * K;
    const float *A = job->trans;
    const float *st = job->start_trans;
    const float *et = job->end_trans;
    const int need_bwd =
        (job->node_marg_out_full != NULL || job->tm_per_thread != NULL);
    double *tm_acc =
        job->tm_per_thread != NULL ? (job->tm_per_thread + (size_t)tid * kk)
                                   : NULL;
    if (tm_acc != NULL) {
        memset(tm_acc, 0, kk * sizeof(double));
    }

    const size_t alpha_elems = need_bwd ? tk : 2u * (size_t)K;
    const size_t extra_elems =
        6u * (size_t)K + ((tm_acc != NULL && job->fast_tm) ? kk : 0u) + 16u;
    float *fbuf = (float *)malloc((alpha_elems + extra_elems) * sizeof(float));
    if (fbuf == NULL) {
        job->err = BM_ERR_MEMORY;
        return;
    }

    float *alpha_all = fbuf;
    float *tilde = alpha_all + alpha_elems;
    float *sum_v = tilde + K;
    float *beta_a = sum_v + K;
    float *beta_b = beta_a + K;
    float *eb_row = beta_b + K;
    float *v_row = eb_row + K;
    float *uv_b = (tm_acc != NULL && job->fast_tm) ? (v_row + K) : NULL;

    for (uint32_t idx = i0; idx < i1; idx++) {
        const uint32_t b = job->b_start + idx;
        const uint32_t T_b = job->seq_lens != NULL ? job->seq_lens[b] : T;
        const float *eb = job->emit + (size_t)b * tk;
        float *nmb = job->node_marg_out_full != NULL
                         ? (job->node_marg_out_full + (size_t)b * tk)
                         : NULL;

        // Forward pass.
        float *a_prev = alpha_all;
        for (uint32_t k = 0u; k < K; k++) {
            a_prev[k] = eb[k] + (st != NULL ? st[k] : 0.0f);
        }

        for (uint32_t t = 1u; t < T_b; t++) {
            const float *em = eb + (size_t)t * K;
            float *a_cur =
                need_bwd ? (alpha_all + (size_t)t * K)
                         : (alpha_all + (size_t)(t & 1u) * K);

            float ma = neon_row_max_f32(a_prev, K);
            if (!isfinite(ma)) {
                for (uint32_t j = 0u; j < K; j++) {
                    a_cur[j] = ma;
                }
                a_prev = a_cur;
                continue;
            }
            {
                const float32x4_t vma = vdupq_n_f32(ma);
                uint32_t i = 0u;
                for (; i + 4u <= K; i += 4u) {
                    vst1q_f32(tilde + i,
                              neon_exp_f32x4(vsubq_f32(vld1q_f32(a_prev + i),
                                                       vma)));
                }
                for (; i < K; i++) {
                    tilde[i] = expf(a_prev[i] - ma);
                }
            }
            memset(sum_v, 0, (size_t)K * sizeof(float));
            for (uint32_t i = 0u; i < K; i++) {
                const float ti = tilde[i];
                if (ti == 0.0f) {
                    continue;
                }
                const float *ac = job->a_col + (size_t)i * K;
                const float32x4_t vti = vdupq_n_f32(ti);
                uint32_t j = 0u;
                for (; j + 8u <= K; j += 8u) {
                    vst1q_f32(sum_v + j,
                              vfmaq_f32(vld1q_f32(sum_v + j), vti,
                                        vld1q_f32(ac + j)));
                    vst1q_f32(sum_v + j + 4u,
                              vfmaq_f32(vld1q_f32(sum_v + j + 4u), vti,
                                        vld1q_f32(ac + j + 4u)));
                }
                for (; j + 4u <= K; j += 4u) {
                    vst1q_f32(sum_v + j,
                              vfmaq_f32(vld1q_f32(sum_v + j), vti,
                                        vld1q_f32(ac + j)));
                }
                for (; j < K; j++) {
                    sum_v[j] += ti * ac[j];
                }
            }

            for (uint32_t j = 0u; j < K; j++) {
                if (sum_v[j] > 1e-20f && isfinite(job->col_max[j])) {
                    a_cur[j] = em[j] + ma + job->col_max[j] + logf(sum_v[j]);
                } else {
                    // Exact log-domain fallback under extreme dynamic range.
                    float m = -INFINITY;
                    for (uint32_t i = 0u; i < K; i++) {
                        float v = a_prev[i] + A[(size_t)i * K + j];
                        if (v > m || isnan(v)) {
                            m = v;
                        }
                    }
                    if (!isfinite(m)) {
                        a_cur[j] = m;
                    } else {
                        float s = 0.0f;
                        for (uint32_t i = 0u; i < K; i++) {
                            float v = a_prev[i] + A[(size_t)i * K + j];
                            if (v != -INFINITY) {
                                s += expf(v - m);
                            }
                        }
                        a_cur[j] = em[j] + m + logf(s);
                    }
                }
            }
            a_prev = a_cur;
        }

        for (uint32_t k = 0u; k < K; k++) {
            eb_row[k] = a_prev[k] + (et != NULL ? et[k] : 0.0f);
        }
        const float log_z = logsumexp_vec_f32(eb_row, K);
        job->log_z_out_slice[idx] = log_z;

        if (!need_bwd) {
            continue;
        }
        if (nmb != NULL && T_b < T) {
            memset(nmb + (size_t)T_b * K, 0,
                   (size_t)(T - T_b) * K * sizeof(float));
        }
        if (!isfinite(log_z)) {
            if (nmb != NULL) {
                memset(nmb, 0, tk * sizeof(float));
            }
            continue;
        }

        if (uv_b != NULL) {
            memset(uv_b, 0, kk * sizeof(float));
        }

        // Backward pass.
        float *bcur = beta_a;
        float *bprv = beta_b;
        for (uint32_t k = 0u; k < K; k++) {
            bcur[k] = et != NULL ? et[k] : 0.0f;
        }

        const float32x4_t vlogz = vdupq_n_f32(log_z);
        for (uint32_t tr = 0u; tr < T_b; tr++) {
            const uint32_t t = T_b - 1u - tr;
            const float *at = alpha_all + (size_t)t * K;

            if (nmb != NULL) {
                float *dst = nmb + (size_t)t * K;
                uint32_t k = 0u;
                for (; k + 4u <= K; k += 4u) {
                    float32x4_t x = vsubq_f32(
                        vaddq_f32(vld1q_f32(at + k), vld1q_f32(bcur + k)),
                        vlogz);
                    vst1q_f32(dst + k, neon_exp_f32x4(x));
                }
                for (; k < K; k++) {
                    dst[k] = expf(at[k] + bcur[k] - log_z);
                }
            }

            if (t == 0u) {
                break;
            }

            const float *em = eb + (size_t)t * K;
            for (uint32_t j = 0u; j < K; j++) {
                eb_row[j] = em[j] + bcur[j];
            }

            // Accumulate transition marginals for edge (t - 1 -> t).
            if (tm_acc != NULL) {
                const float *ap = alpha_all + (size_t)(t - 1u) * K;
                if (job->fast_tm) {
                    float ma = neon_row_max_f32(ap, K);
                    if (isfinite(ma)) {
                        const float32x4_t vma = vdupq_n_f32(ma);
                        const float32x4_t vsh =
                            vdupq_n_f32(ma + job->a_max - log_z);
                        uint32_t k = 0u;
                        for (; k + 4u <= K; k += 4u) {
                            vst1q_f32(
                                tilde + k,
                                neon_exp_f32x4(vsubq_f32(vld1q_f32(ap + k), vma)));
                            vst1q_f32(v_row + k,
                                      neon_exp_f32x4(
                                          vaddq_f32(vld1q_f32(eb_row + k), vsh)));
                        }
                        for (; k < K; k++) {
                            tilde[k] = expf(ap[k] - ma);
                            v_row[k] = expf(eb_row[k] + ma + job->a_max - log_z);
                        }
                        for (uint32_t i = 0u; i < K; i++) {
                            float ui = tilde[i];
                            if (ui == 0.0f) {
                                continue;
                            }
                            float *dst = uv_b + (size_t)i * K;
                            const float32x4_t vui = vdupq_n_f32(ui);
                            uint32_t j = 0u;
                            for (; j + 8u <= K; j += 8u) {
                                vst1q_f32(dst + j,
                                          vfmaq_f32(vld1q_f32(dst + j), vui,
                                                    vld1q_f32(v_row + j)));
                                vst1q_f32(dst + j + 4u,
                                          vfmaq_f32(vld1q_f32(dst + j + 4u),
                                                    vui,
                                                    vld1q_f32(v_row + j + 4u)));
                            }
                            for (; j + 4u <= K; j += 4u) {
                                vst1q_f32(dst + j,
                                          vfmaq_f32(vld1q_f32(dst + j), vui,
                                                    vld1q_f32(v_row + j)));
                            }
                            for (; j < K; j++) {
                                dst[j] += ui * v_row[j];
                            }
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < K; i++) {
                        double ai_l = (double)ap[i] - (double)log_z;
                        const float *ar = A + (size_t)i * K;
                        double *dst = tm_acc + (size_t)i * K;
                        for (uint32_t j = 0u; j < K; j++) {
                            double lg = ai_l + (double)ar[j] + (double)eb_row[j];
                            if (isfinite(lg) && lg > -700.0) {
                                dst[j] += exp(lg);
                            }
                        }
                    }
                }
            }

            // Compute beta[t - 1] via underflow-guarded rescaled NEON FMA.
            float mb = neon_row_max_f32(eb_row, K);
            if (!isfinite(mb)) {
                for (uint32_t i = 0u; i < K; i++) {
                    bprv[i] = mb;
                }
            } else {
                const float32x4_t vmb = vdupq_n_f32(mb);
                uint32_t j = 0u;
                for (; j + 4u <= K; j += 4u) {
                    vst1q_f32(
                        tilde + j,
                        neon_exp_f32x4(vsubq_f32(vld1q_f32(eb_row + j), vmb)));
                }
                for (; j < K; j++) {
                    tilde[j] = expf(eb_row[j] - mb);
                }
                memset(sum_v, 0, (size_t)K * sizeof(float));
                for (uint32_t j2 = 0u; j2 < K; j2++) {
                    const float tj = tilde[j2];
                    if (tj == 0.0f) {
                        continue;
                    }
                    const float *art = job->a_row_t + (size_t)j2 * K;
                    const float32x4_t vtj = vdupq_n_f32(tj);
                    uint32_t i = 0u;
                    for (; i + 8u <= K; i += 8u) {
                        vst1q_f32(sum_v + i,
                                  vfmaq_f32(vld1q_f32(sum_v + i), vtj,
                                            vld1q_f32(art + i)));
                        vst1q_f32(sum_v + i + 4u,
                                  vfmaq_f32(vld1q_f32(sum_v + i + 4u), vtj,
                                            vld1q_f32(art + i + 4u)));
                    }
                    for (; i + 4u <= K; i += 4u) {
                        vst1q_f32(sum_v + i,
                                  vfmaq_f32(vld1q_f32(sum_v + i), vtj,
                                            vld1q_f32(art + i)));
                    }
                    for (; i < K; i++) {
                        sum_v[i] += tj * art[i];
                    }
                }
                for (uint32_t i = 0u; i < K; i++) {
                    if (sum_v[i] > 1e-20f && isfinite(job->row_max[i])) {
                        bprv[i] = mb + job->row_max[i] + logf(sum_v[i]);
                    } else {
                        float m = -INFINITY;
                        const float *ar = A + (size_t)i * K;
                        for (uint32_t j2 = 0u; j2 < K; j2++) {
                            float v = ar[j2] + eb_row[j2];
                            if (v > m || isnan(v)) {
                                m = v;
                            }
                        }
                        if (!isfinite(m)) {
                            bprv[i] = m;
                        } else {
                            float s = 0.0f;
                            for (uint32_t j2 = 0u; j2 < K; j2++) {
                                float v = ar[j2] + eb_row[j2];
                                if (v != -INFINITY) {
                                    s += expf(v - m);
                                }
                            }
                            bprv[i] = m + logf(s);
                        }
                    }
                }
            }
            float *sw = bcur;
            bcur = bprv;
            bprv = sw;
        }

        if (tm_acc != NULL && job->fast_tm) {
            for (size_t q = 0u; q < kk; q++) {
                tm_acc[q] += (double)uv_b[q] * (double)job->a_exp_max[q];
            }
        }
    }

    free(fbuf);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_seq_crf_f32_range(const bm_seq_crf_desc *desc, const float *emit,
                         const float *trans, const float *start_trans,
                         const float *end_trans, const uint32_t *seq_lens,
                         float *log_z_out_slice, float *node_marg_out_full,
                         double *trans_marg_accum_f64, uint32_t b_start,
                         uint32_t b_end, uint32_t threads)
{
    bm_status st = bm_seq_crf_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (emit == NULL || trans == NULL || log_z_out_slice == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SEQ_MAX_THREADS || b_start > b_end ||
        b_end > desc->batch) {
        return BM_ERR_RANGE;
    }
    const uint32_t K = desc->num_states;
    const size_t kk = (size_t)K * K;
    if (b_start == b_end) {
        if (trans_marg_accum_f64 != NULL) {
            memset(trans_marg_accum_f64, 0, kk * sizeof(double));
        }
        return BM_OK;
    }
    for (uint32_t b = b_start; b < b_end; b++) {
        uint32_t tb = seq_lens != NULL ? seq_lens[b] : desc->max_time;
        if (tb == 0u || tb > desc->max_time) {
            return BM_ERR_RANGE;
        }
    }

    uint32_t parts = seq_resolve_threads(threads, (uint64_t)(b_end - b_start));
    const size_t prep_bytes =
        align128((2u * (size_t)K + 3u * kk) * sizeof(float)) +
        (trans_marg_accum_f64 != NULL
             ? align128((size_t)parts * kk * sizeof(double))
             : 0u);
    int sc_slot = -1;
    uint8_t *sc = (uint8_t *)seq_scratch_borrow(prep_bytes, &sc_slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    float *col_max = (float *)sc;
    float *row_max = col_max + K;
    float *a_col = row_max + K;
    float *a_row_t = a_col + kk;
    float *a_exp_max = a_row_t + kk;
    double *tm_thr =
        trans_marg_accum_f64 != NULL
            ? (double *)(sc +
                         align128((2u * (size_t)K + 3u * kk) * sizeof(float)))
            : NULL;

    // Precompute per-column / per-row max-shifted exponentials of trans.
    float a_min = INFINITY;
    float a_max = -INFINITY;
    for (uint32_t j = 0u; j < K; j++) {
        col_max[j] = -INFINITY;
    }
    for (uint32_t i = 0u; i < K; i++) {
        float rm = -INFINITY;
        const float *ar = trans + (size_t)i * K;
        for (uint32_t j = 0u; j < K; j++) {
            float v = ar[j];
            if (v > rm || isnan(v)) {
                rm = v;
            }
            if (v > col_max[j] || isnan(v)) {
                col_max[j] = v;
            }
            if (v < a_min || isnan(v)) {
                a_min = v;
            }
            if (v > a_max || isnan(v)) {
                a_max = v;
            }
        }
        row_max[i] = rm;
    }
    const int fast_tm =
        isfinite(a_min) && isfinite(a_max) && (a_max - a_min <= 30.0f);
    for (uint32_t i = 0u; i < K; i++) {
        const float rm = row_max[i];
        const float *ar = trans + (size_t)i * K;
        float *ac = a_col + (size_t)i * K;
        float *ae = a_exp_max + (size_t)i * K;
        for (uint32_t j = 0u; j < K; j++) {
            float v = ar[j];
            ac[j] = (isfinite(col_max[j]) && isfinite(v))
                        ? expf(v - col_max[j])
                        : 0.0f;
            a_row_t[(size_t)j * K + i] =
                (isfinite(rm) && isfinite(v)) ? expf(v - rm) : 0.0f;
            ae[j] = fast_tm ? expf(v - a_max) : 0.0f;
        }
    }

    cpu_crf_job job;
    job.desc = *desc;
    job.emit = emit;
    job.trans = trans;
    job.start_trans = start_trans;
    job.end_trans = end_trans;
    job.seq_lens = seq_lens;
    job.col_max = col_max;
    job.row_max = row_max;
    job.a_col = a_col;
    job.a_row_t = a_row_t;
    job.a_exp_max = a_exp_max;
    job.a_max = a_max;
    job.fast_tm = fast_tm;
    job.log_z_out_slice = log_z_out_slice;
    job.node_marg_out_full = node_marg_out_full;
    job.tm_per_thread = tm_thr;
    job.b_start = b_start;
    job.b_end = b_end;
    job.parts = parts;
    job.err = BM_OK;

    if (parts <= 1u) {
        cpu_crf_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cpu_crf_worker, &job, parts);
    }

    if (job.err == BM_OK && trans_marg_accum_f64 != NULL) {
        memset(trans_marg_accum_f64, 0, kk * sizeof(double));
        for (uint32_t p = 0u; p < parts; p++) {
            const double *src = tm_thr + (size_t)p * kk;
            for (size_t q = 0u; q < kk; q++) {
                trans_marg_accum_f64[q] += src[q];
            }
        }
    }

    seq_scratch_return(sc, sc_slot);
    return job.err;
}

bm_status bm_cpu_seq_crf_f32(const bm_seq_crf_desc *desc, const float *emit,
                             const float *trans, const float *start_trans,
                             const float *end_trans, const uint32_t *seq_lens,
                             float *log_z_out, float *node_marg_out,
                             float *trans_marg_out, uint32_t threads)
{
    bm_status st = bm_seq_crf_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (emit == NULL || trans == NULL || log_z_out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SEQ_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    const size_t e_bytes = (size_t)desc->batch * desc->max_time *
                           desc->num_states * sizeof(float);
    const size_t a_bytes =
        (size_t)desc->num_states * desc->num_states * sizeof(float);
    const size_t k_bytes = (size_t)desc->num_states * sizeof(float);
    const size_t l_bytes = (size_t)desc->batch * sizeof(uint32_t);
    const size_t z_bytes = (size_t)desc->batch * sizeof(float);

    if (ptrs_overlap(log_z_out, z_bytes, emit, e_bytes) ||
        ptrs_overlap(log_z_out, z_bytes, trans, a_bytes) ||
        ptrs_overlap(log_z_out, z_bytes, start_trans, k_bytes) ||
        ptrs_overlap(log_z_out, z_bytes, end_trans, k_bytes) ||
        ptrs_overlap(log_z_out, z_bytes, seq_lens, l_bytes) ||
        (node_marg_out != NULL &&
         (ptrs_overlap(node_marg_out, e_bytes, emit, e_bytes) ||
          ptrs_overlap(node_marg_out, e_bytes, trans, a_bytes) ||
          ptrs_overlap(node_marg_out, e_bytes, start_trans, k_bytes) ||
          ptrs_overlap(node_marg_out, e_bytes, end_trans, k_bytes) ||
          ptrs_overlap(node_marg_out, e_bytes, seq_lens, l_bytes) ||
          ptrs_overlap(node_marg_out, e_bytes, log_z_out, z_bytes))) ||
        (trans_marg_out != NULL &&
         (ptrs_overlap(trans_marg_out, a_bytes, emit, e_bytes) ||
          ptrs_overlap(trans_marg_out, a_bytes, trans, a_bytes) ||
          ptrs_overlap(trans_marg_out, a_bytes, start_trans, k_bytes) ||
          ptrs_overlap(trans_marg_out, a_bytes, end_trans, k_bytes) ||
          ptrs_overlap(trans_marg_out, a_bytes, seq_lens, l_bytes) ||
          ptrs_overlap(trans_marg_out, a_bytes, log_z_out, z_bytes) ||
          (node_marg_out != NULL &&
           ptrs_overlap(trans_marg_out, a_bytes, node_marg_out, e_bytes))))) {
        return BM_ERR_ARG;
    }

    const size_t kk = (size_t)desc->num_states * desc->num_states;
    double *tm_f64 = NULL;
    if (trans_marg_out != NULL) {
        tm_f64 = (double *)malloc(kk * sizeof(double));
        if (tm_f64 == NULL) {
            return BM_ERR_MEMORY;
        }
    }
    st = bm_cpu_seq_crf_f32_range(desc, emit, trans, start_trans, end_trans,
                                  seq_lens, log_z_out, node_marg_out, tm_f64,
                                  0u, desc->batch, threads);
    if (st == BM_OK && trans_marg_out != NULL) {
        for (size_t q = 0u; q < kk; q++) {
            trans_marg_out[q] = (float)tm_f64[q];
        }
    }
    free(tm_f64);
    return st;
}

// ---------------------------------------------------------------------------
// 4. Exact Batched CTC Greedy & Prefix Beam Search Decoder (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct beam_trie_node {
    int32_t parent;
    int32_t tok;
} beam_trie_node;

typedef struct beam_hyp {
    float p_b;
    float p_nb;
    float score;
    uint32_t len;
    int32_t last_tok;
    int32_t trie_idx;
    uint64_t hash;
} beam_hyp;

typedef struct beam_cand {
    float p_b;
    float p_nb;
    float score;
    uint32_t len;
    int32_t last_tok;
    int32_t trie_idx;   // >= 0 for Type A (existing), -1 for Type B (new)
    int32_t parent_tid; // parent trie node for Type B
    uint64_t hash;
} beam_cand;

typedef struct cpu_beam_job {
    bm_seq_ctc_beam_desc desc;
    uint32_t eff_m_nb;
    const float *logits;
    const uint32_t *in_lens;
    int32_t *out_tokens_full;
    uint32_t *out_lens_slice;
    float *out_scores_slice;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    bm_status err;
} cpu_beam_job;

static int trie_equal(const beam_trie_node *trie, int32_t a, int32_t b)
{
    while (a != b) {
        if (a < 0 || b < 0) {
            return 0;
        }
        if (trie[a].tok != trie[b].tok) {
            return 0;
        }
        a = trie[a].parent;
        b = trie[b].parent;
    }
    return 1;
}

static void materialize_cand(const beam_trie_node *trie, const beam_cand *c,
                             int32_t *buf)
{
    uint32_t pos = c->len;
    int32_t cur = c->trie_idx;
    if (cur < 0 && pos > 0u) {
        buf[--pos] = c->last_tok;
        cur = c->parent_tid;
    }
    while (cur >= 0 && pos > 0u) {
        buf[--pos] = trie[cur].tok;
        cur = trie[cur].parent;
    }
}

// Returns > 0 if a is strictly better than b (higher score, or exact score tie
// broken lexicographically toward smaller token sequence / shorter prefix).
static int cand_better(const beam_trie_node *trie, const beam_cand *a,
                       const beam_cand *b, int32_t *ta, int32_t *tb)
{
    if (a->score != b->score) {
        if (isnan(a->score)) {
            return 0;
        }
        if (isnan(b->score)) {
            return 1;
        }
        return a->score > b->score ? 1 : 0;
    }
    materialize_cand(trie, a, ta);
    materialize_cand(trie, b, tb);
    uint32_t lim = a->len < b->len ? a->len : b->len;
    for (uint32_t i = 0u; i < lim; i++) {
        if (ta[i] != tb[i]) {
            return ta[i] < tb[i] ? 1 : 0;
        }
    }
    return a->len < b->len ? 1 : 0;
}

// Inserts (val, id) into descending top-M array with lowest-id tie-breaking.
static inline void topm_insert(float *vals, int32_t *ids, uint32_t *cnt,
                               uint32_t M, float v, int32_t id)
{
    uint32_t n = *cnt;
    if (n == M) {
        float wv = vals[M - 1u];
        int32_t wid = ids[M - 1u];
        if (v < wv || (v == wv && id >= wid)) {
            return;
        }
    } else {
        *cnt = n + 1u;
    }
    uint32_t pos = (*cnt) - 1u;
    while (pos > 0u) {
        float pv = vals[pos - 1u];
        int32_t pid = ids[pos - 1u];
        if (v > pv || (v == pv && id < pid)) {
            vals[pos] = pv;
            ids[pos] = pid;
            pos--;
        } else {
            break;
        }
    }
    vals[pos] = v;
    ids[pos] = id;
}

static void select_top_m_nonblank(const float *row, uint32_t V, uint32_t blank,
                                  uint32_t M_nb, int is_lp, float *lp_blank_out,
                                  float *top_vals, int32_t *top_ids)
{
    float lse = 0.0f;
    if (!is_lp) {
        lse = neon_softmax_row_f32(row, NULL, V);
    }
    *lp_blank_out = row[blank] - lse;

    uint32_t cnt = 0u;
    uint32_t v = 0u;
    // Fill initial M_nb slots before enabling fast NEON threshold rejection.
    for (; v < V && cnt < M_nb; v++) {
        if (v == blank) {
            continue;
        }
        topm_insert(top_vals, top_ids, &cnt, M_nb, row[v], (int32_t)v);
    }
    // Sweep remainder in 4-wide NEON, skipping vectors strictly below worst.
    for (; v + 4u <= V; v += 4u) {
        float32x4_t x = vld1q_f32(row + v);
        float vmax = vmaxvq_f32(x);
        if (vmax < top_vals[M_nb - 1u]) {
            continue;
        }
        for (uint32_t k = 0u; k < 4u; k++) {
            uint32_t vid = v + k;
            if (vid == blank) {
                continue;
            }
            topm_insert(top_vals, top_ids, &cnt, M_nb, row[vid], (int32_t)vid);
        }
    }
    for (; v < V; v++) {
        if (v == blank) {
            continue;
        }
        topm_insert(top_vals, top_ids, &cnt, M_nb, row[v], (int32_t)v);
    }
    if (!is_lp) {
        for (uint32_t i = 0u; i < M_nb; i++) {
            top_vals[i] -= lse;
        }
    }
}

static void cpu_beam_worker(void *ctx, uint32_t tid)
{
    cpu_beam_job *job = (cpu_beam_job *)ctx;
    const uint32_t count = job->b_end - job->b_start;
    const uint32_t i0 = (uint32_t)(((uint64_t)count * tid) / job->parts);
    const uint32_t i1 = (uint32_t)(((uint64_t)count * (tid + 1u)) / job->parts);
    if (i0 >= i1) {
        return;
    }

    const uint32_t T = job->desc.max_time;
    const uint32_t V = job->desc.vocab_size;
    const uint32_t blank = job->desc.blank_id;
    const uint32_t W = job->desc.beam_width;
    const uint32_t top_k = job->desc.top_k;
    const uint32_t max_out = job->desc.max_out_len;
    const int is_lp = job->desc.input_is_log_probs != 0u;
    const uint32_t M_nb = job->eff_m_nb;
    const size_t tv = (size_t)T * V;

    const size_t max_trie = (size_t)T * W + 8u;
    const size_t max_cands = (size_t)W + (size_t)W * M_nb + 4u;

    beam_trie_node *trie =
        (beam_trie_node *)malloc(max_trie * sizeof(beam_trie_node));
    beam_cand *cands = (beam_cand *)malloc(max_cands * sizeof(beam_cand));
    float *top_vals = (float *)malloc((size_t)M_nb * sizeof(float));
    int32_t *top_ids = (int32_t *)malloc((size_t)M_nb * sizeof(int32_t));
    int32_t *tmp_a = (int32_t *)malloc((size_t)(T + 2u) * sizeof(int32_t));
    int32_t *tmp_b = (int32_t *)malloc((size_t)(T + 2u) * sizeof(int32_t));
    if (trie == NULL || cands == NULL || top_vals == NULL || top_ids == NULL ||
        tmp_a == NULL || tmp_b == NULL) {
        free(trie);
        free(cands);
        free(top_vals);
        free(top_ids);
        free(tmp_a);
        free(tmp_b);
        job->err = BM_ERR_MEMORY;
        return;
    }

    beam_hyp beams[BM_SEQ_MAX_BEAM_WIDTH];
    beam_hyp next_beams[BM_SEQ_MAX_BEAM_WIDTH];

    for (uint32_t idx = i0; idx < i1; idx++) {
        const uint32_t b = job->b_start + idx;
        const uint32_t T_b = job->in_lens != NULL ? job->in_lens[b] : T;
        const float *log_b = job->logits + (size_t)b * tv;
        int32_t *otok =
            job->out_tokens_full + (size_t)b * top_k * max_out;
        uint32_t *olen = job->out_lens_slice + (size_t)idx * top_k;
        float *osc = job->out_scores_slice + (size_t)idx * top_k;

        // Initial beam: empty prefix with p_b = 0 (prob 1), p_nb = -INF.
        uint32_t n_beams = 1u;
        beams[0].p_b = 0.0f;
        beams[0].p_nb = -INFINITY;
        beams[0].score = 0.0f;
        beams[0].len = 0u;
        beams[0].last_tok = -1;
        beams[0].trie_idx = -1;
        beams[0].hash = 0ull;
        uint32_t trie_used = 0u;

        for (uint32_t t = 0u; t < T_b; t++) {
            float lp_blank = -INFINITY;
            select_top_m_nonblank(log_b + (size_t)t * V, V, blank, M_nb, is_lp,
                                  &lp_blank, top_vals, top_ids);

            // Seed Type A candidates from existing beams (blank extension).
            uint32_t n_cands = n_beams;
            for (uint32_t k = 0u; k < n_beams; k++) {
                cands[k].p_b = beams[k].score + lp_blank;
                cands[k].p_nb = -INFINITY;
                cands[k].score = cands[k].p_b;
                cands[k].len = beams[k].len;
                cands[k].last_tok = beams[k].last_tok;
                cands[k].trie_idx = beams[k].trie_idx;
                cands[k].parent_tid = -1;
                cands[k].hash = beams[k].hash;
            }

            // Expand each existing beam with top M_nb non-blank tokens.
            for (uint32_t k = 0u; k < n_beams; k++) {
                const beam_hyp *bk = &beams[k];
                for (uint32_t m = 0u; m < M_nb; m++) {
                    const int32_t tok = top_ids[m];
                    const float lpv = top_vals[m];
                    float p_ext = -INFINITY;
                    if (bk->len > 0u && bk->last_tok == tok) {
                        // Repeat without blank stays on beam k (Type A).
                        if (bk->p_nb > -INFINITY) {
                            cands[k].p_nb =
                                seq_logaddexp2(cands[k].p_nb, bk->p_nb + lpv);
                        }
                        // Repeat after blank extends to new prefix.
                        p_ext = bk->p_b + lpv;
                    } else {
                        p_ext = bk->score + lpv;
                    }
                    if (p_ext == -INFINITY) {
                        continue;
                    }
                    const uint32_t new_len = bk->len + 1u;
                    const uint64_t new_hash =
                        seq_mix64(bk->hash ^ (uint64_t)(tok + 1));

                    // Check if extended prefix collides with an existing Type A beam.
                    int merged = 0;
                    for (uint32_t ma = 0u; ma < n_beams; ma++) {
                        if (beams[ma].len == new_len &&
                            beams[ma].last_tok == tok &&
                            beams[ma].hash == new_hash) {
                            int32_t ma_par =
                                beams[ma].trie_idx >= 0
                                    ? trie[beams[ma].trie_idx].parent
                                    : -1;
                            if (trie_equal(trie, ma_par, bk->trie_idx)) {
                                cands[ma].p_nb =
                                    seq_logaddexp2(cands[ma].p_nb, p_ext);
                                merged = 1;
                                break;
                            }
                        }
                    }
                    if (!merged) {
                        beam_cand *nc = &cands[n_cands++];
                        nc->p_b = -INFINITY;
                        nc->p_nb = p_ext;
                        nc->score = p_ext;
                        nc->len = new_len;
                        nc->last_tok = tok;
                        nc->trie_idx = -1;
                        nc->parent_tid = bk->trie_idx;
                        nc->hash = new_hash;
                    }
                }
            }

            // Finalize Type A scores after all merges.
            for (uint32_t k = 0u; k < n_beams; k++) {
                cands[k].score = seq_logaddexp2(cands[k].p_b, cands[k].p_nb);
            }

            // Partial selection of exact top-W candidates (W <= 32).
            uint32_t keep = n_cands < W ? n_cands : W;
            for (uint32_t s = 0u; s < keep; s++) {
                uint32_t best = s;
                for (uint32_t j = s + 1u; j < n_cands; j++) {
                    if (cand_better(trie, &cands[j], &cands[best], tmp_a,
                                    tmp_b)) {
                        best = j;
                    }
                }
                if (best != s) {
                    beam_cand sw = cands[s];
                    cands[s] = cands[best];
                    cands[best] = sw;
                }
                const beam_cand *win = &cands[s];
                int32_t tidx = win->trie_idx;
                if (tidx < 0 && win->len > 0u) {
                    tidx = (int32_t)trie_used++;
                    trie[tidx].parent = win->parent_tid;
                    trie[tidx].tok = win->last_tok;
                }
                next_beams[s].p_b = win->p_b;
                next_beams[s].p_nb = win->p_nb;
                next_beams[s].score = win->score;
                next_beams[s].len = win->len;
                next_beams[s].last_tok = win->last_tok;
                next_beams[s].trie_idx = tidx;
                next_beams[s].hash = win->hash;
            }
            n_beams = keep;
            memcpy(beams, next_beams, (size_t)n_beams * sizeof(beam_hyp));
        }

        // Emit top_k beams.
        for (uint32_t k = 0u; k < top_k; k++) {
            int32_t *dst = otok + (size_t)k * max_out;
            if (k < n_beams) {
                uint32_t full_len = beams[k].len;
                uint32_t pos = full_len;
                int32_t cur = beams[k].trie_idx;
                while (cur >= 0 && pos > 0u) {
                    tmp_a[--pos] = trie[cur].tok;
                    cur = trie[cur].parent;
                }
                uint32_t wlen = full_len < max_out ? full_len : max_out;
                for (uint32_t p = 0u; p < wlen; p++) {
                    dst[p] = tmp_a[p];
                }
                for (uint32_t p = wlen; p < max_out; p++) {
                    dst[p] = -1;
                }
                olen[k] = wlen;
                osc[k] = beams[k].score;
            } else {
                for (uint32_t p = 0u; p < max_out; p++) {
                    dst[p] = -1;
                }
                olen[k] = 0u;
                osc[k] = -INFINITY;
            }
        }
    }

    free(trie);
    free(cands);
    free(top_vals);
    free(top_ids);
    free(tmp_a);
    free(tmp_b);
}

__attribute__((visibility("hidden"))) uint32_t
bm_seq_ctc_beam_eff_m_nb(const bm_seq_ctc_beam_desc *desc)
{
    uint32_t eff_m = desc->prune_top_m;
    if (eff_m == 0u) {
        eff_m = desc->beam_width * 2u;
        if (eff_m < 16u) {
            eff_m = 16u;
        }
        if (eff_m > desc->vocab_size) {
            eff_m = desc->vocab_size;
        }
    }
    uint32_t m_nb = desc->vocab_size - 1u;
    if (eff_m < m_nb) {
        m_nb = eff_m;
    }
    return m_nb < 1u ? 1u : m_nb;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_seq_ctc_beam_search_f32_range(const bm_seq_ctc_beam_desc *desc,
                                     const float *logits,
                                     const uint32_t *in_lens,
                                     int32_t *out_tokens_full,
                                     uint32_t *out_lens_slice,
                                     float *out_scores_slice, uint32_t b_start,
                                     uint32_t b_end, uint32_t threads)
{
    bm_status st = bm_seq_ctc_beam_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (logits == NULL || out_tokens_full == NULL || out_lens_slice == NULL ||
        out_scores_slice == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SEQ_MAX_THREADS || b_start > b_end ||
        b_end > desc->batch) {
        return BM_ERR_RANGE;
    }
    if (b_start == b_end) {
        return BM_OK;
    }
    for (uint32_t b = b_start; b < b_end; b++) {
        uint32_t tb = in_lens != NULL ? in_lens[b] : desc->max_time;
        if (tb > desc->max_time) {
            return BM_ERR_RANGE;
        }
    }

    uint32_t parts = seq_resolve_threads(threads, (uint64_t)(b_end - b_start));
    cpu_beam_job job;
    job.desc = *desc;
    job.eff_m_nb = bm_seq_ctc_beam_eff_m_nb(desc);
    job.logits = logits;
    job.in_lens = in_lens;
    job.out_tokens_full = out_tokens_full;
    job.out_lens_slice = out_lens_slice;
    job.out_scores_slice = out_scores_slice;
    job.b_start = b_start;
    job.b_end = b_end;
    job.parts = parts;
    job.err = BM_OK;

    if (parts <= 1u) {
        cpu_beam_worker(&job, 0u);
    } else {
        bm_sme_pool_run(cpu_beam_worker, &job, parts);
    }
    return job.err;
}

bm_status bm_cpu_seq_ctc_beam_search_f32(const bm_seq_ctc_beam_desc *desc,
                                         const float *logits,
                                         const uint32_t *in_lens,
                                         int32_t *out_tokens,
                                         uint32_t *out_lens, float *out_scores,
                                         uint32_t threads)
{
    bm_status st = bm_seq_ctc_beam_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (logits == NULL || out_tokens == NULL || out_lens == NULL ||
        out_scores == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SEQ_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    const size_t log_bytes = (size_t)desc->batch * desc->max_time *
                             desc->vocab_size * sizeof(float);
    const size_t len_bytes = (size_t)desc->batch * sizeof(uint32_t);
    const size_t tok_bytes = (size_t)desc->batch * desc->top_k *
                             desc->max_out_len * sizeof(int32_t);
    const size_t ol_bytes = (size_t)desc->batch * desc->top_k * sizeof(uint32_t);
    const size_t os_bytes = (size_t)desc->batch * desc->top_k * sizeof(float);

    if (ptrs_overlap(out_tokens, tok_bytes, logits, log_bytes) ||
        ptrs_overlap(out_tokens, tok_bytes, in_lens, len_bytes) ||
        ptrs_overlap(out_tokens, tok_bytes, out_lens, ol_bytes) ||
        ptrs_overlap(out_tokens, tok_bytes, out_scores, os_bytes) ||
        ptrs_overlap(out_lens, ol_bytes, logits, log_bytes) ||
        ptrs_overlap(out_lens, ol_bytes, in_lens, len_bytes) ||
        ptrs_overlap(out_lens, ol_bytes, out_scores, os_bytes) ||
        ptrs_overlap(out_scores, os_bytes, logits, log_bytes) ||
        ptrs_overlap(out_scores, os_bytes, in_lens, len_bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_seq_ctc_beam_search_f32_range(desc, logits, in_lens,
                                                out_tokens, out_lens,
                                                out_scores, 0u, desc->batch,
                                                threads);
}
