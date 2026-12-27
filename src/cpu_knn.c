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

#include <baremetal/knn.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define KNN_TILE 16u
#define KNN_SQUARE 32u
#define KNN_WIDE_COLS 64u
#define KNN_L1_COLS 256u
#define KNN_KC_F32 2048u
#define KNN_KC_F16 4096u
#define KNN_PREFETCH_F32 64u
#define KNN_PREFETCH_F16 128u
#define KNN_A_BATCH_BYTES (8u << 20)

typedef struct {
    _Alignas(128) _Atomic size_t v;
} knn_atomic_size;

typedef struct {
    _Alignas(128) _Atomic uint32_t v;
} knn_atomic_u32;

struct bm_cpu_knn {
    bm_knn_desc desc;
    uint32_t threads;
    void *db;
    float *db_norms;
    float max_db_norm2;
    int owns_db;
    int owns_norms;
};

static uint32_t knn_pcores(void)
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

static void *knn_alloc128(size_t bytes)
{
    void *p = NULL;
    size_t sz = bytes > 0u ? ((bytes + 127u) & ~(size_t)127u) : 128u;
    if (posix_memalign(&p, 128u, sz) != 0) {
        return NULL;
    }
    return p;
}

static size_t knn_align128(size_t bytes)
{
    return (bytes + 127u) & ~(size_t)127u;
}

static int knn_ranges_overlap(const void *a, size_t a_bytes, const void *b,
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

static inline size_t knn_elem_bytes(bm_knn_dtype dt)
{
    return dt == BM_KNN_F16 ? 2u : 4u;
}

static inline float knn_canon_zero(float s)
{
    return s == 0.0f ? 0.0f : s;
}

static inline int knn_is_better(float sa, uint32_t ia, float sb, uint32_t ib,
                                int is_min)
{
    if (is_min) {
        return (sa < sb) || (sa == sb && ia < ib);
    }
    return (sa > sb) || (sa == sb && ia < ib);
}

static inline float knn_worst_score(int is_min)
{
    return is_min ? INFINITY : -INFINITY;
}

// Worst-at-root binary heap of size <= BM_KNN_MAX_TOPK.
typedef struct knn_heap {
    float *s;
    uint32_t *i;
    uint32_t k;
    uint32_t cnt;
    int is_min;
} knn_heap;

static inline void knn_heap_init(knn_heap *h, float *s, uint32_t *i, uint32_t k,
                                 int is_min)
{
    h->s = s;
    h->i = i;
    h->k = k;
    h->cnt = 0u;
    h->is_min = is_min;
    const float ws = knn_worst_score(is_min);
    for (uint32_t u = 0u; u < k; u++) {
        s[u] = ws;
        i[u] = UINT32_MAX;
    }
}

static inline void knn_heap_push(knn_heap *h, float sc, uint32_t idx)
{
    sc = knn_canon_zero(sc);
    const uint32_t k = h->k;
    const int is_min = h->is_min;
    float *hs = h->s;
    uint32_t *hi = h->i;

    if (h->cnt < k) {
        uint32_t pos = h->cnt++;
        while (pos > 0u) {
            const uint32_t par = (pos - 1u) >> 1;
            if (knn_is_better(hs[par], hi[par], sc, idx, is_min)) {
                hs[pos] = hs[par];
                hi[pos] = hi[par];
                pos = par;
            } else {
                break;
            }
        }
        hs[pos] = sc;
        hi[pos] = idx;
        return;
    }

    if (!knn_is_better(sc, idx, hs[0], hi[0], is_min)) {
        return;
    }
    uint32_t pos = 0u;
    for (;;) {
        const uint32_t l = (pos << 1) + 1u;
        if (l >= k) {
            break;
        }
        uint32_t w = l;
        const uint32_t r = l + 1u;
        if (r < k && knn_is_better(hs[l], hi[l], hs[r], hi[r], is_min)) {
            w = r;
        }
        if (knn_is_better(sc, idx, hs[w], hi[w], is_min)) {
            hs[pos] = hs[w];
            hi[pos] = hi[w];
            pos = w;
        } else {
            break;
        }
    }
    hs[pos] = sc;
    hi[pos] = idx;
}

static void knn_heap_sort_out(const knn_heap *h, float *out_s, uint32_t *out_i)
{
    const uint32_t n = h->cnt;
    const uint32_t k = h->k;
    const int is_min = h->is_min;
    float ts[BM_KNN_MAX_TOPK];
    uint32_t ti[BM_KNN_MAX_TOPK];
    for (uint32_t u = 0u; u < n; u++) {
        ts[u] = h->s[u];
        ti[u] = h->i[u];
    }
    for (uint32_t u = 1u; u < n; u++) {
        const float sv = ts[u];
        const uint32_t iv = ti[u];
        uint32_t p = u;
        while (p > 0u && knn_is_better(sv, iv, ts[p - 1u], ti[p - 1u], is_min)) {
            ts[p] = ts[p - 1u];
            ti[p] = ti[p - 1u];
            p--;
        }
        ts[p] = sv;
        ti[p] = iv;
    }
    const float ws = knn_worst_score(is_min);
    for (uint32_t u = 0u; u < k; u++) {
        out_s[u] = u < n ? knn_canon_zero(ts[u]) : ws;
        out_i[u] = u < n ? ti[u] : UINT32_MAX;
    }
}

static void knn_sort_k_inplace(float *s, uint32_t *idx, uint32_t k, int is_min)
{
    for (uint32_t u = 1u; u < k; u++) {
        const float sv = knn_canon_zero(s[u]);
        const uint32_t iv = idx[u];
        uint32_t p = u;
        while (p > 0u && knn_is_better(sv, iv, s[p - 1u], idx[p - 1u], is_min)) {
            s[p] = s[p - 1u];
            idx[p] = idx[p - 1u];
            p--;
        }
        s[p] = sv;
        idx[p] = iv;
    }
    if (k > 0u) {
        s[0] = knn_canon_zero(s[0]);
    }
}

// ============================================================================
// Validation & Norm Precomputation
// ============================================================================

bm_status bm_knn_desc_check(const bm_knn_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->metric < BM_KNN_IP || desc->metric > BM_KNN_L2) {
        return BM_ERR_ARG;
    }
    if (desc->dtype < BM_KNN_F32 || desc->dtype > BM_KNN_F16) {
        return BM_ERR_ARG;
    }
    if (desc->dim == 0u || desc->db_count == 0u || desc->topk == 0u ||
        desc->topk > BM_KNN_MAX_TOPK || desc->topk > desc->db_count) {
        return BM_ERR_ARG;
    }
    const size_t eb = knn_elem_bytes(desc->dtype);
    if ((size_t)desc->db_count > SIZE_MAX / eb / (size_t)desc->dim) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static double row_norm2_f32(const float *v, uint32_t d)
{
    double sum = 0.0;
    uint32_t t = 0u;
    float64x2_t a0 = vdupq_n_f64(0.0);
    float64x2_t a1 = vdupq_n_f64(0.0);
    for (; t + 4u <= d; t += 4u) {
        const float32x4_t x = vld1q_f32(v + t);
        const float64x2_t lo = vcvt_f64_f32(vget_low_f32(x));
        const float64x2_t hi = vcvt_high_f64_f32(x);
        a0 = vfmaq_f64(a0, lo, lo);
        a1 = vfmaq_f64(a1, hi, hi);
    }
    sum = vaddvq_f64(vaddq_f64(a0, a1));
    for (; t < d; t++) {
        const double x = (double)v[t];
        sum += x * x;
    }
    return sum;
}

static double row_norm2_f16(const uint16_t *v, uint32_t d)
{
    const __fp16 *h = (const __fp16 *)v;
    double sum = 0.0;
    uint32_t t = 0u;
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    // For FP16, max finite^2 * 4096 fits in float32 easily, accumulate in
    // float64 chunks every 1024 elements for exact double accuracy.
    while (t + 8u <= d) {
        const uint32_t end = t + 1024u <= d ? t + 1024u : d;
        s0 = vdupq_n_f32(0.0f);
        s1 = vdupq_n_f32(0.0f);
        for (; t + 8u <= end; t += 8u) {
            const float16x8_t x = vld1q_f16(h + t);
            const float32x4_t lo = vcvt_f32_f16(vget_low_f16(x));
            const float32x4_t hi = vcvt_high_f32_f16(x);
            s0 = vfmaq_f32(s0, lo, lo);
            s1 = vfmaq_f32(s1, hi, hi);
        }
        const float32x4_t s = vaddq_f32(s0, s1);
        sum += (double)vgetq_lane_f32(s, 0) + (double)vgetq_lane_f32(s, 1) +
               (double)vgetq_lane_f32(s, 2) + (double)vgetq_lane_f32(s, 3);
    }
    for (; t < d; t++) {
        const double x = (double)h[t];
        sum += x * x;
    }
    return sum;
}

typedef struct norm_job {
    const void *mat;
    float *norms;
    float part_max[BM_SME_MAX_THREADS];
    uint32_t rows;
    uint32_t dim;
    bm_knn_dtype dtype;
    bm_knn_metric metric;
    uint32_t parts;
} norm_job;

static void norm_part(void *ctx, uint32_t tid)
{
    norm_job *j = ctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)tid * j->rows) / j->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)(tid + 1u) * j->rows) / j->parts);
    float mx = 0.0f;
    for (uint32_t r = r0; r < r1; r++) {
        const double n2 = j->dtype == BM_KNN_F16
                              ? row_norm2_f16((const uint16_t *)j->mat +
                                                  (size_t)r * j->dim,
                                              j->dim)
                              : row_norm2_f32((const float *)j->mat +
                                                  (size_t)r * j->dim,
                                              j->dim);
        if (j->metric == BM_KNN_COSINE) {
            j->norms[r] = n2 > 0.0 ? (float)(1.0 / sqrt(n2)) : 0.0f;
        } else {
            const float fn2 = (float)n2;
            j->norms[r] = fn2;
            if (fn2 > mx) {
                mx = fn2;
            }
        }
    }
    j->part_max[tid] = mx;
}

static float compute_norms(const void *mat, uint32_t rows, uint32_t dim,
                           bm_knn_dtype dtype, bm_knn_metric metric,
                           float *norms, uint32_t max_threads)
{
    uint32_t parts = max_threads > 0u ? max_threads : knn_pcores();
    if (parts > rows) {
        parts = rows;
    }
    if ((uint64_t)rows * (uint64_t)dim < 65536ull) {
        parts = 1u;
    }
    norm_job job = {
        .mat = mat,
        .norms = norms,
        .rows = rows,
        .dim = dim,
        .dtype = dtype,
        .metric = metric,
        .parts = parts,
    };
    if (parts <= 1u) {
        norm_part(&job, 0u);
    } else {
        bm_sme_pool_run(norm_part, &job, parts);
    }
    float mx = 0.0f;
    for (uint32_t p = 0u; p < parts; p++) {
        if (job.part_max[p] > mx) {
            mx = job.part_max[p];
        }
    }
    return mx;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_knn_create_borrowed(const bm_knn_desc *desc, const void *db,
                           const float *db_norms, float max_db_norm2,
                           uint32_t threads, bm_cpu_knn **out)
{
    if (out == NULL || db == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_knn_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (desc->metric != BM_KNN_IP && db_norms == NULL) {
        return BM_ERR_ARG;
    }
    bm_cpu_knn *idx = calloc(1u, sizeof *idx);
    if (idx == NULL) {
        return BM_ERR_MEMORY;
    }
    idx->desc = *desc;
    idx->threads = threads;
    idx->db = (void *)db;
    idx->db_norms = (float *)db_norms;
    idx->max_db_norm2 = max_db_norm2;
    idx->owns_db = 0;
    idx->owns_norms = 0;
    *out = idx;
    return BM_OK;
}

bm_status bm_cpu_knn_create(const bm_knn_desc *desc, const void *db,
                            uint32_t threads, bm_cpu_knn **out)
{
    if (out == NULL || db == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_knn_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bm_cpu_knn *idx = calloc(1u, sizeof *idx);
    if (idx == NULL) {
        return BM_ERR_MEMORY;
    }
    const size_t db_bytes =
        (size_t)desc->db_count * (size_t)desc->dim * knn_elem_bytes(desc->dtype);
    idx->db = knn_alloc128(db_bytes);
    if (idx->db == NULL) {
        free(idx);
        return BM_ERR_MEMORY;
    }
    memcpy(idx->db, db, db_bytes);
    idx->owns_db = 1;
    idx->desc = *desc;
    idx->threads = threads;

    if (desc->metric != BM_KNN_IP) {
        idx->db_norms = knn_alloc128((size_t)desc->db_count * sizeof(float));
        if (idx->db_norms == NULL) {
            free(idx->db);
            free(idx);
            return BM_ERR_MEMORY;
        }
        idx->owns_norms = 1;
        idx->max_db_norm2 = compute_norms(idx->db, desc->db_count, desc->dim,
                                          desc->dtype, desc->metric,
                                          idx->db_norms, threads);
    }
    *out = idx;
    return BM_OK;
}

void bm_cpu_knn_free(bm_cpu_knn *idx)
{
    if (idx == NULL) {
        return;
    }
    if (idx->owns_db) {
        free(idx->db);
    }
    if (idx->owns_norms) {
        free(idx->db_norms);
    }
    free(idx);
}

// ============================================================================
// Direct NEON Pairwise Distance / Dot Kernels (strict float32 accumulation)
// ============================================================================

static inline float neon_l2_direct_f32(const float *q, const float *d,
                                       uint32_t dim)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t t = 0u;
    for (; t + 16u <= dim; t += 16u) {
        const float32x4_t x0 = vsubq_f32(vld1q_f32(q + t), vld1q_f32(d + t));
        const float32x4_t x1 =
            vsubq_f32(vld1q_f32(q + t + 4u), vld1q_f32(d + t + 4u));
        const float32x4_t x2 =
            vsubq_f32(vld1q_f32(q + t + 8u), vld1q_f32(d + t + 8u));
        const float32x4_t x3 =
            vsubq_f32(vld1q_f32(q + t + 12u), vld1q_f32(d + t + 12u));
        a0 = vfmaq_f32(a0, x0, x0);
        a1 = vfmaq_f32(a1, x1, x1);
        a2 = vfmaq_f32(a2, x2, x2);
        a3 = vfmaq_f32(a3, x3, x3);
    }
    for (; t + 4u <= dim; t += 4u) {
        const float32x4_t x0 = vsubq_f32(vld1q_f32(q + t), vld1q_f32(d + t));
        a0 = vfmaq_f32(a0, x0, x0);
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; t < dim; t++) {
        const float diff = q[t] - d[t];
        sum = fmaf(diff, diff, sum);
    }
    return sum > 0.0f ? sum : 0.0f;
}

static inline float neon_l2_direct_f16(const uint16_t *qu, const uint16_t *du,
                                       uint32_t dim)
{
    const __fp16 *q = (const __fp16 *)qu;
    const __fp16 *d = (const __fp16 *)du;
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t t = 0u;
    for (; t + 16u <= dim; t += 16u) {
        const float16x8_t q0 = vld1q_f16(q + t);
        const float16x8_t d0 = vld1q_f16(d + t);
        const float16x8_t q1 = vld1q_f16(q + t + 8u);
        const float16x8_t d1 = vld1q_f16(d + t + 8u);
        const float32x4_t x0 =
            vsubq_f32(vcvt_f32_f16(vget_low_f16(q0)),
                      vcvt_f32_f16(vget_low_f16(d0)));
        const float32x4_t x1 =
            vsubq_f32(vcvt_high_f32_f16(q0), vcvt_high_f32_f16(d0));
        const float32x4_t x2 =
            vsubq_f32(vcvt_f32_f16(vget_low_f16(q1)),
                      vcvt_f32_f16(vget_low_f16(d1)));
        const float32x4_t x3 =
            vsubq_f32(vcvt_high_f32_f16(q1), vcvt_high_f32_f16(d1));
        a0 = vfmaq_f32(a0, x0, x0);
        a1 = vfmaq_f32(a1, x1, x1);
        a2 = vfmaq_f32(a2, x2, x2);
        a3 = vfmaq_f32(a3, x3, x3);
    }
    for (; t + 8u <= dim; t += 8u) {
        const float16x8_t q0 = vld1q_f16(q + t);
        const float16x8_t d0 = vld1q_f16(d + t);
        const float32x4_t x0 =
            vsubq_f32(vcvt_f32_f16(vget_low_f16(q0)),
                      vcvt_f32_f16(vget_low_f16(d0)));
        const float32x4_t x1 =
            vsubq_f32(vcvt_high_f32_f16(q0), vcvt_high_f32_f16(d0));
        a0 = vfmaq_f32(a0, x0, x0);
        a1 = vfmaq_f32(a1, x1, x1);
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; t < dim; t++) {
        const float diff = (float)q[t] - (float)d[t];
        sum = fmaf(diff, diff, sum);
    }
    return sum > 0.0f ? sum : 0.0f;
}

static inline float neon_dot_f32(const float *q, const float *d, uint32_t dim)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t t = 0u;
    for (; t + 16u <= dim; t += 16u) {
        a0 = vfmaq_f32(a0, vld1q_f32(q + t), vld1q_f32(d + t));
        a1 = vfmaq_f32(a1, vld1q_f32(q + t + 4u), vld1q_f32(d + t + 4u));
        a2 = vfmaq_f32(a2, vld1q_f32(q + t + 8u), vld1q_f32(d + t + 8u));
        a3 = vfmaq_f32(a3, vld1q_f32(q + t + 12u), vld1q_f32(d + t + 12u));
    }
    for (; t + 4u <= dim; t += 4u) {
        a0 = vfmaq_f32(a0, vld1q_f32(q + t), vld1q_f32(d + t));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; t < dim; t++) {
        sum = fmaf(q[t], d[t], sum);
    }
    return sum;
}

static inline float neon_dot_f16(const uint16_t *qu, const uint16_t *du,
                                 uint32_t dim)
{
    const __fp16 *q = (const __fp16 *)qu;
    const __fp16 *d = (const __fp16 *)du;
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t t = 0u;
    for (; t + 16u <= dim; t += 16u) {
        const float16x8_t q0 = vld1q_f16(q + t);
        const float16x8_t d0 = vld1q_f16(d + t);
        const float16x8_t q1 = vld1q_f16(q + t + 8u);
        const float16x8_t d1 = vld1q_f16(d + t + 8u);
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(q0)),
                       vcvt_f32_f16(vget_low_f16(d0)));
        a1 = vfmaq_f32(a1, vcvt_high_f32_f16(q0), vcvt_high_f32_f16(d0));
        a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(q1)),
                       vcvt_f32_f16(vget_low_f16(d1)));
        a3 = vfmaq_f32(a3, vcvt_high_f32_f16(q1), vcvt_high_f32_f16(d1));
    }
    for (; t + 8u <= dim; t += 8u) {
        const float16x8_t q0 = vld1q_f16(q + t);
        const float16x8_t d0 = vld1q_f16(d + t);
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(q0)),
                       vcvt_f32_f16(vget_low_f16(d0)));
        a1 = vfmaq_f32(a1, vcvt_high_f32_f16(q0), vcvt_high_f32_f16(d0));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; t < dim; t++) {
        sum = fmaf((float)q[t], (float)d[t], sum);
    }
    return sum;
}

// 4-DB-row streaming kernels for M == 1 (reuses Q in registers across 4 DB
// rows to saturate 10-core M4 Pro DRAM bandwidth at 225-245 GB/s).
static inline void neon_l2_1x4_f32(const float *q, const float *d0,
                                   const float *d1, const float *d2,
                                   const float *d3, uint32_t dim, float out[4])
{
    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
    uint32_t t = 0u;
    for (; t + 8u <= dim; t += 8u) {
        const float32x4_t ql = vld1q_f32(q + t);
        const float32x4_t qh = vld1q_f32(q + t + 4u);
        const float32x4_t x00 = vsubq_f32(ql, vld1q_f32(d0 + t));
        const float32x4_t x01 = vsubq_f32(qh, vld1q_f32(d0 + t + 4u));
        const float32x4_t x10 = vsubq_f32(ql, vld1q_f32(d1 + t));
        const float32x4_t x11 = vsubq_f32(qh, vld1q_f32(d1 + t + 4u));
        const float32x4_t x20 = vsubq_f32(ql, vld1q_f32(d2 + t));
        const float32x4_t x21 = vsubq_f32(qh, vld1q_f32(d2 + t + 4u));
        const float32x4_t x30 = vsubq_f32(ql, vld1q_f32(d3 + t));
        const float32x4_t x31 = vsubq_f32(qh, vld1q_f32(d3 + t + 4u));
        a00 = vfmaq_f32(a00, x00, x00);
        a01 = vfmaq_f32(a01, x01, x01);
        a10 = vfmaq_f32(a10, x10, x10);
        a11 = vfmaq_f32(a11, x11, x11);
        a20 = vfmaq_f32(a20, x20, x20);
        a21 = vfmaq_f32(a21, x21, x21);
        a30 = vfmaq_f32(a30, x30, x30);
        a31 = vfmaq_f32(a31, x31, x31);
    }
    float s0 = vaddvq_f32(vaddq_f32(a00, a01));
    float s1 = vaddvq_f32(vaddq_f32(a10, a11));
    float s2 = vaddvq_f32(vaddq_f32(a20, a21));
    float s3 = vaddvq_f32(vaddq_f32(a30, a31));
    for (; t < dim; t++) {
        const float qv = q[t];
        float x0 = qv - d0[t], x1 = qv - d1[t], x2 = qv - d2[t], x3 = qv - d3[t];
        s0 = fmaf(x0, x0, s0);
        s1 = fmaf(x1, x1, s1);
        s2 = fmaf(x2, x2, s2);
        s3 = fmaf(x3, x3, s3);
    }
    out[0] = s0 > 0.0f ? s0 : 0.0f;
    out[1] = s1 > 0.0f ? s1 : 0.0f;
    out[2] = s2 > 0.0f ? s2 : 0.0f;
    out[3] = s3 > 0.0f ? s3 : 0.0f;
}

static inline void neon_dot_1x4_f32(const float *q, const float *d0,
                                    const float *d1, const float *d2,
                                    const float *d3, uint32_t dim, float out[4])
{
    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
    uint32_t t = 0u;
    for (; t + 8u <= dim; t += 8u) {
        const float32x4_t ql = vld1q_f32(q + t);
        const float32x4_t qh = vld1q_f32(q + t + 4u);
        a00 = vfmaq_f32(a00, ql, vld1q_f32(d0 + t));
        a01 = vfmaq_f32(a01, qh, vld1q_f32(d0 + t + 4u));
        a10 = vfmaq_f32(a10, ql, vld1q_f32(d1 + t));
        a11 = vfmaq_f32(a11, qh, vld1q_f32(d1 + t + 4u));
        a20 = vfmaq_f32(a20, ql, vld1q_f32(d2 + t));
        a21 = vfmaq_f32(a21, qh, vld1q_f32(d2 + t + 4u));
        a30 = vfmaq_f32(a30, ql, vld1q_f32(d3 + t));
        a31 = vfmaq_f32(a31, qh, vld1q_f32(d3 + t + 4u));
    }
    float s0 = vaddvq_f32(vaddq_f32(a00, a01));
    float s1 = vaddvq_f32(vaddq_f32(a10, a11));
    float s2 = vaddvq_f32(vaddq_f32(a20, a21));
    float s3 = vaddvq_f32(vaddq_f32(a30, a31));
    for (; t < dim; t++) {
        const float qv = q[t];
        s0 = fmaf(qv, d0[t], s0);
        s1 = fmaf(qv, d1[t], s1);
        s2 = fmaf(qv, d2[t], s2);
        s3 = fmaf(qv, d3[t], s3);
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

static inline void neon_l2_1x4_f16(const uint16_t *qu, const uint16_t *du0,
                                   const uint16_t *du1, const uint16_t *du2,
                                   const uint16_t *du3, uint32_t dim,
                                   float out[4])
{
    const __fp16 *q = (const __fp16 *)qu;
    const __fp16 *d0 = (const __fp16 *)du0;
    const __fp16 *d1 = (const __fp16 *)du1;
    const __fp16 *d2 = (const __fp16 *)du2;
    const __fp16 *d3 = (const __fp16 *)du3;
    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
    uint32_t t = 0u;
    for (; t + 8u <= dim; t += 8u) {
        const float16x8_t qv = vld1q_f16(q + t);
        const float32x4_t ql = vcvt_f32_f16(vget_low_f16(qv));
        const float32x4_t qh = vcvt_high_f32_f16(qv);
        const float16x8_t v0 = vld1q_f16(d0 + t);
        const float16x8_t v1 = vld1q_f16(d1 + t);
        const float16x8_t v2 = vld1q_f16(d2 + t);
        const float16x8_t v3 = vld1q_f16(d3 + t);
        const float32x4_t x00 = vsubq_f32(ql, vcvt_f32_f16(vget_low_f16(v0)));
        const float32x4_t x01 = vsubq_f32(qh, vcvt_high_f32_f16(v0));
        const float32x4_t x10 = vsubq_f32(ql, vcvt_f32_f16(vget_low_f16(v1)));
        const float32x4_t x11 = vsubq_f32(qh, vcvt_high_f32_f16(v1));
        const float32x4_t x20 = vsubq_f32(ql, vcvt_f32_f16(vget_low_f16(v2)));
        const float32x4_t x21 = vsubq_f32(qh, vcvt_high_f32_f16(v2));
        const float32x4_t x30 = vsubq_f32(ql, vcvt_f32_f16(vget_low_f16(v3)));
        const float32x4_t x31 = vsubq_f32(qh, vcvt_high_f32_f16(v3));
        a00 = vfmaq_f32(a00, x00, x00);
        a01 = vfmaq_f32(a01, x01, x01);
        a10 = vfmaq_f32(a10, x10, x10);
        a11 = vfmaq_f32(a11, x11, x11);
        a20 = vfmaq_f32(a20, x20, x20);
        a21 = vfmaq_f32(a21, x21, x21);
        a30 = vfmaq_f32(a30, x30, x30);
        a31 = vfmaq_f32(a31, x31, x31);
    }
    float s0 = vaddvq_f32(vaddq_f32(a00, a01));
    float s1 = vaddvq_f32(vaddq_f32(a10, a11));
    float s2 = vaddvq_f32(vaddq_f32(a20, a21));
    float s3 = vaddvq_f32(vaddq_f32(a30, a31));
    for (; t < dim; t++) {
        const float qv = (float)q[t];
        float x0 = qv - (float)d0[t], x1 = qv - (float)d1[t];
        float x2 = qv - (float)d2[t], x3 = qv - (float)d3[t];
        s0 = fmaf(x0, x0, s0);
        s1 = fmaf(x1, x1, s1);
        s2 = fmaf(x2, x2, s2);
        s3 = fmaf(x3, x3, s3);
    }
    out[0] = s0 > 0.0f ? s0 : 0.0f;
    out[1] = s1 > 0.0f ? s1 : 0.0f;
    out[2] = s2 > 0.0f ? s2 : 0.0f;
    out[3] = s3 > 0.0f ? s3 : 0.0f;
}

static inline void neon_dot_1x4_f16(const uint16_t *qu, const uint16_t *du0,
                                    const uint16_t *du1, const uint16_t *du2,
                                    const uint16_t *du3, uint32_t dim,
                                    float out[4])
{
    const __fp16 *q = (const __fp16 *)qu;
    const __fp16 *d0 = (const __fp16 *)du0;
    const __fp16 *d1 = (const __fp16 *)du1;
    const __fp16 *d2 = (const __fp16 *)du2;
    const __fp16 *d3 = (const __fp16 *)du3;
    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
    uint32_t t = 0u;
    for (; t + 8u <= dim; t += 8u) {
        const float16x8_t qv = vld1q_f16(q + t);
        const float32x4_t ql = vcvt_f32_f16(vget_low_f16(qv));
        const float32x4_t qh = vcvt_high_f32_f16(qv);
        const float16x8_t v0 = vld1q_f16(d0 + t);
        const float16x8_t v1 = vld1q_f16(d1 + t);
        const float16x8_t v2 = vld1q_f16(d2 + t);
        const float16x8_t v3 = vld1q_f16(d3 + t);
        a00 = vfmaq_f32(a00, ql, vcvt_f32_f16(vget_low_f16(v0)));
        a01 = vfmaq_f32(a01, qh, vcvt_high_f32_f16(v0));
        a10 = vfmaq_f32(a10, ql, vcvt_f32_f16(vget_low_f16(v1)));
        a11 = vfmaq_f32(a11, qh, vcvt_high_f32_f16(v1));
        a20 = vfmaq_f32(a20, ql, vcvt_f32_f16(vget_low_f16(v2)));
        a21 = vfmaq_f32(a21, qh, vcvt_high_f32_f16(v2));
        a30 = vfmaq_f32(a30, ql, vcvt_f32_f16(vget_low_f16(v3)));
        a31 = vfmaq_f32(a31, qh, vcvt_high_f32_f16(v3));
    }
    float s0 = vaddvq_f32(vaddq_f32(a00, a01));
    float s1 = vaddvq_f32(vaddq_f32(a10, a11));
    float s2 = vaddvq_f32(vaddq_f32(a20, a21));
    float s3 = vaddvq_f32(vaddq_f32(a30, a31));
    for (; t < dim; t++) {
        const float qv = (float)q[t];
        s0 = fmaf(qv, (float)d0[t], s0);
        s1 = fmaf(qv, (float)d1[t], s1);
        s2 = fmaf(qv, (float)d2[t], s2);
        s3 = fmaf(qv, (float)d3[t], s3);
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

// ============================================================================
// Path 1: 10-Core Normal-Mode NEON Streaming Top-K (M=1..4 & fallback)
// ============================================================================

typedef struct neon_stream_job {
    const bm_cpu_knn *idx;
    const void *queries;
    const float *q_norms;
    uint32_t m;
    uint32_t db_start;
    uint32_t db_count;
    uint32_t topk;
    uint32_t parts;
    float *part_s;
    uint32_t *part_i;
} neon_stream_job;

static void neon_stream_part(void *ctx, uint32_t tid)
{
    const neon_stream_job *job = ctx;
    const bm_cpu_knn *idx = job->idx;
    const uint32_t m = job->m;
    const uint32_t dim = idx->desc.dim;
    const uint32_t k = job->topk;
    const bm_knn_metric metric = idx->desc.metric;
    const bm_knn_dtype dt = idx->desc.dtype;
    const int is_min = (metric == BM_KNN_L2);

    const uint32_t off0 =
        (uint32_t)(((uint64_t)tid * job->db_count) / job->parts);
    const uint32_t off1 =
        (uint32_t)(((uint64_t)(tid + 1u) * job->db_count) / job->parts);
    const uint32_t j0 = job->db_start + off0;
    const uint32_t j1 = job->db_start + off1;

    float *ps = job->part_s + (size_t)tid * m * k;
    uint32_t *pi = job->part_i + (size_t)tid * m * k;

    knn_heap stack_h[8];
    knn_heap *heaps = stack_h;
    if (m > 8u) {
        heaps = malloc((size_t)m * sizeof(knn_heap));
        if (heaps == NULL) {
            return;
        }
    }
    for (uint32_t r = 0u; r < m; r++) {
        knn_heap_init(&heaps[r], ps + (size_t)r * k, pi + (size_t)r * k, k,
                      is_min);
    }

    if (m == 1u) {
        knn_heap *h = &heaps[0];
        const float qn = job->q_norms != NULL ? job->q_norms[0] : 0.0f;
        uint32_t j = j0;
        if (dt == BM_KNN_F32) {
            const float *q = (const float *)job->queries;
            const float *db = (const float *)idx->db;
            if (dim < 1024u) {
                for (; j + 4u <= j1; j += 4u) {
                    float v[4];
                    const float *d0 = db + (size_t)(j + 0u) * dim;
                    const float *d1 = db + (size_t)(j + 1u) * dim;
                    const float *d2 = db + (size_t)(j + 2u) * dim;
                    const float *d3 = db + (size_t)(j + 3u) * dim;
                    if (metric == BM_KNN_L2) {
                        neon_l2_1x4_f32(q, d0, d1, d2, d3, dim, v);
                    } else {
                        neon_dot_1x4_f32(q, d0, d1, d2, d3, dim, v);
                        if (metric == BM_KNN_COSINE) {
                            for (uint32_t u = 0u; u < 4u; u++) {
                                const float dn = idx->db_norms[j + u];
                                v[u] = (qn == 0.0f || dn == 0.0f)
                                           ? 0.0f
                                           : (v[u] * qn) * dn;
                            }
                        }
                    }
                    for (uint32_t u = 0u; u < 4u; u++) {
                        knn_heap_push(h, v[u], j + u);
                    }
                }
            }
            for (; j < j1; j++) {
                const float *dj = db + (size_t)j * dim;
                float s;
                if (metric == BM_KNN_L2) {
                    s = neon_l2_direct_f32(q, dj, dim);
                } else {
                    s = neon_dot_f32(q, dj, dim);
                    if (metric == BM_KNN_COSINE) {
                        const float dn = idx->db_norms[j];
                        s = (qn == 0.0f || dn == 0.0f) ? 0.0f : (s * qn) * dn;
                    }
                }
                knn_heap_push(h, s, j);
            }
        } else {
            const uint16_t *q = (const uint16_t *)job->queries;
            const uint16_t *db = (const uint16_t *)idx->db;
            if (dim < 2048u) {
                for (; j + 4u <= j1; j += 4u) {
                    float v[4];
                    const uint16_t *d0 = db + (size_t)(j + 0u) * dim;
                    const uint16_t *d1 = db + (size_t)(j + 1u) * dim;
                    const uint16_t *d2 = db + (size_t)(j + 2u) * dim;
                    const uint16_t *d3 = db + (size_t)(j + 3u) * dim;
                    if (metric == BM_KNN_L2) {
                        neon_l2_1x4_f16(q, d0, d1, d2, d3, dim, v);
                    } else {
                        neon_dot_1x4_f16(q, d0, d1, d2, d3, dim, v);
                        if (metric == BM_KNN_COSINE) {
                            for (uint32_t u = 0u; u < 4u; u++) {
                                const float dn = idx->db_norms[j + u];
                                v[u] = (qn == 0.0f || dn == 0.0f)
                                           ? 0.0f
                                           : (v[u] * qn) * dn;
                            }
                        }
                    }
                    for (uint32_t u = 0u; u < 4u; u++) {
                        knn_heap_push(h, v[u], j + u);
                    }
                }
            }
            for (; j < j1; j++) {
                const uint16_t *dj = db + (size_t)j * dim;
                float s;
                if (metric == BM_KNN_L2) {
                    s = neon_l2_direct_f16(q, dj, dim);
                } else {
                    s = neon_dot_f16(q, dj, dim);
                    if (metric == BM_KNN_COSINE) {
                        const float dn = idx->db_norms[j];
                        s = (qn == 0.0f || dn == 0.0f) ? 0.0f : (s * qn) * dn;
                    }
                }
                knn_heap_push(h, s, j);
            }
        }
    } else if (dt == BM_KNN_F32) {
        const float *q = (const float *)job->queries;
        const float *db = (const float *)idx->db;
        for (uint32_t j = j0; j < j1; j++) {
            const float *dj = db + (size_t)j * dim;
            const float dn =
                metric == BM_KNN_COSINE ? idx->db_norms[j] : 0.0f;
            for (uint32_t r = 0u; r < m; r++) {
                const float *qr = q + (size_t)r * dim;
                float s;
                if (metric == BM_KNN_L2) {
                    s = neon_l2_direct_f32(qr, dj, dim);
                } else {
                    s = neon_dot_f32(qr, dj, dim);
                    if (metric == BM_KNN_COSINE) {
                        const float qn = job->q_norms[r];
                        s = (qn == 0.0f || dn == 0.0f) ? 0.0f : (s * qn) * dn;
                    }
                }
                knn_heap_push(&heaps[r], s, j);
            }
        }
    } else {
        const uint16_t *q = (const uint16_t *)job->queries;
        const uint16_t *db = (const uint16_t *)idx->db;
        for (uint32_t j = j0; j < j1; j++) {
            const uint16_t *dj = db + (size_t)j * dim;
            const float dn =
                metric == BM_KNN_COSINE ? idx->db_norms[j] : 0.0f;
            for (uint32_t r = 0u; r < m; r++) {
                const uint16_t *qr = q + (size_t)r * dim;
                float s;
                if (metric == BM_KNN_L2) {
                    s = neon_l2_direct_f16(qr, dj, dim);
                } else {
                    s = neon_dot_f16(qr, dj, dim);
                    if (metric == BM_KNN_COSINE) {
                        const float qn = job->q_norms[r];
                        s = (qn == 0.0f || dn == 0.0f) ? 0.0f : (s * qn) * dn;
                    }
                }
                knn_heap_push(&heaps[r], s, j);
            }
        }
    }

    if (heaps != stack_h) {
        free(heaps);
    }
}

static bm_status run_neon_streaming(const bm_cpu_knn *idx, uint32_t m,
                                    const void *queries, const float *q_norms,
                                    uint32_t db_start, uint32_t db_count,
                                    uint32_t topk, float *scores_out,
                                    uint32_t *indices_out)
{
    uint32_t parts = idx->threads > 0u ? idx->threads : knn_pcores();
    if (parts > db_count) {
        parts = db_count;
    }
    const uint64_t work_bytes = (uint64_t)m * (uint64_t)db_count *
                                (uint64_t)idx->desc.dim *
                                knn_elem_bytes(idx->desc.dtype);
    if (work_bytes < 65536ull) {
        parts = 1u;
    }

    const size_t part_elems = (size_t)parts * m * topk;
    float *part_s = knn_alloc128(part_elems * sizeof(float));
    uint32_t *part_i = knn_alloc128(part_elems * sizeof(uint32_t));
    if (part_s == NULL || part_i == NULL) {
        free(part_s);
        free(part_i);
        return BM_ERR_MEMORY;
    }

    neon_stream_job job = {
        .idx = idx,
        .queries = queries,
        .q_norms = q_norms,
        .m = m,
        .db_start = db_start,
        .db_count = db_count,
        .topk = topk,
        .parts = parts,
        .part_s = part_s,
        .part_i = part_i,
    };

    if (parts == 1u) {
        neon_stream_part(&job, 0u);
    } else {
        pthread_override_t ov = pthread_override_qos_class_start_np(
            pthread_self(), QOS_CLASS_USER_INTERACTIVE, 0);
        bm_sme_pool_run(neon_stream_part, &job, parts);
        if (ov != NULL) {
            pthread_override_qos_class_end_np(ov);
        }
    }

    const int is_min = (idx->desc.metric == BM_KNN_L2);
    float ms[BM_KNN_MAX_TOPK];
    uint32_t mi[BM_KNN_MAX_TOPK];
    for (uint32_t r = 0u; r < m; r++) {
        knn_heap mh;
        knn_heap_init(&mh, ms, mi, topk, is_min);
        for (uint32_t p = 0u; p < parts; p++) {
            const float *ps = part_s + ((size_t)p * m + r) * topk;
            const uint32_t *pi = part_i + ((size_t)p * m + r) * topk;
            for (uint32_t u = 0u; u < topk; u++) {
                if (pi[u] != UINT32_MAX) {
                    knn_heap_push(&mh, ps[u], pi[u]);
                }
            }
        }
        knn_heap_sort_out(&mh, scores_out + (size_t)r * topk,
                          indices_out + (size_t)r * topk);
    }

    free(part_s);
    free(part_i);
    return BM_OK;
}

// ============================================================================
// Normal-Mode NEON Packers (Rows [rows, kc] -> Transposed FMOPA Panels)
// ============================================================================

static inline void neon_trn4x4_f32(float32x4_t r0, float32x4_t r1,
                                   float32x4_t r2, float32x4_t r3, float *out,
                                   size_t width, size_t g)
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

static void pack_rows_neon_f32(const float *src, size_t ld, size_t rows,
                               size_t p0, size_t kc, size_t width, float *out)
{
    for (size_t rb = 0u; rb < rows; rb += width) {
        const size_t vr = rows - rb < width ? rows - rb : width;
        const float *base = src + rb * ld + p0;
        float *dst_blk = out + rb * kc;
        size_t q = 0u;
        if (vr == width) {
            for (; q + 32u <= kc; q += 32u) {
                const int pf = q + KNN_PREFETCH_F32 < kc;
                float *dst = dst_blk + q * width;
                for (size_t g = 0u; g < width; g += 4u) {
                    const float *s0 = base + (g + 0u) * ld + q;
                    const float *s1 = base + (g + 1u) * ld + q;
                    const float *s2 = base + (g + 2u) * ld + q;
                    const float *s3 = base + (g + 3u) * ld + q;
                    if (pf) {
                        __builtin_prefetch(s0 + KNN_PREFETCH_F32);
                        __builtin_prefetch(s1 + KNN_PREFETCH_F32);
                        __builtin_prefetch(s2 + KNN_PREFETCH_F32);
                        __builtin_prefetch(s3 + KNN_PREFETCH_F32);
                    }
                    for (size_t u = 0u; u < 32u; u += 4u) {
                        neon_trn4x4_f32(vld1q_f32(s0 + u), vld1q_f32(s1 + u),
                                        vld1q_f32(s2 + u), vld1q_f32(s3 + u),
                                        dst + u * width, width, g);
                    }
                }
            }
            for (; q + 4u <= kc; q += 4u) {
                float *dst = dst_blk + q * width;
                for (size_t g = 0u; g < width; g += 4u) {
                    const float *s0 = base + (g + 0u) * ld + q;
                    const float *s1 = base + (g + 1u) * ld + q;
                    const float *s2 = base + (g + 2u) * ld + q;
                    const float *s3 = base + (g + 3u) * ld + q;
                    neon_trn4x4_f32(vld1q_f32(s0), vld1q_f32(s1), vld1q_f32(s2),
                                    vld1q_f32(s3), dst, width, g);
                }
            }
            for (; q < kc; q++) {
                float *dst = dst_blk + q * width;
                for (size_t r = 0u; r < width; r++) {
                    dst[r] = base[r * ld + q];
                }
            }
        } else {
            for (; q + 4u <= kc; q += 4u) {
                float *dst = dst_blk + q * width;
                size_t g = 0u;
                for (; g + 4u <= vr; g += 4u) {
                    const float *s0 = base + (g + 0u) * ld + q;
                    const float *s1 = base + (g + 1u) * ld + q;
                    const float *s2 = base + (g + 2u) * ld + q;
                    const float *s3 = base + (g + 3u) * ld + q;
                    neon_trn4x4_f32(vld1q_f32(s0), vld1q_f32(s1), vld1q_f32(s2),
                                    vld1q_f32(s3), dst, width, g);
                }
                for (size_t c = 0u; c < 4u; c++) {
                    float *drow = dst + c * width;
                    for (size_t r = g; r < vr; r++) {
                        drow[r] = base[r * ld + q + c];
                    }
                    for (size_t r = vr; r < width; r++) {
                        drow[r] = 0.0f;
                    }
                }
            }
            for (; q < kc; q++) {
                float *dst = dst_blk + q * width;
                for (size_t r = 0u; r < vr; r++) {
                    dst[r] = base[r * ld + q];
                }
                for (size_t r = vr; r < width; r++) {
                    dst[r] = 0.0f;
                }
            }
        }
    }
}

static inline void neon_trn4x4_u32_f16(uint32x4_t r0, uint32x4_t r1,
                                       uint32x4_t r2, uint32x4_t r3,
                                       uint16_t *out, size_t width, size_t g)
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
    const size_t w2 = 2u * width;
    vst1q_u16(out + 0u * w2 + 2u * g, vreinterpretq_u16_u32(c0));
    vst1q_u16(out + 1u * w2 + 2u * g, vreinterpretq_u16_u32(c1));
    vst1q_u16(out + 2u * w2 + 2u * g, vreinterpretq_u16_u32(c2));
    vst1q_u16(out + 3u * w2 + 2u * g, vreinterpretq_u16_u32(c3));
}

static inline uint32x4_t load_h16_pairs4(const uint16_t *p)
{
    return vreinterpretq_u32_u16(vld1q_u16(p));
}

static void pack_rows_neon_f16(const uint16_t *src, size_t ld, size_t rows,
                               size_t p0, size_t kc, size_t width,
                               uint16_t *out)
{
    const size_t kcp = (kc + 1u) / 2u;
    const size_t kcp_even = kc / 2u;
    const size_t w2 = 2u * width;
    for (size_t rb = 0u; rb < rows; rb += width) {
        const size_t vr = rows - rb < width ? rows - rb : width;
        const uint16_t *base = src + rb * ld + p0;
        uint16_t *dst_blk = out + rb * (2u * kcp);
        size_t q = 0u;
        if (vr == width) {
            for (; q + 32u <= kcp_even; q += 32u) {
                const int pf = 2u * q + KNN_PREFETCH_F16 < kc;
                uint16_t *dst = dst_blk + q * w2;
                for (size_t g = 0u; g < width; g += 4u) {
                    const uint16_t *s0 = base + (g + 0u) * ld + 2u * q;
                    const uint16_t *s1 = base + (g + 1u) * ld + 2u * q;
                    const uint16_t *s2 = base + (g + 2u) * ld + 2u * q;
                    const uint16_t *s3 = base + (g + 3u) * ld + 2u * q;
                    if (pf) {
                        __builtin_prefetch(s0 + KNN_PREFETCH_F16);
                        __builtin_prefetch(s1 + KNN_PREFETCH_F16);
                        __builtin_prefetch(s2 + KNN_PREFETCH_F16);
                        __builtin_prefetch(s3 + KNN_PREFETCH_F16);
                    }
                    for (size_t u = 0u; u < 32u; u += 4u) {
                        neon_trn4x4_u32_f16(
                            load_h16_pairs4(s0 + 2u * u),
                            load_h16_pairs4(s1 + 2u * u),
                            load_h16_pairs4(s2 + 2u * u),
                            load_h16_pairs4(s3 + 2u * u), dst + u * w2, width,
                            g);
                    }
                }
            }
            for (; q + 4u <= kcp_even; q += 4u) {
                uint16_t *dst = dst_blk + q * w2;
                for (size_t g = 0u; g < width; g += 4u) {
                    const uint16_t *s0 = base + (g + 0u) * ld + 2u * q;
                    const uint16_t *s1 = base + (g + 1u) * ld + 2u * q;
                    const uint16_t *s2 = base + (g + 2u) * ld + 2u * q;
                    const uint16_t *s3 = base + (g + 3u) * ld + 2u * q;
                    neon_trn4x4_u32_f16(load_h16_pairs4(s0),
                                        load_h16_pairs4(s1),
                                        load_h16_pairs4(s2),
                                        load_h16_pairs4(s3), dst, width, g);
                }
            }
            for (; q < kcp_even; q++) {
                uint16_t *dst = dst_blk + q * w2;
                for (size_t r = 0u; r < width; r++) {
                    dst[2u * r + 0u] = base[r * ld + 2u * q + 0u];
                    dst[2u * r + 1u] = base[r * ld + 2u * q + 1u];
                }
            }
        } else {
            for (; q + 4u <= kcp_even; q += 4u) {
                uint16_t *dst = dst_blk + q * w2;
                size_t g = 0u;
                for (; g + 4u <= vr; g += 4u) {
                    const uint16_t *s0 = base + (g + 0u) * ld + 2u * q;
                    const uint16_t *s1 = base + (g + 1u) * ld + 2u * q;
                    const uint16_t *s2 = base + (g + 2u) * ld + 2u * q;
                    const uint16_t *s3 = base + (g + 3u) * ld + 2u * q;
                    neon_trn4x4_u32_f16(load_h16_pairs4(s0),
                                        load_h16_pairs4(s1),
                                        load_h16_pairs4(s2),
                                        load_h16_pairs4(s3), dst, width, g);
                }
                for (size_t c = 0u; c < 4u; c++) {
                    uint16_t *drow = dst + c * w2;
                    for (size_t r = g; r < vr; r++) {
                        drow[2u * r + 0u] = base[r * ld + 2u * (q + c) + 0u];
                        drow[2u * r + 1u] = base[r * ld + 2u * (q + c) + 1u];
                    }
                    for (size_t r = vr; r < width; r++) {
                        drow[2u * r + 0u] = 0u;
                        drow[2u * r + 1u] = 0u;
                    }
                }
            }
            for (; q < kcp_even; q++) {
                uint16_t *dst = dst_blk + q * w2;
                for (size_t r = 0u; r < vr; r++) {
                    dst[2u * r + 0u] = base[r * ld + 2u * q + 0u];
                    dst[2u * r + 1u] = base[r * ld + 2u * q + 1u];
                }
                for (size_t r = vr; r < width; r++) {
                    dst[2u * r + 0u] = 0u;
                    dst[2u * r + 1u] = 0u;
                }
            }
        }
        if ((kc & 1u) != 0u) {
            uint16_t *tail = dst_blk + kcp_even * w2;
            for (size_t r = 0u; r < vr; r++) {
                tail[2u * r + 0u] = base[r * ld + kc - 1u];
                tail[2u * r + 1u] = 0u;
            }
            for (size_t r = vr; r < width; r++) {
                tail[2u * r + 0u] = 0u;
                tail[2u * r + 1u] = 0u;
            }
        }
    }
}

// ============================================================================
// Streaming-Mode SME2 FMOPA Micro-Kernels (FP32 & FP16->FP32 widening)
// Strictly __arm_locally_streaming / __arm_streaming — ZERO SVE outside!
// ============================================================================

static inline __attribute__((always_inline)) void
sme_sq_f32_blk(const float *ap, const float *bp, float *c, size_t ldc,
               uint32_t rows, size_t cols, size_t kc, int load_acc)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const svbool_t on0 = svwhilelt_b32_u64(0u, cols);
    const svbool_t on1 = svwhilelt_b32_u64(KNN_TILE, cols);

    if (load_acc) {
        if (rows < KNN_SQUARE) {
            svzero_za();
        }
        const uint32_t top = rows < KNN_TILE ? rows : KNN_TILE;
        for (uint32_t r = 0u; r < top; r++) {
            const float *row = c + (size_t)r * ldc;
            svld1_hor_za32(0, r, on0, row);
            svld1_hor_za32(1, r, on1, row + KNN_TILE);
        }
        for (uint32_t r = KNN_TILE; r < rows; r++) {
            const float *row = c + (size_t)r * ldc;
            svld1_hor_za32(2, r - KNN_TILE, on0, row);
            svld1_hor_za32(3, r - KNN_TILE, on1, row + KNN_TILE);
        }
    } else {
        svzero_za();
    }

    size_t q = 0u;
    if (kc >= 4u) {
        svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
        svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
        for (; q + 6u <= kc; q += 4u) {
            const svfloat32x4_t zn1 =
                svld1_f32_x4(full, ap + (q + 2u) * KNN_SQUARE);
            const svfloat32x4_t zm1 =
                svld1_f32_x4(full, bp + (q + 2u) * KNN_SQUARE);
            svmopa_za32_f32_m(0, all, all, svget4(zn0, 0), svget4(zm0, 0));
            svmopa_za32_f32_m(1, all, all, svget4(zn0, 0), svget4(zm0, 1));
            svmopa_za32_f32_m(2, all, all, svget4(zn0, 1), svget4(zm0, 0));
            svmopa_za32_f32_m(3, all, all, svget4(zn0, 1), svget4(zm0, 1));
            svmopa_za32_f32_m(0, all, all, svget4(zn0, 2), svget4(zm0, 2));
            svmopa_za32_f32_m(1, all, all, svget4(zn0, 2), svget4(zm0, 3));
            svmopa_za32_f32_m(2, all, all, svget4(zn0, 3), svget4(zm0, 2));
            svmopa_za32_f32_m(3, all, all, svget4(zn0, 3), svget4(zm0, 3));
            zn0 = svld1_f32_x4(full, ap + (q + 4u) * KNN_SQUARE);
            zm0 = svld1_f32_x4(full, bp + (q + 4u) * KNN_SQUARE);
            svmopa_za32_f32_m(0, all, all, svget4(zn1, 0), svget4(zm1, 0));
            svmopa_za32_f32_m(1, all, all, svget4(zn1, 0), svget4(zm1, 1));
            svmopa_za32_f32_m(2, all, all, svget4(zn1, 1), svget4(zm1, 0));
            svmopa_za32_f32_m(3, all, all, svget4(zn1, 1), svget4(zm1, 1));
            svmopa_za32_f32_m(0, all, all, svget4(zn1, 2), svget4(zm1, 2));
            svmopa_za32_f32_m(1, all, all, svget4(zn1, 2), svget4(zm1, 3));
            svmopa_za32_f32_m(2, all, all, svget4(zn1, 3), svget4(zm1, 2));
            svmopa_za32_f32_m(3, all, all, svget4(zn1, 3), svget4(zm1, 3));
        }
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
    for (; q < kc; q++) {
        const svfloat32x2_t a0 = svld1_f32_x2(full, ap + q * KNN_SQUARE);
        const svfloat32x2_t b0 = svld1_f32_x2(full, bp + q * KNN_SQUARE);
        svmopa_za32_f32_m(0, all, all, svget2(a0, 0), svget2(b0, 0));
        svmopa_za32_f32_m(1, all, all, svget2(a0, 0), svget2(b0, 1));
        svmopa_za32_f32_m(2, all, all, svget2(a0, 1), svget2(b0, 0));
        svmopa_za32_f32_m(3, all, all, svget2(a0, 1), svget2(b0, 1));
    }

    const uint32_t top = rows < KNN_TILE ? rows : KNN_TILE;
    for (uint32_t r = 0u; r < top; r++) {
        float *row = c + (size_t)r * ldc;
        svst1_hor_za32(0, r, on0, row);
        svst1_hor_za32(1, r, on1, row + KNN_TILE);
    }
    for (uint32_t r = KNN_TILE; r < rows; r++) {
        float *row = c + (size_t)r * ldc;
        svst1_hor_za32(2, r - KNN_TILE, on0, row);
        svst1_hor_za32(3, r - KNN_TILE, on1, row + KNN_TILE);
    }
}

__arm_locally_streaming __arm_new("za") static void
sme_drain_sq_f32(const float *ap, const float *bp, float *c, size_t ldc,
                 uint32_t rows, size_t cols, size_t kc, int load_acc)
{
    for (size_t j = 0u; j < cols; j += KNN_SQUARE) {
        sme_sq_f32_blk(ap, bp + j * kc, c + j, ldc, rows, cols - j, kc,
                       load_acc);
    }
}

static inline __attribute__((always_inline)) void
sme_sq_f16_blk(const uint16_t *ap, const uint16_t *bp, float *c, size_t ldc,
               uint32_t rows, size_t cols, size_t kcp, int load_acc)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t on0 = svwhilelt_b32_u64(0u, cols);
    const svbool_t on1 = svwhilelt_b32_u64(KNN_TILE, cols);
    const float16_t *ah = (const float16_t *)ap;
    const float16_t *bh = (const float16_t *)bp;
    const size_t stride = 2u * KNN_SQUARE;

    if (load_acc) {
        if (rows < KNN_SQUARE) {
            svzero_za();
        }
        const uint32_t top = rows < KNN_TILE ? rows : KNN_TILE;
        for (uint32_t r = 0u; r < top; r++) {
            const float *row = c + (size_t)r * ldc;
            svld1_hor_za32(0, r, on0, row);
            svld1_hor_za32(1, r, on1, row + KNN_TILE);
        }
        for (uint32_t r = KNN_TILE; r < rows; r++) {
            const float *row = c + (size_t)r * ldc;
            svld1_hor_za32(2, r - KNN_TILE, on0, row);
            svld1_hor_za32(3, r - KNN_TILE, on1, row + KNN_TILE);
        }
    } else {
        svzero_za();
    }

    size_t q = 0u;
    if (kcp >= 4u) {
        svfloat16x4_t zn0 = svld1_f16_x4(full16, ah);
        svfloat16x4_t zm0 = svld1_f16_x4(full16, bh);
        for (; q + 6u <= kcp; q += 4u) {
            const svfloat16x4_t zn1 =
                svld1_f16_x4(full16, ah + (q + 2u) * stride);
            const svfloat16x4_t zm1 =
                svld1_f16_x4(full16, bh + (q + 2u) * stride);
            svmopa_za32_f16_m(0, all16, all16, svget4(zn0, 0), svget4(zm0, 0));
            svmopa_za32_f16_m(1, all16, all16, svget4(zn0, 0), svget4(zm0, 1));
            svmopa_za32_f16_m(2, all16, all16, svget4(zn0, 1), svget4(zm0, 0));
            svmopa_za32_f16_m(3, all16, all16, svget4(zn0, 1), svget4(zm0, 1));
            svmopa_za32_f16_m(0, all16, all16, svget4(zn0, 2), svget4(zm0, 2));
            svmopa_za32_f16_m(1, all16, all16, svget4(zn0, 2), svget4(zm0, 3));
            svmopa_za32_f16_m(2, all16, all16, svget4(zn0, 3), svget4(zm0, 2));
            svmopa_za32_f16_m(3, all16, all16, svget4(zn0, 3), svget4(zm0, 3));
            zn0 = svld1_f16_x4(full16, ah + (q + 4u) * stride);
            zm0 = svld1_f16_x4(full16, bh + (q + 4u) * stride);
            svmopa_za32_f16_m(0, all16, all16, svget4(zn1, 0), svget4(zm1, 0));
            svmopa_za32_f16_m(1, all16, all16, svget4(zn1, 0), svget4(zm1, 1));
            svmopa_za32_f16_m(2, all16, all16, svget4(zn1, 1), svget4(zm1, 0));
            svmopa_za32_f16_m(3, all16, all16, svget4(zn1, 1), svget4(zm1, 1));
            svmopa_za32_f16_m(0, all16, all16, svget4(zn1, 2), svget4(zm1, 2));
            svmopa_za32_f16_m(1, all16, all16, svget4(zn1, 2), svget4(zm1, 3));
            svmopa_za32_f16_m(2, all16, all16, svget4(zn1, 3), svget4(zm1, 2));
            svmopa_za32_f16_m(3, all16, all16, svget4(zn1, 3), svget4(zm1, 3));
        }
        svmopa_za32_f16_m(0, all16, all16, svget4(zn0, 0), svget4(zm0, 0));
        svmopa_za32_f16_m(1, all16, all16, svget4(zn0, 0), svget4(zm0, 1));
        svmopa_za32_f16_m(2, all16, all16, svget4(zn0, 1), svget4(zm0, 0));
        svmopa_za32_f16_m(3, all16, all16, svget4(zn0, 1), svget4(zm0, 1));
        svmopa_za32_f16_m(0, all16, all16, svget4(zn0, 2), svget4(zm0, 2));
        svmopa_za32_f16_m(1, all16, all16, svget4(zn0, 2), svget4(zm0, 3));
        svmopa_za32_f16_m(2, all16, all16, svget4(zn0, 3), svget4(zm0, 2));
        svmopa_za32_f16_m(3, all16, all16, svget4(zn0, 3), svget4(zm0, 3));
        q += 2u;
    }
    for (; q < kcp; q++) {
        const svfloat16x2_t a0 = svld1_f16_x2(full16, ah + q * stride);
        const svfloat16x2_t b0 = svld1_f16_x2(full16, bh + q * stride);
        svmopa_za32_f16_m(0, all16, all16, svget2(a0, 0), svget2(b0, 0));
        svmopa_za32_f16_m(1, all16, all16, svget2(a0, 0), svget2(b0, 1));
        svmopa_za32_f16_m(2, all16, all16, svget2(a0, 1), svget2(b0, 0));
        svmopa_za32_f16_m(3, all16, all16, svget2(a0, 1), svget2(b0, 1));
    }

    const uint32_t top = rows < KNN_TILE ? rows : KNN_TILE;
    for (uint32_t r = 0u; r < top; r++) {
        float *row = c + (size_t)r * ldc;
        svst1_hor_za32(0, r, on0, row);
        svst1_hor_za32(1, r, on1, row + KNN_TILE);
    }
    for (uint32_t r = KNN_TILE; r < rows; r++) {
        float *row = c + (size_t)r * ldc;
        svst1_hor_za32(2, r - KNN_TILE, on0, row);
        svst1_hor_za32(3, r - KNN_TILE, on1, row + KNN_TILE);
    }
}

__arm_locally_streaming __arm_new("za") static void
sme_drain_sq_f16(const uint16_t *ap, const uint16_t *bp, float *c, size_t ldc,
                 uint32_t rows, size_t cols, size_t kcp, int load_acc)
{
    for (size_t j = 0u; j < cols; j += KNN_SQUARE) {
        sme_sq_f16_blk(ap, bp + j * (2u * kcp), c + j, ldc, rows, cols - j, kcp,
                       load_acc);
    }
}

static inline __attribute__((always_inline)) void
sme_wide_f32_blk(const float *ap, const float *bp, float *c, size_t ldc,
                 uint32_t rows, size_t cols, size_t kc, int load_acc)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const svbool_t on0 = svwhilelt_b32_u64(0u, cols);
    const svbool_t on1 = svwhilelt_b32_u64(KNN_TILE, cols);
    const svbool_t on2 = svwhilelt_b32_u64(2u * KNN_TILE, cols);
    const svbool_t on3 = svwhilelt_b32_u64(3u * KNN_TILE, cols);

    if (load_acc) {
        if (rows < KNN_TILE) {
            svzero_za();
        }
        for (uint32_t r = 0u; r < rows; r++) {
            const float *row = c + (size_t)r * ldc;
            svld1_hor_za32(0, r, on0, row);
            svld1_hor_za32(1, r, on1, row + KNN_TILE);
            svld1_hor_za32(2, r, on2, row + 2u * KNN_TILE);
            svld1_hor_za32(3, r, on3, row + 3u * KNN_TILE);
        }
    } else {
        svzero_za();
    }

    size_t q = 0u;
    for (; q + 4u <= kc; q += 4u) {
        const svfloat32x4_t zn = svld1_f32_x4(full, ap + q * KNN_TILE);
        const svfloat32x4_t b0 =
            svld1_f32_x4(full, bp + (q + 0u) * KNN_WIDE_COLS);
        const svfloat32x4_t b1 =
            svld1_f32_x4(full, bp + (q + 1u) * KNN_WIDE_COLS);
        svmopa_za32_f32_m(0, all, all, svget4(zn, 0), svget4(b0, 0));
        svmopa_za32_f32_m(1, all, all, svget4(zn, 0), svget4(b0, 1));
        svmopa_za32_f32_m(2, all, all, svget4(zn, 0), svget4(b0, 2));
        svmopa_za32_f32_m(3, all, all, svget4(zn, 0), svget4(b0, 3));
        const svfloat32x4_t b2 =
            svld1_f32_x4(full, bp + (q + 2u) * KNN_WIDE_COLS);
        svmopa_za32_f32_m(0, all, all, svget4(zn, 1), svget4(b1, 0));
        svmopa_za32_f32_m(1, all, all, svget4(zn, 1), svget4(b1, 1));
        svmopa_za32_f32_m(2, all, all, svget4(zn, 1), svget4(b1, 2));
        svmopa_za32_f32_m(3, all, all, svget4(zn, 1), svget4(b1, 3));
        const svfloat32x4_t b3 =
            svld1_f32_x4(full, bp + (q + 3u) * KNN_WIDE_COLS);
        svmopa_za32_f32_m(0, all, all, svget4(zn, 2), svget4(b2, 0));
        svmopa_za32_f32_m(1, all, all, svget4(zn, 2), svget4(b2, 1));
        svmopa_za32_f32_m(2, all, all, svget4(zn, 2), svget4(b2, 2));
        svmopa_za32_f32_m(3, all, all, svget4(zn, 2), svget4(b2, 3));
        svmopa_za32_f32_m(0, all, all, svget4(zn, 3), svget4(b3, 0));
        svmopa_za32_f32_m(1, all, all, svget4(zn, 3), svget4(b3, 1));
        svmopa_za32_f32_m(2, all, all, svget4(zn, 3), svget4(b3, 2));
        svmopa_za32_f32_m(3, all, all, svget4(zn, 3), svget4(b3, 3));
    }
    for (; q < kc; q++) {
        const svfloat32_t zn = svld1_f32(all, ap + q * KNN_TILE);
        const svfloat32x4_t b0 = svld1_f32_x4(full, bp + q * KNN_WIDE_COLS);
        svmopa_za32_f32_m(0, all, all, zn, svget4(b0, 0));
        svmopa_za32_f32_m(1, all, all, zn, svget4(b0, 1));
        svmopa_za32_f32_m(2, all, all, zn, svget4(b0, 2));
        svmopa_za32_f32_m(3, all, all, zn, svget4(b0, 3));
    }

    for (uint32_t r = 0u; r < rows; r++) {
        float *row = c + (size_t)r * ldc;
        svst1_hor_za32(0, r, on0, row);
        svst1_hor_za32(1, r, on1, row + KNN_TILE);
        svst1_hor_za32(2, r, on2, row + 2u * KNN_TILE);
        svst1_hor_za32(3, r, on3, row + 3u * KNN_TILE);
    }
}

__arm_locally_streaming __arm_new("za") static void
sme_drain_wide_f32(const float *ap, const float *bp, float *c, size_t ldc,
                   uint32_t rows, size_t cols, size_t kc, int load_acc)
{
    for (size_t j = 0u; j < cols; j += KNN_WIDE_COLS) {
        sme_wide_f32_blk(ap, bp + j * kc, c + j, ldc, rows, cols - j, kc,
                         load_acc);
    }
}

static inline __attribute__((always_inline)) void
sme_wide_f16_blk(const uint16_t *ap, const uint16_t *bp, float *c, size_t ldc,
                 uint32_t rows, size_t cols, size_t kcp, int load_acc)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all16 = svptrue_b16();
    const svcount_t full16 = svptrue_c16();
    const svbool_t on0 = svwhilelt_b32_u64(0u, cols);
    const svbool_t on1 = svwhilelt_b32_u64(KNN_TILE, cols);
    const svbool_t on2 = svwhilelt_b32_u64(2u * KNN_TILE, cols);
    const svbool_t on3 = svwhilelt_b32_u64(3u * KNN_TILE, cols);
    const float16_t *ah = (const float16_t *)ap;
    const float16_t *bh = (const float16_t *)bp;
    const size_t astr = 2u * KNN_TILE;
    const size_t bstr = 2u * KNN_WIDE_COLS;

    if (load_acc) {
        if (rows < KNN_TILE) {
            svzero_za();
        }
        for (uint32_t r = 0u; r < rows; r++) {
            const float *row = c + (size_t)r * ldc;
            svld1_hor_za32(0, r, on0, row);
            svld1_hor_za32(1, r, on1, row + KNN_TILE);
            svld1_hor_za32(2, r, on2, row + 2u * KNN_TILE);
            svld1_hor_za32(3, r, on3, row + 3u * KNN_TILE);
        }
    } else {
        svzero_za();
    }

    size_t q = 0u;
    for (; q + 4u <= kcp; q += 4u) {
        const svfloat16x4_t zn = svld1_f16_x4(full16, ah + q * astr);
        const svfloat16x4_t b0 = svld1_f16_x4(full16, bh + (q + 0u) * bstr);
        const svfloat16x4_t b1 = svld1_f16_x4(full16, bh + (q + 1u) * bstr);
        svmopa_za32_f16_m(0, all16, all16, svget4(zn, 0), svget4(b0, 0));
        svmopa_za32_f16_m(1, all16, all16, svget4(zn, 0), svget4(b0, 1));
        svmopa_za32_f16_m(2, all16, all16, svget4(zn, 0), svget4(b0, 2));
        svmopa_za32_f16_m(3, all16, all16, svget4(zn, 0), svget4(b0, 3));
        const svfloat16x4_t b2 = svld1_f16_x4(full16, bh + (q + 2u) * bstr);
        svmopa_za32_f16_m(0, all16, all16, svget4(zn, 1), svget4(b1, 0));
        svmopa_za32_f16_m(1, all16, all16, svget4(zn, 1), svget4(b1, 1));
        svmopa_za32_f16_m(2, all16, all16, svget4(zn, 1), svget4(b1, 2));
        svmopa_za32_f16_m(3, all16, all16, svget4(zn, 1), svget4(b1, 3));
        const svfloat16x4_t b3 = svld1_f16_x4(full16, bh + (q + 3u) * bstr);
        svmopa_za32_f16_m(0, all16, all16, svget4(zn, 2), svget4(b2, 0));
        svmopa_za32_f16_m(1, all16, all16, svget4(zn, 2), svget4(b2, 1));
        svmopa_za32_f16_m(2, all16, all16, svget4(zn, 2), svget4(b2, 2));
        svmopa_za32_f16_m(3, all16, all16, svget4(zn, 2), svget4(b2, 3));
        svmopa_za32_f16_m(0, all16, all16, svget4(zn, 3), svget4(b3, 0));
        svmopa_za32_f16_m(1, all16, all16, svget4(zn, 3), svget4(b3, 1));
        svmopa_za32_f16_m(2, all16, all16, svget4(zn, 3), svget4(b3, 2));
        svmopa_za32_f16_m(3, all16, all16, svget4(zn, 3), svget4(b3, 3));
    }
    for (; q < kcp; q++) {
        const svfloat16_t zn = svld1_f16(all16, ah + q * astr);
        const svfloat16x4_t b0 = svld1_f16_x4(full16, bh + q * bstr);
        svmopa_za32_f16_m(0, all16, all16, zn, svget4(b0, 0));
        svmopa_za32_f16_m(1, all16, all16, zn, svget4(b0, 1));
        svmopa_za32_f16_m(2, all16, all16, zn, svget4(b0, 2));
        svmopa_za32_f16_m(3, all16, all16, zn, svget4(b0, 3));
    }

    for (uint32_t r = 0u; r < rows; r++) {
        float *row = c + (size_t)r * ldc;
        svst1_hor_za32(0, r, on0, row);
        svst1_hor_za32(1, r, on1, row + KNN_TILE);
        svst1_hor_za32(2, r, on2, row + 2u * KNN_TILE);
        svst1_hor_za32(3, r, on3, row + 3u * KNN_TILE);
    }
}

__arm_locally_streaming __arm_new("za") static void
sme_drain_wide_f16(const uint16_t *ap, const uint16_t *bp, float *c, size_t ldc,
                   uint32_t rows, size_t cols, size_t kcp, int load_acc)
{
    for (size_t j = 0u; j < cols; j += KNN_WIDE_COLS) {
        sme_wide_f16_blk(ap, bp + j * (2u * kcp), c + j, ldc, rows, cols - j,
                         kcp, load_acc);
    }
}

// ============================================================================
// Normal-Mode NEON Threshold-Rejecting Top-K Epilogue on L1D Score Tile
// ============================================================================

static void neon_scan_tile_rows(const float *tile, size_t ldc, uint32_t rows,
                                size_t cols, uint32_t jbase,
                                bm_knn_metric metric, const float *q_norms,
                                const float *db_norms, knn_heap *heaps)
{
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vm2 = vdupq_n_f32(-2.0f);

    for (uint32_t r = 0u; r < rows; r++) {
        const float *row = tile + (size_t)r * ldc;
        knn_heap *h = &heaps[r];
        const uint32_t k = h->k;

        if (metric == BM_KNN_IP) {
            size_t c = 0u;
            for (; c + 16u <= cols; c += 16u) {
                if (h->cnt == k) {
                    const float th = h->s[0];
                    const float32x4_t a0 = vld1q_f32(row + c + 0u);
                    const float32x4_t a1 = vld1q_f32(row + c + 4u);
                    const float32x4_t a2 = vld1q_f32(row + c + 8u);
                    const float32x4_t a3 = vld1q_f32(row + c + 12u);
                    const float32x4_t mx =
                        vmaxq_f32(vmaxq_f32(a0, a1), vmaxq_f32(a2, a3));
                    const float gmax = vmaxvq_f32(mx);
                    if (gmax < th) {
                        continue;
                    }
                    // Same rule as the L2 branch: a group that only ties with
                    // the current k-th loses whole when its indices are larger.
                    if (gmax == th && jbase + (uint32_t)c > h->i[0]) {
                        continue;
                    }
                }
                for (size_t u = 0u; u < 16u; u++) {
                    knn_heap_push(h, row[c + u], jbase + (uint32_t)(c + u));
                }
            }
            for (; c < cols; c++) {
                knn_heap_push(h, row[c], jbase + (uint32_t)c);
            }
        } else if (metric == BM_KNN_COSINE) {
            const float qn = q_norms[r];
            if (qn == 0.0f) {
                for (size_t c = 0u; c < cols; c++) {
                    if (h->cnt < k || 0.0f >= h->s[0]) {
                        knn_heap_push(h, 0.0f, jbase + (uint32_t)c);
                    }
                }
                continue;
            }
            const float32x4_t vqn = vdupq_n_f32(qn);
            size_t c = 0u;
            for (; c + 16u <= cols; c += 16u) {
                const float *dn = db_norms + jbase + c;
                const float32x4_t s0 =
                    vmulq_f32(vmulq_f32(vld1q_f32(row + c + 0u), vqn),
                              vld1q_f32(dn + 0u));
                const float32x4_t s1 =
                    vmulq_f32(vmulq_f32(vld1q_f32(row + c + 4u), vqn),
                              vld1q_f32(dn + 4u));
                const float32x4_t s2 =
                    vmulq_f32(vmulq_f32(vld1q_f32(row + c + 8u), vqn),
                              vld1q_f32(dn + 8u));
                const float32x4_t s3 =
                    vmulq_f32(vmulq_f32(vld1q_f32(row + c + 12u), vqn),
                              vld1q_f32(dn + 12u));
                if (h->cnt == k) {
                    const float th = h->s[0];
                    const float32x4_t mx =
                        vmaxq_f32(vmaxq_f32(s0, s1), vmaxq_f32(s2, s3));
                    const float gmax = vmaxvq_f32(mx);
                    if (gmax < th) {
                        continue;
                    }
                    if (gmax == th && jbase + (uint32_t)c > h->i[0]) {
                        continue;
                    }
                }
                float buf[16];
                vst1q_f32(buf + 0u, s0);
                vst1q_f32(buf + 4u, s1);
                vst1q_f32(buf + 8u, s2);
                vst1q_f32(buf + 12u, s3);
                for (size_t u = 0u; u < 16u; u++) {
                    const float v = dn[u] == 0.0f ? 0.0f : buf[u];
                    knn_heap_push(h, v, jbase + (uint32_t)(c + u));
                }
            }
            for (; c < cols; c++) {
                const float dn = db_norms[jbase + c];
                const float v = dn == 0.0f ? 0.0f : (row[c] * qn) * dn;
                knn_heap_push(h, v, jbase + (uint32_t)c);
            }
        } else {
            // BM_KNN_L2: d_est = max(0, qn + dn - 2 * dot), lowest-K wins.
            const float qn = q_norms[r];
            const float32x4_t vqn = vdupq_n_f32(qn);
            size_t c = 0u;
            for (; c + 16u <= cols; c += 16u) {
                const float *dn = db_norms + jbase + c;
                const float32x4_t d0 = vmaxq_f32(
                    vzero, vfmaq_f32(vaddq_f32(vqn, vld1q_f32(dn + 0u)), vm2,
                                     vld1q_f32(row + c + 0u)));
                const float32x4_t d1 = vmaxq_f32(
                    vzero, vfmaq_f32(vaddq_f32(vqn, vld1q_f32(dn + 4u)), vm2,
                                     vld1q_f32(row + c + 4u)));
                const float32x4_t d2 = vmaxq_f32(
                    vzero, vfmaq_f32(vaddq_f32(vqn, vld1q_f32(dn + 8u)), vm2,
                                     vld1q_f32(row + c + 8u)));
                const float32x4_t d3 = vmaxq_f32(
                    vzero, vfmaq_f32(vaddq_f32(vqn, vld1q_f32(dn + 12u)), vm2,
                                     vld1q_f32(row + c + 12u)));
                if (h->cnt == k) {
                    const float th = h->s[0];
                    const float32x4_t mn =
                        vminq_f32(vminq_f32(d0, d1), vminq_f32(d2, d3));
                    const float gmin = vminvq_f32(mn);
                    if (gmin > th) {
                        continue;
                    }
                    // The group only ties with the current k-th score, and ties
                    // break by lowest index, so when its sixteen indices all sit
                    // past the k-th index every push would be rejected anyway.
                    // Tie-saturated databases (duplicate or tightly clustered
                    // rows, whose estimates clamp to 0) then cost what a
                    // spread-out one does.
                    if (gmin == th && jbase + (uint32_t)c > h->i[0]) {
                        continue;
                    }
                }
                float buf[16];
                vst1q_f32(buf + 0u, d0);
                vst1q_f32(buf + 4u, d1);
                vst1q_f32(buf + 8u, d2);
                vst1q_f32(buf + 12u, d3);
                for (size_t u = 0u; u < 16u; u++) {
                    knn_heap_push(h, buf[u], jbase + (uint32_t)(c + u));
                }
            }
            for (; c < cols; c++) {
                const float d =
                    fmaf(-2.0f, row[c], qn + db_norms[jbase + c]);
                knn_heap_push(h, d > 0.0f ? d : 0.0f, jbase + (uint32_t)c);
            }
        }
    }
}

// ============================================================================
// Path 2: Dual-SME2 FMOPA + Lock-Free B-Packer Ring Top-K Engine
// ============================================================================

static inline void knn_wait_ge_size(const _Atomic size_t *p, size_t target)
{
    while (atomic_load_explicit(p, memory_order_acquire) < target) {
        __asm__ volatile("yield");
    }
}

// Odd multiple of 32 floats (128 B cache line) >= cols: 128 B aligned and
// free of 2 KiB / 4 KiB L1D set aliasing across 32-row ZA tile drains.
#define KNN_S_LD(cols) ((((size_t)(cols) + 31u) & ~(size_t)31u) | (size_t)32u)

typedef struct sme_topk_job {
    const bm_cpu_knn *idx;
    const void *queries;
    const float *q_norms;
    float *out_s;
    uint32_t *out_i;
    void *ap;
    void *b_ring;
    float *s_ring;
    float *heap_s;
    uint32_t *heap_i;
    knn_heap *heaps_buf;
    size_t panel_bytes;
    size_t s_stride_f32;
    size_t heap_stride;
    size_t heap_objs_stride;
    uint32_t mb;
    uint32_t db_start;
    uint32_t db_count;
    uint32_t topk;
    size_t sc;
    size_t nstrips;
    size_t kc;
    size_t kcp;
    size_t blocks;
    size_t b_mid;
    size_t blk_w;
    int is_wide;
    int is_nsplit;
    int do_pair;
    uint32_t neng;
    uint32_t nscan;
    uint32_t npack;
    uint32_t live;
    uint32_t at_once;
    uint32_t role[BM_SME_MAX_THREADS];
    knn_atomic_u32 pair_arrived;
    knn_atomic_u32 ping_turn;
    knn_atomic_u32 ping_val;
    knn_atomic_u32 roles_ready;
    knn_atomic_size b_ready[2];
    knn_atomic_size eng_b_done[2];
    knn_atomic_size b_next_blk[2];
    knn_atomic_u32 b_pack_cnt[2];
    knn_atomic_size s_ready[2][2];
    knn_atomic_size s_done[2][2];
} sme_topk_job;

static void sme_pack_b_chunk(const bm_cpu_knn *idx, uint32_t j_global,
                             size_t count, size_t p0, size_t kc, size_t blk_w,
                             void *dst)
{
    if (idx->desc.dtype == BM_KNN_F16) {
        pack_rows_neon_f16((const uint16_t *)idx->db +
                               (size_t)j_global * idx->desc.dim,
                           idx->desc.dim, count, p0, kc, blk_w,
                           (uint16_t *)dst);
    } else {
        pack_rows_neon_f32((const float *)idx->db +
                               (size_t)j_global * idx->desc.dim,
                           idx->desc.dim, count, p0, kc, blk_w, (float *)dst);
    }
}

static void sme_drain_chunk(bm_knn_dtype dt, int is_wide, const void *ap,
                            const void *bp, float *l1, uint32_t rows,
                            size_t cols, size_t kc, size_t kcp, int load_acc)
{
    if (dt == BM_KNN_F16) {
        if (is_wide) {
            sme_drain_wide_f16((const uint16_t *)ap, (const uint16_t *)bp, l1,
                               KNN_L1_COLS, rows, cols, kcp, load_acc);
        } else {
            sme_drain_sq_f16((const uint16_t *)ap, (const uint16_t *)bp, l1,
                             KNN_L1_COLS, rows, cols, kcp, load_acc);
        }
    } else {
        if (is_wide) {
            sme_drain_wide_f32((const float *)ap, (const float *)bp, l1,
                               KNN_L1_COLS, rows, cols, kc, load_acc);
        } else {
            sme_drain_sq_f32((const float *)ap, (const float *)bp, l1,
                             KNN_L1_COLS, rows, cols, kc, load_acc);
        }
    }
}

static inline void knn_nsplit_cols(size_t snc, size_t bw, uint32_t neng,
                                   uint32_t eng, size_t *c0_out, size_t *c1_out)
{
    if (neng <= 1u) {
        *c0_out = 0u;
        *c1_out = snc;
        return;
    }
    const size_t nblks = (snc + bw - 1u) / bw;
    const size_t half = (nblks / 2u) * bw;
    const size_t mid = half < snc ? half : snc;
    if (eng == 0u) {
        *c0_out = 0u;
        *c1_out = mid;
    } else {
        *c0_out = mid;
        *c1_out = snc;
    }
}

// Single-entry continuous-streaming M-split engine loop: enters streaming mode
// ONCE for the entire search (0 mid-search smstart/smstop transitions).
__attribute__((noinline)) __arm_locally_streaming __arm_new("za") static void
sme_stream_msplit_piped(sme_topk_job *j, uint32_t eng, size_t b0, size_t b1)
{
    const bm_knn_dtype dt = j->idx->desc.dtype;
    const size_t kc = j->kc;
    const size_t kcp = j->kcp;
    const size_t col_stride_bytes =
        dt == BM_KNN_F16 ? (2u * kcp * sizeof(uint16_t)) : (kc * sizeof(float));
    const size_t nstrips = j->nstrips;
    const size_t sc = j->sc;
    const uint32_t db_count = j->db_count;
    const uint32_t mb = j->mb;
    const size_t panel_bytes = j->panel_bytes;
    const size_t s_stride = j->s_stride_f32;
    const uint32_t neng = j->neng;

    for (size_t s = 0u; s < nstrips; s++) {
        const size_t slot = s & 1u;
        const size_t jc = s * sc;
        const size_t snc = db_count - jc < sc ? db_count - jc : sc;

        while (atomic_load_explicit(&j->b_ready[slot].v, memory_order_acquire) <
               s + 1u) {
            __asm__ volatile("yield");
        }
        if (s >= 2u) {
            while (atomic_load_explicit(&j->s_done[slot][eng].v,
                                        memory_order_acquire) < s - 1u) {
                __asm__ volatile("yield");
            }
        }

        const uint8_t *panel = (const uint8_t *)j->b_ring + slot * panel_bytes;
        float *sbuf = j->s_ring + (slot * neng + eng) * s_stride;
        const size_t s_ld = KNN_S_LD(snc);

        for (size_t blk = b0; blk < b1; blk++) {
            const uint32_t r0 = (uint32_t)(blk * KNN_SQUARE);
            const uint32_t rows = mb - r0 < KNN_SQUARE ? mb - r0 : KNN_SQUARE;
            const size_t loc = blk - b0;
            const uint8_t *ap_blk =
                (const uint8_t *)j->ap + blk * KNN_SQUARE * col_stride_bytes;
            float *c_blk = sbuf + loc * KNN_SQUARE * s_ld;
            if (dt == BM_KNN_F16) {
                for (size_t col = 0u; col < snc; col += KNN_SQUARE) {
                    sme_sq_f16_blk((const uint16_t *)ap_blk,
                                   (const uint16_t *)(panel +
                                                      col * col_stride_bytes),
                                   c_blk + col, s_ld, rows, snc - col, kcp, 0);
                }
            } else {
                for (size_t col = 0u; col < snc; col += KNN_SQUARE) {
                    sme_sq_f32_blk(
                        (const float *)ap_blk,
                        (const float *)(panel + col * col_stride_bytes),
                        c_blk + col, s_ld, rows, snc - col, kc, 0);
                }
            }
        }

        atomic_store_explicit(&j->eng_b_done[eng].v, s + 1u,
                              memory_order_release);
        atomic_store_explicit(&j->s_ready[slot][eng].v, s + 1u,
                              memory_order_release);
    }
}

// Single-entry continuous-streaming N-split engine loop (M <= 32 or odd small
// block counts): enters streaming mode ONCE for the entire search.
__attribute__((noinline)) __arm_locally_streaming __arm_new("za") static void
sme_stream_nsplit_piped(sme_topk_job *j, uint32_t eng)
{
    const bm_knn_dtype dt = j->idx->desc.dtype;
    const int is_wide = j->is_wide;
    const size_t kc = j->kc;
    const size_t kcp = j->kcp;
    const size_t bw = j->blk_w;
    const uint32_t rmax = is_wide ? KNN_TILE : KNN_SQUARE;
    const size_t col_stride_bytes =
        dt == BM_KNN_F16 ? (2u * kcp * sizeof(uint16_t)) : (kc * sizeof(float));
    const size_t nstrips = j->nstrips;
    const size_t sc = j->sc;
    const uint32_t db_count = j->db_count;
    const uint32_t mb = j->mb;
    const size_t blocks = j->blocks;
    const size_t panel_bytes = j->panel_bytes;
    const size_t s_stride = j->s_stride_f32;
    const uint32_t neng = j->neng;

    for (size_t s = 0u; s < nstrips; s++) {
        const size_t slot = s & 1u;
        const size_t jc = s * sc;
        const size_t snc = db_count - jc < sc ? db_count - jc : sc;
        size_t col0 = 0u, col1 = snc;
        if (neng > 1u) {
            const size_t nblks = (snc + bw - 1u) / bw;
            const size_t half = (nblks / 2u) * bw;
            const size_t mid = half < snc ? half : snc;
            if (eng == 0u) {
                col0 = 0u;
                col1 = mid;
            } else {
                col0 = mid;
                col1 = snc;
            }
        }
        const size_t my_cols = col1 - col0;

        while (atomic_load_explicit(&j->b_ready[slot].v, memory_order_acquire) <
               s + 1u) {
            __asm__ volatile("yield");
        }
        if (s >= 2u) {
            while (atomic_load_explicit(&j->s_done[slot][eng].v,
                                        memory_order_acquire) < s - 1u) {
                __asm__ volatile("yield");
            }
        }

        if (my_cols > 0u) {
            const uint8_t *panel = (const uint8_t *)j->b_ring +
                                   slot * panel_bytes +
                                   col0 * col_stride_bytes;
            float *sbuf = j->s_ring + (slot * neng + eng) * s_stride;
            const size_t s_ld = KNN_S_LD(my_cols);
            for (size_t blk = 0u; blk < blocks; blk++) {
                const uint32_t r0 = (uint32_t)(blk * rmax);
                const uint32_t rows = mb - r0 < rmax ? mb - r0 : rmax;
                const uint8_t *ap_blk =
                    (const uint8_t *)j->ap + blk * rmax * col_stride_bytes;
                float *c_blk = sbuf + blk * rmax * s_ld;
                if (dt == BM_KNN_F16) {
                    if (is_wide) {
                        for (size_t col = 0u; col < my_cols;
                             col += KNN_WIDE_COLS) {
                            sme_wide_f16_blk(
                                (const uint16_t *)ap_blk,
                                (const uint16_t *)(panel +
                                                   col * col_stride_bytes),
                                c_blk + col, s_ld, rows, my_cols - col, kcp,
                                0);
                        }
                    } else {
                        for (size_t col = 0u; col < my_cols;
                             col += KNN_SQUARE) {
                            sme_sq_f16_blk(
                                (const uint16_t *)ap_blk,
                                (const uint16_t *)(panel +
                                                   col * col_stride_bytes),
                                c_blk + col, s_ld, rows, my_cols - col, kcp,
                                0);
                        }
                    }
                } else {
                    if (is_wide) {
                        for (size_t col = 0u; col < my_cols;
                             col += KNN_WIDE_COLS) {
                            sme_wide_f32_blk(
                                (const float *)ap_blk,
                                (const float *)(panel + col * col_stride_bytes),
                                c_blk + col, s_ld, rows, my_cols - col, kc,
                                0);
                        }
                    } else {
                        for (size_t col = 0u; col < my_cols;
                             col += KNN_SQUARE) {
                            sme_sq_f32_blk(
                                (const float *)ap_blk,
                                (const float *)(panel + col * col_stride_bytes),
                                c_blk + col, s_ld, rows, my_cols - col, kc,
                                0);
                        }
                    }
                }
            }
        }

        atomic_store_explicit(&j->eng_b_done[eng].v, s + 1u,
                              memory_order_release);
        atomic_store_explicit(&j->s_ready[slot][eng].v, s + 1u,
                              memory_order_release);
    }
}

// Single-strip continuous drain for non-pipelined low-thread paths (1 entry
// per full strip instead of per 256-col chunk).
__attribute__((noinline)) __arm_locally_streaming __arm_new("za") static void
sme_drain_strip_one(const sme_topk_job *j, const uint8_t *panel, float *sbuf,
                    size_t b0, size_t b1, size_t my_cols)
{
    const bm_knn_dtype dt = j->idx->desc.dtype;
    const int is_wide = j->is_wide;
    const size_t kc = j->kc;
    const size_t kcp = j->kcp;
    const uint32_t rmax = is_wide ? KNN_TILE : KNN_SQUARE;
    const size_t col_stride_bytes =
        dt == BM_KNN_F16 ? (2u * kcp * sizeof(uint16_t)) : (kc * sizeof(float));
    const uint32_t mb = j->mb;
    const size_t s_ld = KNN_S_LD(my_cols);

    for (size_t blk = b0; blk < b1; blk++) {
        const uint32_t r0 = (uint32_t)(blk * rmax);
        const uint32_t rows = mb - r0 < rmax ? mb - r0 : rmax;
        const size_t loc = blk - b0;
        const uint8_t *ap_blk =
            (const uint8_t *)j->ap + blk * rmax * col_stride_bytes;
        float *c_blk = sbuf + loc * rmax * s_ld;
        if (dt == BM_KNN_F16) {
            if (is_wide) {
                for (size_t col = 0u; col < my_cols; col += KNN_WIDE_COLS) {
                    sme_wide_f16_blk(
                        (const uint16_t *)ap_blk,
                        (const uint16_t *)(panel + col * col_stride_bytes),
                        c_blk + col, s_ld, rows, my_cols - col, kcp, 0);
                }
            } else {
                for (size_t col = 0u; col < my_cols; col += KNN_SQUARE) {
                    sme_sq_f16_blk(
                        (const uint16_t *)ap_blk,
                        (const uint16_t *)(panel + col * col_stride_bytes),
                        c_blk + col, s_ld, rows, my_cols - col, kcp, 0);
                }
            }
        } else {
            if (is_wide) {
                for (size_t col = 0u; col < my_cols; col += KNN_WIDE_COLS) {
                    sme_wide_f32_blk(
                        (const float *)ap_blk,
                        (const float *)(panel + col * col_stride_bytes),
                        c_blk + col, s_ld, rows, my_cols - col, kc, 0);
                }
            } else {
                for (size_t col = 0u; col < my_cols; col += KNN_SQUARE) {
                    sme_sq_f32_blk(
                        (const float *)ap_blk,
                        (const float *)(panel + col * col_stride_bytes),
                        c_blk + col, s_ld, rows, my_cols - col, kc, 0);
                }
            }
        }
    }
}

static void sme_serial_fallback(sme_topk_job *j)
{
    const bm_cpu_knn *idx = j->idx;
    const bm_knn_metric metric = idx->desc.metric;
    const int is_min = (metric == BM_KNN_L2);
    const uint32_t k = j->topk;
    const size_t bw = j->blk_w;
    const uint32_t rmax = j->is_wide ? KNN_TILE : KNN_SQUARE;

    knn_heap *heaps = j->heaps_buf;
    for (uint32_t r = 0u; r < j->mb; r++) {
        knn_heap_init(&heaps[r], j->heap_s + (size_t)r * k,
                      j->heap_i + (size_t)r * k, k, is_min);
    }

    for (size_t s = 0u; s < j->nstrips; s++) {
        const size_t jc = s * j->sc;
        const size_t snc =
            j->db_count - jc < j->sc ? j->db_count - jc : j->sc;
        const size_t s_ld = KNN_S_LD(snc);
        sme_pack_b_chunk(idx, j->db_start + (uint32_t)jc, snc, 0u, j->kc, bw,
                         j->b_ring);
        for (size_t blk = 0u; blk < j->blocks; blk++) {
            const uint32_t r0 = (uint32_t)(blk * rmax);
            const uint32_t rows = j->mb - r0 < rmax ? j->mb - r0 : rmax;
            sme_drain_strip_one(j, (const uint8_t *)j->b_ring, j->s_ring, blk,
                                blk + 1u, snc);
            neon_scan_tile_rows(j->s_ring, s_ld, rows, snc,
                                j->db_start + (uint32_t)jc, metric,
                                j->q_norms != NULL ? j->q_norms + r0 : NULL,
                                idx->db_norms, heaps + r0);
        }
    }

    for (uint32_t r = 0u; r < j->mb; r++) {
        knn_heap_sort_out(&heaps[r], j->out_s + (size_t)r * k,
                          j->out_i + (size_t)r * k);
    }
}

static void sme_topk_worker(void *ctx, uint32_t tid)
{
    sme_topk_job *j = ctx;
    if (j->at_once != j->live) {
        if (tid == 0u) {
            sme_serial_fallback(j);
        }
        return;
    }

    // Assign roles:
    //   role 0 / 1: SME2 FMOPA engines on opposite P-clusters (clA[0], clB[0]).
    //   role 2 / 3: Local-L2 NEON Top-K scanners on the SAME cluster as their
    //               paired SME2 engine (clA[1], clB[1]) when nscan > 0.
    //   role >= 10: Normal-mode NEON B-packers interleaved across clA / clB.
    uint32_t role;
#if !(defined(__has_feature) && __has_feature(thread_sanitizer))
    if (j->neng == 2u && j->do_pair && j->live >= 6u) {
        atomic_fetch_add_explicit(&j->pair_arrived.v, 1u, memory_order_acq_rel);
        while (atomic_load_explicit(&j->pair_arrived.v, memory_order_acquire) <
               j->live) {
            __asm__ volatile("yield");
        }
        if (tid == 0u) {
            uint64_t lat[BM_SME_MAX_THREADS];
            lat[0] = 0u;
            for (uint32_t peer = 1u; peer < j->live; peer++) {
                atomic_store_explicit(&j->ping_val.v, 0u, memory_order_relaxed);
                atomic_store_explicit(&j->ping_turn.v, peer,
                                      memory_order_release);
                uint64_t t0 = 0u, t1 = 0u;
                for (uint32_t it = 0u; it < 20u; it++) {
                    if (it == 4u) {
                        __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t0));
                    }
                    atomic_store_explicit(&j->ping_val.v, 2u * it + 1u,
                                          memory_order_release);
                    while (atomic_load_explicit(&j->ping_val.v,
                                                memory_order_acquire) !=
                           2u * it + 2u) {
                    }
                }
                __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t1));
                lat[peer] = t1 - t0;
            }
            atomic_store_explicit(&j->ping_turn.v, j->live + 1u,
                                  memory_order_release);

            uint64_t freq = 0u;
            __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
            if (freq == 0u) {
                freq = 1000000000ull;
            }
            uint32_t clA[BM_SME_MAX_THREADS], clB[BM_SME_MAX_THREADS],
                clE[BM_SME_MAX_THREADS];
            uint32_t nA = 0u, nB = 0u, nE = 0u;
            clA[nA++] = 0u;
            for (uint32_t t = 1u; t < j->live; t++) {
                const uint64_t ns = (lat[t] * 1000000000ull) / freq;
                if (ns < 2400ull) {
                    clA[nA++] = t;
                } else if (ns < 5500ull) {
                    clB[nB++] = t;
                } else {
                    clE[nE++] = t;
                }
            }
            uint32_t ia = 0u, ib = 0u, ie = 0u;
            j->role[clA[ia++]] = 0u;
            const uint32_t e1 =
                ib < nB ? clB[ib++] : (ia < nA ? clA[ia++] : clE[ie++]);
            j->role[e1] = 1u;
            if (j->nscan >= 1u) {
                const uint32_t s0 =
                    ia < nA ? clA[ia++] : (ib < nB ? clB[ib++] : clE[ie++]);
                j->role[s0] = 2u;
            }
            if (j->nscan >= 2u) {
                const uint32_t s1 =
                    ib < nB ? clB[ib++] : (ia < nA ? clA[ia++] : clE[ie++]);
                j->role[s1] = 3u;
            }
            for (uint32_t p = 0u; p < j->npack; p++) {
                uint32_t t;
                if (ia < nA && ((p & 1u) == 0u || ib >= nB)) {
                    t = clA[ia++];
                } else if (ib < nB) {
                    t = clB[ib++];
                } else {
                    t = clE[ie++];
                }
                j->role[t] = 10u + p;
            }
            atomic_store_explicit(&j->roles_ready.v, 1u, memory_order_release);
        } else {
            while (atomic_load_explicit(&j->ping_turn.v, memory_order_acquire) <
                   tid) {
                __asm__ volatile("yield");
            }
            if (atomic_load_explicit(&j->ping_turn.v, memory_order_acquire) ==
                tid) {
                for (uint32_t it = 0u; it < 20u; it++) {
                    while (atomic_load_explicit(&j->ping_val.v,
                                                memory_order_acquire) !=
                           2u * it + 1u) {
                    }
                    atomic_store_explicit(&j->ping_val.v, 2u * it + 2u,
                                          memory_order_release);
                }
            }
            while (atomic_load_explicit(&j->roles_ready.v,
                                        memory_order_acquire) == 0u) {
                __asm__ volatile("yield");
            }
        }
        role = j->role[tid];
    } else
#endif
    {
        if (tid < j->neng) {
            role = tid;
        } else if (tid < j->neng + j->nscan) {
            role = 2u + (tid - j->neng);
        } else {
            role = 10u + (tid - j->neng - j->nscan);
        }
    }

    const bm_cpu_knn *idx = j->idx;
    const bm_knn_dtype dt = idx->desc.dtype;
    const bm_knn_metric metric = idx->desc.metric;
    const int is_min = (metric == BM_KNN_L2);
    const uint32_t k = j->topk;
    const size_t bw = j->blk_w;
    const uint32_t rmax = j->is_wide ? KNN_TILE : KNN_SQUARE;
    const size_t col_stride_bytes =
        dt == BM_KNN_F16 ? (2u * j->kcp * sizeof(uint16_t))
                         : (j->kc * sizeof(float));

    // Role >= 10: Normal-mode NEON B-packers dynamically claiming bw-row blocks
    // into the 2-slot B-panel ring (immune to single-core OS/E-core stragglers).
    if (role >= 10u) {
        for (size_t s = 0u; s < j->nstrips; s++) {
            if (s >= 2u) {
                const size_t need = s - 1u;
                knn_wait_ge_size(&j->eng_b_done[0].v, need);
                if (j->neng == 2u) {
                    knn_wait_ge_size(&j->eng_b_done[1].v, need);
                }
            }
            const size_t slot = s & 1u;
            const size_t jc = s * j->sc;
            const size_t snc =
                j->db_count - jc < j->sc ? j->db_count - jc : j->sc;
            const size_t nblks = (snc + bw - 1u) / bw;
            for (;;) {
                const size_t b = atomic_fetch_add_explicit(
                    &j->b_next_blk[slot].v, 1u, memory_order_relaxed);
                if (b >= nblks) {
                    break;
                }
                const size_t lo = b * bw;
                const size_t cnt = snc - lo < bw ? snc - lo : bw;
                uint8_t *dst = (uint8_t *)j->b_ring + slot * j->panel_bytes +
                               lo * col_stride_bytes;
                sme_pack_b_chunk(idx, j->db_start + (uint32_t)(jc + lo), cnt,
                                 0u, j->kc, bw, dst);
            }
            if (atomic_fetch_add_explicit(&j->b_pack_cnt[slot].v, 1u,
                                          memory_order_acq_rel) +
                    1u ==
                j->npack) {
                atomic_store_explicit(&j->b_next_blk[slot].v, 0u,
                                      memory_order_relaxed);
                atomic_store_explicit(&j->b_pack_cnt[slot].v, 0u,
                                      memory_order_relaxed);
                atomic_store_explicit(&j->b_ready[slot].v, s + 1u,
                                      memory_order_release);
            }
        }
        return;
    }

    // Role 2 / 3: Same-cluster normal-mode NEON Top-K scanner threads.
    if (role >= 2u) {
        const uint32_t eng = role - 2u;
        float *hs = j->heap_s + (size_t)eng * j->heap_stride;
        uint32_t *hi = j->heap_i + (size_t)eng * j->heap_stride;
        knn_heap *heaps = j->heaps_buf + (size_t)eng * j->heap_objs_stride;

        if (j->is_nsplit) {
            for (uint32_t r = 0u; r < j->mb; r++) {
                knn_heap_init(&heaps[r], hs + (size_t)r * k, hi + (size_t)r * k,
                              k, is_min);
            }
            for (size_t s = 0u; s < j->nstrips; s++) {
                const size_t slot = s & 1u;
                const size_t jc = s * j->sc;
                const size_t snc =
                    j->db_count - jc < j->sc ? j->db_count - jc : j->sc;
                size_t col0 = 0u, col1 = 0u;
                knn_nsplit_cols(snc, bw, j->neng, eng, &col0, &col1);
                const size_t my_cols = col1 - col0;

                knn_wait_ge_size(&j->s_ready[slot][eng].v, s + 1u);
                if (my_cols > 0u) {
                    const float *sbuf =
                        j->s_ring + (slot * j->neng + eng) * j->s_stride_f32;
                    const size_t s_ld = KNN_S_LD(my_cols);
                    for (size_t blk = 0u; blk < j->blocks; blk++) {
                        const uint32_t r0 = (uint32_t)(blk * rmax);
                        const uint32_t rows =
                            j->mb - r0 < rmax ? j->mb - r0 : rmax;
                        neon_scan_tile_rows(
                            sbuf + blk * rmax * s_ld, s_ld, rows, my_cols,
                            j->db_start + (uint32_t)(jc + col0), metric,
                            j->q_norms != NULL ? j->q_norms + r0 : NULL,
                            idx->db_norms, heaps + r0);
                    }
                }
                atomic_store_explicit(&j->s_done[slot][eng].v, s + 1u,
                                      memory_order_release);
            }
            return;
        }

        // M-split scanner owns Engine eng's query rows [b0, b1).
        const size_t b0 = j->neng == 1u ? 0u : (eng == 0u ? 0u : j->b_mid);
        const size_t b1 =
            j->neng == 1u ? j->blocks : (eng == 0u ? j->b_mid : j->blocks);
        const size_t q_cnt = (b1 - b0) * KNN_SQUARE;
        for (size_t i = 0u; i < q_cnt; i++) {
            knn_heap_init(&heaps[i], hs + i * k, hi + i * k, k, is_min);
        }
        for (size_t s = 0u; s < j->nstrips; s++) {
            const size_t slot = s & 1u;
            const size_t jc = s * j->sc;
            const size_t snc =
                j->db_count - jc < j->sc ? j->db_count - jc : j->sc;
            const size_t s_ld = KNN_S_LD(snc);
            knn_wait_ge_size(&j->s_ready[slot][eng].v, s + 1u);
            const float *sbuf =
                j->s_ring + (slot * j->neng + eng) * j->s_stride_f32;
            for (size_t blk = b0; blk < b1; blk++) {
                const uint32_t r0 = (uint32_t)(blk * KNN_SQUARE);
                const uint32_t rows =
                    j->mb - r0 < KNN_SQUARE ? j->mb - r0 : KNN_SQUARE;
                const size_t loc = blk - b0;
                neon_scan_tile_rows(sbuf + loc * KNN_SQUARE * s_ld, s_ld, rows,
                                    snc, j->db_start + (uint32_t)jc, metric,
                                    j->q_norms != NULL ? j->q_norms + r0 : NULL,
                                    idx->db_norms, heaps + loc * KNN_SQUARE);
            }
            atomic_store_explicit(&j->s_done[slot][eng].v, s + 1u,
                                  memory_order_release);
        }
        for (size_t blk = b0; blk < b1; blk++) {
            const uint32_t r0 = (uint32_t)(blk * KNN_SQUARE);
            const uint32_t rows =
                j->mb - r0 < KNN_SQUARE ? j->mb - r0 : KNN_SQUARE;
            const size_t loc = blk - b0;
            for (uint32_t r = 0u; r < rows; r++) {
                knn_heap_sort_out(&heaps[loc * KNN_SQUARE + r],
                                  j->out_s + (size_t)(r0 + r) * k,
                                  j->out_i + (size_t)(r0 + r) * k);
            }
        }
        return;
    }

    // Role 0 / 1: SME2 FMOPA engines.
    const uint32_t eng = role;
    const size_t b0 =
        j->is_nsplit ? 0u : (j->neng == 1u ? 0u : (eng == 0u ? 0u : j->b_mid));
    const size_t b1 =
        j->is_nsplit
            ? j->blocks
            : (j->neng == 1u ? j->blocks : (eng == 0u ? j->b_mid : j->blocks));

    if (j->nscan > 0u) {
        // 3-stage pipeline: 1 continuous streaming session for all strips!
        if (j->is_nsplit) {
            sme_stream_nsplit_piped(j, eng);
        } else {
            sme_stream_msplit_piped(j, eng, b0, b1);
        }
        return;
    }

    // Non-pipelined path (low thread count / small DB): 1 continuous streaming
    // drain per full strip + normal-mode NEON scan.
    float *sbuf = j->s_ring + (size_t)eng * j->s_stride_f32;
    float *hs = j->heap_s + (size_t)eng * j->heap_stride;
    uint32_t *hi = j->heap_i + (size_t)eng * j->heap_stride;
    knn_heap *heaps = j->heaps_buf + (size_t)eng * j->heap_objs_stride;

    if (j->is_nsplit) {
        for (uint32_t r = 0u; r < j->mb; r++) {
            knn_heap_init(&heaps[r], hs + (size_t)r * k, hi + (size_t)r * k, k,
                          is_min);
        }
        for (size_t s = 0u; s < j->nstrips; s++) {
            const size_t jc = s * j->sc;
            const size_t snc =
                j->db_count - jc < j->sc ? j->db_count - jc : j->sc;
            size_t col0 = 0u, col1 = 0u;
            knn_nsplit_cols(snc, bw, j->neng, eng, &col0, &col1);
            const size_t my_cols = col1 - col0;
            const uint8_t *panel;
            if (j->npack > 0u) {
                const size_t slot = s & 1u;
                knn_wait_ge_size(&j->b_ready[slot].v, s + 1u);
                panel = (const uint8_t *)j->b_ring + slot * j->panel_bytes +
                        col0 * col_stride_bytes;
            } else {
                uint8_t *own =
                    (uint8_t *)j->b_ring + (size_t)eng * j->panel_bytes;
                if (my_cols > 0u) {
                    sme_pack_b_chunk(idx, j->db_start + (uint32_t)(jc + col0),
                                     my_cols, 0u, j->kc, bw, own);
                }
                panel = own;
            }
            if (my_cols > 0u) {
                const size_t s_ld = KNN_S_LD(my_cols);
                sme_drain_strip_one(j, panel, sbuf, 0u, j->blocks, my_cols);
                for (size_t blk = 0u; blk < j->blocks; blk++) {
                    const uint32_t r0 = (uint32_t)(blk * rmax);
                    const uint32_t rows =
                        j->mb - r0 < rmax ? j->mb - r0 : rmax;
                    neon_scan_tile_rows(
                        sbuf + blk * rmax * s_ld, s_ld, rows, my_cols,
                        j->db_start + (uint32_t)(jc + col0), metric,
                        j->q_norms != NULL ? j->q_norms + r0 : NULL,
                        idx->db_norms, heaps + r0);
                }
            }
            atomic_store_explicit(&j->eng_b_done[eng].v, s + 1u,
                                  memory_order_release);
        }
        return;
    }

    const size_t q_cnt = (b1 - b0) * KNN_SQUARE;
    for (size_t i = 0u; i < q_cnt; i++) {
        knn_heap_init(&heaps[i], hs + i * k, hi + i * k, k, is_min);
    }
    for (size_t s = 0u; s < j->nstrips; s++) {
        const size_t jc = s * j->sc;
        const size_t snc =
            j->db_count - jc < j->sc ? j->db_count - jc : j->sc;
        const size_t s_ld = KNN_S_LD(snc);
        const uint8_t *panel;
        if (j->npack > 0u) {
            const size_t slot = s & 1u;
            knn_wait_ge_size(&j->b_ready[slot].v, s + 1u);
            panel = (const uint8_t *)j->b_ring + slot * j->panel_bytes;
        } else {
            uint8_t *own =
                (uint8_t *)j->b_ring + (size_t)eng * j->panel_bytes;
            sme_pack_b_chunk(idx, j->db_start + (uint32_t)jc, snc, 0u, j->kc,
                             bw, own);
            panel = own;
        }
        sme_drain_strip_one(j, panel, sbuf, b0, b1, snc);
        for (size_t blk = b0; blk < b1; blk++) {
            const uint32_t r0 = (uint32_t)(blk * KNN_SQUARE);
            const uint32_t rows =
                j->mb - r0 < KNN_SQUARE ? j->mb - r0 : KNN_SQUARE;
            const size_t loc = blk - b0;
            neon_scan_tile_rows(sbuf + loc * KNN_SQUARE * s_ld, s_ld, rows, snc,
                                j->db_start + (uint32_t)jc, metric,
                                j->q_norms != NULL ? j->q_norms + r0 : NULL,
                                idx->db_norms, heaps + loc * KNN_SQUARE);
        }
        atomic_store_explicit(&j->eng_b_done[eng].v, s + 1u,
                              memory_order_release);
    }
    for (size_t blk = b0; blk < b1; blk++) {
        const uint32_t r0 = (uint32_t)(blk * KNN_SQUARE);
        const uint32_t rows =
            j->mb - r0 < KNN_SQUARE ? j->mb - r0 : KNN_SQUARE;
        const size_t loc = blk - b0;
        for (uint32_t r = 0u; r < rows; r++) {
            knn_heap_sort_out(&heaps[loc * KNN_SQUARE + r],
                              j->out_s + (size_t)(r0 + r) * k,
                              j->out_i + (size_t)(r0 + r) * k);
        }
    }
}

// Multi-pass D > KC_MAX path: still zero O(M*N) DRAM! Processes N in 256-col
// tiles, accumulating into 32x256 L1D float32 scores across k-passes.
static bm_status run_sme_multipass(const bm_cpu_knn *idx, uint32_t m,
                                   const void *queries, const float *q_norms,
                                   uint32_t db_start, uint32_t db_count,
                                   uint32_t topk, float *scores_out,
                                   uint32_t *indices_out)
{
    const bm_knn_dtype dt = idx->desc.dtype;
    const bm_knn_metric metric = idx->desc.metric;
    const int is_min = (metric == BM_KNN_L2);
    const uint32_t dim = idx->desc.dim;
    const size_t kc_max = dt == BM_KNN_F16 ? KNN_KC_F16 : KNN_KC_F32;
    const size_t eb = knn_elem_bytes(dt);
    const size_t kcp_max = (kc_max + 1u) / 2u;
    const size_t max_col_bytes =
        dt == BM_KNN_F16 ? (2u * kcp_max * 2u) : (kc_max * 4u);

    const size_t blocks = ((size_t)m + KNN_SQUARE - 1u) / KNN_SQUARE;
    void *ap = knn_alloc128(KNN_SQUARE * max_col_bytes);
    void *bp = knn_alloc128(KNN_L1_COLS * max_col_bytes);
    float *l1 = knn_alloc128(KNN_SQUARE * KNN_L1_COLS * sizeof(float));
    float *hs = knn_alloc128((size_t)m * topk * sizeof(float));
    uint32_t *hi = knn_alloc128((size_t)m * topk * sizeof(uint32_t));
    knn_heap *heaps = malloc((size_t)m * sizeof(knn_heap));
    if (!ap || !bp || !l1 || !hs || !hi || !heaps) {
        free(ap);
        free(bp);
        free(l1);
        free(hs);
        free(hi);
        free(heaps);
        return BM_ERR_MEMORY;
    }
    for (uint32_t r = 0u; r < m; r++) {
        knn_heap_init(&heaps[r], hs + (size_t)r * topk, hi + (size_t)r * topk,
                      topk, is_min);
    }

    for (size_t off = 0u; off < db_count; off += KNN_L1_COLS) {
        const size_t vc =
            db_count - off < KNN_L1_COLS ? db_count - off : KNN_L1_COLS;
        for (size_t blk = 0u; blk < blocks; blk++) {
            const uint32_t r0 = (uint32_t)(blk * KNN_SQUARE);
            const uint32_t rows = m - r0 < KNN_SQUARE ? m - r0 : KNN_SQUARE;
            for (size_t p0 = 0u; p0 < dim; p0 += kc_max) {
                const size_t kc = dim - p0 < kc_max ? dim - p0 : kc_max;
                const size_t kcp = (kc + 1u) / 2u;
                if (dt == BM_KNN_F16) {
                    pack_rows_neon_f16((const uint16_t *)queries +
                                           (size_t)r0 * dim,
                                       dim, rows, p0, kc, KNN_SQUARE,
                                       (uint16_t *)ap);
                    pack_rows_neon_f16((const uint16_t *)idx->db +
                                           (size_t)(db_start + off) * dim,
                                       dim, vc, p0, kc, KNN_SQUARE,
                                       (uint16_t *)bp);
                } else {
                    pack_rows_neon_f32((const float *)queries +
                                           (size_t)r0 * dim,
                                       dim, rows, p0, kc, KNN_SQUARE,
                                       (float *)ap);
                    pack_rows_neon_f32((const float *)idx->db +
                                           (size_t)(db_start + off) * dim,
                                       dim, vc, p0, kc, KNN_SQUARE,
                                       (float *)bp);
                }
                sme_drain_chunk(dt, 0, ap, bp, l1, rows, vc, kc, kcp,
                                p0 > 0u ? 1 : 0);
            }
            neon_scan_tile_rows(l1, KNN_L1_COLS, rows, vc,
                                db_start + (uint32_t)off, metric,
                                q_norms != NULL ? q_norms + r0 : NULL,
                                idx->db_norms, heaps + r0);
        }
    }

    for (uint32_t r = 0u; r < m; r++) {
        knn_heap_sort_out(&heaps[r], scores_out + (size_t)r * topk,
                          indices_out + (size_t)r * topk);
    }
    (void)eb;
    free(ap);
    free(bp);
    free(l1);
    free(hs);
    free(hi);
    free(heaps);
    return BM_OK;
}

static bm_status run_sme_batch(const bm_cpu_knn *idx, uint32_t mb,
                               const void *queries, const float *q_norms,
                               uint32_t db_start, uint32_t db_count,
                               uint32_t topk, float *scores_out,
                               uint32_t *indices_out)
{
    const bm_knn_dtype dt = idx->desc.dtype;
    const uint32_t dim = idx->desc.dim;
    const size_t kc = dim;
    const size_t kcp = (kc + 1u) / 2u;
    const size_t col_stride_bytes =
        dt == BM_KNN_F16 ? (2u * kcp * sizeof(uint16_t))
                         : (kc * sizeof(float));

    const int is_wide = (mb <= KNN_TILE);
    const size_t rmax = is_wide ? KNN_TILE : KNN_SQUARE;
    const size_t blk_w = is_wide ? KNN_WIDE_COLS : KNN_SQUARE;
    const size_t blocks = ((size_t)mb + rmax - 1u) / rmax;
    const size_t b_mid = blocks / 2u;

    const uint32_t pcores = knn_pcores();
    const uint32_t req_t = idx->threads;
    const uint32_t max_t = req_t > 0u ? req_t : pcores;

    // Use N-split when is_wide (m <= 16), blocks == 1 (m <= 32), or odd
    // small block counts (e.g. blocks == 3, 5) so both SME2 engines stay 50/50.
    const int is_nsplit =
        is_wide || blocks < 2u || (blocks <= 5u && (blocks & 1u) != 0u);
    const uint32_t neng =
        (max_t >= 2u && (is_nsplit ? db_count >= 512u : blocks >= 2u)) ? 2u
                                                                       : 1u;

    const size_t max_blocks_per_eng =
        is_nsplit ? blocks : ((blocks - b_mid > b_mid) ? blocks - b_mid : b_mid);
    const size_t max_rows_per_eng = max_blocks_per_eng * rmax;

    // Choose strip width sc aligned to 128 so each B-ring slot stays <= 1.5 MiB
    // and each per-engine S-ring slot stays <= 512 KiB (100% P-cluster L2 hot).
    const size_t sc_align = 2u * blk_w;
    size_t sc_b = (1572864u / col_stride_bytes) & ~(sc_align - 1u);
    size_t sc_s =
        (131072u / (max_rows_per_eng > 0u ? max_rows_per_eng : 1u)) &
        ~(sc_align - 1u);
    size_t sc = sc_b < sc_s ? sc_b : sc_s;
    if (sc < 256u) {
        sc = 256u;
    }
    if (sc > 4096u) {
        sc = 4096u;
    }
    if (sc > db_count) {
        sc = db_count;
    }
    const size_t nstrips = ((size_t)db_count + sc - 1u) / sc;
    const size_t panel_cols = ((sc + blk_w - 1u) / blk_w) * blk_w;
    const size_t panel_bytes = knn_align128(panel_cols * col_stride_bytes);

    uint32_t nscan = 0u;
    uint32_t npack = 0u;
    const uint64_t total_b_bytes = (uint64_t)db_count * col_stride_bytes;
    if (neng == 2u && max_t >= 6u && db_count >= 512u &&
        total_b_bytes >= (256u << 10)) {
        // 3-stage pipeline: 2 continuous-streaming SME2 engines + 2 same-cluster
        // local-L2 NEON scanners + 4..6 NEON B-packers.
        nscan = 2u;
        const uint32_t pack_cap = mb <= 64u ? 6u : 4u;
        npack = max_t - neng - nscan;
        if (npack > pack_cap) {
            npack = pack_cap;
        }
    } else if (neng == 1u && max_t >= 4u && db_count >= 512u &&
               total_b_bytes >= (256u << 10)) {
        nscan = 1u;
        npack = max_t - neng - nscan;
        if (npack > 4u) {
            npack = 4u;
        }
    } else if (max_t >= neng + 2u && total_b_bytes >= (256u << 10)) {
        npack = max_t - neng;
        if (npack > 4u) {
            npack = 4u;
        }
    }
    const uint32_t live = neng + nscan + npack;
    const double flops = 2.0 * (double)mb * (double)db_count * (double)dim;
    const int do_pair = (neng == 2u && live >= 6u && flops >= 1.0e8);

    const size_t ap_bytes = knn_align128(blocks * rmax * col_stride_bytes);
    const size_t b_slots = npack > 0u ? 2u : (size_t)neng;
    const size_t b_ring_bytes = b_slots * panel_bytes;
    const size_t s_slots = nscan > 0u ? 2u : 1u;
    const size_t s_ld_max = KNN_S_LD(sc);
    const size_t s_stride_f32 =
        knn_align128(max_rows_per_eng * s_ld_max * sizeof(float)) /
        sizeof(float);
    const size_t s_ring_bytes =
        s_slots * (size_t)neng * s_stride_f32 * sizeof(float);

    size_t heap_objs_stride =
        max_rows_per_eng > (size_t)mb ? max_rows_per_eng : (size_t)mb;
    size_t heap_stride =
        knn_align128(heap_objs_stride * topk * sizeof(float)) / sizeof(float);
    const size_t heap_s_bytes = (size_t)neng * heap_stride * sizeof(float);
    const size_t heap_i_bytes = (size_t)neng * heap_stride * sizeof(uint32_t);
    const size_t heaps_buf_bytes =
        knn_align128((size_t)neng * heap_objs_stride * sizeof(knn_heap));

    uint8_t *scratch =
        knn_alloc128(ap_bytes + b_ring_bytes + s_ring_bytes + heap_s_bytes +
                     heap_i_bytes + heaps_buf_bytes);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }
    uint8_t *ptr = scratch;
    void *ap = ptr;
    ptr += ap_bytes;
    void *b_ring = ptr;
    ptr += b_ring_bytes;
    float *s_ring = (float *)ptr;
    ptr += s_ring_bytes;
    float *heap_s = (float *)ptr;
    ptr += heap_s_bytes;
    uint32_t *heap_i = (uint32_t *)ptr;
    ptr += heap_i_bytes;
    knn_heap *heaps_buf = (knn_heap *)ptr;

    if (dt == BM_KNN_F16) {
        pack_rows_neon_f16((const uint16_t *)queries, dim, mb, 0u, kc, rmax,
                           (uint16_t *)ap);
    } else {
        pack_rows_neon_f32((const float *)queries, dim, mb, 0u, kc, rmax,
                           (float *)ap);
    }

    sme_topk_job job = {
        .idx = idx,
        .queries = queries,
        .q_norms = q_norms,
        .out_s = scores_out,
        .out_i = indices_out,
        .ap = ap,
        .b_ring = b_ring,
        .s_ring = s_ring,
        .heap_s = heap_s,
        .heap_i = heap_i,
        .heaps_buf = heaps_buf,
        .panel_bytes = panel_bytes,
        .s_stride_f32 = s_stride_f32,
        .heap_stride = heap_stride,
        .heap_objs_stride = heap_objs_stride,
        .mb = mb,
        .db_start = db_start,
        .db_count = db_count,
        .topk = topk,
        .sc = sc,
        .nstrips = nstrips,
        .kc = kc,
        .kcp = kcp,
        .blocks = blocks,
        .b_mid = b_mid,
        .blk_w = blk_w,
        .is_wide = is_wide,
        .is_nsplit = is_nsplit,
        .do_pair = do_pair,
        .neng = neng,
        .nscan = nscan,
        .npack = npack,
        .live = live,
        .at_once = 0u,
    };
    atomic_init(&job.pair_arrived.v, 0u);
    atomic_init(&job.ping_turn.v, 0u);
    atomic_init(&job.ping_val.v, 0u);
    atomic_init(&job.roles_ready.v, 0u);
    for (uint32_t s = 0u; s < 2u; s++) {
        atomic_init(&job.b_ready[s].v, 0u);
        atomic_init(&job.eng_b_done[s].v, 0u);
        atomic_init(&job.b_next_blk[s].v, 0u);
        atomic_init(&job.b_pack_cnt[s].v, 0u);
        for (uint32_t e = 0u; e < 2u; e++) {
            atomic_init(&job.s_ready[s][e].v, 0u);
            atomic_init(&job.s_done[s][e].v, 0u);
        }
    }

    if (live == 1u) {
        job.at_once = 1u;
        sme_serial_fallback(&job);
    } else {
        pthread_override_t ov = pthread_override_qos_class_start_np(
            pthread_self(), QOS_CLASS_USER_INTERACTIVE, 0);
        bm_sme_pool_run_report(sme_topk_worker, &job, live, &job.at_once);
        if (ov != NULL) {
            pthread_override_qos_class_end_np(ov);
        }
        // Merge the 2 engines' per-query heaps when N-split ran in parallel.
        if (job.at_once == live && is_nsplit) {
            const int is_min = (idx->desc.metric == BM_KNN_L2);
            float ms[BM_KNN_MAX_TOPK];
            uint32_t mi[BM_KNN_MAX_TOPK];
            for (uint32_t r = 0u; r < mb; r++) {
                knn_heap mh;
                knn_heap_init(&mh, ms, mi, topk, is_min);
                for (uint32_t e = 0u; e < neng; e++) {
                    const float *es =
                        heap_s + (size_t)e * heap_stride + (size_t)r * topk;
                    const uint32_t *ei =
                        heap_i + (size_t)e * heap_stride + (size_t)r * topk;
                    for (uint32_t u = 0u; u < topk; u++) {
                        if (ei[u] != UINT32_MAX) {
                            knn_heap_push(&mh, es[u], ei[u]);
                        }
                    }
                }
                knn_heap_sort_out(&mh, scores_out + (size_t)r * topk,
                                  indices_out + (size_t)r * topk);
            }
        }
    }

    free(scratch);
    return BM_OK;
}

// ============================================================================
// Exact L2 Refinement & Catastrophic Cancellation Guard
// ============================================================================

// Refinement is split in two phases so the thread count follows the work each
// phase actually does: phase A recomputes the exact score of the topk scanned
// candidates (m * topk * dim MACs), phase B re-scans the whole database for the
// queries whose approximate ranking is inside the cancellation band
// (flagged * db_count * dim MACs). Selecting one thread count for the two
// together runs the re-scan on a single core whenever topk is small.

typedef struct l2_refine_job {
    const bm_cpu_knn *idx;
    const void *queries;
    const float *q_norms;
    uint32_t m;
    uint32_t db_start;
    uint32_t db_count;
    uint32_t topk;
    float *scores_out;
    uint32_t *indices_out;
    uint32_t parts;
} l2_refine_job;

// True when query r needs the exact whole-database re-scan: the k-th refined
// score is within the float32 rounding band of a perfect match, so candidates
// that the scan dropped can still be in the answer.
static inline int l2_refine_needs_rescan(const l2_refine_job *job, uint32_t r,
                                         float eps_scale)
{
    const float *rs = job->scores_out + (size_t)r * job->topk;
    const uint32_t *ri = job->indices_out + (size_t)r * job->topk;
    if (rs[job->topk - 1u] == 0.0f &&
        ri[job->topk - 1u] == job->db_start + job->topk - 1u) {
        return 0;
    }
    const float cancel_band =
        eps_scale * (job->q_norms[r] + job->idx->max_db_norm2 + 1e-6f);
    return job->db_count > job->topk && rs[job->topk - 1u] <= cancel_band;
}

// Phase A: exact direct-L2 score for each of the topk scanned candidates.
static void l2_refine_cand_part(void *ctx, uint32_t tid)
{
    const l2_refine_job *job = ctx;
    const bm_cpu_knn *idx = job->idx;
    const uint32_t dim = idx->desc.dim;
    const bm_knn_dtype dt = idx->desc.dtype;
    const uint32_t topk = job->topk;
    const uint32_t r0 = (uint32_t)(((uint64_t)tid * job->m) / job->parts);
    const uint32_t r1 =
        (uint32_t)(((uint64_t)(tid + 1u) * job->m) / job->parts);

    for (uint32_t r = r0; r < r1; r++) {
        float *rs = job->scores_out + (size_t)r * topk;
        uint32_t *ri = job->indices_out + (size_t)r * topk;
        for (uint32_t u = 0u; u < topk; u++) {
            const uint32_t j = ri[u];
            if (j < idx->desc.db_count) {
                if (dt == BM_KNN_F16) {
                    rs[u] = neon_l2_direct_f16(
                        (const uint16_t *)job->queries + (size_t)r * dim,
                        (const uint16_t *)idx->db + (size_t)j * dim, dim);
                } else {
                    rs[u] = neon_l2_direct_f32(
                        (const float *)job->queries + (size_t)r * dim,
                        (const float *)idx->db + (size_t)j * dim, dim);
                }
            }
        }
        knn_sort_k_inplace(rs, ri, topk, 1);
    }
}

// Phase B: exact re-scan of the [db_start, db_start + db_count) range for the
// queries phase A flagged.
static void l2_refine_rescan_part(void *ctx, uint32_t tid)
{
    const l2_refine_job *job = ctx;
    const bm_cpu_knn *idx = job->idx;
    const uint32_t dim = idx->desc.dim;
    const bm_knn_dtype dt = idx->desc.dtype;
    const uint32_t topk = job->topk;
    const float eps_scale = 8.0f * (float)(dim + 16u) * (1.0f / 16777216.0f);
    const uint32_t r0 = (uint32_t)(((uint64_t)tid * job->m) / job->parts);
    const uint32_t r1 =
        (uint32_t)(((uint64_t)(tid + 1u) * job->m) / job->parts);

    for (uint32_t r = r0; r < r1; r++) {
        if (!l2_refine_needs_rescan(job, r, eps_scale)) {
            continue;
        }
        float *rs = job->scores_out + (size_t)r * topk;
        uint32_t *ri = job->indices_out + (size_t)r * topk;
        float hs[BM_KNN_MAX_TOPK];
        uint32_t hi[BM_KNN_MAX_TOPK];
        knn_heap h;
        knn_heap_init(&h, hs, hi, topk, 1);
        if (dt == BM_KNN_F16) {
            const uint16_t *qr = (const uint16_t *)job->queries + (size_t)r * dim;
            const uint16_t *db = (const uint16_t *)idx->db;
            for (uint32_t j = job->db_start; j < job->db_start + job->db_count;
                 j++) {
                knn_heap_push(&h,
                              neon_l2_direct_f16(qr, db + (size_t)j * dim, dim),
                              j);
            }
        } else {
            const float *qr = (const float *)job->queries + (size_t)r * dim;
            const float *db = (const float *)idx->db;
            for (uint32_t j = job->db_start; j < job->db_start + job->db_count;
                 j++) {
                knn_heap_push(&h,
                              neon_l2_direct_f32(qr, db + (size_t)j * dim, dim),
                              j);
            }
        }
        knn_heap_sort_out(&h, rs, ri);
    }
}

static void l2_refine_run(l2_refine_job *job, void (*fn)(void *, uint32_t),
                          uint32_t parts)
{
    if (parts <= 1u) {
        fn(job, 0u);
    } else {
        bm_sme_pool_run(fn, job, parts);
    }
}

static void refine_l2_exact(const bm_cpu_knn *idx, uint32_t m,
                            const void *queries, const float *q_norms,
                            uint32_t db_start, uint32_t db_count, uint32_t topk,
                            float *scores_out, uint32_t *indices_out)
{
    const uint32_t dim = idx->desc.dim;
    const uint32_t max_parts = idx->threads > 0u ? idx->threads : knn_pcores();
    l2_refine_job job = {
        .idx = idx,
        .queries = queries,
        .q_norms = q_norms,
        .m = m,
        .db_start = db_start,
        .db_count = db_count,
        .topk = topk,
        .scores_out = scores_out,
        .indices_out = indices_out,
        .parts = 1u,
    };

    uint32_t parts = max_parts;
    if (parts > m) {
        parts = m;
    }
    if ((uint64_t)m * (uint64_t)topk * (uint64_t)dim < 65536ull) {
        parts = 1u;
    }
    job.parts = parts;
    l2_refine_run(&job, l2_refine_cand_part, parts);

    const float eps_scale = 8.0f * (float)(dim + 16u) * (1.0f / 16777216.0f);
    uint32_t flagged = 0u;
    for (uint32_t r = 0u; r < m; r++) {
        if (l2_refine_needs_rescan(&job, r, eps_scale)) {
            flagged++;
        }
    }
    if (flagged == 0u) {
        return;
    }
    // ~262 k MACs per thread before the re-scan is worth splitting.
    uint32_t rparts = (uint32_t)(((uint64_t)flagged * (uint64_t)db_count *
                                  (uint64_t)dim) >>
                                 18);
    if (rparts > max_parts) {
        rparts = max_parts;
    }
    if (rparts > m) {
        rparts = m;
    }
    if (rparts < 1u) {
        rparts = 1u;
    }
    job.parts = rparts;
    l2_refine_run(&job, l2_refine_rescan_part, rparts);
}

// ============================================================================
// Public CPU Search Entry Points
// ============================================================================

bm_status bm_cpu_knn_search_range(bm_cpu_knn *idx, uint32_t m,
                                  const void *queries, uint32_t db_start,
                                  uint32_t db_count, uint32_t topk,
                                  float *scores_out, uint32_t *indices_out)
{
    if (idx == NULL || queries == NULL || scores_out == NULL ||
        indices_out == NULL || m == 0u || topk == 0u ||
        topk > BM_KNN_MAX_TOPK || db_count == 0u || topk > db_count) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)db_start + (uint64_t)db_count >
        (uint64_t)idx->desc.db_count) {
        return BM_ERR_ARG;
    }
    const size_t eb = knn_elem_bytes(idx->desc.dtype);
    if ((size_t)m > SIZE_MAX / eb / (size_t)idx->desc.dim ||
        (size_t)m > SIZE_MAX / sizeof(float) / (size_t)topk) {
        return BM_ERR_ARG;
    }
    const size_t q_bytes = (size_t)m * (size_t)idx->desc.dim * eb;
    const size_t db_bytes =
        (size_t)idx->desc.db_count * (size_t)idx->desc.dim * eb;
    const size_t out_bytes = (size_t)m * (size_t)topk * sizeof(float);
    if (knn_ranges_overlap(scores_out, out_bytes, indices_out, out_bytes) ||
        knn_ranges_overlap(scores_out, out_bytes, queries, q_bytes) ||
        knn_ranges_overlap(indices_out, out_bytes, queries, q_bytes) ||
        knn_ranges_overlap(scores_out, out_bytes, idx->db, db_bytes) ||
        knn_ranges_overlap(indices_out, out_bytes, idx->db, db_bytes)) {
        return BM_ERR_ARG;
    }

    const bm_knn_metric metric = idx->desc.metric;
    const bm_knn_dtype dt = idx->desc.dtype;
    const uint32_t dim = idx->desc.dim;

    float stack_qn[128];
    float *q_norms = NULL;
    if (metric != BM_KNN_IP) {
        q_norms = m <= 128u ? stack_qn : malloc((size_t)m * sizeof(float));
        if (q_norms == NULL) {
            return BM_ERR_MEMORY;
        }
        (void)compute_norms(queries, m, dim, dt, metric, q_norms, idx->threads);
    }

    const int has_sme =
        dt == BM_KNN_F16 ? bm_sme_f16_present() : bm_sme_present();
    const int use_sme = has_sme && m >= 5u && db_count >= 64u &&
                        (uint64_t)m * (uint64_t)db_count * (uint64_t)dim >=
                            16384ull;

    bm_status st = BM_OK;
    if (!use_sme) {
        st = run_neon_streaming(idx, m, queries, q_norms, db_start, db_count,
                                topk, scores_out, indices_out);
    } else {
        const size_t kc_max = dt == BM_KNN_F16 ? KNN_KC_F16 : KNN_KC_F32;
        if (dim > kc_max) {
            st = run_sme_multipass(idx, m, queries, q_norms, db_start, db_count,
                                   topk, scores_out, indices_out);
        } else {
            const size_t per_row = (size_t)dim * eb;
            size_t max_mb = m;
            if (per_row > 0u && m > KNN_A_BATCH_BYTES / per_row) {
                max_mb = (KNN_A_BATCH_BYTES / per_row) &
                         ~(size_t)(2u * KNN_SQUARE - 1u);
                if (max_mb < 2u * KNN_SQUARE) {
                    max_mb = 2u * KNN_SQUARE;
                }
            }
            for (uint32_t m0 = 0u; m0 < m && st == BM_OK;
                 m0 += (uint32_t)max_mb) {
                const uint32_t mb =
                    m - m0 < (uint32_t)max_mb ? m - m0 : (uint32_t)max_mb;
                const uint8_t *qb =
                    (const uint8_t *)queries + (size_t)m0 * dim * eb;
                st = run_sme_batch(idx, mb, qb,
                                   q_norms != NULL ? q_norms + m0 : NULL,
                                   db_start, db_count, topk,
                                   scores_out + (size_t)m0 * topk,
                                   indices_out + (size_t)m0 * topk);
            }
        }
        if (st == BM_OK && metric == BM_KNN_L2) {
            refine_l2_exact(idx, m, queries, q_norms, db_start, db_count, topk,
                            scores_out, indices_out);
        }
    }

    if (q_norms != NULL && q_norms != stack_qn) {
        free(q_norms);
    }
    return st;
}

bm_status bm_cpu_knn_search(bm_cpu_knn *idx, uint32_t m, const void *queries,
                            uint32_t topk, float *scores_out,
                            uint32_t *indices_out)
{
    if (idx == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_knn_search_range(idx, m, queries, 0u, idx->desc.db_count,
                                   topk, scores_out, indices_out);
}
