// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/knn.h>
#include <baremetal/sme.h>

static int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t next_rng(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rng_f32(uint64_t *state)
{
    int32_t v = (int32_t)(next_rng(state) & 0xFFFFu) - 32768;
    return (float)v * (1.0f / 16384.0f);
}

static inline float f16_to_f32(uint16_t bits)
{
    const __fp16 *p = (const __fp16 *)&bits;
    return (float)(*p);
}

static inline uint16_t f32_to_f16(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t bits = 0u;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

static void fill_random(void *buf, size_t count, bm_knn_dtype dt,
                        uint64_t *state)
{
    if (dt == BM_KNN_F16) {
        uint16_t *p = (uint16_t *)buf;
        for (size_t i = 0u; i < count; i++) {
            p[i] = f32_to_f16(rng_f32(state));
        }
    } else {
        float *p = (float *)buf;
        for (size_t i = 0u; i < count; i++) {
            p[i] = rng_f32(state);
        }
    }
}

// Pure double-precision reference Top-K engine with exact deterministic
// lowest-index tie-breaking and strict float32-accumulation error bound.
typedef struct ref_pair {
    double score;
    uint32_t idx;
} ref_pair;

static int cmp_ref_max(const void *a, const void *b)
{
    const ref_pair *x = (const ref_pair *)a;
    const ref_pair *y = (const ref_pair *)b;
    if (x->score > y->score) return -1;
    if (x->score < y->score) return 1;
    return (x->idx > y->idx) - (x->idx < y->idx);
}

static int cmp_ref_min(const void *a, const void *b)
{
    const ref_pair *x = (const ref_pair *)a;
    const ref_pair *y = (const ref_pair *)b;
    if (x->score < y->score) return -1;
    if (x->score > y->score) return 1;
    return (x->idx > y->idx) - (x->idx < y->idx);
}

static double elem_as_double(const void *buf, size_t pos, bm_knn_dtype dt)
{
    if (dt == BM_KNN_F16) {
        return (double)f16_to_f32(((const uint16_t *)buf)[pos]);
    }
    return (double)((const float *)buf)[pos];
}

static double exact_pair_score(const void *q_row, const void *db_row,
                               uint32_t d, bm_knn_dtype dt,
                               bm_knn_metric metric, double *abs_bound_out)
{
    double dot = 0.0, qn2 = 0.0, dn2 = 0.0, abs_dot = 0.0, l2 = 0.0;
    for (uint32_t t = 0u; t < d; t++) {
        double qv = elem_as_double(q_row, t, dt);
        double dv = elem_as_double(db_row, t, dt);
        dot += qv * dv;
        abs_dot += fabs(qv * dv);
        qn2 += qv * qv;
        dn2 += dv * dv;
        double df = qv - dv;
        l2 += df * df;
    }
    const double u_f32 = 1.0 / 16777216.0; // 2^-24
    const double scale = (double)(d + 8u) * 4.0 * u_f32;
    if (metric == BM_KNN_IP) {
        if (abs_bound_out) *abs_bound_out = scale * (abs_dot + 1.0) + 1e-6;
        return dot == 0.0 ? 0.0 : dot;
    }
    if (metric == BM_KNN_COSINE) {
        if (qn2 == 0.0 || dn2 == 0.0) {
            if (abs_bound_out) *abs_bound_out = 1e-6;
            return 0.0;
        }
        double denom = sqrt(qn2) * sqrt(dn2);
        double c = dot / denom;
        if (abs_bound_out) {
            *abs_bound_out = scale * (abs_dot / denom + 4.0) + 2e-5;
        }
        return c == 0.0 ? 0.0 : c;
    }
    // BM_KNN_L2
    if (abs_bound_out) *abs_bound_out = scale * (l2 + 1.0) + 1e-5;
    return l2 > 0.0 ? l2 : 0.0;
}

static void ref_knn_range(const bm_knn_desc *desc, const void *db, uint32_t m,
                          const void *queries, uint32_t db_start,
                          uint32_t db_count, uint32_t topk, double *ref_scores,
                          uint32_t *ref_indices, double *ref_tols)
{
    const size_t eb = desc->dtype == BM_KNN_F16 ? 2u : 4u;
    ref_pair *tmp = malloc((size_t)db_count * sizeof *tmp);
    double *tols = malloc((size_t)db_count * sizeof *tols);
    for (uint32_t r = 0u; r < m; r++) {
        const uint8_t *qr = (const uint8_t *)queries + (size_t)r * desc->dim * eb;
        for (uint32_t off = 0u; off < db_count; off++) {
            uint32_t j = db_start + off;
            const uint8_t *dr = (const uint8_t *)db + (size_t)j * desc->dim * eb;
            tmp[off].score =
                exact_pair_score(qr, dr, desc->dim, desc->dtype, desc->metric,
                                 &tols[off]);
            tmp[off].idx = j;
        }
        qsort(tmp, db_count, sizeof *tmp,
              desc->metric == BM_KNN_L2 ? cmp_ref_min : cmp_ref_max);
        for (uint32_t u = 0u; u < topk; u++) {
            ref_scores[(size_t)r * topk + u] = tmp[u].score;
            ref_indices[(size_t)r * topk + u] = tmp[u].idx;
            ref_tols[(size_t)r * topk + u] = tols[tmp[u].idx - db_start];
        }
    }
    free(tmp);
    free(tols);
}

// Verifies:
//   1. Finite non-NaN scores, canonical zero (no -0.0f), strictly sorted order
//      with lowest-index tie-breaking.
//   2. Unique in-bounds indices in [db_start, db_start + db_count).
//   3. Every reported (score, index) matches its own true exact double score
//      within strict bound=acc_f32.
//   4. Every rank position u matches the exact double reference score at rank u
//      within strict bound=acc_f32 (allowing rank swaps ONLY between candidates
//      whose true double scores lie within their float32 accumulation tolerance).
static void verify_topk(const bm_knn_desc *desc, const void *db, uint32_t m,
                        const void *queries, uint32_t db_start,
                        uint32_t db_count, uint32_t topk,
                        const float *got_s, const uint32_t *got_i,
                        int strict_exact_indices, const char *label)
{
    const size_t eb = desc->dtype == BM_KNN_F16 ? 2u : 4u;
    const int is_min = (desc->metric == BM_KNN_L2);
    double *ref_s = malloc((size_t)m * topk * sizeof(double));
    uint32_t *ref_i = malloc((size_t)m * topk * sizeof(uint32_t));
    double *ref_tol = malloc((size_t)m * topk * sizeof(double));
    ref_knn_range(desc, db, m, queries, db_start, db_count, topk, ref_s, ref_i,
                  ref_tol);

    for (uint32_t r = 0u; r < m; r++) {
        const uint8_t *qr = (const uint8_t *)queries + (size_t)r * desc->dim * eb;
        const float *gs = got_s + (size_t)r * topk;
        const uint32_t *gi = got_i + (size_t)r * topk;
        const double *rs = ref_s + (size_t)r * topk;
        const uint32_t *ri = ref_i + (size_t)r * topk;
        const double *rt = ref_tol + (size_t)r * topk;

        for (uint32_t u = 0u; u < topk; u++) {
            CHECK(isfinite(gs[u]), "%s row=%u u=%u non-finite score %g", label,
                  r, u, (double)gs[u]);
            CHECK(!(gs[u] == 0.0f && signbit(gs[u])),
                  "%s row=%u u=%u negative zero score", label, r, u);
            CHECK(gi[u] >= db_start && gi[u] < db_start + db_count,
                  "%s row=%u u=%u idx=%u out of [%u, %u)", label, r, u, gi[u],
                  db_start, db_start + db_count);
            for (uint32_t v = 0u; v < u; v++) {
                CHECK(gi[u] != gi[v], "%s row=%u duplicate idx=%u at %u,%u",
                      label, r, gi[u], v, u);
            }
            if (u > 0u) {
                int ordered = is_min ? (gs[u - 1u] < gs[u] ||
                                        (gs[u - 1u] == gs[u] &&
                                         gi[u - 1u] < gi[u]))
                                     : (gs[u - 1u] > gs[u] ||
                                        (gs[u - 1u] == gs[u] &&
                                         gi[u - 1u] < gi[u]));
                CHECK(ordered,
                      "%s row=%u unsorted at u=%u: (%g,%u) vs (%g,%u)", label,
                      r, u, (double)gs[u - 1u], gi[u - 1u], (double)gs[u],
                      gi[u]);
            }
            if (gi[u] >= db_start && gi[u] < db_start + db_count) {
                const uint8_t *dr =
                    (const uint8_t *)db + (size_t)gi[u] * desc->dim * eb;
                double tol_own = 0.0;
                double true_own = exact_pair_score(qr, dr, desc->dim,
                                                   desc->dtype, desc->metric,
                                                   &tol_own);
                double err_own = fabs((double)gs[u] - true_own);
                CHECK(err_own <= tol_own,
                      "%s row=%u u=%u idx=%u score=%g true=%g err=%g tol=%g",
                      label, r, u, gi[u], (double)gs[u], true_own, err_own,
                      tol_own);
                double err_rank = fabs((double)gs[u] - rs[u]);
                double tol_rank = rt[u] > tol_own ? rt[u] : tol_own;
                CHECK(err_rank <= tol_rank,
                      "%s row=%u u=%u rank score=%g ref=%g err=%g tol=%g",
                      label, r, u, (double)gs[u], rs[u], err_rank, tol_rank);
            }
            if (strict_exact_indices) {
                CHECK(gi[u] == ri[u],
                      "%s row=%u u=%u expected exact idx=%u got=%u", label, r,
                      u, ri[u], gi[u]);
            }
        }
    }

    free(ref_s);
    free(ref_i);
    free(ref_tol);
}

// ============================================================================
// Non-HW Tests: CPU Validation, Exactness, Adversarial, Guard Canaries, TSan
// ============================================================================

static void test_cpu_validation(void)
{
    float db[16] = {0};
    float q[8] = {0};
    float sc[4] = {0};
    uint32_t ix[4] = {0};
    bm_cpu_knn *idx = NULL;
    bm_knn_desc good = {
        .metric = BM_KNN_L2, .dtype = BM_KNN_F32, .dim = 4, .db_count = 4, .topk = 2
    };

    CHECK(bm_cpu_knn_create(NULL, db, 0, &idx) == BM_ERR_ARG, "null desc");
    CHECK(bm_cpu_knn_create(&good, NULL, 0, &idx) == BM_ERR_ARG, "null db");
    CHECK(bm_cpu_knn_create(&good, db, 0, NULL) == BM_ERR_ARG, "null out");

    bm_knn_desc bad = good;
    bad.dim = 0;
    CHECK(bm_cpu_knn_create(&bad, db, 0, &idx) == BM_ERR_ARG, "dim==0");
    bad = good; bad.db_count = 0;
    CHECK(bm_cpu_knn_create(&bad, db, 0, &idx) == BM_ERR_ARG, "db_count==0");
    bad = good; bad.topk = 0;
    CHECK(bm_cpu_knn_create(&bad, db, 0, &idx) == BM_ERR_ARG, "topk==0");
    bad = good; bad.topk = BM_KNN_MAX_TOPK + 1u; bad.db_count = 256;
    CHECK(bm_cpu_knn_create(&bad, db, 0, &idx) == BM_ERR_ARG, "topk>128");
    bad = good; bad.topk = 5;
    CHECK(bm_cpu_knn_create(&bad, db, 0, &idx) == BM_ERR_ARG, "topk>db_count");
    bad = good; bad.dtype = (bm_knn_dtype)9;
    CHECK(bm_cpu_knn_create(&bad, db, 0, &idx) == BM_ERR_ARG, "bad dtype");
    bad = good; bad.metric = (bm_knn_metric)9;
    CHECK(bm_cpu_knn_create(&bad, db, 0, &idx) == BM_ERR_ARG, "bad metric");
    CHECK(bm_cpu_knn_create(&good, db, BM_SME_MAX_THREADS + 1u, &idx) ==
              BM_ERR_RANGE,
          "threads > max");

    CHECK(bm_cpu_knn_create(&good, db, 0, &idx) == BM_OK && idx != NULL,
          "good create");
    CHECK(bm_cpu_knn_search(NULL, 1, q, 2, sc, ix) == BM_ERR_ARG, "null idx");
    CHECK(bm_cpu_knn_search(idx, 0, q, 2, sc, ix) == BM_ERR_ARG, "m==0");
    CHECK(bm_cpu_knn_search(idx, 1, NULL, 2, sc, ix) == BM_ERR_ARG, "null q");
    CHECK(bm_cpu_knn_search(idx, 1, q, 0, sc, ix) == BM_ERR_ARG, "k==0");
    CHECK(bm_cpu_knn_search(idx, 1, q, 5, sc, ix) == BM_ERR_ARG, "k>n");
    CHECK(bm_cpu_knn_search(idx, 1, q, BM_KNN_MAX_TOPK + 1u, sc, ix) ==
              BM_ERR_ARG,
          "k>128");
    CHECK(bm_cpu_knn_search(idx, 1, q, 2, NULL, ix) == BM_ERR_ARG, "null sc");
    CHECK(bm_cpu_knn_search(idx, 1, q, 2, sc, NULL) == BM_ERR_ARG, "null ix");
    CHECK(bm_cpu_knn_search(idx, 1, q, 2, sc, (uint32_t *)sc) == BM_ERR_ARG,
          "overlap sc/ix");
    CHECK(bm_cpu_knn_search(idx, 1, q, 2, q, ix) == BM_ERR_ARG, "overlap q/sc");
    CHECK(bm_cpu_knn_search_range(idx, 1, q, 3, 2, 2, sc, ix) == BM_ERR_ARG,
          "range oob");
    CHECK(bm_cpu_knn_search_range(idx, 1, q, 0, 0, 1, sc, ix) == BM_ERR_ARG,
          "range count 0");
    CHECK(bm_cpu_knn_search_range(idx, 1, q, 1, 1, 2, sc, ix) == BM_ERR_ARG,
          "k > range count");
    bm_cpu_knn_free(idx);
    bm_cpu_knn_free(NULL);
}

static void test_cpu_exactness_matrix(void)
{
    uint64_t rng = 0x10930001ull;
    struct shape { uint32_t m, n, d, k; } shapes[] = {
        {1, 1, 1, 1},
        {3, 7, 7, 5},
        {7, 19, 17, 16},
        {17, 129, 33, 32},
        {33, 257, 65, 64},
        {65, 513, 128, 128},
        {19, 1025, 384, 16},
        {35, 600, 768, 16},
        {1, 600, 1024, 16},
        {9, 129, 2100, 16}, // multi-pass D > KC_MAX (FP32 KC=2048)
    };
    const bm_knn_metric mets[3] = {BM_KNN_IP, BM_KNN_COSINE, BM_KNN_L2};
    const bm_knn_dtype dts[2] = {BM_KNN_F32, BM_KNN_F16};

    for (size_t si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        uint32_t m = shapes[si].m, n = shapes[si].n, d = shapes[si].d,
                 k = shapes[si].k;
        for (int di = 0; di < 2; di++) {
            size_t eb = dts[di] == BM_KNN_F16 ? 2u : 4u;
            void *db = malloc((size_t)n * d * eb);
            void *q = malloc((size_t)m * d * eb);
            float *gs = malloc((size_t)m * k * sizeof(float));
            uint32_t *gi = malloc((size_t)m * k * sizeof(uint32_t));
            fill_random(db, (size_t)n * d, dts[di], &rng);
            fill_random(q, (size_t)m * d, dts[di], &rng);

            for (int mi = 0; mi < 3; mi++) {
                bm_knn_desc desc = {
                    .metric = mets[mi], .dtype = dts[di], .dim = d,
                    .db_count = n, .topk = k
                };
                uint32_t tlist[3] = {0u, 1u, 2u};
                size_t nt = (si == 4u || si == 7u) ? 3u : 1u;
                for (size_t ti = 0u; ti < nt; ti++) {
                    bm_cpu_knn *idx = NULL;
                    CHECK(bm_cpu_knn_create(&desc, db, tlist[ti], &idx) == BM_OK,
                          "cpu create si=%zu di=%d mi=%d t=%u", si, di, mi,
                          tlist[ti]);
                    CHECK(bm_cpu_knn_search(idx, m, q, k, gs, gi) == BM_OK,
                          "cpu search si=%zu di=%d mi=%d t=%u", si, di, mi,
                          tlist[ti]);
                    char lbl[96];
                    snprintf(lbl, sizeof lbl, "cpu(%ux%ux%ux%u dt=%d m=%d t=%u)",
                             m, n, d, k, di, mi, tlist[ti]);
                    verify_topk(&desc, db, m, q, 0u, n, k, gs, gi, 0, lbl);
                    bm_cpu_knn_free(idx);
                }
            }
            free(db); free(q); free(gs); free(gi);
        }
    }
}

static void test_cpu_adversarial_and_canaries(void)
{
    const bm_knn_metric mets[3] = {BM_KNN_IP, BM_KNN_COSINE, BM_KNN_L2};
    const bm_knn_dtype dts[2] = {BM_KNN_F32, BM_KNN_F16};

    // 1. All-equal scores -> strictly 0, 1, ..., K-1.
    for (int di = 0; di < 2; di++) {
        uint32_t m = 35, n = 150, d = 64, k = 16;
        size_t eb = dts[di] == BM_KNN_F16 ? 2u : 4u;
        void *db = malloc((size_t)n * d * eb);
        void *q = malloc((size_t)m * d * eb);
        float *gs = malloc((size_t)m * k * sizeof(float));
        uint32_t *gi = malloc((size_t)m * k * sizeof(uint32_t));
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            if (dts[di] == BM_KNN_F16) ((uint16_t *)db)[i] = f32_to_f16(1.25f);
            else ((float *)db)[i] = 1.25f;
        }
        for (size_t i = 0u; i < (size_t)m * d; i++) {
            if (dts[di] == BM_KNN_F16) ((uint16_t *)q)[i] = f32_to_f16(0.5f);
            else ((float *)q)[i] = 0.5f;
        }
        for (int mi = 0; mi < 3; mi++) {
            bm_knn_desc desc = {mets[mi], dts[di], d, n, k};
            bm_cpu_knn *idx = NULL;
            CHECK(bm_cpu_knn_create(&desc, db, 0, &idx) == BM_OK, "eq create");
            CHECK(bm_cpu_knn_search(idx, m, q, k, gs, gi) == BM_OK, "eq search");
            verify_topk(&desc, db, m, q, 0u, n, k, gs, gi, 1, "cpu-all-equal");
            bm_cpu_knn_free(idx);
        }
        free(db); free(q); free(gs); free(gi);
    }

    // 2. Zero-norm vectors in COSINE -> 0.0f, never NaN, deterministic order.
    for (int di = 0; di < 2; di++) {
        uint32_t m = 18, n = 130, d = 33, k = 8;
        size_t eb = dts[di] == BM_KNN_F16 ? 2u : 4u;
        void *db = calloc((size_t)n * d, eb);
        void *q = calloc((size_t)m * d, eb);
        // Make some DB rows and some queries non-zero (negative & positive).
        uint64_t rng = 0x993311ull;
        fill_random((uint8_t *)db + (size_t)5u * d * eb, (size_t)40u * d,
                    dts[di], &rng);
        fill_random((uint8_t *)q + (size_t)3u * d * eb, (size_t)10u * d,
                    dts[di], &rng);
        float *gs = malloc((size_t)m * k * sizeof(float));
        uint32_t *gi = malloc((size_t)m * k * sizeof(uint32_t));
        bm_knn_desc desc = {BM_KNN_COSINE, dts[di], d, n, k};
        bm_cpu_knn *idx = NULL;
        CHECK(bm_cpu_knn_create(&desc, db, 0, &idx) == BM_OK, "zero cos create");
        CHECK(bm_cpu_knn_search(idx, m, q, k, gs, gi) == BM_OK, "zero cos run");
        verify_topk(&desc, db, m, q, 0u, n, k, gs, gi, 0, "cpu-zero-cosine");
        // Row 0 is all zeros -> every score must be +0.0f and indices 0..k-1.
        for (uint32_t u = 0u; u < k; u++) {
            CHECK(gs[u] == 0.0f && !signbit(gs[u]) && gi[u] == u,
                  "cpu zero query cosine u=%u got (%g,%u)", u, (double)gs[u],
                  gi[u]);
        }
        bm_cpu_knn_free(idx);
        free(db); free(q); free(gs); free(gi);
    }

    // 3. Exact duplicate q == db[j] in L2 -> dist == 0.0f, never negative.
    for (int di = 0; di < 2; di++) {
        uint32_t m = 17, n = 200, d = 65, k = 8;
        size_t eb = dts[di] == BM_KNN_F16 ? 2u : 4u;
        void *db = malloc((size_t)n * d * eb);
        void *q = malloc((size_t)m * d * eb);
        uint64_t rng = 0x555511ull;
        fill_random(db, (size_t)n * d, dts[di], &rng);
        for (uint32_t r = 0u; r < m; r++) {
            uint32_t dup_j = (r * 11u + 7u) % n;
            memcpy((uint8_t *)q + (size_t)r * d * eb,
                   (uint8_t *)db + (size_t)dup_j * d * eb, (size_t)d * eb);
        }
        float *gs = malloc((size_t)m * k * sizeof(float));
        uint32_t *gi = malloc((size_t)m * k * sizeof(uint32_t));
        bm_knn_desc desc = {BM_KNN_L2, dts[di], d, n, k};
        bm_cpu_knn *idx = NULL;
        CHECK(bm_cpu_knn_create(&desc, db, 0, &idx) == BM_OK, "dup l2 create");
        CHECK(bm_cpu_knn_search(idx, m, q, k, gs, gi) == BM_OK, "dup l2 run");
        for (uint32_t r = 0u; r < m; r++) {
            uint32_t dup_j = (r * 11u + 7u) % n;
            CHECK(gs[r * k] == 0.0f && !signbit(gs[r * k]) && gi[r * k] == dup_j,
                  "cpu dup L2 row=%u expected (0,%u) got (%g,%u)", r, dup_j,
                  (double)gs[r * k], gi[r * k]);
        }
        verify_topk(&desc, db, m, q, 0u, n, k, gs, gi, 0, "cpu-dup-l2");
        bm_cpu_knn_free(idx);
        free(db); free(q); free(gs); free(gi);
    }

    // 4. FP16 canceling-sum trap: +1024 + delta - 1024 proving strict f32 acc!
    //    In binary16, 1024 + 0.125 rounds back to 1024.0 (0.0 residual), while
    //    float32 keeps exact 0.125, 0.25, 0.375, 0.50!
    {
        uint32_t m = 18, n = 128, d = 64, k = 8;
        uint16_t *db = calloc((size_t)n * d, sizeof(uint16_t));
        uint16_t *q = calloc((size_t)m * d, sizeof(uint16_t));
        for (uint32_t r = 0u; r < m; r++) {
            q[r * d + 0u] = f32_to_f16(32.0f);
            q[r * d + 1u] = f32_to_f16(1.0f);
            q[r * d + 2u] = f32_to_f16(-32.0f);
        }
        for (uint32_t j = 0u; j < n; j++) {
            db[j * d + 0u] = f32_to_f16(32.0f); // +1024
            db[j * d + 1u] = f32_to_f16((float)(j + 1u) * 0.0078125f); // j/128
            db[j * d + 2u] = f32_to_f16(32.0f); // -1024
        }
        float *gs = malloc((size_t)m * k * sizeof(float));
        uint32_t *gi = malloc((size_t)m * k * sizeof(uint32_t));
        bm_knn_desc desc = {BM_KNN_IP, BM_KNN_F16, d, n, k};
        bm_cpu_knn *idx = NULL;
        CHECK(bm_cpu_knn_create(&desc, db, 0, &idx) == BM_OK, "cancel create");
        CHECK(bm_cpu_knn_search(idx, m, q, k, gs, gi) == BM_OK, "cancel run");
        verify_topk(&desc, db, m, q, 0u, n, k, gs, gi, 1, "cpu-f16-cancel-sum");
        bm_cpu_knn_free(idx);
        free(db); free(q); free(gs); free(gi);
    }

    // 5. L2 catastrophic cancellation trap: 1000.0 + 1e-3 * noise!
    {
        uint32_t m = 18, n = 200, d = 64, k = 8;
        float *db = malloc((size_t)n * d * sizeof(float));
        float *q = malloc((size_t)m * d * sizeof(float));
        uint64_t rng = 0x777793ull;
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            db[i] = 1000.0f + 1e-3f * rng_f32(&rng);
        }
        for (size_t i = 0u; i < (size_t)m * d; i++) {
            q[i] = 1000.0f + 1e-3f * rng_f32(&rng);
        }
        float *gs = malloc((size_t)m * k * sizeof(float));
        uint32_t *gi = malloc((size_t)m * k * sizeof(uint32_t));
        bm_knn_desc desc = {BM_KNN_L2, BM_KNN_F32, d, n, k};
        bm_cpu_knn *idx = NULL;
        CHECK(bm_cpu_knn_create(&desc, db, 0, &idx) == BM_OK, "l2 cancel cr");
        CHECK(bm_cpu_knn_search(idx, m, q, k, gs, gi) == BM_OK, "l2 cancel run");
        verify_topk(&desc, db, m, q, 0u, n, k, gs, gi, 1, "cpu-l2-cancel-trap");
        bm_cpu_knn_free(idx);
        free(db); free(q); free(gs); free(gi);
    }

    // 6. 0xA5 guard canaries on bm_cpu_knn_search_range!
    {
        uint32_t m = 19, n = 500, d = 48, k = 12;
        uint32_t db_start = 137, db_count = 211;
        float *db = malloc((size_t)n * d * sizeof(float));
        float *q = malloc((size_t)m * d * sizeof(float));
        uint64_t rng = 0xAABBCCull;
        fill_random(db, (size_t)n * d, BM_KNN_F32, &rng);
        fill_random(q, (size_t)m * d, BM_KNN_F32, &rng);

        const size_t pad = 64u;
        const size_t pay = (size_t)m * k * sizeof(float);
        uint8_t *s_raw = malloc(pay + 2u * pad);
        uint8_t *i_raw = malloc(pay + 2u * pad);
        memset(s_raw, 0xA5, pay + 2u * pad);
        memset(i_raw, 0xA5, pay + 2u * pad);

        bm_knn_desc desc = {BM_KNN_L2, BM_KNN_F32, d, n, k};
        bm_cpu_knn *idx = NULL;
        CHECK(bm_cpu_knn_create(&desc, db, 0, &idx) == BM_OK, "canary create");
        CHECK(bm_cpu_knn_search_range(idx, m, q, db_start, db_count, k,
                                      (float *)(s_raw + pad),
                                      (uint32_t *)(i_raw + pad)) == BM_OK,
              "canary range search");
        for (size_t b = 0u; b < pad; b++) {
            CHECK(s_raw[b] == 0xA5 && s_raw[pad + pay + b] == 0xA5,
                  "cpu scores canary clobbered at %zu", b);
            CHECK(i_raw[b] == 0xA5 && i_raw[pad + pay + b] == 0xA5,
                  "cpu indices canary clobbered at %zu", b);
        }
        verify_topk(&desc, db, m, q, db_start, db_count, k,
                    (const float *)(s_raw + pad),
                    (const uint32_t *)(i_raw + pad), 0, "cpu-range-canary");
        bm_cpu_knn_free(idx);
        free(s_raw); free(i_raw); free(db); free(q);
    }
}

typedef struct cpu_tsan_arg {
    bm_cpu_knn *idx;
    const bm_knn_desc *desc;
    const void *db;
    const void *q;
    uint32_t m, k;
    int tid;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *p)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)p;
    float *gs = malloc((size_t)a->m * a->k * sizeof(float));
    uint32_t *gi = malloc((size_t)a->m * a->k * sizeof(uint32_t));
    for (int it = 0; it < 4; it++) {
        bm_status st = bm_cpu_knn_search(a->idx, a->m, a->q, a->k, gs, gi);
        CHECK(st == BM_OK, "cpu tsan worker=%d it=%d st=%d", a->tid, it, st);
        if (it == 0) {
            verify_topk(a->desc, a->db, a->m, a->q, 0u, a->desc->db_count, a->k,
                        gs, gi, 0, "cpu-tsan");
        }
    }
    free(gs);
    free(gi);
    return NULL;
}

static void test_cpu_concurrency(void)
{
    uint32_t m = 33, n = 600, d = 64, k = 16;
    float *db = malloc((size_t)n * d * sizeof(float));
    float *q = malloc((size_t)m * d * sizeof(float));
    uint64_t rng = 0x424293ull;
    fill_random(db, (size_t)n * d, BM_KNN_F32, &rng);
    fill_random(q, (size_t)m * d, BM_KNN_F32, &rng);
    bm_knn_desc desc = {BM_KNN_COSINE, BM_KNN_F32, d, n, k};
    bm_cpu_knn *idx = NULL;
    CHECK(bm_cpu_knn_create(&desc, db, 0, &idx) == BM_OK, "cpu tsan create");

    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int t = 0; t < 4; t++) {
        args[t] = (cpu_tsan_arg){idx, &desc, db, q, m, k, t};
        pthread_create(&th[t], NULL, cpu_tsan_worker, &args[t]);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
    }
    bm_cpu_knn_free(idx);
    free(db);
    free(q);
}

// ============================================================================
// HW Tests: Metal GPU, Whole-Machine HETERO/AUTO, Private, Offsets, Apple, TSan
// ============================================================================

static void test_hw_validation_and_private(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    float db[32 * 16] = {0};
    bm_knn_desc good = {BM_KNN_IP, BM_KNN_F32, 16, 32, 4};
    bm_gpu_knn *idx = NULL;
    char msg[256] = {0};

    CHECK(bm_gpu_knn_create(NULL, (__bridge void *)q, &good, db, &idx, msg,
                            sizeof msg) == BM_OK &&
              idx != NULL,
          "gpu null dev derives queue device");
    bm_gpu_knn_free(idx);
    idx = NULL;
    CHECK(bm_gpu_knn_create((__bridge void *)dev, NULL, &good, db, &idx, msg,
                            sizeof msg) == BM_OK &&
              idx != NULL,
          "gpu null queue creates default queue");
    bm_gpu_knn_free(idx);
    idx = NULL;
    CHECK(bm_gpu_knn_create(NULL, NULL, &good, db, &idx, msg, sizeof msg) ==
                  BM_OK &&
              idx != NULL,
          "gpu null dev and queue use system defaults");
    bm_gpu_knn_free(idx);
    idx = NULL;
    CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, NULL, db,
                            &idx, msg, sizeof msg) == BM_ERR_ARG,
          "gpu null desc");
    CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, &good,
                            NULL, &idx, msg, sizeof msg) == BM_ERR_ARG,
          "gpu null db");
    CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, &good, db,
                            NULL, msg, sizeof msg) == BM_ERR_ARG,
          "gpu null out");
    bm_knn_desc bad = good;
    bad.topk = 33;
    CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, &bad, db,
                            &idx, msg, sizeof msg) == BM_ERR_ARG,
          "gpu topk>db");

    uint64_t rng = 0x881122ull;
    fill_random(db, 32u * 16u, BM_KNN_F32, &rng);
    CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, &good, db,
                            &idx, msg, sizeof msg) == BM_OK,
          "gpu create: %s", msg);
    CHECK(bm_gpu_knn_prepare(idx, (bm_knn_mode)9, msg, sizeof msg) == BM_ERR_ARG,
          "gpu bad mode prepare");
    CHECK(bm_gpu_knn_prepare(idx, BM_KNN_GPU, msg, sizeof msg) == BM_OK,
          "gpu prepare: %s", msg);

    id<MTLBuffer> qb_sh = [dev newBufferWithLength:256
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> sb_sh = [dev newBufferWithLength:256
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> ib_sh = [dev newBufferWithLength:256
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> qb_pr =
        [dev newBufferWithLength:256 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> sb_pr =
        [dev newBufferWithLength:256 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> ib_pr =
        [dev newBufferWithLength:256 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> tiny =
        [dev newBufferWithLength:8 options:MTLResourceStorageModeShared];

    fill_random(qb_sh.contents, 4u * 16u, BM_KNN_F32, &rng);

    // Search validation
    CHECK(bm_gpu_knn_search(idx, 0, (__bridge void *)qb_sh, 4,
                            (__bridge void *)sb_sh, (__bridge void *)ib_sh,
                            BM_KNN_GPU, NULL) == BM_ERR_ARG,
          "gpu m==0");
    CHECK(bm_gpu_knn_search(idx, 4, (__bridge void *)qb_sh, 0,
                            (__bridge void *)sb_sh, (__bridge void *)ib_sh,
                            BM_KNN_GPU, NULL) == BM_ERR_ARG,
          "gpu k==0");
    CHECK(bm_gpu_knn_search(idx, 4, (__bridge void *)qb_sh, 33,
                            (__bridge void *)sb_sh, (__bridge void *)ib_sh,
                            BM_KNN_GPU, NULL) == BM_ERR_ARG,
          "gpu k>n");
    CHECK(bm_gpu_knn_search(idx, 4, (__bridge void *)tiny, 4,
                            (__bridge void *)sb_sh, (__bridge void *)ib_sh,
                            BM_KNN_GPU, NULL) == BM_ERR_ARG,
          "gpu undersized q");
    CHECK(bm_gpu_knn_search(idx, 4, (__bridge void *)qb_sh, 4,
                            (__bridge void *)sb_sh, (__bridge void *)sb_sh,
                            BM_KNN_GPU, NULL) == BM_ERR_ARG,
          "gpu overlap sb/ib");

    // Encode validation (misaligned 2-byte offset, undersized, overlapping)
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_knn_encode(idx, (__bridge void *)cb, 2, (__bridge void *)qb_sh,
                            2, 4, (__bridge void *)sb_sh, 0,
                            (__bridge void *)ib_sh, 0) == BM_ERR_ARG,
          "encode misaligned q_off");
    CHECK(bm_gpu_knn_encode(idx, (__bridge void *)cb, 2, (__bridge void *)qb_sh,
                            0, 4, (__bridge void *)sb_sh, 2,
                            (__bridge void *)ib_sh, 0) == BM_ERR_ARG,
          "encode misaligned scores_off");
    CHECK(bm_gpu_knn_encode(idx, (__bridge void *)cb, 2, (__bridge void *)qb_sh,
                            0, 4, (__bridge void *)sb_sh, 0,
                            (__bridge void *)ib_sh, 2) == BM_ERR_ARG,
          "encode misaligned indices_off");
    CHECK(bm_gpu_knn_encode(idx, (__bridge void *)cb, 2, (__bridge void *)qb_sh,
                            0, 4, (__bridge void *)sb_sh, 0,
                            (__bridge void *)sb_sh, 16) == BM_ERR_ARG,
          "encode overlapping slices");

    // Strict MTLStorageModePrivate checks on ALL 3 buffer slots!
    // Rejected on CPU and HETERO for EACH of q_buf, scores_buf, indices_buf.
    const bm_knn_mode reject_modes[2] = {BM_KNN_CPU, BM_KNN_HETERO};
    for (int rmi = 0; rmi < 2; rmi++) {
        bm_knn_mode md = reject_modes[rmi];
        CHECK(bm_gpu_knn_search(idx, 4, (__bridge void *)qb_pr, 4,
                                (__bridge void *)sb_sh, (__bridge void *)ib_sh,
                                md, NULL) == BM_ERR_ARG,
              "private q_buf rejected mode=%d", md);
        CHECK(bm_gpu_knn_search(idx, 4, (__bridge void *)qb_sh, 4,
                                (__bridge void *)sb_pr, (__bridge void *)ib_sh,
                                md, NULL) == BM_ERR_ARG,
              "private scores_buf rejected mode=%d", md);
        CHECK(bm_gpu_knn_search(idx, 4, (__bridge void *)qb_sh, 4,
                                (__bridge void *)sb_sh, (__bridge void *)ib_pr,
                                md, NULL) == BM_ERR_ARG,
              "private indices_buf rejected mode=%d", md);
    }

    // Accepted on GPU and AUTO with ALL 3 buffers private!
    id<MTLCommandBuffer> up = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [up blitCommandEncoder];
    [bl copyFromBuffer:qb_sh sourceOffset:0 toBuffer:qb_pr destinationOffset:0 size:256];
    [bl endEncoding];
    [up commit];
    [up waitUntilCompleted];

    const bm_knn_mode ok_modes[2] = {BM_KNN_GPU, BM_KNN_AUTO};
    for (int omi = 0; omi < 2; omi++) {
        double gpu_ns = 0.0;
        CHECK(bm_gpu_knn_search(idx, 4, (__bridge void *)qb_pr, 4,
                                (__bridge void *)sb_pr, (__bridge void *)ib_pr,
                                ok_modes[omi], &gpu_ns) == BM_OK,
              "private accepted mode=%d", ok_modes[omi]);
        id<MTLCommandBuffer> dn = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl2 = [dn blitCommandEncoder];
        [bl2 copyFromBuffer:sb_pr sourceOffset:0 toBuffer:sb_sh destinationOffset:0 size:64];
        [bl2 copyFromBuffer:ib_pr sourceOffset:0 toBuffer:ib_sh destinationOffset:0 size:64];
        [bl2 endEncoding];
        [dn commit];
        [dn waitUntilCompleted];
        verify_topk(&good, db, 4, qb_sh.contents, 0u, 32u, 4u,
                    (const float *)sb_sh.contents,
                    (const uint32_t *)ib_sh.contents, 0, "hw-private-all3");
    }

    bm_gpu_knn_free(idx);
    bm_gpu_knn_free(NULL);
}

static void test_hw_exactness_and_adversarial(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    uint64_t rng = 0x20930001ull;
    struct shape { uint32_t m, n, d, k; } shapes[] = {
        {1, 1, 1, 1},
        {3, 7, 7, 5},
        {7, 19, 17, 16},
        {17, 129, 33, 32},
        {33, 257, 65, 64},
        {65, 4097, 65, 128},
        {16, 1025, 384, 16},
        {64, 1024, 768, 32},
        {9, 257, 2100, 16},
    };
    const bm_knn_metric mets[3] = {BM_KNN_IP, BM_KNN_COSINE, BM_KNN_L2};
    const bm_knn_dtype dts[2] = {BM_KNN_F32, BM_KNN_F16};
    const bm_knn_mode modes[3] = {BM_KNN_GPU, BM_KNN_HETERO, BM_KNN_AUTO};

    for (size_t si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        uint32_t m = shapes[si].m, n = shapes[si].n, d = shapes[si].d,
                 k = shapes[si].k;
        for (int di = 0; di < 2; di++) {
            size_t eb = dts[di] == BM_KNN_F16 ? 2u : 4u;
            void *db = malloc((size_t)n * d * eb);
            void *qh = malloc((size_t)m * d * eb);
            fill_random(db, (size_t)n * d, dts[di], &rng);
            fill_random(qh, (size_t)m * d, dts[di], &rng);
            id<MTLBuffer> qb = [dev newBufferWithBytes:qh
                                                length:(size_t)m * d * eb
                                               options:MTLResourceStorageModeShared];
            id<MTLBuffer> sb =
                [dev newBufferWithLength:(size_t)m * k * sizeof(float)
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ib =
                [dev newBufferWithLength:(size_t)m * k * sizeof(uint32_t)
                                 options:MTLResourceStorageModeShared];

            for (int mi = 0; mi < 3; mi++) {
                bm_knn_desc desc = {mets[mi], dts[di], d, n, k};
                bm_gpu_knn *idx = NULL;
                char msg[256] = {0};
                CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q,
                                        &desc, db, &idx, msg, sizeof msg) == BM_OK,
                      "hw create si=%zu di=%d mi=%d: %s", si, di, mi, msg);
                for (int mdi = 0; mdi < 3; mdi++) {
                    CHECK(bm_gpu_knn_search(idx, m, (__bridge void *)qb, k,
                                            (__bridge void *)sb,
                                            (__bridge void *)ib, modes[mdi],
                                            NULL) == BM_OK,
                          "hw search si=%zu di=%d mi=%d md=%d", si, di, mi,
                          modes[mdi]);
                    char lbl[96];
                    snprintf(lbl, sizeof lbl, "hw(%ux%ux%ux%u dt=%d m=%d md=%d)",
                             m, n, d, k, di, mi, modes[mdi]);
                    verify_topk(&desc, db, m, qh, 0u, n, k,
                                (const float *)sb.contents,
                                (const uint32_t *)ib.contents, 0, lbl);
                }
                bm_gpu_knn_free(idx);
            }
            free(db);
            free(qh);
        }
    }

    // GPU + HETERO adversarial traps:
    // (a) All-equal scores (strictly 0..K-1)
    // (b) Zero-norm COSINE (0.0f, no NaN)
    // (c) Duplicate L2 (0.0f, never negative)
    // (d) FP16 canceling-sum (+1024 + delta - 1024 -> strict float32 acc!)
    // (e) L2 catastrophic cancellation (1000.0 + 1e-3 * noise -> single-CB direct fallback!)
    {
        uint32_t m = 35, n = 256, d = 64, k = 16;
        uint16_t *db = calloc((size_t)n * d, sizeof(uint16_t));
        uint16_t *qh = calloc((size_t)m * d, sizeof(uint16_t));
        for (uint32_t r = 0u; r < m; r++) {
            qh[r * d + 0u] = f32_to_f16(32.0f);
            qh[r * d + 1u] = f32_to_f16(1.0f);
            qh[r * d + 2u] = f32_to_f16(-32.0f);
        }
        for (uint32_t j = 0u; j < n; j++) {
            db[j * d + 0u] = f32_to_f16(32.0f);
            db[j * d + 1u] = f32_to_f16((float)(j + 1u) * 0.00390625f);
            db[j * d + 2u] = f32_to_f16(32.0f);
        }
        bm_knn_desc desc = {BM_KNN_IP, BM_KNN_F16, d, n, k};
        bm_gpu_knn *idx = NULL;
        CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, &desc,
                                db, &idx, NULL, 0) == BM_OK,
              "hw f16 cancel create");
        id<MTLBuffer> qb = [dev newBufferWithBytes:qh length:(size_t)m * d * 2u
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb = [dev newBufferWithLength:(size_t)m * k * 4u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib = [dev newBufferWithLength:(size_t)m * k * 4u
                                            options:MTLResourceStorageModeShared];
        for (int mdi = 0; mdi < 2; mdi++) {
            bm_knn_mode md = mdi == 0 ? BM_KNN_GPU : BM_KNN_HETERO;
            CHECK(bm_gpu_knn_search(idx, m, (__bridge void *)qb, k,
                                    (__bridge void *)sb, (__bridge void *)ib,
                                    md, NULL) == BM_OK,
                  "hw f16 cancel search");
            verify_topk(&desc, db, m, qh, 0u, n, k, (const float *)sb.contents,
                        (const uint32_t *)ib.contents, 1, "hw-f16-cancel-sum");
        }
        bm_gpu_knn_free(idx);
        free(db);
        free(qh);
    }
    {
        uint32_t m = 35, n = 256, d = 64, k = 12;
        float *db = malloc((size_t)n * d * sizeof(float));
        float *qh = malloc((size_t)m * d * sizeof(float));
        uint64_t r2 = 0x998877ull;
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            db[i] = 1000.0f + 1e-3f * rng_f32(&r2);
        }
        for (size_t i = 0u; i < (size_t)m * d; i++) {
            qh[i] = 1000.0f + 1e-3f * rng_f32(&r2);
        }
        // Make row 0 an exact duplicate of db[173] too!
        memcpy(qh, db + (size_t)173u * d, (size_t)d * sizeof(float));

        bm_knn_desc desc = {BM_KNN_L2, BM_KNN_F32, d, n, k};
        bm_gpu_knn *idx = NULL;
        CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, &desc,
                                db, &idx, NULL, 0) == BM_OK,
              "hw l2 cancel create");
        id<MTLBuffer> qb = [dev newBufferWithBytes:qh length:(size_t)m * d * 4u
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb = [dev newBufferWithLength:(size_t)m * k * 4u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib = [dev newBufferWithLength:(size_t)m * k * 4u
                                            options:MTLResourceStorageModeShared];
        for (int mdi = 0; mdi < 2; mdi++) {
            bm_knn_mode md = mdi == 0 ? BM_KNN_GPU : BM_KNN_HETERO;
            CHECK(bm_gpu_knn_search(idx, m, (__bridge void *)qb, k,
                                    (__bridge void *)sb, (__bridge void *)ib,
                                    md, NULL) == BM_OK,
                  "hw l2 cancel search");
            const float *gs = (const float *)sb.contents;
            const uint32_t *gi = (const uint32_t *)ib.contents;
            CHECK(gs[0] == 0.0f && !signbit(gs[0]) && gi[0] == 173u,
                  "hw l2 dup row0 got (%g,%u)", (double)gs[0], gi[0]);
            verify_topk(&desc, db, m, qh, 0u, n, k, gs, gi, 1,
                        "hw-l2-cancel-trap");
        }
        bm_gpu_knn_free(idx);
        free(db);
        free(qh);
    }
    {
        // All-equal scores + zero-norm cosine on GPU and HETERO.
        uint32_t m = 18, n = 160, d = 48, k = 10;
        float *db = calloc((size_t)n * d, sizeof(float));
        float *qh = calloc((size_t)m * d, sizeof(float));
        bm_knn_desc desc = {BM_KNN_COSINE, BM_KNN_F32, d, n, k};
        bm_gpu_knn *idx = NULL;
        CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, &desc,
                                db, &idx, NULL, 0) == BM_OK,
              "hw zero cos create");
        id<MTLBuffer> qb = [dev newBufferWithBytes:qh length:(size_t)m * d * 4u
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb = [dev newBufferWithLength:(size_t)m * k * 4u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib = [dev newBufferWithLength:(size_t)m * k * 4u
                                            options:MTLResourceStorageModeShared];
        for (int mdi = 0; mdi < 2; mdi++) {
            bm_knn_mode md = mdi == 0 ? BM_KNN_GPU : BM_KNN_HETERO;
            CHECK(bm_gpu_knn_search(idx, m, (__bridge void *)qb, k,
                                    (__bridge void *)sb, (__bridge void *)ib,
                                    md, NULL) == BM_OK,
                  "hw zero cos search");
            verify_topk(&desc, db, m, qh, 0u, n, k, (const float *)sb.contents,
                        (const uint32_t *)ib.contents, 1, "hw-zero-cosine");
        }
        bm_gpu_knn_free(idx);
        free(db);
        free(qh);
    }
}

static void test_hw_encode_offsets_and_chaining(id<MTLDevice> dev,
                                                id<MTLCommandQueue> q)
{
    const size_t offs[3] = {4u, 16u, 64u};
    uint64_t rng = 0x334455ull;
    uint32_t m = 17, n = 320, d = 64, k = 12;
    uint16_t *db = malloc((size_t)n * d * 2u);
    uint16_t *q1 = malloc((size_t)m * d * 2u);
    uint16_t *q2 = malloc((size_t)m * d * 2u);
    fill_random(db, (size_t)n * d, BM_KNN_F16, &rng);
    fill_random(q1, (size_t)m * d, BM_KNN_F16, &rng);
    fill_random(q2, (size_t)m * d, BM_KNN_F16, &rng);

    bm_knn_desc desc = {BM_KNN_L2, BM_KNN_F16, d, n, k};
    bm_gpu_knn *idx = NULL;
    CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, &desc, db,
                            &idx, NULL, 0) == BM_OK,
          "encode offset create");

    const size_t qb_len = (size_t)m * d * 2u;
    const size_t ob_len = (size_t)m * k * 4u;

    for (int oi = 0; oi < 3; oi++) {
        size_t off = offs[oi];
        size_t tail = 64u;
        id<MTLBuffer> qb =
            [dev newBufferWithLength:off + qb_len + tail
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb =
            [dev newBufferWithLength:off + ob_len + tail
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib =
            [dev newBufferWithLength:off + ob_len + tail
                             options:MTLResourceStorageModeShared];
        memset(qb.contents, 0xA5, qb.length);
        memset(sb.contents, 0xA5, sb.length);
        memset(ib.contents, 0xA5, ib.length);
        memcpy((uint8_t *)qb.contents + off, q1, qb_len);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_knn_encode(idx, (__bridge void *)cb, m,
                                (__bridge void *)qb, off, k,
                                (__bridge void *)sb, off, (__bridge void *)ib,
                                off) == BM_OK,
              "encode off=%zu", off);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "encode cb ok");

        const uint8_t *sp = (const uint8_t *)sb.contents;
        const uint8_t *ip = (const uint8_t *)ib.contents;
        for (size_t b = 0u; b < off; b++) {
            CHECK(sp[b] == 0xA5 && ip[b] == 0xA5,
                  "encode leading canary off=%zu b=%zu", off, b);
        }
        for (size_t b = 0u; b < tail; b++) {
            CHECK(sp[off + ob_len + b] == 0xA5 && ip[off + ob_len + b] == 0xA5,
                  "encode trailing canary off=%zu b=%zu", off, b);
        }
        verify_topk(&desc, db, m, q1, 0u, n, k, (const float *)(sp + off),
                    (const uint32_t *)(ip + off), 0, "hw-encode-offset");
    }

    // Two distinct bm_gpu_knn_encode calls chained inside ONE MTLCommandBuffer!
    id<MTLBuffer> qb_all =
        [dev newBufferWithLength:2u * qb_len + 64u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> sb_all =
        [dev newBufferWithLength:2u * ob_len + 64u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> ib_all =
        [dev newBufferWithLength:2u * ob_len + 64u
                         options:MTLResourceStorageModeShared];
    memcpy((uint8_t *)qb_all.contents, q1, qb_len);
    memcpy((uint8_t *)qb_all.contents + qb_len + 16u, q2, qb_len);

    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_knn_encode(idx, (__bridge void *)cb2, m,
                            (__bridge void *)qb_all, 0u, k,
                            (__bridge void *)sb_all, 0u,
                            (__bridge void *)ib_all, 0u) == BM_OK,
          "chain encode 1");
    CHECK(bm_gpu_knn_encode(idx, (__bridge void *)cb2, m,
                            (__bridge void *)qb_all, qb_len + 16u, k,
                            (__bridge void *)sb_all, ob_len + 16u,
                            (__bridge void *)ib_all, ob_len + 16u) == BM_OK,
          "chain encode 2");
    [cb2 commit];
    [cb2 waitUntilCompleted];
    CHECK(cb2.status == MTLCommandBufferStatusCompleted, "chain cb completed");
    verify_topk(&desc, db, m, q1, 0u, n, k, (const float *)sb_all.contents,
                (const uint32_t *)ib_all.contents, 0, "hw-chain-1");
    verify_topk(&desc, db, m, q2, 0u, n, k,
                (const float *)((const uint8_t *)sb_all.contents + ob_len + 16u),
                (const uint32_t *)((const uint8_t *)ib_all.contents + ob_len +
                                   16u),
                0, "hw-chain-2");

    bm_gpu_knn_free(idx);
    free(db);
    free(q1);
    free(q2);
}

static void test_hw_apple_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint64_t rng = 0x771193ull;
    const uint32_t m = 64, n = 512, d = 128, k = 16;

    // 1. Accelerate cblas_sgemm FP32 IP parity against CPU + GPU + HETERO.
    {
        float *db = malloc((size_t)n * d * sizeof(float));
        float *qh = malloc((size_t)m * d * sizeof(float));
        float *scores_full = malloc((size_t)m * n * sizeof(float));
        fill_random(db, (size_t)n * d, BM_KNN_F32, &rng);
        fill_random(qh, (size_t)m * d, BM_KNN_F32, &rng);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)n,
                    (int)d, 1.0f, qh, (int)d, db, (int)d, 0.0f, scores_full,
                    (int)n);

        bm_knn_desc desc = {BM_KNN_IP, BM_KNN_F32, d, n, k};
        bm_gpu_knn *idx = NULL;
        CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, &desc,
                                db, &idx, NULL, 0) == BM_OK,
              "apple cblas create");
        id<MTLBuffer> qb = [dev newBufferWithBytes:qh length:(size_t)m * d * 4u
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb = [dev newBufferWithLength:(size_t)m * k * 4u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib = [dev newBufferWithLength:(size_t)m * k * 4u
                                            options:MTLResourceStorageModeShared];
        CHECK(bm_gpu_knn_search(idx, m, (__bridge void *)qb, k,
                                (__bridge void *)sb, (__bridge void *)ib,
                                BM_KNN_HETERO, NULL) == BM_OK,
              "apple cblas hetero");
        const float *gs = (const float *)sb.contents;
        const uint32_t *gi = (const uint32_t *)ib.contents;
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t u = 0u; u < k; u++) {
                float cblas_v = scores_full[(size_t)r * n + gi[r * k + u]];
                CHECK(fabsf(gs[r * k + u] - cblas_v) <= 1e-3f,
                      "cblas parity r=%u u=%u ours=%g cblas=%g", r, u,
                      (double)gs[r * k + u], (double)cblas_v);
            }
        }
        bm_gpu_knn_free(idx);
        free(db);
        free(qh);
        free(scores_full);
    }

    // 2. MPSMatrixMultiplication + MPSGraph (Level0) FP16 IP parity.
    {
        uint16_t *db = malloc((size_t)n * d * 2u);
        uint16_t *qh = malloc((size_t)m * d * 2u);
        fill_random(db, (size_t)n * d, BM_KNN_F16, &rng);
        fill_random(qh, (size_t)m * d, BM_KNN_F16, &rng);

        bm_knn_desc desc = {BM_KNN_IP, BM_KNN_F16, d, n, k};
        bm_gpu_knn *idx = NULL;
        CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, &desc,
                                db, &idx, NULL, 0) == BM_OK,
              "apple mps create");
        id<MTLBuffer> qb = [dev newBufferWithBytes:qh length:(size_t)m * d * 2u
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> dbb = [dev newBufferWithBytes:db length:(size_t)n * d * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb = [dev newBufferWithLength:(size_t)m * k * 4u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib = [dev newBufferWithLength:(size_t)m * k * 4u
                                            options:MTLResourceStorageModeShared];
        CHECK(bm_gpu_knn_search(idx, m, (__bridge void *)qb, k,
                                (__bridge void *)sb, (__bridge void *)ib,
                                BM_KNN_GPU, NULL) == BM_OK,
              "apple mps ours");

        // MPSMatrixMultiplication (FP16 x FP16^T -> FP32)
        id<MTLBuffer> mps_s =
            [dev newBufferWithLength:(size_t)m * n * 4u
                             options:MTLResourceStorageModeShared];
        MPSMatrix *mQ = [[MPSMatrix alloc]
            initWithBuffer:qb
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:m
                                                columns:d
                                               rowBytes:d * 2u
                                               dataType:MPSDataTypeFloat16]];
        MPSMatrix *mD = [[MPSMatrix alloc]
            initWithBuffer:dbb
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:n
                                                columns:d
                                               rowBytes:d * 2u
                                               dataType:MPSDataTypeFloat16]];
        MPSMatrix *mC = [[MPSMatrix alloc]
            initWithBuffer:mps_s
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:m
                                                columns:n
                                               rowBytes:n * 4u
                                               dataType:MPSDataTypeFloat32]];
        MPSMatrixMultiplication *mm =
            [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                              transposeLeft:NO
                                             transposeRight:YES
                                                 resultRows:m
                                              resultColumns:n
                                            interiorColumns:d
                                                      alpha:1.0
                                                       beta:0.0];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        [mm encodeToCommandBuffer:cb leftMatrix:mQ rightMatrix:mD resultMatrix:mC];
        [cb commit];
        [cb waitUntilCompleted];

        const float *gs = (const float *)sb.contents;
        const uint32_t *gi = (const uint32_t *)ib.contents;
        const float *ms = (const float *)mps_s.contents;
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t u = 0u; u < k; u++) {
                float mv = ms[(size_t)r * n + gi[r * k + u]];
                CHECK(fabsf(gs[r * k + u] - mv) <= 1e-3f,
                      "MPSMatrixMul parity r=%u u=%u ours=%g mps=%g", r, u,
                      (double)gs[r * k + u], (double)mv);
            }
        }

        // MPSGraph Level0 (cast matmul to Float32 -> topK)
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tQ =
            [g placeholderWithShape:@[@(m), @(d)]
                           dataType:MPSDataTypeFloat16
                               name:@"Q"];
        MPSGraphTensor *tD =
            [g placeholderWithShape:@[@(n), @(d)]
                           dataType:MPSDataTypeFloat16
                               name:@"D"];
        MPSGraphTensor *tDt =
            [g transposeTensor:tD dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *tS =
            [g matrixMultiplicationWithPrimaryTensor:tQ
                                     secondaryTensor:tDt
                                                name:nil];
        MPSGraphTensor *tSf =
            [g castTensor:tS toType:MPSDataTypeFloat32 name:nil];
        NSArray<MPSGraphTensor *> *tk =
            [g topKWithSourceTensor:tSf axis:1 k:k name:nil];

        MPSGraphCompilationDescriptor *cd =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd.optimizationLevel = MPSGraphOptimizationLevel0;
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:dev];
        MPSGraphExecutable *ex = [g
            compileWithDevice:gdev
                        feeds:@{
                            tQ : [[MPSGraphShapedType alloc]
                                initWithShape:@[@(m), @(d)]
                                     dataType:MPSDataTypeFloat16],
                            tD : [[MPSGraphShapedType alloc]
                                initWithShape:@[@(n), @(d)]
                                     dataType:MPSDataTypeFloat16]
                        }
                targetTensors:tk
             targetOperations:nil
        compilationDescriptor:cd];

        MPSGraphTensorData *tdQ =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:qb
                                                    shape:@[@(m), @(d)]
                                                 dataType:MPSDataTypeFloat16];
        MPSGraphTensorData *tdD =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:dbb
                                                    shape:@[@(n), @(d)]
                                                 dataType:MPSDataTypeFloat16];
        NSMutableArray<MPSGraphTensorData *> *inArr = [NSMutableArray array];
        for (MPSGraphTensor *ft in ex.feedTensors) {
            [inArr addObject:(ft == tQ || [ft.shape[0] unsignedIntValue] == m)
                                 ? tdQ
                                 : tdD];
        }
        NSArray<MPSGraphTensorData *> *outs = [ex runWithMTLCommandQueue:q
                                                             inputsArray:inArr
                                                          resultsArray:nil
                                                   executionDescriptor:nil];
        // Map targetTensors explicitly (compileWithDevice can reorder!).
        MPSGraphTensorData *tdVal = nil, *tdIdx = nil;
        for (NSUInteger ti = 0; ti < ex.targetTensors.count; ti++) {
            if (ex.targetTensors[ti].dataType == MPSDataTypeFloat32) {
                tdVal = outs[ti];
            } else {
                tdIdx = outs[ti];
            }
        }
        CHECK(tdVal != nil && tdIdx != nil, "MPSGraph target mapping");
        if (tdVal != nil && tdIdx != nil) {
            float *gvals = malloc((size_t)m * k * 4u);
            int32_t *gidxs = malloc((size_t)m * k * 4u);
            [tdVal.mpsndarray readBytes:gvals strideBytes:NULL];
            [tdIdx.mpsndarray readBytes:gidxs strideBytes:NULL];
            for (uint32_t r = 0u; r < m; r++) {
                for (uint32_t u = 0u; u < k; u++) {
                    CHECK(fabsf(gs[r * k + u] - gvals[r * k + u]) <= 2e-2f,
                          "MPSGraph L0 parity r=%u u=%u ours=%g graph=%g", r, u,
                          (double)gs[r * k + u], (double)gvals[r * k + u]);
                }
            }
            free(gvals);
            free(gidxs);
        }

        bm_gpu_knn_free(idx);
        free(db);
        free(qh);
    }
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    bm_gpu_knn *idx;
    const bm_knn_desc *desc;
    const void *db;
    const void *qh;
    uint32_t m, k;
    bm_knn_mode mode;
    int tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *p)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)p;
        size_t eb = a->desc->dtype == BM_KNN_F16 ? 2u : 4u;
        id<MTLBuffer> qb =
            [a->dev newBufferWithBytes:a->qh
                                length:(size_t)a->m * a->desc->dim * eb
                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb =
            [a->dev newBufferWithLength:(size_t)a->m * a->k * 4u
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib =
            [a->dev newBufferWithLength:(size_t)a->m * a->k * 4u
                                options:MTLResourceStorageModeShared];
        for (int it = 0; it < 3; it++) {
            bm_status st = bm_gpu_knn_search(a->idx, a->m, (__bridge void *)qb,
                                             a->k, (__bridge void *)sb,
                                             (__bridge void *)ib, a->mode,
                                             NULL);
            CHECK(st == BM_OK, "hw tsan search t=%d it=%d st=%d", a->tid, it,
                  st);
            if (it == 0) {
                verify_topk(a->desc, a->db, a->m, a->qh, 0u, a->desc->db_count,
                            a->k, (const float *)sb.contents,
                            (const uint32_t *)ib.contents, 0, "hw-tsan-search");
            }
        }
        // Also stress concurrent bm_gpu_knn_encode on independent command bufs!
        id<MTLCommandBuffer> cb = [a->queue commandBuffer];
        bm_status est = bm_gpu_knn_encode(
            a->idx, (__bridge void *)cb, a->m, (__bridge void *)qb, 0u, a->k,
            (__bridge void *)sb, 0u, (__bridge void *)ib, 0u);
        CHECK(est == BM_OK, "hw tsan encode t=%d st=%d", a->tid, est);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted,
              "hw tsan encode cb t=%d", a->tid);
        verify_topk(a->desc, a->db, a->m, a->qh, 0u, a->desc->db_count, a->k,
                    (const float *)sb.contents, (const uint32_t *)ib.contents,
                    0, "hw-tsan-encode");
    }
    return NULL;
}

static void test_hw_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint32_t m = 33, n = 512, d = 64, k = 16;
    uint16_t *db = malloc((size_t)n * d * 2u);
    uint16_t *qh = malloc((size_t)m * d * 2u);
    uint64_t rng = 0x515253ull;
    fill_random(db, (size_t)n * d, BM_KNN_F16, &rng);
    fill_random(qh, (size_t)m * d, BM_KNN_F16, &rng);

    bm_knn_desc desc = {BM_KNN_L2, BM_KNN_F16, d, n, k};
    bm_gpu_knn *idx = NULL;
    CHECK(bm_gpu_knn_create((__bridge void *)dev, (__bridge void *)q, &desc, db,
                            &idx, NULL, 0) == BM_OK,
          "hw tsan create");

    const bm_knn_mode modes[4] = {BM_KNN_GPU, BM_KNN_CPU, BM_KNN_HETERO,
                                  BM_KNN_AUTO};
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int t = 0; t < 4; t++) {
        args[t] = (hw_tsan_arg){dev, q, idx, &desc, db, qh, m, k, modes[t], t};
        pthread_create(&th[t], NULL, hw_tsan_worker, &args[t]);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
    }
    bm_gpu_knn_free(idx);
    free(db);
    free(qh);
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        test_cpu_validation();
        test_cpu_exactness_matrix();
        test_cpu_adversarial_and_canaries();
        test_cpu_concurrency();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_hw_validation_and_private(dev, q);
            test_hw_exactness_and_adversarial(dev, q);
            test_hw_encode_offsets_and_chaining(dev, q);
            test_hw_apple_parity(dev, q);
            test_hw_concurrency(dev, q);
        }
    }

    if (g_failures > 0) {
        fprintf(stderr, "test_knn (%s): %d failure(s)\n",
                run_hw ? "hw" : "cpu", g_failures);
        return 1;
    }
    printf("test_knn (%s): PASS\n", run_hw ? "hw" : "cpu");
    return 0;
}
