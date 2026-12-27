// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/olap.h>

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static int check_canary_bytes(const uint8_t *buf, size_t off, size_t len,
                              size_t total)
{
    for (size_t i = 0u; i < off; i++) {
        if (buf[i] != 0xA5u) {
            return 0;
        }
    }
    for (size_t i = off + len; i < total; i++) {
        if (buf[i] != 0xA5u) {
            return 0;
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Exact Reference Implementations (Sorted-Merge Join & Pure-Double Agg)
// ---------------------------------------------------------------------------

typedef struct ref_kv {
    uint32_t key;
    uint32_t idx;
} ref_kv;

static int cmp_ref_kv(const void *a, const void *b)
{
    const ref_kv *x = (const ref_kv *)a;
    const ref_kv *y = (const ref_kv *)b;
    if (x->key != y->key) return (x->key > y->key) - (x->key < y->key);
    return (x->idx > y->idx) - (x->idx < y->idx);
}

typedef struct ref_pair {
    uint32_t p_idx;
    uint32_t b_idx;
} ref_pair;

static int cmp_ref_pair(const void *a, const void *b)
{
    const ref_pair *x = (const ref_pair *)a;
    const ref_pair *y = (const ref_pair *)b;
    if (x->p_idx != y->p_idx) return (x->p_idx > y->p_idx) - (x->p_idx < y->p_idx);
    return (x->b_idx > y->b_idx) - (x->b_idx < y->b_idx);
}

static uint64_t ref_sorted_merge_join(const uint32_t *R, uint32_t nr,
                                      const uint32_t *S, uint32_t ns,
                                      bm_olap_join_kind kind,
                                      ref_pair **pairs_out)
{
    if (pairs_out != NULL) *pairs_out = NULL;
    if (nr == 0u) {
        if (kind == BM_OLAP_JOIN_ANTI) {
            if (pairs_out != NULL) {
                ref_pair *p = (ref_pair *)malloc((size_t)ns * sizeof *p);
                for (uint32_t i = 0u; i < ns; i++) {
                    p[i].p_idx = i;
                    p[i].b_idx = 0u;
                }
                *pairs_out = p;
            }
            return (uint64_t)ns;
        }
        return 0ull;
    }
    ref_kv *rk = (ref_kv *)malloc((size_t)nr * sizeof *rk);
    ref_kv *sk = (ref_kv *)malloc((size_t)ns * sizeof *sk);
    for (uint32_t i = 0u; i < nr; i++) {
        rk[i].key = R[i];
        rk[i].idx = i;
    }
    for (uint32_t i = 0u; i < ns; i++) {
        sk[i].key = S[i];
        sk[i].idx = i;
    }
    qsort(rk, nr, sizeof *rk, cmp_ref_kv);
    qsort(sk, ns, sizeof *sk, cmp_ref_kv);

    uint64_t cap = ns > 16u ? ns : 16u;
    uint64_t cnt = 0ull;
    ref_pair *out =
        (pairs_out != NULL) ? (ref_pair *)malloc((size_t)cap * sizeof *out) : NULL;

    uint32_t ir = 0u, is = 0u;
    while (is < ns) {
        uint32_t ks = sk[is].key;
        uint32_t is_end = is + 1u;
        while (is_end < ns && sk[is_end].key == ks) is_end++;
        while (ir < nr && rk[ir].key < ks) ir++;
        uint32_t ir_end = ir;
        while (ir_end < nr && rk[ir_end].key == ks) ir_end++;

        if (kind == BM_OLAP_JOIN_INNER) {
            for (uint32_t a = is; a < is_end; a++) {
                for (uint32_t b = ir; b < ir_end; b++) {
                    if (out != NULL) {
                        if (cnt == cap) {
                            cap *= 2ull;
                            out = (ref_pair *)realloc(out, (size_t)cap * sizeof *out);
                        }
                        out[cnt].p_idx = sk[a].idx;
                        out[cnt].b_idx = rk[b].idx;
                    }
                    cnt++;
                }
            }
        } else if (kind == BM_OLAP_JOIN_SEMI) {
            if (ir < ir_end) {
                for (uint32_t a = is; a < is_end; a++) {
                    if (out != NULL) {
                        if (cnt == cap) {
                            cap *= 2ull;
                            out = (ref_pair *)realloc(out, (size_t)cap * sizeof *out);
                        }
                        out[cnt].p_idx = sk[a].idx;
                        out[cnt].b_idx = 0u;
                    }
                    cnt++;
                }
            }
        } else {
            if (ir == ir_end) {
                for (uint32_t a = is; a < is_end; a++) {
                    if (out != NULL) {
                        if (cnt == cap) {
                            cap *= 2ull;
                            out = (ref_pair *)realloc(out, (size_t)cap * sizeof *out);
                        }
                        out[cnt].p_idx = sk[a].idx;
                        out[cnt].b_idx = 0u;
                    }
                    cnt++;
                }
            }
        }
        is = is_end;
    }
    free(rk);
    free(sk);
    if (out != NULL && cnt > 1ull) {
        qsort(out, (size_t)cnt, sizeof *out, cmp_ref_pair);
    }
    if (pairs_out != NULL) *pairs_out = out;
    return cnt;
}

static int verify_join_pairs(const uint32_t *got_b, const uint32_t *got_p,
                             uint64_t got_cnt, const ref_pair *ref,
                             uint64_t ref_cnt, bm_olap_join_kind kind)
{
    if (got_cnt != ref_cnt) return 0;
    if (got_cnt == 0ull) return 1;
    if (kind != BM_OLAP_JOIN_INNER) {
        // SEMI and ANTI must be strictly ascending by probe_idx.
        for (uint64_t i = 0ull; i < got_cnt; i++) {
            if (got_p[i] != ref[i].p_idx) return 0;
        }
        return 1;
    }
    ref_pair *gp = (ref_pair *)malloc((size_t)got_cnt * sizeof *gp);
    for (uint64_t i = 0ull; i < got_cnt; i++) {
        gp[i].p_idx = got_p[i];
        gp[i].b_idx = got_b[i];
    }
    qsort(gp, (size_t)got_cnt, sizeof *gp, cmp_ref_pair);
    int ok = (memcmp(gp, ref, (size_t)got_cnt * sizeof *gp) == 0);
    free(gp);
    return ok;
}

static int ref_eval_u32(uint32_t x, bm_olap_cmp cmp, uint32_t lo, uint32_t hi)
{
    switch (cmp) {
    case BM_OLAP_CMP_BETWEEN: return x >= lo && x <= hi;
    case BM_OLAP_CMP_EQ: return x == lo;
    case BM_OLAP_CMP_NE: return x != lo;
    case BM_OLAP_CMP_LT: return x < lo;
    case BM_OLAP_CMP_LE: return x <= lo;
    case BM_OLAP_CMP_GT: return x > lo;
    case BM_OLAP_CMP_GE: return x >= lo;
    }
    return 0;
}

static int ref_eval_f32(float x, bm_olap_cmp cmp, float lo, float hi)
{
    switch (cmp) {
    case BM_OLAP_CMP_BETWEEN: return x >= lo && x <= hi;
    case BM_OLAP_CMP_EQ: return x == lo;
    case BM_OLAP_CMP_NE: return x != lo;
    case BM_OLAP_CMP_LT: return x < lo;
    case BM_OLAP_CMP_LE: return x <= lo;
    case BM_OLAP_CMP_GT: return x > lo;
    case BM_OLAP_CMP_GE: return x >= lo;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Non-HW Tests: Validation, CPU Exact Parity, & 4-Thread CPU TSan Stress
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_olap_filter_u32_desc_check(NULL) == BM_ERR_ARG, "null u32 desc");
    CHECK(bm_olap_filter_f32_desc_check(NULL) == BM_ERR_ARG, "null f32 desc");
    CHECK(bm_olap_group_desc_check(NULL) == BM_ERR_ARG, "null group desc");
    CHECK(bm_olap_join_desc_check(NULL) == BM_ERR_ARG, "null join desc");
    CHECK(bm_olap_filter_agg_desc_check(NULL) == BM_ERR_ARG, "null fagg desc");

    bm_olap_filter_u32_desc fu = {0};
    CHECK(bm_olap_filter_u32_desc_check(&fu) == BM_ERR_ARG, "n=0 u32");
    fu.n = 16u;
    fu.cmp = (bm_olap_cmp)99;
    CHECK(bm_olap_filter_u32_desc_check(&fu) == BM_ERR_ARG, "bad cmp");
    fu.cmp = BM_OLAP_CMP_BETWEEN;
    fu.has_col2 = 2u;
    CHECK(bm_olap_filter_u32_desc_check(&fu) == BM_ERR_ARG, "bad has_col2");
    fu.has_col2 = 0u;
    CHECK(bm_olap_filter_u32_desc_check(&fu) == BM_OK, "valid u32");

    uint32_t tmp[16] = {0};
    uint32_t out[16] = {0};
    CHECK(bm_cpu_olap_filter_u32(&fu, tmp, NULL, NULL, NULL, NULL, NULL, 0u) ==
              BM_ERR_ARG,
          "both outputs null");
    CHECK(bm_cpu_olap_filter_u32(&fu, tmp, NULL, NULL, tmp, NULL, NULL, 0u) ==
              BM_ERR_ARG,
          "overlap col/out_idx");
    CHECK(bm_cpu_olap_filter_u32(&fu, tmp, NULL, NULL, out, out, NULL, 0u) ==
              BM_ERR_ARG,
          "overlap out_idx/out_val");
    CHECK(bm_cpu_olap_filter_u32(&fu, tmp, NULL, NULL, out, NULL, NULL,
                                 BM_OLAP_MAX_THREADS + 1u) == BM_ERR_RANGE,
          "bad threads");

    bm_olap_group_desc gd = {16u, 4u, BM_OLAP_GROUP_HASH, BM_OLAP_F32};
    float vf[16] = {0};
    uint64_t gc[4];
    CHECK(bm_cpu_olap_group_agg(&gd, tmp, vf, NULL, gc, NULL, NULL, NULL, NULL,
                                0u) == BM_ERR_ARG,
          "hash without out_keys");
    CHECK(bm_cpu_olap_group_agg(&gd, tmp, vf, out, NULL, NULL, NULL, NULL, NULL,
                                0u) == BM_ERR_ARG,
          "group without any agg out");

    bm_olap_join_desc jd = {0u, 8u, 8u, BM_OLAP_JOIN_INNER};
    CHECK(bm_olap_join_desc_check(&jd) == BM_OK, "n_build=0 allowed");
    jd.n_probe = 0u;
    CHECK(bm_olap_join_desc_check(&jd) == BM_ERR_ARG, "n_probe=0 rejected");

    bm_olap_filter_agg_desc fad = {0};
    fad.n = 16u;
    fad.pred_dtype = BM_OLAP_U32;
    fad.val_dtype = BM_OLAP_F32;
    bm_olap_agg_result ar;
    CHECK(bm_cpu_olap_filter_agg(&fad, tmp, NULL, NULL, &ar, 0u) == BM_ERR_ARG,
          "val=NULL requires F32/F32");

    bm_gpu_olap *eng = NULL;
    CHECK(bm_gpu_olap_create(NULL, NULL, (bm_olap_mode)99, &eng, NULL, 0u) ==
              BM_ERR_ARG,
          "bad gpu mode");
    bm_gpu_olap_free(NULL);
    CHECK(bm_gpu_olap_set_split(NULL, 0.5f) == BM_ERR_ARG, "null set_split");
}

static void test_cpu_filter(void)
{
    const uint32_t sizes[] = {1u, 7u, 15u, 16u, 17u, 33u, 257u, 70001u};
    uint64_t rng = 0x1080F001ull;
    for (size_t si = 0u; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        uint32_t n = sizes[si];
        uint32_t *u1 = (uint32_t *)malloc(n * sizeof(uint32_t));
        uint32_t *u2 = (uint32_t *)malloc(n * sizeof(uint32_t));
        float *f1 = (float *)malloc(n * sizeof(float));
        float *f2 = (float *)malloc(n * sizeof(float));
        uint8_t *msk = (uint8_t *)malloc(n);
        for (uint32_t i = 0u; i < n; i++) {
            uint64_t r = splitmix64(&rng);
            u1[i] = (uint32_t)(r % 1000u);
            u2[i] = (uint32_t)((r >> 16) % 1000u);
            f1[i] = (float)((int32_t)(r % 2000u) - 1000) * 0.25f;
            f2[i] = (float)((int32_t)((r >> 16) % 2000u) - 1000) * 0.25f;
            msk[i] = (uint8_t)((r >> 40) & 1u);
        }
        if (n >= 7u) {
            u1[0] = 0x00000000u;
            u1[1] = 0xFFFFFFFFu;
            f1[0] = NAN;
            f1[1] = -0.0f;
            f1[2] = +0.0f;
            f1[3] = INFINITY;
            f1[4] = -INFINITY;
        }

        // Guarded output buffers.
        size_t pad = 64u;
        size_t ob = (size_t)n * 4u;
        uint8_t *raw_idx = (uint8_t *)malloc(ob + 2u * pad);
        uint8_t *raw_val = (uint8_t *)malloc(ob + 2u * pad);
        uint32_t *ref_idx = (uint32_t *)malloc(ob);

        // Test 0%, ~1%, ~50%, 100% selectivities + all 7 cmp ops + col2 + mask.
        const uint32_t lo_u[4] = {2000u, 100u, 250u, 0u};
        const uint32_t hi_u[4] = {1500u, 109u, 749u, 0xFFFFFFFFu};
        for (int sel = 0; sel < 4; sel++) {
            memset(raw_idx, 0xA5, ob + 2u * pad);
            memset(raw_val, 0xA5, ob + 2u * pad);
            bm_olap_filter_u32_desc d = {0};
            d.n = n;
            d.cmp = BM_OLAP_CMP_BETWEEN;
            d.lo = lo_u[sel];
            d.hi = hi_u[sel];
            d.has_col2 = (sel == 2) ? 1u : 0u;
            d.cmp2 = BM_OLAP_CMP_GE;
            d.lo2 = 200u;
            d.has_mask = (sel == 2) ? 1u : 0u;

            uint32_t rc = 0u;
            for (uint32_t i = 0u; i < n; i++) {
                int ok = ref_eval_u32(u1[i], d.cmp, d.lo, d.hi);
                if (ok && d.has_col2) ok = ref_eval_u32(u2[i], d.cmp2, d.lo2, d.hi2);
                if (ok && d.has_mask) ok = (msk[i] != 0u);
                if (ok) ref_idx[rc++] = i;
            }
            bm_olap_filter_info info = {0};
            bm_status st = bm_cpu_olap_filter_u32(
                &d, u1, d.has_col2 ? u2 : NULL, d.has_mask ? msk : NULL,
                (uint32_t *)(raw_idx + pad), (uint32_t *)(raw_val + pad), &info,
                0u);
            CHECK(st == BM_OK, "cpu filter_u32 n=%u sel=%d st=%d", n, sel, st);
            CHECK(info.count == rc, "cpu filter_u32 cnt %u != %u", info.count, rc);
            CHECK(check_canary_bytes(raw_idx, pad, ob, ob + 2u * pad),
                  "cpu filter_u32 idx canary");
            CHECK(check_canary_bytes(raw_val, pad, ob, ob + 2u * pad),
                  "cpu filter_u32 val canary");
            const uint32_t *gi = (const uint32_t *)(raw_idx + pad);
            const uint32_t *gv = (const uint32_t *)(raw_val + pad);
            for (uint32_t k = 0u; k < rc; k++) {
                if (gi[k] != ref_idx[k] || gv[k] != u1[ref_idx[k]]) {
                    CHECK(0, "cpu filter_u32 mismatch at k=%u", k);
                    break;
                }
            }
        }

        // Test all 7 float comparisons (including NaN semantics!).
        for (int c = 0; c <= BM_OLAP_CMP_GE; c++) {
            bm_olap_filter_f32_desc d = {0};
            d.n = n;
            d.cmp = (bm_olap_cmp)c;
            d.lo = -50.0f;
            d.hi = 75.0f;
            d.has_col2 = (c & 1) ? 1u : 0u;
            d.cmp2 = BM_OLAP_CMP_GT;
            d.lo2 = -100.0f;
            d.has_mask = (c == 3) ? 1u : 0u;

            uint32_t rc = 0u;
            for (uint32_t i = 0u; i < n; i++) {
                int ok = ref_eval_f32(f1[i], d.cmp, d.lo, d.hi);
                if (ok && d.has_col2) ok = ref_eval_f32(f2[i], d.cmp2, d.lo2, d.hi2);
                if (ok && d.has_mask) ok = (msk[i] != 0u);
                if (ok) ref_idx[rc++] = i;
            }
            bm_olap_filter_info info = {0};
            bm_status st = bm_cpu_olap_filter_f32(
                &d, f1, d.has_col2 ? f2 : NULL, d.has_mask ? msk : NULL,
                (uint32_t *)(raw_idx + pad), (float *)(raw_val + pad), &info, 0u);
            CHECK(st == BM_OK && info.count == rc,
                  "cpu filter_f32 n=%u cmp=%d got=%u ref=%u", n, c, info.count,
                  rc);
            const uint32_t *gi = (const uint32_t *)(raw_idx + pad);
            for (uint32_t k = 0u; k < rc; k++) {
                if (gi[k] != ref_idx[k]) {
                    CHECK(0, "cpu filter_f32 idx mismatch n=%u cmp=%d", n, c);
                    break;
                }
            }
        }

        free(u1);
        free(u2);
        free(f1);
        free(f2);
        free(msk);
        free(raw_idx);
        free(raw_val);
        free(ref_idx);
    }
}

static void test_cpu_group_agg(void)
{
    uint64_t rng = 0x1080A002ull;
    // 1. Dense F32 & I32 with Zipfian heavy-hitter skew + out-of-range keys + empty groups.
    const uint32_t n = 100003u;
    const uint32_t G = 512u;
    uint32_t *keys = (uint32_t *)malloc(n * sizeof(uint32_t));
    float *vf = (float *)malloc(n * sizeof(float));
    int32_t *vi = (int32_t *)malloc(n * sizeof(int32_t));
    for (uint32_t i = 0u; i < n; i++) {
        uint64_t r = splitmix64(&rng);
        if ((r & 3u) < 2u) {
            keys[i] = 0u; // 50% heavy hitter
        } else if ((r & 255u) == 255u) {
            keys[i] = G + 77u; // out-of-range dense key (safely skipped)
        } else {
            uint32_t k = (uint32_t)(r % (G - 3u)) + 1u; // leave G-2..G-1 empty
            keys[i] = k;
        }
        vf[i] = (float)((int32_t)(r % 4096u) - 2048) * 0.125f;
        vi[i] = (int32_t)((r & 1u) ? 1000000000 : -500000000) +
                (int32_t)(r % 10000u);
    }
    // Adversarial canceling sum on group 1.
    keys[0] = 1u; vf[0] = 16777216.0f;
    keys[1] = 1u; vf[1] = 1.0f;
    keys[2] = 1u; vf[2] = -16777216.0f;

    uint64_t *rc = (uint64_t *)calloc(G, sizeof(uint64_t));
    double *rsf = (double *)calloc(G, sizeof(double));
    int64_t *rsi = (int64_t *)calloc(G, sizeof(int64_t));
    float *rmnf = (float *)malloc(G * sizeof(float));
    float *rmxf = (float *)malloc(G * sizeof(float));
    int32_t *rmni = (int32_t *)malloc(G * sizeof(int32_t));
    int32_t *rmxi = (int32_t *)malloc(G * sizeof(int32_t));
    for (uint32_t g = 0u; g < G; g++) {
        rmnf[g] = INFINITY; rmxf[g] = -INFINITY;
        rmni[g] = INT32_MAX; rmxi[g] = INT32_MIN;
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t k = keys[i];
        if (k < G) {
            rc[k]++;
            rsf[k] += (double)vf[i];
            rsi[k] += (int64_t)vi[i];
            rmnf[k] = fminf(rmnf[k], vf[i]);
            rmxf[k] = fmaxf(rmxf[k], vf[i]);
            if (vi[i] < rmni[k]) rmni[k] = vi[i];
            if (vi[i] > rmxi[k]) rmxi[k] = vi[i];
        }
    }

    uint32_t *ok = (uint32_t *)malloc(G * sizeof(uint32_t));
    uint64_t *oc = (uint64_t *)malloc(G * sizeof(uint64_t));
    double *osf = (double *)malloc(G * sizeof(double));
    int64_t *osi = (int64_t *)malloc(G * sizeof(int64_t));
    float *omnf = (float *)malloc(G * sizeof(float));
    float *omxf = (float *)malloc(G * sizeof(float));
    int32_t *omni = (int32_t *)malloc(G * sizeof(int32_t));
    int32_t *omxi = (int32_t *)malloc(G * sizeof(int32_t));

    bm_olap_group_desc df = {n, G, BM_OLAP_GROUP_DENSE, BM_OLAP_F32};
    uint32_t ng = 0u;
    CHECK(bm_cpu_olap_group_agg(&df, keys, vf, ok, oc, osf, omnf, omxf, &ng,
                                0u) == BM_OK &&
              ng == G,
          "cpu dense F32");
    for (uint32_t g = 0u; g < G; g++) {
        double tol = 1e-11 * (fabs(rsf[g]) + 1.0);
        if (ok[g] != g || oc[g] != rc[g] || fabs(osf[g] - rsf[g]) > tol ||
            (rc[g] > 0u && (omnf[g] != rmnf[g] || omxf[g] != rmxf[g])) ||
            (rc[g] == 0u && (!isinf(omnf[g]) || omnf[g] < 0 || !isinf(omxf[g]) ||
                             omxf[g] > 0))) {
            CHECK(0, "cpu dense F32 mismatch g=%u", g);
            break;
        }
    }

    bm_olap_group_desc di = {n, G, BM_OLAP_GROUP_DENSE, BM_OLAP_I32};
    CHECK(bm_cpu_olap_group_agg(&di, keys, vi, NULL, oc, osi, omni, omxi, &ng,
                                0u) == BM_OK,
          "cpu dense I32");
    for (uint32_t g = 0u; g < G; g++) {
        if (oc[g] != rc[g] || osi[g] != rsi[g] || omni[g] != rmni[g] ||
            omxi[g] != rmxi[g]) {
            CHECK(0, "cpu dense I32 mismatch g=%u", g);
            break;
        }
    }

    // 2. Hash mode with sentinel keys 0x00000000u and 0xFFFFFFFFu + overflow check!
    const uint32_t hkeys[8] = {0x00000000u, 0x00000001u, 0x12345678u,
                               0x80000000u, 0xDEADBEEFu, 0xFFFFFFFEu,
                               0xFFFFFFFFu, 0x42424242u};
    for (uint32_t i = 0u; i < n; i++) {
        keys[i] = hkeys[i & 7u];
    }
    bm_olap_group_desc dh = {n, 16u, BM_OLAP_GROUP_HASH, BM_OLAP_I32};
    CHECK(bm_cpu_olap_group_agg(&dh, keys, vi, ok, oc, osi, omni, omxi, &ng,
                                0u) == BM_OK &&
              ng == 8u,
          "cpu hash sentinel keys ng=%u", ng);
    CHECK(ok[0] == 0x00000000u && ok[7] == 0xFFFFFFFFu,
          "hash sorted endpoints 0x%x .. 0x%x", ok[0], ok[7]);
    // Verify exact sum for 0xFFFFFFFFu (i % 8 == 6).
    int64_t exp_ff = 0ll;
    uint64_t exp_ff_c = 0ull;
    for (uint32_t i = 6u; i < n; i += 8u) {
        exp_ff += (int64_t)vi[i];
        exp_ff_c++;
    }
    CHECK(oc[7] == exp_ff_c && osi[7] == exp_ff,
          "hash 0xFFFFFFFF exact count/sum");

    // Overflow check: num_groups=4 < 8 distinct keys -> BM_ERR_RANGE, ng=8.
    bm_olap_group_desc dh_ov = {n, 4u, BM_OLAP_GROUP_HASH, BM_OLAP_I32};
    ng = 0u;
    CHECK(bm_cpu_olap_group_agg(&dh_ov, keys, vi, ok, oc, osi, omni, omxi, &ng,
                                0u) == BM_ERR_RANGE &&
              ng == 8u,
          "cpu hash overflow ng=%u", ng);

    free(keys); free(vf); free(vi);
    free(rc); free(rsf); free(rsi); free(rmnf); free(rmxf); free(rmni); free(rmxi);
    free(ok); free(oc); free(osf); free(osi); free(omnf); free(omxf); free(omni); free(omxi);
}

static void test_cpu_hash_join(void)
{
    uint64_t rng = 0x1080B003ull;
    // Empty build table test (INNER, SEMI, ANTI).
    uint32_t S_empty[17];
    for (uint32_t i = 0u; i < 17u; i++) S_empty[i] = i * 3u;
    uint32_t ob[32], op[32];
    uint64_t cnt = 999ull;
    bm_olap_join_desc jde = {0u, 17u, 32u, BM_OLAP_JOIN_INNER};
    CHECK(bm_cpu_olap_hash_join(&jde, NULL, S_empty, ob, op, &cnt, 0u) == BM_OK &&
              cnt == 0ull,
          "empty build INNER");
    jde.kind = BM_OLAP_JOIN_SEMI;
    CHECK(bm_cpu_olap_hash_join(&jde, NULL, S_empty, NULL, op, &cnt, 0u) == BM_OK &&
              cnt == 0ull,
          "empty build SEMI");
    jde.kind = BM_OLAP_JOIN_ANTI;
    CHECK(bm_cpu_olap_hash_join(&jde, NULL, S_empty, NULL, op, &cnt, 0u) == BM_OK &&
              cnt == 17ull && op[0] == 0u && op[16] == 16u,
          "empty build ANTI");

    // PK-FK unique keys + sentinel keys 0x00000000 & 0xFFFFFFFF + duplicate keys.
    for (int mode = 0; mode < 2; mode++) {
        uint32_t nr = (mode == 0) ? 4097u : 513u;
        uint32_t ns = (mode == 0) ? 16385u : 2049u;
        uint32_t *R = (uint32_t *)malloc(nr * sizeof(uint32_t));
        uint32_t *S = (uint32_t *)malloc(ns * sizeof(uint32_t));
        if (mode == 0) {
            R[0] = 0x00000000u;
            R[1] = 0xFFFFFFFFu;
            for (uint32_t i = 2u; i < nr; i++) R[i] = i * 7u + 3u;
        } else {
            for (uint32_t i = 0u; i < nr; i++) {
                uint32_t m = i % 29u;
                R[i] = (m == 0u) ? 0x00000000u
                                 : ((m == 1u) ? 0xFFFFFFFFu : (m * 101u));
            }
        }
        for (uint32_t i = 0u; i < ns; i++) {
            uint64_t r = splitmix64(&rng);
            if ((r & 3u) < 2u) {
                S[i] = R[r % nr];
            } else {
                S[i] = (uint32_t)(r | 0x40000000u);
            }
        }
        for (int k = 0; k < 3; k++) {
            bm_olap_join_kind kind = (bm_olap_join_kind)k;
            ref_pair *ref = NULL;
            uint64_t rcnt = ref_sorted_merge_join(R, nr, S, ns, kind, &ref);
            uint32_t cap = (uint32_t)(rcnt + 16ull);
            uint32_t *gb = (uint32_t *)malloc(cap * sizeof(uint32_t));
            uint32_t *gp = (uint32_t *)malloc(cap * sizeof(uint32_t));
            bm_olap_join_desc jd = {nr, ns, cap, kind};
            uint64_t gcnt = 0ull;
            bm_status st = bm_cpu_olap_hash_join(
                &jd, R, S, kind == BM_OLAP_JOIN_INNER ? gb : NULL, gp, &gcnt,
                0u);
            CHECK(st == BM_OK && verify_join_pairs(gb, gp, gcnt, ref, rcnt, kind),
                  "cpu hash_join mode=%d kind=%d gcnt=%llu rcnt=%llu", mode, k,
                  (unsigned long long)gcnt, (unsigned long long)rcnt);
            // Overflow check when rcnt > 5.
            if (rcnt > 5ull) {
                bm_olap_join_desc jdo = {nr, ns, 5u, kind};
                uint64_t ocnt = 0ull;
                CHECK(bm_cpu_olap_hash_join(
                          &jdo, R, S, kind == BM_OLAP_JOIN_INNER ? gb : NULL,
                          gp, &ocnt, 0u) == BM_ERR_RANGE &&
                          ocnt == rcnt,
                      "cpu hash_join overflow");
            }
            free(ref);
            free(gb);
            free(gp);
        }
        free(R);
        free(S);
    }
}

static void test_cpu_filter_agg(void)
{
    uint64_t rng = 0x1080C004ull;
    const uint32_t n = 65539u;
    float *af = (float *)malloc(n * sizeof(float));
    float *bf = (float *)malloc(n * sizeof(float));
    float *vf = (float *)malloc(n * sizeof(float));
    int32_t *vi = (int32_t *)malloc(n * sizeof(int32_t));
    uint32_t *au = (uint32_t *)malloc(n * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        uint64_t r = splitmix64(&rng);
        af[i] = (float)((int32_t)(r % 2000u) - 1000) * 0.5f;
        bf[i] = (float)((int32_t)((r >> 16) % 2000u) - 1000) * 0.5f;
        vf[i] = (float)((int32_t)((r >> 32) % 2000u) - 1000) * 0.25f;
        vi[i] = (int32_t)((r & 1u) ? 700000000 : -300000000) +
                (int32_t)(r % 1000u);
        au[i] = (uint32_t)(r % 1000u);
    }
    // Non-matching NaN row must not poison sum/min/max.
    af[5] = NAN;
    vf[5] = NAN;

    bm_olap_filter_agg_desc d = {0};
    d.n = n;
    d.pred_dtype = BM_OLAP_F32;
    d.val_dtype = BM_OLAP_F32;
    d.cmp_a = BM_OLAP_CMP_BETWEEN;
    d.lo_a_f32 = -150.0f;
    d.hi_a_f32 = 200.0f;
    d.has_col_b = 1u;
    d.cmp_b = BM_OLAP_CMP_GE;
    d.lo_b_f32 = 0.0f;

    uint64_t rc = 0ull;
    double rs = 0.0;
    float rmn = INFINITY, rmx = -INFINITY;
    for (uint32_t i = 0u; i < n; i++) {
        if (af[i] >= d.lo_a_f32 && af[i] <= d.hi_a_f32 && bf[i] >= d.lo_b_f32) {
            rc++;
            rs += (double)vf[i];
            rmn = fminf(rmn, vf[i]);
            rmx = fmaxf(rmx, vf[i]);
        }
    }
    bm_olap_agg_result got;
    CHECK(bm_cpu_olap_filter_agg(&d, af, bf, vf, &got, 0u) == BM_OK,
          "cpu fagg f32");
    CHECK(got.count == rc && fabs(got.sum_f64 - rs) <= 1e-11 * (fabs(rs) + 1.0) &&
              got.min_f32 == rmn && got.max_f32 == rmx,
          "cpu fagg f32 parity");

    // U32 pred + I32 payload (sum exceeds 32-bit int!).
    bm_olap_filter_agg_desc di = {0};
    di.n = n;
    di.pred_dtype = BM_OLAP_U32;
    di.val_dtype = BM_OLAP_I32;
    di.cmp_a = BM_OLAP_CMP_LE;
    di.lo_a_u32 = 500u;
    uint64_t rci = 0ull;
    int64_t rsi = 0ll;
    int32_t rmni = INT32_MAX, rmxi = INT32_MIN;
    for (uint32_t i = 0u; i < n; i++) {
        if (au[i] <= 500u) {
            rci++;
            rsi += (int64_t)vi[i];
            if (vi[i] < rmni) rmni = vi[i];
            if (vi[i] > rmxi) rmxi = vi[i];
        }
    }
    CHECK(bm_cpu_olap_filter_agg(&di, au, NULL, vi, &got, 0u) == BM_OK &&
              got.count == rci && got.sum_i64 == rsi && got.min_i32 == rmni &&
              got.max_i32 == rmxi,
          "cpu fagg i32 exact");

    free(af); free(bf); free(vf); free(vi); free(au);
}

typedef struct cpu_tsan_arg {
    int tid;
    int ok;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    uint64_t rng = 0x99110000ull ^ (uint64_t)a->tid * 0x9e3779b97f4a7c15ull;
    uint32_t n = 4096u;
    float *col = (float *)malloc(n * sizeof(float));
    uint32_t *keys = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *oidx = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *ob = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *op = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint64_t gc[64];
    double gs[64];
    for (uint32_t i = 0u; i < n; i++) {
        uint64_t r = splitmix64(&rng);
        col[i] = (float)(r % 100u);
        keys[i] = (uint32_t)(r % 64u);
    }
    a->ok = 1;
    for (int it = 0; it < 6; it++) {
        bm_olap_filter_f32_desc fd = {n, BM_OLAP_CMP_BETWEEN, 10.0f, 60.0f,
                                      0, BM_OLAP_CMP_EQ, 0.0f, 0.0f, 0};
        bm_olap_filter_info fi;
        if (bm_cpu_olap_filter_f32(&fd, col, NULL, NULL, oidx, NULL, &fi, 2u) !=
            BM_OK) {
            a->ok = 0;
        }
        bm_olap_group_desc gd = {n, 64u, BM_OLAP_GROUP_DENSE, BM_OLAP_F32};
        if (bm_cpu_olap_group_agg(&gd, keys, col, NULL, gc, gs, NULL, NULL,
                                  NULL, 2u) != BM_OK) {
            a->ok = 0;
        }
        uint32_t R[64];
        for (uint32_t i = 0u; i < 64u; i++) R[i] = i;
        bm_olap_join_desc jd = {64u, n, n, BM_OLAP_JOIN_INNER};
        uint64_t jc = 0ull;
        if (bm_cpu_olap_hash_join(&jd, R, keys, ob, op, &jc, 2u) != BM_OK ||
            jc != n) {
            a->ok = 0;
        }
        bm_olap_filter_agg_desc fad = {0};
        fad.n = n;
        fad.pred_dtype = BM_OLAP_F32;
        fad.val_dtype = BM_OLAP_F32;
        fad.cmp_a = BM_OLAP_CMP_GE;
        fad.lo_a_f32 = 50.0f;
        bm_olap_agg_result ar;
        if (bm_cpu_olap_filter_agg(&fad, col, NULL, NULL, &ar, 2u) != BM_OK) {
            a->ok = 0;
        }
    }
    free(col); free(keys); free(oidx); free(ob); free(op);
    return NULL;
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].ok = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1, "cpu tsan worker %d", i);
    }
}

// ---------------------------------------------------------------------------
// HW Tests: GPU, HETERO (0.01/0.99 + 8-call), Single-CB _encode + 0xA5
//           Canaries, Every-Slot Private Matrix, & 4-Caller GPU/HETERO TSan
// ---------------------------------------------------------------------------

static id<MTLBuffer> new_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 16u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> new_private_from(id<MTLDevice> dev,
                                      id<MTLCommandQueue> q, const void *src,
                                      size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> pb =
        [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg = new_shared(dev, sz);
        memcpy(stg.contents, src, bytes);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg sourceOffset:0 toBuffer:pb destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return pb;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> pb, void *dst, size_t bytes)
{
    id<MTLBuffer> stg = new_shared(dev, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pb sourceOffset:0 toBuffer:stg destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static void test_hw_filter_and_hetero(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_olap *eng_gpu = NULL, *eng_het = NULL, *eng_auto = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_GPU, &eng_gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_HETERO, &eng_het, msg, sizeof msg) == BM_OK,
          "create het: %s", msg);
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_AUTO, &eng_auto, msg, sizeof msg) == BM_OK,
          "create auto: %s", msg);
    if (!eng_gpu || !eng_het || !eng_auto) return;

    const uint32_t sizes[] = {1u, 17u, 33u, 4095u, 4096u, 4097u, 100003u};
    uint64_t rng = 0x1080D005ull;
    for (size_t si = 0u; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        uint32_t n = sizes[si];
        id<MTLBuffer> b_u1 = new_shared(dev, n * 4u);
        id<MTLBuffer> b_u2 = new_shared(dev, n * 4u);
        id<MTLBuffer> b_f1 = new_shared(dev, n * 4u);
        id<MTLBuffer> b_msk = new_shared(dev, n);
        id<MTLBuffer> b_oi = new_shared(dev, n * 4u);
        id<MTLBuffer> b_ov = new_shared(dev, n * 4u);
        uint32_t *u1 = (uint32_t *)b_u1.contents;
        uint32_t *u2 = (uint32_t *)b_u2.contents;
        float *f1 = (float *)b_f1.contents;
        uint8_t *msk = (uint8_t *)b_msk.contents;
        for (uint32_t i = 0u; i < n; i++) {
            uint64_t r = splitmix64(&rng);
            u1[i] = (uint32_t)(r % 1000u);
            u2[i] = (uint32_t)((r >> 16) % 1000u);
            f1[i] = (float)((int32_t)(r % 2000u) - 1000) * 0.25f;
            msk[i] = (uint8_t)((r >> 32) & 1u);
        }
        if (n >= 5u) {
            u1[0] = 0x00000000u; u1[1] = 0xFFFFFFFFu;
            f1[0] = NAN; f1[1] = -INFINITY; f1[2] = INFINITY;
        }

        uint32_t *ref_i = (uint32_t *)malloc(n * 4u);
        uint32_t *ref_v = (uint32_t *)malloc(n * 4u);

        // 0%, 1%, 50%, 100% selectivities on U32 & F32 across GPU + HETERO splits.
        const float splits[] = {0.0f, 0.01f, 0.99f};
        bm_olap_filter_u32_desc du = {n, BM_OLAP_CMP_BETWEEN, 200u, 700u,
                                      1u, BM_OLAP_CMP_GE, 300u, 0u, 1u};
        bm_olap_filter_info ref_info = {0};
        CHECK(bm_cpu_olap_filter_u32(&du, u1, u2, msk, ref_i, ref_v, &ref_info,
                                     0u) == BM_OK,
              "ref u32");

        bm_olap_filter_info gi = {0};
        double gns = 0.0;
        CHECK(bm_gpu_olap_filter_u32(eng_gpu, &du, (__bridge void *)b_u1,
                                     (__bridge void *)b_u2, (__bridge void *)b_msk,
                                     (__bridge void *)b_oi, (__bridge void *)b_ov,
                                     &gi, &gns) == BM_OK &&
                  gi.count == ref_info.count &&
                  memcmp(b_oi.contents, ref_i, gi.count * 4u) == 0 &&
                  memcmp(b_ov.contents, ref_v, gi.count * 4u) == 0,
              "gpu filter_u32 n=%u", n);

        for (int sp = 0; sp < 3; sp++) {
            CHECK(bm_gpu_olap_set_split(eng_het, splits[sp]) == BM_OK,
                  "set_split");
            memset(b_oi.contents, 0xCC, n * 4u);
            memset(b_ov.contents, 0xCC, n * 4u);
            CHECK(bm_gpu_olap_filter_u32(
                      eng_het, &du, (__bridge void *)b_u1, (__bridge void *)b_u2,
                      (__bridge void *)b_msk, (__bridge void *)b_oi,
                      (__bridge void *)b_ov, &gi, NULL) == BM_OK &&
                      gi.count == ref_info.count &&
                      memcmp(b_oi.contents, ref_i, gi.count * 4u) == 0 &&
                      memcmp(b_ov.contents, ref_v, gi.count * 4u) == 0,
                  "het filter_u32 n=%u sp=%.2f", n, splits[sp]);
        }

        // F32 0%, 1%, 50%, 100% selectivities + 8-call steady-state spin-wait.
        const float flos[4] = {9999.0f, 0.0f, -125.0f, -INFINITY};
        const float fhis[4] = {-9999.0f, 5.0f, 125.0f, INFINITY};
        CHECK(bm_gpu_olap_set_split(eng_het, 0.0f) == BM_OK, "auto split");
        for (int sel = 0; sel < 4; sel++) {
            bm_olap_filter_f32_desc df = {n, BM_OLAP_CMP_BETWEEN, flos[sel],
                                          fhis[sel], 0u, BM_OLAP_CMP_EQ, 0.0f,
                                          0.0f, 0u};
            CHECK(bm_cpu_olap_filter_f32(&df, f1, NULL, NULL, ref_i, NULL,
                                         &ref_info, 0u) == BM_OK,
                  "ref f32");
            int reps = (si == 6u && sel == 2) ? 8 : 1;
            for (int rep = 0; rep < reps; rep++) {
                CHECK(bm_gpu_olap_filter_f32(
                          eng_het, &df, (__bridge void *)b_f1, NULL, NULL,
                          (__bridge void *)b_oi, NULL, &gi, NULL) == BM_OK &&
                          gi.count == ref_info.count &&
                          memcmp(b_oi.contents, ref_i, gi.count * 4u) == 0,
                      "het filter_f32 n=%u sel=%d rep=%d", n, sel, rep);
            }
        }
        free(ref_i);
        free(ref_v);
    }
    bm_gpu_olap_free(eng_gpu);
    bm_gpu_olap_free(eng_het);
    bm_gpu_olap_free(eng_auto);
}

static void test_hw_group_agg(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_olap *eng_gpu = NULL, *eng_het = NULL;
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_GPU, &eng_gpu, NULL, 0u) == BM_OK,
          "create gpu");
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_HETERO, &eng_het, NULL, 0u) == BM_OK,
          "create het");
    if (!eng_gpu || !eng_het) return;

    uint64_t rng = 0x1080E006ull;
    // Dense G tiers: 1, 7, 256, 1024 (TG), 1025/4096/65536 (part), 300000 (sort), skewed!
    const uint32_t Gs[] = {1u, 7u, 256u, 1024u, 1025u, 4096u, 65536u, 300000u};
    const uint32_t n = 131075u;
    id<MTLBuffer> b_k = new_shared(dev, n * 4u);
    id<MTLBuffer> b_vf = new_shared(dev, n * 4u);
    id<MTLBuffer> b_vi = new_shared(dev, n * 4u);
    uint32_t *keys = (uint32_t *)b_k.contents;
    float *vf = (float *)b_vf.contents;
    int32_t *vi = (int32_t *)b_vi.contents;

    for (size_t gi = 0u; gi < sizeof(Gs) / sizeof(Gs[0]); gi++) {
        uint32_t G = Gs[gi];
        for (uint32_t i = 0u; i < n; i++) {
            uint64_t r = splitmix64(&rng);
            if ((r & 3u) == 0u) keys[i] = 0u; // 25% heavy hitter
            else keys[i] = (uint32_t)(r % G);
            vf[i] = (float)((int32_t)(r % 4096u) - 2048) * 0.125f;
            vi[i] = (int32_t)((r & 1u) ? 500000000 : -200000000) +
                    (int32_t)(r % 1000u);
        }
        // Canceling sum trap on group 0!
        keys[0] = 0u; vf[0] = 16777216.0f;
        keys[1] = 0u; vf[1] = 0.5f;
        keys[2] = 0u; vf[2] = -16777216.0f;

        id<MTLBuffer> b_oc = new_shared(dev, G * 8u);
        id<MTLBuffer> b_os = new_shared(dev, G * 8u);
        id<MTLBuffer> b_omn = new_shared(dev, G * 4u);
        id<MTLBuffer> b_omx = new_shared(dev, G * 4u);

        uint64_t *rc = (uint64_t *)malloc(G * 8u);
        double *rsf = (double *)malloc(G * 8u);
        int64_t *rsi = (int64_t *)malloc(G * 8u);
        float *rmnf = (float *)malloc(G * 4u);
        float *rmxf = (float *)malloc(G * 4u);
        int32_t *rmni = (int32_t *)malloc(G * 4u);
        int32_t *rmxi = (int32_t *)malloc(G * 4u);

        bm_olap_group_desc df = {n, G, BM_OLAP_GROUP_DENSE, BM_OLAP_F32};
        CHECK(bm_cpu_olap_group_agg(&df, keys, vf, NULL, rc, rsf, rmnf, rmxf,
                                    NULL, 0u) == BM_OK,
              "cpu ref f32 G=%u", G);

        for (int m = 0; m < 3; m++) {
            bm_gpu_olap *e = (m == 0) ? eng_gpu : eng_het;
            if (m == 1) bm_gpu_olap_set_split(e, 0.01f);
            if (m == 2) bm_gpu_olap_set_split(e, 0.99f);
            uint32_t ng = 0u;
            CHECK(bm_gpu_olap_group_agg(
                      e, &df, (__bridge void *)b_k, (__bridge void *)b_vf, NULL,
                      (__bridge void *)b_oc, (__bridge void *)b_os,
                      (__bridge void *)b_omn, (__bridge void *)b_omx, &ng,
                      NULL) == BM_OK &&
                      ng == G,
                  "gpu/het dense f32 G=%u m=%d", G, m);
            const uint64_t *gc = (const uint64_t *)b_oc.contents;
            const double *gs = (const double *)b_os.contents;
            const float *gmn = (const float *)b_omn.contents;
            const float *gmx = (const float *)b_omx.contents;
            for (uint32_t g = 0u; g < G; g++) {
                double tol = 1e-11 * (fabs(rsf[g]) + 1.0);
                if (gc[g] != rc[g] || fabs(gs[g] - rsf[g]) > tol ||
                    (rc[g] > 0u && (gmn[g] != rmnf[g] || gmx[g] != rmxf[g]))) {
                    CHECK(0, "dense f32 G=%u m=%d g=%u gs=%.6f rs=%.6f", G, m, g,
                          gs[g], rsf[g]);
                    break;
                }
            }
        }

        // Exact int64 dense check.
        bm_olap_group_desc di = {n, G, BM_OLAP_GROUP_DENSE, BM_OLAP_I32};
        CHECK(bm_cpu_olap_group_agg(&di, keys, vi, NULL, rc, rsi, rmni, rmxi,
                                    NULL, 0u) == BM_OK,
              "cpu ref i32");
        bm_gpu_olap_set_split(eng_het, 0.0f);
        CHECK(bm_gpu_olap_group_agg(
                  eng_gpu, &di, (__bridge void *)b_k, (__bridge void *)b_vi,
                  NULL, (__bridge void *)b_oc, (__bridge void *)b_os,
                  (__bridge void *)b_omn, (__bridge void *)b_omx, NULL,
                  NULL) == BM_OK &&
                  memcmp(b_oc.contents, rc, G * 8u) == 0 &&
                  memcmp(b_os.contents, rsi, G * 8u) == 0 &&
                  memcmp(b_omn.contents, rmni, G * 4u) == 0 &&
                  memcmp(b_omx.contents, rmxi, G * 4u) == 0,
              "gpu dense i32 exact G=%u", G);

        free(rc); free(rsf); free(rsi);
        free(rmnf); free(rmxf); free(rmni); free(rmxi);
    }

    // Hash mode: 5000 arbitrary 32-bit keys INCLUDING 0x00000000 & 0xFFFFFFFF!
    const uint32_t H_CAP = 8192u;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t m = i % 5000u;
        if (m == 0u) keys[i] = 0x00000000u;
        else if (m == 1u) keys[i] = 0xFFFFFFFFu;
        else keys[i] = m * 2654435761u;
    }
    bm_olap_group_desc dh = {n, H_CAP, BM_OLAP_GROUP_HASH, BM_OLAP_F32};
    uint32_t *rk = (uint32_t *)malloc(H_CAP * 4u);
    uint64_t *rc = (uint64_t *)malloc(H_CAP * 8u);
    double *rs = (double *)malloc(H_CAP * 8u);
    float *rmn = (float *)malloc(H_CAP * 4u);
    float *rmx = (float *)malloc(H_CAP * 4u);
    uint32_t rng_cnt = 0u;
    CHECK(bm_cpu_olap_group_agg(&dh, keys, vf, rk, rc, rs, rmn, rmx, &rng_cnt,
                                0u) == BM_OK &&
              rng_cnt == 5000u,
          "cpu hash 5000 keys");

    id<MTLBuffer> b_ok = new_shared(dev, H_CAP * 4u);
    id<MTLBuffer> b_oc = new_shared(dev, H_CAP * 8u);
    id<MTLBuffer> b_os = new_shared(dev, H_CAP * 8u);
    id<MTLBuffer> b_omn = new_shared(dev, H_CAP * 4u);
    id<MTLBuffer> b_omx = new_shared(dev, H_CAP * 4u);
    for (int m = 0; m < 2; m++) {
        bm_gpu_olap *e = (m == 0) ? eng_gpu : eng_het;
        uint32_t gng = 0u;
        CHECK(bm_gpu_olap_group_agg(
                  e, &dh, (__bridge void *)b_k, (__bridge void *)b_vf,
                  (__bridge void *)b_ok, (__bridge void *)b_oc,
                  (__bridge void *)b_os, (__bridge void *)b_omn,
                  (__bridge void *)b_omx, &gng, NULL) == BM_OK &&
                  gng == 5000u,
              "gpu/het hash 5000 keys m=%d gng=%u", m, gng);
        const uint32_t *gk = (const uint32_t *)b_ok.contents;
        const uint64_t *gc = (const uint64_t *)b_oc.contents;
        const double *gs = (const double *)b_os.contents;
        const float *gmn = (const float *)b_omn.contents;
        const float *gmx = (const float *)b_omx.contents;
        CHECK(gk[0] == 0x00000000u && gk[4999] == 0xFFFFFFFFu,
              "gpu/het hash endpoints");
        for (uint32_t i = 0u; i < 5000u; i++) {
            double tol = 1e-11 * (fabs(rs[i]) + 1.0);
            if (gk[i] != rk[i] || gc[i] != rc[i] || fabs(gs[i] - rs[i]) > tol ||
                gmn[i] != rmn[i] || gmx[i] != rmx[i]) {
                CHECK(0, "gpu/het hash mismatch m=%d i=%u", m, i);
                break;
            }
        }
    }

    // Hash overflow test on GPU.
    bm_olap_group_desc dh_ov = {n, 100u, BM_OLAP_GROUP_HASH, BM_OLAP_F32};
    uint32_t gng_ov = 0u;
    CHECK(bm_gpu_olap_group_agg(
              eng_gpu, &dh_ov, (__bridge void *)b_k, (__bridge void *)b_vf,
              (__bridge void *)b_ok, (__bridge void *)b_oc,
              (__bridge void *)b_os, (__bridge void *)b_omn,
              (__bridge void *)b_omx, &gng_ov, NULL) == BM_ERR_RANGE &&
              gng_ov == 5000u,
          "gpu hash overflow gng=%u", gng_ov);

    free(rk); free(rc); free(rs); free(rmn); free(rmx);
    bm_gpu_olap_free(eng_gpu);
    bm_gpu_olap_free(eng_het);
}

static void test_hw_hash_join(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_olap *eng_gpu = NULL, *eng_het = NULL;
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_GPU, &eng_gpu, NULL, 0u) == BM_OK,
          "create gpu");
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_HETERO, &eng_het, NULL, 0u) == BM_OK,
          "create het");
    if (!eng_gpu || !eng_het) return;

    uint64_t rng = 0x1080F007ull;
    // 1. Small PK-FK + Duplicate M:N across INNER/SEMI/ANTI, GPU + HETERO (0.01/0.99).
    for (int dup = 0; dup < 2; dup++) {
        uint32_t nr = dup ? 513u : 8193u;
        uint32_t ns = dup ? 2051u : 32771u;
        id<MTLBuffer> bR = new_shared(dev, nr * 4u);
        id<MTLBuffer> bS = new_shared(dev, ns * 4u);
        uint32_t *R = (uint32_t *)bR.contents;
        uint32_t *S = (uint32_t *)bS.contents;
        if (!dup) {
            R[0] = 0x00000000u; R[1] = 0xFFFFFFFFu;
            for (uint32_t i = 2u; i < nr; i++) R[i] = i * 13u + 5u;
        } else {
            for (uint32_t i = 0u; i < nr; i++) {
                uint32_t m = i % 31u;
                R[i] = (m == 0u) ? 0x00000000u
                                 : ((m == 1u) ? 0xFFFFFFFFu : m * 37u);
            }
        }
        for (uint32_t i = 0u; i < ns; i++) {
            uint64_t r = splitmix64(&rng);
            S[i] = ((r & 3u) < 2u) ? R[r % nr] : (uint32_t)(r | 0x40000000u);
        }
        for (int k = 0; k < 3; k++) {
            bm_olap_join_kind kind = (bm_olap_join_kind)k;
            ref_pair *ref = NULL;
            uint64_t rcnt = ref_sorted_merge_join(R, nr, S, ns, kind, &ref);
            uint32_t cap = (uint32_t)(rcnt + 16ull);
            id<MTLBuffer> bOB = new_shared(dev, cap * 4u);
            id<MTLBuffer> bOP = new_shared(dev, cap * 4u);
            bm_olap_join_desc jd = {nr, ns, cap, kind};

            for (int m = 0; m < 3; m++) {
                bm_gpu_olap *e = (m == 0) ? eng_gpu : eng_het;
                if (m == 1) bm_gpu_olap_set_split(e, 0.01f);
                if (m == 2) bm_gpu_olap_set_split(e, 0.99f);
                uint64_t gcnt = 0ull;
                bm_status st = bm_gpu_olap_hash_join(
                    e, &jd, (__bridge void *)bR, (__bridge void *)bS,
                    kind == BM_OLAP_JOIN_INNER ? (__bridge void *)bOB : NULL,
                    (__bridge void *)bOP, &gcnt, NULL);
                CHECK(st == BM_OK &&
                          verify_join_pairs((const uint32_t *)bOB.contents,
                                            (const uint32_t *)bOP.contents,
                                            gcnt, ref, rcnt, kind),
                      "hw join dup=%d kind=%d m=%d gcnt=%llu rcnt=%llu", dup, k,
                      m, (unsigned long long)gcnt, (unsigned long long)rcnt);
            }
            free(ref);
        }
    }

    // 2. Large build (n_build = 600,000 >= 524,288) exercising L2-hot 64-partition
    //    radix path (both PK-FK unique AND duplicate fallback!) on GPU + HETERO!
    bm_gpu_olap_set_split(eng_het, 0.0f);
    for (int dup = 0; dup < 2; dup++) {
        uint32_t nr = 600000u;
        uint32_t ns = 200003u;
        id<MTLBuffer> bR = new_shared(dev, nr * 4u);
        id<MTLBuffer> bS = new_shared(dev, ns * 4u);
        uint32_t *R = (uint32_t *)bR.contents;
        uint32_t *S = (uint32_t *)bS.contents;
        R[0] = 0x00000000u;
        R[1] = 0xFFFFFFFFu;
        for (uint32_t i = 2u; i < nr; i++) {
            R[i] = dup ? (i % 300000u) * 2u + 1u : (i * 3u + 1u);
        }
        for (uint32_t i = 0u; i < ns; i++) {
            uint64_t r = splitmix64(&rng);
            S[i] = ((r & 3u) < 2u) ? R[r % nr] : (uint32_t)(r | 0x80000000u);
        }
        uint32_t cap = ns * (dup ? 3u : 1u) + 64u;
        uint32_t *ref_b = (uint32_t *)malloc(cap * 4u);
        uint32_t *ref_p = (uint32_t *)malloc(cap * 4u);
        uint64_t rcnt = 0ull;
        bm_olap_join_desc jd = {nr, ns, cap, BM_OLAP_JOIN_INNER};
        CHECK(bm_cpu_olap_hash_join(&jd, R, S, ref_b, ref_p, &rcnt, 0u) == BM_OK,
              "cpu ref large join dup=%d", dup);
        ref_pair *rp = (ref_pair *)malloc((size_t)rcnt * sizeof *rp);
        for (uint64_t i = 0ull; i < rcnt; i++) {
            rp[i].p_idx = ref_p[i];
            rp[i].b_idx = ref_b[i];
        }
        qsort(rp, (size_t)rcnt, sizeof *rp, cmp_ref_pair);

        id<MTLBuffer> bOB = new_shared(dev, cap * 4u);
        id<MTLBuffer> bOP = new_shared(dev, cap * 4u);
        for (int m = 0; m < 2; m++) {
            bm_gpu_olap *e = (m == 0) ? eng_gpu : eng_het;
            uint64_t gcnt = 0ull;
            CHECK(bm_gpu_olap_hash_join(
                      e, &jd, (__bridge void *)bR, (__bridge void *)bS,
                      (__bridge void *)bOB, (__bridge void *)bOP, &gcnt,
                      NULL) == BM_OK &&
                      verify_join_pairs((const uint32_t *)bOB.contents,
                                        (const uint32_t *)bOP.contents, gcnt,
                                        rp, rcnt, BM_OLAP_JOIN_INNER),
                  "large partitioned join dup=%d m=%d gcnt=%llu rcnt=%llu", dup,
                  m, (unsigned long long)gcnt, (unsigned long long)rcnt);
        }
        free(ref_b); free(ref_p); free(rp);
    }

    bm_gpu_olap_free(eng_gpu);
    bm_gpu_olap_free(eng_het);
}

static void test_hw_filter_agg(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_olap *eng_gpu = NULL, *eng_het = NULL;
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_GPU, &eng_gpu, NULL, 0u) == BM_OK,
          "create gpu");
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_HETERO, &eng_het, NULL, 0u) == BM_OK,
          "create het");
    if (!eng_gpu || !eng_het) return;

    uint64_t rng = 0x10809008ull;
    const uint32_t ns[2] = {100003u, 200017u};
    for (int si = 0; si < 2; si++) {
        uint32_t n = ns[si];
        id<MTLBuffer> bA = new_shared(dev, n * 4u);
        id<MTLBuffer> bB = new_shared(dev, n * 4u);
        id<MTLBuffer> bV = new_shared(dev, n * 4u);
        float *a = (float *)bA.contents;
        float *b = (float *)bB.contents;
        float *v = (float *)bV.contents;
        for (uint32_t i = 0u; i < n; i++) {
            uint64_t r = splitmix64(&rng);
            a[i] = (float)((int32_t)(r % 2000u) - 1000) * 0.5f;
            b[i] = (float)((int32_t)((r >> 16) % 2000u) - 1000) * 0.5f;
            v[i] = (float)((int32_t)((r >> 32) % 2000u) - 1000) * 0.25f;
        }
        // Canceling sum trap!
        a[0] = 0.0f; b[0] = 10.0f; v[0] = 16777216.0f;
        a[1] = 0.0f; b[1] = 10.0f; v[1] = 0.25f;
        a[2] = 0.0f; b[2] = 10.0f; v[2] = -16777216.0f;

        bm_olap_filter_agg_desc d = {0};
        d.n = n;
        d.pred_dtype = BM_OLAP_F32;
        d.val_dtype = BM_OLAP_F32;
        d.cmp_a = BM_OLAP_CMP_BETWEEN;
        d.lo_a_f32 = -200.0f;
        d.hi_a_f32 = 200.0f;
        d.has_col_b = 1u;
        d.cmp_b = BM_OLAP_CMP_GE;
        d.lo_b_f32 = 0.0f;

        bm_olap_agg_result ref;
        CHECK(bm_cpu_olap_filter_agg(&d, a, b, v, &ref, 0u) == BM_OK, "ref fagg");

        bm_olap_agg_result got;
        CHECK(bm_gpu_olap_filter_agg(eng_gpu, &d, (__bridge void *)bA,
                                     (__bridge void *)bB, (__bridge void *)bV,
                                     &got, NULL) == BM_OK &&
                  got.count == ref.count &&
                  fabs(got.sum_f64 - ref.sum_f64) <=
                      1e-11 * (fabs(ref.sum_f64) + 1.0) &&
                  got.min_f32 == ref.min_f32 && got.max_f32 == ref.max_f32,
              "gpu fagg n=%u", n);

        // 8-call steady-state HETERO across two shape keys (tests key-aware cal_wait!).
        for (int rep = 0; rep < 8; rep++) {
            CHECK(bm_gpu_olap_filter_agg(eng_het, &d, (__bridge void *)bA,
                                         (__bridge void *)bB,
                                         (__bridge void *)bV, &got,
                                         NULL) == BM_OK &&
                      got.count == ref.count &&
                      fabs(got.sum_f64 - ref.sum_f64) <=
                          1e-11 * (fabs(ref.sum_f64) + 1.0) &&
                      got.min_f32 == ref.min_f32 && got.max_f32 == ref.max_f32,
                  "het fagg n=%u rep=%d", n, rep);
        }
    }
    bm_gpu_olap_free(eng_gpu);
    bm_gpu_olap_free(eng_het);
}

// Tests single-CB chaining of ALL 5 public _encode APIs + 0xA5 guard canaries
// placed immediately before off and immediately at off + documented_bytes!
static void test_hw_encode_canaries_and_chaining(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    bm_gpu_olap *eng = NULL;
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_GPU, &eng, NULL, 0u) == BM_OK,
          "create encode eng");
    if (!eng) return;

    const size_t off4 = 64u, off8 = 64u, tail = 64u;
    const uint32_t n = 4113u, G = 37u, nr = 128u, cap = 4113u;

    id<MTLBuffer> b_ucol = new_shared(dev, off4 + n * 4u + tail);
    id<MTLBuffer> b_fcol = new_shared(dev, off4 + n * 4u + tail);
    id<MTLBuffer> b_keys = new_shared(dev, off4 + n * 4u + tail);
    id<MTLBuffer> b_R = new_shared(dev, off4 + nr * 4u + tail);

    uint32_t *ucol = (uint32_t *)((uint8_t *)b_ucol.contents + off4);
    float *fcol = (float *)((uint8_t *)b_fcol.contents + off4);
    uint32_t *keys = (uint32_t *)((uint8_t *)b_keys.contents + off4);
    uint32_t *R = (uint32_t *)((uint8_t *)b_R.contents + off4);
    uint64_t rng = 0x1080AA09ull;
    for (uint32_t i = 0u; i < nr; i++) R[i] = i * 5u;
    for (uint32_t i = 0u; i < n; i++) {
        uint64_t r = splitmix64(&rng);
        ucol[i] = (uint32_t)(r % 500u);
        fcol[i] = (float)((int32_t)(r % 1000u) - 500) * 0.5f;
        keys[i] = (uint32_t)(r % G);
    }

    // Allocate 0xA5-poisoned guarded output + exact-size count/summary buffers.
    id<MTLBuffer> o_fu_idx = new_shared(dev, off4 + n * 4u + tail);
    id<MTLBuffer> o_fu_val = new_shared(dev, off4 + n * 4u + tail);
    id<MTLBuffer> o_fu_cnt = new_shared(dev, off4 + BM_OLAP_FILTER_COUNT_BYTES + tail);

    id<MTLBuffer> o_ff_idx = new_shared(dev, off4 + n * 4u + tail);
    id<MTLBuffer> o_ff_val = new_shared(dev, off4 + n * 4u + tail);
    id<MTLBuffer> o_ff_cnt = new_shared(dev, off4 + BM_OLAP_FILTER_COUNT_BYTES + tail);

    id<MTLBuffer> o_gk = new_shared(dev, off4 + G * 4u + tail);
    id<MTLBuffer> o_gc = new_shared(dev, off8 + G * 8u + tail);
    id<MTLBuffer> o_gs = new_shared(dev, off8 + G * 8u + tail);
    id<MTLBuffer> o_gmn = new_shared(dev, off4 + G * 4u + tail);
    id<MTLBuffer> o_gmx = new_shared(dev, off4 + G * 4u + tail);
    id<MTLBuffer> o_gng = new_shared(dev, off4 + BM_OLAP_GROUP_COUNT_BYTES + tail);

    id<MTLBuffer> o_jb = new_shared(dev, off4 + cap * 4u + tail);
    id<MTLBuffer> o_jp = new_shared(dev, off4 + cap * 4u + tail);
    id<MTLBuffer> o_jc = new_shared(dev, off8 + BM_OLAP_JOIN_COUNT_BYTES + tail);

    id<MTLBuffer> o_fa = new_shared(dev, off8 + BM_OLAP_AGG_RESULT_BYTES + tail);

    id<MTLBuffer> all_outs[] = {o_fu_idx, o_fu_val, o_fu_cnt, o_ff_idx,
                                o_ff_val, o_ff_cnt, o_gk,     o_gc,
                                o_gs,     o_gmn,    o_gmx,    o_gng,
                                o_jb,     o_jp,     o_jc,     o_fa};
    for (size_t i = 0u; i < sizeof(all_outs) / sizeof(all_outs[0]); i++) {
        memset(all_outs[i].contents, 0xA5, all_outs[i].length);
    }

    bm_olap_filter_u32_desc dfu = {n, BM_OLAP_CMP_BETWEEN, 50u, 250u,
                                   0u, BM_OLAP_CMP_EQ, 0u, 0u, 0u};
    bm_olap_filter_f32_desc dff = {n, BM_OLAP_CMP_GE, 0.0f, 0.0f,
                                   0u, BM_OLAP_CMP_EQ, 0.0f, 0.0f, 0u};
    bm_olap_group_desc dg = {n, G, BM_OLAP_GROUP_HASH, BM_OLAP_F32};
    bm_olap_join_desc dj = {nr, n, cap, BM_OLAP_JOIN_INNER};
    bm_olap_filter_agg_desc dfa = {0};
    dfa.n = n;
    dfa.pred_dtype = BM_OLAP_F32;
    dfa.val_dtype = BM_OLAP_F32;
    dfa.cmp_a = BM_OLAP_CMP_LE;
    dfa.lo_a_f32 = 100.0f;

    // Chain ALL 5 public _encode calls onto ONE SINGLE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_olap_filter_u32_encode(
              eng, (__bridge void *)cb, &dfu, (__bridge void *)b_ucol, off4,
              NULL, 0u, NULL, 0u, (__bridge void *)o_fu_idx, off4,
              (__bridge void *)o_fu_val, off4, (__bridge void *)o_fu_cnt,
              off4) == BM_OK,
          "encode filter_u32");
    CHECK(bm_gpu_olap_filter_f32_encode(
              eng, (__bridge void *)cb, &dff, (__bridge void *)b_fcol, off4,
              NULL, 0u, NULL, 0u, (__bridge void *)o_ff_idx, off4,
              (__bridge void *)o_ff_val, off4, (__bridge void *)o_ff_cnt,
              off4) == BM_OK,
          "encode filter_f32");
    CHECK(bm_gpu_olap_group_agg_encode(
              eng, (__bridge void *)cb, &dg, (__bridge void *)b_keys, off4,
              (__bridge void *)b_fcol, off4, (__bridge void *)o_gk, off4,
              (__bridge void *)o_gc, off8, (__bridge void *)o_gs, off8,
              (__bridge void *)o_gmn, off4, (__bridge void *)o_gmx, off4,
              (__bridge void *)o_gng, off4) == BM_OK,
          "encode group_agg");
    CHECK(bm_gpu_olap_hash_join_encode(
              eng, (__bridge void *)cb, &dj, (__bridge void *)b_R, off4,
              (__bridge void *)b_ucol, off4, (__bridge void *)o_jb, off4,
              (__bridge void *)o_jp, off4, (__bridge void *)o_jc, off8) == BM_OK,
          "encode hash_join");
    CHECK(bm_gpu_olap_filter_agg_encode(
              eng, (__bridge void *)cb, &dfa, (__bridge void *)b_fcol, off4,
              NULL, 0u, NULL, 0u, (__bridge void *)o_fa, off8) == BM_OK,
          "encode filter_agg");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained CB status");

    // Verify EVERY 0xA5 guard canary including exact +4/+8/+40 count/summary boundaries!
    CHECK(check_canary_bytes(o_fu_idx.contents, off4, n * 4u, o_fu_idx.length), "fu_idx canary");
    CHECK(check_canary_bytes(o_fu_val.contents, off4, n * 4u, o_fu_val.length), "fu_val canary");
    CHECK(check_canary_bytes(o_fu_cnt.contents, off4, BM_OLAP_FILTER_COUNT_BYTES, o_fu_cnt.length), "fu_cnt +4B canary");
    CHECK(check_canary_bytes(o_ff_idx.contents, off4, n * 4u, o_ff_idx.length), "ff_idx canary");
    CHECK(check_canary_bytes(o_ff_val.contents, off4, n * 4u, o_ff_val.length), "ff_val canary");
    CHECK(check_canary_bytes(o_ff_cnt.contents, off4, BM_OLAP_FILTER_COUNT_BYTES, o_ff_cnt.length), "ff_cnt +4B canary");
    CHECK(check_canary_bytes(o_gk.contents, off4, G * 4u, o_gk.length), "gk canary");
    CHECK(check_canary_bytes(o_gc.contents, off8, G * 8u, o_gc.length), "gc canary");
    CHECK(check_canary_bytes(o_gs.contents, off8, G * 8u, o_gs.length), "gs canary");
    CHECK(check_canary_bytes(o_gmn.contents, off4, G * 4u, o_gmn.length), "gmn canary");
    CHECK(check_canary_bytes(o_gmx.contents, off4, G * 4u, o_gmx.length), "gmx canary");
    CHECK(check_canary_bytes(o_gng.contents, off4, BM_OLAP_GROUP_COUNT_BYTES, o_gng.length), "gng +4B canary");
    CHECK(check_canary_bytes(o_jb.contents, off4, cap * 4u, o_jb.length), "jb canary");
    CHECK(check_canary_bytes(o_jp.contents, off4, cap * 4u, o_jp.length), "jp canary");
    CHECK(check_canary_bytes(o_jc.contents, off8, BM_OLAP_JOIN_COUNT_BYTES, o_jc.length), "jc +8B canary");
    CHECK(check_canary_bytes(o_fa.contents, off8, BM_OLAP_AGG_RESULT_BYTES, o_fa.length), "fa +40B canary");

    // Cross-check outputs against CPU reference.
    bm_olap_agg_result ref_fa, got_fa;
    CHECK(bm_cpu_olap_filter_agg(&dfa, fcol, NULL, NULL, &ref_fa, 0u) == BM_OK, "ref fa");
    memcpy(&got_fa, (const uint8_t *)o_fa.contents + off8, sizeof got_fa);
    CHECK(got_fa.count == ref_fa.count &&
              fabs(got_fa.sum_f64 - ref_fa.sum_f64) <= 1e-11 * (fabs(ref_fa.sum_f64) + 1.0),
          "chained filter_agg parity");
    uint32_t gng = *(const uint32_t *)((const uint8_t *)o_gng.contents + off4);
    CHECK(gng == G, "chained group_agg count %u == %u", gng, G);

    bm_gpu_olap_free(eng);
}

// Full every-slot MTLStorageModePrivate matrix across all 5 ops & all 4 modes!
static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_olap *e_cpu = NULL, *e_het = NULL, *e_gpu = NULL, *e_auto = NULL;
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q, BM_OLAP_CPU, &e_cpu, NULL, 0u) == BM_OK, "cpu");
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q, BM_OLAP_HETERO, &e_het, NULL, 0u) == BM_OK, "het");
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q, BM_OLAP_GPU, &e_gpu, NULL, 0u) == BM_OK, "gpu");
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q, BM_OLAP_AUTO, &e_auto, NULL, 0u) == BM_OK, "auto");
    if (!e_cpu || !e_het || !e_gpu || !e_auto) return;

    const uint32_t n = 1024u, G = 16u;
    uint32_t hu[1024], hk[1024], hR[16];
    float hf[1024];
    uint8_t hm[1024];
    for (uint32_t i = 0u; i < 16u; i++) hR[i] = i;
    for (uint32_t i = 0u; i < n; i++) {
        hu[i] = i % 32u;
        hk[i] = i % G;
        hf[i] = (float)(i % 64u) - 16.0f;
        hm[i] = (uint8_t)(i & 1u);
    }

    // Shared + Private copies for every slot.
    id<MTLBuffer> s4 = new_shared(dev, n * 4u), p4 = new_private_from(dev, q, hu, n * 4u);
    id<MTLBuffer> s4b = new_shared(dev, n * 4u), p4b = new_private_from(dev, q, hf, n * 4u);
    id<MTLBuffer> s1 = new_shared(dev, n), p1 = new_private_from(dev, q, hm, n);
    id<MTLBuffer> so1 = new_shared(dev, n * 4u), po1 = new_private_from(dev, q, NULL, n * 4u);
    id<MTLBuffer> so2 = new_shared(dev, n * 4u), po2 = new_private_from(dev, q, NULL, n * 4u);
    memcpy(s4.contents, hu, n * 4u);
    memcpy(s4b.contents, hf, n * 4u);
    memcpy(s1.contents, hm, n);

    // 1. filter_u32 (5 active slots: col, col2, mask, out_idx, out_val)
    bm_olap_filter_u32_desc dfu = {n, BM_OLAP_CMP_LE, 15u, 0u, 1u, BM_OLAP_CMP_GE, 0u, 0u, 1u};
    for (int slot = 0; slot < 5; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? p4 : s4);
        void *a1 = (__bridge void *)(slot == 1 ? p4 : s4);
        void *a2 = (__bridge void *)(slot == 2 ? p1 : s1);
        void *a3 = (__bridge void *)(slot == 3 ? po1 : so1);
        void *a4 = (__bridge void *)(slot == 4 ? po2 : so2);
        CHECK(bm_gpu_olap_filter_u32(e_cpu, &dfu, a0, a1, a2, a3, a4, NULL, NULL) == BM_ERR_ARG,
              "cpu filter_u32 priv slot %d", slot);
        CHECK(bm_gpu_olap_filter_u32(e_het, &dfu, a0, a1, a2, a3, a4, NULL, NULL) == BM_ERR_ARG,
              "het filter_u32 priv slot %d", slot);
    }
    bm_olap_filter_info fi = {0};
    CHECK(bm_gpu_olap_filter_u32(e_auto, &dfu, (__bridge void *)p4, (__bridge void *)p4,
                                 (__bridge void *)p1, (__bridge void *)po1,
                                 (__bridge void *)po2, &fi, NULL) == BM_OK && fi.count == 256u,
          "auto filter_u32 all-private");

    // 2. filter_f32 (5 active slots)
    bm_olap_filter_f32_desc dff = {n, BM_OLAP_CMP_GE, 0.0f, 0.0f, 1u, BM_OLAP_CMP_LE, 32.0f, 0.0f, 1u};
    for (int slot = 0; slot < 5; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? p4b : s4b);
        void *a1 = (__bridge void *)(slot == 1 ? p4b : s4b);
        void *a2 = (__bridge void *)(slot == 2 ? p1 : s1);
        void *a3 = (__bridge void *)(slot == 3 ? po1 : so1);
        void *a4 = (__bridge void *)(slot == 4 ? po2 : so2);
        CHECK(bm_gpu_olap_filter_f32(e_cpu, &dff, a0, a1, a2, a3, a4, NULL, NULL) == BM_ERR_ARG,
              "cpu filter_f32 priv slot %d", slot);
        CHECK(bm_gpu_olap_filter_f32(e_het, &dff, a0, a1, a2, a3, a4, NULL, NULL) == BM_ERR_ARG,
              "het filter_f32 priv slot %d", slot);
    }
    CHECK(bm_gpu_olap_filter_f32(e_gpu, &dff, (__bridge void *)p4b, (__bridge void *)p4b,
                                 (__bridge void *)p1, (__bridge void *)po1,
                                 (__bridge void *)po2, &fi, NULL) == BM_OK && fi.count > 0u,
          "gpu filter_f32 all-private");

    // 3. group_agg (7 active slots: keys, val, out_keys, out_count, out_sum, out_min, out_max)
    id<MTLBuffer> sk = new_shared(dev, n * 4u), pk = new_private_from(dev, q, hk, n * 4u);
    memcpy(sk.contents, hk, n * 4u);
    id<MTLBuffer> sg4a = new_shared(dev, G * 4u), pg4a = new_private_from(dev, q, NULL, G * 4u);
    id<MTLBuffer> sg8a = new_shared(dev, G * 8u), pg8a = new_private_from(dev, q, NULL, G * 8u);
    id<MTLBuffer> sg8b = new_shared(dev, G * 8u), pg8b = new_private_from(dev, q, NULL, G * 8u);
    id<MTLBuffer> sg4b = new_shared(dev, G * 4u), pg4b = new_private_from(dev, q, NULL, G * 4u);
    id<MTLBuffer> sg4c = new_shared(dev, G * 4u), pg4c = new_private_from(dev, q, NULL, G * 4u);
    bm_olap_group_desc dg = {n, G, BM_OLAP_GROUP_DENSE, BM_OLAP_F32};
    for (int slot = 0; slot < 7; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? pk : sk);
        void *a1 = (__bridge void *)(slot == 1 ? p4b : s4b);
        void *a2 = (__bridge void *)(slot == 2 ? pg4a : sg4a);
        void *a3 = (__bridge void *)(slot == 3 ? pg8a : sg8a);
        void *a4 = (__bridge void *)(slot == 4 ? pg8b : sg8b);
        void *a5 = (__bridge void *)(slot == 5 ? pg4b : sg4b);
        void *a6 = (__bridge void *)(slot == 6 ? pg4c : sg4c);
        CHECK(bm_gpu_olap_group_agg(e_cpu, &dg, a0, a1, a2, a3, a4, a5, a6, NULL, NULL) == BM_ERR_ARG,
              "cpu group_agg priv slot %d", slot);
        CHECK(bm_gpu_olap_group_agg(e_het, &dg, a0, a1, a2, a3, a4, a5, a6, NULL, NULL) == BM_ERR_ARG,
              "het group_agg priv slot %d", slot);
    }
    CHECK(bm_gpu_olap_group_agg(e_auto, &dg, (__bridge void *)pk, (__bridge void *)p4b,
                                (__bridge void *)pg4a, (__bridge void *)pg8a,
                                (__bridge void *)pg8b, (__bridge void *)pg4b,
                                (__bridge void *)pg4c, NULL, NULL) == BM_OK,
          "auto group_agg all-private");
    uint64_t gc_rb[16];
    read_private(dev, q, pg8a, gc_rb, sizeof gc_rb);
    CHECK(gc_rb[0] == n / G, "group_agg private readback");

    // 4. hash_join (4 active slots: build, probe, out_build, out_probe)
    id<MTLBuffer> sR = new_shared(dev, 16u * 4u), pR = new_private_from(dev, q, hR, 16u * 4u);
    memcpy(sR.contents, hR, 16u * 4u);
    bm_olap_join_desc dj = {16u, n, n, BM_OLAP_JOIN_INNER};
    uint64_t jc = 0ull;
    for (int slot = 0; slot < 4; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? pR : sR);
        void *a1 = (__bridge void *)(slot == 1 ? p4 : s4);
        void *a2 = (__bridge void *)(slot == 2 ? po1 : so1);
        void *a3 = (__bridge void *)(slot == 3 ? po2 : so2);
        CHECK(bm_gpu_olap_hash_join(e_cpu, &dj, a0, a1, a2, a3, &jc, NULL) == BM_ERR_ARG,
              "cpu join priv slot %d", slot);
        CHECK(bm_gpu_olap_hash_join(e_het, &dj, a0, a1, a2, a3, &jc, NULL) == BM_ERR_ARG,
              "het join priv slot %d", slot);
    }
    CHECK(bm_gpu_olap_hash_join(e_auto, &dj, (__bridge void *)pR, (__bridge void *)p4,
                                (__bridge void *)po1, (__bridge void *)po2, &jc,
                                NULL) == BM_OK && jc == 512ull,
          "auto join all-private jc=%llu", (unsigned long long)jc);

    // 5. filter_agg (3 active slots: col_a, col_b, val)
    bm_olap_filter_agg_desc dfa = {0};
    dfa.n = n; dfa.pred_dtype = BM_OLAP_F32; dfa.val_dtype = BM_OLAP_F32;
    dfa.cmp_a = BM_OLAP_CMP_GE; dfa.lo_a_f32 = 0.0f;
    dfa.has_col_b = 1u; dfa.cmp_b = BM_OLAP_CMP_LE; dfa.lo_b_f32 = 32.0f;
    bm_olap_agg_result ar;
    for (int slot = 0; slot < 3; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? p4b : s4b);
        void *a1 = (__bridge void *)(slot == 1 ? p4b : s4b);
        void *a2 = (__bridge void *)(slot == 2 ? p4b : s4b);
        CHECK(bm_gpu_olap_filter_agg(e_cpu, &dfa, a0, a1, a2, &ar, NULL) == BM_ERR_ARG,
              "cpu fagg priv slot %d", slot);
        CHECK(bm_gpu_olap_filter_agg(e_het, &dfa, a0, a1, a2, &ar, NULL) == BM_ERR_ARG,
              "het fagg priv slot %d", slot);
    }
    CHECK(bm_gpu_olap_filter_agg(e_auto, &dfa, (__bridge void *)p4b, (__bridge void *)p4b,
                                 (__bridge void *)p4b, &ar, NULL) == BM_OK && ar.count > 0u,
          "auto fagg all-private");

    bm_gpu_olap_free(e_cpu);
    bm_gpu_olap_free(e_het);
    bm_gpu_olap_free(e_gpu);
    bm_gpu_olap_free(e_auto);
}

typedef struct gpu_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_olap *eng_gpu;
    bm_gpu_olap *eng_het;
    int tid;
    int ok;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
    @autoreleasepool {
        uint32_t n = 4096u, G = 32u;
        id<MTLBuffer> bf = new_shared(a->dev, n * 4u);
        id<MTLBuffer> bk = new_shared(a->dev, n * 4u);
        id<MTLBuffer> bR = new_shared(a->dev, G * 4u);
        id<MTLBuffer> boi = new_shared(a->dev, n * 4u);
        id<MTLBuffer> bob = new_shared(a->dev, n * 4u);
        id<MTLBuffer> bop = new_shared(a->dev, n * 4u);
        id<MTLBuffer> bgc = new_shared(a->dev, G * 8u);
        id<MTLBuffer> bgs = new_shared(a->dev, G * 8u);
        id<MTLBuffer> bcnt = new_shared(a->dev, 16u);
        float *fp = (float *)bf.contents;
        uint32_t *kp = (uint32_t *)bk.contents;
        uint32_t *rp = (uint32_t *)bR.contents;
        for (uint32_t i = 0u; i < G; i++) rp[i] = i;
        for (uint32_t i = 0u; i < n; i++) {
            fp[i] = (float)((i + (uint32_t)a->tid) % 100u);
            kp[i] = (i + (uint32_t)a->tid) % G;
        }
        a->ok = 1;
        bm_olap_filter_f32_desc df = {n, BM_OLAP_CMP_BETWEEN, 10.0f, 59.0f,
                                      0u, BM_OLAP_CMP_EQ, 0.0f, 0.0f, 0u};
        bm_olap_group_desc dg = {n, G, BM_OLAP_GROUP_DENSE, BM_OLAP_F32};
        bm_olap_join_desc dj = {G, n, n, BM_OLAP_JOIN_INNER};
        bm_olap_filter_agg_desc dfa = {0};
        dfa.n = n; dfa.pred_dtype = BM_OLAP_F32; dfa.val_dtype = BM_OLAP_F32;
        dfa.cmp_a = BM_OLAP_CMP_GE; dfa.lo_a_f32 = 50.0f;

        for (int it = 0; it < 4; it++) {
            bm_olap_filter_info fi;
            if (bm_gpu_olap_filter_f32(a->eng_het, &df, (__bridge void *)bf,
                                       NULL, NULL, (__bridge void *)boi, NULL,
                                       &fi, NULL) != BM_OK)
                a->ok = 0;
            if (bm_gpu_olap_group_agg(a->eng_het, &dg, (__bridge void *)bk,
                                      (__bridge void *)bf, NULL,
                                      (__bridge void *)bgc, (__bridge void *)bgs,
                                      NULL, NULL, NULL, NULL) != BM_OK)
                a->ok = 0;
            uint64_t jc = 0ull;
            if (bm_gpu_olap_hash_join(a->eng_het, &dj, (__bridge void *)bR,
                                      (__bridge void *)bk, (__bridge void *)bob,
                                      (__bridge void *)bop, &jc, NULL) != BM_OK ||
                jc != n)
                a->ok = 0;
            bm_olap_agg_result ar;
            if (bm_gpu_olap_filter_agg(a->eng_het, &dfa, (__bridge void *)bf,
                                       NULL, NULL, &ar, NULL) != BM_OK)
                a->ok = 0;

            // Concurrent _encode on shared handle with caller's own CB!
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_olap_filter_f32_encode(
                    a->eng_gpu, (__bridge void *)cb, &df, (__bridge void *)bf,
                    0u, NULL, 0u, NULL, 0u, (__bridge void *)boi, 0u, NULL, 0u,
                    (__bridge void *)bcnt, 0u) != BM_OK)
                a->ok = 0;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) a->ok = 0;
        }
    }
    return NULL;
}

// AUTO routes group-agg and hash-join by data shape. The route is not readable
// as a value, but gpu_ns_out is: it stays 0.0 on a pure CPU run and is non-zero
// once a command buffer has completed, so "did AUTO stay off the GPU" is an
// exact assertion rather than a timing comparison that ambient load can flip.
static void test_hw_auto_route(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_olap *eng_auto = NULL;
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_AUTO, &eng_auto, NULL, 0u) == BM_OK,
          "route auto");
    if (!eng_auto) return;

    // 1. A 65536-probe unique INNER join: the CPU band ends at 262144 probe
    //    rows, so AUTO must not touch the GPU. The previous cut sent this exact
    //    call to the GPU.
    {
        const uint32_t np = 65536u;
        id<MTLBuffer> bb = new_shared(dev, (size_t)np * 4u);
        id<MTLBuffer> pb = new_shared(dev, (size_t)np * 4u);
        id<MTLBuffer> ob = new_shared(dev, (size_t)np * 4u);
        id<MTLBuffer> op = new_shared(dev, (size_t)np * 4u);
        for (uint32_t i = 0u; i < np; i++) {
            ((uint32_t *)bb.contents)[i] = i;
            ((uint32_t *)pb.contents)[i] = i;
        }
        bm_olap_join_desc dj = {np, np, np, BM_OLAP_JOIN_INNER};
        uint64_t cnt = 0ull;
        double gpu_ns = -1.0;
        CHECK(bm_gpu_olap_hash_join(eng_auto, &dj, (__bridge void *)bb,
                                    (__bridge void *)pb, (__bridge void *)ob,
                                    (__bridge void *)op, &cnt,
                                    &gpu_ns) == BM_OK && cnt == np,
              "route join cpu band");
        CHECK(gpu_ns == 0.0,
              "auto 64k-probe join stays on the cpu (gpu_ns %.0f)", gpu_ns);
    }

    // 2. One key on both sides with a 4M-pair output buffer: emitting the
    //    duplicate chain serially costs the CPU 290.5 ms against the GPU's
    //    94.4 ms, so AUTO takes the GPU even inside the CPU band.
    {
        const uint32_t np = 65536u, cap = 4194304u;
        id<MTLBuffer> bb = new_shared(dev, (size_t)np * 4u);
        id<MTLBuffer> pb = new_shared(dev, (size_t)np * 4u);
        id<MTLBuffer> ob = new_shared(dev, (size_t)cap * 4u);
        id<MTLBuffer> op = new_shared(dev, (size_t)cap * 4u);
        for (uint32_t i = 0u; i < np; i++) {
            ((uint32_t *)bb.contents)[i] = 0u;
            ((uint32_t *)pb.contents)[i] = 0u;
        }
        bm_olap_join_desc dj = {np, np, cap, BM_OLAP_JOIN_INNER};
        uint64_t cnt = 0ull;
        double gpu_ns = -1.0;
        const bm_status st = bm_gpu_olap_hash_join(
            eng_auto, &dj, (__bridge void *)bb, (__bridge void *)pb,
            (__bridge void *)ob, (__bridge void *)op, &cnt, &gpu_ns);
        CHECK(st == BM_ERR_RANGE && cnt == (uint64_t)np * (uint64_t)np,
              "route join one key both sides");
        CHECK(gpu_ns > 0.0,
              "auto join with one key on both sides takes the gpu");
    }

    // 3. Group-agg below 262144 rows stays on the CPU. 4. One hot key into a
    //    262144-group dense table stays on the CPU, where the GPU hash path
    //    degenerates and AUTO used to route HETERO. 5. The same key into eight
    //    groups is not one-sided, so AUTO keeps HETERO and the GPU runs.
    {
        const uint32_t n = 1048576u, G = 262144u;
        id<MTLBuffer> kb = new_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> vb = new_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> oc = new_shared(dev, (size_t)G * 8u);
        id<MTLBuffer> os = new_shared(dev, (size_t)G * 8u);
        for (uint32_t i = 0u; i < n; i++) {
            ((uint32_t *)kb.contents)[i] = 0u;
            ((float *)vb.contents)[i] = 1.0f;
        }
        bm_olap_group_desc dg = {65536u, 16u, BM_OLAP_GROUP_DENSE, BM_OLAP_F32};
        double gpu_ns = -1.0;
        uint32_t ng = 0u;
        CHECK(bm_gpu_olap_group_agg(eng_auto, &dg, (__bridge void *)kb,
                                    (__bridge void *)vb, NULL,
                                    (__bridge void *)oc, (__bridge void *)os,
                                    NULL, NULL, &ng, &gpu_ns) == BM_OK,
              "route group cpu band");
        CHECK(gpu_ns == 0.0,
              "auto 64k-row group-agg stays on the cpu (gpu_ns %.0f)", gpu_ns);

        dg.n = n;
        dg.num_groups = G;
        gpu_ns = -1.0;
        CHECK(bm_gpu_olap_group_agg(eng_auto, &dg, (__bridge void *)kb,
                                    (__bridge void *)vb, NULL,
                                    (__bridge void *)oc, (__bridge void *)os,
                                    NULL, NULL, &ng, &gpu_ns) == BM_OK,
              "route group one hot");
        CHECK(gpu_ns == 0.0,
              "auto one-hot 262144-group agg stays off the gpu (gpu_ns %.0f)",
              gpu_ns);

        dg.num_groups = 8u;
        gpu_ns = -1.0;
        CHECK(bm_gpu_olap_group_agg(eng_auto, &dg, (__bridge void *)kb,
                                    (__bridge void *)vb, NULL,
                                    (__bridge void *)oc, (__bridge void *)os,
                                    NULL, NULL, &ng, &gpu_ns) == BM_OK,
              "route group hetero");
        CHECK(gpu_ns > 0.0, "auto one-hot 8-group agg runs the gpu");
    }

    bm_gpu_olap_free(eng_auto);
}

static void test_hw_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_olap *eng_gpu = NULL, *eng_het = NULL;
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_GPU, &eng_gpu, NULL, 0u) == BM_OK,
          "tsan gpu");
    CHECK(bm_gpu_olap_create((__bridge void *)dev, (__bridge void *)q,
                             BM_OLAP_HETERO, &eng_het, NULL, 0u) == BM_OK,
          "tsan het");
    if (!eng_gpu || !eng_het) return;

    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].eng_gpu = eng_gpu;
        args[i].eng_het = eng_het;
        args[i].tid = i;
        args[i].ok = 0;
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1, "gpu/het tsan worker %d", i);
    }
    bm_gpu_olap_free(eng_gpu);
    bm_gpu_olap_free(eng_het);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) {
                fprintf(stderr, "no Metal queue\n");
                return 1;
            }
            test_hw_filter_and_hetero(dev, q);
            test_hw_group_agg(dev, q);
            test_hw_hash_join(dev, q);
            test_hw_auto_route(dev, q);
            test_hw_filter_agg(dev, q);
            test_hw_encode_canaries_and_chaining(dev, q);
            test_hw_private_matrix(dev, q);
            test_hw_concurrency(dev, q);
            if (g_fails == 0) {
                printf("test_olap hw: all checks passed\n");
            }
            return g_fails == 0 ? 0 : 1;
        }

        test_validation();
        test_cpu_filter();
        test_cpu_group_agg();
        test_cpu_hash_join();
        test_cpu_filter_agg();
        test_cpu_concurrency();
        if (g_fails == 0) {
            printf("test_olap: all checks passed\n");
        }
        return g_fails == 0 ? 0 : 1;
    }
}
