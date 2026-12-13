// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/sdpa.h>

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static float f16_to_f32(uint16_t h)
{
    __fp16 v;
    memcpy(&v, &h, sizeof v);
    return (float)v;
}

static uint16_t f32_to_f16(float f)
{
    __fp16 v = (__fp16)f;
    uint16_t h;
    memcpy(&h, &v, sizeof h);
    return h;
}

static float bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static uint16_t f32_to_bf16(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7fffu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

static double load_elem(bm_sdpa_dtype dtype, const void *ptr, size_t idx)
{
    if (dtype == BM_SDPA_F16) {
        return (double)f16_to_f32(((const uint16_t *)ptr)[idx]);
    }
    if (dtype == BM_SDPA_BF16) {
        return (double)bf16_to_f32(((const uint16_t *)ptr)[idx]);
    }
    return (double)((const float *)ptr)[idx];
}

static void store_elem(bm_sdpa_dtype dtype, void *ptr, size_t idx, float val)
{
    if (dtype == BM_SDPA_F16) {
        ((uint16_t *)ptr)[idx] = f32_to_f16(val);
    } else if (dtype == BM_SDPA_BF16) {
        ((uint16_t *)ptr)[idx] = f32_to_bf16(val);
    } else {
        ((float *)ptr)[idx] = val;
    }
}

static void fill_pattern(bm_sdpa_dtype dtype, void *dst, size_t count,
                         uint32_t seed, float amp, float bias)
{
    uint32_t s = seed != 0u ? seed : 1u;
    for (size_t i = 0; i < count; i++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        float v = (((float)(int32_t)(s & 0x7ffu) - 1024.0f) / 1024.0f) * amp +
                  bias;
        store_elem(dtype, dst, i, v);
    }
}

static void cpu_ref_row(const bm_sdpa_desc *d, const void *q, const void *k,
                        const void *v, uint32_t bi, uint32_t hi, uint32_t qi,
                        double *out_row)
{
    uint32_t kvh = hi / (d->heads_q / d->heads_kv);
    uint32_t max_j = d->seq_kv;
    if (d->causal) {
        int64_t lim = (int64_t)qi + ((int64_t)d->seq_kv - (int64_t)d->seq_q) + 1;
        max_j = lim <= 0 ? 0u
                         : (uint32_t)(lim > (int64_t)d->seq_kv ? d->seq_kv : lim);
    }
    double *scores = malloc((size_t)d->seq_kv * sizeof(double));
    if (scores == NULL) {
        for (uint32_t c = 0; c < d->head_dim; c++) {
            out_row[c] = NAN;
        }
        return;
    }
    double mmax = -INFINITY;
    size_t qoff = (((size_t)bi * d->heads_q + hi) * d->seq_q + qi) * d->head_dim;
    for (uint32_t j = 0; j < max_j; j++) {
        size_t koff =
            (((size_t)bi * d->heads_kv + kvh) * d->seq_kv + j) * d->head_dim;
        double dot = 0.0;
        for (uint32_t c = 0; c < d->head_dim; c++) {
            dot += load_elem(d->dtype, q, qoff + c) *
                   load_elem(d->dtype, k, koff + c);
        }
        double sc = dot * (double)d->scale;
        scores[j] = sc;
        if (sc > mmax) {
            mmax = sc;
        }
    }
    double sum = 0.0;
    for (uint32_t j = 0; j < max_j; j++) {
        scores[j] = exp(scores[j] - mmax);
        sum += scores[j];
    }
    for (uint32_t c = 0; c < d->head_dim; c++) {
        out_row[c] = 0.0;
    }
    for (uint32_t j = 0; j < max_j; j++) {
        double w = sum > 0.0 ? scores[j] / sum : 0.0;
        size_t voff =
            (((size_t)bi * d->heads_kv + kvh) * d->seq_kv + j) * d->head_dim;
        for (uint32_t c = 0; c < d->head_dim; c++) {
            out_row[c] += w * load_elem(d->dtype, v, voff + c);
        }
    }
    free(scores);
}

static void tol_for_dtype(bm_sdpa_dtype dtype, double *atol, double *rtol)
{
    if (dtype == BM_SDPA_F32) {
        *atol = 1e-4;
        *rtol = 1e-4;
    } else if (dtype == BM_SDPA_F16) {
        *atol = 2e-3;
        *rtol = 2e-3;
    } else {
        *atol = 2e-2;
        *rtol = 2e-2;
    }
}

static int verify_vs_cpu(const bm_sdpa_desc *d, const void *q, const void *k,
                         const void *v, const void *o, const char *tag,
                         int full_check)
{
    double atol = 0.0, rtol = 0.0;
    tol_for_dtype(d->dtype, &atol, &rtol);
    double *ref = malloc((size_t)d->head_dim * sizeof(double));
    if (ref == NULL) {
        CHECK(!"malloc ref");
        return 0;
    }
    int ok = 1;
    double worst_err = 0.0;
    double worst_ref = 0.0;

    if (full_check) {
        for (uint32_t bi = 0; bi < d->batch; bi++) {
            for (uint32_t hi = 0; hi < d->heads_q; hi++) {
                for (uint32_t qi = 0; qi < d->seq_q; qi++) {
                    cpu_ref_row(d, q, k, v, bi, hi, qi, ref);
                    size_t ooff =
                        (((size_t)bi * d->heads_q + hi) * d->seq_q + qi) *
                        d->head_dim;
                    for (uint32_t c = 0; c < d->head_dim; c++) {
                        double got = load_elem(d->dtype, o, ooff + c);
                        double err = fabs(got - ref[c]);
                        if (!isfinite(got) || err > atol + rtol * fabs(ref[c])) {
                            if (ok) {
                                fprintf(stderr,
                                        "%s: mismatch at b=%u h=%u q=%u c=%u: "
                                        "got=%.6g ref=%.6g err=%.3e\n",
                                        tag, bi, hi, qi, c, got, ref[c], err);
                            }
                            ok = 0;
                        }
                        if (err > worst_err) {
                            worst_err = err;
                            worst_ref = ref[c];
                        }
                    }
                }
            }
        }
    } else {
        // Sample corners, midpoints, and pseudo-random rows across batches/heads.
        uint32_t q_list[8];
        uint32_t q_cnt = 0;
        q_list[q_cnt++] = 0u;
        if (d->seq_q > 1u) {
            q_list[q_cnt++] = d->seq_q - 1u;
        }
        if (d->seq_q > 2u) {
            q_list[q_cnt++] = d->seq_q / 2u;
        }
        if (d->seq_q > 3u) {
            q_list[q_cnt++] = 1u;
        }
        if (d->seq_q > 32u) {
            q_list[q_cnt++] = 31u;
            q_list[q_cnt++] = 32u;
        }
        if (d->seq_q > 64u) {
            q_list[q_cnt++] = 63u;
            q_list[q_cnt++] = 64u;
        }
        for (uint32_t bi = 0; bi < d->batch; bi++) {
            for (uint32_t hi = 0; hi < d->heads_q; hi++) {
                if (d->heads_q > 4u && hi != 0u && hi != 1u &&
                    hi != d->heads_q / 2u && hi != d->heads_q - 1u) {
                    continue;
                }
                for (uint32_t ri = 0; ri < q_cnt; ri++) {
                    uint32_t qi = q_list[ri];
                    cpu_ref_row(d, q, k, v, bi, hi, qi, ref);
                    size_t ooff =
                        (((size_t)bi * d->heads_q + hi) * d->seq_q + qi) *
                        d->head_dim;
                    for (uint32_t c = 0; c < d->head_dim; c++) {
                        double got = load_elem(d->dtype, o, ooff + c);
                        double err = fabs(got - ref[c]);
                        if (!isfinite(got) || err > atol + rtol * fabs(ref[c])) {
                            if (ok) {
                                fprintf(stderr,
                                        "%s: mismatch at b=%u h=%u q=%u c=%u: "
                                        "got=%.6g ref=%.6g err=%.3e\n",
                                        tag, bi, hi, qi, c, got, ref[c], err);
                            }
                            ok = 0;
                        }
                        if (err > worst_err) {
                            worst_err = err;
                            worst_ref = ref[c];
                        }
                    }
                }
            }
        }
    }
    (void)worst_ref;
    free(ref);
    if (!ok) {
        fprintf(stderr, "%s: FAILED (worst_err=%.3e)\n", tag, worst_err);
        failures++;
    }
    return ok;
}

static void test_plan_and_validation(void)
{
    bm_sdpa_desc base = {
        .batch = 1,
        .heads_q = 8,
        .heads_kv = 2,
        .seq_q = 128,
        .seq_kv = 128,
        .head_dim = 64,
        .scale = 1.0f / 8.0f,
        .causal = 1,
        .dtype = BM_SDPA_F16,
    };
    bm_sdpa_plan plan = {0};

    // NULL and invalid descriptor rejection.
    CHECK(bm_sdpa_plan_make(NULL, &plan) == BM_ERR_ARG);
    CHECK(bm_sdpa_plan_make(&base, NULL) == BM_OK);
    CHECK(bm_sdpa_plan_make(&base, &plan) == BM_OK);

    bm_sdpa_desc bad = base;
    bad.batch = 0;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.heads_q = 0;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.heads_kv = 0;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.heads_q = 6;
    bad.heads_kv = 4;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.heads_q = 2;
    bad.heads_kv = 4;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.seq_q = 0;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.seq_kv = 0;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);

    uint32_t bad_dims[] = {0u, 16u, 32u, 48u, 96u, 256u};
    for (size_t i = 0; i < sizeof bad_dims / sizeof bad_dims[0]; i++) {
        bad = base;
        bad.head_dim = bad_dims[i];
        CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);
    }

    bad = base;
    bad.dtype = (bm_sdpa_dtype)99;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);

    float bad_scales[] = {0.0f, -0.125f, NAN, INFINITY, -INFINITY};
    for (size_t i = 0; i < sizeof bad_scales / sizeof bad_scales[0]; i++) {
        bad = base;
        bad.scale = bad_scales[i];
        CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);
    }

    // Causal requires seq_kv >= seq_q.
    bad = base;
    bad.causal = 1;
    bad.seq_q = 65;
    bad.seq_kv = 64;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);

    // Non-causal permits seq_q > seq_kv.
    bad.causal = 0;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_OK);

    // Signed-int range and multiplication overflow rejection.
    bad = base;
    bad.seq_kv = (uint32_t)INT32_MAX + 1u;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.causal = 0;
    bad.batch = 1000000u;
    bad.heads_q = 1000000u;
    bad.heads_kv = 1000000u;
    bad.seq_q = 1000000u;
    bad.seq_kv = 1000000u;
    CHECK(bm_sdpa_plan_make(&bad, &plan) == BM_ERR_ARG);

    // Prefill plan geometry invariants.
    bm_sdpa_desc pf128 = {1, 32, 32, 2048, 2048, 128, 1.0f / sqrtf(128.0f), 0,
                          BM_SDPA_F16};
    CHECK(bm_sdpa_plan_make(&pf128, &plan) == BM_OK);
    CHECK(plan.mode == BM_SDPA_MODE_PREFILL);
    CHECK(plan.block_q == 64u && plan.block_kv == 32u && plan.simdgroups == 8u);
    CHECK(plan.grid_mode == 0u && plan.scratch_bytes == 0u);
    CHECK(plan.q_bytes == (size_t)32 * 2048 * 128 * 2);
    CHECK(plan.kv_bytes == plan.q_bytes && plan.o_bytes == plan.q_bytes);

    bm_sdpa_desc pf64_ca = {1, 16, 16, 512, 512, 64, 0.125f, 1, BM_SDPA_F16};
    CHECK(bm_sdpa_plan_make(&pf64_ca, &plan) == BM_OK);
    CHECK(plan.mode == BM_SDPA_MODE_PREFILL);
    CHECK(plan.block_q == 32u && plan.simdgroups == 4u && plan.grid_mode == 1u);

    bm_sdpa_desc pf32_128 = {1, 32, 32, 2048, 2048, 128, 0.088388f, 0,
                             BM_SDPA_F32};
    CHECK(bm_sdpa_plan_make(&pf32_128, &plan) == BM_OK);
    CHECK(plan.mode == BM_SDPA_MODE_PREFILL);
    CHECK(plan.block_q == 32u && plan.simdgroups == 8u);
    CHECK(plan.q_bytes == (size_t)32 * 2048 * 128 * 4);

    bm_sdpa_desc pf32_64 = {1, 16, 16, 256, 256, 64, 0.125f, 1, BM_SDPA_F32};
    CHECK(bm_sdpa_plan_make(&pf32_64, &plan) == BM_OK);
    CHECK(plan.mode == BM_SDPA_MODE_PREFILL);
    CHECK(plan.block_q == 32u && plan.simdgroups == 4u);

    // Split-KV decode heuristics invariants.
    bm_sdpa_desc dec4 = {1, 32, 8, 1, 4096, 128, 1.0f / sqrtf(128.0f), 1,
                         BM_SDPA_F16};
    CHECK(bm_sdpa_plan_make(&dec4, &plan) == BM_OK);
    CHECK(plan.mode == BM_SDPA_MODE_DECODE);
    CHECK(plan.gqa_tile == 4u);
    CHECK(plan.splits == 32u);
    CHECK(plan.scratch_bytes > 0u);
    CHECK(plan.q_bytes == (size_t)32 * 1 * 128 * 2);
    CHECK(plan.kv_bytes == (size_t)8 * 4096 * 128 * 2);

    // Decode with seq_kv = 1 uses 1 split.
    bm_sdpa_desc dec1 = {1, 8, 4, 1, 1, 64, 0.125f, 1, BM_SDPA_BF16};
    CHECK(bm_sdpa_plan_make(&dec1, &plan) == BM_OK);
    CHECK(plan.mode == BM_SDPA_MODE_DECODE);
    CHECK(plan.gqa_tile == 2u && plan.splits == 1u);

    // Odd GQA ratio 3:1 falls back to gqa_tile == 1.
    bm_sdpa_desc dec3 = {1, 6, 2, 1, 1024, 128, 0.088388f, 0, BM_SDPA_F16};
    CHECK(bm_sdpa_plan_make(&dec3, &plan) == BM_OK);
    CHECK(plan.mode == BM_SDPA_MODE_DECODE && plan.gqa_tile == 1u);

    // Small multi-query decode selects split-KV mode.
    bm_sdpa_desc dec_mq = {1, 32, 8, 4, 1024, 128, 0.088388f, 1, BM_SDPA_F16};
    CHECK(bm_sdpa_plan_make(&dec_mq, &plan) == BM_OK);
    CHECK(plan.mode == BM_SDPA_MODE_DECODE && plan.splits >= 1u);

    // Strided KV-cache planning and validation.
    bm_sdpa_plan p_contig = {0}, p_zero = {0}, p_same = {0}, p_strided = {0};
    CHECK(bm_sdpa_plan_make(&dec4, &p_contig) == BM_OK);
    CHECK(bm_sdpa_plan_make_strided(&dec4, 0u, &p_zero) == BM_OK);
    CHECK(bm_sdpa_plan_make_strided(&dec4, dec4.seq_kv, &p_same) == BM_OK);
    CHECK(memcmp(&p_contig, &p_zero, sizeof p_contig) == 0);
    CHECK(memcmp(&p_contig, &p_same, sizeof p_contig) == 0);
    CHECK(bm_sdpa_plan_make_strided(&dec4, 8192u, &p_strided) == BM_OK);
    CHECK(bm_sdpa_plan_make_strided(&dec4, 8192u, NULL) == BM_OK);
    CHECK(p_strided.mode == p_contig.mode);
    CHECK(p_strided.splits == p_contig.splits);
    CHECK(p_strided.q_bytes == p_contig.q_bytes);
    CHECK(p_strided.o_bytes == p_contig.o_bytes);
    CHECK(p_strided.scratch_bytes == p_contig.scratch_bytes);
    CHECK(p_strided.kv_bytes == (size_t)8 * 8192 * 128 * 2);

    // Invalid kv_stride values: 0 < kv_stride < seq_kv, > INT32_MAX, overflow.
    CHECK(bm_sdpa_plan_make_strided(NULL, 8192u, &p_strided) == BM_ERR_ARG);
    CHECK(bm_sdpa_plan_make_strided(&dec4, 1u, &p_strided) == BM_ERR_ARG);
    CHECK(bm_sdpa_plan_make_strided(&dec4, dec4.seq_kv - 1u, &p_strided) ==
          BM_ERR_ARG);
    CHECK(bm_sdpa_plan_make_strided(&dec4, (uint32_t)INT32_MAX + 1u,
                                    &p_strided) == BM_ERR_ARG);
    bm_sdpa_desc ovf_s = base;
    ovf_s.batch = 1000000u;
    ovf_s.heads_q = 1000000u;
    ovf_s.heads_kv = 1000000u;
    ovf_s.seq_q = 1u;
    ovf_s.seq_kv = 1u;
    CHECK(bm_sdpa_plan_make_strided(&ovf_s, (uint32_t)INT32_MAX, &p_strided) ==
          BM_ERR_ARG);

    // Engine NULL pointer safety.
    CHECK(bm_sdpa_create(NULL, NULL, NULL) == BM_ERR_ARG);
    bm_sdpa_free(NULL);
    CHECK(bm_sdpa_prepare(NULL, &base) == BM_ERR_ARG);
    CHECK(bm_sdpa_encode(NULL, NULL, &base, NULL, NULL, NULL, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_sdpa_encode_strided(NULL, NULL, &base, 256u, NULL, NULL, NULL,
                                 NULL) == BM_ERR_ARG);
    CHECK(bm_sdpa_run(NULL, &base, NULL, NULL, NULL, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_sdpa_run_strided(NULL, &base, 256u, NULL, NULL, NULL, NULL,
                              NULL) == BM_ERR_ARG);
}

static void test_paged_plan_and_quant(void)
{
    bm_sdpa_paged_desc base = {
        .batch = 2,
        .heads_q = 32,
        .heads_kv = 8,
        .seq_q = 1,
        .max_seq_kv = 513,
        .head_dim = 128,
        .block_size = 16,
        .num_blocks = 80,
        .max_blocks_per_seq = 33,
        .group_size = 0,
        .scale = 1.0f / sqrtf(128.0f),
        .causal = 1,
        .dtype = BM_SDPA_F16,
        .kv_format = BM_SDPA_KV_NATIVE,
        .has_zeros = 0,
    };
    bm_sdpa_paged_plan plan = {0};

    // NULL and valid cases.
    CHECK(bm_sdpa_paged_plan_make(NULL, &plan) == BM_ERR_ARG);
    CHECK(bm_sdpa_paged_plan_make(&base, NULL) == BM_OK);
    CHECK(bm_sdpa_paged_plan_make(&base, &plan) == BM_OK);
    CHECK(plan.gqa_tile == 4u && plan.q_pack == 1u && plan.splits >= 1u);
    CHECK(plan.num_groups == 0u && plan.k_scale_bytes == 0u &&
          plan.k_zero_bytes == 0u);
    CHECK(plan.q_bytes == (size_t)2 * 32 * 1 * 128 * 2);
    CHECK(plan.o_bytes == plan.q_bytes);
    CHECK(plan.k_cache_bytes == (size_t)80 * 8 * 16 * 128 * 2);
    CHECK(plan.v_cache_bytes == plan.k_cache_bytes);
    CHECK(plan.block_table_bytes == (size_t)2 * 33 * 4);
    CHECK(plan.seq_lens_bytes == (size_t)2 * 4);
    CHECK(plan.scratch_bytes > 0u);

    // Invalid dimension / parameter rejection.
    bm_sdpa_paged_desc bad = base;
    bad.batch = 0;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.heads_q = 0;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.heads_kv = 0;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.heads_q = 10;
    bad.heads_kv = 4;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.seq_q = 0;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.seq_q = 17;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.seq_q = 16;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_OK);

    bad = base;
    bad.max_seq_kv = 0;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);

    bad = base;
    bad.num_blocks = 0;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);

    uint32_t bad_bs[] = {0u, 1u, 8u, 24u, 64u};
    for (size_t i = 0; i < sizeof bad_bs / sizeof bad_bs[0]; i++) {
        bad = base;
        bad.block_size = bad_bs[i];
        CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    }

    uint32_t bad_d[] = {0u, 32u, 96u, 256u};
    for (size_t i = 0; i < sizeof bad_d / sizeof bad_d[0]; i++) {
        bad = base;
        bad.head_dim = bad_d[i];
        CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    }

    // max_blocks_per_seq must be >= ceil(max_seq_kv / block_size).
    bad = base;
    bad.max_seq_kv = 513;
    bad.block_size = 16;
    bad.max_blocks_per_seq = 32; // need 33
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    bad.max_blocks_per_seq = 33;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_OK);

    // NATIVE rejects non-zero group_size or has_zeros.
    bad = base;
    bad.group_size = 64;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    bad = base;
    bad.has_zeros = 1;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);

    // Invalid dtype / kv_format / scale.
    bad = base;
    bad.dtype = (bm_sdpa_dtype)99;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    bad = base;
    bad.kv_format = (bm_sdpa_kv_format)99;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    float bad_scales[] = {0.0f, -0.5f, NAN, INFINITY, -INFINITY};
    for (size_t i = 0; i < sizeof bad_scales / sizeof bad_scales[0]; i++) {
        bad = base;
        bad.scale = bad_scales[i];
        CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    }

    // Quantized I8 / Q4 validation and byte-length invariants.
    bm_sdpa_paged_desc qdesc = base;
    qdesc.kv_format = BM_SDPA_KV_I8;
    qdesc.group_size = 64;
    qdesc.has_zeros = 0;
    CHECK(bm_sdpa_paged_plan_make(&qdesc, &plan) == BM_OK);
    CHECK(plan.num_groups == 2u);
    CHECK(plan.k_cache_bytes == (size_t)80 * 8 * 16 * 128);
    CHECK(plan.k_scale_bytes == (size_t)80 * 8 * 16 * 2 * 2);
    CHECK(plan.k_zero_bytes == 0u);

    qdesc.has_zeros = 1;
    CHECK(bm_sdpa_paged_plan_make(&qdesc, &plan) == BM_OK);
    CHECK(plan.k_zero_bytes == (size_t)80 * 8 * 16 * 2);

    qdesc.kv_format = BM_SDPA_KV_Q4;
    qdesc.has_zeros = 0;
    CHECK(bm_sdpa_paged_plan_make(&qdesc, &plan) == BM_OK);
    CHECK(plan.k_cache_bytes == (size_t)80 * 8 * 16 * 64);
    CHECK(plan.k_scale_bytes == (size_t)80 * 8 * 16 * 2 * 2);
    CHECK(plan.k_zero_bytes == 0u);

    qdesc.has_zeros = 1;
    CHECK(bm_sdpa_paged_plan_make(&qdesc, &plan) == BM_OK);
    CHECK(plan.k_zero_bytes == ((size_t)80 * 8 * 16 * 2 + 1u) / 2u);

    // Quantized rejects FP32 and bad group_size values.
    bad = qdesc;
    bad.dtype = BM_SDPA_F32;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    bad = qdesc;
    bad.dtype = BM_SDPA_BF16;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_OK);
    uint32_t bad_gs[] = {0u, 16u, 48u, 256u};
    for (size_t i = 0; i < sizeof bad_gs / sizeof bad_gs[0]; i++) {
        bad = qdesc;
        bad.group_size = bad_gs[i];
        CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    }
    bad = qdesc;
    bad.head_dim = 64;
    bad.group_size = 128;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    bad.group_size = 64;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_OK);

    // 128K context plan sanity & INT32_MAX / 64-bit overflow rejection.
    bm_sdpa_paged_desc d128k = base;
    d128k.batch = 1;
    d128k.max_seq_kv = 131072;
    d128k.num_blocks = 8192;
    d128k.max_blocks_per_seq = 8192;
    d128k.kv_format = BM_SDPA_KV_Q4;
    d128k.group_size = 64;
    d128k.has_zeros = 1;
    CHECK(bm_sdpa_paged_plan_make(&d128k, &plan) == BM_OK);
    CHECK(plan.simdgroups == 4u && plan.splits == 64u);
    CHECK(plan.k_cache_bytes == (size_t)8192 * 8 * 16 * 64);

    bad = base;
    bad.max_seq_kv = (uint32_t)INT32_MAX + 1u;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    bad = base;
    bad.num_blocks = (uint32_t)INT32_MAX + 1u;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);
    bad = base;
    bad.batch = 1000000000u;
    bad.heads_q = 1000000000u;
    bad.heads_kv = 1000000000u;
    bad.seq_q = 16u;
    CHECK(bm_sdpa_paged_plan_make(&bad, &plan) == BM_ERR_ARG);

    // Engine NULL pointer safety for paged API.
    bm_sdpa_paged_buffers empty_bufs = {0};
    CHECK(bm_sdpa_paged_prepare(NULL, &base) == BM_ERR_ARG);
    CHECK(bm_sdpa_paged_encode(NULL, NULL, &base, &empty_bufs) == BM_ERR_ARG);
    CHECK(bm_sdpa_paged_run(NULL, &base, &empty_bufs, NULL) == BM_ERR_ARG);

    // Host quantize/dequantize validation and bit-exact pack-unpack checks.
    const uint32_t nb = 2u, hkv = 2u, bs = 16u;
    const uint32_t dims_q[2] = {64u, 128u};
    for (int di = 0; di < 2; di++) {
        uint32_t D = dims_q[di];
        uint32_t gs_list[3] = {32u, 64u, D};
        int gs_cnt = (D == 128u) ? 3 : 2;
        size_t tokens = (size_t)nb * hkv * bs;
        size_t elems = tokens * D;
        uint16_t *src = malloc(elems * sizeof(uint16_t));
        uint16_t *rec = malloc(elems * sizeof(uint16_t));
        CHECK(src != NULL && rec != NULL);
        fill_pattern(BM_SDPA_F16, src, elems, 0x55aa11u + D, 2.0f, 0.25f);
        // Inject edge-case groups into token 0..3: all-zero, const +1.5,
        // const -0.75, tiny subnormal 1e-6.
        for (uint32_t c = 0; c < D; c++) {
            src[0 * D + c] = f32_to_f16(0.0f);
            src[1 * D + c] = f32_to_f16(1.5f);
            src[2 * D + c] = f32_to_f16(-0.75f);
            src[3 * D + c] = f32_to_f16(1e-6f);
        }
        for (int gi = 0; gi < gs_cnt; gi++) {
            uint32_t gs = gs_list[gi];
            uint32_t ng = D / gs;
            size_t tot_g = tokens * ng;
            uint8_t *q8 = malloc(elems);
            uint8_t *q4 = malloc(elems / 2u);
            uint16_t *sc = malloc(tot_g * sizeof(uint16_t));
            uint8_t *z8 = malloc(tot_g);
            uint8_t *z4 = malloc((tot_g + 1u) / 2u);
            CHECK(q8 && q4 && sc && z8 && z4);

            for (int hz = 0; hz <= 1; hz++) {
                // I8 pack + unpack.
                CHECK(bm_sdpa_quantize_kv_i8(nb, hkv, bs, D, gs, hz, src, q8,
                                             sc, hz ? z8 : NULL) == BM_OK);
                CHECK(bm_sdpa_dequantize_kv_i8(nb, hkv, bs, D, gs, hz, q8, sc,
                                               hz ? z8 : NULL, rec) == BM_OK);
                double worst = 0.0;
                for (size_t i = 0; i < elems; i++) {
                    double err =
                        fabs((double)f16_to_f32(rec[i]) -
                             (double)f16_to_f32(src[i]));
                    if (err > worst) {
                        worst = err;
                    }
                }
                CHECK(worst <= 0.03);
                // Verify exact formula match on every element.
                for (size_t t = 0; t < tokens; t++) {
                    for (uint32_t g = 0; g < ng; g++) {
                        size_t gidx = t * ng + g;
                        __fp16 s16;
                        memcpy(&s16, &sc[gidx], sizeof s16);
                        int zv = hz ? (int)z8[gidx] : 0;
                        for (uint32_t i = 0; i < gs; i++) {
                            size_t idx = t * D + g * gs + i;
                            int qv = hz ? (int)q8[idx] : (int)(int8_t)q8[idx];
                            __fp16 want = s16 * (__fp16)(qv - zv);
                            uint16_t wb = 0;
                            memcpy(&wb, &want, sizeof wb);
                            CHECK(rec[idx] == wb);
                        }
                    }
                }

                // Q4 pack + unpack (use non-negative source for hz==0).
                uint16_t *src_q4 = src;
                uint16_t *nonneg = NULL;
                if (hz == 0) {
                    nonneg = malloc(elems * sizeof(uint16_t));
                    for (size_t i = 0; i < elems; i++) {
                        float v = fabsf(f16_to_f32(src[i]));
                        nonneg[i] = f32_to_f16(v);
                    }
                    src_q4 = nonneg;
                }
                CHECK(bm_sdpa_quantize_kv_q4(nb, hkv, bs, D, gs, hz, src_q4, q4,
                                             sc, hz ? z4 : NULL) == BM_OK);
                CHECK(bm_sdpa_dequantize_kv_q4(nb, hkv, bs, D, gs, hz, q4, sc,
                                               hz ? z4 : NULL, rec) == BM_OK);
                double worst4 = 0.0;
                for (size_t i = 0; i < elems; i++) {
                    double err =
                        fabs((double)f16_to_f32(rec[i]) -
                             (double)f16_to_f32(src_q4[i]));
                    if (err > worst4) {
                        worst4 = err;
                    }
                }
                CHECK(worst4 <= 0.35);
                for (size_t t = 0; t < tokens; t++) {
                    for (uint32_t g = 0; g < ng; g++) {
                        size_t gidx = t * ng + g;
                        __fp16 s16;
                        memcpy(&s16, &sc[gidx], sizeof s16);
                        int zv = 0;
                        if (hz) {
                            uint8_t zb = z4[gidx >> 1];
                            zv = (gidx & 1u) ? ((zb >> 4) & 0xFu) : (zb & 0xFu);
                        }
                        for (uint32_t i = 0; i < gs; i++) {
                            size_t idx = t * D + g * gs + i;
                            uint8_t qb = q4[idx >> 1];
                            int qv =
                                (idx & 1u) ? ((qb >> 4) & 0xFu) : (qb & 0xFu);
                            __fp16 want = s16 * (__fp16)(qv - zv);
                            uint16_t wb = 0;
                            memcpy(&wb, &want, sizeof wb);
                            CHECK(rec[idx] == wb);
                        }
                    }
                }
                free(nonneg);
            }
            // Reject NULL / NaN / invalid dims in quantize helpers.
            uint16_t saved = src[0];
            src[0] = 0x7e00u; // FP16 NaN
            CHECK(bm_sdpa_quantize_kv_i8(nb, hkv, bs, D, gs, 0, src, q8, sc,
                                         NULL) == BM_ERR_ARG);
            CHECK(bm_sdpa_quantize_kv_i8(nb, hkv, bs, D, gs, 1, src, q8, sc,
                                         z8) == BM_ERR_ARG);
            CHECK(bm_sdpa_quantize_kv_q4(nb, hkv, bs, D, gs, 1, src, q4, sc,
                                         z4) == BM_ERR_ARG);
            src[0] = saved;
            CHECK(bm_sdpa_quantize_kv_i8(nb, hkv, bs, D, gs, 1, src, q8, sc,
                                         NULL) == BM_ERR_ARG);
            CHECK(bm_sdpa_quantize_kv_q4(nb, hkv, bs, D, gs, 1, src, q4, sc,
                                         NULL) == BM_ERR_ARG);
            CHECK(bm_sdpa_quantize_kv_i8(0, hkv, bs, D, gs, 0, src, q8, sc,
                                         NULL) == BM_ERR_ARG);
            CHECK(bm_sdpa_dequantize_kv_q4(nb, hkv, 8u, D, gs, 0, q4, sc, NULL,
                                           rec) == BM_ERR_ARG);

            free(q8);
            free(q4);
            free(sc);
            free(z8);
            free(z4);
        }
        free(src);
        free(rec);
    }
}

static void run_case_hw(bm_sdpa_engine *eng, id<MTLDevice> dev,
                        const bm_sdpa_desc *d, float amp, float bias,
                        int stress_large_logits, int full_check,
                        const char *tag)
{
    @autoreleasepool {
        bm_sdpa_plan plan;
        CHECK(bm_sdpa_plan_make(d, &plan) == BM_OK);
        if (bm_sdpa_plan_make(d, &plan) != BM_OK) {
            return;
        }
        id<MTLBuffer> bq =
            [dev newBufferWithLength:plan.q_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk =
            [dev newBufferWithLength:plan.kv_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv =
            [dev newBufferWithLength:plan.kv_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo =
            [dev newBufferWithLength:plan.o_bytes
                             options:MTLResourceStorageModeShared];
        CHECK(bq != nil && bk != nil && bv != nil && bo != nil);
        if (bq == nil || bk == nil || bv == nil || bo == nil) {
            return;
        }
        size_t q_elems = (size_t)d->batch * d->heads_q * d->seq_q * d->head_dim;
        size_t kv_elems =
            (size_t)d->batch * d->heads_kv * d->seq_kv * d->head_dim;

        if (stress_large_logits) {
            // Craft Q and K so early KV blocks have negative logits (~ -30)
            // and later KV blocks have large positive logits (~ +40), forcing
            // repeated online softmax max-rescaling of O_acc.
            fill_pattern(d->dtype, bq.contents, q_elems, 0x1234u, 0.2f, 1.0f);
            fill_pattern(d->dtype, bv.contents, kv_elems, 0x5678u, 1.0f, 0.0f);
            for (uint32_t bi = 0; bi < d->batch; bi++) {
                for (uint32_t hi = 0; hi < d->heads_kv; hi++) {
                    for (uint32_t j = 0; j < d->seq_kv; j++) {
                        float kv_val = -2.5f + 7.5f * ((float)j /
                                                       (float)(d->seq_kv > 1
                                                                   ? d->seq_kv - 1
                                                                   : 1));
                        size_t base =
                            (((size_t)bi * d->heads_kv + hi) * d->seq_kv + j) *
                            d->head_dim;
                        for (uint32_t c = 0; c < d->head_dim; c++) {
                            float jitter =
                                (((j * 17u + c * 31u) & 7u) - 3.5f) * 0.05f;
                            store_elem(d->dtype, bk.contents, base + c,
                                       kv_val + jitter);
                        }
                    }
                }
            }
        } else {
            fill_pattern(d->dtype, bq.contents, q_elems, 0x9e3779b9u, amp, bias);
            fill_pattern(d->dtype, bk.contents, kv_elems, 0x2545f491u, amp,
                         bias);
            fill_pattern(d->dtype, bv.contents, kv_elems, 0x7f4a7c15u, amp,
                         bias);
        }
        memset(bo.contents, 0xcd, plan.o_bytes);

        CHECK(bm_sdpa_prepare(eng, d) == BM_OK);
        double gpu_ns = -1.0;
        bm_status st = bm_sdpa_run(eng, d, (__bridge void *)bq,
                                   (__bridge void *)bk, (__bridge void *)bv,
                                   (__bridge void *)bo, &gpu_ns);
        CHECK(st == BM_OK);
        CHECK(gpu_ns > 0.0);
        if (st == BM_OK) {
            verify_vs_cpu(d, bq.contents, bk.contents, bv.contents, bo.contents,
                          tag, full_check);
        }
    }
}

static void poison_nan(bm_sdpa_dtype dtype, void *dst, size_t count)
{
    if (dtype == BM_SDPA_F32) {
        uint32_t *p = (uint32_t *)dst;
        for (size_t i = 0; i < count; i++) {
            p[i] = 0x7fc00000u;
        }
    } else if (dtype == BM_SDPA_F16) {
        uint16_t *p = (uint16_t *)dst;
        for (size_t i = 0; i < count; i++) {
            p[i] = 0x7e00u;
        }
    } else {
        uint16_t *p = (uint16_t *)dst;
        for (size_t i = 0; i < count; i++) {
            p[i] = 0x7fc0u;
        }
    }
}

static void run_case_strided_hw(bm_sdpa_engine *eng, id<MTLDevice> dev,
                                const bm_sdpa_desc *d, uint32_t kv_stride,
                                int full_check, const char *tag)
{
    @autoreleasepool {
        bm_sdpa_plan plan_c = {0}, plan_s = {0};
        CHECK(bm_sdpa_plan_make(d, &plan_c) == BM_OK);
        CHECK(bm_sdpa_plan_make_strided(d, kv_stride, &plan_s) == BM_OK);
        if (bm_sdpa_plan_make_strided(d, kv_stride, &plan_s) != BM_OK) {
            return;
        }
        uint32_t eff_stride = (kv_stride != 0u) ? kv_stride : d->seq_kv;
        size_t elem_size = (d->dtype == BM_SDPA_F32) ? 4u : 2u;
        size_t q_elems = (size_t)d->batch * d->heads_q * d->seq_q * d->head_dim;
        size_t kv_elems_c =
            (size_t)d->batch * d->heads_kv * d->seq_kv * d->head_dim;
        size_t kv_elems_s =
            (size_t)d->batch * d->heads_kv * eff_stride * d->head_dim;

        id<MTLBuffer> bq =
            [dev newBufferWithLength:plan_s.q_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk_s =
            [dev newBufferWithLength:plan_s.kv_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv_s =
            [dev newBufferWithLength:plan_s.kv_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo =
            [dev newBufferWithLength:plan_s.o_bytes
                             options:MTLResourceStorageModeShared];
        void *k_contig = malloc(plan_c.kv_bytes);
        void *v_contig = malloc(plan_c.kv_bytes);
        CHECK(bq != nil && bk_s != nil && bv_s != nil && bo != nil &&
              k_contig != NULL && v_contig != NULL);
        if (!bq || !bk_s || !bv_s || !bo || !k_contig || !v_contig) {
            free(k_contig);
            free(v_contig);
            return;
        }

        fill_pattern(d->dtype, bq.contents, q_elems, 0x9e3779b9u ^ eff_stride,
                     1.0f, 0.0f);
        fill_pattern(d->dtype, k_contig, kv_elems_c, 0x2545f491u ^ eff_stride,
                     1.0f, 0.0f);
        fill_pattern(d->dtype, v_contig, kv_elems_c, 0x7f4a7c15u ^ eff_stride,
                     1.0f, 0.0f);

        // Poison the entire strided K/V buffers with NaN, then scatter only
        // active [0, seq_kv) positions per (batch, head_kv). Any out-of-range
        // read into [seq_kv, kv_stride) immediately taints O with NaN.
        poison_nan(d->dtype, bk_s.contents, kv_elems_s);
        poison_nan(d->dtype, bv_s.contents, kv_elems_s);
        size_t row_bytes = (size_t)d->seq_kv * d->head_dim * elem_size;
        for (uint32_t bi = 0; bi < d->batch; bi++) {
            for (uint32_t hi = 0; hi < d->heads_kv; hi++) {
                size_t head_idx = (size_t)bi * d->heads_kv + hi;
                size_t src_off = head_idx * row_bytes;
                size_t dst_off =
                    head_idx * (size_t)eff_stride * d->head_dim * elem_size;
                memcpy((uint8_t *)bk_s.contents + dst_off,
                       (const uint8_t *)k_contig + src_off, row_bytes);
                memcpy((uint8_t *)bv_s.contents + dst_off,
                       (const uint8_t *)v_contig + src_off, row_bytes);
            }
        }
        memset(bo.contents, 0xcd, plan_s.o_bytes);

        CHECK(bm_sdpa_prepare(eng, d) == BM_OK);
        double gpu_ns = -1.0;
        bm_status st = bm_sdpa_run_strided(eng, d, kv_stride,
                                           (__bridge void *)bq,
                                           (__bridge void *)bk_s,
                                           (__bridge void *)bv_s,
                                           (__bridge void *)bo, &gpu_ns);
        CHECK(st == BM_OK);
        CHECK(gpu_ns > 0.0);
        if (st == BM_OK) {
            verify_vs_cpu(d, bq.contents, k_contig, v_contig, bo.contents, tag,
                          full_check);
        }
        free(k_contig);
        free(v_contig);
    }
}

static void check_mpsgraph_parity(bm_sdpa_engine *eng, id<MTLDevice> dev,
                                  id<MTLCommandQueue> queue,
                                  const bm_sdpa_desc *d, const char *tag)
{
    @autoreleasepool {
        bm_sdpa_plan plan;
        CHECK(bm_sdpa_plan_make(d, &plan) == BM_OK);
        id<MTLBuffer> bq =
            [dev newBufferWithLength:plan.q_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk =
            [dev newBufferWithLength:plan.kv_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv =
            [dev newBufferWithLength:plan.kv_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo_ours =
            [dev newBufferWithLength:plan.o_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo_apple =
            [dev newBufferWithLength:plan.o_bytes
                             options:MTLResourceStorageModeShared];
        CHECK(bq != nil && bk != nil && bv != nil && bo_ours != nil &&
              bo_apple != nil);

        size_t q_elems = (size_t)d->batch * d->heads_q * d->seq_q * d->head_dim;
        size_t kv_elems =
            (size_t)d->batch * d->heads_kv * d->seq_kv * d->head_dim;
        fill_pattern(d->dtype, bq.contents, q_elems, 0x1111u, 1.0f, 0.0f);
        fill_pattern(d->dtype, bk.contents, kv_elems, 0x2222u, 1.0f, 0.0f);
        fill_pattern(d->dtype, bv.contents, kv_elems, 0x3333u, 1.0f, 0.0f);

        CHECK(bm_sdpa_run(eng, d, (__bridge void *)bq, (__bridge void *)bk,
                          (__bridge void *)bv, (__bridge void *)bo_ours,
                          NULL) == BM_OK);

        MPSDataType mdt = (d->dtype == BM_SDPA_F16)
                              ? MPSDataTypeFloat16
                              : ((d->dtype == BM_SDPA_BF16)
                                     ? MPSDataTypeBFloat16
                                     : MPSDataTypeFloat32);
        MPSGraph *graph = [MPSGraph new];
        NSArray<NSNumber *> *q_shape =
            @[ @(d->batch), @(d->heads_q), @(d->seq_q), @(d->head_dim) ];
        NSArray<NSNumber *> *kv_shape =
            @[ @(d->batch), @(d->heads_kv), @(d->seq_kv), @(d->head_dim) ];
        MPSGraphTensor *tq =
            [graph placeholderWithShape:q_shape dataType:mdt name:@"q"];
        MPSGraphTensor *tk =
            [graph placeholderWithShape:kv_shape dataType:mdt name:@"k"];
        MPSGraphTensor *tv =
            [graph placeholderWithShape:kv_shape dataType:mdt name:@"v"];
        MPSGraphTensor *tmask = nil;
        id<MTLBuffer> bmask = nil;
        MPSGraphTensor *tout = nil;

        if (d->causal && d->seq_q > 1u) {
            if (@available(macOS 27.0, *)) {
                MPSGraphSDPADescriptor *sd =
                    [MPSGraphSDPADescriptor new];
                sd.scale = d->scale;
                sd.isCausal = YES;
                tout = [graph scaledDotProductAttentionWithQueryTensor:tq
                                                             keyTensor:tk
                                                           valueTensor:tv
                                                            descriptor:sd
                                                                  name:@"sdpa"];
            } else {
                NSArray<NSNumber *> *m_shape =
                    @[ @1, @1, @(d->seq_q), @(d->seq_kv) ];
                tmask = [graph placeholderWithShape:m_shape
                                           dataType:mdt
                                               name:@"mask"];
                size_t me = (size_t)d->seq_q * d->seq_kv;
                size_t es = (d->dtype == BM_SDPA_F32) ? 4u : 2u;
                bmask = [dev newBufferWithLength:me * es
                                         options:MTLResourceStorageModeShared];
                int shift = (int)d->seq_kv - (int)d->seq_q;
                for (uint32_t i = 0; i < d->seq_q; i++) {
                    for (uint32_t j = 0; j < d->seq_kv; j++) {
                        float mv = ((int)j <= (int)i + shift) ? 0.0f : -65504.0f;
                        store_elem(d->dtype, bmask.contents,
                                   (size_t)i * d->seq_kv + j, mv);
                    }
                }
                tout = [graph scaledDotProductAttentionWithQueryTensor:tq
                                                             keyTensor:tk
                                                           valueTensor:tv
                                                            maskTensor:tmask
                                                                 scale:d->scale
                                                                  name:@"sdpa"];
            }
        } else {
            tout = [graph scaledDotProductAttentionWithQueryTensor:tq
                                                         keyTensor:tk
                                                       valueTensor:tv
                                                        maskTensor:nil
                                                             scale:d->scale
                                                              name:@"sdpa"];
        }

        MPSGraphTensorData *dq =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bq
                                                    shape:q_shape
                                                 dataType:mdt];
        MPSGraphTensorData *dk =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bk
                                                    shape:kv_shape
                                                 dataType:mdt];
        MPSGraphTensorData *dv =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bv
                                                    shape:kv_shape
                                                 dataType:mdt];
        MPSGraphTensorData *dout =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bo_apple
                                                    shape:q_shape
                                                 dataType:mdt];
        NSMutableDictionary *feeds =
            [NSMutableDictionary dictionaryWithDictionary:@{
                tq : dq,
                tk : dk,
                tv : dv
            }];
        if (tmask != nil && bmask != nil) {
            MPSGraphTensorData *dm = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:bmask
                            shape:@[ @1, @1, @(d->seq_q), @(d->seq_kv) ]
                         dataType:mdt];
            feeds[tmask] = dm;
        }
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:queue];
        [graph encodeToCommandBuffer:mcb
                               feeds:feeds
                    targetOperations:nil
                   resultsDictionary:@{tout : dout}
                 executionDescriptor:nil];
        [mcb commit];
        [mcb waitUntilCompleted];
        CHECK(mcb.status == MTLCommandBufferStatusCompleted);

        // Verify both sides against exact double-precision CPU reference and
        // against each other.
        int full = (q_elems <= 65536u);
        verify_vs_cpu(d, bq.contents, bk.contents, bv.contents,
                      bo_ours.contents, tag, full);
        verify_vs_cpu(d, bq.contents, bk.contents, bv.contents,
                      bo_apple.contents, tag, full);

        double max_diff = 0.0;
        for (size_t i = 0; i < q_elems; i++) {
            double a = load_elem(d->dtype, bo_ours.contents, i);
            double b = load_elem(d->dtype, bo_apple.contents, i);
            double diff = fabs(a - b);
            if (!isfinite(a) || !isfinite(b) || diff > max_diff) {
                max_diff = diff;
            }
        }
        double atol = 0.0, rtol = 0.0;
        tol_for_dtype(d->dtype, &atol, &rtol);
        if (!(max_diff <= atol * 2.0)) {
            fprintf(stderr, "%s: ours vs MPSGraph max_diff=%.3e > %.3e\n", tag,
                    max_diff, atol * 2.0);
            failures++;
        }
    }
}

static void cpu_ref_paged_row(const bm_sdpa_paged_desc *d,
                              bm_sdpa_dtype kv_ref_dtype, const void *q,
                              const void *k_ref, const void *v_ref,
                              const uint32_t *block_tables,
                              const uint32_t *seq_lens, uint32_t bi,
                              uint32_t hi, uint32_t qi, double *out_row)
{
    uint32_t kvh = hi / (d->heads_q / d->heads_kv);
    uint32_t sl = seq_lens[bi];
    if (sl > d->max_seq_kv) {
        sl = d->max_seq_kv;
    }
    uint32_t max_k = sl;
    if (d->causal) {
        int64_t lim = (int64_t)qi + (int64_t)sl - (int64_t)d->seq_q + 1;
        max_k = (lim <= 0) ? 0u
                           : (uint32_t)(lim > (int64_t)sl ? sl : lim);
    }
    for (uint32_t c = 0; c < d->head_dim; c++) {
        out_row[c] = 0.0;
    }
    if (max_k == 0u) {
        return;
    }
    double *scores = malloc((size_t)max_k * sizeof(double));
    uint8_t *valid = calloc((size_t)max_k, 1u);
    if (scores == NULL || valid == NULL) {
        free(scores);
        free(valid);
        for (uint32_t c = 0; c < d->head_dim; c++) {
            out_row[c] = NAN;
        }
        return;
    }
    const uint32_t *bt_row = block_tables + (size_t)bi * d->max_blocks_per_seq;
    size_t qoff =
        (((size_t)bi * d->heads_q + hi) * d->seq_q + qi) * d->head_dim;
    size_t blk_elems = (size_t)d->heads_kv * d->block_size * d->head_dim;
    size_t h_off = (size_t)kvh * d->block_size * d->head_dim;

    double mmax = -INFINITY;
    for (uint32_t k = 0; k < max_k; k++) {
        uint32_t lb = k / d->block_size;
        uint32_t t = k - lb * d->block_size;
        uint32_t pb = bt_row[lb];
        if (pb >= d->num_blocks) {
            continue;
        }
        valid[k] = 1u;
        size_t koff = (size_t)pb * blk_elems + h_off + (size_t)t * d->head_dim;
        double dot = 0.0;
        for (uint32_t c = 0; c < d->head_dim; c++) {
            dot += load_elem(d->dtype, q, qoff + c) *
                   load_elem(kv_ref_dtype, k_ref, koff + c);
        }
        double sc = dot * (double)d->scale;
        scores[k] = sc;
        if (sc > mmax) {
            mmax = sc;
        }
    }
    double sum = 0.0;
    for (uint32_t k = 0; k < max_k; k++) {
        if (!valid[k]) {
            continue;
        }
        scores[k] = exp(scores[k] - mmax);
        sum += scores[k];
    }
    for (uint32_t k = 0; k < max_k; k++) {
        if (!valid[k]) {
            continue;
        }
        double w = (sum > 0.0) ? (scores[k] / sum) : 0.0;
        uint32_t lb = k / d->block_size;
        uint32_t t = k - lb * d->block_size;
        uint32_t pb = bt_row[lb];
        size_t voff = (size_t)pb * blk_elems + h_off + (size_t)t * d->head_dim;
        for (uint32_t c = 0; c < d->head_dim; c++) {
            out_row[c] += w * load_elem(kv_ref_dtype, v_ref, voff + c);
        }
    }
    free(scores);
    free(valid);
}

static int verify_paged_vs_cpu(const bm_sdpa_paged_desc *d,
                               bm_sdpa_dtype kv_ref_dtype, const void *q,
                               const void *k_ref, const void *v_ref,
                               const uint32_t *block_tables,
                               const uint32_t *seq_lens, const void *o,
                               const char *tag)
{
    double atol = 0.0, rtol = 0.0;
    tol_for_dtype(d->dtype, &atol, &rtol);
    double *ref = malloc((size_t)d->head_dim * sizeof(double));
    if (ref == NULL) {
        return 0;
    }
    int ok = 1;
    double worst = 0.0;
    for (uint32_t bi = 0; bi < d->batch; bi++) {
        for (uint32_t hi = 0; hi < d->heads_q; hi++) {
            for (uint32_t qi = 0; qi < d->seq_q; qi++) {
                cpu_ref_paged_row(d, kv_ref_dtype, q, k_ref, v_ref,
                                  block_tables, seq_lens, bi, hi, qi, ref);
                size_t ooff = (((size_t)bi * d->heads_q + hi) * d->seq_q + qi) *
                              d->head_dim;
                for (uint32_t c = 0; c < d->head_dim; c++) {
                    double got = load_elem(d->dtype, o, ooff + c);
                    double err = fabs(got - ref[c]);
                    if (!isfinite(got) || err > atol + rtol * fabs(ref[c])) {
                        if (ok) {
                            fprintf(stderr,
                                    "%s: mismatch at b=%u h=%u q=%u c=%u: "
                                    "got=%.6g ref=%.6g err=%.3e\n",
                                    tag, bi, hi, qi, c, got, ref[c], err);
                        }
                        ok = 0;
                    }
                    if (err > worst) {
                        worst = err;
                    }
                }
            }
        }
    }
    free(ref);
    if (!ok) {
        fprintf(stderr, "%s: FAILED (worst_err=%.3e)\n", tag, worst);
    }
    return ok;
}

static void shuffle_u32(uint32_t *arr, uint32_t n, uint32_t seed)
{
    for (uint32_t i = 0; i < n; i++) {
        arr[i] = i;
    }
    uint32_t s = seed != 0u ? seed : 1u;
    for (uint32_t i = n; i > 1u; i--) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        uint32_t j = s % i;
        uint32_t tmp = arr[i - 1u];
        arr[i - 1u] = arr[j];
        arr[j] = tmp;
    }
}

static int run_paged_case_hw(bm_sdpa_engine *eng, id<MTLDevice> dev,
                             const bm_sdpa_paged_desc *d_in,
                             const uint32_t *seq_lens_in, int inject_oob_slot,
                             uint32_t seed, int want_gpu_ns, const char *tag)
{
    @autoreleasepool {
        bm_sdpa_paged_desc d = *d_in;
        uint32_t used_blocks = 0u;
        for (uint32_t b = 0; b < d.batch; b++) {
            uint32_t sl = seq_lens_in[b];
            if (sl > d.max_seq_kv) {
                sl = d.max_seq_kv;
            }
            used_blocks += (sl + d.block_size - 1u) / d.block_size;
        }
        uint32_t extra_poison = 5u;
        d.num_blocks = used_blocks + extra_poison;
        if (d.num_blocks == 0u) {
            d.num_blocks = extra_poison;
        }

        bm_sdpa_paged_plan plan = {0};
        if (bm_sdpa_paged_plan_make(&d, &plan) != BM_OK) {
            fprintf(stderr, "%s: plan_make failed\n", tag);
            return 0;
        }

        id<MTLBuffer> bq =
            [dev newBufferWithLength:plan.q_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk =
            [dev newBufferWithLength:plan.k_cache_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv =
            [dev newBufferWithLength:plan.v_cache_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbt =
            [dev newBufferWithLength:plan.block_table_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsl =
            [dev newBufferWithLength:plan.seq_lens_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo =
            [dev newBufferWithLength:plan.o_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bks =
            plan.k_scale_bytes > 0u
                ? [dev newBufferWithLength:plan.k_scale_bytes
                                   options:MTLResourceStorageModeShared]
                : nil;
        id<MTLBuffer> bvs =
            plan.v_scale_bytes > 0u
                ? [dev newBufferWithLength:plan.v_scale_bytes
                                   options:MTLResourceStorageModeShared]
                : nil;
        id<MTLBuffer> bkz =
            plan.k_zero_bytes > 0u
                ? [dev newBufferWithLength:plan.k_zero_bytes
                                   options:MTLResourceStorageModeShared]
                : nil;
        id<MTLBuffer> bvz =
            plan.v_zero_bytes > 0u
                ? [dev newBufferWithLength:plan.v_zero_bytes
                                   options:MTLResourceStorageModeShared]
                : nil;

        if (!bq || !bk || !bv || !bbt || !bsl || !bo ||
            (plan.k_scale_bytes > 0u && (!bks || !bvs)) ||
            (plan.k_zero_bytes > 0u && (!bkz || !bvz))) {
            fprintf(stderr, "%s: buffer allocation failed\n", tag);
            return 0;
        }

        // Build shuffled physical page assignment + unmapped poison pool.
        uint32_t *perm = malloc((size_t)d.num_blocks * sizeof(uint32_t));
        uint8_t *blk_used = calloc((size_t)d.num_blocks, 1u);
        uint32_t *blk_valid_toks = calloc((size_t)d.num_blocks, sizeof(uint32_t));
        uint32_t *bt_ptr = (uint32_t *)bbt.contents;
        uint32_t *sl_ptr = (uint32_t *)bsl.contents;
        shuffle_u32(perm, d.num_blocks, seed ^ 0x13579bdfu);
        for (size_t i = 0; i < (size_t)d.batch * d.max_blocks_per_seq; i++) {
            bt_ptr[i] = 0xdeadbeefu; // poison inactive slots
        }
        uint32_t cur = 0u;
        for (uint32_t b = 0; b < d.batch; b++) {
            sl_ptr[b] = seq_lens_in[b];
            uint32_t sl =
                (seq_lens_in[b] > d.max_seq_kv) ? d.max_seq_kv : seq_lens_in[b];
            uint32_t nblks = (sl + d.block_size - 1u) / d.block_size;
            for (uint32_t lb = 0; lb < nblks; lb++) {
                if (inject_oob_slot && b == 0u && lb == 1u && nblks > 2u) {
                    bt_ptr[(size_t)b * d.max_blocks_per_seq + lb] =
                        d.num_blocks + 7u;
                    continue;
                }
                uint32_t pb = perm[cur++];
                bt_ptr[(size_t)b * d.max_blocks_per_seq + lb] = pb;
                blk_used[pb] = 1u;
                uint32_t rem = sl - lb * d.block_size;
                blk_valid_toks[pb] = (rem < d.block_size) ? rem : d.block_size;
            }
        }
        free(perm);

        size_t q_elems =
            (size_t)d.batch * d.heads_q * d.seq_q * d.head_dim;
        fill_pattern(d.dtype, bq.contents, q_elems, seed ^ 0x9e3779b9u, 1.0f,
                     0.0f);

        size_t total_kv_elems =
            (size_t)d.num_blocks * d.heads_kv * d.block_size * d.head_dim;
        bm_sdpa_dtype kv_ref_dtype =
            (d.kv_format == BM_SDPA_KV_NATIVE) ? d.dtype : BM_SDPA_F16;
        size_t ref_elem_bytes = (kv_ref_dtype == BM_SDPA_F32) ? 4u : 2u;
        void *k_ref = malloc(total_kv_elems * ref_elem_bytes);
        void *v_ref = malloc(total_kv_elems * ref_elem_bytes);
        if (!k_ref || !v_ref) {
            free(k_ref);
            free(v_ref);
            free(blk_used);
            free(blk_valid_toks);
            return 0;
        }

        if (d.kv_format == BM_SDPA_KV_NATIVE) {
            // NaN-poison entire KV cache, then write only active [0, valid_toks).
            poison_nan(d.dtype, bk.contents, total_kv_elems);
            poison_nan(d.dtype, bv.contents, total_kv_elems);
            size_t blk_elems =
                (size_t)d.heads_kv * d.block_size * d.head_dim;
            for (uint32_t pb = 0; pb < d.num_blocks; pb++) {
                if (!blk_used[pb]) {
                    continue;
                }
                uint32_t vt = blk_valid_toks[pb];
                for (uint32_t hk = 0; hk < d.heads_kv; hk++) {
                    size_t off = (size_t)pb * blk_elems +
                                 (size_t)hk * d.block_size * d.head_dim;
                    fill_pattern(d.dtype,
                                 (uint8_t *)bk.contents + off * ref_elem_bytes,
                                 (size_t)vt * d.head_dim,
                                 seed ^ (pb * 131u + hk * 17u + 1u), 1.0f, 0.0f);
                    fill_pattern(d.dtype,
                                 (uint8_t *)bv.contents + off * ref_elem_bytes,
                                 (size_t)vt * d.head_dim,
                                 seed ^ (pb * 257u + hk * 31u + 2u), 1.0f, 0.0f);
                }
            }
            memcpy(k_ref, bk.contents, total_kv_elems * ref_elem_bytes);
            memcpy(v_ref, bv.contents, total_kv_elems * ref_elem_bytes);
        } else {
            // Build finite FP16 source, quantize, dequantize for exact ref, then
            // NaN-poison scales on ALL unmapped blocks AND trailing slots
            // [valid_toks, block_size) so any OOB/tail read leaks NaN!
            uint16_t *k_src = malloc(total_kv_elems * sizeof(uint16_t));
            uint16_t *v_src = malloc(total_kv_elems * sizeof(uint16_t));
            float q_bias =
                (d.kv_format == BM_SDPA_KV_Q4 && d.has_zeros == 0) ? 1.2f : 0.0f;
            float q_amp =
                (d.kv_format == BM_SDPA_KV_Q4 && d.has_zeros == 0) ? 1.0f : 1.0f;
            fill_pattern(BM_SDPA_F16, k_src, total_kv_elems, seed ^ 0x2545f491u,
                         q_amp, q_bias);
            fill_pattern(BM_SDPA_F16, v_src, total_kv_elems, seed ^ 0x7f4a7c15u,
                         q_amp, q_bias);
            bm_status qst1, qst2, dst1, dst2;
            if (d.kv_format == BM_SDPA_KV_I8) {
                qst1 = bm_sdpa_quantize_kv_i8(
                    d.num_blocks, d.heads_kv, d.block_size, d.head_dim,
                    d.group_size, d.has_zeros, k_src, (uint8_t *)bk.contents,
                    (uint16_t *)bks.contents,
                    d.has_zeros ? (uint8_t *)bkz.contents : NULL);
                qst2 = bm_sdpa_quantize_kv_i8(
                    d.num_blocks, d.heads_kv, d.block_size, d.head_dim,
                    d.group_size, d.has_zeros, v_src, (uint8_t *)bv.contents,
                    (uint16_t *)bvs.contents,
                    d.has_zeros ? (uint8_t *)bvz.contents : NULL);
                dst1 = bm_sdpa_dequantize_kv_i8(
                    d.num_blocks, d.heads_kv, d.block_size, d.head_dim,
                    d.group_size, d.has_zeros, (const uint8_t *)bk.contents,
                    (const uint16_t *)bks.contents,
                    d.has_zeros ? (const uint8_t *)bkz.contents : NULL,
                    (uint16_t *)k_ref);
                dst2 = bm_sdpa_dequantize_kv_i8(
                    d.num_blocks, d.heads_kv, d.block_size, d.head_dim,
                    d.group_size, d.has_zeros, (const uint8_t *)bv.contents,
                    (const uint16_t *)bvs.contents,
                    d.has_zeros ? (const uint8_t *)bvz.contents : NULL,
                    (uint16_t *)v_ref);
            } else {
                qst1 = bm_sdpa_quantize_kv_q4(
                    d.num_blocks, d.heads_kv, d.block_size, d.head_dim,
                    d.group_size, d.has_zeros, k_src, (uint8_t *)bk.contents,
                    (uint16_t *)bks.contents,
                    d.has_zeros ? (uint8_t *)bkz.contents : NULL);
                qst2 = bm_sdpa_quantize_kv_q4(
                    d.num_blocks, d.heads_kv, d.block_size, d.head_dim,
                    d.group_size, d.has_zeros, v_src, (uint8_t *)bv.contents,
                    (uint16_t *)bvs.contents,
                    d.has_zeros ? (uint8_t *)bvz.contents : NULL);
                dst1 = bm_sdpa_dequantize_kv_q4(
                    d.num_blocks, d.heads_kv, d.block_size, d.head_dim,
                    d.group_size, d.has_zeros, (const uint8_t *)bk.contents,
                    (const uint16_t *)bks.contents,
                    d.has_zeros ? (const uint8_t *)bkz.contents : NULL,
                    (uint16_t *)k_ref);
                dst2 = bm_sdpa_dequantize_kv_q4(
                    d.num_blocks, d.heads_kv, d.block_size, d.head_dim,
                    d.group_size, d.has_zeros, (const uint8_t *)bv.contents,
                    (const uint16_t *)bvs.contents,
                    d.has_zeros ? (const uint8_t *)bvz.contents : NULL,
                    (uint16_t *)v_ref);
            }
            free(k_src);
            free(v_src);
            if (qst1 != BM_OK || qst2 != BM_OK || dst1 != BM_OK ||
                dst2 != BM_OK) {
                fprintf(stderr, "%s: quant/dequant failed\n", tag);
                free(k_ref);
                free(v_ref);
                free(blk_used);
                free(blk_valid_toks);
                return 0;
            }
            uint16_t *ks_p = (uint16_t *)bks.contents;
            uint16_t *vs_p = (uint16_t *)bvs.contents;
            uint32_t ng = plan.num_groups;
            for (uint32_t pb = 0; pb < d.num_blocks; pb++) {
                uint32_t vt = blk_used[pb] ? blk_valid_toks[pb] : 0u;
                for (uint32_t hk = 0; hk < d.heads_kv; hk++) {
                    for (uint32_t t = vt; t < d.block_size; t++) {
                        size_t base_g =
                            (((size_t)pb * d.heads_kv + hk) * d.block_size + t) *
                            ng;
                        for (uint32_t g = 0; g < ng; g++) {
                            ks_p[base_g + g] = 0x7e00u; // FP16 NaN
                            vs_p[base_g + g] = 0x7e00u;
                        }
                    }
                }
            }
        }
        memset(bo.contents, 0xcd, plan.o_bytes);

        bm_sdpa_paged_buffers bufs = {
            .q = (__bridge void *)bq,
            .k_cache = (__bridge void *)bk,
            .v_cache = (__bridge void *)bv,
            .k_scales = (__bridge void *)bks,
            .v_scales = (__bridge void *)bvs,
            .k_zeros = (__bridge void *)bkz,
            .v_zeros = (__bridge void *)bvz,
            .block_tables = (__bridge void *)bbt,
            .seq_lens = (__bridge void *)bsl,
            .o = (__bridge void *)bo,
        };
        bm_status pst = bm_sdpa_paged_prepare(eng, &d);
        double gpu_ns = -1.0;
        bm_status rst =
            bm_sdpa_paged_run(eng, &d, &bufs, want_gpu_ns ? &gpu_ns : NULL);
        int ok = (pst == BM_OK && rst == BM_OK &&
                  (!want_gpu_ns || gpu_ns > 0.0));
        if (!ok) {
            fprintf(stderr, "%s: paged prepare/run failed (pst=%d rst=%d)\n",
                    tag, (int)pst, (int)rst);
        } else {
            ok = verify_paged_vs_cpu(&d, kv_ref_dtype, bq.contents, k_ref,
                                     v_ref, bt_ptr, sl_ptr, bo.contents, tag);
        }

        free(k_ref);
        free(v_ref);
        free(blk_used);
        free(blk_valid_toks);
        return ok;
    }
}

static void check_paged_mpsgraph_parity(bm_sdpa_engine *eng, id<MTLDevice> dev,
                                        id<MTLCommandQueue> queue,
                                        bm_sdpa_kv_format fmt, int has_zeros,
                                        uint32_t gs, const char *tag)
{
    @autoreleasepool {
        const uint32_t B = 1u, Hq = 8u, Hkv = 2u, Nq = 1u, S = 256u;
        const uint32_t D = 128u, BS = 16u, used_blks = S / BS;
        const uint32_t num_blocks = used_blks + 4u;
        bm_sdpa_paged_desc d = {
            .batch = B,
            .heads_q = Hq,
            .heads_kv = Hkv,
            .seq_q = Nq,
            .max_seq_kv = S,
            .head_dim = D,
            .block_size = BS,
            .num_blocks = num_blocks,
            .max_blocks_per_seq = used_blks,
            .group_size = (fmt == BM_SDPA_KV_NATIVE) ? 0u : gs,
            .scale = 1.0f / sqrtf((float)D),
            .causal = 1,
            .dtype = BM_SDPA_F16,
            .kv_format = fmt,
            .has_zeros = (fmt == BM_SDPA_KV_NATIVE) ? 0 : has_zeros,
        };
        bm_sdpa_paged_plan plan = {0};
        CHECK(bm_sdpa_paged_plan_make(&d, &plan) == BM_OK);

        id<MTLBuffer> bq =
            [dev newBufferWithLength:plan.q_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk =
            [dev newBufferWithLength:plan.k_cache_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv =
            [dev newBufferWithLength:plan.v_cache_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbt =
            [dev newBufferWithLength:plan.block_table_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsl =
            [dev newBufferWithLength:plan.seq_lens_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo_ours =
            [dev newBufferWithLength:plan.o_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo_apple =
            [dev newBufferWithLength:plan.o_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bks =
            plan.k_scale_bytes > 0u
                ? [dev newBufferWithLength:plan.k_scale_bytes
                                   options:MTLResourceStorageModeShared]
                : nil;
        id<MTLBuffer> bvs =
            plan.v_scale_bytes > 0u
                ? [dev newBufferWithLength:plan.v_scale_bytes
                                   options:MTLResourceStorageModeShared]
                : nil;
        id<MTLBuffer> bkz =
            plan.k_zero_bytes > 0u
                ? [dev newBufferWithLength:plan.k_zero_bytes
                                   options:MTLResourceStorageModeShared]
                : nil;
        id<MTLBuffer> bvz =
            plan.v_zero_bytes > 0u
                ? [dev newBufferWithLength:plan.v_zero_bytes
                                   options:MTLResourceStorageModeShared]
                : nil;

        uint32_t *perm = malloc(num_blocks * sizeof(uint32_t));
        shuffle_u32(perm, num_blocks, 0x7777u ^ (uint32_t)fmt ^ (uint32_t)has_zeros);
        uint32_t *bt = (uint32_t *)bbt.contents;
        for (uint32_t i = 0; i < used_blks; i++) {
            bt[i] = perm[i];
        }
        free(perm);
        ((uint32_t *)bsl.contents)[0] = S;

        size_t q_elems = (size_t)B * Hq * Nq * D;
        size_t kv_elems = (size_t)num_blocks * Hkv * BS * D;
        fill_pattern(BM_SDPA_F16, bq.contents, q_elems, 0x10203u, 1.0f, 0.0f);

        uint16_t *k_f16 = malloc(kv_elems * sizeof(uint16_t));
        uint16_t *v_f16 = malloc(kv_elems * sizeof(uint16_t));
        float bias = (fmt == BM_SDPA_KV_Q4 && has_zeros == 0) ? 1.2f : 0.0f;
        fill_pattern(BM_SDPA_F16, k_f16, kv_elems, 0x40506u, 1.0f, bias);
        fill_pattern(BM_SDPA_F16, v_f16, kv_elems, 0x70809u, 1.0f, bias);
        uint16_t *k_deq_host = malloc(kv_elems * sizeof(uint16_t));

        if (fmt == BM_SDPA_KV_NATIVE) {
            memcpy(bk.contents, k_f16, plan.k_cache_bytes);
            memcpy(bv.contents, v_f16, plan.v_cache_bytes);
        } else if (fmt == BM_SDPA_KV_I8) {
            CHECK(bm_sdpa_quantize_kv_i8(num_blocks, Hkv, BS, D, gs, has_zeros,
                                         k_f16, (uint8_t *)bk.contents,
                                         (uint16_t *)bks.contents,
                                         has_zeros ? (uint8_t *)bkz.contents
                                                   : NULL) == BM_OK);
            CHECK(bm_sdpa_quantize_kv_i8(num_blocks, Hkv, BS, D, gs, has_zeros,
                                         v_f16, (uint8_t *)bv.contents,
                                         (uint16_t *)bvs.contents,
                                         has_zeros ? (uint8_t *)bvz.contents
                                                   : NULL) == BM_OK);
            CHECK(bm_sdpa_dequantize_kv_i8(
                      num_blocks, Hkv, BS, D, gs, has_zeros,
                      (const uint8_t *)bk.contents,
                      (const uint16_t *)bks.contents,
                      has_zeros ? (const uint8_t *)bkz.contents : NULL,
                      k_deq_host) == BM_OK);
        } else {
            CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, gs, has_zeros,
                                         k_f16, (uint8_t *)bk.contents,
                                         (uint16_t *)bks.contents,
                                         has_zeros ? (uint8_t *)bkz.contents
                                                   : NULL) == BM_OK);
            CHECK(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, BS, D, gs, has_zeros,
                                         v_f16, (uint8_t *)bv.contents,
                                         (uint16_t *)bvs.contents,
                                         has_zeros ? (uint8_t *)bvz.contents
                                                   : NULL) == BM_OK);
            CHECK(bm_sdpa_dequantize_kv_q4(
                      num_blocks, Hkv, BS, D, gs, has_zeros,
                      (const uint8_t *)bk.contents,
                      (const uint16_t *)bks.contents,
                      has_zeros ? (const uint8_t *)bkz.contents : NULL,
                      k_deq_host) == BM_OK);
        }
        free(k_f16);
        free(v_f16);

        bm_sdpa_paged_buffers bufs = {
            .q = (__bridge void *)bq,
            .k_cache = (__bridge void *)bk,
            .v_cache = (__bridge void *)bv,
            .k_scales = (__bridge void *)bks,
            .v_scales = (__bridge void *)bvs,
            .k_zeros = (__bridge void *)bkz,
            .v_zeros = (__bridge void *)bvz,
            .block_tables = (__bridge void *)bbt,
            .seq_lens = (__bridge void *)bsl,
            .o = (__bridge void *)bo_ours,
        };
        CHECK(bm_sdpa_paged_run(eng, &d, &bufs, NULL) == BM_OK);

        // Build Apple MPSGraph reference: (dequantize ->) gather -> SDPA.
        MPSGraph *graph = [MPSGraph new];
        NSArray<NSNumber *> *q_sh = @[ @(B), @(Hq), @(Nq), @(D) ];
        NSArray<NSNumber *> *kv_sh = @[ @(num_blocks), @(Hkv), @(BS), @(D) ];
        NSArray<NSNumber *> *bt_sh = @[ @(used_blks) ];
        MPSGraphTensor *tq = [graph placeholderWithShape:q_sh
                                                dataType:MPSDataTypeFloat16
                                                    name:@"q"];
        MPSGraphTensor *tbt = [graph placeholderWithShape:bt_sh
                                                 dataType:MPSDataTypeUInt32
                                                     name:@"bt"];
        NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds =
            [NSMutableDictionary new];
        feeds[tq] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bq
                                                            shape:q_sh
                                                         dataType:MPSDataTypeFloat16];
        feeds[tbt] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bbt
                                                             shape:bt_sh
                                                          dataType:MPSDataTypeUInt32];

        MPSGraphTensor *tk_f16 = nil, *tv_f16 = nil;
        if (fmt == BM_SDPA_KV_NATIVE) {
            tk_f16 = [graph placeholderWithShape:kv_sh
                                        dataType:MPSDataTypeFloat16
                                            name:@"k"];
            tv_f16 = [graph placeholderWithShape:kv_sh
                                        dataType:MPSDataTypeFloat16
                                            name:@"v"];
            feeds[tk_f16] =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:bk
                                                        shape:kv_sh
                                                     dataType:MPSDataTypeFloat16];
            feeds[tv_f16] =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:bv
                                                        shape:kv_sh
                                                     dataType:MPSDataTypeFloat16];
        } else {
            MPSDataType qdt =
                (fmt == BM_SDPA_KV_Q4)
                    ? MPSDataTypeUInt4
                    : (has_zeros ? MPSDataTypeUInt8 : MPSDataTypeInt8);
            uint32_t ng = plan.num_groups;
            NSArray<NSNumber *> *sc_sh =
                @[ @(num_blocks), @(Hkv), @(BS), @(ng) ];
            MPSGraphTensor *tkq = [graph placeholderWithShape:kv_sh
                                                     dataType:qdt
                                                         name:@"kq"];
            MPSGraphTensor *tvq = [graph placeholderWithShape:kv_sh
                                                     dataType:qdt
                                                         name:@"vq"];
            MPSGraphTensor *tks = [graph placeholderWithShape:sc_sh
                                                     dataType:MPSDataTypeFloat16
                                                         name:@"ks"];
            MPSGraphTensor *tvs = [graph placeholderWithShape:sc_sh
                                                     dataType:MPSDataTypeFloat16
                                                         name:@"vs"];
            feeds[tkq] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bk
                                                                 shape:kv_sh
                                                              dataType:qdt];
            feeds[tvq] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bv
                                                                 shape:kv_sh
                                                              dataType:qdt];
            feeds[tks] =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:bks
                                                        shape:sc_sh
                                                     dataType:MPSDataTypeFloat16];
            feeds[tvs] =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:bvs
                                                        shape:sc_sh
                                                     dataType:MPSDataTypeFloat16];
            if (has_zeros) {
                MPSGraphTensor *tkz = [graph placeholderWithShape:sc_sh
                                                         dataType:qdt
                                                             name:@"kz"];
                MPSGraphTensor *tvz = [graph placeholderWithShape:sc_sh
                                                         dataType:qdt
                                                             name:@"vz"];
                feeds[tkz] =
                    [[MPSGraphTensorData alloc] initWithMTLBuffer:bkz
                                                            shape:sc_sh
                                                         dataType:qdt];
                feeds[tvz] =
                    [[MPSGraphTensorData alloc] initWithMTLBuffer:bvz
                                                            shape:sc_sh
                                                         dataType:qdt];
                tk_f16 = [graph dequantizeTensor:tkq
                                     scaleTensor:tks
                                 zeroPointTensor:tkz
                                        dataType:MPSDataTypeFloat16
                                            name:@"dqk"];
                tv_f16 = [graph dequantizeTensor:tvq
                                     scaleTensor:tvs
                                 zeroPointTensor:tvz
                                        dataType:MPSDataTypeFloat16
                                            name:@"dqv"];
            } else {
                tk_f16 = [graph dequantizeTensor:tkq
                                     scaleTensor:tks
                                        dataType:MPSDataTypeFloat16
                                            name:@"dqk"];
                tv_f16 = [graph dequantizeTensor:tvq
                                     scaleTensor:tvs
                                        dataType:MPSDataTypeFloat16
                                            name:@"dqv"];
            }
        }

        MPSGraphTensor *kg = [graph gatherWithUpdatesTensor:tk_f16
                                              indicesTensor:tbt
                                                       axis:0
                                            batchDimensions:0
                                                       name:@"gk"];
        MPSGraphTensor *vg = [graph gatherWithUpdatesTensor:tv_f16
                                              indicesTensor:tbt
                                                       axis:0
                                            batchDimensions:0
                                                       name:@"gv"];
        MPSGraphTensor *kt = [graph transposeTensor:kg
                                          dimension:0
                                      withDimension:1
                                               name:@"tk"];
        MPSGraphTensor *vt = [graph transposeTensor:vg
                                          dimension:0
                                      withDimension:1
                                               name:@"tv"];
        NSArray<NSNumber *> *flat_kv = @[ @1, @(Hkv), @(S), @(D) ];
        MPSGraphTensor *kr = [graph reshapeTensor:kt withShape:flat_kv name:@"rk"];
        MPSGraphTensor *vr = [graph reshapeTensor:vt withShape:flat_kv name:@"rv"];
        MPSGraphTensor *tout =
            [graph scaledDotProductAttentionWithQueryTensor:tq
                                                  keyTensor:kr
                                                valueTensor:vr
                                                 maskTensor:nil
                                                      scale:d.scale
                                                       name:@"sdpa"];

        id<MTLBuffer> bkd_mps =
            (fmt != BM_SDPA_KV_NATIVE)
                ? [dev newBufferWithLength:kv_elems * 2u
                                   options:MTLResourceStorageModeShared]
                : nil;
        NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results =
            [NSMutableDictionary new];
        results[tout] =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bo_apple
                                                    shape:q_sh
                                                 dataType:MPSDataTypeFloat16];
        if (bkd_mps != nil) {
            results[tk_f16] =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:bkd_mps
                                                        shape:kv_sh
                                                     dataType:MPSDataTypeFloat16];
        }

        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:queue];
        [graph encodeToCommandBuffer:mcb
                               feeds:feeds
                    targetOperations:nil
                   resultsDictionary:results
                 executionDescriptor:nil];
        [mcb commit];
        [mcb waitUntilCompleted];
        CHECK(mcb.status == MTLCommandBufferStatusCompleted);

        // Verify exact bit-for-bit dequantization parity with MPSGraph.
        if (bkd_mps != nil) {
            const uint16_t *mps_bits = (const uint16_t *)bkd_mps.contents;
            size_t bit_mismatches = 0u;
            for (size_t i = 0; i < kv_elems; i++) {
                if (mps_bits[i] != k_deq_host[i]) {
                    bit_mismatches++;
                }
            }
            if (bit_mismatches != 0u) {
                fprintf(stderr, "%s: dequant bit mismatches = %zu / %zu\n", tag,
                        bit_mismatches, kv_elems);
                failures++;
            }
        }
        free(k_deq_host);

        double max_diff = 0.0;
        for (size_t i = 0; i < q_elems; i++) {
            double a = load_elem(BM_SDPA_F16, bo_ours.contents, i);
            double b = load_elem(BM_SDPA_F16, bo_apple.contents, i);
            double diff = fabs(a - b);
            if (!isfinite(a) || !isfinite(b) || diff > max_diff) {
                max_diff = diff;
            }
        }
        if (!(max_diff <= 4e-3)) {
            fprintf(stderr, "%s: paged ours vs MPSGraph max_diff=%.3e\n", tag,
                    max_diff);
            failures++;
        }
    }
}

typedef struct paged_thread_arg {
    bm_sdpa_engine *shared_eng; // NULL -> create independent engine
    id<MTLDevice> dev;
    uint32_t tid;
    int local_failures;
} paged_thread_arg;

static void *paged_worker_fn(void *arg_p)
{
    paged_thread_arg *arg = (paged_thread_arg *)arg_p;
    @autoreleasepool {
        bm_sdpa_engine *eng = arg->shared_eng;
        if (eng == NULL) {
            if (bm_sdpa_create((__bridge void *)arg->dev, NULL, &eng) !=
                    BM_OK ||
                eng == NULL) {
                arg->local_failures++;
                return NULL;
            }
        }
        const uint32_t seqs[2][3] = {
            {17u, 65u, 129u},
            {1u, 33u, 97u},
        };
        for (uint32_t it = 0; it < 6u; it++) {
            uint32_t mode = (arg->tid + it) % 6u;
            char tag[96];
            snprintf(tag, sizeof tag, "conc_t%u_it%u_m%u", arg->tid, it, mode);
            if (mode == 5u) {
                // Mix contiguous bm_sdpa_run on the same shared engine handle.
                bm_sdpa_desc cd = {
                    .batch = 1,
                    .heads_q = 8,
                    .heads_kv = 2,
                    .seq_q = 1,
                    .seq_kv = 129,
                    .head_dim = 128,
                    .scale = 1.0f / sqrtf(128.0f),
                    .causal = 1,
                    .dtype = BM_SDPA_F16,
                };
                bm_sdpa_plan cp = {0};
                if (bm_sdpa_plan_make(&cd, &cp) != BM_OK) {
                    arg->local_failures++;
                    continue;
                }
                id<MTLBuffer> bq =
                    [arg->dev newBufferWithLength:cp.q_bytes
                                          options:MTLResourceStorageModeShared];
                id<MTLBuffer> bk =
                    [arg->dev newBufferWithLength:cp.kv_bytes
                                          options:MTLResourceStorageModeShared];
                id<MTLBuffer> bv =
                    [arg->dev newBufferWithLength:cp.kv_bytes
                                          options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo =
                    [arg->dev newBufferWithLength:cp.o_bytes
                                          options:MTLResourceStorageModeShared];
                fill_pattern(BM_SDPA_F16, bq.contents, cp.q_bytes / 2u,
                             0x101u + arg->tid * 31u + it, 1.0f, 0.0f);
                fill_pattern(BM_SDPA_F16, bk.contents, cp.kv_bytes / 2u,
                             0x202u + arg->tid * 31u + it, 1.0f, 0.0f);
                fill_pattern(BM_SDPA_F16, bv.contents, cp.kv_bytes / 2u,
                             0x303u + arg->tid * 31u + it, 1.0f, 0.0f);
                double gns = 0.0;
                bm_status st = bm_sdpa_run(eng, &cd, (__bridge void *)bq,
                                           (__bridge void *)bk,
                                           (__bridge void *)bv,
                                           (__bridge void *)bo,
                                           (it & 1u) ? &gns : NULL);
                if (st != BM_OK) {
                    arg->local_failures++;
                    continue;
                }
                double ref[128];
                for (uint32_t hi = 0; hi < cd.heads_q; hi++) {
                    cpu_ref_row(&cd, bq.contents, bk.contents, bv.contents, 0u,
                                hi, 0u, ref);
                    for (uint32_t c = 0; c < 128u; c++) {
                        double got = load_elem(BM_SDPA_F16, bo.contents,
                                               (size_t)hi * 128u + c);
                        if (!isfinite(got) ||
                            fabs(got - ref[c]) > 2e-3 + 2e-3 * fabs(ref[c])) {
                            arg->local_failures++;
                            break;
                        }
                    }
                }
                continue;
            }
            bm_sdpa_paged_desc pd = {
                .batch = 3,
                .heads_q = 8,
                .heads_kv = 2,
                .seq_q = (mode == 0u) ? 4u : 1u,
                .max_seq_kv = 129,
                .head_dim = (mode == 3u) ? 64u : 128u,
                .block_size = (mode & 1u) ? 32u : 16u,
                .num_blocks = 1,
                .max_blocks_per_seq = 9,
                .group_size = 0,
                .scale = 1.0f / sqrtf((mode == 3u) ? 64.0f : 128.0f),
                .causal = 1,
                .dtype = (mode == 4u) ? BM_SDPA_BF16 : BM_SDPA_F16,
                .kv_format = BM_SDPA_KV_NATIVE,
                .has_zeros = 0,
            };
            if (mode == 1u) {
                pd.kv_format = BM_SDPA_KV_I8;
                pd.group_size = 64;
                pd.has_zeros = 1;
            } else if (mode == 2u) {
                pd.kv_format = BM_SDPA_KV_Q4;
                pd.group_size = 64;
                pd.has_zeros = 1;
            } else if (mode == 3u) {
                pd.kv_format = BM_SDPA_KV_Q4;
                pd.group_size = 32;
                pd.has_zeros = 0;
            } else if (mode == 4u) {
                pd.kv_format = BM_SDPA_KV_I8;
                pd.group_size = 64;
                pd.has_zeros = 0;
            }
            if (!run_paged_case_hw(eng, arg->dev, &pd, seqs[it & 1u], 0,
                                   0x5000u + arg->tid * 97u + it * 13u,
                                   (int)(it & 1u), tag)) {
                arg->local_failures++;
            }
        }
        if (arg->shared_eng == NULL) {
            bm_sdpa_free(eng);
        }
    }
    return NULL;
}

static void test_paged_hw(bm_sdpa_engine *eng, id<MTLDevice> dev,
                          id<MTLCommandQueue> queue)
{
    // 8. PagedAttention NATIVE across F32/F16/BF16 x D=64/128 x bs=16/32
    //    x seq_q=1 and speculative causal decode seq_q=4, 8.
    bm_sdpa_dtype dtypes[3] = {BM_SDPA_F32, BM_SDPA_F16, BM_SDPA_BF16};
    uint32_t dims[2] = {64u, 128u};
    uint32_t bss[2] = {16u, 32u};
    uint32_t sl_one[1] = {193u};
    for (int ti = 0; ti < 3; ti++) {
        for (int di = 0; di < 2; di++) {
            uint32_t D = dims[di];
            for (int bi = 0; bi < 2; bi++) {
                uint32_t bs = bss[bi];
                bm_sdpa_paged_desc d = {
                    .batch = 1,
                    .heads_q = 8,
                    .heads_kv = 2,
                    .seq_q = 1,
                    .max_seq_kv = 193,
                    .head_dim = D,
                    .block_size = bs,
                    .num_blocks = 1,
                    .max_blocks_per_seq = (193u + bs - 1u) / bs,
                    .group_size = 0,
                    .scale = 1.0f / sqrtf((float)D),
                    .causal = 1,
                    .dtype = dtypes[ti],
                    .kv_format = BM_SDPA_KV_NATIVE,
                    .has_zeros = 0,
                };
                char tag[96];
                snprintf(tag, sizeof tag, "paged_nat dt=%d D=%u bs=%u",
                         (int)dtypes[ti], D, bs);
                CHECK(run_paged_case_hw(eng, dev, &d, sl_one, 0,
                                        0x100u + (uint32_t)ti * 17u + D + bs, 1,
                                        tag));
            }
        }
    }

    // Speculative decode seq_q = 4 and 8 (causal & non-causal) on NATIVE/I8/Q4.
    const uint32_t sq_vals[2] = {4u, 8u};
    const uint32_t sl_spec[2] = {129u, 37u};
    for (int qi = 0; qi < 2; qi++) {
        for (int fmt = 0; fmt < 3; fmt++) {
            for (int ca = 0; ca <= 1; ca++) {
                bm_sdpa_paged_desc d = {
                    .batch = 2,
                    .heads_q = 8,
                    .heads_kv = 2,
                    .seq_q = sq_vals[qi],
                    .max_seq_kv = 129,
                    .head_dim = 128,
                    .block_size = 16,
                    .num_blocks = 1,
                    .max_blocks_per_seq = 9,
                    .group_size = (fmt == 0) ? 0u : 64u,
                    .scale = 1.0f / sqrtf(128.0f),
                    .causal = ca,
                    .dtype = BM_SDPA_F16,
                    .kv_format = (bm_sdpa_kv_format)fmt,
                    .has_zeros = (fmt == 0) ? 0 : 1,
                };
                char tag[96];
                snprintf(tag, sizeof tag, "paged_spec sq=%u fmt=%d ca=%d",
                         sq_vals[qi], fmt, ca);
                CHECK(run_paged_case_hw(eng, dev, &d, sl_spec, 0,
                                        0x200u + (uint32_t)(qi * 16 + fmt * 4 + ca),
                                        1, tag));
            }
        }
    }

    // 9. Quantized I8 & Q4 full matrix: F16/BF16 x D=64/128 x bs=16/32
    //    x gs={32, 64, D} x has_zeros={0, 1}.
    bm_sdpa_dtype q_dts[2] = {BM_SDPA_F16, BM_SDPA_BF16};
    bm_sdpa_kv_format q_fmts[2] = {BM_SDPA_KV_I8, BM_SDPA_KV_Q4};
    for (int fi = 0; fi < 2; fi++) {
        for (int ti = 0; ti < 2; ti++) {
            for (int di = 0; di < 2; di++) {
                uint32_t D = dims[di];
                uint32_t gs_list[3] = {32u, 64u, D};
                int gs_cnt = (D == 128u) ? 3 : 2;
                for (int gi = 0; gi < gs_cnt; gi++) {
                    for (int hz = 0; hz <= 1; hz++) {
                        uint32_t bs = bss[(fi + ti + gi + hz) & 1];
                        bm_sdpa_paged_desc d = {
                            .batch = 1,
                            .heads_q = 8,
                            .heads_kv = 2,
                            .seq_q = 1,
                            .max_seq_kv = 193,
                            .head_dim = D,
                            .block_size = bs,
                            .num_blocks = 1,
                            .max_blocks_per_seq = (193u + bs - 1u) / bs,
                            .group_size = gs_list[gi],
                            .scale = 1.0f / sqrtf((float)D),
                            .causal = 1,
                            .dtype = q_dts[ti],
                            .kv_format = q_fmts[fi],
                            .has_zeros = hz,
                        };
                        char tag[96];
                        snprintf(tag, sizeof tag,
                                 "paged_q fmt=%d dt=%d D=%u gs=%u hz=%d bs=%u",
                                 (int)q_fmts[fi], (int)q_dts[ti], D,
                                 gs_list[gi], hz, bs);
                        CHECK(run_paged_case_hw(
                            eng, dev, &d, sl_one, 0,
                            0x300u + (uint32_t)(fi * 64 + ti * 32 + di * 16 +
                                                gi * 4 + hz),
                            1, tag));
                    }
                }
            }
        }
    }

    // 10. Heterogeneous continuous batching (batch=8, wide seq_lens spread)
    //     + NaN-poisoned unreferenced pages & trailing slots [seq_len, block_end).
    const uint32_t het_sl[8] = {1u, 15u, 16u, 17u, 63u, 129u, 513u, 2049u};
    for (int fmt = 0; fmt < 3; fmt++) {
        bm_sdpa_paged_desc d = {
            .batch = 8,
            .heads_q = 32,
            .heads_kv = 8,
            .seq_q = 1,
            .max_seq_kv = 2049,
            .head_dim = 128,
            .block_size = 16,
            .num_blocks = 1,
            .max_blocks_per_seq = 129,
            .group_size = (fmt == 0) ? 0u : 64u,
            .scale = 1.0f / sqrtf(128.0f),
            .causal = 1,
            .dtype = BM_SDPA_F16,
            .kv_format = (bm_sdpa_kv_format)fmt,
            .has_zeros = (fmt == 0) ? 0 : 1,
        };
        char tag[96];
        snprintf(tag, sizeof tag, "paged_het_b8 fmt=%d", fmt);
        CHECK(run_paged_case_hw(eng, dev, &d, het_sl, 0,
                                0x400u + (uint32_t)fmt, 1, tag));
    }

    // Edge cases: seq_lens == 0, seq_lens < seq_q (causal), seq_lens > max_seq_kv,
    // out-of-range block_table entry skip, odd GQA 3:1 and 8:1, NSG=4 long ctx.
    {
        const uint32_t edge_sl[4] = {0u, 2u, 16u, 300u}; // 300 > max_seq_kv=128
        for (int fmt = 0; fmt < 3; fmt++) {
            bm_sdpa_paged_desc d = {
                .batch = 4,
                .heads_q = 6,
                .heads_kv = 2, // odd GQA 3:1
                .seq_q = 4,
                .max_seq_kv = 128,
                .head_dim = 128,
                .block_size = 16,
                .num_blocks = 1,
                .max_blocks_per_seq = 8,
                .group_size = (fmt == 0) ? 0u : 64u,
                .scale = 1.0f / sqrtf(128.0f),
                .causal = 1,
                .dtype = BM_SDPA_F16,
                .kv_format = (bm_sdpa_kv_format)fmt,
                .has_zeros = (fmt == 0) ? 0 : 1,
            };
            char tag[96];
            snprintf(tag, sizeof tag, "paged_edge_sl0_oob fmt=%d", fmt);
            CHECK(run_paged_case_hw(eng, dev, &d, edge_sl, 1,
                                    0x500u + (uint32_t)fmt, 1, tag));
        }

        // Long context (max_seq_kv=8192 -> exercises NSG=4 MMA path) & GQA 8:1.
        const uint32_t sl_8k[1] = {4097u};
        for (int fmt = 1; fmt <= 2; fmt++) {
            bm_sdpa_paged_desc d = {
                .batch = 1,
                .heads_q = 16,
                .heads_kv = 2, // 8:1 GQA -> g_tile=8
                .seq_q = 1,
                .max_seq_kv = 8192,
                .head_dim = 128,
                .block_size = 32,
                .num_blocks = 1,
                .max_blocks_per_seq = 256,
                .group_size = 64,
                .scale = 1.0f / sqrtf(128.0f),
                .causal = 1,
                .dtype = BM_SDPA_F16,
                .kv_format = (bm_sdpa_kv_format)fmt,
                .has_zeros = 1,
            };
            char tag[96];
            snprintf(tag, sizeof tag, "paged_8k_gqa8 fmt=%d", fmt);
            CHECK(run_paged_case_hw(eng, dev, &d, sl_8k, 0,
                                    0x600u + (uint32_t)fmt, 1, tag));
        }
    }

    // 11. Direct Apple MPSGraph parity (gather+SDPA and dequantizeTensor+gather+SDPA).
    check_paged_mpsgraph_parity(eng, dev, queue, BM_SDPA_KV_NATIVE, 0, 0u,
                                "paged_mps_native_f16");
    check_paged_mpsgraph_parity(eng, dev, queue, BM_SDPA_KV_I8, 0, 64u,
                                "paged_mps_i8_sym");
    check_paged_mpsgraph_parity(eng, dev, queue, BM_SDPA_KV_I8, 1, 64u,
                                "paged_mps_i8_aff");
    check_paged_mpsgraph_parity(eng, dev, queue, BM_SDPA_KV_Q4, 0, 64u,
                                "paged_mps_q4_sym");
    check_paged_mpsgraph_parity(eng, dev, queue, BM_SDPA_KV_Q4, 1, 64u,
                                "paged_mps_q4_aff");
    check_paged_mpsgraph_parity(eng, dev, queue, BM_SDPA_KV_Q4, 1, 32u,
                                "paged_mps_q4_aff_gs32");

    // 12. Paged buffer-length and NULL boundary rejection on all buffer slots.
    {
        bm_sdpa_paged_desc d = {
            .batch = 2,
            .heads_q = 8,
            .heads_kv = 2,
            .seq_q = 1,
            .max_seq_kv = 64,
            .head_dim = 128,
            .block_size = 16,
            .num_blocks = 8,
            .max_blocks_per_seq = 4,
            .group_size = 64,
            .scale = 1.0f / sqrtf(128.0f),
            .causal = 1,
            .dtype = BM_SDPA_F16,
            .kv_format = BM_SDPA_KV_Q4,
            .has_zeros = 1,
        };
        bm_sdpa_paged_plan p = {0};
        CHECK(bm_sdpa_paged_plan_make(&d, &p) == BM_OK);
        id<MTLBuffer> bq =
            [dev newBufferWithLength:p.q_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk =
            [dev newBufferWithLength:p.k_cache_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv =
            [dev newBufferWithLength:p.v_cache_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bks =
            [dev newBufferWithLength:p.k_scale_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bvs =
            [dev newBufferWithLength:p.v_scale_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bkz =
            [dev newBufferWithLength:p.k_zero_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bvz =
            [dev newBufferWithLength:p.v_zero_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbt =
            [dev newBufferWithLength:p.block_table_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsl =
            [dev newBufferWithLength:p.seq_lens_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo =
            [dev newBufferWithLength:p.o_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> tiny =
            [dev newBufferWithLength:1u options:MTLResourceStorageModeShared];

        bm_sdpa_paged_buffers ok = {
            .q = (__bridge void *)bq,
            .k_cache = (__bridge void *)bk,
            .v_cache = (__bridge void *)bv,
            .k_scales = (__bridge void *)bks,
            .v_scales = (__bridge void *)bvs,
            .k_zeros = (__bridge void *)bkz,
            .v_zeros = (__bridge void *)bvz,
            .block_tables = (__bridge void *)bbt,
            .seq_lens = (__bridge void *)bsl,
            .o = (__bridge void *)bo,
        };
        void *t = (__bridge void *)tiny;
        bm_sdpa_paged_buffers b;
        b = ok; b.q = t;            CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        b = ok; b.k_cache = t;      CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        b = ok; b.v_cache = t;      CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        b = ok; b.k_scales = t;     CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        b = ok; b.v_scales = t;     CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        b = ok; b.k_zeros = t;      CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        b = ok; b.v_zeros = t;      CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        b = ok; b.block_tables = t; CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        b = ok; b.seq_lens = t;     CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        b = ok; b.o = t;            CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        b = ok; b.k_scales = NULL;  CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        b = ok; b.k_zeros = NULL;   CHECK(bm_sdpa_paged_run(eng, &d, &b, NULL) == BM_ERR_ARG);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        b = ok; b.k_cache = t;
        CHECK(bm_sdpa_paged_encode(eng, (__bridge void *)cb, &d, &b) == BM_ERR_ARG);
    }

    // 13. Multi-threaded 6-caller concurrency stress on ONE shared handle
    //     and on 6 independent handles (verified under TSan for 0 races).
    for (int shared = 0; shared <= 1; shared++) {
        pthread_t threads[6];
        paged_thread_arg args[6];
        for (uint32_t i = 0; i < 6u; i++) {
            args[i].shared_eng = shared ? eng : NULL;
            args[i].dev = dev;
            args[i].tid = i;
            args[i].local_failures = 0;
            CHECK(pthread_create(&threads[i], NULL, paged_worker_fn,
                                 &args[i]) == 0);
        }
        for (uint32_t i = 0; i < 6u; i++) {
            CHECK(pthread_join(threads[i], NULL) == 0);
            if (args[i].local_failures != 0) {
                fprintf(stderr, "concurrency (shared=%d) tid=%u: %d failures\n",
                        shared, i, args[i].local_failures);
                failures += args[i].local_failures;
            }
        }
    }
}

static void test_hw(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil);
        if (dev == nil) {
            return;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        CHECK(queue != nil);

        // Default-device creation path.
        bm_sdpa_engine *default_eng = NULL;
        CHECK(bm_sdpa_create(NULL, NULL, &default_eng) == BM_OK);
        CHECK(default_eng != NULL);
        bm_sdpa_free(default_eng);

        bm_sdpa_engine *eng = NULL;
        CHECK(bm_sdpa_create((__bridge void *)dev, (__bridge void *)queue,
                             &eng) == BM_OK);
        if (eng == NULL) {
            return;
        }

        // 1. All three dtypes (F32, F16, BF16) x D=64 & D=128 x causal/non-causal.
        bm_sdpa_dtype dtypes[] = {BM_SDPA_F32, BM_SDPA_F16, BM_SDPA_BF16};
        uint32_t dims[] = {64u, 128u};
        for (int ti = 0; ti < 3; ti++) {
            for (int di = 0; di < 2; di++) {
                uint32_t D = dims[di];
                float sc = 1.0f / sqrtf((float)D);
                bm_sdpa_desc d_nc = {1, 4, 4, 65, 65, D, sc, 0, dtypes[ti]};
                bm_sdpa_desc d_ca = {1, 4, 4, 65, 65, D, sc, 1, dtypes[ti]};
                bm_sdpa_desc d_dec = {1, 8, 2, 1, 257, D, sc, 1, dtypes[ti]};
                char tag[96];
                snprintf(tag, sizeof tag, "dtype=%d D=%u nc 65", (int)dtypes[ti],
                         D);
                run_case_hw(eng, dev, &d_nc, 1.0f, 0.0f, 0, 1, tag);
                snprintf(tag, sizeof tag, "dtype=%d D=%u ca 65", (int)dtypes[ti],
                         D);
                run_case_hw(eng, dev, &d_ca, 1.0f, 0.0f, 0, 1, tag);
                snprintf(tag, sizeof tag, "dtype=%d D=%u dec 257",
                         (int)dtypes[ti], D);
                run_case_hw(eng, dev, &d_dec, 1.0f, 0.0f, 0, 1, tag);
            }
        }

        // 2. Ragged / non-multiple sequence lengths (prefill + decode + KV prefix).
        const uint32_t ragged_n[] = {1u, 7u, 17u, 31u, 33u, 63u, 65u, 129u,
                                     257u};
        for (size_t i = 0; i < sizeof ragged_n / sizeof ragged_n[0]; i++) {
            uint32_t n = ragged_n[i];
            bm_sdpa_desc d_nc = {1, 4, 2, n, n, 128, 1.0f / sqrtf(128.0f), 0,
                                 BM_SDPA_F16};
            bm_sdpa_desc d_ca = {1, 4, 2, n, n, 128, 1.0f / sqrtf(128.0f), 1,
                                 BM_SDPA_F16};
            char tag[96];
            snprintf(tag, sizeof tag, "ragged F16 D128 nc N=%u", n);
            run_case_hw(eng, dev, &d_nc, 1.0f, 0.0f, 0, n <= 65u, tag);
            snprintf(tag, sizeof tag, "ragged F16 D128 ca N=%u", n);
            run_case_hw(eng, dev, &d_ca, 1.0f, 0.0f, 0, n <= 65u, tag);
        }

        // Large ragged KV lengths: 1025 and 2049 (prefill & decode).
        bm_sdpa_desc ragged_big[] = {
            {1, 4, 2, 1, 1025, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
            {1, 8, 2, 1, 2049, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
            {1, 8, 2, 1, 1025, 64, 0.125f, 1, BM_SDPA_F16},
            {1, 4, 4, 65, 1025, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
            {1, 4, 2, 129, 2049, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
            {1, 4, 2, 17, 65, 64, 0.125f, 1, BM_SDPA_F16},
            {1, 4, 2, 17, 65, 128, 1.0f / sqrtf(128.0f), 0, BM_SDPA_F32},
            {1, 8, 2, 4, 513, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
        };
        for (size_t i = 0; i < sizeof ragged_big / sizeof ragged_big[0]; i++) {
            char tag[96];
            snprintf(tag, sizeof tag, "ragged_big[%zu] Nq=%u Nkv=%u D=%u ca=%d",
                     i, ragged_big[i].seq_q, ragged_big[i].seq_kv,
                     ragged_big[i].head_dim, ragged_big[i].causal);
            run_case_hw(eng, dev, &ragged_big[i], 1.0f, 0.0f, 0,
                        ragged_big[i].seq_q <= 17u, tag);
        }

        // 3. GQA ratios 1, 2, 4, 8 and batch 1, 2, 3 (plus odd ratio 3:1).
        bm_sdpa_desc gqa_batch[] = {
            {2, 8, 8, 33, 33, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
            {2, 8, 4, 33, 65, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
            {3, 8, 2, 17, 33, 64, 0.125f, 1, BM_SDPA_F16},
            {2, 8, 1, 33, 33, 128, 1.0f / sqrtf(128.0f), 0, BM_SDPA_F16},
            {2, 8, 1, 1, 513, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
            {3, 6, 2, 1, 257, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
            {2, 8, 2, 33, 33, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F32},
            {2, 8, 2, 33, 33, 64, 0.125f, 1, BM_SDPA_BF16},
        };
        for (size_t i = 0; i < sizeof gqa_batch / sizeof gqa_batch[0]; i++) {
            char tag[96];
            snprintf(tag, sizeof tag, "gqa_batch[%zu] B=%u Hq=%u Hkv=%u", i,
                     gqa_batch[i].batch, gqa_batch[i].heads_q,
                     gqa_batch[i].heads_kv);
            run_case_hw(eng, dev, &gqa_batch[i], 1.0f, 0.0f, 0, 1, tag);
        }

        // 4. Numerical stress: large logits (+/- 40 forcing O_acc rescale),
        //    all-zero inputs, negative-only inputs, and causal row-0 check.
        for (int ti = 0; ti < 3; ti++) {
            bm_sdpa_desc stress_pf = {1, 2, 2, 96, 128, 128,
                                      1.0f / sqrtf(128.0f), 0, dtypes[ti]};
            bm_sdpa_desc stress_ca = {1, 2, 2, 96, 96, 64, 0.125f, 1,
                                      dtypes[ti]};
            bm_sdpa_desc stress_dec = {1, 4, 1, 1, 256, 128,
                                       1.0f / sqrtf(128.0f), 1, dtypes[ti]};
            char tag[96];
            snprintf(tag, sizeof tag, "stress_large_logit pf dtype=%d",
                     (int)dtypes[ti]);
            run_case_hw(eng, dev, &stress_pf, 0.0f, 0.0f, 1, 1, tag);
            snprintf(tag, sizeof tag, "stress_large_logit ca dtype=%d",
                     (int)dtypes[ti]);
            run_case_hw(eng, dev, &stress_ca, 0.0f, 0.0f, 1, 1, tag);
            snprintf(tag, sizeof tag, "stress_large_logit dec dtype=%d",
                     (int)dtypes[ti]);
            run_case_hw(eng, dev, &stress_dec, 0.0f, 0.0f, 1, 1, tag);
        }

        // All-zero and all-negative inputs.
        bm_sdpa_desc z_desc = {1, 4, 2, 33, 65, 128, 1.0f / sqrtf(128.0f), 1,
                               BM_SDPA_F16};
        run_case_hw(eng, dev, &z_desc, 0.0f, 0.0f, 0, 1, "all_zero_ca");
        run_case_hw(eng, dev, &z_desc, 0.5f, -1.5f, 0, 1, "all_negative_ca");
        bm_sdpa_desc z_dec = {1, 4, 2, 1, 129, 128, 1.0f / sqrtf(128.0f), 1,
                              BM_SDPA_F16};
        run_case_hw(eng, dev, &z_dec, 0.0f, 0.0f, 0, 1, "all_zero_dec");
        run_case_hw(eng, dev, &z_dec, 0.5f, -1.5f, 0, 1, "all_negative_dec");

        // Explicit causal row-0 check (seq_q == seq_kv: row 0 sees only key 0,
        // so O[0] must match V[0] closely).
        {
            bm_sdpa_desc r0 = {1, 2, 2, 64, 64, 128, 1.0f / sqrtf(128.0f), 1,
                               BM_SDPA_F16};
            bm_sdpa_plan plan;
            CHECK(bm_sdpa_plan_make(&r0, &plan) == BM_OK);
            id<MTLBuffer> bq =
                [dev newBufferWithLength:plan.q_bytes
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bk =
                [dev newBufferWithLength:plan.kv_bytes
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv =
                [dev newBufferWithLength:plan.kv_bytes
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo =
                [dev newBufferWithLength:plan.o_bytes
                                 options:MTLResourceStorageModeShared];
            fill_pattern(r0.dtype, bq.contents, plan.q_bytes / 2, 0xaaaau, 1.0f,
                         0.0f);
            fill_pattern(r0.dtype, bk.contents, plan.kv_bytes / 2, 0xbbbbu,
                         1.0f, 0.0f);
            fill_pattern(r0.dtype, bv.contents, plan.kv_bytes / 2, 0xccccu,
                         1.0f, 0.0f);
            CHECK(bm_sdpa_run(eng, &r0, (__bridge void *)bq,
                              (__bridge void *)bk, (__bridge void *)bv,
                              (__bridge void *)bo, NULL) == BM_OK);
            for (uint32_t hi = 0; hi < r0.heads_q; hi++) {
                size_t off = (size_t)hi * r0.seq_q * r0.head_dim;
                for (uint32_t c = 0; c < r0.head_dim; c++) {
                    double got = load_elem(r0.dtype, bo.contents, off + c);
                    double want = load_elem(r0.dtype, bv.contents, off + c);
                    CHECK(fabs(got - want) <= 2e-3);
                }
            }
        }

        // 5. Direct parity vs Apple MPSGraph scaledDotProductAttention.
        bm_sdpa_desc mps_cases[] = {
            {1, 4, 4, 128, 128, 64, 0.125f, 0, BM_SDPA_F16},
            {1, 4, 4, 128, 128, 128, 1.0f / sqrtf(128.0f), 0, BM_SDPA_F16},
            {1, 4, 4, 128, 128, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
            {1, 8, 2, 129, 129, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
            {1, 8, 2, 1, 1025, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F16},
            {1, 4, 4, 65, 65, 128, 1.0f / sqrtf(128.0f), 1, BM_SDPA_F32},
            {1, 4, 4, 65, 65, 128, 1.0f / sqrtf(128.0f), 0, BM_SDPA_BF16},
        };
        for (size_t i = 0; i < sizeof mps_cases / sizeof mps_cases[0]; i++) {
            char tag[96];
            snprintf(tag, sizeof tag, "mpsgraph_parity[%zu]", i);
            check_mpsgraph_parity(eng, dev, queue, &mps_cases[i], tag);
        }

        // 6. Buffer-length boundary rejection on Q, K, V, and O.
        {
            bm_sdpa_desc bd = {1, 4, 2, 32, 64, 64, 0.125f, 0, BM_SDPA_F16};
            bm_sdpa_plan plan;
            CHECK(bm_sdpa_plan_make(&bd, &plan) == BM_OK);
            id<MTLBuffer> ok_q =
                [dev newBufferWithLength:plan.q_bytes
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ok_kv =
                [dev newBufferWithLength:plan.kv_bytes
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> short_q =
                [dev newBufferWithLength:plan.q_bytes - 2u
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> short_kv =
                [dev newBufferWithLength:plan.kv_bytes - 2u
                                 options:MTLResourceStorageModeShared];
            CHECK(bm_sdpa_run(eng, &bd, (__bridge void *)short_q,
                              (__bridge void *)ok_kv, (__bridge void *)ok_kv,
                              (__bridge void *)ok_q, NULL) == BM_ERR_ARG);
            CHECK(bm_sdpa_run(eng, &bd, (__bridge void *)ok_q,
                              (__bridge void *)short_kv, (__bridge void *)ok_kv,
                              (__bridge void *)ok_q, NULL) == BM_ERR_ARG);
            CHECK(bm_sdpa_run(eng, &bd, (__bridge void *)ok_q,
                              (__bridge void *)ok_kv, (__bridge void *)short_kv,
                              (__bridge void *)ok_q, NULL) == BM_ERR_ARG);
            CHECK(bm_sdpa_run(eng, &bd, (__bridge void *)ok_q,
                              (__bridge void *)ok_kv, (__bridge void *)ok_kv,
                              (__bridge void *)short_q, NULL) == BM_ERR_ARG);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            CHECK(bm_sdpa_encode(eng, (__bridge void *)cb, &bd,
                                 (__bridge void *)short_q,
                                 (__bridge void *)ok_kv, (__bridge void *)ok_kv,
                                 (__bridge void *)ok_q) == BM_ERR_ARG);
            // Strided buffer-length rejection: contiguous-sized K/V must fail
            // when kv_stride > seq_kv.
            CHECK(bm_sdpa_run_strided(eng, &bd, 128u, (__bridge void *)ok_q,
                                      (__bridge void *)ok_kv,
                                      (__bridge void *)ok_kv,
                                      (__bridge void *)ok_q,
                                      NULL) == BM_ERR_ARG);
            CHECK(bm_sdpa_encode_strided(eng, (__bridge void *)cb, &bd, 128u,
                                         (__bridge void *)ok_q,
                                         (__bridge void *)ok_kv,
                                         (__bridge void *)ok_kv,
                                         (__bridge void *)ok_q) == BM_ERR_ARG);
            CHECK(bm_sdpa_run_strided(eng, &bd, bd.seq_kv - 1u,
                                      (__bridge void *)ok_q,
                                      (__bridge void *)ok_kv,
                                      (__bridge void *)ok_kv,
                                      (__bridge void *)ok_q,
                                      NULL) == BM_ERR_ARG);
        }

        // 7. Zero-copy strided KV-cache parity with NaN-poisoned gap
        //    [seq_kv, kv_stride) across all 3 dtypes, D=64/128, prefill
        //    (causal & non-causal, GQA & batch>1) and split-KV decode.
        for (int ti = 0; ti < 3; ti++) {
            for (int di = 0; di < 2; di++) {
                uint32_t D = dims[di];
                float sc = 1.0f / sqrtf((float)D);
                bm_sdpa_desc sp_nc = {2, 8, 2, 33, 65, D, sc, 0, dtypes[ti]};
                bm_sdpa_desc sp_ca = {2, 8, 2, 33, 65, D, sc, 1, dtypes[ti]};
                bm_sdpa_desc sp_dec = {2, 8, 2, 1, 65, D, sc, 1, dtypes[ti]};
                char tag[96];
                snprintf(tag, sizeof tag, "strided dtype=%d D=%u nc 65/256",
                         (int)dtypes[ti], D);
                run_case_strided_hw(eng, dev, &sp_nc, 256u, 1, tag);
                snprintf(tag, sizeof tag, "strided dtype=%d D=%u ca 65/256",
                         (int)dtypes[ti], D);
                run_case_strided_hw(eng, dev, &sp_ca, 256u, 1, tag);
                snprintf(tag, sizeof tag, "strided dtype=%d D=%u dec 65/256",
                         (int)dtypes[ti], D);
                run_case_strided_hw(eng, dev, &sp_dec, 256u, 1, tag);
            }
        }
        // Long split-KV decode strided cases + kv_stride == 0 / == seq_kv.
        const uint32_t dec_nkv[] = {17u, 65u, 513u, 1025u};
        for (size_t i = 0; i < sizeof dec_nkv / sizeof dec_nkv[0]; i++) {
            bm_sdpa_desc sd = {1, 8, 2, 1, dec_nkv[i], 128,
                               1.0f / sqrtf(128.0f), 1, BM_SDPA_F16};
            char tag[96];
            snprintf(tag, sizeof tag, "strided dec F16 Nkv=%u/2048",
                     dec_nkv[i]);
            run_case_strided_hw(eng, dev, &sd, 2048u, 1, tag);
        }
        {
            bm_sdpa_desc sd0 = {1, 8, 2, 17, 65, 128, 1.0f / sqrtf(128.0f), 1,
                                BM_SDPA_F16};
            run_case_strided_hw(eng, dev, &sd0, 0u, 1, "strided stride=0");
            run_case_strided_hw(eng, dev, &sd0, sd0.seq_kv, 1,
                                "strided stride=seq_kv");
        }

        test_paged_hw(eng, dev, queue);

        bm_sdpa_free(eng);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        test_hw();
    } else {
        test_plan_and_validation();
        test_paged_plan_and_quant();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
