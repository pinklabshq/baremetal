// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gemm_plan.h"
#include "gpu_gemm.h"
#include "sgemm_hetero.h"

#include <baremetal/sme.h>

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

#define POISON_I32 ((int32_t)0xdeadbeef)

static uint32_t next_word(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void fill_full_i8(int8_t *dst, size_t count, uint32_t seed)
{
    uint32_t state = seed | 1u;
    for (size_t i = 0; i < count; i++) {
        dst[i] = (int8_t)(next_word(&state) & 0xffu);
    }
}

static void fill_mps_exact_i8(int8_t *dst, size_t count, uint32_t seed)
{
    uint32_t state = seed | 1u;
    for (size_t i = 0; i < count; i++) {
        dst[i] = (int8_t)((int)(next_word(&state) & 31u) - 16);
    }
}

static void test_planner_no_gpu(void)
{
    CHECK(bm_gemm_dtype_bytes(BM_GEMM_F32) == 4u);
    CHECK(bm_gemm_dtype_bytes(BM_GEMM_F16) == 2u);
    CHECK(bm_gemm_dtype_bytes(BM_GEMM_BF16) == 2u);
    CHECK(bm_gemm_dtype_bytes(BM_GEMM_I8_I32) == 1u);
    CHECK(bm_gemm_dtype_bytes(BM_GEMM_I8_F32) == 1u);
    CHECK(bm_gemm_dtype_bytes((bm_gemm_dtype)99) == 0u);

    CHECK(bm_gemm_dtype_out_bytes(BM_GEMM_F32) == 4u);
    CHECK(bm_gemm_dtype_out_bytes(BM_GEMM_F16) == 2u);
    CHECK(bm_gemm_dtype_out_bytes(BM_GEMM_BF16) == 2u);
    CHECK(bm_gemm_dtype_out_bytes(BM_GEMM_I8_I32) == 4u);
    CHECK(bm_gemm_dtype_out_bytes(BM_GEMM_I8_F32) == 4u);
    CHECK(bm_gemm_dtype_out_bytes((bm_gemm_dtype)99) == 0u);

    bm_gemm_tile t64 = {64, 64, 16, 2, 2, 8, 4, 2};
    CHECK(bm_gemm_tile_check(&t64, 1u) == BM_OK);
    CHECK(bm_gemm_tile_memory(&t64, 1u) == bm_gemm_tile_memory(&t64, 2u));
    CHECK(bm_gemm_tile_memory(&t64, 1u) == (64u * 24u + 16u * 72u) * 2u * 2u);
    bm_gemm_tile deep = {64, 64, 64, 2, 2, 4, 1, 2};
    CHECK(bm_gemm_tile_check(&deep, 1u) == BM_ERR_ARG);
    deep.stages = 1;
    CHECK(bm_gemm_tile_check(&deep, 1u) == BM_OK);
    CHECK(bm_gemm_small_applies(64, 64, 64, 1u) == 0);

    static const uint64_t shapes[][3] = {
        {1, 1, 1},          {7, 9, 13},         {17, 31, 33},
        {63, 65, 127},      {129, 257, 513},    {256, 256, 256},
        {512, 512, 512},    {513, 513, 1025},   {1024, 1024, 1024},
        {2048, 2048, 2048}, {4096, 4096, 4096}, {4097, 4097, 4097},
        {4096, 4096, 128},  {16, 4096, 4096},   {8192, 1024, 8192},
    };
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
        uint64_t m = shapes[s][0], n = shapes[s][1], k = shapes[s][2];
        bm_gemm_tile tile = bm_gemm_choose(m, n, k, 1u);
        CHECK(bm_gemm_tile_check(&tile, 1u) == BM_OK);
        bm_gemm_plan plan;
        CHECK(bm_gemm_plan_make(m, n, k, &tile, 1u, &plan) == BM_OK);
        CHECK(plan.pass_count >= 1 && plan.small == 0);
        for (uint32_t p = 0; p < plan.pass_count; p++) {
            unsigned v_plain = bm_gemm_pass_variant(&plan, &plan.passes[p]);
            unsigned v_f32 =
                bm_gemm_pass_variant_dtype(&plan, &plan.passes[p], BM_GEMM_F32);
            unsigned v_f16 =
                bm_gemm_pass_variant_dtype(&plan, &plan.passes[p], BM_GEMM_F16);
            unsigned v_bf16 = bm_gemm_pass_variant_dtype(
                &plan, &plan.passes[p], BM_GEMM_BF16);
            CHECK(v_f32 == v_plain && v_f16 == v_plain && v_bf16 == v_plain);
            unsigned v_i32 = bm_gemm_pass_variant_dtype(&plan, &plan.passes[p],
                                                        BM_GEMM_I8_I32);
            unsigned v_if32 = bm_gemm_pass_variant_dtype(&plan, &plan.passes[p],
                                                         BM_GEMM_I8_F32);
            CHECK(v_i32 == v_if32);
            uint32_t bk = plan.passes[p].tile.bk;
            uint32_t chunk_k = (1024u / bk) * bk;
            if (plan.splits <= 1) {
                CHECK(((v_i32 & BM_GEMM_I8_NOCHUNK) != 0) == (k <= chunk_k));
            }
        }
        bm_gemm_plan cover;
        CHECK(bm_gemm_plan_cover(m, n, k, &tile, 1u, &cover) == BM_OK);
        CHECK(cover.pass_count == 1 && cover.splits == 1);
    }

    // Confirm F32, F16, and BF16 planner outputs remain invariant on canonical
    // shapes.
    bm_gemm_tile f32_4096 = bm_gemm_choose(4096, 4096, 4096, 4u);
    CHECK(f32_4096.bm == 64 && f32_4096.bn == 64 && f32_4096.bk == 16 &&
          f32_4096.pad == 4 && f32_4096.stages == 2);
    bm_gemm_tile f16_4096 = bm_gemm_choose(4096, 4096, 4096, 2u);
    CHECK(f16_4096.bm == 64 && f16_4096.bn == 64 && f16_4096.bk == 16 &&
          f16_4096.pad == 8 && f16_4096.stages == 2);
    bm_gemm_tile f16_512 = bm_gemm_choose(512, 512, 512, 2u);
    CHECK(f16_512.bm == 32 && f16_512.bn == 32 && f16_512.bk == 32 &&
          f16_512.pad == 8 && f16_512.stages == 2);
    bm_gemm_tile f16_4097 = bm_gemm_choose(4097, 4097, 4097, 2u);
    CHECK(f16_4097.bm == 64 && f16_4097.bn == 64 && f16_4097.bk == 16 &&
          f16_4097.pad == 4);
    bm_gemm_plan p4097;
    CHECK(bm_gemm_plan_make(4097, 4097, 4097, &f16_4097, 2u, &p4097) == BM_OK);
    CHECK(p4097.pass_count == 3 && p4097.concurrent == 1 && p4097.splits == 1);
}

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;

static id<MTLBuffer> shared_bytes(size_t bytes)
{
    return [device newBufferWithLength:bytes > 0 ? bytes : 4
                               options:MTLResourceStorageModeShared];
}

static bm_status reference_i8_i32(void *ctx, uint32_t rows, uint32_t n,
                                  uint32_t k, const int8_t *a, const int8_t *b,
                                  int32_t *c)
{
    (void)ctx;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t j = 0; j < n; j++) {
            uint32_t sum = 0;
            for (uint32_t p = 0; p < k; p++) {
                int32_t prod =
                    (int32_t)a[(size_t)r * k + p] * (int32_t)b[(size_t)p * n + j];
                sum += (uint32_t)prod;
            }
            c[(size_t)r * n + j] = (int32_t)sum;
        }
    }
    return BM_OK;
}

static bm_status reference_i8_f32(void *ctx, uint32_t rows, uint32_t n,
                                  uint32_t k, const int8_t *a, const int8_t *b,
                                  float *c)
{
    (void)ctx;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t j = 0; j < n; j++) {
            uint32_t sum = 0;
            for (uint32_t p = 0; p < k; p++) {
                int32_t prod =
                    (int32_t)a[(size_t)r * k + p] * (int32_t)b[(size_t)p * n + j];
                sum += (uint32_t)prod;
            }
            c[(size_t)r * n + j] = (float)(int32_t)sum;
        }
    }
    return BM_OK;
}

static void run_gpu_standalone(uint32_t m, uint32_t n, uint32_t k,
                               const bm_gemm_tile *tile_opt,
                               uint32_t force_splits, int force_chunked,
                               int adversarial, const char *label)
{
    id<MTLBuffer> a = shared_bytes((size_t)m * k);
    id<MTLBuffer> b = shared_bytes((size_t)k * n);
    id<MTLBuffer> ci = shared_bytes((size_t)m * n * sizeof(int32_t));
    id<MTLBuffer> cf = shared_bytes((size_t)m * n * sizeof(float));
    int32_t *ref = malloc((size_t)m * n * sizeof(int32_t));
    CHECK(a != nil && b != nil && ci != nil && cf != nil && ref != NULL);
    if (a == nil || b == nil || ci == nil || cf == nil || ref == NULL) {
        free(ref);
        return;
    }

    int8_t *ap = a.contents;
    int8_t *bp = b.contents;
    if (adversarial) {
        memset(ap, (uint8_t)(int8_t)-128, (size_t)m * k);
        memset(bp, (uint8_t)(int8_t)-128, (size_t)k * n);
        // Row 1 col 1 hits (k - 1) * 16384 + 1 (odd near/past 2^24).
        if (m > 1 && n > 1) {
            ap[(size_t)1 * k + 0] = 1;
            bp[0 * n + 1] = 1;
        }
        // Row 2 col 2 tests 0 * (-1) == +0.0f (never -0.0f).
        if (m > 2 && n > 2) {
            memset(ap + (size_t)2 * k, 0, k);
            for (uint32_t p = 0; p < k; p++) {
                bp[(size_t)p * n + 2] = -1;
            }
        }
        // Row 3 col 3 tests multi-chunk canceling past 2^24 back to +1.
        if (m > 3 && n > 3 && k >= 2049) {
            memset(ap + (size_t)3 * k, 0, k);
            memset(ap + (size_t)3 * k, (uint8_t)(int8_t)-128, 1024);
            ap[(size_t)3 * k + 1024] = 1;
            memset(ap + (size_t)3 * k + 1025, 127, 1024);
            for (uint32_t p = 0; p < 1024; p++) {
                bp[(size_t)p * n + 3] = -128;
            }
            bp[(size_t)1024 * n + 3] = 1;
            for (uint32_t p = 1025; p < 2049; p++) {
                bp[(size_t)p * n + 3] = -128;
            }
        }
    } else {
        fill_full_i8(ap, (size_t)m * k, 0x9e3779b9u ^ (m * 31u + k));
        fill_full_i8(bp, (size_t)k * n, 0x2545f491u ^ (n * 17u + k));
    }
    reference_i8_i32(NULL, m, n, k, ap, bp, ref);

    int32_t *cip = ci.contents;
    float *cfp = cf.contents;
    for (size_t i = 0; i < (size_t)m * n; i++) {
        cip[i] = POISON_I32;
        cfp[i] = NAN;
    }

    uint32_t saved_splits = bm_gemm_splits_get();
    if (force_splits > 0) {
        bm_gemm_splits_set(force_splits);
    }
    bm_gemm_tile tile =
        tile_opt != NULL ? *tile_opt : bm_gemm_choose(m, n, k, 1u);
    bm_gemm_plan plan;
    CHECK(bm_gemm_plan_make(m, n, k, &tile, 1u, &plan) == BM_OK);
    if (force_splits > 1) {
        CHECK(plan.splits == force_splits);
    }

    char message[256] = "";
    const bm_gemm_dtype dtypes[2] = {BM_GEMM_I8_I32, BM_GEMM_I8_F32};
    id<MTLBuffer> outs[2] = {ci, cf};
    for (int d = 0; d < 2; d++) {
        id<MTLComputePipelineState> pipelines[BM_GEMM_PASS_MAX] = {nil};
        for (uint32_t p = 0; p < plan.pass_count; p++) {
            unsigned variant =
                force_chunked
                    ? bm_gemm_pass_variant(&plan, &plan.passes[p])
                    : bm_gemm_pass_variant_dtype(&plan, &plan.passes[p],
                                                 dtypes[d]);
            pipelines[p] = bm_gemm_pipeline_dtype(
                device, &plan.passes[p].tile, dtypes[d], variant, message,
                sizeof message);
            if (pipelines[p] == nil) {
                fprintf(stderr, "%s dtype=%d: %s\n", label, (int)dtypes[d],
                        message);
            }
            CHECK(pipelines[p] != nil);
        }
        id<MTLComputePipelineState> reduce = nil;
        id<MTLBuffer> scratch = nil;
        size_t scratch_bytes = bm_gemm_scratch_bytes(&plan);
        if (scratch_bytes > 0) {
            reduce = bm_gemm_reduce_pipeline_dtype(device, dtypes[d], message,
                                                   sizeof message);
            CHECK(reduce != nil);
            scratch = [device newBufferWithLength:scratch_bytes
                                          options:MTLResourceStorageModePrivate];
            CHECK(scratch != nil);
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            plan.concurrent
                ? [cb computeCommandEncoderWithDispatchType:
                          MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
        bm_gemm_encode_split(enc, pipelines, reduce, &plan, a, b, outs[d],
                             scratch);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }
    bm_gemm_splits_set(saved_splits);

    uint64_t diff_i = 0, diff_f = 0;
    size_t first_i = 0, first_f = 0;
    for (size_t i = 0; i < (size_t)m * n; i++) {
        if (cip[i] != ref[i]) {
            if (diff_i == 0) {
                first_i = i;
            }
            diff_i++;
        }
        float wf = (float)ref[i];
        if (memcmp(&cfp[i], &wf, sizeof(float)) != 0) {
            if (diff_f == 0) {
                first_f = i;
            }
            diff_f++;
        }
    }
    if (diff_i != 0) {
        fprintf(stderr,
                "%s %ux%ux%u i32: %llu diffs, first (%zu,%zu) got=%d want=%d\n",
                label, m, n, k, (unsigned long long)diff_i, first_i / n,
                first_i % n, cip[first_i], ref[first_i]);
    }
    if (diff_f != 0) {
        fprintf(stderr,
                "%s %ux%ux%u f32: %llu diffs, first (%zu,%zu) got=%.9g "
                "want=%.9g (i32=%d)\n",
                label, m, n, k, (unsigned long long)diff_f, first_f / n,
                first_f % n, (double)cfp[first_f], (double)(float)ref[first_f],
                ref[first_f]);
    }
    CHECK(diff_i == 0);
    CHECK(diff_f == 0);
    free(ref);
}

typedef struct i8buffers {
    id<MTLBuffer> a;
    id<MTLBuffer> b;
    id<MTLBuffer> ci;
    id<MTLBuffer> cf;
    int32_t *ref_i;
    float *ref_f;
    uint32_t m;
    uint32_t n;
    uint32_t k;
} i8buffers;

static int set_up_i8(i8buffers *buf, uint32_t m, uint32_t n, uint32_t k,
                     int all_min128)
{
    buf->a = nil;
    buf->b = nil;
    buf->ci = nil;
    buf->cf = nil;
    buf->ref_i = NULL;
    buf->ref_f = NULL;
    buf->m = m;
    buf->n = n;
    buf->k = k;
    buf->a = shared_bytes((size_t)m * k);
    buf->b = shared_bytes((size_t)k * n);
    buf->ci = shared_bytes((size_t)m * n * sizeof(int32_t));
    buf->cf = shared_bytes((size_t)m * n * sizeof(float));
    buf->ref_i = malloc((size_t)m * n * sizeof(int32_t));
    buf->ref_f = malloc((size_t)m * n * sizeof(float));
    if (buf->a == nil || buf->b == nil || buf->ci == nil || buf->cf == nil ||
        buf->ref_i == NULL || buf->ref_f == NULL) {
        return 0;
    }
    if (all_min128) {
        memset(buf->a.contents, (uint8_t)(int8_t)-128, (size_t)m * k);
        memset(buf->b.contents, (uint8_t)(int8_t)-128, (size_t)k * n);
        if (m > 1 && n > 1) {
            ((int8_t *)buf->a.contents)[k] = 1;
            ((int8_t *)buf->b.contents)[1] = 1;
        }
    } else {
        fill_full_i8(buf->a.contents, (size_t)m * k, 0x9e3779b9u ^ (m + k));
        fill_full_i8(buf->b.contents, (size_t)k * n, 0x2545f491u ^ (n + k));
    }
    reference_i8_i32(NULL, m, n, k, buf->a.contents, buf->b.contents,
                     buf->ref_i);
    for (size_t i = 0; i < (size_t)m * n; i++) {
        buf->ref_f[i] = (float)buf->ref_i[i];
    }
    return 1;
}

static void tear_down_i8(i8buffers *buf)
{
    free(buf->ref_i);
    free(buf->ref_f);
    buf->ref_i = NULL;
    buf->ref_f = NULL;
    buf->a = nil;
    buf->b = nil;
    buf->ci = nil;
    buf->cf = nil;
}

static void poison_i8(const i8buffers *buf)
{
    int32_t *ci = buf->ci.contents;
    float *cf = buf->cf.contents;
    size_t count = (size_t)buf->m * buf->n;
    for (size_t i = 0; i < count; i++) {
        ci[i] = POISON_I32;
        cf[i] = NAN;
    }
}

static void compare_i8(const i8buffers *buf, int is_f32, const char *what,
                       uint32_t gpu_rows)
{
    size_t count = (size_t)buf->m * buf->n;
    uint64_t differ = 0;
    size_t first = 0;
    if (!is_f32) {
        const int32_t *got = buf->ci.contents;
        for (size_t i = 0; i < count; i++) {
            if (got[i] != buf->ref_i[i]) {
                if (differ == 0) {
                    first = i;
                }
                differ++;
            }
        }
        if (differ != 0) {
            fprintf(stderr,
                    "%s i32 %ux%ux%u gpu_rows=%u: %llu diffs, first (%zu,%zu) "
                    "got=%d want=%d\n",
                    what, buf->m, buf->n, buf->k, gpu_rows,
                    (unsigned long long)differ, first / buf->n, first % buf->n,
                    got[first], buf->ref_i[first]);
        }
    } else {
        const float *got = buf->cf.contents;
        for (size_t i = 0; i < count; i++) {
            if (memcmp(&got[i], &buf->ref_f[i], sizeof(float)) != 0) {
                if (differ == 0) {
                    first = i;
                }
                differ++;
            }
        }
        if (differ != 0) {
            fprintf(stderr,
                    "%s f32 %ux%ux%u gpu_rows=%u: %llu diffs, first (%zu,%zu) "
                    "got=%.9g want=%.9g\n",
                    what, buf->m, buf->n, buf->k, gpu_rows,
                    (unsigned long long)differ, first / buf->n, first % buf->n,
                    (double)got[first], (double)buf->ref_f[first]);
        }
    }
    CHECK(differ == 0);
}

static void call_and_compare_i8(i8buffers *buf, bm_hetero *h_i32,
                                bm_hetero *h_f32, uint32_t gpu_rows,
                                const char *what)
{
    poison_i8(buf);
    bm_hetero_call ci = {0}, cf = {0};
    bm_status si =
        bm_igemm_hetero(h_i32, buf->a, buf->b, buf->ci, gpu_rows, &ci);
    bm_status sf =
        bm_igemm_f32_hetero(h_f32, buf->a, buf->b, buf->cf, gpu_rows, &cf);
    CHECK(si == BM_OK && sf == BM_OK);
    CHECK(ci.gpu_rows + ci.cpu_rows == buf->m);
    CHECK(cf.gpu_rows + cf.cpu_rows == buf->m);
    if (si == BM_OK) {
        compare_i8(buf, 0, what, ci.gpu_rows);
    }
    if (sf == BM_OK) {
        compare_i8(buf, 1, what, cf.gpu_rows);
    }
}

static void test_hetero_shape(uint32_t m, uint32_t n, uint32_t k,
                              const bm_gemm_tile *tile,
                              bm_hetero_cpu_igemm cpu_i32,
                              bm_hetero_cpu_igemm_f32 cpu_f32, void *ctx,
                              int all_min128, const char *label)
{
    i8buffers buf;
    if (!set_up_i8(&buf, m, n, k, all_min128)) {
        CHECK(!"cannot allocate i8 buffers");
        tear_down_i8(&buf);
        return;
    }
    bm_hetero *h_i32 = NULL, *h_f32 = NULL;
    char msg[256] = "";
    bm_status s1 = bm_hetero_create_i8_i32(device, queue, m, n, k, tile,
                                           cpu_i32, ctx, &h_i32, msg,
                                           sizeof msg);
    bm_status s2 = bm_hetero_create_i8_f32(device, queue, m, n, k, tile,
                                           cpu_f32, ctx, &h_f32, msg,
                                           sizeof msg);
    if (s1 != BM_OK || s2 != BM_OK) {
        CHECK(!"cannot create i8 hetero engines");
        fprintf(stderr, "%s %ux%ux%u: %s\n", label, m, n, k, msg);
        bm_hetero_free(h_i32);
        bm_hetero_free(h_f32);
        tear_down_i8(&buf);
        return;
    }
    bm_gemm_tile active = bm_hetero_tile(h_i32);
    if (tile != NULL) {
        CHECK(memcmp(&active, tile, sizeof active) == 0);
    }
    call_and_compare_i8(&buf, h_i32, h_f32, m, label);
    call_and_compare_i8(&buf, h_i32, h_f32, 0, label);
    if (m > 64) {
        call_and_compare_i8(&buf, h_i32, h_f32, 64, label);
    }
    if (m > 97) {
        call_and_compare_i8(&buf, h_i32, h_f32, 97, label);
    }
    if (m > 1) {
        call_and_compare_i8(&buf, h_i32, h_f32, m - 1, label);
    }
    for (int i = 0; i < 6; i++) {
        uint32_t split = bm_hetero_split(h_i32);
        CHECK(split <= m);
        CHECK(split % active.bm == 0 || split == m);
        call_and_compare_i8(&buf, h_i32, h_f32, BM_HETERO_BALANCE, label);
    }
    CHECK(bm_hetero_gpu_rate(h_i32) > 0.0);
    CHECK(bm_hetero_cpu_rate(h_i32) > 0.0);
    CHECK(bm_hetero_gpu_rate(h_f32) > 0.0);
    CHECK(bm_hetero_cpu_rate(h_f32) > 0.0);
    bm_hetero_free(h_i32);
    bm_hetero_free(h_f32);
    tear_down_i8(&buf);
}

static void test_mps_parity_hetero(uint32_t m, uint32_t n, uint32_t k,
                                   uint32_t seed)
{
    @autoreleasepool {
        const NSUInteger ra =
            [MPSMatrixDescriptor rowBytesForColumns:k dataType:MPSDataTypeInt8];
        const NSUInteger rb =
            [MPSMatrixDescriptor rowBytesForColumns:n dataType:MPSDataTypeInt8];
        const NSUInteger rc =
            [MPSMatrixDescriptor rowBytesForColumns:n
                                           dataType:MPSDataTypeFloat32];
        id<MTLBuffer> a = shared_bytes((size_t)m * k);
        id<MTLBuffer> b = shared_bytes((size_t)k * n);
        id<MTLBuffer> cf = shared_bytes((size_t)m * n * sizeof(float));
        id<MTLBuffer> ma = shared_bytes((size_t)m * ra);
        id<MTLBuffer> mb = shared_bytes((size_t)k * rb);
        id<MTLBuffer> mc = shared_bytes((size_t)m * rc);
        CHECK(a != nil && b != nil && cf != nil && ma != nil && mb != nil &&
              mc != nil);
        if (a == nil || b == nil || cf == nil || ma == nil || mb == nil ||
            mc == nil) {
            return;
        }
        fill_mps_exact_i8(a.contents, (size_t)m * k, seed);
        fill_mps_exact_i8(b.contents, (size_t)k * n, seed ^ 0x55aau);
        memset(ma.contents, 0, (size_t)m * ra);
        memset(mb.contents, 0, (size_t)k * rb);
        memset(mc.contents, 0, (size_t)m * rc);
        for (uint32_t r = 0; r < m; r++) {
            memcpy((int8_t *)ma.contents + (size_t)r * ra,
                   (const int8_t *)a.contents + (size_t)r * k, k);
        }
        for (uint32_t r = 0; r < k; r++) {
            memcpy((int8_t *)mb.contents + (size_t)r * rb,
                   (const int8_t *)b.contents + (size_t)r * n, n);
        }

        MPSMatrix *L = [[MPSMatrix alloc]
            initWithBuffer:ma
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:m
                                                columns:k
                                               rowBytes:ra
                                               dataType:MPSDataTypeInt8]];
        MPSMatrix *R = [[MPSMatrix alloc]
            initWithBuffer:mb
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:k
                                                columns:n
                                               rowBytes:rb
                                               dataType:MPSDataTypeInt8]];
        MPSMatrix *D = [[MPSMatrix alloc]
            initWithBuffer:mc
                descriptor:[MPSMatrixDescriptor
                               matrixDescriptorWithRows:m
                                                columns:n
                                               rowBytes:rc
                                               dataType:MPSDataTypeFloat32]];
        MPSMatrixMultiplication *mm =
            [[MPSMatrixMultiplication alloc] initWithDevice:device
                                              transposeLeft:NO
                                             transposeRight:NO
                                                 resultRows:m
                                              resultColumns:n
                                            interiorColumns:k
                                                      alpha:1.0
                                                       beta:0.0];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        [mm encodeToCommandBuffer:cb leftMatrix:L rightMatrix:R resultMatrix:D];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);

        bm_hetero *h = NULL;
        char msg[256] = "";
        CHECK(bm_hetero_create_i8_f32(device, queue, m, n, k, NULL,
                                      bm_hetero_cpu_sme_i8_f32, NULL, &h, msg,
                                      sizeof msg) == BM_OK);
        if (h == NULL) {
            return;
        }
        const uint32_t splits[] = {m, 0, 97, BM_HETERO_BALANCE};
        for (size_t s = 0; s < sizeof splits / sizeof splits[0]; s++) {
            float *cp = cf.contents;
            for (size_t i = 0; i < (size_t)m * n; i++) {
                cp[i] = NAN;
            }
            CHECK(bm_igemm_f32_hetero(h, a, b, cf, splits[s], NULL) == BM_OK);
            uint64_t diff = 0;
            for (uint32_t r = 0; r < m; r++) {
                const float *mrow =
                    (const float *)((const uint8_t *)mc.contents +
                                    (size_t)r * rc);
                const float *orow = cp + (size_t)r * n;
                for (uint32_t j = 0; j < n; j++) {
                    diff += memcmp(&orow[j], &mrow[j], sizeof(float)) != 0;
                }
            }
            CHECK(diff == 0);
        }
        bm_hetero_free(h);
    }
}

static void test_hetero_arguments_i8(void)
{
    i8buffers buf;
    if (!set_up_i8(&buf, 128, 128, 64, 0)) {
        CHECK(!"cannot allocate i8 buffers");
        tear_down_i8(&buf);
        return;
    }
    bm_hetero *h_i32 = NULL, *h_f32 = NULL;
    char msg[256] = "";
    CHECK(bm_hetero_create_i8_i32(device, queue, 128, 128, 64, NULL,
                                  reference_i8_i32, NULL, NULL, msg,
                                  sizeof msg) == BM_ERR_ARG);
    CHECK(bm_hetero_create_i8_f32(device, queue, 128, 128, 64, NULL,
                                  reference_i8_f32, NULL, NULL, msg,
                                  sizeof msg) == BM_ERR_ARG);
    CHECK(bm_hetero_create_i8_i32(nil, queue, 128, 128, 64, NULL,
                                  reference_i8_i32, NULL, &h_i32, msg,
                                  sizeof msg) == BM_ERR_ARG);
    CHECK(bm_hetero_create_i8_f32(device, nil, 128, 128, 64, NULL,
                                  reference_i8_f32, NULL, &h_f32, msg,
                                  sizeof msg) == BM_ERR_ARG);
    CHECK(bm_hetero_create_i8_i32(device, queue, 128, 0, 64, NULL,
                                  reference_i8_i32, NULL, &h_i32, msg,
                                  sizeof msg) == BM_ERR_ARG);
    // Reject pad == 8 when k or n is not a multiple of 8.
    bm_gemm_tile pad8 = {64, 64, 16, 2, 2, 8, 1, 2};
    CHECK(bm_hetero_create_i8_i32(device, queue, 128, 129, 64, &pad8,
                                  reference_i8_i32, NULL, &h_i32, msg,
                                  sizeof msg) == BM_ERR_ARG);
    CHECK(bm_hetero_create_i8_f32(device, queue, 128, 128, 65, &pad8,
                                  reference_i8_f32, NULL, &h_f32, msg,
                                  sizeof msg) == BM_ERR_ARG);

    CHECK(bm_hetero_create_i8_i32(device, queue, 128, 128, 64, NULL,
                                  reference_i8_i32, NULL, &h_i32, msg,
                                  sizeof msg) == BM_OK);
    CHECK(bm_hetero_create_i8_f32(device, queue, 128, 128, 64, NULL,
                                  reference_i8_f32, NULL, &h_f32, msg,
                                  sizeof msg) == BM_OK);

    // Strict dtype mismatch checks in every direction.
    CHECK(bm_igemm_f32_hetero(h_i32, buf.a, buf.b, buf.cf, 0, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_sgemm_hetero(h_i32, buf.a, buf.b, buf.cf, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_hgemm_hetero(h_i32, buf.a, buf.b, buf.cf, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_bfgemm_hetero(h_i32, buf.a, buf.b, buf.cf, 0, NULL) == BM_ERR_ARG);

    CHECK(bm_igemm_hetero(h_f32, buf.a, buf.b, buf.ci, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_sgemm_hetero(h_f32, buf.a, buf.b, buf.cf, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_hgemm_hetero(h_f32, buf.a, buf.b, buf.cf, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_bfgemm_hetero(h_f32, buf.a, buf.b, buf.cf, 0, NULL) == BM_ERR_ARG);

    CHECK(bm_igemm_hetero(NULL, buf.a, buf.b, buf.ci, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_igemm_hetero(h_i32, nil, buf.b, buf.ci, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_igemm_hetero(h_i32, buf.a, buf.b, buf.ci, 129, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_igemm_f32_hetero(NULL, buf.a, buf.b, buf.cf, 0, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_igemm_f32_hetero(h_f32, buf.a, nil, buf.cf, 0, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_igemm_f32_hetero(h_f32, buf.a, buf.b, buf.cf, 129, NULL) ==
          BM_ERR_ARG);

    // Undersized output buffer (e.g. 1 byte/elem instead of 4 bytes/elem) is
    // rejected.
    id<MTLBuffer> tiny_c = shared_bytes((size_t)128 * 128 * 1);
    CHECK(tiny_c != nil);
    if (tiny_c != nil) {
        CHECK(bm_igemm_hetero(h_i32, buf.a, buf.b, tiny_c, 0, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_igemm_f32_hetero(h_f32, buf.a, buf.b, tiny_c, 128, NULL) ==
              BM_ERR_ARG);
    }

    // Private buffers rejected unconditionally on ALL splits.
    id<MTLBuffer> priv_a =
        [device newBufferWithLength:(size_t)128 * 64
                            options:MTLResourceStorageModePrivate];
    id<MTLBuffer> priv_b =
        [device newBufferWithLength:(size_t)64 * 128
                            options:MTLResourceStorageModePrivate];
    id<MTLBuffer> priv_c =
        [device newBufferWithLength:(size_t)128 * 128 * 4
                            options:MTLResourceStorageModePrivate];
    CHECK(priv_a != nil && priv_b != nil && priv_c != nil);
    if (priv_a != nil && priv_b != nil && priv_c != nil) {
        const uint32_t splits[] = {0, 64, 128, BM_HETERO_BALANCE};
        for (size_t i = 0; i < sizeof splits / sizeof splits[0]; i++) {
            CHECK(bm_igemm_hetero(h_i32, priv_a, buf.b, buf.ci, splits[i],
                                  NULL) == BM_ERR_ARG);
            CHECK(bm_igemm_hetero(h_i32, buf.a, priv_b, buf.ci, splits[i],
                                  NULL) == BM_ERR_ARG);
            CHECK(bm_igemm_hetero(h_i32, buf.a, buf.b, priv_c, splits[i],
                                  NULL) == BM_ERR_ARG);
            CHECK(bm_igemm_f32_hetero(h_f32, priv_a, buf.b, buf.cf, splits[i],
                                      NULL) == BM_ERR_ARG);
            CHECK(bm_igemm_f32_hetero(h_f32, buf.a, priv_b, buf.cf, splits[i],
                                      NULL) == BM_ERR_ARG);
            CHECK(bm_igemm_f32_hetero(h_f32, buf.a, buf.b, priv_c, splits[i],
                                      NULL) == BM_ERR_ARG);
        }
    }
    bm_hetero_free(h_i32);
    bm_hetero_free(h_f32);

    // Opposite direction: int8 runners rejected on F32, F16, and BF16 engines.
    bm_hetero *other = NULL;
    CHECK(bm_hetero_create(device, queue, 128, 128, 64, NULL, NULL, NULL,
                           &other, msg, sizeof msg) == BM_OK);
    CHECK(bm_igemm_hetero(other, buf.a, buf.b, buf.ci, 128, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_igemm_f32_hetero(other, buf.a, buf.b, buf.cf, 128, NULL) ==
          BM_ERR_ARG);
    bm_hetero_free(other);

    CHECK(bm_hetero_create_f16(device, queue, 128, 128, 64, NULL, NULL, NULL,
                               &other, msg, sizeof msg) == BM_OK);
    CHECK(bm_igemm_hetero(other, buf.a, buf.b, buf.ci, 128, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_igemm_f32_hetero(other, buf.a, buf.b, buf.cf, 128, NULL) ==
          BM_ERR_ARG);
    bm_hetero_free(other);

    CHECK(bm_hetero_create_bf16(device, queue, 128, 128, 64, NULL, NULL, NULL,
                                &other, msg, sizeof msg) == BM_OK);
    CHECK(bm_igemm_hetero(other, buf.a, buf.b, buf.ci, 128, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_igemm_f32_hetero(other, buf.a, buf.b, buf.cf, 128, NULL) ==
          BM_ERR_ARG);
    bm_hetero_free(other);

    // Null CPU half runs GPU-only, refuses balanced split, ignores wrong-dtype
    // setter, and succeeds once matching CPU half is attached.
    CHECK(bm_hetero_create_i8_i32(device, queue, 128, 128, 64, NULL, NULL, NULL,
                                  &h_i32, msg, sizeof msg) == BM_OK);
    CHECK(bm_hetero_create_i8_f32(device, queue, 128, 128, 64, NULL, NULL, NULL,
                                  &h_f32, msg, sizeof msg) == BM_OK);
    poison_i8(&buf);
    CHECK(bm_igemm_hetero(h_i32, buf.a, buf.b, buf.ci, 128, NULL) == BM_OK);
    CHECK(bm_igemm_f32_hetero(h_f32, buf.a, buf.b, buf.cf, 128, NULL) == BM_OK);
    compare_i8(&buf, 0, "null cpu", 128);
    compare_i8(&buf, 1, "null cpu", 128);
    CHECK(bm_igemm_hetero(h_i32, buf.a, buf.b, buf.ci, BM_HETERO_BALANCE,
                          NULL) == BM_ERR_ARG);
    CHECK(bm_igemm_f32_hetero(h_f32, buf.a, buf.b, buf.cf, BM_HETERO_BALANCE,
                              NULL) == BM_ERR_ARG);
    bm_hetero_set_cpu_i8_f32(h_i32, reference_i8_f32, NULL);
    bm_hetero_set_cpu_i8_i32(h_f32, reference_i8_i32, NULL);
    CHECK(bm_igemm_hetero(h_i32, buf.a, buf.b, buf.ci, BM_HETERO_BALANCE,
                          NULL) == BM_ERR_ARG);
    CHECK(bm_igemm_f32_hetero(h_f32, buf.a, buf.b, buf.cf, BM_HETERO_BALANCE,
                              NULL) == BM_ERR_ARG);
    bm_hetero_set_cpu_i8_i32(h_i32, reference_i8_i32, NULL);
    bm_hetero_set_cpu_i8_f32(h_f32, reference_i8_f32, NULL);
    call_and_compare_i8(&buf, h_i32, h_f32, BM_HETERO_BALANCE, "cpu attached");
    bm_hetero_free(h_i32);
    bm_hetero_free(h_f32);
    tear_down_i8(&buf);
}

static void test_hw(void)
{
    device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        fprintf(stderr, "this machine has no Metal device\n");
        failures++;
        return;
    }
    queue = [device newCommandQueue];
    if (queue == nil) {
        fprintf(stderr, "this machine has no Metal command queue\n");
        failures++;
        return;
    }
    @autoreleasepool {
        // Standalone Metal GPU BM_GEMM_I8_I32 & BM_GEMM_I8_F32 exactness across
        // small, non-multiple, odd, multi-pass concurrent, and chunk-boundary
        // shapes.
        static const uint32_t small_shapes[][3] = {
            {1, 1, 1},       {7, 9, 13},      {17, 31, 33},   {63, 65, 127},
            {129, 257, 513}, {256, 256, 256}, {513, 513, 1025},
            {552, 808, 552},
        };
        for (size_t s = 0; s < sizeof small_shapes / sizeof small_shapes[0];
             s++) {
            run_gpu_standalone(small_shapes[s][0], small_shapes[s][1],
                               small_shapes[s][2], NULL, 0, 0, 0,
                               "gpu i8 general");
        }
        // Exercise forced chunked path on <= 1024 shapes (variant without
        // BM_GEMM_I8_NOCHUNK).
        run_gpu_standalone(65, 67, 1024, NULL, 0, 1, 1, "gpu i8 forced chunk");

        // Adversarial full-range [-128, 127] and all -128 * -128 across chunk
        // boundaries k = 1024, 1025, 2048, 4096, 8192.
        static const uint32_t adv_ks[] = {1024, 1025, 2048, 4096, 8192};
        for (size_t i = 0; i < sizeof adv_ks / sizeof adv_ks[0]; i++) {
            run_gpu_standalone(65, 67, adv_ks[i], NULL, 0, 0, 1,
                               "gpu i8 adv -128x-128");
            run_gpu_standalone(64, 64, adv_ks[i], NULL, 0, 0, 0,
                               "gpu i8 adv random");
        }
        // Custom bk = 24 tile (does not divide 1024 -> CHUNK_K = 1008): pad = 4
        // on unaligned 65x67x2049 and pad = 8 on 8-aligned 64x64x2048.
        bm_gemm_tile bk24_unaligned = {32, 32, 24, 2, 2, 4, 1, 2};
        run_gpu_standalone(65, 67, 2049, &bk24_unaligned, 0, 0, 1,
                           "gpu i8 bk24 unaligned adv");
        bm_gemm_tile bk24_aligned = {32, 32, 24, 2, 2, 8, 1, 2};
        run_gpu_standalone(64, 64, 2048, &bk24_aligned, 0, 0, 1,
                           "gpu i8 bk24 aligned adv");

        // Split-K (splits = 2, 4, 8) covering both <= 1024 and > 1024 slices
        // (including all -128 * -128 at k = 4096 with splits = 2 -> 2048-deep
        // slices that chunk-flush before reduction) and empty slices.
        run_gpu_standalone(65, 67, 1025, NULL, 2, 0, 1, "gpu i8 splitk2");
        run_gpu_standalone(65, 67, 4096, NULL, 2, 0, 1, "gpu i8 splitk2 4096");
        run_gpu_standalone(65, 67, 4096, NULL, 4, 0, 1, "gpu i8 splitk4 4096");
        run_gpu_standalone(65, 67, 4097, NULL, 8, 0, 1, "gpu i8 splitk8 4097");
        run_gpu_standalone(16, 16, 1, NULL, 8, 0, 0, "gpu i8 splitk empty");

        // Whole-machine engine argument validation and reference CPU tests.
        test_hetero_arguments_i8();
        test_hetero_shape(128, 128, 64, NULL, reference_i8_i32,
                          reference_i8_f32, NULL, 0, "ref aligned");
        test_hetero_shape(131, 137, 129, NULL, reference_i8_i32,
                          reference_i8_f32, NULL, 0, "ref ragged");

        if (bm_sme_i8_present()) {
            test_hetero_shape(128, 128, 128, NULL, bm_hetero_cpu_sme_i8_i32,
                              bm_hetero_cpu_sme_i8_f32, NULL, 0,
                              "sme i8 aligned");
            test_hetero_shape(257, 263, 259, NULL, bm_hetero_cpu_sme_i8_i32,
                              bm_hetero_cpu_sme_i8_f32, NULL, 0,
                              "sme i8 ragged");
            // Adversarial k = 4096 all -128 * -128 across GPU + SME2 splits.
            test_hetero_shape(129, 131, 4096, NULL, bm_hetero_cpu_sme_i8_i32,
                              bm_hetero_cpu_sme_i8_f32, NULL, 1,
                              "sme i8 adv 4096");

            // Multi-pass concurrent GPU plan with SME2 CPU half.
            bm_gemm_tile coarse = {64, 64, 16, 2, 2, 8, 2, 2};
            bm_gemm_plan plan;
            CHECK(bm_gemm_plan_make(648, 648, 256, &coarse, 1u, &plan) ==
                  BM_OK);
            CHECK(plan.pass_count > 1 && plan.concurrent);
            test_hetero_shape(648, 648, 256, &coarse, bm_hetero_cpu_sme_i8_i32,
                              bm_hetero_cpu_sme_i8_f32, NULL, 0,
                              "sme i8 multipass");

            // Split-K GPU plan with SME2 CPU half.
            bm_gemm_tile medium = {32, 32, 32, 2, 2, 8, 1, 2};
            CHECK(bm_gemm_plan_make(128, 128, 512, &medium, 1u, &plan) ==
                  BM_OK);
            CHECK(plan.splits > 1);
            test_hetero_shape(128, 128, 512, &medium, bm_hetero_cpu_sme_i8_i32,
                              bm_hetero_cpu_sme_i8_f32, NULL, 0,
                              "sme i8 splitk");

            // Explicit thread cap and out-of-range thread count refusal.
            uint32_t one_thread = 1;
            test_hetero_shape(131, 137, 129, NULL, bm_hetero_cpu_sme_i8_i32,
                              bm_hetero_cpu_sme_i8_f32, &one_thread, 0,
                              "sme i8 1-thread");
            uint32_t too_many = BM_SME_MAX_THREADS + 1;
            i8buffers buf;
            if (set_up_i8(&buf, 128, 128, 64, 0)) {
                bm_hetero *h = NULL;
                char msg[256] = "";
                CHECK(bm_hetero_create_i8_i32(device, queue, 128, 128, 64, NULL,
                                              bm_hetero_cpu_sme_i8_i32,
                                              &too_many, &h, msg,
                                              sizeof msg) == BM_OK);
                CHECK(bm_igemm_hetero(h, buf.a, buf.b, buf.ci, 0, NULL) ==
                      BM_ERR_RANGE);
                bm_hetero_free(h);
                CHECK(bm_hetero_create_i8_f32(device, queue, 128, 128, 64, NULL,
                                              bm_hetero_cpu_sme_i8_f32,
                                              &too_many, &h, msg,
                                              sizeof msg) == BM_OK);
                CHECK(bm_igemm_f32_hetero(h, buf.a, buf.b, buf.cf, 0, NULL) ==
                      BM_ERR_RANGE);
                bm_hetero_free(h);
                tear_down_i8(&buf);
            }

            // Bit-for-bit MPSMatrixMultiplication parity on 256^3 and
            // 513x517x519.
            test_mps_parity_hetero(256, 256, 256, 0x1234u);
            test_mps_parity_hetero(513, 517, 519, 0x5678u);
        }
    }
    queue = nil;
    device = nil;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        test_hw();
    } else {
        test_planner_no_gpu();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    printf("igemm_hetero: all checks passed\n");
    return EXIT_SUCCESS;
}
