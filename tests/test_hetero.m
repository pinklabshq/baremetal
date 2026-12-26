// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gemm_plan.h"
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

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;

static uint32_t next_word(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

// Values of -1, 0 and 1, whose products and partial sums up to 1024 terms are
// integers a float32 holds exactly, so every summation order gives the same
// answer and a difference is a bug rather than rounding.
static void fill_exact(float *x, size_t n, uint32_t seed)
{
    uint32_t state = seed | 1u;
    for (size_t i = 0; i < n; i++) {
        x[i] = (float)((int)(next_word(&state) % 3u) - 1);
    }
}

// The whole product on the CPU in one pass: the reference the GPU half is held
// to, and the routine the engine calls for the rows it gives the CPU.
static bm_status reference_gemm(void *ctx, uint32_t rows, uint32_t n,
                                uint32_t k, const float *a, const float *b,
                                float *c)
{
    (void)ctx;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (uint32_t t = 0; t < k; t++) {
                sum += a[(size_t)r * k + t] * b[(size_t)t * n + j];
            }
            c[(size_t)r * n + j] = sum;
        }
    }
    return BM_OK;
}

typedef struct buffers {
    id<MTLBuffer> a;
    id<MTLBuffer> b;
    id<MTLBuffer> c;
    float *reference;
    uint32_t m;
    uint32_t n;
    uint32_t k;
} buffers;

static id<MTLBuffer> shared_floats(size_t count)
{
    return [device newBufferWithLength:count * sizeof(float)
                              options:MTLResourceStorageModeShared];
}

static int set_up(buffers *buf, uint32_t m, uint32_t n, uint32_t k)
{
    buf->a = nil;
    buf->b = nil;
    buf->c = nil;
    buf->reference = NULL;
    buf->m = m;
    buf->n = n;
    buf->k = k;
    buf->a = shared_floats((size_t)m * k);
    buf->b = shared_floats((size_t)k * n);
    buf->c = shared_floats((size_t)m * n);
    buf->reference = malloc((size_t)m * n * sizeof(float));
    if (buf->a == nil || buf->b == nil || buf->c == nil ||
        buf->reference == NULL) {
        return 0;
    }
    fill_exact(buf->a.contents, (size_t)m * k, 0x9e3779b9u);
    fill_exact(buf->b.contents, (size_t)k * n, 0x2545f491u);
    return reference_gemm(NULL, m, n, k, buf->a.contents, buf->b.contents,
                          buf->reference) == BM_OK;
}

static void tear_down(buffers *buf)
{
    free(buf->reference);
    buf->reference = NULL;
}

static void poison(const buffers *buf)
{
    float *c = buf->c.contents;
    size_t count = (size_t)buf->m * buf->n;
    for (size_t i = 0; i < count; i++) {
        c[i] = NAN;
    }
}

// Every element of c against the reference, bit for bit. c was filled with NaN
// first, so an element neither half wrote is a difference too.
static void compare(const buffers *buf, const char *what, uint32_t gpu_rows)
{
    const float *got = buf->c.contents;
    size_t count = (size_t)buf->m * buf->n;
    uint64_t differ = 0;
    uint64_t first = 0;
    for (size_t i = 0; i < count; i++) {
        if (memcmp(&got[i], &buf->reference[i], sizeof(float)) != 0) {
            if (differ == 0) {
                first = i;
            }
            differ++;
        }
    }
    CHECK(differ == 0);
    if (differ != 0) {
        fprintf(stderr,
                "%s %ux%ux%u gpu_rows=%u: %llu of %zu elements differ, the "
                "first at row %zu column %zu\n",
                what, buf->m, buf->n, buf->k, gpu_rows,
                (unsigned long long)differ, count, (size_t)first / buf->n,
                (size_t)first % buf->n);
    }
}

static void call_and_compare(buffers *buf, bm_hetero *hetero, uint32_t gpu_rows,
                             const char *what)
{
    poison(buf);
    bm_hetero_call call = {0};
    bm_status status = bm_sgemm_hetero(hetero, buf->a, buf->b, buf->c, gpu_rows,
                                       &call);
    CHECK(status == BM_OK);
    CHECK(call.gpu_rows + call.cpu_rows == buf->m);
    if (status == BM_OK) {
        compare(buf, what, call.gpu_rows);
    }
}

// One shape at the whole product on the GPU, the whole product on the CPU, and
// splits with rows on both sides, then a run of balanced calls whose split the
// engine moves as it measures.
static void test_shape_with(uint32_t m, uint32_t n, uint32_t k,
                            const bm_gemm_tile *tile, bm_hetero_cpu_gemm cpu,
                            void *ctx, const char *label)
{
    buffers buf;
    if (!set_up(&buf, m, n, k)) {
        CHECK(!"cannot allocate the buffers");
        tear_down(&buf);
        return;
    }
    bm_hetero *hetero = NULL;
    char message[256] = "";
    bm_status status = bm_hetero_create(device, queue, m, n, k, tile, cpu, ctx,
                                        &hetero, message, sizeof message);
    if (status != BM_OK) {
        CHECK(!"cannot build the engine");
        fprintf(stderr, "%s %ux%ux%u: %s\n", label, m, n, k, message);
        tear_down(&buf);
        return;
    }
    bm_gemm_tile active = bm_hetero_tile(hetero);
    if (tile != NULL) {
        CHECK(memcmp(&active, tile, sizeof active) == 0);
    }
    uint32_t whole = (m / active.bm) * active.bm;
    call_and_compare(&buf, hetero, m, label);
    call_and_compare(&buf, hetero, 0, label);
    if (whole > 0 && whole < m) {
        call_and_compare(&buf, hetero, whole, label);
    }
    if (whole >= 2 * active.bm) {
        call_and_compare(&buf, hetero, active.bm, label);
    }
    // Non-multiple gpu_rows to exercise ragged GPU/CPU boundaries and on-demand
    // pipeline caching.
    if (m > 19) {
        call_and_compare(&buf, hetero, 17, label);
        call_and_compare(&buf, hetero, m - 1, label);
    }
    for (int i = 0; i < 6; i++) {
        uint32_t split = bm_hetero_split(hetero);
        CHECK(split <= m);
        CHECK(split % active.bm == 0 || split == m);
        call_and_compare(&buf, hetero, BM_HETERO_BALANCE, label);
    }
    CHECK(bm_hetero_gpu_rate(hetero) > 0.0);
    CHECK(bm_hetero_cpu_rate(hetero) > 0.0);
    bm_hetero_free(hetero);
    tear_down(&buf);
}

static void test_shape(uint32_t m, uint32_t n, uint32_t k)
{
    test_shape_with(m, n, k, NULL, reference_gemm, NULL, "reference");
}

// Exercises bm_hetero_cpu_sme across aligned, ragged, multi-pass concurrent,
// split-K, and explicit-tile engines, checking every element bit for bit.
static void test_sme_and_paths(void)
{
    if (!bm_sme_present()) {
        return;
    }
    test_shape_with(64, 64, 64, NULL, bm_hetero_cpu_sme, NULL, "sme aligned");
    test_shape_with(256, 256, 256, NULL, bm_hetero_cpu_sme, NULL,
                    "sme aligned");
    test_shape_with(257, 257, 257, NULL, bm_hetero_cpu_sme, NULL, "sme ragged");
    test_shape_with(260, 251, 257, NULL, bm_hetero_cpu_sme, NULL, "sme ragged");
    test_shape_with(515, 513, 129, NULL, bm_hetero_cpu_sme, NULL, "sme ragged");

    // Multi-pass concurrent GPU plan: 648x648x256 with a 64x64 tile splits the
    // 8-element edges into concurrent part passes.
    bm_gemm_tile coarse = {64, 64, 16, 2, 2, 4, 2, 2};
    bm_gemm_plan check_plan;
    CHECK(bm_gemm_plan_make(648, 648, 256, &coarse, 4, &check_plan) == BM_OK);
    CHECK(check_plan.pass_count > 1 && check_plan.concurrent);
    test_shape_with(648, 648, 256, &coarse, bm_hetero_cpu_sme, NULL,
                    "sme multi-pass");

    // Split-K GPU plan: 128x128x512 on a 32x32 tile gives 16 blocks (< 20) and
    // k >= 300, activating BM_GEMM_SPLIT_K + reduction.
    bm_gemm_tile medium = {32, 32, 16, 2, 2, 4, 1, 2};
    CHECK(bm_gemm_plan_make(128, 128, 512, &medium, 4, &check_plan) == BM_OK);
    CHECK(check_plan.splits > 1);
    test_shape_with(128, 128, 512, &medium, bm_hetero_cpu_sme, NULL,
                    "sme split-k");

    // Explicit thread cap passed via ctx, plus out-of-range thread refusal.
    uint32_t one_thread = 1;
    test_shape_with(257, 257, 129, NULL, bm_hetero_cpu_sme, &one_thread,
                    "sme 1-thread");
    uint32_t too_many = BM_SME_MAX_THREADS + 1;
    buffers buf;
    if (set_up(&buf, 128, 128, 64)) {
        bm_hetero *hetero = NULL;
        char message[256] = "";
        CHECK(bm_hetero_create(device, queue, 128, 128, 64, NULL,
                               bm_hetero_cpu_sme, &too_many, &hetero, message,
                               sizeof message) == BM_OK);
        CHECK(bm_sgemm_hetero(hetero, buf.a, buf.b, buf.c, 0, NULL) ==
              BM_ERR_RANGE);
        bm_hetero_free(hetero);
        tear_down(&buf);
    }
}

// The arguments a call must refuse.
static void test_arguments(void)
{
    buffers buf;
    if (!set_up(&buf, 128, 128, 64)) {
        CHECK(!"cannot allocate the buffers");
        tear_down(&buf);
        return;
    }
    bm_hetero *hetero = NULL;
    char message[256] = "";
    CHECK(bm_hetero_create(device, queue, 128, 128, 64, NULL, reference_gemm,
                           NULL, NULL, message, sizeof message) == BM_ERR_ARG);
    CHECK(bm_hetero_create(nil, queue, 128, 128, 64, NULL, reference_gemm, NULL,
                           &hetero, message, sizeof message) == BM_ERR_ARG);
    CHECK(bm_hetero_create(device, queue, 128, 0, 64, NULL, reference_gemm,
                           NULL, &hetero, message, sizeof message) ==
          BM_ERR_ARG);
    // A tile the kernel cannot be built for is refused.
    bm_gemm_tile bad = {64, 64, 12, 2, 2, 4, 1, 2};
    CHECK(bm_hetero_create(device, queue, 128, 128, 64, &bad, reference_gemm,
                           NULL, &hetero, message, sizeof message) ==
          BM_ERR_ARG);
    bm_status status = bm_hetero_create(device, queue, 128, 128, 64, NULL,
                                        reference_gemm, NULL, &hetero, message,
                                        sizeof message);
    CHECK(status == BM_OK);
    CHECK(bm_sgemm_hetero(NULL, buf.a, buf.b, buf.c, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_sgemm_hetero(hetero, nil, buf.b, buf.c, 0, NULL) == BM_ERR_ARG);
    CHECK(bm_sgemm_hetero(hetero, buf.a, buf.b, buf.c, 129, NULL) == BM_ERR_ARG);
    id<MTLBuffer> priv_a =
        [device newBufferWithLength:(size_t)128 * 64 * sizeof(float)
                            options:MTLResourceStorageModePrivate];
    id<MTLBuffer> priv_b =
        [device newBufferWithLength:(size_t)64 * 128 * sizeof(float)
                            options:MTLResourceStorageModePrivate];
    id<MTLBuffer> priv_c =
        [device newBufferWithLength:(size_t)128 * 128 * sizeof(float)
                            options:MTLResourceStorageModePrivate];
    CHECK(priv_a != nil && priv_b != nil && priv_c != nil);
    if (priv_a != nil && priv_b != nil && priv_c != nil) {
        const uint32_t splits[] = {0, 64, 128, BM_HETERO_BALANCE};
        for (size_t i = 0; i < sizeof splits / sizeof splits[0]; i++) {
            CHECK(bm_sgemm_hetero(hetero, priv_a, buf.b, buf.c, splits[i],
                                  NULL) == BM_ERR_ARG);
            CHECK(bm_sgemm_hetero(hetero, buf.a, priv_b, buf.c, splits[i],
                                  NULL) == BM_ERR_ARG);
            CHECK(bm_sgemm_hetero(hetero, buf.a, buf.b, priv_c, splits[i],
                                  NULL) == BM_ERR_ARG);
        }
    }
    bm_hetero_free(hetero);

    // An engine with no CPU half runs the GPU's rows alone and refuses a split
    // that needs one.
    status = bm_hetero_create(device, queue, 128, 128, 64, NULL, NULL, NULL,
                              &hetero, message, sizeof message);
    CHECK(status == BM_OK);
    poison(&buf);
    CHECK(bm_sgemm_hetero(hetero, buf.a, buf.b, buf.c, 128, NULL) == BM_OK);
    compare(&buf, "no CPU half", 128);
    CHECK(bm_sgemm_hetero(hetero, buf.a, buf.b, buf.c, BM_HETERO_BALANCE, NULL) ==
          BM_ERR_ARG);
    bm_hetero_set_cpu(hetero, reference_gemm, NULL);
    call_and_compare(&buf, hetero, BM_HETERO_BALANCE, "a CPU half added");
    bm_hetero_free(hetero);
    tear_down(&buf);
}

// A balanced call gives the GPU no rows for a product whose seed leaves the CPU
// half none, and keeps the engine's own split for a shape that has eight block
// rows. Placement is what changes, so every shape is also checked element by
// element against the CPU half's own result.
static void test_balance_floor(void)
{
    enum { CPU_ONLY, BY_ENGINE, WITH_GPU };
    static const struct {
        uint32_t m, n, k;
        int want;
    } shapes[] = {
        // A shape of one block row or fewer: the seed has no rows for the CPU
        // half, so the balance can never measure it and the CPU half runs all.
        {1, 1, 1, CPU_ONLY},
        {8, 8, 8, CPU_ONLY},
        {1, 256, 256, CPU_ONLY},
        // Eight block rows: the seed leaves both halves rows, so the balance
        // decides and this engine must keep that split, not lose it to the cut.
        {64, 64, 64, BY_ENGINE},
        {1024, 1024, 1024, WITH_GPU},
    };
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
        const uint32_t m = shapes[s].m, n = shapes[s].n, k = shapes[s].k;
        buffers buf;
        if (!set_up(&buf, m, n, k)) {
            CHECK(!"cannot allocate the buffers");
            tear_down(&buf);
            continue;
        }
        bm_hetero *hetero = NULL;
        char message[256] = "";
        if (bm_hetero_create(device, queue, m, n, k, NULL, bm_hetero_cpu_sme,
                             NULL, &hetero, message, sizeof message) != BM_OK) {
            CHECK(!"cannot build the engine");
            fprintf(stderr, "%ux%ux%u: %s\n", m, n, k, message);
            tear_down(&buf);
            continue;
        }
        if (shapes[s].want == CPU_ONLY) {
            CHECK(bm_hetero_split(hetero) == 0);
        } else {
            CHECK(bm_hetero_split(hetero) > 0);
        }
        for (int i = 0; i < 4; i++) {
            const uint32_t split = bm_hetero_split(hetero);
            poison(&buf);
            bm_hetero_call call = {0};
            CHECK(bm_sgemm_hetero(hetero, buf.a, buf.b, buf.c,
                                  BM_HETERO_BALANCE, &call) == BM_OK);
            // The call uses the split the engine reports, and for a shape of one
            // block row or fewer that split is no rows at all.
            CHECK(call.gpu_rows == split);
            CHECK(call.gpu_rows + call.cpu_rows == m);
            if (shapes[s].want == CPU_ONLY) {
                CHECK(call.gpu_rows == 0);
            }
            compare(&buf, "balanced placement", call.gpu_rows);
        }
        if (shapes[s].want == CPU_ONLY) {
            // A split the caller names is still honoured below the floor, and
            // the balance does not move because of it.
            poison(&buf);
            bm_hetero_call call = {0};
            CHECK(bm_sgemm_hetero(hetero, buf.a, buf.b, buf.c, m, &call) ==
                  BM_OK);
            CHECK(call.gpu_rows == m);
            CHECK(call.cpu_rows == 0);
            compare(&buf, "explicit split below the floor", call.gpu_rows);
            poison(&buf);
            CHECK(bm_sgemm_hetero(hetero, buf.a, buf.b, buf.c,
                                  BM_HETERO_BALANCE, &call) == BM_OK);
            CHECK(call.gpu_rows == 0);
            compare(&buf, "balance after an explicit split", call.gpu_rows);
        }
        bm_hetero_free(hetero);
        tear_down(&buf);
    }
}

int main(void)
{
    device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        fprintf(stderr, "this machine has no Metal device\n");
        return EXIT_FAILURE;
    }
    queue = [device newCommandQueue];
    if (queue == nil) {
        fprintf(stderr, "this machine has no Metal command queue\n");
        return EXIT_FAILURE;
    }
    @autoreleasepool {
        test_arguments();
        test_shape(64, 64, 64);
        test_shape(256, 256, 256);
        test_shape(260, 251, 257);
        test_shape(1024, 129, 96);
        test_sme_and_paths();
        test_balance_floor();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    printf("hetero gemm checks passed\n");
    return EXIT_SUCCESS;
}
