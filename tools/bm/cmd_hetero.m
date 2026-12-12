// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple_gap.h"
#include "sgemm_hetero.h"

#include <baremetal/bandwidth.h>
#include <baremetal/clocks.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

const char cmd_hetero_summary[] =
    "measure one matrix product split over the CPU and the GPU at once";

// Calls of each block whose median is reported, before the block's own warm
// call.
#define HETERO_BLOCK_CALLS 12
// Threads of the memory stream that runs beside the product, and the bytes of
// each of its three arrays: far past the caches, so it reads DRAM.
#define HETERO_PROBE_THREADS 4
#define HETERO_PROBE_BYTES (32u << 20)
// The window a held run reports, and the most windows one hold records.
#define HETERO_WINDOW_NS 2000000000ull
#define HETERO_WINDOWS 64

// Optional Accelerate CPU half selected with --cpu accelerate.
static bm_status cblas_cpu_gemm(void *ctx, uint32_t rows, uint32_t n,
                                uint32_t k, const float *a, const float *b,
                                float *c)
{
    (void)ctx;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rows, (int)n,
                (int)k, 1.0f, a, (int)k, b, (int)n, 0.0f, c, (int)n);
    return BM_OK;
}

typedef struct hetero_run {
    id<MTLBuffer> a;
    id<MTLBuffer> b;
    id<MTLBuffer> c;
    bm_hetero *engine;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    bm_gemm_dtype dtype;
    double flops;
} hetero_run;

static bm_status run_call(const hetero_run *run, uint32_t gpu_rows,
                          bm_hetero_call *call)
{
    if (run->dtype == BM_GEMM_I8_I32) {
        return bm_igemm_hetero(run->engine, run->a, run->b, run->c, gpu_rows,
                               call);
    }
    if (run->dtype == BM_GEMM_I8_F32) {
        return bm_igemm_f32_hetero(run->engine, run->a, run->b, run->c,
                                   gpu_rows, call);
    }
    if (run->dtype == BM_GEMM_BF16) {
        return bm_bfgemm_hetero(run->engine, run->a, run->b, run->c, gpu_rows,
                                call);
    }
    if (run->dtype == BM_GEMM_F16) {
        return bm_hgemm_hetero(run->engine, run->a, run->b, run->c, gpu_rows,
                               call);
    }
    return bm_sgemm_hetero(run->engine, run->a, run->b, run->c, gpu_rows, call);
}

static uint16_t f32_to_bf16(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (uint16_t)(bits >> 16);
}

static void fill_half(void *dst, size_t count, uint32_t seed)
{
    _Float16 *out = dst;
    uint32_t state = seed != 0 ? seed : 1;
    for (size_t i = 0; i < count; i++) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        int k = (int)(state >> 21) - 1024;
        out[i] = (_Float16)((float)k / 1024.0f);
    }
}

static void fill_bf16(void *dst, size_t count, uint32_t seed)
{
    uint16_t *out = dst;
    uint32_t state = seed != 0 ? seed : 1;
    for (size_t i = 0; i < count; i++) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        int k = (int)(state >> 24) - 128;
        out[i] = f32_to_bf16((float)k / 128.0f);
    }
}

static void fill_i8(void *dst, size_t count, uint32_t seed)
{
    int8_t *out = dst;
    uint32_t state = seed != 0 ? seed : 1;
    for (size_t i = 0; i < count; i++) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        out[i] = (int8_t)(state & 0xffu);
    }
}

static id<MTLBuffer> new_buffer(id<MTLDevice> device, size_t bytes)
{
    return [device newBufferWithLength:bytes > 0 ? bytes : 4
                              options:MTLResourceStorageModeShared];
}

static int compare_double(const void *x, const void *y)
{
    double a = *(const double *)x;
    double b = *(const double *)y;
    return (a > b) - (a < b);
}

// One block of calls at one split: three warm calls, then HETERO_BLOCK_CALLS
// timed ones between two IOReport readings, whose median per call and whose
// clocks are reported.
static int block(const hetero_run *run, uint32_t gpu_rows, const char *mode,
                 double *tflops_out)
{
    double times[HETERO_BLOCK_CALLS];
    bm_hetero_call call = {0};
    bm_status status = BM_OK;
    // Three calls before the timed ones, so a balanced block is timed at the
    // split the rates have settled on rather than the one it started from.
    for (int i = 0; i < 3 && status == BM_OK; i++) {
        status = run_call(run, gpu_rows, &call);
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: hetero: %s: %s\n", mode, bm_status_str(status));
        return 0;
    }
    bm_clocks_mark mark;
    int marked = bm_clocks_begin(&mark) == BM_OK;
    for (int i = 0; i < HETERO_BLOCK_CALLS && status == BM_OK; i++) {
        uint64_t begin = bm_cpu_now_ns();
        status = run_call(run, gpu_rows, &call);
        times[i] = (double)(bm_cpu_now_ns() - begin);
    }
    bm_clock_snapshot snapshot;
    int has_clocks = 0;
    if (marked) {
        has_clocks = bm_clocks_end(&mark, &snapshot) == BM_OK;
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: hetero: %s: %s\n", mode, bm_status_str(status));
        return 0;
    }
    qsort(times, HETERO_BLOCK_CALLS, sizeof times[0], compare_double);
    double median_ns = times[HETERO_BLOCK_CALLS / 2];
    double tflops = run->flops / median_ns / 1e3;
    *tflops_out = tflops;
    printf("hetero size=%ux%ux%u mode=%s gpu_rows=%u cpu_rows=%u ms=%.3f "
           "tflops=%.3f",
           run->m, run->n, run->k, mode, call.gpu_rows, call.cpu_rows,
           median_ns / 1e6, tflops);
    if (has_clocks) {
        if (snapshot.has_gpu_mhz_mean) {
            printf(" gpu_mhz=%.0f", snapshot.gpu_mhz_mean);
        }
        if (snapshot.has_gpu_energy) {
            printf(" gpu_w=%.2f", snapshot.gpu_w);
        }
        printf(" ");
        if (bm_clocks_write_cpu_busy(stdout, &snapshot) != BM_OK) {
            return 0;
        }
    }
    printf("\n");
    return fflush(stdout) == 0;
}

// The memory stream beside the product: four threads over three arrays far
// past the caches, each looping until the run stops them.
typedef struct probe_thread {
    const double *a;
    const double *b;
    double *c;
    size_t first;
    size_t count;
    double scale;
    volatile int stop;
    uint64_t iterations;
} probe_thread;

typedef struct probe {
    double *a;
    double *b;
    double *c;
    size_t elements;
    probe_thread threads[HETERO_PROBE_THREADS];
    pthread_t ids[HETERO_PROBE_THREADS];
    uint64_t begin_ns;
} probe;

static void *probe_body(void *ctx)
{
    probe_thread *thread = ctx;
    const double *a = thread->a;
    const double *b = thread->b;
    double *c = thread->c;
    const size_t first = thread->first;
    const size_t count = thread->count;
    const double scale = thread->scale;
    uint64_t iterations = 0;
    while (!thread->stop) {
        for (size_t i = 0; i < count; i++) {
            size_t at = first + i;
            c[at] = a[at] + b[at] * scale;
        }
        iterations++;
    }
    thread->iterations = iterations;
    return NULL;
}

static int probe_start(probe *p)
{
    memset(p, 0, sizeof *p);
    size_t bytes = HETERO_PROBE_BYTES;
    p->elements = bytes / sizeof(double);
    p->a = malloc(bytes);
    p->b = malloc(bytes);
    p->c = malloc(bytes);
    if (p->a == NULL || p->b == NULL || p->c == NULL) {
        free(p->a);
        free(p->b);
        free(p->c);
        return 0;
    }
    for (size_t i = 0; i < p->elements; i++) {
        p->a[i] = 1.0;
        p->b[i] = 2.0;
        p->c[i] = 0.0;
    }
    // The slice of every thread but the last falls on a page boundary, so the
    // threads do not share one.
    size_t per_thread = p->elements / HETERO_PROBE_THREADS;
    for (int t = 0; t < HETERO_PROBE_THREADS; t++) {
        probe_thread *thread = &p->threads[t];
        thread->a = p->a;
        thread->b = p->b;
        thread->c = p->c;
        thread->first = (size_t)t * per_thread;
        thread->count = t + 1 == HETERO_PROBE_THREADS
                            ? p->elements - thread->first
                            : per_thread;
        thread->scale = 0.5;
        thread->stop = 0;
        thread->iterations = 0;
        if (pthread_create(&p->ids[t], NULL, probe_body, thread) != 0) {
            for (int done = 0; done < t; done++) {
                p->threads[done].stop = 1;
                pthread_join(p->ids[done], NULL);
            }
            free(p->a);
            free(p->b);
            free(p->c);
            return 0;
        }
    }
    p->begin_ns = bm_cpu_now_ns();
    return 1;
}

// Stops the stream and returns the GB/s it moved over its own span, or 0 when
// an element it wrote is not what the stream computes.
static double probe_stop(probe *p)
{
    for (int t = 0; t < HETERO_PROBE_THREADS; t++) {
        p->threads[t].stop = 1;
    }
    for (int t = 0; t < HETERO_PROBE_THREADS; t++) {
        pthread_join(p->ids[t], NULL);
    }
    uint64_t span = bm_cpu_now_ns() - p->begin_ns;
    uint64_t elements = 0;
    for (int t = 0; t < HETERO_PROBE_THREADS; t++) {
        elements += p->threads[t].iterations * p->threads[t].count;
    }
    uint64_t wrong = 0;
    for (int t = 0; t < HETERO_PROBE_THREADS; t++) {
        size_t at = p->threads[t].first + p->threads[t].count / 2;
        wrong += p->c[at] != p->a[at] + p->b[at] * 0.5;
    }
    double gbs = span > 0 ? 24.0 * (double)elements / (double)span : 0.0;
    free(p->a);
    free(p->b);
    free(p->c);
    p->a = p->b = p->c = NULL;
    return wrong == 0 ? gbs : 0.0;
}

// The stream alone, then beside each of the three modes: how much of DRAM's
// bandwidth the product leaves a memory-bound workload.
static int measure_memory(hetero_run *run, uint32_t m)
{
    probe p;
    if (!probe_start(&p)) {
        fprintf(stderr, "bm: hetero: cannot start the memory stream\n");
        return 0;
    }
    // Leave the stream running on its own for a moment, then read it.
    struct timespec pause = {.tv_sec = 1, .tv_nsec = 0};
    nanosleep(&pause, NULL);
    printf("hetero mem threads=%d bytes=%u alone_gbs=%.1f\n",
           HETERO_PROBE_THREADS, 3 * HETERO_PROBE_BYTES, probe_stop(&p));

    const char *names[3] = {"gpu", "cpu", "both"};
    uint32_t splits[3] = {m, 0, BM_HETERO_BALANCE};
    for (int mode = 0; mode < 3; mode++) {
        if (!probe_start(&p)) {
            fprintf(stderr, "bm: hetero: cannot start the memory stream\n");
            return 0;
        }
        uint64_t begin = bm_cpu_now_ns();
        uint32_t calls = 0;
        while (bm_cpu_now_ns() - begin < 1500000000ull) {
            if (run_call(run, splits[mode], NULL) != BM_OK) {
                probe_stop(&p);
                fprintf(stderr, "bm: hetero: a call beside the stream failed\n");
                return 0;
            }
            calls++;
        }
        uint64_t span = bm_cpu_now_ns() - begin;
        double gbs = probe_stop(&p);
        printf("hetero mem threads=%d bytes=%u with=%s gbs=%.1f "
               "gemm_tflops=%.3f calls=%u\n",
               HETERO_PROBE_THREADS, 3 * HETERO_PROBE_BYTES, names[mode], gbs,
               run->flops * (double)calls / (double)span / 1e3, calls);
        if (fflush(stdout) != 0) {
            return 0;
        }
    }
    return 1;
}

// Holds the balanced split for seconds, one window at a time, and reports what
// each window reached and where the clocks and the GPU's power sat.
static int measure_hold(hetero_run *run, unsigned seconds)
{
    double first = 0.0;
    double last = 0.0;
    double lowest = 0.0;
    double highest = 0.0;
    uint64_t deadline = bm_cpu_now_ns() + (uint64_t)seconds * 1000000000ull;
    int windows = 0;
    while (windows < HETERO_WINDOWS && bm_cpu_now_ns() < deadline) {
        bm_clocks_mark mark;
        int marked = bm_clocks_begin(&mark) == BM_OK;
        uint64_t begin = bm_cpu_now_ns();
        uint32_t calls = 0;
        while (bm_cpu_now_ns() - begin < HETERO_WINDOW_NS) {
            if (run_call(run, BM_HETERO_BALANCE, NULL) != BM_OK) {
                fprintf(stderr, "bm: hetero: a held call failed\n");
                if (marked) {
                    bm_clocks_discard(&mark);
                }
                return 0;
            }
            calls++;
        }
        uint64_t span = bm_cpu_now_ns() - begin;
        bm_clock_snapshot snapshot;
        int has_clocks = marked && bm_clocks_end(&mark, &snapshot) == BM_OK;
        double tflops =
            run->flops * (double)calls / (double)span / 1e3;
        first = windows == 0 ? tflops : first;
        last = tflops;
        lowest = windows == 0 || tflops < lowest ? tflops : lowest;
        highest = windows == 0 || tflops > highest ? tflops : highest;
        printf("hetero hold t=%us tflops=%.3f gpu_rows=%u", 2 * (windows + 1),
               tflops, bm_hetero_split(run->engine));
        if (has_clocks) {
            if (snapshot.has_gpu_mhz_mean) {
                printf(" gpu_mhz=%.0f", snapshot.gpu_mhz_mean);
            }
            if (snapshot.has_gpu_energy) {
                printf(" gpu_w=%.2f", snapshot.gpu_w);
            }
            printf(" ");
            if (bm_clocks_write_cpu_busy(stdout, &snapshot) != BM_OK) {
                return 0;
            }
        }
        printf("\n");
        if (fflush(stdout) != 0) {
            return 0;
        }
        windows++;
    }
    printf("hetero hold summary seconds=%u windows=%d first_tflops=%.3f "
           "last_tflops=%.3f min_tflops=%.3f max_tflops=%.3f kept=%.3f\n",
           seconds, windows, first, last, lowest, highest,
           first > 0.0 ? last / first : 0.0);
    return fflush(stdout) == 0;
}

static const char *dtype_name(bm_gemm_dtype dtype)
{
    switch (dtype) {
    case BM_GEMM_I8_I32:
        return "i8-i32";
    case BM_GEMM_I8_F32:
        return "i8";
    case BM_GEMM_BF16:
        return "bf16";
    case BM_GEMM_F16:
        return "f16";
    case BM_GEMM_F32:
        return "f32";
    }
    return "?";
}

static int study(uint64_t m, uint64_t n, uint64_t k, uint32_t swizzle,
                 unsigned seconds, int use_accelerate, bm_gemm_dtype dtype)
{
    if (m == 0 || n == 0 || k == 0 || m > (1u << 30) || n > (1u << 30) ||
        k > (1u << 30)) {
        fprintf(stderr, "bm: hetero: a dimension past 2^30\n");
        return 0;
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        fprintf(stderr, "bm: hetero: this machine has no Metal device\n");
        return 0;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    uint32_t elem_bytes = bm_gemm_dtype_bytes(dtype);
    uint32_t out_bytes = bm_gemm_dtype_out_bytes(dtype);
    // The tile the GPU half runs: the one bm_gemm_choose picks, or the same
    // with its band of block rows set by --swizzle.
    bm_gemm_tile tile = bm_gemm_choose(m, n, k, elem_bytes);
    if (swizzle != 0) {
        tile.swizzle = swizzle;
        if (bm_gemm_tile_check(&tile, elem_bytes) != BM_OK) {
            fprintf(stderr, "bm: hetero: the kernel cannot run a band of %u "
                            "block rows\n",
                    swizzle);
            return 0;
        }
    }
    hetero_run run = {.m = (uint32_t)m,
                      .n = (uint32_t)n,
                      .k = (uint32_t)k,
                      .dtype = dtype,
                      .flops = 2.0 * (double)m * (double)n * (double)k};
    bm_hetero_cpu_gemm cpu =
        use_accelerate ? cblas_cpu_gemm : bm_hetero_cpu_sme;
    char message[256] = "";
    int ok = 0;
    @autoreleasepool {
        run.a = new_buffer(device, (size_t)m * k * elem_bytes);
        run.b = new_buffer(device, (size_t)k * n * elem_bytes);
        run.c = new_buffer(device, (size_t)m * n * out_bytes);
        if (queue == nil || run.a == nil || run.b == nil || run.c == nil) {
            fprintf(stderr, "bm: hetero: cannot allocate the buffers\n");
            return 0;
        }
        if (dtype == BM_GEMM_I8_I32) {
            fill_i8(run.a.contents, (size_t)m * k, 0x9e3779b9u);
            fill_i8(run.b.contents, (size_t)k * n, 0x2545f491u);
            if (bm_hetero_create_i8_i32(device, queue, run.m, run.n, run.k,
                                        swizzle != 0 ? &tile : NULL,
                                        bm_hetero_cpu_sme_i8_i32, NULL,
                                        &run.engine, message,
                                        sizeof message) != BM_OK) {
                fprintf(stderr, "bm: hetero: %s\n", message);
                return 0;
            }
        } else if (dtype == BM_GEMM_I8_F32) {
            fill_i8(run.a.contents, (size_t)m * k, 0x9e3779b9u);
            fill_i8(run.b.contents, (size_t)k * n, 0x2545f491u);
            if (bm_hetero_create_i8_f32(device, queue, run.m, run.n, run.k,
                                        swizzle != 0 ? &tile : NULL,
                                        bm_hetero_cpu_sme_i8_f32, NULL,
                                        &run.engine, message,
                                        sizeof message) != BM_OK) {
                fprintf(stderr, "bm: hetero: %s\n", message);
                return 0;
            }
        } else if (dtype == BM_GEMM_BF16) {
            fill_bf16(run.a.contents, (size_t)m * k, 0x9e3779b9u);
            fill_bf16(run.b.contents, (size_t)k * n, 0x2545f491u);
            if (bm_hetero_create_bf16(device, queue, run.m, run.n, run.k,
                                      swizzle != 0 ? &tile : NULL,
                                      bm_hetero_cpu_sme_bf16, NULL, &run.engine,
                                      message, sizeof message) != BM_OK) {
                fprintf(stderr, "bm: hetero: %s\n", message);
                return 0;
            }
        } else if (dtype == BM_GEMM_F16) {
            fill_half(run.a.contents, (size_t)m * k, 0x9e3779b9u);
            fill_half(run.b.contents, (size_t)k * n, 0x2545f491u);
            if (bm_hetero_create_f16(device, queue, run.m, run.n, run.k,
                                     swizzle != 0 ? &tile : NULL,
                                     bm_hetero_cpu_sme_f16, NULL, &run.engine,
                                     message, sizeof message) != BM_OK) {
                fprintf(stderr, "bm: hetero: %s\n", message);
                return 0;
            }
        } else {
            bm_apple_fill(run.a.contents, (size_t)m * k, 0x9e3779b9u);
            bm_apple_fill(run.b.contents, (size_t)k * n, 0x2545f491u);
            if (bm_hetero_create(device, queue, run.m, run.n, run.k,
                                 swizzle != 0 ? &tile : NULL, cpu, NULL,
                                 &run.engine, message,
                                 sizeof message) != BM_OK) {
                fprintf(stderr, "bm: hetero: %s\n", message);
                return 0;
            }
        }
        // The tile the engine runs, which is the one --swizzle names or the
        // one it picks for a memory-bound neighbour.
        bm_gemm_tile engine_tile = bm_hetero_tile(run.engine);
        printf("hetero tile bm=%u bn=%u bk=%u simdgroups=%ux%u pad=%u swizzle=%u"
               " stages=%u cpu=%s dtype=%s\n",
               engine_tile.bm, engine_tile.bn, engine_tile.bk,
               engine_tile.sg_m, engine_tile.sg_n, engine_tile.pad,
               engine_tile.swizzle, engine_tile.stages,
               use_accelerate ? "accelerate" : "sme", dtype_name(dtype));
        double tflops[3] = {0.0, 0.0, 0.0};
        uint32_t splits[3] = {run.m, 0, BM_HETERO_BALANCE};
        const char *names[3] = {"gpu", "cpu", "both"};
        ok = 1;
        for (int mode = 0; mode < 3 && ok; mode++) {
            ok = block(&run, splits[mode], names[mode], &tflops[mode]);
        }
        if (ok && tflops[1] > 0.0 && tflops[2] > 0.0) {
            printf("hetero interference size=%ux%ux%u gpu_tflops=%.3f "
                   "cpu_tflops=%.3f both_over_gpu=%.3f both_over_cpu=%.3f "
                   "both_over_sum=%.3f\n",
                   run.m, run.n, run.k, tflops[0], tflops[1],
                   tflops[2] / tflops[0], tflops[2] / tflops[1],
                   tflops[2] / (tflops[0] + tflops[1]));
        }
        if (ok) {
            ok = measure_memory(&run, run.m);
        }
        if (ok && seconds > 0) {
            ok = measure_hold(&run, seconds);
        }
        bm_hetero_free(run.engine);
    }
    return ok;
}

static void hetero_usage(FILE *out)
{
    fprintf(out,
            "usage: bm hetero [--size MxNxK]... [--f16 | --bf16 | --i8 | "
            "--i8-i32]\n"
            "                 [--cpu sme|accelerate] [--swizzle <n>]\n"
            "                 [--seconds <s>] [--help]\n\n"
            "%s. One product C = A B of row-major float32 (or binary16 with\n"
            "--f16, bfloat16 with --bf16, signed int8 -> float32 with --i8,\n"
            "or signed int8 -> int32 with --i8-i32) matrices is cut by rows:\n"
            "the GPU's tile kernel takes the first rows and our SME GEMM (or\n"
            "Accelerate's cblas_sgemm with --cpu accelerate in float32) the\n"
            "rest, at the same time over one MTLBuffer per matrix, joined on\n"
            "a shared event. The engine times each half of every call and\n"
            "moves the split to where the two halves finish together.\n\n"
            "The run reports each mode at every size: gpu (every row on the\n"
            "GPU), cpu (every row on the CPU) and both (the balanced split),\n"
            "with the median per call and its TFLOPS, and the GPU's mean clock\n"
            "and power with each CPU cluster's busy share over the same block.\n"
            "Then four threads of a triad stream run alone and beside each mode\n"
            "over three 32 MiB arrays: the GB/s they reach is what the product\n"
            "leaves a memory-bound workload. A hold then runs the balanced\n"
            "split for --seconds seconds in 2 s windows and reports where the\n"
            "rate, the GPU's clock and its power sat.\n\n"
            "  --size MxNxK          a product to study (repeatable, default\n"
            "                        4096x4096x4096)\n"
            "  --f16                 run binary16 inputs/outputs with strict\n"
            "                        float32 accumulation (default float32)\n"
            "  --bf16                run bfloat16 inputs/outputs with strict\n"
            "                        float32 accumulation (default float32)\n"
            "  --i8                  run signed int8 inputs with exact int32\n"
            "                        accumulation converted once to float32\n"
            "  --i8-i32              run signed int8 inputs with exact int32\n"
            "                        outputs\n"
            "  --cpu sme|accelerate  CPU half routine (default sme)\n"
            "  --swizzle <n>         band of block rows the GPU half's\n"
            "                        threadgroups walk one after another, 1 to\n"
            "                        64 (default: 4, or fewer if the grid is\n"
            "                        shorter)\n"
            "  --seconds <s>         seconds the hold runs for, 0 for none\n"
            "                        (default 60; --hold is an alias)\n",
            cmd_hetero_summary);
}

int cmd_hetero(int argc, char **argv)
{
    uint64_t sizes[8][3];
    int size_count = 0;
    uint32_t swizzle = 0;
    unsigned seconds = 60;
    int use_accelerate = 0;
    int want_f16 = 0;
    int want_bf16 = 0;
    int want_i8 = 0;
    int want_i8_i32 = 0;
    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            hetero_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(arg, "--f16") == 0) {
            want_f16 = 1;
            continue;
        }
        if (strcmp(arg, "--bf16") == 0) {
            want_bf16 = 1;
            continue;
        }
        if (strcmp(arg, "--i8") == 0) {
            want_i8 = 1;
            continue;
        }
        if (strcmp(arg, "--i8-i32") == 0) {
            want_i8_i32 = 1;
            continue;
        }
        if (i + 1 == argc) {
            fprintf(stderr, "bm: hetero: %s needs a value\n", arg);
            hetero_usage(stderr);
            return 2;
        }
        const char *value = argv[++i];
        if (strcmp(arg, "--size") == 0) {
            uint64_t dims[3];
            int count = 0;
            if (bm_apple_parse_size(value, dims, &count) != BM_OK ||
                count != 3 || size_count == 8) {
                fprintf(stderr, "bm: hetero: --size wants MxNxK, not '%s'\n",
                        value);
                return 2;
            }
            for (int d = 0; d < 3; d++) {
                sizes[size_count][d] = dims[d];
            }
            size_count++;
        } else if (strcmp(arg, "--cpu") == 0) {
            if (strcmp(value, "sme") == 0) {
                use_accelerate = 0;
            } else if (strcmp(value, "accelerate") == 0) {
                use_accelerate = 1;
            } else {
                fprintf(stderr,
                        "bm: hetero: --cpu wants sme or accelerate, not '%s'\n",
                        value);
                return 2;
            }
        } else if (strcmp(arg, "--swizzle") == 0) {
            char *end = NULL;
            unsigned long parsed = strtoul(value, &end, 10);
            if (value[0] < '1' || value[0] > '9' || *end != '\0' ||
                parsed > 64) {
                fprintf(stderr,
                        "bm: hetero: --swizzle wants a band from 1 to 64, not "
                        "'%s'\n",
                        value);
                return 2;
            }
            swizzle = (uint32_t)parsed;
        } else if (strcmp(arg, "--seconds") == 0 ||
                   strcmp(arg, "--hold") == 0) {
            char *end = NULL;
            unsigned long parsed = strtoul(value, &end, 10);
            if (value[0] < '0' || value[0] > '9' || *end != '\0' ||
                parsed > 3600) {
                fprintf(stderr,
                        "bm: hetero: %s wants a count from 0 to 3600, "
                        "not '%s'\n",
                        arg, value);
                return 2;
            }
            seconds = (unsigned)parsed;
        } else {
            fprintf(stderr, "bm: hetero: unknown option '%s'\n", arg);
            hetero_usage(stderr);
            return 2;
        }
    }
    if (want_f16 + want_bf16 + want_i8 + want_i8_i32 > 1) {
        fprintf(stderr,
                "bm: hetero: choose at most one of --f16, --bf16, --i8, and "
                "--i8-i32\n");
        return 2;
    }
    bm_gemm_dtype dtype = BM_GEMM_F32;
    if (want_i8_i32) {
        dtype = BM_GEMM_I8_I32;
    } else if (want_i8) {
        dtype = BM_GEMM_I8_F32;
    } else if (want_bf16) {
        dtype = BM_GEMM_BF16;
    } else if (want_f16) {
        dtype = BM_GEMM_F16;
    }
    if (dtype != BM_GEMM_F32 && use_accelerate) {
        fprintf(stderr,
                "bm: hetero: --cpu accelerate is not available with --%s\n",
                dtype_name(dtype));
        return 2;
    }
    if (size_count == 0) {
        sizes[0][0] = 4096;
        sizes[0][1] = 4096;
        sizes[0][2] = 4096;
        size_count = 1;
    }
    for (int s = 0; s < size_count; s++) {
        if (!study(sizes[s][0], sizes[s][1], sizes[s][2], swizzle, seconds,
                   use_accelerate, dtype)) {
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
