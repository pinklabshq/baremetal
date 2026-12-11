// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple.h"
#include "apple_gap.h"
#include "gemm_plan.h"

#include <baremetal/device.h>
#include <baremetal/gpu_cache.h>
#include <baremetal/results.h>

const char cmd_apple_summary[] =
    "time Apple's GPU and CPU libraries against this machine's ceilings";

// What a case's median is judged against.
typedef enum apple_ceiling {
    // A floor of our own: the case is the ceiling others are judged against.
    APPLE_CEILING_SELF = 0,
    // The GPU roofline: the bytes at BM_APPLE_SAXPY_GBS or the flops at the
    // peak.f32 or peak.f16 rate measured in the same invocation, whichever
    // takes longer.
    APPLE_CEILING_GPU,
    // The GPU roofline plus launch.own at 1 op per buffer, for a case timed
    // from the caller's side: what one dispatch of our own doing the ideal
    // work would return in.
    APPLE_CEILING_GPU_WALL,
    // launch.own at the same ops per buffer, measured in the same invocation.
    APPLE_CEILING_LAUNCH,
    // The bytes at BM_APPLE_CPU_GBS.
    APPLE_CEILING_CPU,
    // No measured peak: the rate stands alone.
    APPLE_CEILING_NONE,
} apple_ceiling;

typedef struct apple_case {
    const char *name;
    int gpu;
    apple_ceiling ceiling;
    int half;
    const char *sizes;
    const char *quick;
    const char *about;
} apple_case;

#define STREAM_SIZES "1024 65536 1048576 16777216 67108864"
#define CPU_STREAM_SIZES "16 1024 65536 1048576 16777216 67108864"
#define GEMM_SIZES                                                            \
    "64x64x64 128x128x128 256x256x256 512x512x512 1024x1024x1024 "           \
    "2048x2048x2048 4096x4096x4096 1x4096x4096 8x4096x4096 4096x3x4096 "     \
    "4096x4096x17 1000x1000x1000 4097x4097x4097"

static const apple_case cases[] = {
    {"peak.f32", 1, APPLE_CEILING_SELF, 0, "1048576", "65536",
     "own kernel: 16 independent float32 fma chains per thread"},
    {"peak.f16", 1, APPLE_CEILING_SELF, 1, "1048576", "65536",
     "own kernel: 16 independent float16 fma chains per thread"},
    {"launch.own", 1, APPLE_CEILING_SELF, 0, "1 16 256", "1",
     "own 1-thread add, n dispatches in one encoder"},
    {"launch.own.spin", 1, APPLE_CEILING_SELF, 0, "1 16 256", "1",
     "own 1-thread add, n per command buffer, waited on a shared event"},
    {"launch.mps", 1, APPLE_CEILING_LAUNCH, 0, "1 16 256", "1",
     "MPSMatrixSum of two 1x1 matrices, n per command buffer"},
    {"launch.graph", 1, APPLE_CEILING_LAUNCH, 0, "1 16 256", "1",
     "MPSGraph add of 1 element, n encodes per command buffer"},
    {"add", 1, APPLE_CEILING_GPU_WALL, 0, STREAM_SIZES, "65536",
     "MPSGraph out = x + y, float32"},
    {"fma", 1, APPLE_CEILING_GPU_WALL, 0, STREAM_SIZES, "65536",
     "MPSGraph out = 0.5 * x + y, float32"},
    {"sum", 1, APPLE_CEILING_GPU_WALL, 0, STREAM_SIZES, "65536",
     "MPSGraph reductionSum of x, float32"},
    {"fused", 1, APPLE_CEILING_GPU_WALL, 0, STREAM_SIZES, "65536",
     "MPSGraph sum(0.5 * x + y): ideal one pass reads x and y"},
    {"gemv", 1, APPLE_CEILING_GPU, 0,
     "256x256 1024x1024 4096x4096 8192x8192", "256x256",
     "MPSMatrixVectorMultiplication, RxC float32 matrix"},
    {"gemm.mps.f32", 1, APPLE_CEILING_GPU, 0, GEMM_SIZES, "64x64x64",
     "MPSMatrixMultiplication, float32, MxNxK"},
    {"gemm.mps.f16", 1, APPLE_CEILING_GPU, 1, GEMM_SIZES, "64x64x64",
     "MPSMatrixMultiplication, float16, MxNxK"},
    {"gemm.graph.f32", 1, APPLE_CEILING_GPU_WALL, 0, GEMM_SIZES, "64x64x64",
     "MPSGraph matmul, float32, MxNxK"},
    {"gemm.graph.f16", 1, APPLE_CEILING_GPU_WALL, 1, GEMM_SIZES, "64x64x64",
     "MPSGraph matmul, float16, MxNxK"},
    {"gemm.graph0.f32", 1, APPLE_CEILING_GPU_WALL, 0, GEMM_SIZES, "64x64x64",
     "MPSGraph matmul compiled at optimizationLevel Level0, float32"},
    {"gemm.graph0.f16", 1, APPLE_CEILING_GPU_WALL, 1, GEMM_SIZES, "64x64x64",
     "MPSGraph matmul compiled at optimizationLevel Level0, float16"},
    {"cpu.saxpy", 0, APPLE_CEILING_CPU, 0, CPU_STREAM_SIZES, "1024",
     "Accelerate cblas_saxpy, y += 0.5 * x"},
    {"cpu.sdot", 0, APPLE_CEILING_CPU, 0, CPU_STREAM_SIZES, "1024",
     "Accelerate cblas_sdot"},
    {"cpu.vadd", 0, APPLE_CEILING_CPU, 0, CPU_STREAM_SIZES, "1024",
     "Accelerate vDSP_vadd"},
    {"cpu.sgemm", 0, APPLE_CEILING_NONE, 0, GEMM_SIZES, "64x64x64",
     "Accelerate cblas_sgemm, row-major, MxNxK"},
    {"gemm.ours.f32", 1, APPLE_CEILING_GPU, 0, GEMM_SIZES, "64x64x64",
     "own simdgroup-matrix kernel, float32, MxNxK"},
    {"gemm.ours.f16", 1, APPLE_CEILING_GPU, 1, GEMM_SIZES, "64x64x64",
     "own simdgroup-matrix kernel, float16, float32 sums, MxNxK"},
};

#define CASE_COUNT (sizeof cases / sizeof cases[0])

static void apple_usage(FILE *out)
{
    fprintf(out,
            "usage: bm apple <case>... | all | list [--size <s>]... "
            "[--reps <n>] [--quick]\n"
            "                [--json-out <file>]\n"
            "                [--tile bm,bn,bk,sg_m,sg_n,pad,swizzle,stages]\n\n%s.\n\n"
            "Runs each case at each size and checks its output against a CPU\n"
            "reference: bit for bit for adds and copies, inside the "
            "first-order\nsummation bound k * u * sum|ab| + u_out * |ref| for "
            "sums, dots and\nmatrix products (256 sampled entries for a "
            "product, and the check must\nreject one entry moved outside it)."
            " Sums and dots also run once on\nsparse integer inputs, whose sum "
            "any order gives exactly, checked bit for\nbit. A failed check "
            "exits 1.\n\n"
            "MPSGraph runs at its default optimizationLevel, Level1, whose "
            "placement\npass may send work to the Neural Engine; the "
            "gemm.graph0 cases set Level0,\nwhich keeps it on the GPU.\n\n"
            "MPS and own kernels are timed from the command buffer's GPU "
            "timestamps.\nMPSGraph and launch cases are timed from before "
            "the command buffer is\nmade to the return of "
            "waitUntilCompleted, because MPSGraph can run work\nthe "
            "timestamps do not see; a reading on that clock equals its own\n"
            "wall_median_ns and is not comparable with a GPU-timed one. Each\n"
            "line names the clock its median came from in clock=.\nCPU cases "
            "time back-to-back calls with "
            "the\nsystem counter, enough per sample to cover about 65536 "
            "elements or 4M\nflops, and report per call. Every result "
            "carries its raw samples, the\nclocks around the run, the load "
            "average before it, and the ceiling it\nis judged against:\n"
            "  GPU      the larger of bytes at %.0f GB/s (bm gpu saxpy) and "
            "flops at\n"
            "           peak.f32 or peak.f16, measured first in the same run;"
            "\n           for MPSGraph, plus launch.own at 1 op per buffer\n"
            "  launch   launch.own at the same ops per buffer, measured first\n"
            "  cpu      bytes at %.0f GB/s (bm mem, 10 threads)\n"
            "  none     cpu.sgemm: no measured CPU matrix peak\n"
            "fraction is ideal over median; saved_ns is median minus ideal. "
            "Results\nwith bytes also give fraction_of_273, the bytes at "
            "%.0f GB/s.\n\n"
            "  --size <s>        run only these sizes (repeatable); n, RxC "
            "or MxNxK\n"
            "  --reps <n>        exactly n samples after 5 warmup calls\n"
            "                    (default: at least 30 samples and 200 ms)\n"
            "  --quick           each case at one small size, 10 samples\n"
            "  --json-out <file> write every result as a results document\n"
            "  --tile <block>    run gemm.ours on this bm,bn,bk,sg_m,sg_n,pad,\n"
            "                    swizzle,stages instead of the block it\n"
            "                    chooses, so a sweep of alternatives stays in\n"
            "                    one process\n"
            "  --encode <mode>   run gemm.ours with its passes encoded auto\n"
            "                    (concurrent when it has more than one),\n"
            "                    serial or concurrent\n"
            "  --split <mode>    plan gemm.ours with the last blocks past the\n"
            "                    edge of C folded into the main dispatch (fold),\n"
            "                    in passes of their own (parts), or whichever\n"
            "                    auto costs less\n"
            "  --splits <n>      split k across n slices in gemm.ours (0 for\n"
            "                    auto, 1 to disable, 2..%u to force)\n\n"
            "cases and their default sizes:\n",
            cmd_apple_summary, BM_APPLE_SAXPY_GBS, BM_APPLE_CPU_GBS,
            BM_APPLE_PEAK_GBS, BM_GEMM_SPLITS_MAX);
    for (size_t c = 0; c < CASE_COUNT; c++) {
        fprintf(out, "  %-15s %s\n  %-15s sizes: %s\n", cases[c].name,
                cases[c].about, "", cases[c].sizes);
    }
}

bm_run_policy apple_policy(uint32_t reps)
{
    bm_run_policy policy = bm_run_policy_default();
    if (reps > 0) {
        policy.min_samples = reps;
        policy.max_samples = reps;
        policy.min_duration_ns = 0;
    }
    return policy;
}

bm_status apple_rate(bm_result *result, apple_outcome *out, const char *name,
                     double work_per_sample, double scale)
{
    bm_rate rate = {name, work_per_sample, scale};
    out->rate_name = name;
    return bm_result_set_rate(result, &rate);
}

bm_status apple_param(bm_result *result, const char *key, const char *format,
                      ...)
{
    char value[256];
    va_list args;
    va_start(args, format);
    vsnprintf(value, sizeof value, format, args);
    va_end(args);
    return bm_result_add_param(result, key, value);
}

static const apple_case *find_case(const char *name)
{
    for (size_t c = 0; c < CASE_COUNT; c++) {
        if (strcmp(cases[c].name, name) == 0) {
            return &cases[c];
        }
    }
    return NULL;
}

// Every result the invocation took, in order, and the floors later cases are
// judged against.
typedef struct apple_session {
    bm_result *results;
    size_t count;
    size_t capacity;
    uint32_t reps;
    bm_timer_test timer;
    int timer_ready;
    double peak_tflops[2];
    // launch.own medians by ops per buffer.
    uint64_t own_ops[16];
    double own_ns[16];
    size_t own_count;
    int failed_checks;
} apple_session;

static const char *param_of(const bm_result *result, const char *key)
{
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            return result->params[i].value;
        }
    }
    return NULL;
}

static bm_status run_one(apple_session *session, const apple_case *c,
                         const char *size, char *message, size_t message_size);

// Runs case name at size unless the session already holds that result.
static bm_status ensure(apple_session *session, const char *name,
                        const char *size, char *message, size_t message_size)
{
    for (size_t r = 0; r < session->count; r++) {
        const char *s = param_of(&session->results[r], "size");
        if (strcmp(session->results[r].name + 6, name) == 0 && s != NULL &&
            strcmp(s, size) == 0) {
            return BM_OK;
        }
    }
    return run_one(session, find_case(name), size, message, message_size);
}

static bm_status add_gap(bm_result *result, double median, double ideal,
                         const char *ceiling)
{
    bm_apple_gap gap;
    bm_status status = bm_apple_gap_compute(median, ideal, &gap);
    if (status != BM_OK) {
        return status;
    }
    status = apple_param(result, "ceiling", "%s", ceiling);
    if (status == BM_OK) {
        status = apple_param(result, "ideal_ns", "%.1f", gap.ideal_ns);
    }
    if (status == BM_OK) {
        status = apple_param(result, "fraction_of_ceiling", "%.4f",
                             gap.fraction);
    }
    if (status == BM_OK) {
        status = apple_param(result, "saved_ns", "%.1f", gap.saved_ns);
    }
    return status;
}

// launch.own's median at ops per buffer, or 0 when the session has none.
static double own_floor(const apple_session *session, uint64_t ops)
{
    double floor_ns = 0.0;
    for (size_t i = 0; i < session->own_count; i++) {
        if (session->own_ops[i] == ops) {
            floor_ns = session->own_ns[i];
        }
    }
    return floor_ns;
}

// Runs the floors c is judged against, unless the session holds them.
static bm_status prepare(apple_session *session, const apple_case *c,
                         uint64_t ops, char *message, size_t message_size)
{
    if (c->ceiling == APPLE_CEILING_GPU ||
        c->ceiling == APPLE_CEILING_GPU_WALL) {
        const char *peak = c->half ? "peak.f16" : "peak.f32";
        bm_status status = ensure(session, peak, find_case(peak)->sizes,
                                  message, message_size);
        if (status != BM_OK || c->ceiling == APPLE_CEILING_GPU) {
            return status;
        }
        ops = 1;
    }
    if (c->ceiling == APPLE_CEILING_LAUNCH ||
        c->ceiling == APPLE_CEILING_GPU_WALL) {
        char size[24];
        snprintf(size, sizeof size, "%llu", (unsigned long long)ops);
        return ensure(session, "launch.own", size, message, message_size);
    }
    return BM_OK;
}

static bm_status judge(apple_session *session, const apple_case *c,
                       const apple_request *request, const apple_outcome *out,
                       bm_result *result)
{
    double median = bm_apple_per_call_ns(result->summary.median, out->calls);
    char ceiling[96];
    bm_status status = BM_OK;
    switch (c->ceiling) {
    case APPLE_CEILING_SELF:
        if (strcmp(c->name, "launch.own") == 0 &&
            session->own_count < sizeof session->own_ops /
                                     sizeof session->own_ops[0]) {
            session->own_ops[session->own_count] = request->dims[0];
            session->own_ns[session->own_count++] = median;
        }
        if (strncmp(c->name, "peak.", 5) == 0) {
            session->peak_tflops[c->half] =
                bm_rate_from_ns(&result->rate, median);
        }
        return apple_param(result, "ceiling", "self");
    case APPLE_CEILING_GPU:
    case APPLE_CEILING_GPU_WALL: {
        const char *peak = c->half ? "peak.f16" : "peak.f32";
        double tflops = session->peak_tflops[c->half];
        double ideal = bm_apple_ideal_ns(out->bytes, BM_APPLE_SAXPY_GBS,
                                         out->flops, tflops);
        int n = snprintf(ceiling, sizeof ceiling,
                         "roofline %.0fGB/s %s %.3fTFLOPS",
                         BM_APPLE_SAXPY_GBS, peak, tflops);
        if (c->ceiling == APPLE_CEILING_GPU_WALL) {
            double floor_ns = own_floor(session, 1);
            ideal += floor_ns;
            snprintf(ceiling + n, sizeof ceiling - (size_t)n,
                     " + launch.own 1 %.1fus", floor_ns / 1e3);
        }
        status = add_gap(result, median, ideal, ceiling);
        break;
    }
    case APPLE_CEILING_LAUNCH: {
        char size[24];
        snprintf(size, sizeof size, "%llu",
                 (unsigned long long)request->dims[0]);
        double floor_ns = own_floor(session, request->dims[0]);
        snprintf(ceiling, sizeof ceiling, "launch.own %s", size);
        status = add_gap(result, median, floor_ns, ceiling);
        break;
    }
    case APPLE_CEILING_CPU:
        snprintf(ceiling, sizeof ceiling, "%.0fGB/s", BM_APPLE_CPU_GBS);
        status = add_gap(result, median,
                         bm_apple_ideal_ns(out->bytes, BM_APPLE_CPU_GBS, 0, 0),
                         ceiling);
        break;
    case APPLE_CEILING_NONE:
        return apple_param(result, "ceiling", "none");
    }
    if (status == BM_OK && out->bytes > 0) {
        status = apple_param(
            result, "fraction_of_273", "%.4f",
            bm_apple_ideal_ns(out->bytes, BM_APPLE_PEAK_GBS, 0, 0) / median);
    }
    return status;
}

static bm_result *push_result(apple_session *session)
{
    if (session->count == session->capacity) {
        size_t capacity = session->capacity == 0 ? 32 : 2 * session->capacity;
        bm_result *grown =
            realloc(session->results, capacity * sizeof *grown);
        if (grown == NULL) {
            return NULL;
        }
        session->results = grown;
        session->capacity = capacity;
    }
    bm_result *result = &session->results[session->count++];
    bm_result_init(result);
    return result;
}

static void print_result(const bm_result *result, const apple_outcome *out)
{
    const char *fraction = param_of(result, "fraction_of_ceiling");
    const char *saved = param_of(result, "saved_ns");
    const char *f273 = param_of(result, "fraction_of_273");
    printf("%s size=%s calls=%u median_ns=%.1f p5_ns=%.1f p95_ns=%.1f n=%zu "
           "rate=%.4g%s ceiling=\"%s\" fraction=%s saved_ns=%s "
           "fraction_of_273=%s check=%s [%s] load=%s",
           result->name, param_of(result, "size"), out->calls,
           bm_apple_per_call_ns(result->summary.median, out->calls),
           bm_apple_per_call_ns(result->summary.p5, out->calls),
           bm_apple_per_call_ns(result->summary.p95, out->calls),
           result->summary.n,
           bm_rate_from_ns(&result->rate, result->summary.median),
           out->rate_name, param_of(result, "ceiling"),
           fraction != NULL ? fraction : "none",
           saved != NULL ? saved : "none", f273 != NULL ? f273 : "none",
           out->check_pass ? "pass" : "FAIL", out->check,
           param_of(result, "load_avg_1m"));
    // Which clock median_ns came from: a case timed from before the command
    // buffer is made to the return of waitUntilCompleted reads its own wall
    // time here, so a reader comparing this line with another case's must know
    // that the two are not on one clock.
    const char *clock_name = param_of(result, "clock");
    if (clock_name != NULL) {
        printf(" clock=%s", clock_name);
    }
    const char *gpu_median = param_of(result, "gpu_median_ns");
    if (gpu_median != NULL) {
        printf(" gpu_median_ns=%s wall_median_ns=%s split=%s", gpu_median,
               param_of(result, "wall_median_ns"),
               param_of(result, "split_buffers"));
    }
    bm_gpu_power_state state;
    if (bm_gpu_chase_power_state(result, &state) == BM_OK) {
        printf(" gpu_w=%.3f gpu_state=%s:%.0f%%", state.gpu_w, state.state,
               100.0 * state.state_share);
    }
    putchar('\n');
    fflush(stdout);
}

static bm_status run_one(apple_session *session, const apple_case *c,
                         const char *size, char *message, size_t message_size)
{
    apple_request request = {.name = c->name, .reps = session->reps};
    if (bm_apple_parse_size(size, request.dims, &request.dim_count) != BM_OK) {
        snprintf(message, message_size, "%s: bad size '%s'", c->name, size);
        return BM_ERR_ARG;
    }
    if (c->gpu && !session->timer_ready) {
        bm_status status = bm_timer_measure(&session->timer, NULL);
        if (status == BM_OK) {
            status = bm_timer_measure_gpu(&session->timer, message,
                                          message_size);
        }
        if (status != BM_OK) {
            return status;
        }
        session->timer_ready = 1;
    }
    request.timer = c->gpu ? &session->timer : NULL;
    bm_status status =
        prepare(session, c, request.dims[0], message, message_size);
    if (status != BM_OK) {
        return status;
    }

    double load[3] = {0, 0, 0};
    getloadavg(load, 3);
    bm_result *result = push_result(session);
    if (result == NULL) {
        snprintf(message, message_size, "cannot hold another result");
        return BM_ERR_MEMORY;
    }
    size_t index = session->count - 1;
    apple_outcome out = {.calls = 1};
    status = c->gpu ? apple_gpu_run(&request, result, &out, message,
                                              message_size)
                              : apple_cpu_run(&request, result, &out, message,
                                              message_size);
    struct {
        const char *key;
        const char *format;
        double value;
    } numbers[] = {
        {"bytes", "%.0f", out.bytes},
        {"flops", "%.0f", out.flops},
        {"load_avg_1m", "%.2f", load[0]},
    };
    if (status == BM_OK) {
        status = apple_param(result, "case", "%s", c->name);
    }
    if (status == BM_OK) {
        status = apple_param(result, "size", "%s", size);
    }
    for (size_t k = 0; status == BM_OK && k < 3; k++) {
        status = apple_param(result, numbers[k].key, numbers[k].format,
                             numbers[k].value);
    }
    if (status == BM_OK) {
        status = apple_param(result, "check", "%s [%s]",
                             out.check_pass ? "pass" : "fail", out.check);
    }
    if (status == BM_OK) {
        status = judge(session, c, &request, &out, result);
    }
    if (status != BM_OK) {
        bm_result_free(&session->results[index]);
        if (index + 1 < session->count) {
            memmove(&session->results[index], &session->results[index + 1],
                    (session->count - index - 1) * sizeof *session->results);
        }
        session->count--;
        if (message[0] == '\0') {
            snprintf(message, message_size, "%s %s: %s", c->name, size,
                     bm_status_str(status));
        }
        return status;
    }
    if (!out.check_pass) {
        session->failed_checks++;
    }
    print_result(result, &out);
    return BM_OK;
}

// Runs every size in the space-separated list.
static bm_status run_sizes(apple_session *session, const apple_case *c,
                           const char *list, char *message,
                           size_t message_size)
{
    char sizes[512];
    snprintf(sizes, sizeof sizes, "%s", list);
    char *save = NULL;
    for (char *size = strtok_r(sizes, " ", &save); size != NULL;
         size = strtok_r(NULL, " ", &save)) {
        bm_status status = run_one(session, c, size, message, message_size);
        if (status != BM_OK) {
            return status;
        }
    }
    return BM_OK;
}

static int write_document(const char *path, const apple_session *session)
{
    bm_device_info machine;
    bm_status status = bm_device_info_read(&machine);
    if (status == BM_OK) {
        status = bm_results_write_json_file(path, &machine, session->results,
                                            session->count);
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: apple: cannot write '%s': %s\n", path,
                status == BM_ERR_WRITE ? strerror(errno)
                                       : bm_status_str(status));
        return 0;
    }
    return 1;
}

// Reads "bm,bn,bk,sg_m,sg_n,pad,swizzle,stages" into tile. Returns 1 when all
// eight fields are there and a kernel can be built for the tile in at least one
// precision.
static int parse_tile(const char *value, bm_gemm_tile *tile)
{
    uint32_t field[8];
    const char *p = value;
    for (int i = 0; i < 8; i++) {
        char *end = NULL;
        if (*p < '0' || *p > '9') {
            return 0;
        }
        errno = 0;
        unsigned long n = strtoul(p, &end, 10);
        if (end == p || errno != 0 || n > 4096) {
            return 0;
        }
        field[i] = (uint32_t)n;
        if (i < 7 ? *end != ',' : *end != '\0') {
            return 0;
        }
        p = end + 1;
    }
    *tile = (bm_gemm_tile){
        .bm = field[0], .bn = field[1],      .bk = field[2],
        .sg_m = field[3], .sg_n = field[4],  .pad = field[5],
        .swizzle = field[6], .stages = field[7],
    };
    return bm_gemm_tile_check(tile, 2) == BM_OK ||
           bm_gemm_tile_check(tile, 4) == BM_OK;
}

// Reads the name of a mode into mode, the value it stands for. Returns 1 when
// the name is one of serial, concurrent, auto.
static int parse_encode(const char *value, int *mode)
{
    if (strcmp(value, "auto") == 0) {
        *mode = BM_GEMM_ENCODE_AUTO;
    } else if (strcmp(value, "serial") == 0) {
        *mode = BM_GEMM_ENCODE_SERIAL;
    } else if (strcmp(value, "concurrent") == 0) {
        *mode = BM_GEMM_ENCODE_CONCURRENT;
    } else {
        return 0;
    }
    return 1;
}

// Reads the name of a mode into mode, the value it stands for. Returns 1 when
// the name is one of auto, fold, parts.
static int parse_split(const char *value, int *mode)
{
    if (strcmp(value, "auto") == 0) {
        *mode = BM_GEMM_SPLIT_AUTO;
    } else if (strcmp(value, "fold") == 0) {
        *mode = BM_GEMM_SPLIT_FOLD;
    } else if (strcmp(value, "parts") == 0) {
        *mode = BM_GEMM_SPLIT_PARTS;
    } else {
        return 0;
    }
    return 1;
}

int cmd_apple(int argc, char **argv)
{
    const apple_case *chosen[CASE_COUNT];
    size_t chosen_count = 0;
    // A sweep of a few hundred sizes stays in one process, which is what makes
    // its readings comparable.
    char sizes[16384] = "";
    const char *json_path = NULL;
    int quick = 0;
    bm_gemm_tile tile;
    int have_tile = 0;
    int encode_mode = BM_GEMM_ENCODE_AUTO;
    int split_mode = BM_GEMM_SPLIT_AUTO;
    uint32_t splits_override = 0;
    apple_session session = {0};
    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            apple_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(arg, "list") == 0) {
            for (size_t c = 0; c < CASE_COUNT; c++) {
                printf("%s\n", cases[c].name);
            }
            return EXIT_SUCCESS;
        }
        if (strcmp(arg, "--quick") == 0) {
            quick = 1;
            continue;
        }
        if (strcmp(arg, "all") == 0) {
            for (size_t c = 0; c < CASE_COUNT; c++) {
                chosen[c] = &cases[c];
            }
            chosen_count = CASE_COUNT;
            continue;
        }
        if (arg[0] != '-') {
            const apple_case *c = find_case(arg);
            if (c == NULL) {
                fprintf(stderr, "bm: apple: unknown case '%s'\n", arg);
                return 2;
            }
            if (chosen_count == CASE_COUNT) {
                fprintf(stderr, "bm: apple: too many cases\n");
                return 2;
            }
            chosen[chosen_count++] = c;
            continue;
        }
        if (i + 1 == argc) {
            fprintf(stderr, "bm: apple: %s needs a value\n", arg);
            apple_usage(stderr);
            return 2;
        }
        const char *value = argv[++i];
        if (strcmp(arg, "--size") == 0) {
            uint64_t dims[3];
            int count = 0;
            if (bm_apple_parse_size(value, dims, &count) != BM_OK) {
                fprintf(stderr, "bm: apple: --size wants n, RxC or MxNxK, "
                                "not '%s'\n",
                        value);
                return 2;
            }
            if (strlen(sizes) + strlen(value) + 2 > sizeof sizes) {
                fprintf(stderr, "bm: apple: --size list past %zu bytes; "
                                "run the rest as a second invocation\n",
                        sizeof sizes);
                return 2;
            }
            strcat(sizes, sizes[0] != '\0' ? " " : "");
            strcat(sizes, value);
        } else if (strcmp(arg, "--reps") == 0) {
            char *end = NULL;
            errno = 0;
            unsigned long reps = strtoul(value, &end, 10);
            if (value[0] < '1' || value[0] > '9' || *end != '\0' ||
                errno != 0 || reps > 100000) {
                fprintf(stderr, "bm: apple: --reps wants a count from 1 to "
                                "100000, not '%s'\n",
                        value);
                return 2;
            }
            session.reps = (uint32_t)reps;
        } else if (strcmp(arg, "--tile") == 0) {
            if (!parse_tile(value, &tile)) {
                fprintf(stderr, "bm: apple: --tile wants "
                                "bm,bn,bk,sg_m,sg_n,pad,swizzle,stages, not "
                                "'%s'\n",
                        value);
                return 2;
            }
            have_tile = 1;
        } else if (strcmp(arg, "--encode") == 0) {
            if (!parse_encode(value, &encode_mode)) {
                fprintf(stderr, "bm: apple: --encode wants auto, serial or "
                                "concurrent, not '%s'\n",
                        value);
                return 2;
            }
        } else if (strcmp(arg, "--split") == 0) {
            if (!parse_split(value, &split_mode)) {
                fprintf(stderr, "bm: apple: --split wants auto, fold or "
                                "parts, not '%s'\n",
                        value);
                return 2;
            }
        } else if (strcmp(arg, "--splits") == 0) {
            char *end = NULL;
            errno = 0;
            unsigned long count = strtoul(value, &end, 10);
            if (value[0] < '0' || value[0] > '9' || *end != '\0' ||
                errno != 0 || count > BM_GEMM_SPLITS_MAX) {
                fprintf(stderr, "bm: apple: --splits wants a count from 0 to "
                                "%u, not '%s'\n",
                        BM_GEMM_SPLITS_MAX, value);
                return 2;
            }
            splits_override = (uint32_t)count;
        } else if (strcmp(arg, "--json-out") == 0) {
            json_path = value;
        } else {
            fprintf(stderr, "bm: apple: unknown option '%s'\n", arg);
            apple_usage(stderr);
            return 2;
        }
    }
    if (chosen_count == 0) {
        fprintf(stderr, "bm: apple: name a case, all or list\n");
        apple_usage(stderr);
        return 2;
    }
    if (quick && session.reps == 0) {
        session.reps = 10;
    }
    bm_gemm_tile_override_set(have_tile ? &tile : NULL);
    bm_gemm_encode_mode_set(encode_mode);
    bm_gemm_split_set(split_mode);
    bm_gemm_splits_set(splits_override);

    int exit_code = EXIT_SUCCESS;
    char message[512] = "";
    for (size_t c = 0; c < chosen_count; c++) {
        const char *list = sizes[0] != '\0' ? sizes
                           : quick          ? chosen[c]->quick
                                            : chosen[c]->sizes;
        bm_status status =
            run_sizes(&session, chosen[c], list, message, sizeof message);
        if (status != BM_OK) {
            fprintf(stderr, "bm: apple: %s\n", message);
            exit_code = status == BM_ERR_ARG ? 2 : EXIT_FAILURE;
            break;
        }
    }
    if (session.failed_checks > 0) {
        fprintf(stderr, "bm: apple: %d result(s) failed the output check\n",
                session.failed_checks);
        exit_code = EXIT_FAILURE;
    }
    if (json_path != NULL && session.count > 0 &&
        !write_document(json_path, &session)) {
        exit_code = EXIT_FAILURE;
    }
    for (size_t r = 0; r < session.count; r++) {
        bm_result_free(&session.results[r]);
    }
    free(session.results);
    if (fflush(stdout) != 0) {
        exit_code = EXIT_FAILURE;
    }
    return exit_code;
}
