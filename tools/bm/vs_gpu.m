// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple_gap.h"
#include "gpu_chain.h"
#include "gpu_submit.h"
#include "sgemm_hetero.h"
#include "vs.h"

#include <baremetal/status.h>
#include <baremetal/timing.h>

// The pieces a GPU case times. Ours are the two ways the library runs the same
// chain; Apple's are the public calls that compute it, MPSGraph for the four
// elementwise ops and MPSMatrixSum for a chain of adds.
typedef enum gpu_piece {
    PIECE_FUSED = 0,
    PIECE_ENCODED = 1,
    PIECE_GRAPH = 2,
    PIECE_MPS_SUM = 3,
} gpu_piece;

static const char *piece_name(gpu_piece piece)
{
    switch (piece) {
    // One word each: bm vs splits a case's trials on spaces to find the
    // fastest, and a name with a space in it splits into two.
    case PIECE_FUSED:
        return "own-fused";
    case PIECE_ENCODED:
        return "own-per-op";
    case PIECE_GRAPH:
        return "MPSGraph";
    case PIECE_MPS_SUM:
        return "MPSMatrixSum";
    }
    return "?";
}

// The ops a chain piece runs, and the mode the library's side uses.
static int piece_mode(gpu_piece piece, bm_chain_mode *mode)
{
    switch (piece) {
    case PIECE_FUSED:
        *mode = BM_CHAIN_FUSED;
        return 1;
    case PIECE_ENCODED:
        *mode = BM_CHAIN_ENCODED;
        return 1;
    default:
        return 0;
    }
}

// A candidate's trial: 1 ms of warm calls, then this many timed ones, one call
// each.
#define GPU_TRIAL_SAMPLES 9
#define GPU_TRIAL_WARM_NS 1000000ull
#define GPU_MAX_CANDIDATES 4

// What one (case, size) puts against what: ours is always a piece of the
// library, the base is Apple's best call or, for the split cases, the library's
// other shape.
typedef struct gpu_case_shape {
    unsigned ops;
    gpu_piece ours;
    gpu_piece base[GPU_MAX_CANDIDATES];
    int base_count;
} gpu_case_shape;

typedef struct gpu_pair {
    bm_submit *submit;
    bm_chain *chain;
    unsigned ops;
    size_t n;
    int base_count;
    gpu_piece base_candidates[GPU_MAX_CANDIDATES];
    gpu_piece base;
    gpu_piece ours;
    // The way each side waits, picked by its trial.
    bm_submit_completion completion[2];
    char trial_text[192];
} gpu_pair;

// The Apple side's device objects, held for the process the way bm apple holds
// its own: one case runs at a time, so a new case replaces the last.
static struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signals;
    id<MTLBuffer> x;
    id<MTLBuffer> y;
    id<MTLBuffer> out;
    MPSGraph *graph;
    NSDictionary *feeds;
    NSDictionary *results;
    MPSMatrixSum *sum;
    NSArray<MPSMatrix *> *sources;
    MPSMatrix *target;
} gpu_apple;

static void set_message(char *message, size_t size, const char *text)
{
    if (message != NULL && size > 0) {
        snprintf(message, size, "%s", text);
    }
}

static bm_status new_apple_buffer(size_t bytes, id<MTLBuffer> *out)
{
    *out = [gpu_apple.device newBufferWithLength:bytes > 0 ? bytes : 4
                                         options:MTLResourceStorageModeShared];
    return *out != nil ? BM_OK : BM_ERR_MEMORY;
}

static MPSGraphTensorData *tensor_of(id<MTLBuffer> buffer, size_t n)
{
    return [[MPSGraphTensorData alloc]
        initWithMTLBuffer:buffer
                    shape:@[ @(n) ]
                 dataType:MPSDataTypeFloat32];
}

static bm_status open_apple(char *message, size_t message_size)
{
    if (gpu_apple.device != nil) {
        return BM_OK;
    }
    gpu_apple.device = MTLCreateSystemDefaultDevice();
    if (gpu_apple.device == nil) {
        set_message(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    gpu_apple.queue = [gpu_apple.device newCommandQueue];
    gpu_apple.event = [gpu_apple.device newSharedEvent];
    if (gpu_apple.queue == nil || gpu_apple.event == nil) {
        set_message(message, message_size,
                    "Metal refused the command queue or the shared event");
        return BM_ERR_METAL;
    }
    return BM_OK;
}

// Commits buffer and waits the way completion says.
static bm_status submit_apple(id<MTLCommandBuffer> buffer,
                              bm_submit_completion completion,
                              bm_gpu_timing *out)
{
    if (completion == BM_SUBMIT_SPIN) {
        uint64_t value = ++gpu_apple.signals;
        [buffer encodeSignalEvent:gpu_apple.event value:value];
        return bm_gpu_time_event(buffer, gpu_apple.event, value, out);
    }
    return bm_gpu_time(buffer, out);
}

// One call of the MPSGraph chain, in a command buffer that wraps the queue's
// own the way MPSGraph's public interface takes one.
static bm_status graph_call(bm_submit_completion completion, bm_gpu_timing *out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> root = [gpu_apple.queue commandBuffer];
        if (root == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *buffer =
            [MPSCommandBuffer commandBufferWithCommandBuffer:root];
        [gpu_apple.graph encodeToCommandBuffer:buffer
                                        feeds:gpu_apple.feeds
                             targetOperations:nil
                            resultsDictionary:gpu_apple.results
                          executionDescriptor:nil];
        return submit_apple(root, completion, out);
    }
}

// One call of MPSMatrixSum over two 1 by n matrices, which is the add MPS
// itself provides.
static bm_status sum_call(bm_submit_completion completion, bm_gpu_timing *out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> buffer = [gpu_apple.queue commandBuffer];
        if (buffer == nil) {
            return BM_ERR_METAL;
        }
        [gpu_apple.sum encodeToCommandBuffer:buffer
                              sourceMatrices:gpu_apple.sources
                                resultMatrix:gpu_apple.target
                                 scaleVector:nil
                                offsetVector:nil
                                  biasVector:nil
                                  startIndex:0];
        return submit_apple(buffer, completion, out);
    }
}

static bm_status piece_call(gpu_pair *pair, gpu_piece piece, int side,
                            bm_gpu_timing *out)
{
    bm_chain_mode mode;
    if (piece_mode(piece, &mode)) {
        return bm_chain_run(pair->chain, mode, pair->completion[side], out);
    }
    if (piece == PIECE_GRAPH) {
        return graph_call(pair->completion[side], out);
    }
    return sum_call(pair->completion[side], out);
}

// One sample makes calls calls of the side's piece and counts their round trips
// end to end, which is what a caller of either library waits for.
static bm_status gpu_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    gpu_pair *pair = state;
    gpu_piece piece = side == VS_BASE ? pair->base : pair->ours;
    uint64_t total = 0;
    for (uint32_t c = 0; c < calls; c++) {
        bm_gpu_timing timing;
        bm_status status = piece_call(pair, piece, side, &timing);
        if (status != BM_OK) {
            return status;
        }
        total += timing.wall_ns;
    }
    *ns = total;
    return BM_OK;
}

static void gpu_release(void *state)
{
    gpu_pair *pair = state;
    if (pair == NULL) {
        return;
    }
    bm_chain_close(pair->chain);
    bm_submit_close(pair->submit);
    gpu_apple.graph = nil;
    gpu_apple.feeds = nil;
    gpu_apple.results = nil;
    gpu_apple.sum = nil;
    gpu_apple.sources = nil;
    gpu_apple.target = nil;
    gpu_apple.x = nil;
    gpu_apple.y = nil;
    gpu_apple.out = nil;
    free(pair);
}

static int compare_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

// The median call time of one side waiting one way: GPU_TRIAL_WARM_NS of warm
// calls, then GPU_TRIAL_SAMPLES timed ones.
static bm_status time_piece(gpu_pair *pair, int side,
                            bm_submit_completion completion, double *per_call_ns)
{
    pair->completion[side] = completion;
    uint64_t warmed = 0;
    bm_status status = BM_OK;
    while (status == BM_OK && warmed < GPU_TRIAL_WARM_NS) {
        uint64_t ns = 0;
        status = gpu_sample(pair, side, 1, &ns);
        warmed += ns > 0 ? ns : 1;
    }
    uint64_t times[GPU_TRIAL_SAMPLES];
    for (int i = 0; status == BM_OK && i < GPU_TRIAL_SAMPLES; i++) {
        status = gpu_sample(pair, side, 1, &times[i]);
    }
    if (status != BM_OK) {
        return status;
    }
    qsort(times, GPU_TRIAL_SAMPLES, sizeof times[0], compare_u64);
    *per_call_ns = (double)times[GPU_TRIAL_SAMPLES / 2];
    return BM_OK;
}

// Runs one side's piece both ways of waiting and keeps the faster, which is how
// each side gets its own best submission rather than one the harness imposes.
static bm_status choose_completion(gpu_pair *pair, gpu_piece piece, int side,
                                   char *message, size_t message_size)
{
    static const bm_submit_completion ways[2] = {BM_SUBMIT_WAIT, BM_SUBMIT_SPIN};
    gpu_piece kept = side == VS_BASE ? pair->base : pair->ours;
    if (side == VS_BASE) {
        pair->base = piece;
    } else {
        pair->ours = piece;
    }
    double best = INFINITY;
    bm_submit_completion fastest = BM_SUBMIT_WAIT;
    bm_status status = BM_OK;
    for (int i = 0; i < 2 && status == BM_OK; i++) {
        double ns = INFINITY;
        status = time_piece(pair, side, ways[i], &ns);
        if (status == BM_OK) {
            size_t used = strlen(pair->trial_text);
            snprintf(pair->trial_text + used, sizeof pair->trial_text - used,
                     "%s%s/%s=%.4g", used > 0 ? " " : "", piece_name(piece),
                     bm_submit_completion_name(ways[i]), ns);
            if (ns < best) {
                best = ns;
                fastest = ways[i];
            }
        }
    }
    if (side == VS_BASE) {
        pair->base = kept;
    } else {
        pair->ours = kept;
    }
    if (status != BM_OK) {
        snprintf(message, message_size, "%s: %s", piece_name(piece),
                 bm_status_str(status));
        return status;
    }
    pair->completion[side] = fastest;
    return BM_OK;
}

// Checks one side's output against the exact chain. Ours must reproduce it bit
// for bit; Apple's chain of separate multiply and add steps rounds once more
// than the kernel's fma, so it is held to the bound those extra roundings allow.
static void check_output(gpu_pair *pair, int side, const float *got,
                         const float *want, int *pass, char *text,
                         size_t size)
{
    uint64_t differ = 0;
    double worst = 0.0;
    double tolerance = 0.0;
    for (size_t i = 0; i < pair->n; i++) {
        if (memcmp(&got[i], &want[i], sizeof want[i]) == 0) {
            continue;
        }
        differ++;
        double error = fabs((double)got[i] - (double)want[i]);
        double allowed =
            8.0 * (double)(pair->ops + 1) * BM_APPLE_U_F32 *
            fabs((double)want[i]);
        worst = error > worst ? error : worst;
        tolerance = allowed > tolerance ? allowed : tolerance;
    }
    if (side == VS_OURS) {
        *pass = differ == 0;
        snprintf(text, size, "exact mismatches=%llu",
                 (unsigned long long)differ);
    } else if (differ == 0) {
        *pass = 1;
        snprintf(text, size, "exact (every element)");
    } else {
        *pass = worst <= tolerance;
        snprintf(text, size, "bound worst=%.3g tol=%.3g differ=%llu", worst,
                 tolerance, (unsigned long long)differ);
    }
}

// The MPSGraph chain of ops ops over x and y: the four ops in the same order,
// with the fma written as the multiply and add MPSGraph has.
static bm_status build_graph(unsigned ops, size_t n, char *message,
                             size_t message_size)
{
    @autoreleasepool {
        MPSGraph *graph = [MPSGraph new];
        if (graph == nil) {
            set_message(message, message_size, "MPSGraph refused the chain");
            return BM_ERR_METAL;
        }
        MPSGraphTensor *xt = [graph placeholderWithShape:@[ @(n) ]
                                                dataType:MPSDataTypeFloat32
                                                    name:nil];
        MPSGraphTensor *yt = [graph placeholderWithShape:@[ @(n) ]
                                                dataType:MPSDataTypeFloat32
                                                    name:nil];
        MPSGraphTensor *a = [graph constantWithScalar:BM_CHAIN_A
                                                shape:@[ @1 ]
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c = xt;
        for (unsigned op = 0; op < ops; op++) {
            switch (bm_chain_op_at(op)) {
            case 0:
                c = [graph additionWithPrimaryTensor:c
                                     secondaryTensor:yt
                                                name:nil];
                break;
            case 1:
                c = [graph multiplicationWithPrimaryTensor:c
                                           secondaryTensor:yt
                                                      name:nil];
                break;
            case 2: {
                MPSGraphTensor *scaled =
                    [graph multiplicationWithPrimaryTensor:c
                                           secondaryTensor:a
                                                      name:nil];
                c = [graph additionWithPrimaryTensor:scaled
                                     secondaryTensor:yt
                                                name:nil];
                break;
            }
            default:
                c = [graph maximumWithPrimaryTensor:c
                                    secondaryTensor:yt
                                               name:nil];
                break;
            }
        }
        gpu_apple.graph = graph;
        gpu_apple.feeds =
            @{xt : tensor_of(gpu_apple.x, n), yt : tensor_of(gpu_apple.y, n)};
        gpu_apple.results = @{c : tensor_of(gpu_apple.out, n)};
    }
    return BM_OK;
}

// MPSMatrixSum over the two 1 by n matrices, which computes x + y.
static bm_status build_mps_sum(size_t n, char *message, size_t message_size)
{
    MPSMatrixDescriptor *descriptor =
        [MPSMatrixDescriptor matrixDescriptorWithRows:1
                                             columns:n
                                            rowBytes:n * sizeof(float)
                                            dataType:MPSDataTypeFloat32];
    gpu_apple.sum = [[MPSMatrixSum alloc] initWithDevice:gpu_apple.device
                                                  count:2
                                                   rows:1
                                                columns:n
                                              transpose:NO];
    if (gpu_apple.sum == nil) {
        set_message(message, message_size, "MPS refused the matrix sum");
        return BM_ERR_METAL;
    }
    gpu_apple.sources = @[
        [[MPSMatrix alloc] initWithBuffer:gpu_apple.x descriptor:descriptor],
        [[MPSMatrix alloc] initWithBuffer:gpu_apple.y descriptor:descriptor],
    ];
    gpu_apple.target = [[MPSMatrix alloc] initWithBuffer:gpu_apple.out
                                             descriptor:descriptor];
    return BM_OK;
}

// What a case name asks for: the ops of its chain, the library piece it times
// as ours, and the pieces the base may use.
static bm_status case_shape(const char *name, gpu_case_shape *shape)
{
    shape->base_count = 0;
    shape->ours = PIECE_FUSED;
    if (strcmp(name, "gpu.tiny") == 0) {
        shape->ops = 1;
        shape->base[shape->base_count++] = PIECE_GRAPH;
        shape->base[shape->base_count++] = PIECE_MPS_SUM;
        return BM_OK;
    }
    if (strcmp(name, "gpu.chain.16") == 0) {
        shape->ops = 16;
        shape->base[shape->base_count++] = PIECE_GRAPH;
        return BM_OK;
    }
    if (strcmp(name, "gpu.chain.16.encode") == 0) {
        shape->ops = 16;
        shape->base[shape->base_count++] = PIECE_ENCODED;
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status check_piece(gpu_pair *pair, gpu_piece piece, int side,
                             const float *want, int *pass, char *text,
                             size_t size, char *message, size_t message_size)
{
    bm_gpu_timing timing;
    bm_status status = piece_call(pair, piece, side, &timing);
    if (status != BM_OK) {
        snprintf(message, message_size, "%s: %s", piece_name(piece),
                 bm_status_str(status));
        return status;
    }
    bm_chain_mode mode;
    const float *got;
    if (piece_mode(piece, &mode)) {
        got = bm_chain_output(pair->chain, mode);
    } else {
        got = (const float *)gpu_apple.out.contents;
    }
    check_output(pair, side, got, want, pass, text, size);
    return BM_OK;
}

static bm_status chain_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    gpu_case_shape shape;
    if (case_shape(request->name, &shape) != BM_OK) {
        snprintf(message, message_size, "%s is not a GPU case", request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != 1) {
        snprintf(message, message_size, "%s takes a size of n", request->name);
        return BM_ERR_ARG;
    }
    size_t n = (size_t)request->dims[0];
    if (n == 0 || n > (1u << 24)) {
        snprintf(message, message_size, "%s: n out of range", request->name);
        return BM_ERR_ARG;
    }
    bm_status status = open_apple(message, message_size);
    if (status != BM_OK) {
        return status;
    }
    gpu_pair *state = calloc(1, sizeof *state);
    if (state == NULL) {
        return BM_ERR_MEMORY;
    }
    state->ops = shape.ops;
    state->n = n;
    state->ours = shape.ours;
    state->base_count = shape.base_count;
    memcpy(state->base_candidates, shape.base,
           (size_t)shape.base_count * sizeof shape.base[0]);
    state->base = shape.base[0];

    status = bm_submit_open(&state->submit, message, message_size);
    if (status == BM_OK) {
        status = bm_chain_open(state->submit, shape.ops, n, &state->chain,
                               message, message_size);
    }
    // Apple's side gets its own copy of the same values, never the buffers ours
    // reads.
    id<MTLBuffer> x = nil;
    id<MTLBuffer> y = nil;
    id<MTLBuffer> out = nil;
    if (status == BM_OK) {
        status = new_apple_buffer(n * sizeof(float), &x);
    }
    if (status == BM_OK) {
        status = new_apple_buffer(n * sizeof(float), &y);
    }
    if (status == BM_OK) {
        status = new_apple_buffer(n * sizeof(float), &out);
    }
    if (status == BM_OK) {
        gpu_apple.x = x;
        gpu_apple.y = y;
        gpu_apple.out = out;
        memcpy(gpu_apple.x.contents, bm_chain_x(state->chain),
               n * sizeof(float));
        memcpy(gpu_apple.y.contents, bm_chain_y(state->chain),
               n * sizeof(float));
        memset(gpu_apple.out.contents, 0, n * sizeof(float));
        status = build_graph(shape.ops, n, message, message_size);
    }
    if (status == BM_OK && shape.base_count > 1) {
        status = build_mps_sum(n, message, message_size);
    }
    if (status != BM_OK) {
        gpu_release(state);
        if (message != NULL && message[0] == '\0') {
            snprintf(message, message_size, "%s: %s", request->name,
                     bm_status_str(status));
        }
        return status;
    }

    // The exact answer, from the same values in the same order.
    float *want = malloc(n * sizeof(float));
    if (want == NULL) {
        gpu_release(state);
        return BM_ERR_MEMORY;
    }
    bm_chain_reference(bm_chain_x(state->chain), bm_chain_y(state->chain), n,
                       shape.ops, BM_CHAIN_A, want);

    status = check_piece(state, state->ours, VS_OURS, want,
                         &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                         sizeof pair->check[VS_OURS], message, message_size);
    int best = -1;
    double best_ns = INFINITY;
    size_t used = 0;
    for (int c = 0; status == BM_OK && c < shape.base_count; c++) {
        int pass = 0;
        char text[sizeof pair->check[0]];
        status = check_piece(state, shape.base[c], VS_BASE, want, &pass, text,
                             sizeof text, message, message_size);
        if (status != BM_OK) {
            break;
        }
        double ns = INFINITY;
        if (pass) {
            status = choose_completion(state, shape.base[c], VS_BASE, message,
                                       message_size);
            if (status != BM_OK) {
                break;
            }
            status = time_piece(state, VS_BASE, state->completion[VS_BASE],
                                &ns);
            if (status != BM_OK) {
                break;
            }
        }
        used += (size_t)snprintf(pair->trials + used,
                                 sizeof pair->trials - used, "%s%s=%.4g",
                                 used == 0 ? "" : " ",
                                 piece_name(shape.base[c]), ns);
        if (best < 0 || ns < best_ns) {
            best = c;
            best_ns = ns;
            pair->check_pass[VS_BASE] = pass;
            memcpy(pair->check[VS_BASE], text,
                   sizeof pair->check[VS_BASE]);
        }
    }
    free(want);
    if (status == BM_OK) {
        // A base that failed every candidate keeps the first, so the run
        // reports its failed check rather than a piece that never ran.
        state->base = shape.base[best >= 0 ? best : 0];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 piece_name(state->base));
        status = choose_completion(state, state->ours, VS_OURS, message,
                                   message_size);
    }
    if (status != BM_OK) {
        gpu_release(state);
        return status;
    }

    pair->state = state;
    pair->sample = gpu_sample;
    pair->release = gpu_release;
    pair->calls = 1;
    // The ideal traffic of the chain: one pass over x, y and the output. A
    // chain of k dispatches moves 2(k - 1) n more than that, so its rate reads
    // below what its dispatches really carry, as every ideal rate in bm vs
    // does.
    pair->bytes = bm_chain_bytes(state->chain, BM_CHAIN_FUSED);
    pair->flops = (double)state->ops * 3.0 * (double)n;
    return BM_OK;
}

// Entries of a product the check recomputes in double, as bm apple does.
#define HETERO_CHECKS 256
// The square whose every element the exact probe compares.
#define HETERO_EXACT_SIDE 2048
// A candidate's trial: 1 ms of warm calls, then this many timed ones.
#define HETERO_TRIAL_SAMPLES 5

// The Apple calls the base side races, each computing the whole product on one
// device: MPSMatrixMultiplication, MPSGraph at its default optimization level
// and at Level0, and Accelerate's own matrix product on the CPU.
typedef enum hetero_base {
    BASE_MPS = 0,
    BASE_GRAPH,
    BASE_GRAPH0,
    BASE_CBLAS,
    BASE_COUNT
} hetero_base;

static const char *const base_names[BASE_COUNT] = {"mps.matrix", "mpsgraph",
                                                   "mpsgraph0", "cblas.sgemm"};

static id<MTLDevice> shared_device;
static id<MTLCommandQueue> shared_queue;

typedef struct hetero_state {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    int corrupt;
    // Each side's own copy of the inputs and its own output.
    id<MTLBuffer> a[2];
    id<MTLBuffer> b[2];
    id<MTLBuffer> c[2];
    // The base side's calls, over the buffers of VS_BASE.
    MPSMatrix *left;
    MPSMatrix *right;
    MPSMatrix *result;
    MPSMatrixMultiplication *mps;
    MPSGraph *graph;
    NSDictionary *feeds;
    NSDictionary *results;
    MPSGraphExecutionDescriptor *execution;
    // The split product, over the buffers of VS_OURS.
    bm_hetero *engine;
    hetero_base base;
} hetero_state;

static bm_status open_device(char *message, size_t message_size)
{
    if (shared_device != nil) {
        return BM_OK;
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (queue == nil) {
        snprintf(message, message_size, "no Metal command queue");
        return BM_ERR_METAL;
    }
    shared_device = device;
    shared_queue = queue;
    return BM_OK;
}

static id<MTLBuffer> new_buffer(size_t bytes)
{
    return [shared_device newBufferWithLength:bytes > 0 ? bytes : 4
                                      options:MTLResourceStorageModeShared];
}

// The CPU half of the split product: rows by n of C from rows by k of a and k
// by n of b, row-major. It is the whole of what the CPU side does, and one
// function, so a GEMM of our own replaces it without touching the engine.
static bm_status cpu_gemm(void *ctx, uint32_t rows, uint32_t n, uint32_t k,
                          const float *a, const float *b, float *c)
{
    (void)ctx;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rows, (int)n,
                (int)k, 1.0f, a, (int)k, b, (int)n, 0.0f, c, (int)n);
    return BM_OK;
}

static bm_status finish(id<MTLCommandBuffer> buffer)
{
    if (buffer == nil) {
        return BM_ERR_METAL;
    }
    [buffer commit];
    [buffer waitUntilCompleted];
    return buffer.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// One call of the base side's current call, made the way a caller of the
// library makes it: the command buffer submitted and waited for, or the CPU
// product run to its end.
static bm_status one_base_call(hetero_state *state)
{
    @autoreleasepool {
        if (state->base == BASE_CBLAS) {
            return cpu_gemm(NULL, state->m, state->n, state->k,
                            state->a[VS_BASE].contents,
                            state->b[VS_BASE].contents,
                            state->c[VS_BASE].contents);
        }
        id<MTLCommandBuffer> root = [shared_queue commandBuffer];
        if (root == nil) {
            return BM_ERR_METAL;
        }
        if (state->base == BASE_MPS) {
            [state->mps encodeToCommandBuffer:root
                                   leftMatrix:state->left
                                  rightMatrix:state->right
                                 resultMatrix:state->result];
            return finish(root);
        }
        MPSCommandBuffer *buffer =
            [MPSCommandBuffer commandBufferWithCommandBuffer:root];
        [state->graph encodeToCommandBuffer:buffer
                                      feeds:state->feeds
                           targetOperations:nil
                          resultsDictionary:state->results
                        executionDescriptor:state->base == BASE_GRAPH0
                                                ? state->execution
                                                : nil];
        return finish(buffer);
    }
}

// A sample is calls back-to-back calls of one side, on the wall clock from
// before the first to after the last returned: what a caller of the library
// waits for, on either side.
static bm_status hetero_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    hetero_state *state = ctx;
    @autoreleasepool {
        uint64_t begin = bm_cpu_now_ns();
        for (uint32_t i = 0; i < calls; i++) {
            bm_status status =
                side == VS_OURS ? bm_sgemm_hetero(state->engine,
                                                  state->a[VS_OURS],
                                                  state->b[VS_OURS],
                                                  state->c[VS_OURS],
                                                  BM_HETERO_BALANCE, NULL)
                                : one_base_call(state);
            if (status != BM_OK) {
                return status;
            }
        }
        *ns = bm_cpu_now_ns() - begin;
    }
    return BM_OK;
}

static void hetero_release(void *ctx)
{
    hetero_state *state = ctx;
    bm_hetero_free(state->engine);
    free(state);
}

// HETERO_CHECKS entries of side's product against the first-order summation
// bound, computed in double from the side's own inputs.
static void check_entries(hetero_state *state, int side, int *pass, char *text,
                          size_t size)
{
    const float *a = state->a[side].contents;
    const float *b = state->b[side].contents;
    const float *c = state->c[side].contents;
    uint64_t index[HETERO_CHECKS];
    bm_apple_sample_indices(state->m, state->n, 0x51u, index, HETERO_CHECKS);
    uint64_t failed = 0;
    double worst = 0.0;
    double worst_tolerance = 0.0;
    for (size_t e = 0; e < HETERO_CHECKS; e++) {
        uint64_t row = index[e] / state->n;
        uint64_t col = index[e] % state->n;
        bm_apple_float_check check;
        bm_apple_check_dot(a + row * state->k, 1, b + col, (size_t)state->n,
                           (size_t)state->k, c[index[e]], BM_APPLE_U_F32,
                           BM_APPLE_U_F32, &check);
        failed += (uint64_t)!check.pass;
        if (check.error >= worst) {
            worst = check.error;
            worst_tolerance = check.tolerance;
        }
    }
    *pass = failed == 0;
    snprintf(text, size, "sampled=%d failed=%llu max_err=%.3g tol_at_max=%.3g",
             HETERO_CHECKS, (unsigned long long)failed, worst,
             worst_tolerance);
}

// Shows the check above can fail: entry (0, 0), which it always samples, is
// moved past twice the loosest bound the answer could sit in and checked
// again, and a check that accepts it fails the side. The entry is restored.
static void prove_check_fails(hetero_state *state, int side, int *pass,
                              char *text, size_t size)
{
    float *c = state->c[side].contents;
    bm_apple_float_check loose;
    bm_apple_check_dot(state->a[side].contents, 1, state->b[side].contents,
                       (size_t)state->n, (size_t)state->k, c[0], BM_APPLE_U_F16,
                       BM_APPLE_U_F16, &loose);
    float kept = c[0];
    c[0] = (float)(loose.reference + 2.0 * loose.tolerance + 1.0);
    int corrupted_pass = 0;
    char corrupted[160];
    check_entries(state, side, &corrupted_pass, corrupted, sizeof corrupted);
    c[0] = kept;
    if (corrupted_pass) {
        *pass = 0;
        snprintf(text, size, "the check accepted entry (0, 0) outside its bound");
    }
}

// Every element of an exact product at HETERO_EXACT_SIDE: inputs of -1, 0 and
// 1, whose partial sums are integers a float32 holds exactly, so both halves
// and Accelerate must give the same bits whatever the summation order. Runs at
// a few splits, one of them not a whole number of block rows, on its own
// buffers and engine so the timed pair keeps the inputs it measures with.
static bm_status check_exact_probe(char *text, size_t size, char *message,
                                   size_t message_size)
{
    uint32_t s = HETERO_EXACT_SIDE;
    size_t elements = (size_t)s * s;
    id<MTLBuffer> a = new_buffer(elements * sizeof(float));
    id<MTLBuffer> b = new_buffer(elements * sizeof(float));
    id<MTLBuffer> c = new_buffer(elements * sizeof(float));
    id<MTLBuffer> reference = new_buffer(elements * sizeof(float));
    bm_hetero *engine = NULL;
    if (a == nil || b == nil || c == nil || reference == nil) {
        snprintf(message, message_size, "cannot allocate the probe's buffers");
        return BM_ERR_MEMORY;
    }
    uint32_t state = 0x9e3779b9u;
    float *host_a = a.contents;
    float *host_b = b.contents;
    for (size_t i = 0; i < elements; i++) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        host_a[i] = (float)((int)(state % 3u) - 1);
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        host_b[i] = (float)((int)(state % 3u) - 1);
    }
    bm_status status =
        cpu_gemm(NULL, s, s, s, host_a, host_b, reference.contents);
    if (status == BM_OK) {
        status = bm_hetero_create(shared_device, shared_queue, s, s, s, NULL,
                                  cpu_gemm, NULL, &engine, message,
                                  message_size);
    }
    const float *want = reference.contents;
    uint64_t differ = 0;
    char splits[64] = "";
    size_t used = 0;
    for (int attempt = 0; status == BM_OK && attempt < 3; attempt++) {
        uint32_t gpu_rows = attempt == 1   ? 1000
                            : attempt == 2 ? s - 1000
                                           : BM_HETERO_BALANCE;
        bm_hetero_call call = {0};
        status = bm_sgemm_hetero(engine, a, b, c, gpu_rows, &call);
        const float *got = c.contents;
        for (size_t i = 0; status == BM_OK && i < elements; i++) {
            differ += memcmp(&got[i], &want[i], sizeof(float)) != 0;
        }
        if (used < sizeof splits) {
            used += (size_t)snprintf(splits + used, sizeof splits - used,
                                     "%s%u", attempt == 0 ? "" : ",",
                                     call.gpu_rows);
        }
    }
    bm_hetero_free(engine);
    if (status != BM_OK) {
        return status;
    }
    snprintf(text, size, "; exact %u^3 elements=%zu gpu_rows=%s mismatches=%llu",
             s, elements, splits, (unsigned long long)differ);
    return differ == 0 ? BM_OK : BM_ERR_MISMATCH;
}

// Runs the base side once with candidate and times it: 1 ms of warm calls,
// then HETERO_TRIAL_SAMPLES timed ones and the median per call.
static bm_status trial_base(hetero_state *state, hetero_base candidate,
                            double *per_call_ns)
{
    state->base = candidate;
    uint64_t times[HETERO_TRIAL_SAMPLES];
    uint64_t warmed = 0;
    while (warmed < 1000000) {
        uint64_t ns = 0;
        bm_status status = hetero_sample(state, VS_BASE, 1, &ns);
        if (status != BM_OK) {
            return status;
        }
        warmed += ns > 0 ? ns : 1;
    }
    for (int i = 0; i < HETERO_TRIAL_SAMPLES; i++) {
        bm_status status = hetero_sample(state, VS_BASE, 1, &times[i]);
        if (status != BM_OK) {
            return status;
        }
    }
    for (int i = 0; i < HETERO_TRIAL_SAMPLES - 1; i++) {
        for (int j = i + 1; j < HETERO_TRIAL_SAMPLES; j++) {
            if (times[j] < times[i]) {
                uint64_t swap = times[i];
                times[i] = times[j];
                times[j] = swap;
            }
        }
    }
    *per_call_ns = (double)times[HETERO_TRIAL_SAMPLES / 2];
    return BM_OK;
}

// The base side's matrices and its calls, over the buffers of VS_BASE.
static bm_status prepare_base(hetero_state *state, char *message,
                              size_t message_size)
{
    const uint32_t m = state->m;
    const uint32_t n = state->n;
    const uint32_t k = state->k;
    MPSMatrixDescriptor *left = [MPSMatrixDescriptor
        matrixDescriptorWithRows:m
                         columns:k
                        rowBytes:(NSUInteger)k * sizeof(float)
                        dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *right = [MPSMatrixDescriptor
        matrixDescriptorWithRows:k
                         columns:n
                        rowBytes:(NSUInteger)n * sizeof(float)
                        dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *result = [MPSMatrixDescriptor
        matrixDescriptorWithRows:m
                         columns:n
                        rowBytes:(NSUInteger)n * sizeof(float)
                        dataType:MPSDataTypeFloat32];
    if (left == nil || right == nil || result == nil) {
        snprintf(message, message_size, "cannot describe the base's matrices");
        return BM_ERR_METAL;
    }
    state->left = [[MPSMatrix alloc] initWithBuffer:state->a[VS_BASE]
                                         descriptor:left];
    state->right = [[MPSMatrix alloc] initWithBuffer:state->b[VS_BASE]
                                          descriptor:right];
    state->result = [[MPSMatrix alloc] initWithBuffer:state->c[VS_BASE]
                                           descriptor:result];
    state->mps = [[MPSMatrixMultiplication alloc] initWithDevice:shared_device
                                                   transposeLeft:NO
                                                  transposeRight:NO
                                                      resultRows:m
                                                   resultColumns:n
                                                 interiorColumns:k
                                                           alpha:1.0
                                                            beta:0.0];
    if (state->left == nil || state->right == nil || state->result == nil ||
        state->mps == nil) {
        snprintf(message, message_size, "cannot make the base's MPS product");
        return BM_ERR_METAL;
    }

    MPSGraph *graph = [MPSGraph new];
    MPSGraphTensor *at = [graph placeholderWithShape:@[ @(m), @(k) ]
                                            dataType:MPSDataTypeFloat32
                                                name:nil];
    MPSGraphTensor *bt = [graph placeholderWithShape:@[ @(k), @(n) ]
                                            dataType:MPSDataTypeFloat32
                                                name:nil];
    MPSGraphTensor *ct = [graph matrixMultiplicationWithPrimaryTensor:at
                                                      secondaryTensor:bt
                                                                 name:nil];
    MPSGraphCompilationDescriptor *compilation =
        [MPSGraphCompilationDescriptor new];
    compilation.optimizationLevel = MPSGraphOptimizationLevel0;
    MPSGraphExecutionDescriptor *execution = [MPSGraphExecutionDescriptor new];
    execution.compilationDescriptor = compilation;
    state->graph = graph;
    state->execution = execution;
    state->feeds = @{
        at : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:state->a[VS_BASE]
                        shape:@[ @(m), @(k) ]
                     dataType:MPSDataTypeFloat32],
        bt : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:state->b[VS_BASE]
                        shape:@[ @(k), @(n) ]
                     dataType:MPSDataTypeFloat32],
    };
    state->results = @{
        ct : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:state->c[VS_BASE]
                        shape:@[ @(m), @(n) ]
                     dataType:MPSDataTypeFloat32],
    };
    return BM_OK;
}

// Runs candidate once on the base side's buffers and checks its output.
static bm_status check_candidate(hetero_state *state, hetero_base candidate,
                                 int *pass, char *text, size_t size)
{
    state->base = candidate;
    bm_status status = one_base_call(state);
    if (status != BM_OK) {
        return status;
    }
    check_entries(state, VS_BASE, pass, text, size);
    return BM_OK;
}

// Checks and times every Apple call that computes the case, keeps the fastest
// that passed, and records what each trial took. A candidate that failed is
// timed as infinite so the choice never falls to one.
static bm_status choose_base(hetero_state *state, vs_pair *pair,
                             char *message, size_t message_size)
{
    int best = -1;
    double best_ns = INFINITY;
    size_t used = 0;
    pair->trials[0] = '\0';
    for (int candidate = 0; candidate < BASE_COUNT; candidate++) {
        int pass = 0;
        char text[sizeof pair->check[0]];
        bm_status status =
            check_candidate(state, (hetero_base)candidate, &pass, text,
                            sizeof text);
        if (status != BM_OK) {
            snprintf(message, message_size, "%s: %s", base_names[candidate],
                     bm_status_str(status));
            return status;
        }
        double ns = INFINITY;
        if (pass) {
            status = trial_base(state, (hetero_base)candidate, &ns);
            if (status != BM_OK) {
                return status;
            }
        }
        if (used < sizeof pair->trials) {
            used += (size_t)snprintf(pair->trials + used,
                                     sizeof pair->trials - used,
                                     "%s%s=%.4g", candidate == 0 ? "" : " ",
                                     base_names[candidate], ns);
        }
        if (best < 0 || ns < best_ns) {
            best = candidate;
            best_ns = ns;
        }
    }
    // Once more with the winner, so its output is the one left in its buffers
    // and its check is the one recorded.
    return check_candidate(state, (hetero_base)best, &pair->check_pass[VS_BASE],
                          pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
}

// Runs side once more and puts a NaN in its first output, so the check the
// harness ran at prepare must fail.
static bm_status corrupt_side(hetero_state *state, int side, vs_pair *pair)
{
    bm_status status =
        side == VS_OURS
            ? bm_sgemm_hetero(state->engine, state->a[VS_OURS],
                              state->b[VS_OURS], state->c[VS_OURS],
                              BM_HETERO_BALANCE, NULL)
            : one_base_call(state);
    if (status != BM_OK) {
        return status;
    }
    ((float *)state->c[side].contents)[0] = NAN;
    check_entries(state, side, &pair->check_pass[side], pair->check[side],
                  sizeof pair->check[side]);
    return BM_OK;
}

static bm_status hetero_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    if (strcmp(request->name, "gemm.hetero.f32") != 0) {
        snprintf(message, message_size, "no GPU case named '%s'", request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != 3) {
        snprintf(message, message_size, "%s takes a size of MxNxK",
                 request->name);
        return BM_ERR_ARG;
    }
    const uint64_t m = request->dims[0];
    const uint64_t n = request->dims[1];
    const uint64_t k = request->dims[2];
    if (m == 0 || n == 0 || k == 0 || m > (1u << 30) || n > (1u << 30) ||
        k > (1u << 30)) {
        snprintf(message, message_size, "%s: a dimension past 2^30",
                 request->name);
        return BM_ERR_ARG;
    }
    bm_status status = open_device(message, message_size);
    if (status != BM_OK) {
        return status;
    }
    hetero_state *state = calloc(1, sizeof *state);
    if (state == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    state->m = (uint32_t)m;
    state->n = (uint32_t)n;
    state->k = (uint32_t)k;
    state->corrupt = request->corrupt;
    state->base = BASE_MPS;
    for (int side = 0; side < 2; side++) {
        state->a[side] = new_buffer((size_t)m * k * sizeof(float));
        state->b[side] = new_buffer((size_t)k * n * sizeof(float));
        state->c[side] = new_buffer((size_t)m * n * sizeof(float));
        if (state->a[side] == nil || state->b[side] == nil ||
            state->c[side] == nil) {
            hetero_release(state);
            snprintf(message, message_size, "%s: cannot allocate the buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }
    }
    for (int side = 0; side < 2; side++) {
        bm_apple_fill(state->a[side].contents, (size_t)m * k, 0x9e3779b9u);
        bm_apple_fill(state->b[side].contents, (size_t)k * n, 0x2545f491u);
    }
    status = bm_hetero_create(shared_device, shared_queue, (uint32_t)m,
                             (uint32_t)n, (uint32_t)k, NULL, cpu_gemm, NULL,
                             &state->engine, message, message_size);
    if (status == BM_OK) {
        status = prepare_base(state, message, message_size);
    }
    if (status == BM_OK) {
        status = bm_sgemm_hetero(state->engine, state->a[VS_OURS],
                                 state->b[VS_OURS], state->c[VS_OURS],
                                 BM_HETERO_BALANCE, NULL);
    }
    if (status == BM_OK) {
        check_entries(state, VS_OURS, &pair->check_pass[VS_OURS],
                      pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        prove_check_fails(state, VS_OURS, &pair->check_pass[VS_OURS],
                          pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
    }
    // A few unmeasured calls of ours, untimed, so the split it carries into
    // the timed blocks is the balance its own rates set.
    for (int i = 0; status == BM_OK && i < 4; i++) {
        uint64_t ns = 0;
        status = hetero_sample(state, VS_OURS, 1, &ns);
    }
    if (status == BM_OK) {
        status = choose_base(state, pair, message, message_size);
    }
    if (status == BM_OK && m == n && k == HETERO_EXACT_SIDE) {
        size_t used = strlen(pair->check[VS_OURS]);
        size_t room = used < sizeof pair->check[0]
                          ? sizeof pair->check[0] - used
                          : 0;
        status = check_exact_probe(pair->check[VS_OURS] + used, room, message,
                                   message_size);
        if (status == BM_ERR_MISMATCH) {
            pair->check_pass[VS_OURS] = 0;
            status = BM_OK;
        }
    }
    if (status == BM_OK && state->corrupt >= 0) {
        status = corrupt_side(state, state->corrupt, pair);
    }
    if (status != BM_OK) {
        hetero_release(state);
        if (message[0] == '\0') {
            snprintf(message, message_size, "%s %llux%llux%llu: %s",
                     request->name, (unsigned long long)m,
                     (unsigned long long)n, (unsigned long long)k,
                     bm_status_str(status));
        }
        return status;
    }
    pair->state = state;
    pair->sample = hetero_sample;
    pair->release = hetero_release;
    pair->bytes = 4.0 * ((double)(m * k) + (double)(k * n) + (double)(m * n));
    pair->flops = 2.0 * (double)m * (double)n * (double)k;
    pair->calls = 1;
    snprintf(pair->base_call, sizeof pair->base_call, "%s",
             base_names[state->base]);
    return BM_OK;
}

// The GPU cases live in one file, so a case in cmd_vs.c picks its way in here:
// the split product has a prepare of its own, and the chain, its two shapes and
// the tiny launch share one.
bm_status vs_gpu_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request != NULL && request->name != NULL &&
        strcmp(request->name, "gemm.hetero.f32") == 0) {
        return hetero_prepare(request, pair, message, message_size);
    }
    return chain_prepare(request, pair, message, message_size);
}
