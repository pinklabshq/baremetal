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
        return "own-op";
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
// and at Level0, Accelerate cblas_sgemm (float32), and Accelerate BNNSMatMul
// (bfloat16).
typedef enum hetero_base {
    BASE_MPS = 0,
    BASE_GRAPH,
    BASE_GRAPH0,
    BASE_CBLAS,
    BASE_BNNS_BF16,
    BASE_COUNT
} hetero_base;

static const char *const base_names[BASE_COUNT] = {
    "mps.matrix", "mpsgraph", "mpsgraph0", "cblas.sgemm", "bnns.bf16"};

#define HETERO_U_BF16 (1.0 / 256.0)

static id<MTLDevice> shared_device;
static id<MTLCommandQueue> shared_queue;

typedef struct hetero_state {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    bm_gemm_dtype dtype;
    int corrupt;
    // Each side's own copy of the inputs and its own output.
    id<MTLBuffer> a[2];
    id<MTLBuffer> b[2];
    id<MTLBuffer> c[2];
    // Optional MPS-aligned buffers when MPSMatrixDescriptor asks for wider rows
    // than dense binary16 packing (such as odd column counts).
    id<MTLBuffer> mps_a;
    id<MTLBuffer> mps_b;
    id<MTLBuffer> mps_c;
    NSUInteger mps_row_c;
    // The base side's calls, over the buffers of VS_BASE.
    MPSMatrix *left;
    MPSMatrix *right;
    MPSMatrix *result;
    MPSMatrixMultiplication *mps;
    MPSGraph *graph;
    NSDictionary *feeds;
    NSDictionary *results;
    MPSGraphExecutionDescriptor *execution;
    // Accelerate BNNSMatMul descriptors and workspace for bfloat16.
    BNNSNDArrayDescriptor bnns_a;
    BNNSNDArrayDescriptor bnns_b;
    BNNSNDArrayDescriptor bnns_c;
    void *bnns_workspace;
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

// Apple's Accelerate SGEMM, used for the BASE_CBLAS candidate and for the
// independent exact-probe reference product.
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
        if (state->base == BASE_BNNS_BF16) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            int rc = BNNSMatMul(false, false, 1.0f, &state->bnns_a,
                                &state->bnns_b, &state->bnns_c,
                                state->bnns_workspace, NULL);
#pragma clang diagnostic pop
            return rc == 0 ? BM_OK : BM_ERR_UNSUPPORTED;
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

static bm_status hetero_run_ours(hetero_state *state)
{
    if (state->dtype == BM_GEMM_BF16) {
        return bm_bfgemm_hetero(state->engine, state->a[VS_OURS],
                                state->b[VS_OURS], state->c[VS_OURS],
                                BM_HETERO_BALANCE, NULL);
    }
    if (state->dtype == BM_GEMM_F16) {
        return bm_hgemm_hetero(state->engine, state->a[VS_OURS],
                               state->b[VS_OURS], state->c[VS_OURS],
                               BM_HETERO_BALANCE, NULL);
    }
    return bm_sgemm_hetero(state->engine, state->a[VS_OURS], state->b[VS_OURS],
                           state->c[VS_OURS], BM_HETERO_BALANCE, NULL);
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
                side == VS_OURS ? hetero_run_ours(state) : one_base_call(state);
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
    if (state == NULL) {
        return;
    }
    bm_hetero_free(state->engine);
    for (int side = 0; side < 2; side++) {
        state->a[side] = nil;
        state->b[side] = nil;
        state->c[side] = nil;
    }
    state->mps_a = nil;
    state->mps_b = nil;
    state->mps_c = nil;
    state->left = nil;
    state->right = nil;
    state->result = nil;
    state->mps = nil;
    state->graph = nil;
    state->feeds = nil;
    state->results = nil;
    state->execution = nil;
    free(state->bnns_workspace);
    free(state);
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

static float bf16_to_f32(uint16_t bits)
{
    uint32_t wide = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &wide, sizeof value);
    return value;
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

static float hetero_c_at(const hetero_state *state, int side, uint64_t row,
                         uint64_t col)
{
    if (side == VS_BASE && state->base == BASE_MPS && state->mps_c != nil) {
        const uint8_t *base = state->mps_c.contents;
        const uint8_t *at = base + row * state->mps_row_c +
                            col * bm_gemm_dtype_bytes(state->dtype);
        return state->dtype == BM_GEMM_F16 ? (float)*(const _Float16 *)at
                                           : *(const float *)at;
    }
    if (state->dtype == BM_GEMM_BF16) {
        return bf16_to_f32(((const uint16_t *)state->c[side].contents)
                               [row * state->n + col]);
    }
    if (state->dtype == BM_GEMM_F16) {
        return (float)((const _Float16 *)state->c[side].contents)
            [row * state->n + col];
    }
    return ((const float *)state->c[side].contents)[row * state->n + col];
}

static void hetero_c_set(const hetero_state *state, int side, uint64_t row,
                         uint64_t col, float value)
{
    if (side == VS_BASE && state->base == BASE_MPS && state->mps_c != nil) {
        uint8_t *base = state->mps_c.contents;
        uint8_t *at = base + row * state->mps_row_c +
                      col * bm_gemm_dtype_bytes(state->dtype);
        if (state->dtype == BM_GEMM_F16) {
            *(_Float16 *)at = (_Float16)value;
        } else {
            *(float *)at = value;
        }
        return;
    }
    if (state->dtype == BM_GEMM_BF16) {
        ((uint16_t *)state->c[side].contents)[row * state->n + col] =
            f32_to_bf16(value);
    } else if (state->dtype == BM_GEMM_F16) {
        ((_Float16 *)state->c[side].contents)[row * state->n + col] =
            (_Float16)value;
    } else {
        ((float *)state->c[side].contents)[row * state->n + col] = value;
    }
}

static void check_dot_half(const _Float16 *a, const _Float16 *b, size_t n,
                           size_t k, uint64_t row, uint64_t col, float got,
                           double u_acc, double u_out,
                           bm_apple_float_check *check)
{
    double reference = 0.0;
    double magnitude = 0.0;
    const _Float16 *arow = a + row * k;
    const _Float16 *bcol = b + col;
    for (size_t i = 0; i < k; i++) {
        double term = (double)arow[i] * (double)bcol[i * n];
        reference += term;
        magnitude += fabs(term);
    }
    check->reference = reference;
    check->tolerance = (double)k * u_acc * magnitude + u_out * fabs(reference);
    check->error = fabs((double)got - reference);
    check->pass = isfinite(got) && check->error <= check->tolerance;
}

static void check_dot_bf16(const uint16_t *a, const uint16_t *b, size_t n,
                           size_t k, uint64_t row, uint64_t col, float got,
                           double u_acc, double u_out,
                           bm_apple_float_check *check)
{
    double reference = 0.0;
    double magnitude = 0.0;
    const uint16_t *arow = a + row * k;
    const uint16_t *bcol = b + col;
    for (size_t i = 0; i < k; i++) {
        double term =
            (double)bf16_to_f32(arow[i]) * (double)bf16_to_f32(bcol[i * n]);
        reference += term;
        magnitude += fabs(term);
    }
    check->reference = reference;
    check->tolerance = (double)k * u_acc * magnitude + u_out * fabs(reference);
    check->error = fabs((double)got - reference);
    check->pass = isfinite(got) && check->error <= check->tolerance;
}

// HETERO_CHECKS entries of side's product against the first-order summation
// bound, computed in double from the side's own inputs. Every precision
// enforces strict float32 accumulation (bound=acc_f32).
static void check_entries(hetero_state *state, int side, int *pass, char *text,
                          size_t size)
{
    uint64_t index[HETERO_CHECKS];
    bm_apple_sample_indices(state->m, state->n, 0x51u, index, HETERO_CHECKS);
    uint64_t failed = 0;
    double worst = 0.0;
    double worst_tolerance = 0.0;
    for (size_t e = 0; e < HETERO_CHECKS; e++) {
        uint64_t row = index[e] / state->n;
        uint64_t col = index[e] % state->n;
        bm_apple_float_check check;
        float got = hetero_c_at(state, side, row, col);
        if (state->dtype == BM_GEMM_BF16) {
            check_dot_bf16(state->a[side].contents, state->b[side].contents,
                           (size_t)state->n, (size_t)state->k, row, col, got,
                           BM_APPLE_U_F32, HETERO_U_BF16, &check);
        } else if (state->dtype == BM_GEMM_F16) {
            check_dot_half(state->a[side].contents, state->b[side].contents,
                           (size_t)state->n, (size_t)state->k, row, col, got,
                           BM_APPLE_U_F32, BM_APPLE_U_F16, &check);
        } else {
            const float *a = state->a[side].contents;
            const float *b = state->b[side].contents;
            bm_apple_check_dot(a + row * state->k, 1, b + col, (size_t)state->n,
                               (size_t)state->k, got, BM_APPLE_U_F32,
                               BM_APPLE_U_F32, &check);
        }
        failed += (uint64_t)!check.pass;
        if (check.error >= worst) {
            worst = check.error;
            worst_tolerance = check.tolerance;
        }
    }
    *pass = failed == 0;
    if (state->dtype != BM_GEMM_F32) {
        snprintf(text, size,
                 "sampled=%d failed=%llu bound=acc_f32 max_err=%.3g "
                 "tol_at_max=%.3g",
                 HETERO_CHECKS, (unsigned long long)failed, worst,
                 worst_tolerance);
    } else {
        snprintf(text, size,
                 "sampled=%d failed=%llu max_err=%.3g tol_at_max=%.3g",
                 HETERO_CHECKS, (unsigned long long)failed, worst,
                 worst_tolerance);
    }
}

// Shows the check above can fail: entry (0, 0), which it always samples, is
// moved past twice the loosest bound the answer could sit in and checked
// again, and a check that accepts it fails the side. The entry is restored.
static void prove_check_fails(hetero_state *state, int side, int *pass,
                              char *text, size_t size)
{
    float kept = hetero_c_at(state, side, 0, 0);
    bm_apple_float_check loose;
    if (state->dtype == BM_GEMM_BF16) {
        check_dot_bf16(state->a[side].contents, state->b[side].contents,
                       (size_t)state->n, (size_t)state->k, 0, 0, kept,
                       HETERO_U_BF16, HETERO_U_BF16, &loose);
    } else if (state->dtype == BM_GEMM_F16) {
        check_dot_half(state->a[side].contents, state->b[side].contents,
                       (size_t)state->n, (size_t)state->k, 0, 0, kept,
                       BM_APPLE_U_F16, BM_APPLE_U_F16, &loose);
    } else {
        bm_apple_check_dot(state->a[side].contents, 1, state->b[side].contents,
                           (size_t)state->n, (size_t)state->k, kept,
                           BM_APPLE_U_F16, BM_APPLE_U_F16, &loose);
    }
    hetero_c_set(state, side, 0, 0,
                 (float)(loose.reference + 2.0 * loose.tolerance + 1.0));
    int corrupted_pass = 0;
    char corrupted[160];
    check_entries(state, side, &corrupted_pass, corrupted, sizeof corrupted);
    hetero_c_set(state, side, 0, 0, kept);
    if (corrupted_pass) {
        *pass = 0;
        snprintf(text, size, "the check accepted entry (0, 0) outside its bound");
    }
}

// Every element of an exact product at HETERO_EXACT_SIDE: inputs of -1, 0 and
// 1, whose partial sums are integers in [-2048, 2048] that float32 holds
// exactly whatever the summation order, so both halves and Accelerate must
// produce identical bits after the single final store conversion. Runs at a
// few splits, one of them not a whole number of block rows, on its own buffers
// and engine so the timed pair keeps the inputs it measures with.
static bm_status check_exact_probe(bm_gemm_dtype dtype, char *text, size_t size,
                                   char *message, size_t message_size)
{
    uint32_t s = HETERO_EXACT_SIDE;
    size_t elements = (size_t)s * s;
    int narrow = dtype != BM_GEMM_F32;
    size_t elem_bytes = bm_gemm_dtype_bytes(dtype);
    id<MTLBuffer> a = new_buffer(elements * elem_bytes);
    id<MTLBuffer> b = new_buffer(elements * elem_bytes);
    id<MTLBuffer> c = new_buffer(elements * elem_bytes);
    float *ref_a = narrow ? malloc(elements * sizeof(float)) : NULL;
    float *ref_b = narrow ? malloc(elements * sizeof(float)) : NULL;
    float *want = malloc(elements * sizeof(float));
    bm_hetero *engine = NULL;
    if (a == nil || b == nil || c == nil || want == NULL ||
        (narrow && (ref_a == NULL || ref_b == NULL))) {
        free(ref_a);
        free(ref_b);
        free(want);
        snprintf(message, message_size, "cannot allocate the probe's buffers");
        return BM_ERR_MEMORY;
    }
    uint32_t state = 0x9e3779b9u;
    for (size_t i = 0; i < elements; i++) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        float av = (float)((int)(state % 3u) - 1);
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        float bv = (float)((int)(state % 3u) - 1);
        if (dtype == BM_GEMM_BF16) {
            ((uint16_t *)a.contents)[i] = f32_to_bf16(av);
            ((uint16_t *)b.contents)[i] = f32_to_bf16(bv);
            ref_a[i] = av;
            ref_b[i] = bv;
        } else if (dtype == BM_GEMM_F16) {
            ((_Float16 *)a.contents)[i] = (_Float16)av;
            ((_Float16 *)b.contents)[i] = (_Float16)bv;
            ref_a[i] = av;
            ref_b[i] = bv;
        } else {
            ((float *)a.contents)[i] = av;
            ((float *)b.contents)[i] = bv;
        }
    }
    bm_status status =
        cpu_gemm(NULL, s, s, s, narrow ? ref_a : (const float *)a.contents,
                 narrow ? ref_b : (const float *)b.contents, want);
    free(ref_a);
    free(ref_b);
    if (status == BM_OK) {
        if (dtype == BM_GEMM_BF16) {
            status = bm_hetero_create_bf16(shared_device, shared_queue, s, s, s,
                                           NULL, bm_hetero_cpu_sme_bf16, NULL,
                                           &engine, message, message_size);
        } else if (dtype == BM_GEMM_F16) {
            status = bm_hetero_create_f16(shared_device, shared_queue, s, s, s,
                                          NULL, bm_hetero_cpu_sme_f16, NULL,
                                          &engine, message, message_size);
        } else {
            status = bm_hetero_create(shared_device, shared_queue, s, s, s,
                                      NULL, bm_hetero_cpu_sme, NULL, &engine,
                                      message, message_size);
        }
    }
    uint64_t differ = 0;
    char splits[64] = "";
    size_t used = 0;
    for (int attempt = 0; status == BM_OK && attempt < 3; attempt++) {
        uint32_t gpu_rows = attempt == 1   ? 1000
                            : attempt == 2 ? s - 1000
                                           : BM_HETERO_BALANCE;
        bm_hetero_call call = {0};
        if (dtype == BM_GEMM_BF16) {
            status = bm_bfgemm_hetero(engine, a, b, c, gpu_rows, &call);
        } else if (dtype == BM_GEMM_F16) {
            status = bm_hgemm_hetero(engine, a, b, c, gpu_rows, &call);
        } else {
            status = bm_sgemm_hetero(engine, a, b, c, gpu_rows, &call);
        }
        if (status == BM_OK) {
            if (dtype == BM_GEMM_BF16) {
                const uint16_t *got = c.contents;
                for (size_t i = 0; i < elements; i++) {
                    differ += got[i] != f32_to_bf16(want[i]);
                }
            } else if (dtype == BM_GEMM_F16) {
                const _Float16 *got = c.contents;
                for (size_t i = 0; i < elements; i++) {
                    _Float16 w = (_Float16)want[i];
                    differ += memcmp(&got[i], &w, sizeof w) != 0;
                }
            } else {
                const float *got = c.contents;
                for (size_t i = 0; i < elements; i++) {
                    differ += memcmp(&got[i], &want[i], sizeof(float)) != 0;
                }
            }
        }
        if (used < sizeof splits) {
            used += (size_t)snprintf(splits + used, sizeof splits - used,
                                     "%s%u", attempt == 0 ? "" : ",",
                                     call.gpu_rows);
        }
    }
    bm_hetero_free(engine);
    free(want);
    if (status != BM_OK) {
        return status;
    }
    snprintf(text, size,
             "; exact %u^3 elements=%zu gpu_rows=%s exact_mismatches=%llu", s,
             elements, splits, (unsigned long long)differ);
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

static id<MTLBuffer> copy_padded_rows(id<MTLBuffer> src, uint32_t rows,
                                      NSUInteger src_row_bytes,
                                      NSUInteger dst_row_bytes)
{
    id<MTLBuffer> dst = new_buffer((size_t)rows * dst_row_bytes);
    if (dst == nil) {
        return nil;
    }
    memset(dst.contents, 0, (size_t)rows * dst_row_bytes);
    const uint8_t *s = src.contents;
    uint8_t *d = dst.contents;
    for (uint32_t r = 0; r < rows; r++) {
        memcpy(d + (size_t)r * dst_row_bytes, s + (size_t)r * src_row_bytes,
               src_row_bytes);
    }
    return dst;
}

// The base side's matrices and its calls, over the buffers of VS_BASE.
static bm_status prepare_base(hetero_state *state, char *message,
                              size_t message_size)
{
    const uint32_t m = state->m;
    const uint32_t n = state->n;
    const uint32_t k = state->k;
    const MPSDataType type =
        state->dtype == BM_GEMM_BF16
            ? MPSDataTypeBFloat16
            : (state->dtype == BM_GEMM_F16 ? MPSDataTypeFloat16
                                           : MPSDataTypeFloat32);
    const size_t elem = bm_gemm_dtype_bytes(state->dtype);
    if (state->dtype != BM_GEMM_BF16) {
        const NSUInteger tight_a = (NSUInteger)k * elem;
        const NSUInteger tight_b = (NSUInteger)n * elem;
        const NSUInteger tight_c = (NSUInteger)n * elem;
        const NSUInteger row_a =
            [MPSMatrixDescriptor rowBytesForColumns:k dataType:type];
        const NSUInteger row_b =
            [MPSMatrixDescriptor rowBytesForColumns:n dataType:type];
        const NSUInteger row_c =
            [MPSMatrixDescriptor rowBytesForColumns:n dataType:type];
        id<MTLBuffer> buf_a = state->a[VS_BASE];
        id<MTLBuffer> buf_b = state->b[VS_BASE];
        id<MTLBuffer> buf_c = state->c[VS_BASE];
        if (row_a != tight_a) {
            state->mps_a = copy_padded_rows(buf_a, m, tight_a, row_a);
            if (state->mps_a == nil) {
                snprintf(message, message_size, "cannot allocate padded MPS A");
                return BM_ERR_MEMORY;
            }
            buf_a = state->mps_a;
        }
        if (row_b != tight_b) {
            state->mps_b = copy_padded_rows(buf_b, k, tight_b, row_b);
            if (state->mps_b == nil) {
                snprintf(message, message_size, "cannot allocate padded MPS B");
                return BM_ERR_MEMORY;
            }
            buf_b = state->mps_b;
        }
        if (row_c != tight_c) {
            state->mps_c = new_buffer((size_t)m * row_c);
            if (state->mps_c == nil) {
                snprintf(message, message_size, "cannot allocate padded MPS C");
                return BM_ERR_MEMORY;
            }
            state->mps_row_c = row_c;
            buf_c = state->mps_c;
        }
        MPSMatrixDescriptor *left =
            [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                  columns:k
                                                 rowBytes:row_a
                                                 dataType:type];
        MPSMatrixDescriptor *right =
            [MPSMatrixDescriptor matrixDescriptorWithRows:k
                                                  columns:n
                                                 rowBytes:row_b
                                                 dataType:type];
        MPSMatrixDescriptor *result =
            [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                  columns:n
                                                 rowBytes:row_c
                                                 dataType:type];
        if (left == nil || right == nil || result == nil) {
            snprintf(message, message_size,
                     "cannot describe the base's matrices");
            return BM_ERR_METAL;
        }
        state->left = [[MPSMatrix alloc] initWithBuffer:buf_a descriptor:left];
        state->right =
            [[MPSMatrix alloc] initWithBuffer:buf_b descriptor:right];
        state->result =
            [[MPSMatrix alloc] initWithBuffer:buf_c descriptor:result];
        state->mps =
            [[MPSMatrixMultiplication alloc] initWithDevice:shared_device
                                              transposeLeft:NO
                                             transposeRight:NO
                                                 resultRows:m
                                              resultColumns:n
                                            interiorColumns:k
                                                      alpha:1.0
                                                       beta:0.0];
        if (state->left == nil || state->right == nil || state->result == nil ||
            state->mps == nil) {
            snprintf(message, message_size,
                     "cannot make the base's MPS product");
            return BM_ERR_METAL;
        }
    } else {
        state->bnns_a = (BNNSNDArrayDescriptor){
            .flags = 0,
            .layout = BNNSDataLayoutRowMajorMatrix,
            .size = {k, m},
            .stride = {1, k},
            .data = state->a[VS_BASE].contents,
            .data_type = BNNSDataTypeBFloat16,
        };
        state->bnns_b = (BNNSNDArrayDescriptor){
            .flags = 0,
            .layout = BNNSDataLayoutRowMajorMatrix,
            .size = {n, k},
            .stride = {1, n},
            .data = state->b[VS_BASE].contents,
            .data_type = BNNSDataTypeBFloat16,
        };
        state->bnns_c = (BNNSNDArrayDescriptor){
            .flags = 0,
            .layout = BNNSDataLayoutRowMajorMatrix,
            .size = {n, m},
            .stride = {1, n},
            .data = state->c[VS_BASE].contents,
            .data_type = BNNSDataTypeBFloat16,
        };
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        ssize_t ws_bytes = BNNSMatMulWorkspaceSize(
            false, false, 1.0f, &state->bnns_a, &state->bnns_b, &state->bnns_c,
            NULL);
#pragma clang diagnostic pop
        if (ws_bytes < 0) {
            snprintf(message, message_size,
                     "Accelerate BNNSMatMul refused bfloat16 workspace");
            return BM_ERR_UNSUPPORTED;
        }
        if (ws_bytes > 0) {
            state->bnns_workspace = malloc((size_t)ws_bytes);
            if (state->bnns_workspace == NULL) {
                snprintf(message, message_size,
                         "cannot allocate BNNSMatMul workspace");
                return BM_ERR_MEMORY;
            }
        }
    }

    MPSGraph *graph = [MPSGraph new];
    MPSGraphTensor *at = [graph placeholderWithShape:@[ @(m), @(k) ]
                                            dataType:type
                                                name:nil];
    MPSGraphTensor *bt = [graph placeholderWithShape:@[ @(k), @(n) ]
                                            dataType:type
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
                     dataType:type],
        bt : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:state->b[VS_BASE]
                        shape:@[ @(k), @(n) ]
                     dataType:type],
    };
    state->results = @{
        ct : [[MPSGraphTensorData alloc]
            initWithMTLBuffer:state->c[VS_BASE]
                        shape:@[ @(m), @(n) ]
                     dataType:type],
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
    static const hetero_base f32_bases[] = {BASE_MPS, BASE_GRAPH, BASE_GRAPH0,
                                            BASE_CBLAS};
    static const hetero_base f16_bases[] = {BASE_MPS, BASE_GRAPH, BASE_GRAPH0};
    static const hetero_base bf16_bases[] = {BASE_GRAPH, BASE_GRAPH0,
                                             BASE_BNNS_BF16};
    const hetero_base *candidates = f32_bases;
    size_t count = sizeof f32_bases / sizeof f32_bases[0];
    if (state->dtype == BM_GEMM_F16) {
        candidates = f16_bases;
        count = sizeof f16_bases / sizeof f16_bases[0];
    } else if (state->dtype == BM_GEMM_BF16) {
        candidates = bf16_bases;
        count = sizeof bf16_bases / sizeof bf16_bases[0];
    }
    hetero_base best = candidates[0];
    int have_best = 0;
    double best_ns = INFINITY;
    size_t used = 0;
    pair->trials[0] = '\0';
    for (size_t idx = 0; idx < count; idx++) {
        hetero_base candidate = candidates[idx];
        int pass = 0;
        char text[sizeof pair->check[0]];
        bm_status status =
            check_candidate(state, candidate, &pass, text, sizeof text);
        if (status != BM_OK) {
            snprintf(message, message_size, "%s: %s", base_names[candidate],
                     bm_status_str(status));
            return status;
        }
        double ns = INFINITY;
        if (pass) {
            status = trial_base(state, candidate, &ns);
            if (status != BM_OK) {
                return status;
            }
        }
        if (used < sizeof pair->trials) {
            used += (size_t)snprintf(pair->trials + used,
                                     sizeof pair->trials - used, "%s%s=%.4g",
                                     idx == 0 ? "" : " ", base_names[candidate],
                                     ns);
        }
        if (!have_best || ns < best_ns) {
            best = candidate;
            have_best = 1;
            best_ns = ns;
        }
    }
    // Once more with the winner, so its output is the one left in its buffers
    // and its check is the one recorded.
    return check_candidate(state, best, &pair->check_pass[VS_BASE],
                           pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
}

// Runs side once more and puts a NaN in its first output, so the check the
// harness ran at prepare must fail.
static bm_status corrupt_side(hetero_state *state, int side, vs_pair *pair)
{
    bm_status status =
        side == VS_OURS ? hetero_run_ours(state) : one_base_call(state);
    if (status != BM_OK) {
        return status;
    }
    hetero_c_set(state, side, 0, 0, NAN);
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
    bm_gemm_dtype dtype = BM_GEMM_F32;
    if (strcmp(request->name, "gemm.hetero.bf16") == 0) {
        dtype = BM_GEMM_BF16;
    } else if (strcmp(request->name, "gemm.hetero.f16") == 0) {
        dtype = BM_GEMM_F16;
    } else if (strcmp(request->name, "gemm.hetero.f32") != 0) {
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
    state->dtype = dtype;
    state->corrupt = request->corrupt;
    state->base = dtype == BM_GEMM_BF16 ? BASE_GRAPH : BASE_MPS;
    const size_t elem_bytes = bm_gemm_dtype_bytes(dtype);
    for (int side = 0; side < 2; side++) {
        state->a[side] = new_buffer((size_t)m * k * elem_bytes);
        state->b[side] = new_buffer((size_t)k * n * elem_bytes);
        state->c[side] = new_buffer((size_t)m * n * elem_bytes);
        if (state->a[side] == nil || state->b[side] == nil ||
            state->c[side] == nil) {
            hetero_release(state);
            snprintf(message, message_size, "%s: cannot allocate the buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }
    }
    for (int side = 0; side < 2; side++) {
        if (dtype == BM_GEMM_BF16) {
            fill_bf16(state->a[side].contents, (size_t)m * k, 0x9e3779b9u);
            fill_bf16(state->b[side].contents, (size_t)k * n, 0x2545f491u);
        } else if (dtype == BM_GEMM_F16) {
            fill_half(state->a[side].contents, (size_t)m * k, 0x9e3779b9u);
            fill_half(state->b[side].contents, (size_t)k * n, 0x2545f491u);
        } else {
            bm_apple_fill(state->a[side].contents, (size_t)m * k, 0x9e3779b9u);
            bm_apple_fill(state->b[side].contents, (size_t)k * n, 0x2545f491u);
        }
    }
    if (dtype == BM_GEMM_BF16) {
        status = bm_hetero_create_bf16(shared_device, shared_queue, (uint32_t)m,
                                       (uint32_t)n, (uint32_t)k, NULL,
                                       bm_hetero_cpu_sme_bf16, NULL,
                                       &state->engine, message, message_size);
    } else if (dtype == BM_GEMM_F16) {
        status = bm_hetero_create_f16(shared_device, shared_queue, (uint32_t)m,
                                      (uint32_t)n, (uint32_t)k, NULL,
                                      bm_hetero_cpu_sme_f16, NULL,
                                      &state->engine, message, message_size);
    } else {
        status = bm_hetero_create(shared_device, shared_queue, (uint32_t)m,
                                  (uint32_t)n, (uint32_t)k, NULL,
                                  bm_hetero_cpu_sme, NULL, &state->engine,
                                  message, message_size);
    }
    if (status == BM_OK) {
        status = prepare_base(state, message, message_size);
    }
    if (status == BM_OK) {
        status = hetero_run_ours(state);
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
        status = check_exact_probe(dtype, pair->check[VS_OURS] + used, room,
                                   message, message_size);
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
    pair->bytes = (double)elem_bytes *
                  ((double)(m * k) + (double)(k * n) + (double)(m * n));
    pair->flops = 2.0 * (double)m * (double)n * (double)k;
    pair->calls = 1;
    snprintf(pair->base_call, sizeof pair->base_call, "%s",
             base_names[state->base]);
    return BM_OK;
}

// A batch of chains: jobs independent jobs of n values each through the same op
// chain, which is what a caller with many small problems has. Ours runs the
// whole batch in one dispatch, so it pays one launch where running the jobs one
// at a time pays one each. Apple's side races the graph on one batched tensor of
// [jobs, n] at the default optimization level and at Level0, and the same graph
// run once a job. A fourth route, our own kernel with one dispatch an op in one
// command buffer over the whole batch, is the shape MPS would take if it had an
// elementwise chain kernel, and it is timed because it is the honest alternative
// to fusing.
typedef enum batch_piece {
    BATCH_FUSED = 0,
    BATCH_ENCODED = 1,
    BATCH_GRAPH = 2,
    BATCH_GRAPH0 = 3,
    BATCH_GRAPH_N = 4,
} batch_piece;

// One word each, for the trials column that splits on spaces.
static const char *batch_piece_name(batch_piece piece)
{
    switch (piece) {
    case BATCH_FUSED:
        return "own";
    case BATCH_ENCODED:
        return "own-op";
    case BATCH_GRAPH:
        return "graph";
    case BATCH_GRAPH0:
        return "graph0";
    case BATCH_GRAPH_N:
        return "each";
    }
    return "?";
}

// The most values the route that gives every job its own buffers will build.
#define BATCH_EACH_VALUES (16u << 20)

typedef struct batch_state {
    bm_submit *submit;
    bm_chain_batch *batch;
    // The same chain over the whole batch, one dispatch an op in one command
    // buffer: the batched form of the encoded route.
    bm_chain *encoded;
    unsigned jobs;
    unsigned ops;
    size_t n;
    size_t values;
    batch_piece ours;
    batch_piece base;
    int base_count;
    batch_piece base_candidates[4];
    bm_submit_completion completion[2];
    // Apple's routes over its own packed copy of the same values, which
    // gpu_apple holds for the process.
    MPSGraph *graph;
    NSDictionary *feeds;
    NSDictionary *results;
    MPSGraphExecutionDescriptor *execution0;
    // The route that runs the graph once a job, over a buffer a job.
    MPSGraph *graph_n;
    NSArray<NSDictionary *> *feeds_n;
    NSArray<NSDictionary *> *results_n;
    NSArray<id<MTLBuffer> > *job_out;
    int has_each;
    // Every route's trials, for the case's trials column.
    char trials[192];
} batch_state;

// The chain of ops ops over one batched tensor of [jobs, n] values.
static MPSGraph *batch_graph(unsigned jobs, size_t n, MPSGraphTensor **x_out,
                             MPSGraphTensor **y_out, MPSGraphTensor **c_out,
                             unsigned ops)
{
    MPSGraph *graph = [MPSGraph new];
    if (graph == nil) {
        return nil;
    }
    MPSGraphTensor *xt = [graph placeholderWithShape:@[ @(jobs), @(n) ]
                                            dataType:MPSDataTypeFloat32
                                                name:nil];
    MPSGraphTensor *yt = [graph placeholderWithShape:@[ @(jobs), @(n) ]
                                            dataType:MPSDataTypeFloat32
                                                name:nil];
    MPSGraphTensor *a = [graph constantWithScalar:BM_CHAIN_A
                                            shape:@[ @1 ]
                                         dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c = xt;
    for (unsigned op = 0; op < ops; op++) {
        switch (bm_chain_op_at(op)) {
        case 0:
            c = [graph additionWithPrimaryTensor:c secondaryTensor:yt name:nil];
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
            c = [graph maximumWithPrimaryTensor:c secondaryTensor:yt name:nil];
            break;
        }
    }
    *x_out = xt;
    *y_out = yt;
    *c_out = c;
    return graph;
}

static MPSGraphTensorData *batch_tensor(id<MTLBuffer> buffer, unsigned jobs,
                                        size_t n)
{
    return [[MPSGraphTensorData alloc]
        initWithMTLBuffer:buffer
                    shape:@[ @(jobs), @(n) ]
                 dataType:MPSDataTypeFloat32];
}

// One call of the batched graph, or of the graph run once a job, over Apple's
// own buffers.
static bm_status batch_apple_call(batch_state *state, batch_piece piece,
                                  bm_gpu_timing *out)
{
    @autoreleasepool {
        if (piece == BATCH_GRAPH_N) {
            // A job's own command buffer each, committed in order and waited for
            // at the last: one wait, which is the best this route can do.
            NSMutableArray<id<MTLCommandBuffer> > *buffers =
                [NSMutableArray arrayWithCapacity:state->jobs];
            uint64_t begin = bm_cpu_now_ns();
            for (unsigned job = 0; job < state->jobs; job++) {
                id<MTLCommandBuffer> root = [gpu_apple.queue commandBuffer];
                if (root == nil) {
                    return BM_ERR_METAL;
                }
                MPSCommandBuffer *buffer =
                    [MPSCommandBuffer commandBufferWithCommandBuffer:root];
                [state->graph_n encodeToCommandBuffer:buffer
                                               feeds:state->feeds_n[job]
                                    targetOperations:nil
                                   resultsDictionary:state->results_n[job]
                                 executionDescriptor:nil];
                [root commit];
                [buffers addObject:root];
            }
            id<MTLCommandBuffer> last = buffers.lastObject;
            [last waitUntilCompleted];
            uint64_t completed = bm_cpu_now_ns();
            uint64_t gpu = 0;
            for (id<MTLCommandBuffer> buffer in buffers) {
                if (buffer.status == MTLCommandBufferStatusError) {
                    return BM_ERR_GPU;
                }
                double start = buffer.GPUStartTime;
                double end = buffer.GPUEndTime;
                gpu += end > start ? (uint64_t)llround((end - start) * 1e9) : 0;
            }
            out->commit_ns = begin;
            out->completed_ns = completed;
            out->wall_ns = completed > begin ? completed - begin : 0;
            out->gpu_ns = gpu;
            out->gpu_start_ns = (uint64_t)llround(last.GPUStartTime * 1e9);
            out->gpu_end_ns = (uint64_t)llround(last.GPUEndTime * 1e9);
            return BM_OK;
        }
        id<MTLCommandBuffer> root = [gpu_apple.queue commandBuffer];
        if (root == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *buffer =
            [MPSCommandBuffer commandBufferWithCommandBuffer:root];
        [state->graph encodeToCommandBuffer:buffer
                                      feeds:state->feeds
                           targetOperations:nil
                          resultsDictionary:state->results
                        executionDescriptor:piece == BATCH_GRAPH0
                                                ? state->execution0
                                                : nil];
        return submit_apple(root, state->completion[VS_BASE], out);
    }
}

static bm_status batch_piece_call(batch_state *state, batch_piece piece,
                                  int side, bm_gpu_timing *out)
{
    if (piece == BATCH_FUSED) {
        return bm_chain_batch_run(state->batch, state->completion[side], out);
    }
    if (piece == BATCH_ENCODED) {
        return bm_chain_run(state->encoded, BM_CHAIN_ENCODED,
                            state->completion[side], out);
    }
    return batch_apple_call(state, piece, out);
}

static bm_status batch_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    batch_state *state = ctx;
    batch_piece piece = side == VS_BASE ? state->base : state->ours;
    uint64_t total = 0;
    for (uint32_t c = 0; c < calls; c++) {
        bm_gpu_timing timing;
        bm_status status = batch_piece_call(state, piece, side, &timing);
        if (status != BM_OK) {
            return status;
        }
        total += timing.wall_ns;
    }
    *ns = total;
    return BM_OK;
}

static void batch_release(void *ctx)
{
    batch_state *state = ctx;
    if (state == NULL) {
        return;
    }
    bm_chain_batch_close(state->batch);
    bm_chain_close(state->encoded);
    bm_submit_close(state->submit);
    gpu_apple.x = nil;
    gpu_apple.y = nil;
    gpu_apple.out = nil;
    free(state);
}

// values entries of a route's output against the chain's exact answer: ours bit
// for bit, Apple's inside the bound its extra rounding allows, as every chain
// case is checked.
static void batch_check(const batch_state *state, int side, const float *got,
                        const float *want, int *pass, char *text, size_t size)
{
    uint64_t differ = 0;
    double worst = 0.0;
    double tolerance = 0.0;
    for (size_t i = 0; i < state->values; i++) {
        if (memcmp(&got[i], &want[i], sizeof want[i]) == 0) {
            continue;
        }
        differ++;
        double error = fabs((double)got[i] - (double)want[i]);
        double allowed = 8.0 * (double)(state->ops + 1) * BM_APPLE_U_F32 *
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

// The route's outputs joined in the order its jobs were fed, for the route that
// writes a buffer a job.
static float *batch_joined(const batch_state *state, char *message,
                           size_t message_size)
{
    float *joined = malloc(state->values * sizeof(float));
    if (joined == NULL) {
        snprintf(message, message_size, "cannot hold the joined output");
        return NULL;
    }
    for (unsigned job = 0; job < state->jobs; job++) {
        memcpy(joined + (size_t)job * state->n,
               ((id<MTLBuffer>)state->job_out[job]).contents,
               state->n * sizeof(float));
    }
    return joined;
}

// The output a route leaves its answer in.
static const float *batch_output(const batch_state *state, batch_piece piece)
{
    if (piece == BATCH_FUSED) {
        return bm_chain_batch_output(state->batch);
    }
    if (piece == BATCH_ENCODED) {
        return bm_chain_output(state->encoded, BM_CHAIN_ENCODED);
    }
    return (const float *)gpu_apple.out.contents;
}

// The median call time of a route waiting one way: a millisecond of warm calls,
// then GPU_TRIAL_SAMPLES timed ones.
static bm_status batch_time(batch_state *state, int side,
                            bm_submit_completion completion, double *per_call_ns)
{
    state->completion[side] = completion;
    uint64_t warmed = 0;
    bm_status status = BM_OK;
    while (status == BM_OK && warmed < GPU_TRIAL_WARM_NS) {
        uint64_t ns = 0;
        status = batch_sample(state, side, 1, &ns);
        warmed += ns > 0 ? ns : 1;
    }
    uint64_t times[GPU_TRIAL_SAMPLES];
    for (int i = 0; status == BM_OK && i < GPU_TRIAL_SAMPLES; i++) {
        status = batch_sample(state, side, 1, &times[i]);
    }
    if (status != BM_OK) {
        return status;
    }
    qsort(times, GPU_TRIAL_SAMPLES, sizeof times[0], compare_u64);
    *per_call_ns = (double)times[GPU_TRIAL_SAMPLES / 2];
    return BM_OK;
}

// Runs a route both ways of waiting and keeps the faster, so each side gets its
// own best submission rather than one the harness imposes. Its two trials are
// left in the case's trials column.
static bm_status batch_choose_completion(batch_state *state, batch_piece piece,
                                         int side, double *per_call_ns,
                                         char *message, size_t message_size)
{
    static const bm_submit_completion ways[2] = {BM_SUBMIT_WAIT, BM_SUBMIT_SPIN};
    double best = INFINITY;
    bm_submit_completion fastest = BM_SUBMIT_WAIT;
    bm_status status = BM_OK;
    for (int i = 0; i < 2 && status == BM_OK; i++) {
        double ns = INFINITY;
        status = batch_time(state, side, ways[i], &ns);
        if (status == BM_OK && ns < best) {
            best = ns;
            fastest = ways[i];
        }
    }
    if (status != BM_OK) {
        snprintf(message, message_size, "%s: %s", batch_piece_name(piece),
                 bm_status_str(status));
        return status;
    }
    state->completion[side] = fastest;
    *per_call_ns = best;
    // One entry a base route, at the time of the way of waiting it kept, which
    // is the time the table then races. Ours is not a candidate and is not
    // listed: a route the caller has to beat, sitting among the ones the base is
    // chosen from, would make the fastest look like the wrong answer.
    if (side == VS_BASE) {
        size_t used = strlen(state->trials);
        snprintf(state->trials + used, sizeof state->trials - used, "%s%s=%.4g",
                 used > 0 ? " " : "", batch_piece_name(piece), best);
    }
    return BM_OK;
}

static bm_status batch_prepare(const vs_request *request, vs_pair *pair,
                               char *message, size_t message_size)
{
    if (request->dim_count != 2) {
        snprintf(message, message_size, "%s takes a size of jobsxn",
                 request->name);
        return BM_ERR_ARG;
    }
    const unsigned jobs = (unsigned)request->dims[0];
    const size_t n = (size_t)request->dims[1];
    if (jobs == 0 || jobs > (1u << 16) || n == 0 || n > (1u << 22)) {
        snprintf(message, message_size, "%s: jobs or values out of range",
                 request->name);
        return BM_ERR_ARG;
    }
    bm_status status = open_apple(message, message_size);
    if (status != BM_OK) {
        return status;
    }
    batch_state *state = calloc(1, sizeof *state);
    if (state == NULL) {
        return BM_ERR_MEMORY;
    }
    state->jobs = jobs;
    state->n = n;
    state->ops = 16;
    state->values = (size_t)jobs * n;
    state->ours = BATCH_FUSED;
    status = bm_submit_open(&state->submit, message, message_size);
    if (status == BM_OK) {
        status = bm_chain_batch_open(state->submit, jobs, n, 0, state->ops,
                                     &state->batch, message, message_size);
    }
    if (status == BM_OK) {
        status = bm_chain_open(state->submit, state->ops, state->values,
                               &state->encoded, message, message_size);
    }
    // Apple's side gets its own copy of the same values and its own outputs,
    // never the buffers ours reads.
    if (status == BM_OK) {
        id<MTLBuffer> x = nil;
        id<MTLBuffer> y = nil;
        id<MTLBuffer> out = nil;
        status = new_apple_buffer(state->values * sizeof(float), &x);
        if (status == BM_OK) {
            status = new_apple_buffer(state->values * sizeof(float), &y);
        }
        if (status == BM_OK) {
            status = new_apple_buffer(state->values * sizeof(float), &out);
        }
        if (status == BM_OK) {
            gpu_apple.x = x;
            gpu_apple.y = y;
            gpu_apple.out = out;
            memcpy(gpu_apple.x.contents, bm_chain_batch_x(state->batch),
                   state->values * sizeof(float));
            memcpy(gpu_apple.y.contents, bm_chain_batch_y(state->batch),
                   state->values * sizeof(float));
            memset(gpu_apple.out.contents, 0, state->values * sizeof(float));
        }
    }
    MPSGraphTensor *xt = nil;
    MPSGraphTensor *yt = nil;
    MPSGraphTensor *ct = nil;
    if (status == BM_OK) {
        state->graph = batch_graph(jobs, n, &xt, &yt, &ct, state->ops);
        if (state->graph == nil) {
            snprintf(message, message_size, "MPSGraph refused the batch");
            status = BM_ERR_METAL;
        }
    }
    if (status == BM_OK) {
        state->feeds = @{
            xt : batch_tensor(gpu_apple.x, jobs, n),
            yt : batch_tensor(gpu_apple.y, jobs, n),
        };
        state->results = @{ct : batch_tensor(gpu_apple.out, jobs, n)};
        state->execution0 = [MPSGraphExecutionDescriptor new];
        MPSGraphCompilationDescriptor *compilation =
            [MPSGraphCompilationDescriptor new];
        compilation.optimizationLevel = MPSGraphOptimizationLevel0;
        state->execution0.compilationDescriptor = compilation;
    }
    // The route that runs the graph once a job, when its buffers fit.
    if (status == BM_OK && state->values <= BATCH_EACH_VALUES) {
        state->graph_n = batch_graph(1, n, &xt, &yt, &ct, state->ops);
        NSMutableArray<id<MTLBuffer> > *out_buffers =
            [NSMutableArray arrayWithCapacity:jobs];
        NSMutableArray<NSDictionary *> *feeds =
            [NSMutableArray arrayWithCapacity:jobs];
        NSMutableArray<NSDictionary *> *results =
            [NSMutableArray arrayWithCapacity:jobs];
        for (unsigned job = 0; status == BM_OK && job < jobs; job++) {
            id<MTLBuffer> x = [gpu_apple.device
                newBufferWithLength:n * sizeof(float)
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> y = [gpu_apple.device
                newBufferWithLength:n * sizeof(float)
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> out = [gpu_apple.device
                newBufferWithLength:n * sizeof(float)
                            options:MTLResourceStorageModeShared];
            if (x == nil || y == nil || out == nil) {
                status = BM_ERR_MEMORY;
                break;
            }
            memcpy(x.contents,
                   bm_chain_batch_x(state->batch) + (size_t)job * n,
                   n * sizeof(float));
            memcpy(y.contents,
                   bm_chain_batch_y(state->batch) + (size_t)job * n,
                   n * sizeof(float));
            [feeds addObject:@{
                xt : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:x
                                shape:@[ @1, @(n) ]
                             dataType:MPSDataTypeFloat32],
                yt : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:y
                                shape:@[ @1, @(n) ]
                             dataType:MPSDataTypeFloat32],
            }];
            [results addObject:@{
                ct : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:out
                                shape:@[ @1, @(n) ]
                             dataType:MPSDataTypeFloat32],
            }];
            [out_buffers addObject:out];
        }
        if (status == BM_OK && state->graph_n != nil) {
            state->feeds_n = feeds;
            state->results_n = results;
            state->job_out = out_buffers;
            state->has_each = 1;
        } else if (status == BM_OK) {
            status = BM_ERR_METAL;
        }
    }

    // The exact answer, from the same values in the same order.
    float *want = NULL;
    if (status == BM_OK) {
        want = malloc(state->values * sizeof(float));
        if (want == NULL) {
            status = BM_ERR_MEMORY;
        }
    }
    if (status == BM_OK) {
        bm_chain_batch_reference(bm_chain_batch_x(state->batch),
                                 bm_chain_batch_y(state->batch), jobs, n,
                                 bm_chain_batch_stride(state->batch),
                                 state->ops, BM_CHAIN_A, want);
        state->base_candidates[state->base_count++] = BATCH_GRAPH;
        state->base_candidates[state->base_count++] = BATCH_GRAPH0;
        if (state->has_each) {
            state->base_candidates[state->base_count++] = BATCH_GRAPH_N;
        }
        state->base_candidates[state->base_count++] = BATCH_ENCODED;
        // Ours first, so its check stands whatever the base's routes do.
        status = bm_chain_batch_run(state->batch, BM_SUBMIT_WAIT, &(bm_gpu_timing){0});
        if (status == BM_OK) {
            batch_check(state, VS_OURS, bm_chain_batch_output(state->batch),
                        want, &pair->check_pass[VS_OURS],
                        pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        }
    }
    state->trials[0] = '\0';
    int best = -1;
    double best_ns = INFINITY;
    char kept[sizeof pair->check[VS_BASE]];
    for (int c = 0; status == BM_OK && c < state->base_count; c++) {
        batch_piece piece = state->base_candidates[c];
        bm_gpu_timing timing;
        state->base = piece;
        status = batch_piece_call(state, piece, VS_BASE, &timing);
        if (status != BM_OK) {
            snprintf(message, message_size, "%s: %s", batch_piece_name(piece),
                     bm_status_str(status));
            break;
        }
        int pass = 0;
        char text[sizeof pair->check[0]];
        const float *got = batch_output(state, piece);
        float *joined = NULL;
        if (piece == BATCH_GRAPH_N && state->has_each) {
            joined = batch_joined(state, message, message_size);
            if (joined == NULL) {
                status = BM_ERR_MEMORY;
                break;
            }
            got = joined;
        }
        batch_check(state, VS_BASE, got, want, &pass, text, sizeof text);
        free(joined);
        double ns = INFINITY;
        if (pass) {
            status = batch_choose_completion(state, piece, VS_BASE, &ns, message,
                                             message_size);
            if (status != BM_OK) {
                break;
            }
        }
        if (best < 0 || ns < best_ns) {
            best = c;
            best_ns = ns;
            pair->check_pass[VS_BASE] = pass;
            memcpy(kept, text, sizeof kept);
        }
    }
    free(want);
    if (status == BM_OK) {
        memcpy(pair->check[VS_BASE], kept, sizeof pair->check[VS_BASE]);
        state->base = state->base_candidates[best >= 0 ? best : 0];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 batch_piece_name(state->base));
        double ours_ns = INFINITY;
        status = batch_choose_completion(state, state->ours, VS_OURS, &ours_ns,
                                         message, message_size);
    }
    if (status != BM_OK) {
        batch_release(state);
        if (message[0] == '\0') {
            snprintf(message, message_size, "%s: %s", request->name,
                     bm_status_str(status));
        }
        return status;
    }
    snprintf(pair->trials, sizeof pair->trials, "%s", state->trials);
    pair->state = state;
    pair->sample = batch_sample;
    pair->release = batch_release;
    pair->calls = 1;
    pair->bytes = bm_chain_batch_bytes(state->batch);
    pair->flops = (double)state->ops * 3.0 * (double)state->values;
    return BM_OK;
}

// The GPU cases live in one file, so a case in cmd_vs.c picks its way in here:
// the split product has a prepare of its own, and the chain, its two shapes and
// the tiny launch share one.
bm_status vs_gpu_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request != NULL && request->name != NULL &&
        (strcmp(request->name, "gemm.hetero.f32") == 0 ||
         strcmp(request->name, "gemm.hetero.f16") == 0 ||
         strcmp(request->name, "gemm.hetero.bf16") == 0)) {
        return hetero_prepare(request, pair, message, message_size);
    }
    if (request != NULL && request->name != NULL &&
        strcmp(request->name, "gpu.chain.batch") == 0) {
        return batch_prepare(request, pair, message, message_size);
    }
    return chain_prepare(request, pair, message, message_size);
}
