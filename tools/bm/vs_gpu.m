// SPDX-License-Identifier: Apache-2.0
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
#include "vs.h"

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

bm_status vs_gpu_prepare(const vs_request *request, vs_pair *pair,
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
