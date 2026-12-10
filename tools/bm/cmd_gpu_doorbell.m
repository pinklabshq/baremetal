// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

const char cmd_gpu_doorbell_summary[] =
    "measure whether a running kernel can see the CPU write a doorbell";

// A kernel kept resident on the GPU would take work from a value the CPU writes
// into shared memory. That only works if a store the CPU makes while the kernel
// is running reaches the kernel, and this measures whether it does, per way of
// asking for it: the plain shared buffer this machine has been measured with, a
// store and a load with the strongest ordering Metal Shading Language offers,
// and a buffer declared coherent, which is the qualifier 3.2 added for exactly
// this question. A control measures the store that lands on a line the kernel
// has not read, which says the store is in memory at all, so a run that sees
// nothing is about the line and not about the store.
//
// The probe is a measurement and not a test: which answer is right depends on
// the machine and the OS, and the library does not depend on the answer. Re-run
// it after any of them change.
static const char relaxed_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "kernel void poll_relaxed(device atomic_uint *door [[buffer(0)]],\n"
    "                         device atomic_uint *own [[buffer(1)]],\n"
    "                         constant uint &polls [[buffer(2)]],\n"
    "                         uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    uint seen = 0;\n"
    "    for (uint s = 1; s <= polls; s++) {\n"
    "        if (atomic_load_explicit(&door[0], memory_order_relaxed) != 0 &&\n"
    "            seen == 0) {\n"
    "            seen = s;\n"
    "        }\n"
    "    }\n"
    "    if (i == 0) {\n"
    "        atomic_store_explicit(&own[0], seen, memory_order_relaxed);\n"
    "        atomic_store_explicit(&own[1], polls, memory_order_relaxed);\n"
    "    }\n"
    "}\n";

// The same poll with a sequentially consistent device-scope fence on both sides
// of every look. This SDK's Metal Shading Language has no memory_order_acquire
// and no device-scope sequentially consistent atomic load, so the fence is how
// the ordering an acquire would ask for is spelled here.
static const char ordered_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "kernel void poll_ordered(device atomic_uint *door [[buffer(0)]],\n"
    "                         device atomic_uint *own [[buffer(1)]],\n"
    "                         constant uint &polls [[buffer(2)]],\n"
    "                         uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    uint seen = 0;\n"
    "    for (uint s = 1; s <= polls; s++) {\n"
    "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,\n"
    "                            thread_scope_device);\n"
    "        uint v = atomic_load_explicit(&door[0], memory_order_relaxed);\n"
    "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,\n"
    "                            thread_scope_device);\n"
    "        if (v != 0 && seen == 0) {\n"
    "            seen = s;\n"
    "        }\n"
    "    }\n"
    "    if (i == 0) {\n"
    "        atomic_store_explicit(&own[0], seen, memory_order_relaxed);\n"
    "        atomic_store_explicit(&own[1], polls, memory_order_relaxed);\n"
    "    }\n"
    "}\n";

// A buffer the language is told to keep coherent with the CPU, read with the
// device-scope fence on both sides of every look.
static const char coherent_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "kernel void poll_coherent(device coherent(device) uint *door [[buffer(0)]],\n"
    "                          device atomic_uint *own [[buffer(1)]],\n"
    "                          constant uint &polls [[buffer(2)]],\n"
    "                          uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    uint seen = 0;\n"
    "    for (uint s = 1; s <= polls; s++) {\n"
    "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,\n"
    "                            thread_scope_device);\n"
    "        uint v = door[0];\n"
    "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,\n"
    "                            thread_scope_device);\n"
    "        if (v != 0 && seen == 0) {\n"
    "            seen = s;\n"
    "        }\n"
    "    }\n"
    "    if (i == 0) {\n"
    "        atomic_store_explicit(&own[0], seen, memory_order_relaxed);\n"
    "        atomic_store_explicit(&own[1], polls, memory_order_relaxed);\n"
    "    }\n"
    "}\n";

// The control: a kernel that spins on a buffer only the GPU writes, and only
// then reads a doorbell it has never touched, so its first look at that line
// comes after the CPU's store.
static const char first_look_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "kernel void first_look(device atomic_uint *door [[buffer(0)]],\n"
    "                       device atomic_uint *own [[buffer(1)]],\n"
    "                       constant uint &spins_to [[buffer(2)]],\n"
    "                       uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    uint spins = 0;\n"
    "    for (;;) {\n"
    "        atomic_store_explicit(&own[1], spins, memory_order_relaxed);\n"
    "        if (++spins >= spins_to) {\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    uint got = atomic_load_explicit(&door[0], memory_order_relaxed);\n"
    "    if (i == 0) {\n"
    "        atomic_store_explicit(&own[0], got, memory_order_relaxed);\n"
    "    }\n"
    "}\n";

// Iterations of a polling kernel: a couple of hundred milliseconds of polling,
// long enough for the store to land well inside it.
#define DOORBELL_POLLS 2000000

// Spins before the control's single look, about a hundred milliseconds.
#define DOORBELL_FIRST_LOOK_SPINS 8000000

// How long the CPU waits before storing. The first command buffer a process
// commits can start later than the 52 us a warm one pays, so the wait is far
// longer than that, and the probe times that start first and refuses to read
// anything into a run when it is longer than this.
#define DOORBELL_STORE_MS 20

// How long a run must take for the store to have landed inside it.
#define DOORBELL_ROOM_MS 100

// The other job a resident kernel is measured against, and how many samples.
#define DOORBELL_WORK_BYTES (4u << 20)
#define DOORBELL_COST_SAMPLES 9

// Polls of the spinning kernel in the cost rows. A poll is serialized across
// the threads of its threadgroup, so a full grid's poll costs it about a
// thousand single-thread polls: the two counts below give the same few
// milliseconds of spin either way, which is all the other job needs to land
// inside it.
#define DOORBELL_COST_POLLS_ONE 50000
#define DOORBELL_COST_POLLS_MANY 300

typedef struct doorbell_variant {
    const char *name;
    const char *source;
    const char *function;
    const char *language;
    int version;  // MTLLanguageVersion, 0 for the compiler's default
    int control;  // reads a line it has not read instead of polling
} doorbell_variant;

static const doorbell_variant doorbell_variants[] = {
    {"relaxed", relaxed_source, "poll_relaxed", "default", 0, 0},
    {"ordered", ordered_source, "poll_ordered", "3.2", MTLLanguageVersion3_2, 0},
    {"coherent", coherent_source, "poll_coherent", "3.2", MTLLanguageVersion3_2,
     0},
    {"first look", first_look_source, "first_look", "3.2",
     MTLLanguageVersion3_2, 1},
};

#define DOORBELL_VARIANT_COUNT \
    (sizeof doorbell_variants / sizeof doorbell_variants[0])

static uint64_t now_ns(void)
{
    return bm_cpu_now_ns();
}

static uint32_t word(const id<MTLBuffer> buffer, size_t index)
{
    return ((volatile uint32_t *)buffer.contents)[index];
}

static void clear(id<MTLBuffer> buffer)
{
    volatile uint32_t *words = (volatile uint32_t *)buffer.contents;
    for (size_t i = 0; i < 8; i++) {
        words[i] = 0;
    }
}

typedef struct doorbell_state {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandQueue> other;
    id<MTLBuffer> door;
    id<MTLBuffer> own;
    id<MTLBuffer> work;
} doorbell_state;

// Compiles one variant, since the language version is part of what is being
// measured and the library's pipeline cache compiles everything the same way.
static id<MTLComputePipelineState> compile(doorbell_state *state,
                                           const doorbell_variant *variant,
                                           char *message, size_t message_size)
{
    MTLCompileOptions *options = nil;
    if (variant->version != 0) {
        options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)variant->version;
    }
    NSError *error = nil;
    id<MTLLibrary> library = [state->device
        newLibraryWithSource:@(variant->source)
                     options:options
                       error:&error];
    if (library == nil) {
        snprintf(message, message_size, "%s",
                 error.localizedDescription.UTF8String);
        return nil;
    }
    id<MTLFunction> function = [library newFunctionWithName:@(variant->function)];
    if (function == nil) {
        snprintf(message, message_size, "the source defines no %s",
                 variant->function);
        return nil;
    }
    id<MTLComputePipelineState> pipeline =
        [state->device newComputePipelineStateWithFunction:function error:&error];
    if (pipeline == nil) {
        snprintf(message, message_size, "%s",
                 error.localizedDescription.UTF8String);
    }
    return pipeline;
}

static id<MTLCommandBuffer> submit(doorbell_state *state,
                                   id<MTLComputePipelineState> pipeline,
                                   uint32_t amount)
{
    id<MTLCommandBuffer> buffer = [state->queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:state->door offset:0 atIndex:0];
    [encoder setBuffer:state->own offset:0 atIndex:1];
    [encoder setBytes:&amount length:sizeof amount atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    [buffer commit];
    return buffer;
}

// How long this process waits for its first command buffer to start, which is
// what decides whether a store made after a fixed wait lands inside a kernel.
static double launch_ms(doorbell_state *state, id<MTLComputePipelineState> poll)
{
    clear(state->door);
    clear(state->own);
    uint64_t start = now_ns();
    id<MTLCommandBuffer> buffer = submit(state, poll, 1);
    [buffer waitUntilCompleted];
    return (double)(now_ns() - start) / 1e6;
}

static void report_usage(FILE *out, const char *progname)
{
    fprintf(out,
            "usage: %s doorbell [-h | --help] [--polls <n>] [--cost]\n\n"
            "%s.\n\n"
            "A run polls a word in a shared buffer for --polls iterations (default\n"
            "%d, a couple of hundred milliseconds) while the CPU stores a value into\n"
            "it %d ms after the commit, and reports the iteration the kernel first\n"
            "saw that value, or that it never did. Each way of asking for the store\n"
            "to be visible is compiled at the language version it needs: the plain\n"
            "shared buffer with relaxed atomics, the same with sequential\n"
            "consistency and a device fence, and a buffer declared coherent(device)\n"
            "read across a device-scope fence, the last two at Metal Shading\n"
            "Language 3.2. A control kernel reads a doorbell line it has not touched\n"
            "before, after the store, which says the store reached memory at all.\n\n"
            "Every kernel runs a bounded count and every run waits for its command\n"
            "buffer, so nothing is left on the GPU. The probe times this process's\n"
            "first command buffer and reports that runs are inconclusive if it took\n"
            "longer than the store wait.\n",
            progname, cmd_gpu_doorbell_summary, DOORBELL_POLLS, DOORBELL_STORE_MS);
}

static int seed_cost(doorbell_state *state, id<MTLComputePipelineState> poll,
                     double *quiet, double *one, double *many)
{
    id<MTLComputePipelineState> work_pipeline = nil;
    NSError *error = nil;
    id<MTLLibrary> library = [state->device
        newLibraryWithSource:
            @"#include <metal_stdlib>\n"
             "using namespace metal;\n"
             "kernel void work(device float4 *a [[buffer(0)]],\n"
             "                 uint i [[thread_position_in_grid]])\n"
             "{\n"
             "    float4 v = a[i];\n"
             "    a[i] = v * 1.5f + 2.0f;\n"
             "}\n"
            options:nil
              error:&error];
    if (library == nil) {
        return 0;
    }
    work_pipeline = [state->device
        newComputePipelineStateWithFunction:[library newFunctionWithName:@"work"]
                                      error:&error];
    if (work_pipeline == nil) {
        return 0;
    }
    // A GPU that has just been idle runs its clocks low, and the first sample
    // would then measure the power state rather than the resident kernel, so
    // the work is run a few times untimed before anything is kept.
    for (int warm = 0; warm < 4; warm++) {
        id<MTLCommandBuffer> buffer = [state->other commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
        [encoder setComputePipelineState:work_pipeline];
        [encoder setBuffer:state->work offset:0 atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(DOORBELL_WORK_BYTES / 16, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        [buffer commit];
        [buffer waitUntilCompleted];
    }
    uint64_t samples[3][DOORBELL_COST_SAMPLES];
    int counts[3] = {0, 0, 0};
    for (int sample = 0; sample < 3 * DOORBELL_COST_SAMPLES; sample++) {
        int kind = sample % 3;  // 0 quiet, 1 one threadgroup, 2 a full grid
        id<MTLCommandBuffer> spin = nil;
        if (kind != 0) {
            spin = [state->queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [spin computeCommandEncoder];
            [encoder setComputePipelineState:poll];
            [encoder setBuffer:state->door offset:0 atIndex:0];
            [encoder setBuffer:state->own offset:0 atIndex:1];
            uint32_t amount =
                kind == 1 ? DOORBELL_COST_POLLS_ONE : DOORBELL_COST_POLLS_MANY;
            [encoder setBytes:&amount length:sizeof amount atIndex:2];
            NSUInteger threads = kind == 1 ? 32 : 1024;
            [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            [encoder endEncoding];
            [spin commit];
            usleep(2000);
        }
        uint64_t start = now_ns();
        id<MTLCommandBuffer> buffer = [state->other commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
        [encoder setComputePipelineState:work_pipeline];
        [encoder setBuffer:state->work offset:0 atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(DOORBELL_WORK_BYTES / 16, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        [buffer commit];
        [buffer waitUntilCompleted];
        uint64_t took = now_ns() - start;
        if (spin != nil) {
            [spin waitUntilCompleted];
        }
        if (counts[kind] < DOORBELL_COST_SAMPLES) {
            samples[kind][counts[kind]++] = took;
        }
    }
    for (int kind = 0; kind < 3; kind++) {
        for (int a = 0; a < counts[kind]; a++) {
            for (int b = a + 1; b < counts[kind]; b++) {
                if (samples[kind][b] < samples[kind][a]) {
                    uint64_t swap = samples[kind][a];
                    samples[kind][a] = samples[kind][b];
                    samples[kind][b] = swap;
                }
            }
        }
    }
    *quiet = (double)samples[0][counts[0] / 2] / 1000.0;
    *one = (double)samples[1][counts[1] / 2] / 1000.0;
    *many = (double)samples[2][counts[2] / 2] / 1000.0;
    return 1;
}

int cmd_gpu_doorbell(int argc, char **argv)
{
    uint32_t polls = DOORBELL_POLLS;
    int cost = 0;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            report_usage(stdout, "bm gpu");
            return 0;
        }
        if (strcmp(argv[i], "--polls") == 0 && i + 1 < argc) {
            polls = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (polls == 0) {
                fprintf(stderr, "bm gpu doorbell: --polls must be at least 1\n");
                return 2;
            }
            continue;
        }
        if (strcmp(argv[i], "--cost") == 0) {
            cost = 1;
            continue;
        }
        fprintf(stderr, "bm gpu doorbell: unknown argument '%s'\n", argv[i]);
        return 2;
    }

    @autoreleasepool {
        doorbell_state state = {nil, nil, nil, nil, nil, nil};
        state.device = MTLCreateSystemDefaultDevice();
        if (state.device == nil) {
            fprintf(stderr, "bm gpu doorbell: this machine has no Metal device\n");
            return 1;
        }
        state.queue = [state.device newCommandQueue];
        state.other = [state.device newCommandQueue];
        state.door = [state.device newBufferWithLength:4096
                                               options:MTLResourceStorageModeShared];
        state.own = [state.device newBufferWithLength:4096
                                              options:MTLResourceStorageModeShared];
        state.work = [state.device newBufferWithLength:DOORBELL_WORK_BYTES
                                               options:MTLResourceStorageModePrivate];
        if (state.queue == nil || state.other == nil || state.door == nil ||
            state.own == nil || state.work == nil) {
            fprintf(stderr, "bm gpu doorbell: Metal refused a queue or a buffer\n");
            return 1;
        }

        char message[512] = "";
        id<MTLComputePipelineState> poll =
            compile(&state, &doorbell_variants[0], message, sizeof message);
        if (poll == nil) {
            fprintf(stderr, "bm gpu doorbell: %s\n", message);
            return 1;
        }
        double launch = launch_ms(&state, poll);
        int conclusive = launch < (double)DOORBELL_STORE_MS;

        printf("doorbell: a CPU store into a shared buffer while a kernel polls it\n");
        printf("  polls a run %u, store %d ms after the commit, first command\n"
               "  buffer of this process %.1f ms%s\n",
               polls, DOORBELL_STORE_MS, launch,
               conclusive ? "" : " (longer than the store wait: runs are inconclusive)");
        printf("\n  %-11s %-8s %5s %9s %10s %10s %s\n", "variant", "language",
               "polls", "seen at", "latency", "elapsed", "result");
        fflush(stdout);
        for (size_t v = 0; v < DOORBELL_VARIANT_COUNT; v++) {
            const doorbell_variant *variant = &doorbell_variants[v];
            message[0] = '\0';
            id<MTLComputePipelineState> pipeline =
                compile(&state, variant, message, sizeof message);
            if (pipeline == nil) {
                printf("  %-11s %-8s %5s %9s %10s %10s refused: %s\n",
                       variant->name, variant->language, "-", "-", "-", "-",
                       message);
                continue;
            }
            uint32_t amount = variant->control ? DOORBELL_FIRST_LOOK_SPINS : polls;
            clear(state.door);
            clear(state.own);
            uint64_t start = now_ns();
            id<MTLCommandBuffer> buffer = submit(&state, pipeline, amount);
            usleep(DOORBELL_STORE_MS * 1000);
            __atomic_store_n((uint32_t *)state.door.contents, 7u, __ATOMIC_RELEASE);
            [buffer waitUntilCompleted];
            uint64_t took = now_ns() - start;
            uint32_t seen = word(state.own, 0);
            uint32_t ran = word(state.own, 1);
            if (buffer.status != MTLCommandBufferStatusCompleted) {
                printf("  %-11s %-8s %5u %9s %10s %8.1f ms command buffer "
                       "status %ld\n",
                       variant->name, variant->language, amount, "-", "-",
                       (double)took / 1e6, (long)buffer.status);
                continue;
            }
            int room = (double)took / 1e6 >= (double)DOORBELL_ROOM_MS;
            if (variant->control) {
                printf("  %-11s %-8s %5u %9s %10s %8.1f ms %s\n", variant->name,
                       variant->language, amount, "-", "-",
                       (double)took / 1e6,
                       seen == 7u ? "seen: the store reached memory"
                                  : "not seen: the store never reached memory");
                continue;
            }
            if (ran != amount) {
                printf("  %-11s %-8s %5u %9s %10s %8.1f ms ran %u of %u "
                       "iterations\n",
                       variant->name, variant->language, amount, "-", "-",
                       (double)took / 1e6, ran, amount);
                continue;
            }
            if (!room || !conclusive) {
                printf("  %-11s %-8s %5u %9s %10s %8.1f ms inconclusive: no room "
                       "for the store inside the run\n",
                       variant->name, variant->language, amount, "-", "-",
                       (double)took / 1e6);
                continue;
            }
            // The kernel cannot report a time, so a run's own wall per poll
            // turns the iteration it saw into how long a doorbell would have
            // taken to arrive.
            double poll_ns = (double)took / (double)amount;
            char latency[32] = "-";
            if (seen != 0) {
                snprintf(latency, sizeof latency, "%.1f us",
                         (double)seen * poll_ns / 1000.0);
            }
            printf("  %-11s %-8s %5u %9s %10s %8.1f ms %s\n", variant->name,
                   variant->language, amount,
                   seen != 0 ? "yes" : "never", latency,
                   (double)took / 1e6,
                   seen != 0 ? "seen: a resident kernel can be driven this way"
                             : "not seen: the kernel ran its whole bound");
            fflush(stdout);
        }
        printf("\n  'seen at' is the iteration whose load first returned the stored\n"
               "  value, or never. The latency is that iteration times the run's\n"
               "  own cost a poll, so it is an estimate from wall time: the kernel\n"
               "  cannot report a clock of its own.\n");

        if (cost) {
            double quiet = 0, one = 0, many = 0;
            if (seed_cost(&state, poll, &quiet, &one, &many)) {
                printf("\nanother GPU job's wall, alternating with a quiet machine\n");
                printf("  quiet %.1f us, 32 threads resident %.1f us (%+.0f%%), "
                       "1024 resident %.1f us (%+.0f%%), medians of %d\n",
                       quiet, one, (one / quiet - 1.0) * 100.0, many,
                       (many / quiet - 1.0) * 100.0, DOORBELL_COST_SAMPLES);
            }
        }
    }
    return 0;
}
