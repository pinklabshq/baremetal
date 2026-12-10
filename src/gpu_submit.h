// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GPU_SUBMIT_H
#define BAREMETAL_GPU_SUBMIT_H

#import <Metal/Metal.h>

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>
#include <baremetal/timing.h>

// How a submission learns its command buffer has finished: the published
// waitUntilCompleted, which parks the calling thread on a semaphore, or a spin
// on the MTLSharedEvent the buffer signals before it exits. Both are timed the
// same way, so a caller can report what the choice costs.
typedef enum bm_submit_completion {
    BM_SUBMIT_WAIT = 0,
    BM_SUBMIT_SPIN = 1,
} bm_submit_completion;

#define BM_SUBMIT_COMPLETION_COUNT 2

// The pipelines one submit path keeps, and the named buffers it hands out. One
// entry is one function of one source, and a kernel written for a chain's op
// count is a source of its own, so a caller that holds chains of several counts
// beside their batches needs a few entries each.
#define BM_SUBMIT_PIPELINE_CACHE 32
#define BM_SUBMIT_BUFFER_CACHE 8

// A device, one command queue, one shared event, the pipelines compiled so far
// and the buffers handed out, kept for the life of the process. Everything a
// call needs at the top of a loop that pays for itself once: a queue costs
// about 10 us to make and a pipeline several hundred, both of which a
// launch-dominated call cannot afford per call. Opaque so a C caller can hold
// it; only this library's Objective-C fills it.
typedef struct bm_submit bm_submit;

// "wait" or "spin", so a report names what it timed.
const char *bm_submit_completion_name(bm_submit_completion completion);

// Opens the device and its queue. Returns BM_OK, BM_ERR_ARG for a null out,
// BM_ERR_METAL when this machine has no Metal device or refuses the queue, or
// BM_ERR_MEMORY. *out is set only on BM_OK; the caller closes it.
bm_status bm_submit_open(bm_submit **out, char *message, size_t message_size);

// Releases everything submit holds. Accepts null.
void bm_submit_close(bm_submit *submit);

// The device and queue submit keeps. Null for a null submit.
id<MTLDevice> bm_submit_device(const bm_submit *submit);
id<MTLCommandQueue> bm_submit_queue(const bm_submit *submit);

// The pipeline for function in source, compiled the first time and kept, so the
// same (source, function) pair gives back the same object and only the first
// call compiles. Returns nil with the reason in message when Metal refuses the
// source or the function, or when the cache is full.
id<MTLComputePipelineState> bm_submit_pipeline(bm_submit *submit,
                                               const char *source,
                                               const char *function,
                                               char *message,
                                               size_t message_size);

// A shared buffer of at least bytes under key, made on the first call and kept
// for every call after it, so a submission encodes arguments into memory it
// already holds. Contents are undefined until the caller writes them; a later
// call with a larger bytes replaces the buffer. Returns nil when Metal refuses
// the allocation or the cache is full.
id<MTLBuffer> bm_submit_buffer(bm_submit *submit, const char *key,
                               size_t bytes);

// Whether a call makes its command buffer with the queue's
// commandBufferWithUnretainedReferences, which does not retain every resource
// the buffer names. A caller that promises nothing it encoded can be released
// before the buffer finishes saves a retain and a release an object; one that
// cannot must leave this off, which is what it starts as, because a library
// cannot make that promise for its caller.
void bm_submit_set_unretained(bm_submit *submit, int unretained);
int bm_submit_unretained(const bm_submit *submit);

// What one call encodes into its command buffer. It must end its encoders but
// never commit or wait.
typedef void (^bm_submit_encode)(id<MTLCommandBuffer> buffer);

// Makes one command buffer from submit's queue, lets encode fill it, and
// submits it, returning as completion says; fills out with the same four times
// as bm_gpu_time. Returns BM_OK, BM_ERR_ARG for a null argument, BM_ERR_METAL
// when the queue gives no command buffer, or BM_ERR_GPU when the call finished
// with an error or the event never reached its value.
bm_status bm_submit_run(bm_submit *submit, bm_submit_completion completion,
                        bm_submit_encode encode, bm_gpu_timing *out);

#endif
