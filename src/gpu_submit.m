// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu_submit.h"

// Every Metal object below is held as a retained void pointer, which is how a
// heap struct holds one under ARC (src/clocks.m keeps its GPU load the same
// way). A bridge cast brings it back for use.
typedef struct submit_pipeline {
    void *pipeline;
    char *source;
    char *function;
} submit_pipeline;

typedef struct submit_buffer {
    void *buffer;
    char *key;
    size_t bytes;
} submit_buffer;

struct bm_submit {
    void *device;
    void *queue;
    void *event;
    uint64_t signals;
    submit_pipeline pipelines[BM_SUBMIT_PIPELINE_CACHE];
    size_t pipeline_count;
    submit_buffer buffers[BM_SUBMIT_BUFFER_CACHE];
    size_t buffer_count;
    int unretained;
};

static void release(void *object)
{
    if (object != NULL) {
        CFRelease((CFTypeRef)object);
    }
}

const char *bm_submit_completion_name(bm_submit_completion completion)
{
    switch (completion) {
    case BM_SUBMIT_WAIT:
        return "wait";
    case BM_SUBMIT_SPIN:
        return "spin";
    }
    return NULL;
}

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message != NULL && message_size > 0) {
        snprintf(message, message_size, "%s", text);
    }
}

static void set_error_message(char *message, size_t message_size,
                              NSError *error, const char *fallback)
{
    const char *text = error != nil ? error.localizedDescription.UTF8String
                                    : NULL;
    set_message(message, message_size, text != NULL ? text : fallback);
}

static char *copy_of(const char *text)
{
    size_t bytes = strlen(text) + 1;
    char *copy = malloc(bytes);
    if (copy != NULL) {
        memcpy(copy, text, bytes);
    }
    return copy;
}

bm_status bm_submit_open(bm_submit **out, char *message, size_t message_size)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_message(message, message_size,
                        "this machine has no Metal device");
            return BM_ERR_METAL;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLSharedEvent> event = [device newSharedEvent];
        if (queue == nil || event == nil) {
            set_message(message, message_size,
                        "Metal refused the command queue or the shared event");
            return BM_ERR_METAL;
        }
        bm_submit *submit = calloc(1, sizeof *submit);
        if (submit == NULL) {
            return BM_ERR_MEMORY;
        }
        submit->device = (void *)CFBridgingRetain(device);
        submit->queue = (void *)CFBridgingRetain(queue);
        submit->event = (void *)CFBridgingRetain(event);
        *out = submit;
    }
    return BM_OK;
}

void bm_submit_close(bm_submit *submit)
{
    if (submit == NULL) {
        return;
    }
    for (size_t i = 0; i < submit->pipeline_count; i++) {
        release(submit->pipelines[i].pipeline);
        free(submit->pipelines[i].source);
        free(submit->pipelines[i].function);
    }
    for (size_t i = 0; i < submit->buffer_count; i++) {
        release(submit->buffers[i].buffer);
        free(submit->buffers[i].key);
    }
    release(submit->device);
    release(submit->queue);
    release(submit->event);
    free(submit);
}

void bm_submit_set_unretained(bm_submit *submit, int unretained)
{
    if (submit != NULL) {
        submit->unretained = unretained != 0;
    }
}

int bm_submit_unretained(const bm_submit *submit)
{
    return submit != NULL ? submit->unretained : 0;
}

id<MTLDevice> bm_submit_device(const bm_submit *submit)
{
    return submit != NULL ? (__bridge id<MTLDevice>)submit->device : nil;
}

id<MTLCommandQueue> bm_submit_queue(const bm_submit *submit)
{
    return submit != NULL ? (__bridge id<MTLCommandQueue>)submit->queue : nil;
}

id<MTLComputePipelineState> bm_submit_pipeline(bm_submit *submit,
                                               const char *source,
                                               const char *function,
                                               char *message,
                                               size_t message_size)
{
    if (submit == NULL || source == NULL || function == NULL) {
        set_message(message, message_size, "a null source or function");
        return nil;
    }
    const char *key = function;
    for (size_t i = 0; i < submit->pipeline_count; i++) {
        const submit_pipeline *kept = &submit->pipelines[i];
        if (strcmp(kept->function, key) == 0 &&
            strcmp(kept->source, source) == 0) {
            return (__bridge id<MTLComputePipelineState>)kept->pipeline;
        }
    }
    if (submit->pipeline_count >= BM_SUBMIT_PIPELINE_CACHE) {
        set_message(message, message_size, "the pipeline cache is full");
        return nil;
    }
    @autoreleasepool {
        id<MTLDevice> device = bm_submit_device(submit);
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source)
                                                      options:nil
                                                        error:&error];
        if (library == nil) {
            set_error_message(message, message_size, error,
                              "Metal refused the source");
            return nil;
        }
        id<MTLFunction> compiled = [library newFunctionWithName:@(function)];
        if (compiled == nil) {
            set_message(message, message_size,
                        "the source does not define the function");
            return nil;
        }
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:compiled error:&error];
        if (pipeline == nil) {
            set_error_message(message, message_size, error,
                              "Metal refused the pipeline");
            return nil;
        }
        char *source_copy = copy_of(source);
        char *function_copy = copy_of(key);
        if (source_copy == NULL || function_copy == NULL) {
            free(source_copy);
            free(function_copy);
            set_message(message, message_size, "cannot hold the pipeline key");
            return nil;
        }
        submit_pipeline *kept = &submit->pipelines[submit->pipeline_count++];
        kept->pipeline = (void *)CFBridgingRetain(pipeline);
        kept->source = source_copy;
        kept->function = function_copy;
        return pipeline;
    }
}

id<MTLBuffer> bm_submit_buffer(bm_submit *submit, const char *key,
                               size_t bytes)
{
    if (submit == NULL || key == NULL || bytes == 0) {
        return nil;
    }
    for (size_t i = 0; i < submit->buffer_count; i++) {
        submit_buffer *kept = &submit->buffers[i];
        if (strcmp(kept->key, key) != 0) {
            continue;
        }
        if (kept->bytes >= bytes) {
            return (__bridge id<MTLBuffer>)kept->buffer;
        }
        id<MTLDevice> device = bm_submit_device(submit);
        id<MTLBuffer> grown = [device newBufferWithLength:bytes
                                                  options:MTLResourceStorageModeShared];
        if (grown == nil) {
            return nil;
        }
        release(kept->buffer);
        kept->buffer = (void *)CFBridgingRetain(grown);
        kept->bytes = bytes;
        return grown;
    }
    if (submit->buffer_count >= BM_SUBMIT_BUFFER_CACHE) {
        return nil;
    }
    id<MTLBuffer> buffer = [bm_submit_device(submit)
        newBufferWithLength:bytes
                    options:MTLResourceStorageModeShared];
    char *key_copy = copy_of(key);
    if (buffer == nil || key_copy == NULL) {
        free(key_copy);
        return nil;
    }
    submit_buffer *kept = &submit->buffers[submit->buffer_count++];
    kept->buffer = (void *)CFBridgingRetain(buffer);
    kept->key = key_copy;
    kept->bytes = bytes;
    return buffer;
}

bm_status bm_submit_run(bm_submit *submit, bm_submit_completion completion,
                        bm_submit_encode encode, bm_gpu_timing *out)
{
    if (submit == NULL || encode == nil || out == NULL ||
        bm_submit_completion_name(completion) == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandQueue> queue = bm_submit_queue(submit);
        id<MTLCommandBuffer> buffer = submit->unretained
                                          ? [queue commandBufferWithUnretainedReferences]
                                          : [queue commandBuffer];
        if (buffer == nil) {
            return BM_ERR_METAL;
        }
        encode(buffer);
        if (completion == BM_SUBMIT_SPIN) {
            uint64_t value = ++submit->signals;
            [buffer encodeSignalEvent:(__bridge id<MTLSharedEvent>)submit->event
                                value:value];
            return bm_gpu_time_event(
                buffer, (__bridge id<MTLSharedEvent>)submit->event, value, out);
        }
        return bm_gpu_time(buffer, out);
    }
}
