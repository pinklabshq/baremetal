// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/archive.h>

// Metal's limit on buffer arguments to one compute function.
#define MAX_BUFFERS 31

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message != NULL && message_size > 0) {
        snprintf(message, message_size, "%s", text);
    }
}

static void set_error_message(char *message, size_t message_size,
                              const char *what, NSError *error)
{
    if (message == NULL || message_size == 0) {
        return;
    }
    const char *text = error != nil ? error.localizedDescription.UTF8String : NULL;
    snprintf(message, message_size, "%s: %s", what,
             text != NULL ? text : "no reason given");
}

// The words every buffer starts with: a fixed xorshift sequence per buffer
// index, mapped onto floats in [-1, 1), so a run and its reference read the
// same values on every machine.
static uint32_t first_state(NSUInteger index)
{
    return 0x9e3779b9u + (uint32_t)index * 0x85ebca6bu;
}

static uint32_t next_word(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    float value = (float)(*state >> 8) / 8388608.0f - 1.0f;
    uint32_t word;
    memcpy(&word, &value, sizeof word);
    return word;
}

static void fill_buffer(id<MTLBuffer> buffer, NSUInteger index)
{
    uint32_t *words = buffer.contents;
    uint32_t state = first_state(index);
    for (NSUInteger i = 0; i < buffer.length / sizeof *words; i++) {
        words[i] = next_word(&state);
    }
}

static int compare_doubles(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static NSUInteger group_width(id<MTLComputePipelineState> pipeline)
{
    NSUInteger width = pipeline.maxTotalThreadsPerThreadgroup;
    return width > 1024 ? 1024 : width;
}

// The buffers one side of a run binds, in the order of indices.
typedef struct buffer_set {
    NSUInteger count;
    NSUInteger indices[MAX_BUFFERS];
    // Nonzero for a buffer the kernel may write.
    int writable[MAX_BUFFERS];
} buffer_set;

// Commits one dispatch of pipeline over n threads and waits for it. Returns
// the GPU time in milliseconds, or a negative value when the command buffer
// failed, with the reason in message.
static double dispatch(id<MTLCommandQueue> queue,
                       id<MTLComputePipelineState> pipeline,
                       const buffer_set *set, NSArray<id<MTLBuffer>> *buffers,
                       uint64_t n, char *message, size_t message_size)
{
    id<MTLCommandBuffer> buffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    for (NSUInteger b = 0; b < set->count; b++) {
        [encoder setBuffer:buffers[b] offset:0 atIndex:set->indices[b]];
    }
    [encoder dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(group_width(pipeline), 1, 1)];
    [encoder endEncoding];
    [buffer commit];
    [buffer waitUntilCompleted];
    if (buffer.status != MTLCommandBufferStatusCompleted) {
        set_error_message(message, message_size, "the command buffer failed",
                          buffer.error);
        return -1.0;
    }
    return (buffer.GPUEndTime - buffer.GPUStartTime) * 1000.0;
}

// The library the archive was compiled from travels in its __metallib
// section, so the function that keys the archived pipeline comes from the file
// itself and the caller needs no source for it.
static id<MTLLibrary> archived_library(id<MTLDevice> device,
                                       const char *archive_path,
                                       bm_status *status, char *message,
                                       size_t message_size)
{
    bm_archive archive;
    *status = bm_archive_open(archive_path, &archive);
    if (*status != BM_OK || archive.gpu_slice < 0) {
        if (*status == BM_OK) {
            *status = BM_ERR_FORMAT;
        }
        char text[256];
        snprintf(text, sizeof text, "%s: not a serialized archive: %s",
                 archive_path, bm_status_str(*status));
        set_message(message, message_size, text);
        bm_archive_close(&archive);
        return nil;
    }

    bm_archive_section *section =
        bm_archive_find_section(&archive, "__TEXT", "__metallib");
    if (section == NULL) {
        char text[256];
        snprintf(text, sizeof text, "%s: no __TEXT,__metallib section",
                 archive_path);
        set_message(message, message_size, text);
        bm_archive_close(&archive);
        *status = BM_ERR_FORMAT;
        return nil;
    }

    dispatch_data_t data =
        dispatch_data_create(archive.bytes + section->file_offset,
                             (size_t)section->size, NULL,
                             DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    bm_archive_close(&archive);

    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
    if (library == nil) {
        set_error_message(message, message_size,
                          "Metal refused the archive's __metallib", error);
        *status = BM_ERR_FORMAT;
    }
    return library;
}

static bm_status run_on_device(id<MTLDevice> device, const char *archive_path,
                               const char *reference_path, uint64_t n,
                               uint32_t reps, bm_archive_run_result *result,
                               char *message, size_t message_size)
{
    bm_status status = BM_OK;
    id<MTLLibrary> library =
        archived_library(device, archive_path, &status, message, message_size);
    if (library == nil) {
        return status;
    }
    if (library.functionNames.count != 1) {
        set_message(message, message_size,
                    "the archive's library does not hold exactly one function");
        return BM_ERR_ARG;
    }
    NSString *name = library.functionNames.firstObject;
    snprintf(result->function, sizeof result->function, "%s", name.UTF8String);
    id<MTLFunction> function = [library newFunctionWithName:name];

    NSError *error = nil;
    NSString *source_name = [NSString stringWithUTF8String:reference_path];
    NSString *source =
        source_name == nil
            ? nil
            : [NSString stringWithContentsOfFile:source_name
                                        encoding:NSUTF8StringEncoding
                                           error:&error];
    if (source == nil) {
        set_error_message(message, message_size, "the reference cannot be read",
                          error);
        return BM_ERR_READ;
    }

    // The archived pipeline is built before anything is compiled from source,
    // so no function the reference compile leaves alive can answer for it.
    MTLBinaryArchiveDescriptor *archive_descriptor =
        [MTLBinaryArchiveDescriptor new];
    archive_descriptor.url =
        [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path]];
    id<MTLBinaryArchive> archive =
        [device newBinaryArchiveWithDescriptor:archive_descriptor error:&error];
    if (archive == nil) {
        set_error_message(message, message_size,
                          "Metal did not open the binary archive", error);
        result->rejected = 1;
        return BM_OK;
    }

    MTLComputePipelineDescriptor *descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = function;
    descriptor.binaryArchives = @[ archive ];
    id<MTLComputePipelineState> pipeline = [device
        newComputePipelineStateWithDescriptor:descriptor
                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                   reflection:nil
                                        error:&error];
    if (pipeline == nil) {
        set_error_message(message, message_size,
                          "Metal did not build the pipeline from the archive",
                          error);
        result->rejected = 1;
        return BM_OK;
    }

    id<MTLLibrary> reference_library = [device newLibraryWithSource:source
                                                            options:nil
                                                              error:&error];
    if (reference_library == nil) {
        set_error_message(message, message_size,
                          "the reference did not compile", error);
        return BM_ERR_METAL;
    }
    id<MTLFunction> reference = [reference_library newFunctionWithName:name];
    if (reference == nil) {
        char text[160];
        snprintf(text, sizeof text, "the reference defines no function %s",
                 result->function);
        set_message(message, message_size, text);
        return BM_ERR_ARG;
    }
    MTLComputePipelineReflection *reflection = nil;
    id<MTLComputePipelineState> reference_pipeline =
        [device newComputePipelineStateWithFunction:reference
                                            options:MTLPipelineOptionBindingInfo
                                         reflection:&reflection
                                              error:&error];
    if (reference_pipeline == nil) {
        set_error_message(message, message_size,
                          "Metal did not build the reference pipeline", error);
        return BM_ERR_METAL;
    }

    // Every buffer the function declares gets n elements of its own input.
    // One the kernel may write gets a copy per side, compared word for word
    // after both runs; one it only reads is shared.
    buffer_set set = {0};
    NSMutableArray<id<MTLBuffer>> *archived_buffers = [NSMutableArray array];
    NSMutableArray<id<MTLBuffer>> *reference_buffers = [NSMutableArray array];
    for (id<MTLBinding> binding in reflection.bindings) {
        if (binding.type != MTLBindingTypeBuffer || set.count == MAX_BUFFERS) {
            continue;
        }
        NSUInteger element = ((id<MTLBufferBinding>)binding).bufferDataSize;
        if (element < sizeof(float)) {
            element = sizeof(float);
        }
        if ((NSUInteger)n > device.maxBufferLength / element) {
            set_message(message, message_size, "n is past the largest buffer");
            return BM_ERR_ARG;
        }
        NSUInteger length = (NSUInteger)n * element;
        int writable = binding.access != MTLBindingAccessReadOnly;
        id<MTLBuffer> first =
            [device newBufferWithLength:length
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> second =
            writable ? [device newBufferWithLength:length
                                           options:MTLResourceStorageModeShared]
                     : first;
        if (first == nil || second == nil) {
            set_message(message, message_size,
                        "Metal did not allocate the buffers");
            return BM_ERR_METAL;
        }
        fill_buffer(first, binding.index);
        if (writable) {
            fill_buffer(second, binding.index);
        }
        set.indices[set.count] = binding.index;
        set.writable[set.count] = writable;
        set.count++;
        [archived_buffers addObject:first];
        [reference_buffers addObject:second];
    }

    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (dispatch(queue, pipeline, &set, archived_buffers, n, message,
                 message_size) < 0 ||
        dispatch(queue, reference_pipeline, &set, reference_buffers, n, message,
                 message_size) < 0) {
        return BM_ERR_METAL;
    }

    // A reference that changes no word leaves nothing to compare, and a
    // pipeline that wrote nothing would match it.
    uint64_t written = 0;
    for (NSUInteger b = 0; b < set.count; b++) {
        if (!set.writable[b]) {
            continue;
        }
        const uint32_t *got = archived_buffers[b].contents;
        const uint32_t *want = reference_buffers[b].contents;
        uint32_t state = first_state(set.indices[b]);
        for (NSUInteger i = 0; i < reference_buffers[b].length / sizeof *want;
             i++) {
            result->mismatches += got[i] != want[i];
            written += want[i] != next_word(&state);
        }
    }
    if (written == 0) {
        set_message(message, message_size,
                    "the reference kernel wrote no word of any buffer");
        return BM_ERR_ARG;
    }

    if (reps == 0) {
        return BM_OK;
    }
    double *samples = malloc(reps * sizeof *samples);
    if (samples == NULL) {
        set_message(message, message_size, "out of memory for the timings");
        return BM_ERR_METAL;
    }
    for (uint32_t r = 0; r < reps; r++) {
        samples[r] = dispatch(queue, pipeline, &set, archived_buffers, n,
                              message, message_size);
        if (samples[r] < 0) {
            free(samples);
            return BM_ERR_METAL;
        }
    }
    qsort(samples, reps, sizeof *samples, compare_doubles);
    result->reps = reps;
    result->gpu_ms_min = samples[0];
    result->gpu_ms_max = samples[reps - 1];
    result->gpu_ms_median = reps % 2 == 1
                                ? samples[reps / 2]
                                : (samples[reps / 2 - 1] + samples[reps / 2]) / 2;
    free(samples);
    return BM_OK;
}

bm_status bm_archive_run(const char *archive_path, const char *reference_path,
                         uint64_t n, uint32_t reps,
                         bm_archive_run_result *result, char *message,
                         size_t message_size)
{
    if (message != NULL && message_size > 0) {
        message[0] = '\0';
    }
    if (result == NULL) {
        return BM_ERR_ARG;
    }
    memset(result, 0, sizeof *result);
    if (archive_path == NULL || reference_path == NULL || n == 0 ||
        [NSString stringWithUTF8String:archive_path] == nil) {
        set_message(message, message_size, "missing or invalid argument");
        return BM_ERR_ARG;
    }
    result->n = n;

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_message(message, message_size, "this machine has no Metal device");
            return BM_ERR_METAL;
        }
        return run_on_device(device, archive_path, reference_path, n, reps,
                             result, message, message_size);
    }
}
