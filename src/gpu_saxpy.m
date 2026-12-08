// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gpu_saxpy.h"

#include <baremetal/archive.h>
#include <baremetal/corpus.h>
#include <baremetal/isa.h>
#include <baremetal/timing.h>

static const char *const class_names[BM_SAXPY_CLASS_COUNT] = {
    "normal", "zero", "infinity", "nan", "subnormal-input",
    "subnormal-result", "flt-max",
};

const char *bm_saxpy_class_name(bm_saxpy_class class_id)
{
    if ((unsigned)class_id >= BM_SAXPY_CLASS_COUNT) {
        return NULL;
    }
    return class_names[class_id];
}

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

bm_status bm_saxpy_find_program(const bm_archive *archive,
                                uint64_t *file_offset, size_t *size)
{
    if (archive == NULL || file_offset == NULL || size == NULL) {
        return BM_ERR_ARG;
    }
    const bm_archive_section *compute = bm_archive_find_section(
        (bm_archive *)archive, "__TEXT", "__compute");
    bm_corpus_code code;
    if (compute == NULL ||
        bm_corpus_code_range(archive->bytes + compute->file_offset,
                             (size_t)compute->size, &code) != BM_OK) {
        return BM_ERR_FORMAT;
    }
    for (size_t p = 0; p < code.program_count; p++) {
        if (strcmp(code.programs[p].name, BM_SAXPY_PROGRAM) == 0 &&
            code.programs[p].offset < code.size) {
            *file_offset =
                compute->file_offset + code.offset + code.programs[p].offset;
            *size = code.size - (size_t)code.programs[p].offset;
            return BM_OK;
        }
    }
    return BM_ERR_FORMAT;
}

bm_status bm_saxpy_splice(bm_archive *archive, const unsigned char *code,
                          size_t size, bm_archive_rebuild *report)
{
    if (archive == NULL || code == NULL || size == 0) {
        return BM_ERR_ARG;
    }
    bm_archive_section *compute =
        bm_archive_find_section(archive, "__TEXT", "__compute");
    uint64_t program = 0;
    size_t program_size = 0;
    bm_corpus_code range;
    if (compute == NULL ||
        bm_saxpy_find_program(archive, &program, &program_size) != BM_OK ||
        bm_corpus_code_range(archive->bytes + compute->file_offset,
                             (size_t)compute->size, &range) != BM_OK) {
        return BM_ERR_FORMAT;
    }
    const unsigned char *text =
        archive->bytes + compute->file_offset + range.offset;
    size_t kept = (size_t)(program - compute->file_offset - range.offset);
    unsigned char *new_text = malloc(kept + size);
    if (new_text == NULL) {
        return BM_ERR_MEMORY;
    }
    memcpy(new_text, text, kept);
    memcpy(new_text + kept, code, size);

    unsigned char *image = NULL;
    size_t image_size = 0;
    bm_status status = bm_archive_replace_image_section(
        archive->bytes + compute->file_offset, (size_t)compute->size, "__TEXT",
        "__text", new_text, kept + size, &image, &image_size, NULL);
    free(new_text);
    if (status != BM_OK) {
        return status;
    }
    status = bm_archive_replace_section(archive, "__TEXT", "__compute", image,
                                        image_size, report);
    free(image);
    return status;
}

static uint32_t next_state(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

static float from_bits(uint32_t bits)
{
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static uint32_t to_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}

// A float of either sign with a random 23-bit fraction and an exponent from
// low to low + 7.
static float draw_normal(uint32_t *state, int low)
{
    uint32_t r = next_state(state);
    uint32_t exponent = (uint32_t)(127 + low) + ((r >> 23) & 7u);
    uint32_t fraction = next_state(state) & 0x7fffffu;
    return from_bits((r & 0x80000000u) | exponent << 23 | fraction);
}

static float draw_special(bm_saxpy_class class_id, uint32_t *state,
                          float other, int *which)
{
    uint32_t r = next_state(state);
    uint32_t sign = r & 0x80000000u;
    *which = (int)(r & 3u);
    switch (class_id) {
    case BM_SAXPY_ZERO:
        return from_bits(sign);
    case BM_SAXPY_INFINITY:
        return from_bits(sign | 0x7f800000u);
    case BM_SAXPY_NAN: {
        uint32_t payload = next_state(state) & 0x3fffffu;
        uint32_t quiet = (r & 4u) ? 0x400000u : 0;
        return from_bits(sign | 0x7f800000u | quiet | (payload | 1u));
    }
    case BM_SAXPY_SUBNORMAL_INPUT:
        return from_bits(sign | ((next_state(state) & 0x7fffffu) | 1u));
    case BM_SAXPY_FLT_MAX:
        return sign ? -FLT_MAX : FLT_MAX;
    case BM_SAXPY_NORMAL:
    case BM_SAXPY_SUBNORMAL_RESULT:
        break;
    }
    return other;
}

bm_saxpy_class bm_saxpy_class_of(const bm_saxpy_options *options, uint32_t i)
{
    return options->special ? (bm_saxpy_class)(i % BM_SAXPY_CLASS_COUNT)
                            : BM_SAXPY_NORMAL;
}

void bm_saxpy_inputs(const bm_saxpy_options *options, uint32_t n, float *x,
                     float *y)
{
    uint32_t state = BM_SAXPY_SEED;
    for (uint32_t i = 0; i < n; i++) {
        x[i] = draw_normal(&state, -4);
        y[i] = draw_normal(&state, -4);
        bm_saxpy_class class_id = bm_saxpy_class_of(options, i);
        if (class_id == BM_SAXPY_NORMAL) {
            continue;
        }
        if (class_id == BM_SAXPY_SUBNORMAL_RESULT) {
            x[i] = draw_normal(&state, -123);
            y[i] = -(options->a * x[i]);
            continue;
        }
        int which = 0;
        float value = draw_special(class_id, &state, x[i], &which);
        // 0 and 1 replace x, 2 replaces y, 3 replaces both, with the second
        // value of the opposite sign.
        if (which != 2) {
            x[i] = value;
        }
        if (which >= 2) {
            y[i] = which == 3 ? -value : value;
        }
    }
}

float bm_saxpy_reference_value(bm_saxpy_reference reference, float a, float x,
                               float y)
{
#pragma STDC FP_CONTRACT OFF
    if (reference == BM_SAXPY_REF_SEPARATE) {
        float product = a * x;
        return product + y;
    }
    return fmaf(a, x, y);
}

static char *read_text(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    char *text = NULL;
    size_t capacity = 0;
    *size = 0;
    for (;;) {
        if (*size == capacity) {
            capacity = capacity ? 2 * capacity : 4096;
            char *grown = realloc(text, capacity);
            if (grown == NULL) {
                break;
            }
            text = grown;
        }
        size_t got = fread(text + *size, 1, capacity - *size, file);
        *size += got;
        if (got == 0) {
            break;
        }
    }
    int failed = ferror(file) || text == NULL || *size == capacity;
    fclose(file);
    if (failed) {
        free(text);
        return NULL;
    }
    return text;
}

// Compiles the kernel into an archive at archive_path, and splices the
// listing over its _agc.main when there is one.
static bm_status build_archive(const bm_saxpy_options *options,
                               const char *directory, const char *archive_path,
                               bm_saxpy_result *result, char *message,
                               size_t message_size)
{
    char source_path[1024];
    if (options->listing_path != NULL) {
        snprintf(source_path, sizeof source_path, "%s", options->host_path);
    } else {
        const bm_corpus_entry *row = bm_corpus_find("saxpy-f32");
        char source[BM_CORPUS_SOURCE_BYTES];
        if (row == NULL ||
            bm_corpus_source(row, source, sizeof source) != BM_OK) {
            set_message(message, message_size, "no saxpy-f32 corpus row");
            return BM_ERR_ARG;
        }
        snprintf(source_path, sizeof source_path, "%s/saxpy-f32.metal",
                 directory);
        FILE *file = fopen(source_path, "w");
        int written = file != NULL && fputs(source, file) >= 0;
        if (file != NULL && fclose(file) != 0) {
            written = 0;
        }
        if (!written) {
            set_message(message, message_size,
                        "cannot write the saxpy-f32 source");
            return BM_ERR_WRITE;
        }
    }
    bm_status status = bm_archive_compile(source_path, BM_SAXPY_FUNCTION,
                                          archive_path, message, message_size);
    if (options->listing_path == NULL) {
        remove(source_path);
    }
    if (status != BM_OK) {
        return status;
    }

    bm_archive archive;
    status = bm_archive_open(archive_path, &archive);
    if (status != BM_OK) {
        set_message(message, message_size, "the compiled archive does not open");
        return status;
    }
    if (options->listing_path != NULL) {
        size_t length = 0;
        char *text = read_text(options->listing_path, &length);
        if (text == NULL) {
            char line[1200];
            snprintf(line, sizeof line, "%s cannot be read",
                     options->listing_path);
            set_message(message, message_size, line);
            bm_archive_close(&archive);
            return BM_ERR_READ;
        }
        unsigned char *code = NULL;
        size_t size = 0;
        size_t instructions = 0;
        bm_isa_asm_error error;
        status = bm_isa_assemble(text, length, &code, &size, &instructions,
                                 &error);
        free(text);
        if (status != BM_OK) {
            char line[1400];
            snprintf(line, sizeof line, "%s:%zu: %s", options->listing_path,
                     error.line, error.message);
            set_message(message, message_size, line);
            bm_archive_close(&archive);
            return status;
        }
        status = bm_saxpy_splice(&archive, code, size, NULL);
        free(code);
        if (status == BM_OK) {
            status = bm_archive_write(&archive, archive_path);
        }
        if (status != BM_OK) {
            set_message(message, message_size,
                        "the listing does not splice into the host archive");
            bm_archive_close(&archive);
            return status;
        }
    }
    uint64_t program = 0;
    size_t program_size = 0;
    if (bm_saxpy_find_program(&archive, &program, &program_size) == BM_OK) {
        result->code_bytes = program_size;
    }
    if (status == BM_OK && options->archive_path != NULL) {
        status = bm_archive_write(&archive, options->archive_path);
        if (status != BM_OK) {
            set_message(message, message_size, "cannot write the archive copy");
        }
    }
    bm_archive_close(&archive);
    return status;
}

// The library the archive was compiled from, read out of its __metallib
// section, so the function that keys the archived pipeline is the one the
// archive was built for.
static id<MTLLibrary> archived_library(id<MTLDevice> device,
                                       const char *archive_path,
                                       char *message, size_t message_size)
{
    bm_archive archive;
    if (bm_archive_open(archive_path, &archive) != BM_OK) {
        set_message(message, message_size, "the archive does not open");
        return nil;
    }
    bm_archive_section *section =
        bm_archive_find_section(&archive, "__TEXT", "__metallib");
    if (section == NULL) {
        set_message(message, message_size, "the archive holds no __metallib");
        bm_archive_close(&archive);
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
                          "Metal refused the archive's library", error);
    }
    return library;
}

typedef struct saxpy_run {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> out;
    id<MTLBuffer> x;
    id<MTLBuffer> y;
    id<MTLBuffer> a;
    uint32_t n;
    uint32_t width;
} saxpy_run;

static bm_status run_dispatch(saxpy_run *run, bm_gpu_timing *timing)
{
    @autoreleasepool {
        id<MTLCommandBuffer> buffer = [run->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
        if (buffer == nil || encoder == nil) {
            return BM_ERR_METAL;
        }
        [encoder setComputePipelineState:run->pipeline];
        [encoder setBuffer:run->out offset:0 atIndex:0];
        [encoder setBuffer:run->x offset:0 atIndex:1];
        [encoder setBuffer:run->y offset:0 atIndex:2];
        [encoder setBuffer:run->a offset:0 atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(run->n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(run->width, 1, 1)];
        [encoder endEncoding];
        return bm_gpu_time(buffer, timing);
    }
}

static bm_status timed_sample(void *ctx, uint64_t *ns)
{
    bm_gpu_timing timing;
    bm_status status = run_dispatch(ctx, &timing);
    *ns = timing.gpu_ns;
    return status;
}

static void fill_sentinel(id<MTLBuffer> out)
{
    uint32_t *words = out.contents;
    for (NSUInteger w = 0; w < out.length / sizeof *words; w++) {
        words[w] = BM_SAXPY_SENTINEL;
    }
}

// Counts the words of out that differ from expected, by class, and the guard
// words after them that changed.
static void compare(const bm_saxpy_options *options, const uint32_t *got,
                    const uint32_t *expected, bm_saxpy_result *result,
                    int by_class)
{
    for (uint32_t i = 0; i < options->n; i++) {
        bm_saxpy_class class_id = bm_saxpy_class_of(options, i);
        int differ = got[i] != expected[i];
        if (by_class) {
            result->classes[class_id].elements++;
            result->classes[class_id].differ += (uint64_t)differ;
        }
        result->mismatches += (uint64_t)differ;
    }
    for (uint32_t g = 0; g < BM_SAXPY_GUARD_WORDS; g++) {
        if (got[options->n + g] != BM_SAXPY_SENTINEL) {
            result->guard_changed++;
            result->mismatches++;
        }
    }
}

static bm_status write_dump(const char *path, const void *words, uint32_t n,
                            char *message, size_t message_size)
{
    FILE *file = fopen(path, "wb");
    int written = file != NULL && fwrite(words, sizeof(uint32_t), n, file) == n;
    if (file != NULL && fclose(file) != 0) {
        written = 0;
    }
    if (!written) {
        set_message(message, message_size, "cannot write the dump");
        return BM_ERR_WRITE;
    }
    return BM_OK;
}

static bm_status describe(const bm_saxpy_options *options,
                          const bm_saxpy_result *result, bm_result *timed)
{
    char text[64];
    struct {
        const char *key;
        const char *value;
    } fixed[] = {
        {"source", options->listing_path != NULL ? "asm" : "compiled"},
        {"inputs", options->special ? "special" : "normal"},
        {"reference",
         options->reference == BM_SAXPY_REF_SEPARATE ? "separate" : "fused"},
        {"clock", "gpu_timestamps"},
    };
    for (size_t k = 0; k < sizeof fixed / sizeof fixed[0]; k++) {
        bm_status status = bm_result_add_param(timed, fixed[k].key, fixed[k].value);
        if (status != BM_OK) {
            return status;
        }
    }
    struct {
        const char *key;
        unsigned long long value;
    } counts[] = {
        {"n", options->n},
        {"bytes_per_dispatch", 12ull * options->n},
        {"threads_per_group", result->threads_per_group},
        {"code_bytes", result->code_bytes},
        {"mismatches", result->mismatches},
        {"seed", BM_SAXPY_SEED},
    };
    for (size_t k = 0; k < sizeof counts / sizeof counts[0]; k++) {
        snprintf(text, sizeof text, "%llu", counts[k].value);
        bm_status status = bm_result_add_param(timed, counts[k].key, text);
        if (status != BM_OK) {
            return status;
        }
    }
    snprintf(text, sizeof text, "%.9g", (double)options->a);
    bm_status status = bm_result_add_param(timed, "a", text);
    if (status != BM_OK) {
        return status;
    }
    bm_rate rate = {"GB/s", 12.0 * options->n, 1e9};
    return bm_result_set_rate(timed, &rate);
}

static bm_status run_on_device(id<MTLDevice> device,
                               const bm_saxpy_options *options,
                               const char *archive_path,
                               const bm_timer_test *test,
                               bm_saxpy_result *result, bm_result *timed,
                               char *message, size_t message_size)
{
    id<MTLLibrary> library =
        archived_library(device, archive_path, message, message_size);
    if (library == nil) {
        return BM_ERR_METAL;
    }
    id<MTLFunction> function =
        [library newFunctionWithName:@BM_SAXPY_FUNCTION];
    if (function == nil) {
        set_message(message, message_size,
                    "the archive's library has no function " BM_SAXPY_FUNCTION);
        return BM_ERR_METAL;
    }
    NSError *error = nil;
    MTLBinaryArchiveDescriptor *archive_descriptor =
        [MTLBinaryArchiveDescriptor new];
    archive_descriptor.url =
        [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path]];
    id<MTLBinaryArchive> archive =
        [device newBinaryArchiveWithDescriptor:archive_descriptor error:&error];
    if (archive == nil) {
        set_error_message(message, message_size,
                          "Metal did not open the binary archive", error);
        return BM_ERR_METAL;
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
        return BM_ERR_METAL;
    }

    uint32_t n = options->n;
    NSUInteger bytes = (NSUInteger)n * sizeof(float);
    NSUInteger out_bytes = bytes + BM_SAXPY_GUARD_WORDS * sizeof(uint32_t);
    if (out_bytes > device.maxBufferLength) {
        set_message(message, message_size, "n is past the largest buffer");
        return BM_ERR_ARG;
    }
    saxpy_run run = {
        .queue = [device newCommandQueue],
        .pipeline = pipeline,
        .out = [device newBufferWithLength:out_bytes
                                   options:MTLResourceStorageModeShared],
        .x = [device newBufferWithLength:bytes
                                 options:MTLResourceStorageModeShared],
        .y = [device newBufferWithLength:bytes
                                 options:MTLResourceStorageModeShared],
        .a = [device newBufferWithBytes:&options->a
                                 length:sizeof options->a
                                options:MTLResourceStorageModeShared],
        .n = n,
        .width = (uint32_t)(pipeline.maxTotalThreadsPerThreadgroup > 1024
                                ? 1024
                                : pipeline.maxTotalThreadsPerThreadgroup),
    };
    uint32_t *expected = malloc(bytes);
    if (run.queue == nil || run.out == nil || run.x == nil || run.y == nil ||
        run.a == nil || expected == NULL) {
        free(expected);
        set_message(message, message_size, "cannot allocate the buffers");
        return BM_ERR_MEMORY;
    }
    result->threads_per_group = run.width;

    float *x = run.x.contents;
    float *y = run.y.contents;
    bm_saxpy_inputs(options, n, x, y);
    for (uint32_t i = 0; i < n; i++) {
        expected[i] = to_bits(
            bm_saxpy_reference_value(options->reference, options->a, x[i], y[i]));
    }
    fill_sentinel(run.out);

    bm_gpu_timing timing;
    bm_status status = run_dispatch(&run, &timing);
    if (status != BM_OK) {
        set_message(message, message_size, "the check dispatch failed");
        free(expected);
        return status;
    }
    result->gpu_ms = (double)timing.gpu_ns / 1e6;
    compare(options, run.out.contents, expected, result, 1);
    if (options->dump_path != NULL) {
        status = write_dump(options->dump_path, run.out.contents, n, message,
                            message_size);
        if (status != BM_OK) {
            free(expected);
            return status;
        }
    }

    if (options->reps > 0) {
        fill_sentinel(run.out);
        bm_run_policy policy = bm_run_policy_default();
        policy.min_samples = options->reps;
        policy.max_samples = options->reps;
        policy.min_duration_ns = 0;
        status = bm_run_samples(options->listing_path != NULL
                                    ? "gpu.saxpy.asm"
                                    : "gpu.saxpy.compiled",
                                &policy, timed_sample, &run, test, timed);
        if (status != BM_OK) {
            set_message(message, message_size, "a timed dispatch failed");
            free(expected);
            return status;
        }
        compare(options, run.out.contents, expected, result, 0);
        status = describe(options, result, timed);
        if (status != BM_OK) {
            bm_result_free(timed);
        }
    }
    free(expected);
    return status;
}

bm_status bm_gpu_saxpy_run(const bm_saxpy_options *options,
                           bm_saxpy_result *result, bm_result *timed,
                           char *message, size_t message_size)
{
    set_message(message, message_size, "");
    if (options == NULL || result == NULL || options->n == 0 ||
        options->n > UINT32_MAX - BM_SAXPY_GUARD_WORDS ||
        (options->listing_path != NULL && options->host_path == NULL) ||
        (options->reps > 0 && timed == NULL) ||
        (options->reference != BM_SAXPY_REF_FUSED &&
         options->reference != BM_SAXPY_REF_SEPARATE)) {
        set_message(message, message_size, "missing or invalid argument");
        return BM_ERR_ARG;
    }
    memset(result, 0, sizeof *result);

    bm_timer_test test;
    if (options->reps > 0) {
        bm_status status = bm_timer_measure(&test, NULL);
        if (status == BM_OK) {
            status = bm_timer_measure_gpu(&test, message, message_size);
        }
        if (status != BM_OK) {
            return status;
        }
    }

    char directory[] = "/tmp/bm-saxpy-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        set_message(message, message_size, "cannot make a temporary directory");
        return BM_ERR_WRITE;
    }
    char archive_path[sizeof directory + 32];
    snprintf(archive_path, sizeof archive_path, "%s/kernel.archive", directory);

    bm_status status = build_archive(options, directory, archive_path, result,
                                     message, message_size);
    if (status == BM_OK) {
        @autoreleasepool {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (device == nil) {
                set_message(message, message_size,
                            "this machine has no Metal device");
                status = BM_ERR_METAL;
            } else {
                status = run_on_device(device, options, archive_path, &test,
                                       result, timed, message, message_size);
            }
        }
    }
    remove(archive_path);
    rmdir(directory);
    return status;
}
