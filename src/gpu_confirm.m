// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <baremetal/archive.h>
#include <baremetal/corpus.h>
#include <baremetal/isa.h>

// A kernel name that is no corpus row names tests/kernels/<name>.metal, read
// from the working directory, whose function is base like every corpus row's.
#define CONFIRM_KERNELS_DIR "tests/kernels"

// x and y hold twice the elements plus headroom, so a patch that doubles the
// index still reads inside the allocation.
#define CONFIRM_HEADROOM 4096u

struct buffers {
    uint32_t elements;
    uint32_t stride;
    uint32_t threads_per_group;
    bm_corpus_type type;
    uint32_t *x;
    uint32_t *y;
    uint32_t *out;
    uint32_t *y_after;
};

// What a reference predicts for element i: the word out holds and the word y
// holds after the run.
typedef void (*predict_fn)(const struct buffers *b, uint32_t i, uint32_t *out,
                           uint32_t *y);

static uint32_t float_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}

static float bits_float(uint32_t bits)
{
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

// The scalars bound at buffers 3 and 4. Neither is 0 or 1, and they differ,
// so a read of the wrong one shows on every element.
static const float input_a = 2.0f;
static const float input_b = 3.0f;

static void grid_index(const struct buffers *b, uint32_t i, uint32_t *out,
                       uint32_t *y)
{
    *out = float_bits((float)i);
    *y = b->y[i];
}

static void saxpy_x2i(const struct buffers *b, uint32_t i, uint32_t *out,
                      uint32_t *y)
{
    *out = float_bits(
        fmaf(input_a, bits_float(b->x[2 * (size_t)i]), bits_float(b->y[i])));
    *y = b->y[i];
}

static void saxpy_into_y(const struct buffers *b, uint32_t i, uint32_t *out,
                         uint32_t *y)
{
    *out = 0;
    *y = float_bits(fmaf(input_a, bits_float(b->x[i]), bits_float(b->y[i])));
}

static void saxpy_swapped(const struct buffers *b, uint32_t i, uint32_t *out,
                          uint32_t *y)
{
    *out = float_bits(fmaf(input_a, bits_float(b->y[i]), bits_float(b->x[i])));
    *y = b->y[i];
}

static void fmul_xx(const struct buffers *b, uint32_t i, uint32_t *out,
                    uint32_t *y)
{
    *out = float_bits(bits_float(b->x[i]) * bits_float(b->x[i]));
    *y = b->y[i];
}

static void fadd_xx(const struct buffers *b, uint32_t i, uint32_t *out,
                    uint32_t *y)
{
    *out = float_bits(bits_float(b->x[i]) + bits_float(b->x[i]));
    *y = b->y[i];
}

static void add_x200(const struct buffers *b, uint32_t i, uint32_t *out,
                     uint32_t *y)
{
    *out = float_bits(bits_float(b->x[i + 200]) + bits_float(b->y[i]));
    *y = b->y[i];
}

static void grid_low16(const struct buffers *b, uint32_t i, uint32_t *out,
                       uint32_t *y)
{
    *out = float_bits((float)(i & 0xffffu));
    *y = b->y[i];
}

static void saxpy_x_from_y(const struct buffers *b, uint32_t i, uint32_t *out,
                           uint32_t *y)
{
    *out = float_bits(fmaf(input_a, bits_float(b->y[i]), bits_float(b->y[i])));
    *y = b->y[i];
}

static void saxpy_addend_x(const struct buffers *b, uint32_t i, uint32_t *out,
                           uint32_t *y)
{
    *out = float_bits(fmaf(input_a, bits_float(b->x[i]), bits_float(b->x[i])));
    *y = b->y[i];
}

static void saxpy_negated_x(const struct buffers *b, uint32_t i, uint32_t *out,
                            uint32_t *y)
{
    *out = float_bits(fmaf(input_a, -bits_float(b->x[i]), bits_float(b->y[i])));
    *y = b->y[i];
}

static void saxpy_quarter(const struct buffers *b, uint32_t i, uint32_t *out,
                          uint32_t *y)
{
    *out = float_bits(fmaf(0.25f, bits_float(b->x[i]), bits_float(b->y[i])));
    *y = b->y[i];
}

static void saxpy_first_group(const struct buffers *b, uint32_t i,
                              uint32_t *out, uint32_t *y)
{
    *out = i < b->threads_per_group
               ? float_bits(fmaf(input_a, bits_float(b->x[i]),
                                 bits_float(b->y[i])))
               : 0;
    *y = b->y[i];
}

static void index_bits(const struct buffers *b, uint32_t i, uint32_t *out,
                       uint32_t *y)
{
    *out = i;
    *y = b->y[i];
}

static void fmul_yy(const struct buffers *b, uint32_t i, uint32_t *out,
                    uint32_t *y)
{
    *out = float_bits(bits_float(b->y[i]) * bits_float(b->y[i]));
    *y = b->y[i];
}

static void fadd_yy(const struct buffers *b, uint32_t i, uint32_t *out,
                    uint32_t *y)
{
    *out = float_bits(bits_float(b->y[i]) + bits_float(b->y[i]));
    *y = b->y[i];
}

static void two_uniforms(const struct buffers *b, uint32_t i, uint32_t *out,
                         uint32_t *y)
{
    *out = float_bits(
        fmaf(input_a, bits_float(b->x[i]), bits_float(b->y[i])));
    *y = float_bits(input_b);
}

static void two_uniforms_b(const struct buffers *b, uint32_t i, uint32_t *out,
                           uint32_t *y)
{
    *out = float_bits(
        fmaf(input_b, bits_float(b->x[i]), bits_float(b->y[i])));
    *y = float_bits(input_b);
}

struct named_reference {
    const char *id;
    const char *summary;
    predict_fn predict;
};

// References no corpus row computes. A corpus row's name, optionally followed
// by @<literal>, names that row's own reference.
static const struct named_reference named_references[] = {
    {"grid-index", "out[i] = (float)i", grid_index},
    {"saxpy-x2i", "out[i] = fmaf(a, x[2i], y[i])", saxpy_x2i},
    {"saxpy-into-y", "y[i] = fmaf(a, x[i], y[i]), out untouched",
     saxpy_into_y},
    {"saxpy-swapped", "out[i] = fmaf(a, y[i], x[i])", saxpy_swapped},
    {"fmul-xx", "out[i] = x[i] * x[i]", fmul_xx},
    {"fadd-xx", "out[i] = x[i] + x[i]", fadd_xx},
    {"x200-add-y", "out[i] = x[i + 200] + y[i]", add_x200},
    {"grid-low16", "out[i] = (float)(i & 0xffff)", grid_low16},
    {"saxpy-x-from-y", "out[i] = fmaf(a, y[i], y[i])", saxpy_x_from_y},
    {"saxpy-addend-x", "out[i] = fmaf(a, x[i], x[i])", saxpy_addend_x},
    {"saxpy-negated-x", "out[i] = fmaf(a, -x[i], y[i])", saxpy_negated_x},
    {"saxpy-quarter", "out[i] = fmaf(0.25, x[i], y[i])", saxpy_quarter},
    {"saxpy-first-group",
     "out[j] = fmaf(a, x[j], y[j]) for j below the threadgroup width, "
     "0 above",
     saxpy_first_group},
    {"index-bits", "out[i] holds the bits of i", index_bits},
    {"fmul-yy", "out[i] = y[i] * y[i]", fmul_yy},
    {"fadd-yy", "out[i] = y[i] + y[i]", fadd_yy},
    {"two_uniforms", "out[i] = fmaf(a, x[i], y[i]), then y[i] = b",
     two_uniforms},
    {"two_uniforms-b", "out[i] = fmaf(b, x[i], y[i]), then y[i] = b",
     two_uniforms_b},
};

#define NAMED_REFERENCE_COUNT                                                  \
    (sizeof named_references / sizeof named_references[0])

static char source_key[1024];
static char source_text[BM_CORPUS_SOURCE_BYTES];
static bm_corpus_entry source_row;

// The corpus row by this name, or else the f32 kernel at name when it ends in
// .metal, or at tests/kernels/<name>.metal. NULL when neither exists.
static const bm_corpus_entry *find_kernel(const char *name)
{
    const bm_corpus_entry *row = bm_corpus_find(name);
    if (row != NULL) {
        return row;
    }
    if (source_row.source != NULL && strcmp(source_key, name) == 0) {
        return &source_row;
    }
    size_t length = strlen(name);
    const char *suffix = ".metal";
    int is_path = length > strlen(suffix) &&
                  strcmp(name + length - strlen(suffix), suffix) == 0;
    if (length == 0 || length >= sizeof source_key ||
        (!is_path && (strchr(name, '/') != NULL ||
                      length >= sizeof source_row.name))) {
        return NULL;
    }
    char path[sizeof source_key + sizeof CONFIRM_KERNELS_DIR + 8];
    if (is_path) {
        snprintf(path, sizeof path, "%s", name);
    } else {
        snprintf(path, sizeof path, "%s/%s.metal", CONFIRM_KERNELS_DIR, name);
    }
    FILE *file = fopen(path, "r");
    if (file == NULL) {
        return NULL;
    }
    size_t got = fread(source_text, 1, sizeof source_text - 1, file);
    int whole = feof(file) && !ferror(file);
    fclose(file);
    if (!whole || got == 0) {
        return NULL;
    }
    source_text[got] = '\0';
    memset(&source_row, 0, sizeof source_row);
    const char *base = strrchr(name, '/') != NULL ? strrchr(name, '/') + 1 : name;
    snprintf(source_row.name, sizeof source_row.name, "%.*s",
             (int)(is_path ? strlen(base) - strlen(suffix) : strlen(base)),
             base);
    source_row.axis = BM_CORPUS_AXIS_SPECIAL;
    source_row.type = BM_CORPUS_TYPE_F32;
    source_row.source = source_text;
    snprintf(source_key, sizeof source_key, "%s", name);
    return &source_row;
}

struct reference {
    predict_fn predict;
    const bm_corpus_entry *row;
    int have_constant;
    float constant;
};

static bm_status resolve_reference(const char *id, struct reference *ref)
{
    memset(ref, 0, sizeof *ref);
    for (size_t r = 0; r < NAMED_REFERENCE_COUNT; r++) {
        if (strcmp(id, named_references[r].id) == 0) {
            ref->predict = named_references[r].predict;
            return BM_OK;
        }
    }
    char name[BM_CORPUS_NAME_BYTES];
    const char *at = strchr(id, '@');
    size_t length = at != NULL ? (size_t)(at - id) : strlen(id);
    if (length == 0 || length >= sizeof name) {
        return BM_ERR_ARG;
    }
    memcpy(name, id, length);
    name[length] = '\0';
    ref->row = bm_corpus_find(name);
    if (ref->row == NULL) {
        return BM_ERR_ARG;
    }
    if (at != NULL) {
        char *end = NULL;
        ref->constant = strtof(at + 1, &end);
        if (end == at + 1 || *end != '\0' ||
            !bm_corpus_reads_constant(ref->row)) {
            return BM_ERR_ARG;
        }
        ref->have_constant = 1;
    }
    if (bm_corpus_type_size(ref->row->type) != sizeof(uint32_t)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

int bm_isa_confirm_reference_known(const char *id)
{
    struct reference ref;
    return id != NULL && resolve_reference(id, &ref) == BM_OK;
}

static void predict(const struct reference *ref, const struct buffers *b,
                    uint32_t i, uint32_t *out, uint32_t *y)
{
    if (ref->predict != NULL) {
        ref->predict(b, i, out, y);
        return;
    }
    bm_corpus_inputs inputs;
    memset(&inputs, 0, sizeof inputs);
    inputs.x = b->x;
    inputs.y = b->y;
    inputs.elements = b->elements;
    inputs.stride = b->stride;
    inputs.threads_per_group = b->threads_per_group;
    inputs.a = input_a;
    inputs.constant = ref->have_constant ? ref->constant : ref->row->constant;
    ref->row->reference(ref->row, &inputs, i, out);
    *y = b->y[i];
}

static uint32_t mix(uint32_t v)
{
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    v ^= v >> 16;
    return v;
}

// x holds values of both signs that are not powers of two, y signed powers of
// two, each picked by a hash of the index, so neighbouring and doubled indices
// rarely repeat a value and no input is zero.
static void fill(struct buffers *b)
{
    static const float float_x[] = {0.75f,  -1.25f, 1.75f,  -2.25f,
                                    2.75f,  -3.25f, 3.75f,  -1.5f,
                                    -0.75f, 1.25f,  -1.75f, 2.25f,
                                    -2.75f, 3.25f,  -3.75f, 1.5f};
    static const float float_y[] = {0.5f, -1.0f, 2.0f, -4.0f,
                                    -0.5f, 1.0f, -2.0f, 4.0f};
    static const int32_t int_x[] = {1,  -2, 3,  -5, 6,  -7, 9,  -11,
                                    -1, 2,  -3, 5,  -6, 7,  -9, 11};
    static const int32_t int_y[] = {1, -2, 4, -8, -1, 2, -4, 8};
    for (uint32_t i = 0; i < b->stride; i++) {
        uint32_t first = mix(i) % 16u;
        uint32_t second = mix(i ^ 0x9e3779b9u) % 8u;
        if (b->type == BM_CORPUS_TYPE_F32) {
            b->x[i] = float_bits(float_x[first]);
            b->y[i] = float_bits(float_y[second]);
        } else {
            b->x[i] = (uint32_t)int_x[first];
            b->y[i] = (uint32_t)int_y[second];
        }
    }
}

static void set_message(char *message, size_t size, const char *text)
{
    if (message != NULL && size > 0) {
        snprintf(message, size, "%s", text);
    }
}

static void set_error(char *message, size_t size, NSError *error,
                      const char *fallback)
{
    if (error != nil) {
        set_message(message, size, error.localizedDescription.UTF8String);
    } else {
        set_message(message, size, fallback);
    }
}

// Writes body over the row's code in the archive at path, after checking that
// the code there is the committed body it was patched from.
static bm_status patch_archive(const char *path, const unsigned char *original,
                               const unsigned char *body, size_t size,
                               char *message, size_t message_size)
{
    bm_archive archive;
    bm_status status = bm_archive_open(path, &archive);
    if (status != BM_OK) {
        set_message(message, message_size, "the archive does not open");
        return status;
    }
    bm_archive_section *compute =
        bm_archive_find_section(&archive, "__TEXT", "__compute");
    bm_corpus_code code;
    if (compute == NULL ||
        bm_corpus_code_range(archive.bytes + compute->file_offset,
                             (size_t)compute->size, &code) != BM_OK) {
        set_message(message, message_size,
                    "the archive holds no __TEXT,__compute code");
        status = BM_ERR_FORMAT;
    } else if (code.size != size) {
        set_message(message, message_size,
                    "the body is not as long as the compiled code");
        status = BM_ERR_ARG;
    } else if (memcmp(archive.bytes + compute->file_offset + code.offset,
                      original, size) != 0) {
        set_message(message, message_size,
                    "the compiled code differs from the corpus body");
        status = BM_ERR_MISMATCH;
    } else {
        status = bm_archive_patch(&archive, "__TEXT", "__compute", code.offset,
                                  body, size);
        if (status == BM_OK) {
            status = bm_archive_write(&archive, path);
        }
    }
    bm_archive_close(&archive);
    return status;
}

static bm_status execute(const bm_corpus_entry *row, const char *archive_path,
                         struct buffers *b, char *message, size_t message_size)
{
    char source[BM_CORPUS_SOURCE_BYTES];
    if (bm_corpus_source(row, source, sizeof source) != BM_OK) {
        set_message(message, message_size, "the source is too long");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        NSError *error = nil;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_message(message, message_size,
                        "this machine has no Metal device");
            return BM_ERR_METAL;
        }
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        id<MTLLibrary> library =
            [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                 options:options
                                   error:&error];
        id<MTLFunction> function =
            [library newFunctionWithName:@BM_CORPUS_FUNCTION];
        if (function == nil) {
            set_error(message, message_size, error,
                      "the source did not compile");
            return BM_ERR_METAL;
        }
        MTLBinaryArchiveDescriptor *archive_descriptor =
            [MTLBinaryArchiveDescriptor new];
        archive_descriptor.url = [NSURL
            fileURLWithPath:[NSString stringWithUTF8String:archive_path]];
        id<MTLBinaryArchive> archive =
            [device newBinaryArchiveWithDescriptor:archive_descriptor
                                             error:&error];
        if (archive == nil) {
            set_error(message, message_size, error,
                      "Metal did not open the archive");
            return BM_ERR_METAL;
        }
        // A miss would compile the source and hide the patch, so it fails.
        MTLComputePipelineDescriptor *descriptor =
            [MTLComputePipelineDescriptor new];
        descriptor.computeFunction = function;
        descriptor.binaryArchives = @[ archive ];
        id<MTLComputePipelineState> pipeline = [device
            newComputePipelineStateWithDescriptor:descriptor
                                          options:
                                              MTLPipelineOptionFailOnBinaryArchiveMiss
                                       reflection:nil
                                            error:&error];
        if (pipeline == nil) {
            set_error(message, message_size, error,
                      "the archive holds no pipeline for the row");
            return BM_ERR_METAL;
        }
        NSUInteger width = pipeline.maxTotalThreadsPerThreadgroup;
        if (width > BM_CORPUS_THREADS_PER_GROUP) {
            width = BM_CORPUS_THREADS_PER_GROUP;
        }
        width -= width % BM_CORPUS_SIMD_WIDTH;
        if (width == 0) {
            set_message(message, message_size,
                        "the pipeline runs fewer than one SIMD group");
            return BM_ERR_UNSUPPORTED;
        }
        b->threads_per_group = (uint32_t)width;

        size_t bytes = (size_t)b->stride * sizeof(uint32_t);
        float a = input_a;
        id<MTLBuffer> out = [device
            newBufferWithLength:bytes
                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> x = [device newBufferWithBytes:b->x
                                              length:bytes
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> y = [device newBufferWithBytes:b->y
                                              length:bytes
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> constant =
            [device newBufferWithBytes:&a
                                length:sizeof a
                               options:MTLResourceStorageModeShared];
        float second = input_b;
        id<MTLBuffer> second_constant =
            [device newBufferWithBytes:&second
                                length:sizeof second
                               options:MTLResourceStorageModeShared];
        if (out == nil || x == nil || y == nil || constant == nil ||
            second_constant == nil) {
            set_message(message, message_size,
                        "Metal did not allocate a buffer");
            return BM_ERR_MEMORY;
        }
        memset(out.contents, 0, bytes);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:out offset:0 atIndex:0];
        [encoder setBuffer:x offset:0 atIndex:1];
        [encoder setBuffer:y offset:0 atIndex:2];
        [encoder setBuffer:constant offset:0 atIndex:3];
        [encoder setBuffer:second_constant offset:0 atIndex:4];
        [encoder dispatchThreads:MTLSizeMake(b->elements, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            set_error(message, message_size, command.error,
                      "the command buffer did not complete");
            return BM_ERR_GPU;
        }
        memcpy(b->out, out.contents, (size_t)b->elements * sizeof(uint32_t));
        memcpy(b->y_after, y.contents,
               (size_t)b->elements * sizeof(uint32_t));
    }
    return BM_OK;
}

static void count(const struct reference *ref, const struct buffers *b,
                  uint32_t *mismatches, uint32_t *first)
{
    *mismatches = 0;
    *first = b->elements;
    for (uint32_t i = 0; i < b->elements; i++) {
        uint32_t out = 0;
        uint32_t y = 0;
        predict(ref, b, i, &out, &y);
        if (out != b->out[i] || y != b->y_after[i]) {
            if (*mismatches == 0) {
                *first = i;
            }
            (*mismatches)++;
        }
    }
}

bm_status bm_isa_confirm_run(const char *kernel, const unsigned char *original,
                             const unsigned char *body, size_t size,
                             uint32_t elements, const char *predicted,
                             const char *unpatched,
                             bm_isa_confirm_result *result, char *message,
                             size_t message_size)
{
    if (kernel == NULL || original == NULL || body == NULL ||
        predicted == NULL || unpatched == NULL || result == NULL ||
        elements == 0 || elements > (UINT32_MAX - CONFIRM_HEADROOM) / 2) {
        return BM_ERR_ARG;
    }
    memset(result, 0, sizeof *result);
    set_message(message, message_size, "");
    const bm_corpus_entry *row = find_kernel(kernel);
    if (row == NULL || bm_corpus_type_size(row->type) != sizeof(uint32_t)) {
        set_message(message, message_size,
                    "no corpus row of a 4-byte type or kernel source by that "
                    "name");
        return BM_ERR_ARG;
    }
    struct reference want;
    struct reference before;
    if (resolve_reference(predicted, &want) != BM_OK ||
        resolve_reference(unpatched, &before) != BM_OK) {
        set_message(message, message_size, "unknown reference");
        return BM_ERR_ARG;
    }

    struct buffers b;
    memset(&b, 0, sizeof b);
    b.elements = elements;
    b.stride = 2 * elements + CONFIRM_HEADROOM;
    b.type = row->type;
    size_t bytes = (size_t)b.stride * sizeof(uint32_t);
    b.x = malloc(bytes);
    b.y = malloc(bytes);
    b.out = malloc((size_t)elements * sizeof(uint32_t));
    b.y_after = malloc((size_t)elements * sizeof(uint32_t));
    bm_status status = BM_OK;
    if (b.x == NULL || b.y == NULL || b.out == NULL || b.y_after == NULL) {
        status = BM_ERR_MEMORY;
    }

    char directory[] = "/tmp/bm-confirm-XXXXXX";
    int have_directory = 0;
    char archive_path[1024];
    if (status == BM_OK) {
        fill(&b);
        if (mkdtemp(directory) == NULL) {
            status = BM_ERR_WRITE;
        } else {
            have_directory = 1;
            snprintf(archive_path, sizeof archive_path, "%s/row.archive",
                     directory);
            status =
                bm_corpus_compile(row, archive_path, message, message_size);
        }
    }
    if (status == BM_OK) {
        status = patch_archive(archive_path, original, body, size, message,
                               message_size);
    }
    if (status == BM_OK) {
        status = execute(row, archive_path, &b, message, message_size);
    }
    if (status == BM_OK) {
        result->elements = elements;
        result->threads_per_group = b.threads_per_group;
        count(&want, &b, &result->predicted, &result->first_predicted);
        count(&before, &b, &result->unpatched, &result->first_unpatched);
        for (uint32_t s = 0; s < BM_ISA_CONFIRM_SAMPLES && s < elements; s++) {
            result->out[s] = b.out[s];
            result->y[s] = b.y_after[s];
        }
    }
    if (have_directory) {
        remove(archive_path);
        rmdir(directory);
    }
    free(b.x);
    free(b.y);
    free(b.out);
    free(b.y_after);
    return status;
}

bm_status bm_isa_confirm_body(const char *kernel, unsigned char **body,
                              size_t *size, char *message, size_t message_size)
{
    if (kernel == NULL || body == NULL || size == NULL) {
        return BM_ERR_ARG;
    }
    *body = NULL;
    *size = 0;
    set_message(message, message_size, "");
    const bm_corpus_entry *row = find_kernel(kernel);
    if (row == NULL) {
        set_message(message, message_size,
                    "no corpus row or kernel source by that name");
        return BM_ERR_ARG;
    }
    char directory[] = "/tmp/bm-confirm-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        return BM_ERR_WRITE;
    }
    char archive_path[1024];
    snprintf(archive_path, sizeof archive_path, "%s/row.archive", directory);
    bm_status status =
        bm_corpus_compile(row, archive_path, message, message_size);
    bm_archive archive;
    int have_archive = 0;
    if (status == BM_OK) {
        status = bm_archive_open(archive_path, &archive);
        have_archive = status == BM_OK;
    }
    if (status == BM_OK) {
        bm_archive_section *compute =
            bm_archive_find_section(&archive, "__TEXT", "__compute");
        bm_corpus_code code;
        if (compute == NULL ||
            bm_corpus_code_range(archive.bytes + compute->file_offset,
                                 (size_t)compute->size, &code) != BM_OK) {
            set_message(message, message_size,
                        "the archive holds no __TEXT,__compute code");
            status = BM_ERR_FORMAT;
        } else if ((*body = malloc(code.size)) == NULL) {
            status = BM_ERR_MEMORY;
        } else {
            memcpy(*body, archive.bytes + compute->file_offset + code.offset,
                   code.size);
            *size = code.size;
        }
    }
    if (have_archive) {
        bm_archive_close(&archive);
    }
    remove(archive_path);
    rmdir(directory);
    return status;
}

bm_status bm_isa_confirm_write_references(FILE *out)
{
    for (size_t r = 0; r < NAMED_REFERENCE_COUNT; r++) {
        if (fprintf(out, "  %-14s %s\n", named_references[r].id,
                    named_references[r].summary) < 0) {
            return BM_ERR_WRITE;
        }
    }
    return BM_OK;
}
